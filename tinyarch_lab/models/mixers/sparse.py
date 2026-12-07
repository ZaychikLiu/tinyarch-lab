"""Portable dense-reference implementations of sparse token routing.

Masks express the sparse algorithms explicitly; these reference paths do not
claim sparse-kernel speedups and intentionally work on CPU, MPS and CUDA.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._utils import safe_autocast_disabled
from ..config import LMConfig
from ..norms import RMSNorm
from ..pe import DroPE, build_alibi_bias
from .attention import (
    _apply_attn_temp,
    _apply_position,
    _apply_softcap,
    _effective_rope_base,
    _param_dtype,
    _rope,
)
from .modifiers import CausalShortConv1d, OutputGate, _safe_float

SPARSE_MIXER_TYPES = frozenset(
    {
        "nsa",
        "moba",
        "dsa",
        "qsa",
        "seer",
        "cobs",
        "cumulant_sparse",
        "cat_attn",
        "dosa",
        "infllm_v2",
        "twilight",
    }
)


def effective_sparse_topk(config: LMConfig, total_choices: int, *, block_size: int | None = None) -> int:
    """Resolve effective top-k from fixed config.seq_len so causal prefixes stay invariant."""
    if total_choices <= 1:
        return max(1, total_choices)
    if block_size is None:
        if config.mixer == "dsa":
            eff_block = 1
        elif config.mixer == "qsa":
            eff_block = max(1, int(config.qsa_pool_size))
        elif config.mixer in SPARSE_MIXER_TYPES or config.mixer == "csa2":
            eff_block = max(1, int(config.sparse_block_size))
        else:
            eff_block = 1
    else:
        eff_block = max(1, int(block_size))
    ref_total = max(1, math.ceil(int(config.seq_len) / eff_block))
    ratio = getattr(config, "sparsity_ratio", None)
    if ratio is not None:
        if ref_total <= 1:
            target = 1
        else:
            cap = ref_total - 1 if float(ratio) < 1.0 else ref_total
            target = max(1, min(cap, round(ref_total * float(ratio))))
    else:
        topk = int(config.sparse_topk)
        if ref_total > 1 and topk >= ref_total:
            target = max(1, min(ref_total - 1, math.ceil(ref_total * 0.5)))
        else:
            target = max(1, topk)
    return max(1, min(total_choices, target))


def _fp32_matmul(a: Tensor, b: Tensor) -> Tensor:
    with safe_autocast_disabled(a.device.type):
        return a.float() @ b.float()


def _masked_probs(scores: Tensor, mask: Tensor) -> Tensor:
    """All-masked rows are exactly zero, including their gradients."""
    probs = scores.masked_fill(~mask, -torch.finfo(scores.dtype).max).softmax(-1)
    probs = probs * mask.to(probs.dtype)
    return probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)


class SparseAttentionMixer(nn.Module):
    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str):
        super().__init__()
        if mixer_type not in SPARSE_MIXER_TYPES:
            raise ValueError(f"Unknown sparse mixer: {mixer_type}")
        if config.sparse_block_size < 1 or config.sparse_topk < 1:
            raise ValueError("Sparse block size and top-k must be positive")
        if config.qsa_pool_size < 1:
            raise ValueError("QSA pool size must be positive")
        self.config, self.layer_idx = config, layer_idx
        self.block_size = config.qsa_pool_size if mixer_type == "qsa" else config.sparse_block_size
        self.mixer_type, self.pe_type = mixer_type, pe_type
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        self.n_kv_heads = config.n_kv_heads
        width = self.n_heads * self.head_dim
        kv_width = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, width, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = (
            RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm and not config.key_norm_only else nn.Identity()
        )
        self.k_norm = (
            RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm or config.key_norm_only else nn.Identity()
        )
        self.v_norm = RMSNorm(self.head_dim, config.norm_eps) if config.v_norm else nn.Identity()
        self.k_conv = CausalShortConv1d(kv_width, config.conv_kernel_size) if mixer_type == "moba" else nn.Identity()
        self.output_gate = OutputGate(config.d_model, self.n_heads, self.head_dim, config.output_gate)
        self.rope = _rope(config, self.head_dim, pe_type, rope_base=_effective_rope_base(config, layer_idx, mixer_type))
        if getattr(config, "attn_temp_mode", "none") == "ssmax":
            self.ssmax_scale = nn.Parameter(
                torch.full((self.n_heads,), float(getattr(config, "attn_temp_scale", 0.1)), dtype=torch.float32)
            )
            self.ssmax_scale._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("ssmax_scale", None)
        if mixer_type == "nsa":
            self.branch_gate = nn.Linear(config.d_model, self.n_heads * 3)
        if mixer_type == "seer":
            self.seer_q = nn.Linear(config.d_model, width, bias=False)
            self.seer_k = nn.Linear(config.d_model, width, bias=False)
        if mixer_type == "cat_attn":
            self.cat_k = nn.Linear(self.head_dim, self.head_dim, bias=False)
            self.cat_v = nn.Linear(self.head_dim, self.head_dim, bias=False)
        if mixer_type == "dosa":
            idim = config.dsa_indexer_dim
            self.dosa_q = nn.Linear(config.d_model, self.n_heads * idim, bias=False)
            self.dosa_k = nn.Linear(config.d_model, self.n_kv_heads * idim, bias=False)
        self.is_shared_indexer_consumer = False
        if mixer_type == "dsa":
            resolved = config.resolved_layer_mixers()
            first_dsa = resolved.index("dsa") if "dsa" in resolved else layer_idx
            self.is_shared_indexer_consumer = (
                bool(getattr(config, "dsa_share_indexer", False))
                and layer_idx > first_dsa
                and not (config.loop_mode == "circle" and not config.loop_share_global_kv)
            )
            if self.is_shared_indexer_consumer:
                self.index_q = None
                self.index_k = None
                self.index_weights = None
            else:
                index_width = config.dsa_indexer_heads * config.dsa_indexer_dim
                self.index_q = nn.Linear(config.d_model, index_width, bias=False)
                self.index_k = nn.Linear(config.d_model, config.dsa_indexer_dim, bias=False)
                self.index_weights = nn.Linear(config.d_model, config.dsa_indexer_heads)
        # LMConfig has no dedicated DSA loss field; expose the coefficient for
        # callers to set to zero when indexer distillation is unwanted.
        self.indexer_aux_loss_coef = float(getattr(config, "dsa_aux_loss_coef", 0.01))
        self.value_residual_logit = nn.Parameter(torch.zeros(())) if config.residual == "value_residual" else None
        self.last_telemetry: dict[str, float] = {}

    def set_step(self, step: int) -> None:
        if isinstance(self.rope, DroPE):
            self.rope.set_step(step)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], x.shape[1], -1, self.head_dim).transpose(1, 2)

    def _value_input(self, value: Tensor, target: Tensor) -> Tensor:
        if value.ndim == 3:
            value = self._heads(value)
        if value.shape != target.shape:
            raise ValueError("Value augmentation/residual must match projected values")
        return value

    def _block_data(self, k: Tensor, v: Tensor, block: int | None = None):
        """Block means; partial blocks are never visible as compressed history."""
        length = k.shape[-2]
        block = self.block_size if block is None else block
        count = (length + block - 1) // block
        pad = count * block - length

        def pool(z):
            z = F.pad(z, (0, 0, 0, pad))
            z = z.reshape(*z.shape[:-2], count, block, z.shape[-1]).sum(-2)
            sizes = (length - torch.arange(count, device=k.device) * block).clamp(min=1, max=block)
            return z / sizes.to(z.dtype)[None, None, :, None]

        return pool(k), pool(v)

    def _block_mask(self, q: Tensor, block_k: Tensor, t: int, s: int, scale_dim: int | None = None):
        block = self.block_size
        q_pos = torch.arange(t, device=q.device) + (s - t)
        k_pos = torch.arange(s, device=q.device)
        block_ids = torch.arange(block_k.shape[-2], device=q.device)
        completed = (block_ids[None, :] + 1) * block - 1 <= q_pos[:, None]
        dim = self.head_dim if scale_dim is None else scale_dim
        routing = _fp32_matmul(q, block_k.transpose(-1, -2)) / math.sqrt(dim)
        routing = routing.masked_fill(~completed, -torch.finfo(routing.dtype).max)
        selected = routing.topk(effective_sparse_topk(self.config, block_k.shape[-2], block_size=block), dim=-1).indices
        chosen = torch.zeros_like(routing, dtype=torch.bool).scatter(-1, selected, True)
        chosen = chosen & completed
        token_mask = chosen.index_select(-1, k_pos // block)
        # The unfinished current block uses only its causal token prefix. Its
        # full mean must never route an earlier query (that would leak future).
        token_mask = token_mask | ((q_pos[:, None] // block) == (k_pos[None, :] // block))
        return token_mask & (k_pos[None, :] <= q_pos[:, None]), completed, routing

    def _cumulant_mask(self, q: Tensor, k: Tensor) -> Tensor:
        """Route top-k blocks using moments of each query's causal prefix.

        The current partial block uses only observed keys, including in its
        routing score. Dense reference masks make the selection inspectable.
        """
        length, block = k.shape[-2], self.block_size
        positions = torch.arange(length, device=k.device)
        block_ids = positions // block
        blocks = torch.arange((length + block - 1) // block, device=k.device)
        members = (positions[None, None, :] <= positions[:, None, None]) & (
            block_ids[None, None, :] == blocks[None, :, None]
        )
        with safe_autocast_disabled(q.device.type):
            count = members.sum(-1).float()
            weights = members.float() / count.clamp_min(1)[..., None]
            mean = torch.einsum("tcs,bhsd->bhtcd", weights, k.float())
            second = torch.einsum("tcs,bhsd->bhtcd", weights, k.float().square())
            variance = (second - mean.square()).clamp_min(0)
            query = q.float().unsqueeze(-2) / math.sqrt(self.head_dim)
            routing = count.clamp_min(1).log() + (query * mean).sum(-1) + 0.5 * (query.square() * variance).sum(-1)
            routing = routing.masked_fill(count == 0, -torch.inf)
            indices = routing.topk(effective_sparse_topk(self.config, blocks.numel(), block_size=block), -1).indices
            selected = torch.zeros_like(routing, dtype=torch.bool).scatter(-1, indices, True)
            selected = selected & (count > 0)
            return selected.index_select(-1, block_ids) & (positions[None, :] <= positions[:, None])

    def forward(
        self,
        x: Tensor,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode: str | None = None,
        shared_indexer_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict]:
        batch, length, _ = x.shape
        if length < 1:
            raise ValueError("Sparse attention requires a nonempty sequence")
        q = self.q_norm(self._heads(self.q_proj(x)))
        if shared_kv is None:
            k = self.k_norm(self._heads(self.k_conv(self.k_proj(x))))
            v = self.v_norm(self._heads(self.v_proj(x)))
        else:
            k, v = shared_kv
        q, k = _apply_position(self.rope, q, k, shared_kv is not None)
        t, s = q.shape[-2], k.shape[-2]
        if t > s:
            raise ValueError("Query length cannot exceed key/value length")
        if t != s:
            if self.mixer_type in {"cobs", "cumulant_sparse", "cat_attn", "dosa", "seer"}:
                raise NotImplementedError(f"{self.mixer_type} does not support t != s incremental decode")
            if self.mixer_type == "moba" and not isinstance(self.k_conv, nn.Identity):
                raise NotImplementedError("moba with k_conv does not support un-cached t != s incremental decode")
            if self.mixer_type == "dsa" and shared_indexer_logits is None:
                raise NotImplementedError("dsa incremental decode requires shared_indexer_logits when t != s")
        q = _apply_attn_temp(q, s, self.config, self.pe_type, self.ssmax_scale)
        base_kv = (k, v)
        k = k.repeat_interleave(self.n_heads // k.shape[1], dim=1)
        v = v.repeat_interleave(self.n_heads // v.shape[1], dim=1)
        if v0 is not None:
            mix = self.value_residual_logit.sigmoid().to(v.dtype) if self.value_residual_logit is not None else 0.5
            v = (1 - mix) * v + mix * self._value_input(v0, v).to(v.dtype)
        if v_aug is not None:
            v = v + self._value_input(v_aug, v).to(v.dtype)
        scores = _fp32_matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = _apply_softcap(scores, self.config)
        if self.pe_type == "alibi":
            scores = scores + build_alibi_bias(self.n_heads, s, x.device, scores.dtype)[..., -t:, :]
        q_pos = torch.arange(t, device=x.device) + (s - t)
        k_pos = torch.arange(s, device=x.device)
        causal = k_pos[None, :] <= q_pos[:, None]
        aux = scores.new_zeros(())
        index_scores = None
        if shared_indexer_logits is not None and not (self.mixer_type == "dsa" and self.config.dsa_share_indexer):
            raise ValueError("Shared indexer logits require dsa_share_indexer on DSA")
        if self.mixer_type in {"cobs", "cumulant_sparse"}:
            selected_mask = self._cumulant_mask(q, k)
            probs = _masked_probs(scores, selected_mask)
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
        elif self.mixer_type == "cat_attn":
            c_sz = max(2, min(self.block_size, s))
            raw_bk, raw_bv = self._block_data(k, v, block=c_sz)
            comp_k = self.cat_k(raw_bk.to(_param_dtype(self.cat_k)))
            comp_v = self.cat_v(raw_bv.to(_param_dtype(self.cat_v)))
            comp_scores = _fp32_matmul(q, comp_k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            comp_scores = _apply_softcap(comp_scores, self.config)
            block_ids = torch.arange(comp_k.shape[-2], device=x.device)
            past_block_mask = block_ids[None, :] < (q_pos // c_sz)[:, None]
            in_chunk_mask = ((q_pos[:, None] // c_sz) == (k_pos[None, :] // c_sz)) & causal
            cat_scores = torch.cat((comp_scores, scores), dim=-1)
            cat_mask = torch.cat((past_block_mask, in_chunk_mask), dim=-1)
            probs = _masked_probs(cat_scores, cat_mask)
            cat_v = torch.cat((comp_v, v), dim=-2)
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), cat_v)
            selected_mask = cat_mask
        elif self.mixer_type == "dosa":
            idim = self.config.dsa_indexer_dim
            dq = self.dosa_q(x).view(batch, t, self.n_heads, idim).transpose(1, 2)
            dk = self.dosa_k(x).view(batch, s, self.n_kv_heads, idim).transpose(1, 2)
            dk = dk.repeat_interleave(self.n_heads // dk.shape[1], dim=1)
            block_dk, _ = self._block_data(dk, dk)
            selected_mask, completed, routing = self._block_mask(dq, block_dk, t, s, scale_dim=idim)
            probs = _masked_probs(scores, selected_mask)
            completed_tok = completed.index_select(-1, k_pos // self.block_size) & causal
            if self.block_size > 0 and s >= self.block_size:
                route_gate = routing.sigmoid().index_select(-1, k_pos // self.block_size)
                ste_gate = torch.where(completed_tok & selected_mask, 1.0 + route_gate - route_gate.detach(), 1.0)
            else:
                tok_gate = (_fp32_matmul(dq, dk.transpose(-1, -2)) / math.sqrt(idim)).sigmoid()
                ste_gate = torch.where(causal, 1.0 + tok_gate - tok_gate.detach(), 1.0)
            probs = probs * ste_gate.to(probs.dtype)
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
        elif self.mixer_type == "infllm_v2":
            block_k, _ = self._block_data(k, v)
            selected_mask, _, _ = self._block_mask(q, block_k, t, s)
            sink_mask = causal & (k_pos[None, :] < min(4, s))
            w = max(1, min(int(self.config.window_size), s))
            local_mask = causal & ((q_pos[:, None] - k_pos[None, :]) < w)
            selected_mask = selected_mask | sink_mask | local_mask
            probs = _masked_probs(scores, selected_mask)
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
        elif self.mixer_type == "twilight":
            probs = _masked_probs(scores, causal)
            sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
            cum = sorted_p.cumsum(-1) - sorted_p
            top_p = float(getattr(self.config, "twilight_top_p", 0.9))
            keep_sorted = cum < top_p
            keep_sorted[..., 0] = True
            keep = torch.zeros_like(keep_sorted).scatter(-1, sorted_idx, keep_sorted)
            local_floor = causal & ((q_pos[:, None] - k_pos[None, :]) < min(4, s))
            selected_mask = (keep & causal) | local_floor
            probs = probs * selected_mask.to(probs.dtype)
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
        elif self.mixer_type in {"nsa", "moba", "qsa", "seer"}:
            block_k, block_v = self._block_data(k, v)
            if self.mixer_type == "seer":
                gate_q = self._heads(self.seer_q(x))
                gate_k, _ = self._block_data(self._heads(self.seer_k(x)), v)
                selected_mask, completed, routing = self._block_mask(gate_q, gate_k, t, s)
                # Distill causal block attention into the discrete selection gate.
                # Incomplete blocks never participate in either side of this loss.
                teacher_logits = _fp32_matmul(q, block_k.transpose(-1, -2)) / math.sqrt(self.head_dim)
                teacher = _masked_probs(teacher_logits.detach(), completed)
                student = _masked_probs(routing, completed)
                kl = teacher * (teacher.clamp_min(1e-20).log() - student.clamp_min(1e-20).log())
                aux = self.indexer_aux_loss_coef * kl.sum(-1).mean()
            else:
                selected_mask, completed, _ = self._block_mask(q, block_k, t, s)
            selected_probs = _masked_probs(scores, selected_mask)
            probs = selected_probs
            selected_out = _fp32_matmul(F.dropout(selected_probs, self.config.dropout, self.training), v)
            if self.mixer_type != "nsa":
                out = selected_out
            else:
                compressed_scores = _fp32_matmul(q, block_k.transpose(-1, -2)) / math.sqrt(self.head_dim)
                compressed_probs = _masked_probs(compressed_scores, completed)
                compressed_out = _fp32_matmul(F.dropout(compressed_probs, self.config.dropout, self.training), block_v)
                w = max(1, min(int(self.config.window_size), s))
                local_mask = causal & (q_pos[:, None] - k_pos[None, :] < w)
                local_probs = _masked_probs(scores, local_mask)
                local_out = _fp32_matmul(F.dropout(local_probs, self.config.dropout, self.training), v)
                gates = self.branch_gate(x).view(batch, t, self.n_heads, 3).transpose(1, 2).sigmoid().float()
                out = (
                    gates[..., 0, None] * compressed_out
                    + gates[..., 1, None] * selected_out
                    + gates[..., 2, None] * local_out
                )
        else:
            if shared_indexer_logits is not None:
                if shared_indexer_logits.shape != (batch, t, s):
                    raise ValueError("Shared indexer logits must have shape (B, T, S)")
                index_scores = shared_indexer_logits.float()
            elif self.is_shared_indexer_consumer:
                raise ValueError(f"Shared indexer consumer layer {self.layer_idx} requires shared_indexer_logits")
            else:
                if self.index_q is None or self.index_k is None or self.index_weights is None:
                    raise RuntimeError("DSA indexer projections are not initialized")
                ih, idim = self.config.dsa_indexer_heads, self.config.dsa_indexer_dim
                index_x = x.detach() if getattr(self.config, "sparse_detach_indexer", True) else x
                iq = self.index_q(index_x).view(batch, t, ih, idim).transpose(1, 2)
                ik = self.index_k(index_x)
                weights = self.index_weights(index_x).transpose(1, 2).float()
                raw_index = _fp32_matmul(iq, ik.transpose(-1, -2).unsqueeze(1)) / math.sqrt(idim)
                if getattr(self.config, "dsa_indexer_activation", "relu") == "relu":
                    raw_index = raw_index.relu()
                index_scores = (raw_index * weights.unsqueeze(-1)).sum(1)
            routed = index_scores.masked_fill(~causal, -torch.finfo(index_scores.dtype).max)
            indices = routed.topk(effective_sparse_topk(self.config, s, block_size=1), dim=-1).indices
            mask = torch.zeros_like(routed, dtype=torch.bool).scatter(-1, indices, True) & causal
            probs = _masked_probs(scores, mask[:, None])
            out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
            if self.indexer_aux_loss_coef:
                # Stop gradients into the attention teacher, train the indexer
                # against the full causal head-averaged attention distribution.
                teacher = _masked_probs(scores.detach(), causal).mean(1)
                student = _masked_probs(index_scores, causal)
                kl = teacher * (teacher.clamp_min(1e-20).log() - student.clamp_min(1e-20).log())
                aux = self.indexer_aux_loss_coef * kl.sum(-1).mean()
            selected_mask = mask[:, None]
        out = self.output_gate(x, out.to(v.dtype))
        out = self.out_proj(out.transpose(1, 2).reshape(batch, t, -1))
        with torch.no_grad():
            if x.device.type != "xla" or getattr(self, "_collect_telemetry", False):
                entropy = -(probs * probs.clamp_min(1e-20).log()).sum(-1).mean()
                self.last_telemetry = {
                    "attn_entropy": _safe_float(entropy),
                    "selected_fraction": _safe_float(selected_mask.float().mean()),
                    "max_attn_logit": _safe_float(scores.masked_fill(~causal, -torch.inf).max()),
                }
            else:
                self.last_telemetry = {}
        extras = {"kv": base_kv, "v": v, "telemetry": self.last_telemetry}
        if self.mixer_type == "dsa" and self.config.dsa_share_indexer:
            extras["shared_indexer_logits"] = index_scores
        return out, aux, extras
