"""MoLT-R and MoLT-KV from arXiv:2611.34923, §§3.1–3.5.

In KV feedback traversals, each token reads all previous blocks of projected
prior-loop memory and its own current-loop depth K/V. A block size of one
recovers the paper's token-strict prefix. In R, the recurrence carries the
normalized residual and same-position K/V from every preceding-loop layer.
The two forms use one softmax over the visible sequence and depth sources.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from tinyarch_lab.losses import apply_softcap, compute_lm_loss, output_z_loss
from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["MoLTCache", "MoLTStrictPrefix", "check", "config_overrides", "init", "model"]
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.norms import _rms
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb


def config_overrides(config):
    return {
        "mixer": "gqa",
        "residual": "prenorm",
        "loop_mode": "fixed_recursive",
        "loop_prelude_layers": 0,
        "loop_coda_layers": 0,
        "loop_repeats": config.option("loops"),
        "loop_block_coarsen": config.option("block_size"),
    }


def check(config):
    if config.option("variant") not in ("kv", "r"):
        raise ValueError("MoLT variant must be 'kv' or 'r'")
    if type(config.option("loops")) is not int or config.option("loops") < 2:
        raise ValueError("MoLT requires at least two traversals")
    if type(config.option("block_size")) is not int or config.option("block_size") < 1:
        raise ValueError("MoLT block_size must be a positive integer")
    if config.option("variant") == "r" and config.option("block_size") != 1:
        raise ValueError("Block-coarsened prefix memory is available for MoLT-KV")
    if (config.loop_mode, config.loop_prelude_layers, config.loop_coda_layers, config.residual) != (
        "fixed_recursive",
        0,
        0,
        "prenorm",
    ):
        raise ValueError("MoLT requires repeated full-stack pre-norm traversals")
    if config.pe not in ("rope", "nope"):
        raise ValueError("MoLT supports RoPE and NoPE")
    if (
        config.memory_aug != "none"
        or config.use_ngram_memory
        or config.use_smear
        or config.canon_abcd
        or config.canon_embed
        or config.canon_readout
        or config.ar_continuous_hidden
        or config.use_mtp_heads
        or config.use_cplm_head
        or config.ffn == "conv_swiglu"
        or config.conv_on_mlp_out
    ):
        raise ValueError("MoLT uses a token-local embedding, FFN and prediction head")
    if (
        config.use_hnet_chunk
        or config.use_backout
        or config.use_sps_stream
        or config.loop_iter_adaln
        or config.loopres_window
        or config.alf_feedback
        or config.loop_final_mixture_branches != 1
    ):
        raise ValueError("MoLT owns cross-traversal state and residual routing")


def strict_prefix_mask(query_positions: Tensor, key_positions: Tensor, block_size: int = 1) -> Tensor:
    """Return the [Tq,Tk] visibility of complete blocks before each query."""
    return key_positions[None, :] // block_size < query_positions[:, None] // block_size


KV = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class MoLTCache:
    """Per-layer projected prefix memory. Tensors use [B,Hkv,T,Dh] layout."""

    layers: tuple[KV, ...]

    @property
    def length(self) -> int:
        return int(self.layers[0][0].shape[-2])


class HeadRMSNorm(nn.Module):
    def __init__(self, heads: int, width: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(heads, 1, width))
        self.weight._tinyarch_role = "norm_1d"
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps) * self.weight.to(x.dtype)


class MoLAttention(nn.Module):
    def __init__(self, config, *, restart: bool):
        super().__init__()
        d_model, self.head_dim = config.d_model, config.head_dim
        self.heads, self.kv_heads = config.n_heads, config.n_kv_heads
        self.groups = self.heads // self.kv_heads
        self.eps = config.norm_eps
        self.q_proj = nn.Linear(d_model, self.heads * self.head_dim, bias=False)
        self.local_kv = nn.Linear(d_model, 2 * self.kv_heads * self.head_dim, bias=False)
        self.memory_kv = nn.Linear(d_model, 2 * self.kv_heads * self.head_dim, bias=False) if restart else None
        affine_norm = config.qk_norm and not config.qk_norm_param_free
        self.q_norm = HeadRMSNorm(self.heads, self.head_dim, self.eps) if affine_norm else None
        self.k_norm = HeadRMSNorm(self.kv_heads, self.head_dim, self.eps) if affine_norm else None
        self.memory_k_norm = HeadRMSNorm(self.kv_heads, self.head_dim, self.eps) if affine_norm and restart else None
        self.qk_norm = config.qk_norm
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_base) if config.pe == "rope" else None
        self.out_proj = nn.Linear(self.heads * self.head_dim, d_model, bias=False)
        if config.zero_init_residual:
            nn.init.zeros_(self.out_proj.weight)

    def _rotate(self, x: Tensor, norm: nn.Module | None, offset: int) -> Tensor:
        if self.qk_norm:
            x = norm(x) if norm is not None else _rms(x, self.eps)
        if self.rotary is not None:
            cos, sin = self.rotary(x.shape[-2], device=x.device, dtype=x.dtype, offset=offset)
            x = apply_rotary_emb(x, cos, sin)
        return x

    def _kv(self, projection, norm, x: Tensor, offset: int) -> KV:
        k, v = projection(x).chunk(2, dim=-1)
        k = k.unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        v = v.unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        return self._rotate(k, norm, offset), v

    def project_memory(self, normalized: Tensor, offset: int) -> KV:
        """Project normalized preceding-traversal output into this layer's memory."""
        return self._kv(self.memory_kv, self.memory_k_norm, normalized, offset)

    def forward(
        self,
        x: Tensor,
        depth: tuple[KV, ...],
        *,
        memory: Tensor | None,
        cached: KV | None,
        offset: int,
        restart: bool,
        block_size: int,
    ) -> tuple[Tensor, KV]:
        q = self.q_proj(x).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        q = self._rotate(q, self.q_norm, offset)
        own = self._kv(self.local_kv, self.k_norm, x, offset)
        if cached is not None:
            seq_k, seq_v = cached
        elif memory is not None:
            seq_k, seq_v = self.project_memory(memory, 0)
        else:
            seq_k, seq_v = own
        query_pos = torch.arange(offset, offset + q.shape[-2], device=x.device)
        key_pos = torch.arange(seq_k.shape[-2], device=x.device)
        if restart:
            width = block_size if memory is not None or cached is not None else 1
            allowed = strict_prefix_mask(query_pos, key_pos, width)
            depth = (*depth, own)
        else:
            allowed = key_pos[None, :] <= query_pos[:, None]
        seq_k = seq_k.repeat_interleave(self.groups, dim=1)
        seq_v = seq_v.repeat_interleave(self.groups, dim=1)
        scale = self.head_dim**-0.5
        seq_scores = (q @ seq_k.transpose(-2, -1)).float() * scale
        seq_scores = seq_scores.masked_fill(~allowed, -torch.inf)
        if depth:
            depth_k = torch.stack([kv[0] for kv in depth], dim=-2).repeat_interleave(self.groups, dim=1)
            depth_v = torch.stack([kv[1] for kv in depth], dim=-2).repeat_interleave(self.groups, dim=1)
            depth_scores = (q.unsqueeze(-2) @ depth_k.transpose(-2, -1)).squeeze(-2).float() * scale
            joint = torch.cat((seq_scores, depth_scores), dim=-1).softmax(dim=-1)
            seq_p, depth_p = joint.split((seq_k.shape[-2], len(depth)), dim=-1)
            read = seq_p.to(seq_v.dtype) @ seq_v
            read = read + (depth_p.to(depth_v.dtype).unsqueeze(-2) @ depth_v).squeeze(-2)
        else:
            read = seq_scores.softmax(dim=-1).to(seq_v.dtype) @ seq_v
        return self.out_proj(read.transpose(1, 2).flatten(-2)), own


class MoLTBlock(nn.Module):
    def __init__(self, base, config, *, restart: bool):
        super().__init__()
        self.mixer = MoLAttention(config, restart=restart)
        self.ffn, self.norm1, self.norm2, self.dropout = base.ffn, base.norm1, base.norm2, base.dropout
        self.restart = restart
        self.block_size = config.option("block_size")

    def forward(
        self,
        x: Tensor,
        ids: Tensor,
        depth: tuple[KV, ...],
        *,
        memory: Tensor | None,
        cached: KV | None,
        offset: int,
        step: int,
    ) -> tuple[Tensor, KV, Tensor]:
        out, own = self.mixer(
            self.norm1(x),
            depth,
            memory=memory,
            cached=cached,
            offset=offset,
            restart=self.restart,
            block_size=self.block_size,
        )
        x = x + self.dropout(out)
        out, loss = self.ffn(self.norm2(x), token_ids=ids, step=step)
        return x + self.dropout(out), own, loss


class MoLTStrictPrefix(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.variant = config.option("variant")
        self.num_loops = config.option("loops")
        self.blocks = nn.ModuleList(MoLTBlock(base, config, restart=self.variant == "kv") for base in self.blocks)

    def _traverse(
        self,
        x: Tensor,
        ids: Tensor,
        step: int,
        *,
        memory: Tensor | None = None,
        prev_depth: tuple[KV, ...] = (),
        cache: MoLTCache | None = None,
        collect: bool = False,
    ) -> tuple[Tensor, tuple[KV, ...], Tensor, list[Tensor]]:
        depth: list[KV] = []
        rms = []
        aux = x.new_zeros((), dtype=torch.float32)
        offset = cache.length if cache is not None else 0
        for i, layer in enumerate(self.blocks):
            kwargs = dict(
                memory=memory, cached=cache.layers[i] if cache is not None else None, offset=offset, step=step
            )
            sources = (*depth, *prev_depth)
            if self._activation_checkpointing and self.training and torch.is_grad_enabled():
                x, own, loss = checkpoint(layer, x, ids, sources, use_reentrant=False, **kwargs)
            else:
                x, own, loss = layer(x, ids, sources, **kwargs)
            depth.append(own)
            aux = aux + loss
            if collect:
                rms.append(x.detach().float().square().mean().sqrt())
        return x, tuple(depth), aux, rms

    def _stack(
        self,
        embedded,
        ids,
        v_aug,
        exec_mode,
        collect,
        single_pass=False,
        layer_indices=None,
        initial_bridges=None,
        apply_backout=True,
        extra_sources=None,
        terminal_kv_cache=None,
        active_mask=None,
    ):
        if v_aug is not None or extra_sources is not None or terminal_kv_cache is not None:
            raise ValueError("MoLT reads context only from its own sequence and depth K/V")
        normalized = None
        prev_depth: tuple[KV, ...] = ()
        aux = embedded.new_zeros((), dtype=torch.float32)
        exits, rms = [], []
        for step in range(self.num_loops):
            carry = self.variant == "r" and normalized is not None
            x, depth, loss, layer_rms = self._traverse(
                normalized if carry else embedded,
                ids,
                step,
                memory=None if carry else normalized,
                prev_depth=prev_depth,
                collect=collect,
            )
            normalized = self.final_norm(x)
            if self.variant == "r":
                prev_depth = depth
            exits.append(normalized)
            aux = aux + loss
            rms.extend(layer_rms)
        return {"hidden": x, "exits": exits, "aux": aux / self.num_loops, "rms": rms, "telemetry": {}, "states": []}

    def _readout(self, normalized: Tensor) -> Tensor:
        return apply_softcap(self.lm_head(normalized), self.config.logit_softcap, self.config.softcap_mode)

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
        cu_seqlens: Tensor | None = None,
        prev_hidden: Tensor | None = None,
        terminal_kv_cache=None,
    ) -> dict:
        if prev_hidden is not None or terminal_kv_cache is not None:
            raise ValueError("Use decode_step with a MoLTCache for cached MoLT-KV decoding")
        if cu_seqlens is not None:
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)
        _, result = self._encode(
            input_ids, exec_mode, collect_telemetry, prev_hidden=prev_hidden, terminal_kv_cache=terminal_kv_cache
        )
        exits = result["exits"]
        logits = self._readout(exits[-1])
        aux, ce = result["aux"], None
        if targets is not None:
            flat_targets = targets.reshape(-1)
            valid = flat_targets.ne(-100).sum().clamp_min(1)
            predictions = [self._readout(h) for h in exits[:-1]] + [logits]
            losses = [
                compute_lm_loss(
                    pred.float().reshape(-1, self.config.vocab_size),
                    flat_targets,
                    mode=self.config.lm_loss_mode,
                    alpha=self.config.lm_loss_alpha,
                    reduction="sum",
                    stable_cancellation=self.config.stable_ce_cancellation_fix,
                )
                / valid
                for pred in predictions
            ]
            ce = sum(losses) / self.num_loops
            if self.config.lm_z_loss_coef > 0:
                aux = aux + self.config.lm_z_loss_coef * output_z_loss(logits, targets)
        return {
            "logits": logits,
            "loss": ce + aux if ce is not None else None,
            "ce_loss": ce,
            "token_ce_loss": None,
            "aux_loss": aux,
            "telemetry": result["telemetry"],
            "hidden_rms": result["rms"],
            "final_states": result["states"],
        }

    @torch.no_grad()
    def decode_step(self, input_ids: Tensor, cache: MoLTCache | None = None) -> tuple[Tensor, MoLTCache]:
        """Consume one token with one shared-stack traversal and append its memory."""
        if self.variant != "kv":
            raise ValueError("Single-traversal decoding requires MoLT-KV")
        if input_ids.ndim != 2 or input_ids.shape[1] != 1:
            raise ValueError("MoLT-KV decode_step requires input_ids shaped [batch, 1]")
        x = self.token_embedding(input_ids)
        x, _, _, _ = self._traverse(x, input_ids, self.num_loops - 1, cache=cache)
        normalized = self.final_norm(x)
        offset = cache.length if cache is not None else 0
        layers = tuple(layer.mixer.project_memory(normalized, offset) for layer in self.blocks)
        if cache is not None:
            layers = tuple(
                (torch.cat((past_k, k), dim=-2), torch.cat((past_v, v), dim=-2))
                for (past_k, past_v), (k, v) in zip(cache.layers, layers)
            )
        return self._readout(normalized), MoLTCache(layers)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor) -> tuple[Tensor, MoLTCache]:
        """Construct parallel fixed-loop prompt memory for single-traversal continuation."""
        if self.variant != "kv":
            raise ValueError("Single-traversal decoding requires MoLT-KV")
        _, result = self._encode(input_ids)
        normalized = result["exits"][-1]
        layers = tuple(layer.mixer.project_memory(normalized, 0) for layer in self.blocks)
        return self._readout(normalized), MoLTCache(layers)


model = MoLTStrictPrefix
