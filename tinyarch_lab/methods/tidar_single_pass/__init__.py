"""TiDAR single-pass structured causal+bidirectional mask and speculative acceptance (arXiv:2511.08923)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from tinyarch_lab.losses import compute_lm_loss
from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.norms import RMSNorm
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb


def config_overrides(config):
    return {"mixer": "gqa", "pe": "rope", "residual": "prenorm", "loop_mode": "none"}


def check(config):
    if config.residual != "prenorm" or config.loop_mode != "none":
        raise ValueError("tidar_single_pass requires residual='prenorm' and loop_mode='none'")
    if type(config.option("draft_len")) is not int or config.option("draft_len") < 1:
        raise ValueError("draft_len must be a positive integer")
    dw = config.option("diff_loss_weight")
    if not math.isfinite(dw) or dw < 0:
        raise ValueError("diff_loss_weight must be finite and nonnegative")


class TiDARAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_base)

    def forward(
        self, x: Tensor, *, attn_mask: Tensor | None = None, pos_ids: Tensor | None = None, shared_kv: Any = None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        draft_norm1 = None
        if isinstance(shared_kv, dict) and "draft_norm1" in shared_kv:
            draft_norm1 = shared_kv["draft_norm1"]
            attn_mask = shared_kv.get("attn_mask", attn_mask)
            pos_ids = shared_kv.get("pos_ids", pos_ids)
        t_ar = x.shape[1]
        x_full = torch.cat((x, draft_norm1), dim=1) if draft_norm1 is not None else x
        b, s, _ = x_full.shape
        q = self.q_norm(self.q_proj(x_full).reshape(b, s, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_full).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x_full).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if pos_ids is not None:
            cos, sin = self.rotary(s, device=x_full.device, dtype=q.dtype)
            cos = cos[pos_ids]
            sin = sin[pos_ids]
        else:
            cos, sin = self.rotary(s, device=x_full.device, dtype=q.dtype)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        if attn_mask is None:
            pos = torch.arange(s, device=x_full.device)
            mask = pos[None, :] <= pos[:, None]
        else:
            mask = attn_mask
        scores = scores.masked_fill(~mask, -torch.inf)
        probs = scores.softmax(dim=-1)
        out = self.out_proj((probs.to(v.dtype) @ v).transpose(1, 2).reshape(b, s, -1))
        extras: dict[str, Any] = {"v": v}
        if draft_norm1 is not None:
            ar_out, draft_out = out.split(t_ar, dim=1)
            extras["tidar_draft_out"] = draft_out
            return ar_out, x_full.new_zeros((), dtype=torch.float32), extras
        return out, x_full.new_zeros((), dtype=torch.float32), extras


def mixer(config, layer_idx):
    return TiDARAttention(config)


def build_tidar_mask(seq_len: int, draft_len: int, device) -> Tensor:
    """Return [2T, 2T] boolean mask: AR causal top-left, bidirectional draft blocks bottom-right."""
    pos = torch.arange(seq_len, device=device)
    ar_to_ar = pos[None, :] <= pos[:, None]
    ar_to_draft = torch.zeros((seq_len, seq_len), device=device, dtype=torch.bool)
    block_id = pos // max(1, draft_len)
    # Draft block b attends to all clean AR tokens strictly before block b's start.
    draft_to_ar = pos[None, :] < (block_id[:, None] * max(1, draft_len))
    draft_to_draft = block_id[:, None] == block_id[None, :]
    top = torch.cat((ar_to_ar, ar_to_draft), dim=1)
    bottom = torch.cat((draft_to_ar, draft_to_draft), dim=1)
    return torch.cat((top, bottom), dim=0)


class TiDARLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.mask_embed = nn.Parameter(torch.randn(config.d_model) * config.init_std)
        self.draft_len = int(config.option("draft_len"))
        self.diff_loss_weight = float(config.option("diff_loss_weight"))
        self._last_draft_hidden: Tensor | None = None
        self._draft_capture_box: list[Tensor | None] | None = None

    def _stack(
        self,
        embedded: Tensor,
        ids: Tensor,
        v_aug: Tensor | None,
        exec_mode: str | None,
        collect: bool,
        single_pass: bool = False,
        layer_indices: range | None = None,
        initial_bridges: dict[int, Tensor] | None = None,
        apply_backout: bool = True,
        extra_sources: list[Tensor] | None = None,
        terminal_kv_cache: Any = None,
        active_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        b, t, d = embedded.shape
        ar_hidden = embedded
        draft_hidden = self.mask_embed.to(embedded.dtype).view(1, 1, d).expand(b, t, d)
        pos = torch.arange(t, device=embedded.device)
        pos_ids = torch.cat((pos, pos), dim=0)
        tidar_mask = build_tidar_mask(t, self.draft_len, embedded.device)
        aux = embedded.new_zeros((), dtype=torch.float32)
        rms: list[float] = []
        telemetry: dict[str, Any] = {}
        for layer_idx, block in enumerate(self.blocks):
            draft_norm1 = block.norm1(draft_hidden)
            ar_hidden, blk_loss, m_extra = block(
                ar_hidden,
                token_ids=ids,
                shared_kv={"draft_norm1": draft_norm1, "attn_mask": tidar_mask, "pos_ids": pos_ids},
                exec_mode=exec_mode,
                step=0,
                embedded=embedded,
            )
            draft_attn = m_extra["tidar_draft_out"]
            draft_hidden = draft_hidden + block.dropout(draft_attn)
            f_out, f_loss = block.ffn(block.norm2(draft_hidden))
            draft_hidden = draft_hidden + block.dropout(f_out)
            aux = aux + blk_loss + f_loss
            if collect:
                telemetry[f"layer_{layer_idx}/step_0"] = dict(m_extra.get("telemetry", {}))
        return {
            "hidden": ar_hidden,
            "draft_hidden": draft_hidden,
            "aux": aux,
            "states": [],
            "midpoint": None,
            "rms": rms,
            "telemetry": telemetry,
            "exits": [],
            "halts": [],
        }

    def _encode(
        self,
        input_ids: Tensor,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
        *,
        prev_hidden: Tensor | None = None,
        terminal_kv_cache: Any = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        hidden, result = super()._encode(
            input_ids,
            exec_mode=exec_mode,
            collect_telemetry=collect_telemetry,
            prev_hidden=prev_hidden,
            terminal_kv_cache=terminal_kv_cache,
        )
        if self._draft_capture_box is not None:
            self._draft_capture_box.append(result.get("draft_hidden"))
        return hidden, result

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, **kwargs) -> dict[str, Any]:
        prev_box = self._draft_capture_box
        box: list[Tensor | None] = []
        self._draft_capture_box = box
        try:
            output = super().forward(input_ids, targets=targets, **kwargs)
        finally:
            self._draft_capture_box = prev_box
            self._last_draft_hidden = None
        draft_hidden = box[-1] if box else None
        if draft_hidden is not None:
            draft_logits = self._logits(draft_hidden, None)
            output["draft_logits"] = draft_logits
            if targets is not None and self.diff_loss_weight > 0:
                valid = targets.ne(-100).sum().clamp_min(1)
                diff_loss = (
                    compute_lm_loss(
                        draft_logits.float().reshape(-1, self.config.vocab_size),
                        targets.reshape(-1),
                        mode=self.config.lm_loss_mode,
                        alpha=self.config.lm_loss_alpha,
                        reduction="sum",
                    )
                    / valid
                )
                output["diff_loss"] = diff_loss
                output["aux_loss"] = output["aux_loss"] + self.diff_loss_weight * diff_loss
                output["loss"] = output["ce_loss"] + output["aux_loss"]
        return output

    @torch.no_grad()
    def speculative_accept(
        self, draft_tokens: Tensor, draft_probs: Tensor, target_probs: Tensor, uniform: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Verify K parallel draft tokens against AR target probabilities (TiDAR §3.3).

        Returns (accepted_count [B], bonus_or_resampled_token [B]).
        """
        b, k = draft_tokens.shape
        q_tok = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
        p_tok = target_probs[:, :k].gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        accept_prob = (p_tok / q_tok).clamp(max=1.0)
        u = torch.rand_like(accept_prob) if uniform is None else uniform
        accepted = u < accept_prob
        # First rejection position per batch item (k if all accepted).
        all_ok = accepted.all(dim=-1)
        first_rej = (~accepted).long().argmax(dim=-1)
        n_accept = torch.where(all_ok, torch.full_like(first_rej, k), first_rej)
        b_idx = torch.arange(b, device=draft_tokens.device)
        rej_pos = n_accept.clamp_max(max(0, k - 1))
        res_dist = (target_probs[b_idx, rej_pos] - draft_probs[b_idx, rej_pos]).clamp_min(0.0)
        res_sum = res_dist.sum(dim=-1, keepdim=True)
        res_dist = torch.where(res_sum > 1e-12, res_dist / res_sum.clamp_min(1e-12), target_probs[b_idx, rej_pos])
        resampled = res_dist.argmax(dim=-1)
        if target_probs.shape[1] > k:
            bonus = target_probs[:, k].argmax(dim=-1)
            next_tok = torch.where(all_ok, bonus, resampled)
        else:
            next_tok = resampled
        return n_accept, next_tok


def init(model):
    freeze_unused_shell(model)


model = TiDARLM
