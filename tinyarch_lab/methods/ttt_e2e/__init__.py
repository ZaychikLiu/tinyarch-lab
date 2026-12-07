"""Bilevel end-to-end Test-Time Training (arXiv:2512.23675).

Adapts a fast residual MLP state across sequence chunks using the exact
next-token cross-entropy gradient from the shared LM head, propagating outer
gradients through the inner adaptation step.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.norms import _rms


def config_overrides(config):
    return {"residual": "prenorm", "loop_mode": "none"}


def check(config):
    if config.residual != "prenorm" or config.loop_mode != "none":
        raise ValueError("ttt_e2e requires residual='prenorm' and loop_mode='none'")
    if type(config.option("chunk_size")) is not int or config.option("chunk_size") < 2:
        raise ValueError("chunk_size must be an integer >= 2")
    if type(config.option("inner_steps")) is not int or config.option("inner_steps") < 1:
        raise ValueError("inner_steps must be a positive integer")
    if type(config.option("adapt_layers")) is not int or config.option("adapt_layers") != 1:
        raise ValueError("adapt_layers must be 1 in the single-layer ttt_e2e micro reference")
    lr = config.option("inner_lr")
    if not math.isfinite(lr) or lr < 0:
        raise ValueError("inner_lr must be finite and nonnegative")


class TTTE2ELM(ModularLM):
    """Single-layer fast residual MLP adaptation (adapt_layers=1) with exact chunk CE gradients."""

    def __init__(self, config):
        super().__init__(config)
        d_model = config.d_model
        d_fast = max(8, d_model // 2)
        self.fast_w1 = nn.Parameter(torch.randn(d_model, d_fast) * config.init_std)
        self.fast_w2 = nn.Parameter(torch.randn(d_fast, d_model) * config.init_std)
        self.fast_scale = nn.Parameter(torch.full((d_model,), 0.1))
        self.fast_scale._tinyarch_role = "gate_1d"
        self.ttt_chunk_size = config.option("chunk_size")
        self.ttt_inner_lr = float(config.option("inner_lr"))
        self.ttt_inner_steps = int(config.option("inner_steps"))

    def _chunk_ce_grads(
        self, norm_hc: Tensor, hc: Tensor, w1: Tensor, w2: Tensor, next_ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Exact closed-form bilevel gradient of chunk next-token CE w.r.t. (w1, w2)."""
        nh = norm_hc[:, :-1]
        pre = torch.bmm(nh, w1)
        fh = F.silu(pre)
        delta = torch.bmm(fh, w2) * self.fast_scale.float()
        pred_h = hc[:, :-1].float() + delta
        eps = self.config.norm_eps
        r_inv = torch.rsqrt(pred_h.square().mean(dim=-1, keepdim=True) + eps)
        y_rms = pred_h * r_inv
        fn_weight = getattr(self.final_norm, "weight", None)
        z = y_rms * fn_weight.float() if fn_weight is not None else y_rms
        logits = F.linear(
            z, self.lm_head.weight.float(), self.lm_head.bias.float() if self.lm_head.bias is not None else None
        )
        probs = logits.softmax(dim=-1)
        valid = next_ids.ne(-100)
        safe_ids = torch.where(valid, next_ids, 0)
        one_hot = torch.zeros_like(probs).scatter_(-1, safe_ids.unsqueeze(-1), 1.0)
        denom = valid.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1).to(probs.dtype)
        d_logits = ((probs - one_hot) * valid.unsqueeze(-1).to(probs.dtype)) / denom
        d_z = F.linear(d_logits, self.lm_head.weight.float().t())
        d_y = d_z * fn_weight.float() if fn_weight is not None else d_z
        d_pred_h = r_inv * (d_y - (d_y * y_rms).mean(dim=-1, keepdim=True) * y_rms)
        d_delta = d_pred_h * self.fast_scale.float()
        grad_w2 = torch.bmm(fh.transpose(1, 2), d_delta)
        d_fh = torch.bmm(d_delta, w2.transpose(1, 2))
        sig = pre.sigmoid()
        d_pre = d_fh * (sig * (1.0 + pre * (1.0 - sig)))
        grad_w1 = torch.bmm(nh.transpose(1, 2), d_pre)
        return grad_w1, grad_w2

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
        base = super()._stack(
            embedded,
            ids,
            v_aug,
            exec_mode,
            collect,
            single_pass=single_pass,
            layer_indices=layer_indices,
            initial_bridges=initial_bridges,
            apply_backout=apply_backout,
            extra_sources=extra_sources,
            terminal_kv_cache=terminal_kv_cache,
            active_mask=active_mask,
        )
        h_base = base["hidden"]
        b, t, _ = h_base.shape
        w1 = self.fast_w1.float().unsqueeze(0).expand(b, -1, -1)
        w2 = self.fast_w2.float().unsqueeze(0).expand(b, -1, -1)
        chunk = max(2, min(self.ttt_chunk_size, t)) if t >= 2 else 1
        outputs = []
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            hc = h_base[:, start:stop]
            norm_hc = _rms(hc.float(), self.config.norm_eps)
            delta = torch.bmm(F.silu(torch.bmm(norm_hc, w1)), w2) * self.fast_scale.float()
            outputs.append((hc.float() + delta).to(hc.dtype))
            if self.ttt_inner_lr > 0 and stop - start > 1:
                next_ids = ids[:, start + 1 : stop]
                for _ in range(self.ttt_inner_steps):
                    gw1, gw2 = self._chunk_ce_grads(norm_hc, hc, w1, w2, next_ids)
                    w1 = w1 - self.ttt_inner_lr * gw1
                    w2 = w2 - self.ttt_inner_lr * gw2
        base["hidden"] = torch.cat(outputs, dim=1) if outputs else h_base
        return base


def init(model):
    freeze_unused_shell(model)


model = TTTE2ELM
