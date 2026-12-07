"""Stem token-level reference with causal position decay and output-aware ranking."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models._utils import safe_autocast_disabled
from tinyarch_lab.models.mixers.attention import (
    StandardAttentionMixer,
    _apply_softcap,
    _expand_heads,
    build_alibi_bias,
)
from tinyarch_lab.models.mixers.modifiers import apply_xsa


def config_overrides(config):
    return {"mixer": "gqa", "layer_mixers": (), "sparse_topk": config.option("top_k")}


def check(config):
    top_k = config.option("top_k")
    beta = config.option("beta")
    decay = config.option("position_decay")
    sinks = config.option("sink_tokens")
    window = config.option("local_window")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(beta) not in (int, float) or not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if type(decay) not in (int, float) or not 0 < decay <= 1:
        raise ValueError("position_decay must be in (0, 1]")
    if type(sinks) is not int or sinks < 0:
        raise ValueError("sink_tokens must be a nonnegative integer")
    if type(window) is not int or window < 1:
        raise ValueError("local_window must be a positive integer")
    if (
        config.use_diff_attn_v2
        or config.use_softdelta
        or config.paired_heads
        or config.talking_heads
        or config.learnable_sink
        or config.dynamic_sink
        or getattr(config, "use_flashbias", False)
        or config.kv_quant_mode != "none"
        or config.continuous_softmax
        or config.attn_beta_max_scale != 1
    ):
        raise ValueError("Stem requires standard scaled dot-product attention scores")


class StemSparseAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        super().__init__(config, layer, "gqa", config.pe)
        self.top_k = config.option("top_k")
        self.beta = config.option("beta")
        self.position_decay = config.option("position_decay")
        self.sink_tokens = config.option("sink_tokens")
        self.local_window = config.option("local_window")

    def position_budget(self, positions: Tensor) -> Tensor:
        """Return the per-query top-k budget for zero-based positions."""
        context = self.config.seq_len
        if self.top_k >= context:
            return torch.full_like(positions, self.top_k)
        # The configured horizon keeps a prefix's budget invariant to suffix length.
        fraction = (positions + 1).float().div(context).clamp_max(1)
        return (self.top_k * (1 - (1 - self.position_decay) * fraction)).floor().long().clamp_min(1)

    def selection_mask(self, scores: Tensor, values: Tensor, query_positions: Tensor | None = None) -> Tensor:
        """Select [B,H,T,S] support from [B,H,T,S] scores and [B,H,S,D] values."""
        queries, keys = scores.shape[-2:]
        key_positions = torch.arange(keys, device=scores.device)
        if query_positions is None:
            query_positions = torch.arange(keys - queries, keys, device=scores.device)
        lag = query_positions[:, None] - key_positions
        causal = lag >= 0
        mandatory = causal & ((key_positions < self.sink_tokens) | (lag < self.local_window))
        if self.top_k >= self.config.seq_len:
            return causal.expand_as(scores)
        candidates = causal & ~mandatory
        # Stem §2.2, Eq. 7 boosts large values without penalizing weak values.
        value_bonus = values.float().norm(dim=-1).clamp_min(1).log().unsqueeze(-2)
        metric = scores.float() + self.beta * value_bonus
        metric = metric.masked_fill(~candidates, -torch.inf)
        order = metric.argsort(dim=-1, descending=True, stable=True)
        budget = self.position_budget(query_positions)
        take = (key_positions < budget[:, None]).expand_as(order)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, order, take)
        return mandatory | (selected & candidates)

    def _attend(self, x, q, k, v, r=None):
        queries, keys = q.shape[-2], k.shape[-2]
        if queries > keys:
            raise ValueError("Query length cannot exceed key/value length")
        if self.top_k >= self.config.seq_len:
            return super()._attend(x, q, k, v, r=r)
        with safe_autocast_disabled(x.device.type):
            k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, keys, x.device, torch.float32)[..., -queries:, :]
            scores = _apply_softcap(scores, self.config)
            selected = self.selection_mask(scores.detach(), v.detach())
            weights = scores.masked_fill(~selected, -torch.inf).softmax(-1)
            out = F.dropout(weights, self.config.dropout, self.training) @ v.float()
            if self.config.use_xsa:
                out = apply_xsa(out, v[..., -queries:, :].float())
        return out.to(x.dtype)


def mixer(config, layer):
    return StemSparseAttention(config, layer)


HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
