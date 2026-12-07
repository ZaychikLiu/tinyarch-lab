"""Linear Knocking-Heads Attention with grouped-query projections.

KHA §3.2 gives Q, K and V separate feature transforms, each shared across
its heads. Here the transforms follow the base mixer's head normalization
and precede positional encoding. The cache stores transformed compact K/V.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer, _expand_heads


class KnockingHeadsAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        super().__init__(config, layer, "gqa", config.pe)
        self.epsilon = float(config.option("epsilon"))
        self.q_mix = nn.Parameter(torch.zeros(self.head_dim, self.head_dim))
        self.k_mix = nn.Parameter(torch.zeros(self.head_dim, self.head_dim))
        self.v_mix = nn.Parameter(torch.zeros(self.head_dim, self.head_dim))

    def knock(self, x: Tensor, mix: Tensor) -> Tensor:
        """Apply the same identity-initialized feature map to every head."""
        return x + self.epsilon * (x @ mix.to(x.dtype))

    def _finalize_qkv(self, q: Tensor, k: Tensor, v: Tensor, *, has_shared_kv: bool = False):
        q = self.knock(q, self.q_mix)
        if not has_shared_kv:
            k = self.knock(k, self.k_mix)
            v = self.knock(v, self.v_mix)
        return super()._finalize_qkv(q, k, v, has_shared_kv=has_shared_kv)

    def project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return transformed Q/K/V with compact K/V expanded to query heads."""
        q, k, v = self._project(x)
        return q, _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)


config_overrides = {"mixer": "gqa"}


def check(config):
    epsilon = config.option("epsilon")
    if type(epsilon) not in (float, int) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if config.use_diff_attn_v2 and config.diff_attn_v2_mode == "published":
        raise ValueError("Knocking-Heads requires exactly one query projection per head")


def mixer(config, layer):
    return KnockingHeadsAttention(config, layer)


HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
