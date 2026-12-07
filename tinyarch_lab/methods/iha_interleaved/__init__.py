"""Full-window IHA with the paper's token-major causal interleaving."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.mixers.attention import _apply_position, _build_qk_norm, _heads, _rope


class InterleavedHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads, self.n_kv_heads = config.n_heads, config.n_kv_heads
        self.head_dim = config.head_dim
        self.pseudo_heads = config.option("pseudo_heads")
        self.dropout = config.dropout
        heads, kv_heads, pseudo = self.n_heads, self.n_kv_heads, self.pseudo_heads
        width, kv_width = heads * self.head_dim, kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, width, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = (
            _build_qk_norm(config, self.head_dim) if config.qk_norm and not config.key_norm_only else nn.Identity()
        )
        self.k_norm = _build_qk_norm(config, self.head_dim) if config.qk_norm or config.key_norm_only else nn.Identity()
        self.v_norm = _build_qk_norm(config, self.head_dim) if config.v_norm else nn.Identity()
        self.rotary = _rope(config, self.head_dim, config.pe)

        self.q_mix = nn.Parameter(torch.empty(heads, pseudo, heads))
        self.k_mix = nn.Parameter(torch.empty(heads, pseudo, kv_heads))
        self.v_mix = nn.Parameter(torch.empty(heads, pseudo, kv_heads))
        self.out_mix = nn.Parameter(torch.empty(heads, heads, pseudo))
        for weight in (self.q_mix, self.k_mix, self.v_mix):
            nn.init.normal_(weight, std=1 / math.sqrt(weight.shape[-1]))
        nn.init.normal_(self.out_mix, std=1 / math.sqrt(heads * pseudo))

    @staticmethod
    def interleave(x: Tensor, weight: Tensor) -> Tensor:
        """Mix [B, in_head, T, D] into [B, out_head, T * P, D]."""
        mixed = torch.einsum("bntd,hpn->bhtpd", x, weight)
        return mixed.flatten(2, 3)

    def forward(self, x: Tensor):
        batch, tokens, _ = x.shape
        q = self.q_norm(_heads(self.q_proj(x), self.n_heads))
        k = self.k_norm(_heads(self.k_proj(x), self.n_kv_heads))
        v = self.v_norm(_heads(self.v_proj(x), self.n_kv_heads))
        q = self.interleave(q, self.q_mix)
        k = self.interleave(k, self.k_mix)
        v = self.interleave(v, self.v_mix)
        q, k = _apply_position(self.rotary, q, k)

        # A pseudo-query at t*P+p sees earlier tokens and pseudo-steps <= p at t.
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.reshape(batch, self.n_heads, tokens, self.pseudo_heads, self.head_dim)
        collapsed = torch.einsum("bhtpd,ohp->btod", attended, self.out_mix)
        return self.out_proj(collapsed.flatten(2)), x.new_zeros(()), {}


config_overrides = {"mixer": "gqa"}


def check(config):
    pseudo = config.option("pseudo_heads")
    if type(pseudo) is not int or pseudo < 1:
        raise ValueError("pseudo_heads must be a positive integer")
    if config.pe not in ("rope", "nope"):
        raise ValueError("IHA supports RoPE and NoPE at the interleaved positions")


def mixer(config, layer):
    return InterleavedHeadAttention(config)


HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
