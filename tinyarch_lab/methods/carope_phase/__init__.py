"""Context-aware rotary frequencies accumulated along each causal prefix."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.mixers.attention import _expand_heads, _heads
from tinyarch_lab.models.pe import apply_rotary_emb


class CARoPEAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        dim = config.head_dim
        self.rotary_dim = dim // 2 * 2
        self.q_proj = nn.Linear(config.d_model, self.n_heads * dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * dim, config.d_model, bias=False)
        self.frequency_proj = nn.Linear(config.d_model, self.n_heads)

        # Invert the paper's squash to start at the ordinary fixed RoPE base.
        target = math.expm1(2 * math.log(config.rope_base) / self.rotary_dim)
        nn.init.zeros_(self.frequency_proj.weight)
        nn.init.constant_(self.frequency_proj.bias, target + math.log(-math.expm1(-target)))

    def base_frequencies(self, x):
        raw = self.frequency_proj(x).transpose(1, 2)
        if raw.dtype in (torch.float16, torch.bfloat16):
            raw = raw.float()
        eps = torch.finfo(raw.dtype).eps
        return (1 + F.softplus(raw)).reciprocal().clamp(eps, 1 - eps)

    def phases(self, x):
        base = self.base_frequencies(x)
        powers = torch.arange(self.rotary_dim // 2, device=x.device)
        return base.unsqueeze(-1).pow(powers).cumsum(dim=-2)

    def forward(self, x):
        phase = self.phases(x).repeat_interleave(2, dim=-1)
        cos, sin = phase.cos(), phase.sin()
        q = _heads(self.q_proj(x), self.n_heads)
        k = _expand_heads(_heads(self.k_proj(x), self.n_kv_heads), self.n_heads)
        v = _expand_heads(_heads(self.v_proj(x), self.n_kv_heads), self.n_heads)
        # K must be expanded before rotation because each query head has its own phase.
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).flatten(-2)), x.new_zeros(()), {}


def mixer(config, layer):
    return CARoPEAttention(config)


def init(model):
    freeze_unused_shell(model)


def check(config):
    if config.head_dim < 4 or not math.isfinite(config.rope_base) or config.rope_base <= 1:
        raise ValueError("CARoPE requires at least two rotary pairs and a RoPE base above one")


config_overrides = {"mixer": "gqa", "pe": "rope"}
HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
