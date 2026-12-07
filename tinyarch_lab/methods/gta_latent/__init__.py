"""Grouped-head Latent Attention with a K + C mixer-level decode cache.

Heads in a QK group share one attention map. Each head projects its group's
latent values using a distinct matrix and applies a gate from the query token.
The absorbed path contracts attention with latents before projecting to heads.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models._utils import safe_autocast_disabled
from tinyarch_lab.models.mixers.attention import (
    _apply_softcap,
    _build_qk_norm,
    _expand_heads,
    _heads,
    _rope,
)
from tinyarch_lab.models.pe import apply_rotary_emb


class GroupedHeadLatentAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_heads, self.n_groups = config.n_heads, config.n_kv_heads
        self.head_dim = config.head_dim
        self.latent_dim = config.option("latent_dim") or self.head_dim
        self.latent_groups = config.option("latent_groups")
        self.absorbed = config.option("absorbed")
        width, qk_width = self.n_heads * self.head_dim, self.n_groups * self.head_dim
        self.q_proj = nn.Linear(config.d_model, qk_width, bias=False)
        self.k_proj = nn.Linear(config.d_model, qk_width, bias=False)
        self.latent_proj = nn.Linear(config.d_model, self.latent_groups * self.latent_dim, bias=False)
        self.gate_proj = nn.Linear(config.d_model, width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = (
            _build_qk_norm(config, self.head_dim) if config.qk_norm and not config.key_norm_only else nn.Identity()
        )
        self.k_norm = _build_qk_norm(config, self.head_dim) if config.qk_norm or config.key_norm_only else nn.Identity()
        self.rotary = _rope(config, self.head_dim, config.pe)

        self.value_up = nn.Parameter(torch.empty(self.n_heads, self.latent_dim, self.head_dim))
        nn.init.normal_(self.value_up, std=config.init_std)
        with torch.no_grad():
            local_head = torch.arange(self.n_heads) % (self.n_heads // self.latent_groups)
            channel = torch.arange(self.head_dim)
            source = (local_head[:, None] * self.head_dim + channel) % self.latent_dim
            direct = torch.arange(self.latent_dim)[None, :, None] == source[:, None, :]
            self.value_up.add_(direct.to(self.value_up.dtype))

    @staticmethod
    def cache_bytes(cache: tuple[Tensor, Tensor]) -> int:
        """Count bytes of the projected keys and latent values."""
        return sum(tensor.numel() * tensor.element_size() for tensor in cache)

    def forward(self, x: Tensor, *, cache: tuple[Tensor, Tensor] | None = None, absorbed: bool | None = None):
        """Return the output and updated K [B,G,S,D], C [B,Gc,S,R] cache."""
        batch, tokens, _ = x.shape
        if tokens == 0:
            raise ValueError("GTA requires at least one query token")
        q = self.q_norm(_heads(self.q_proj(x), self.n_groups))
        k = self.k_norm(_heads(self.k_proj(x), self.n_groups))
        c = _heads(self.latent_proj(x), self.latent_groups)
        prefix = 0
        if cache is not None:
            past_k, past_c = cache
            prefix = past_k.shape[-2]
            if past_k.shape != (batch, self.n_groups, prefix, self.head_dim) or past_c.shape != (
                batch,
                self.latent_groups,
                prefix,
                self.latent_dim,
            ):
                raise ValueError("GTA cache has incompatible key or latent dimensions")
        if self.rotary is not None:
            cos, sin = self.rotary(prefix + tokens, device=q.device, dtype=q.dtype)
            q = apply_rotary_emb(q, cos[prefix:], sin[prefix:])
            k = apply_rotary_emb(k, cos[prefix:], sin[prefix:])
        if cache is not None:
            k = torch.cat((past_k, k), dim=-2)
            c = torch.cat((past_c, c), dim=-2)

        if absorbed is None:
            absorbed = self.absorbed
        score_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
        with safe_autocast_disabled(x.device.type):
            scores = q.to(score_dtype) @ k.to(score_dtype).transpose(-2, -1)
            scores = _apply_softcap(scores / math.sqrt(self.head_dim), self.config)
            row = torch.arange(tokens, device=x.device) + prefix
            col = torch.arange(prefix + tokens, device=x.device)
            scores = scores.masked_fill(col[None, :] > row[:, None], -torch.inf)
            attention = F.dropout(scores.softmax(-1), self.config.dropout, self.training)

            latents = _expand_heads(c.to(score_dtype), self.n_groups)
            weights = self.value_up.to(score_dtype).reshape(self.n_groups, -1, self.latent_dim, self.head_dim)
            if absorbed:
                out = torch.einsum("bgtr,ghrd->bgthd", attention @ latents, weights)
            else:
                values = torch.einsum("bgsr,ghrd->bghsd", latents, weights)
                out = torch.einsum("bgts,bghsd->bgthd", attention, values)

        gate = self.gate_proj(x).sigmoid()
        out = out.transpose(1, 2).reshape(batch, tokens, -1).to(gate.dtype)
        return self.out_proj(out * gate), x.new_zeros(()), {"kv": (k, c)}


config_overrides = {"mixer": "gqa"}


def check(config):
    dim, groups = config.option("latent_dim"), config.option("latent_groups")
    if type(dim) is not int or (dim != 0 and dim < config.head_dim):
        raise ValueError("latent_dim must be zero (head_dim) or at least head_dim")
    if type(groups) is not int or groups < 1 or config.n_kv_heads % groups:
        raise ValueError("latent_groups must divide the number of QK groups (n_kv_heads)")
    if type(config.option("absorbed")) is not bool:
        raise ValueError("absorbed must be a boolean")
    if config.pe not in ("rope", "nope"):
        raise ValueError("GTA supports RoPE and NoPE for cached keys")


def mixer(config, layer):
    return GroupedHeadLatentAttention(config)


HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
