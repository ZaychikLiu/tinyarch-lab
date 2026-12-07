"""2-Simplicial Attention (arXiv:2507.02754): trilinear Q*K1*K2 scoring + bilinear V1*V2 aggregation."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.norms import RMSNorm
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb


def config_overrides(config):
    return {"pe": "rope"}


def check(config):
    for k in ("window_1", "window_2"):
        if type(config.option(k)) is not int or config.option(k) < 1:
            raise ValueError(f"{k} must be a positive integer")


class Simplicial2Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.w1 = int(config.option("window_1"))
        self.w2 = int(config.option("window_2"))

        width = self.n_heads * self.head_dim
        kv_width = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, width, bias=False)
        self.k1_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.k2_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v1_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v2_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k1_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k2_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.rot1 = RotaryEmbedding(self.head_dim, config.rope_base)
        self.rot2 = RotaryEmbedding(self.head_dim, config.rope_base * 1.5)

    def _windowed(self, z: Tensor, w: int) -> Tensor:
        # [B, H, T, D] -> [B, H, T, w, D] containing [i - w + 1 .. i] without unfold_backward.
        b, h, t, d = z.shape
        z_pad = F.pad(z, (0, 0, 1, 0))
        pos = torch.arange(t, device=z.device)
        off = torch.arange(-(w - 1), 1, device=z.device)
        idx = (pos[:, None] + off[None, :] + 1).clamp_min(0).reshape(-1)
        return z_pad.index_select(2, idx).reshape(b, h, t, w, d)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, dict]:
        b, t, _ = x.shape
        h, hkv, d = self.n_heads, self.n_kv_heads, self.head_dim
        rep = h // hkv

        q = self.q_norm(self.q_proj(x).reshape(b, t, h, d).transpose(1, 2))
        k1 = self.k1_norm(self.k1_proj(x).reshape(b, t, hkv, d).transpose(1, 2))
        k2 = self.k2_norm(self.k2_proj(x).reshape(b, t, hkv, d).transpose(1, 2))
        v1 = self.v1_proj(x).reshape(b, t, hkv, d).transpose(1, 2)
        v2 = self.v2_proj(x).reshape(b, t, hkv, d).transpose(1, 2)

        cos1, sin1 = self.rot1(t, device=x.device, dtype=q.dtype)
        cos2, sin2 = self.rot2(t, device=x.device, dtype=q.dtype)
        q = apply_rotary_emb(q, cos1, sin1)
        k1 = apply_rotary_emb(k1, cos1, sin1).repeat_interleave(rep, dim=1)
        k2 = apply_rotary_emb(k2, cos2, sin2).repeat_interleave(rep, dim=1)
        v1_exp = v1.repeat_interleave(rep, dim=1)
        v2_exp = v2.repeat_interleave(rep, dim=1)

        w1 = min(self.w1, max(1, t))
        w2 = min(self.w2, max(1, t))
        k1_win = self._windowed(k1, w1)
        k2_win = self._windowed(k2, w2)
        v1_win = self._windowed(v1_exp, w1)
        v2_win = self._windowed(v2_exp, w2)

        # Trilinear score: S_{i, j, k} = sum_d (q_i * k1_j * k2_k) / sqrt(d)
        qk1 = q.unsqueeze(-2) * k1_win
        scores = torch.matmul(qk1.float(), k2_win.float().transpose(-1, -2)) / math.sqrt(d)

        pos = torch.arange(t, device=x.device)
        valid1 = (pos[:, None] + torch.arange(-(w1 - 1), 1, device=x.device)[None, :]) >= 0
        valid2 = (pos[:, None] + torch.arange(-(w2 - 1), 1, device=x.device)[None, :]) >= 0
        valid = valid1.unsqueeze(-1) & valid2.unsqueeze(-2)
        scores = scores.masked_fill(~valid[None, None], -torch.inf)
        probs = scores.flatten(-2).softmax(dim=-1).reshape_as(scores).to(v1_exp.dtype)

        # Bilinear value aggregation: sum_{j, k} P_{i, j, k} * (v1_j * v2_k)
        pv2 = torch.matmul(probs, v2_win)
        out = (v1_win * pv2).sum(dim=-2)
        out = self.out_proj(out.transpose(1, 2).reshape(b, t, -1))
        return out, x.new_zeros((), dtype=torch.float32), {"v": v1}


def mixer(config, layer_idx):
    return Simplicial2Attention(config)


def init(model):
    freeze_unused_shell(model)
