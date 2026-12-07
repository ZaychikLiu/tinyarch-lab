"""SLA2: learnable sparse-vs-linear attention router with STE QAT hook (arXiv:2602.12675)."""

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
    for k in ("sparse_block_size", "sparse_topk"):
        if type(config.option(k)) is not int or config.option(k) < 1:
            raise ValueError(f"{k} must be a positive integer")
    qb = config.option("qat_bits")
    if type(qb) is not int or qb not in (0, 4, 8):
        raise ValueError("qat_bits must be 0, 4, or 8")
    temp = config.option("router_temp")
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("router_temp must be finite and positive")


def _qat_ste(x: Tensor, bits: int) -> Tensor:
    """Symmetric per-token STE quant-dequant for QAT simulation."""
    if bits <= 0:
        return x
    qmax = float((1 << (bits - 1)) - 1)
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-6)
    q = (xf / scale).round().clamp(-qmax, qmax) * scale
    return (xf + (q - xf).detach()).to(x.dtype)


class SLA2Mixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.block_size = int(config.option("sparse_block_size"))
        self.top_k = int(config.option("sparse_topk"))
        self.qat_bits = int(config.option("qat_bits"))
        self.router_temp = float(config.option("router_temp"))

        width = self.n_heads * self.head_dim
        kv_width = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, width, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_base)
        self.linear_scale = nn.Parameter(torch.full((1, self.n_heads, 1, self.head_dim), math.log(math.e - 1.0)))
        self.linear_scale._tinyarch_role = "gate_1d"
        self.router = nn.Linear(config.d_model, self.n_heads)
        self.router.weight._tinyarch_role = "router"
        self.router.bias._tinyarch_role = "router"
        self.last_telemetry: dict[str, float] = {}

    def _block_sparse_attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        b, h, t, d = q.shape
        blk = self.block_size
        n_blk = (t + blk - 1) // blk
        pad = n_blk * blk - t
        k_pad = F.pad(k, (0, 0, 0, pad)) if pad else k
        sizes = (t - torch.arange(n_blk, device=q.device) * blk).clamp(min=1, max=blk)
        blk_k = k_pad.reshape(b, h, n_blk, blk, d).sum(-2) / sizes.to(k.dtype)[None, None, :, None]
        q_pos = torch.arange(t, device=q.device)
        k_pos = torch.arange(t, device=q.device)
        blk_ids = torch.arange(n_blk, device=q.device)
        completed = (blk_ids[None, :] + 1) * blk - 1 <= q_pos[:, None]
        route_scores = (q.float() @ blk_k.float().transpose(-1, -2)) / math.sqrt(d)
        route_scores = route_scores.masked_fill(~completed, -torch.finfo(route_scores.dtype).max)
        eff_k = min(self.top_k, n_blk)
        chosen = route_scores.topk(eff_k, dim=-1).indices
        blk_mask = torch.zeros_like(route_scores, dtype=torch.bool).scatter(-1, chosen, True) & completed
        tok_mask = blk_mask.index_select(-1, k_pos // blk) | ((q_pos[:, None] // blk) == (k_pos[None, :] // blk))
        causal = k_pos[None, :] <= q_pos[:, None]
        mask = tok_mask & causal
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d)
        scores = scores.masked_fill(~mask, -torch.finfo(scores.dtype).max)
        probs = scores.softmax(dim=-1) * mask.to(scores.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return probs.to(v.dtype) @ v

    def _causal_linear_attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        scale = F.softplus(self.linear_scale.float())
        phi_q = (F.elu(q.float()) + 1.0) * scale
        phi_k = F.elu(k.float()) + 1.0
        kv = torch.einsum("bhtd,bhtv->bhtdv", phi_k, v.float()).cumsum(dim=2)
        k_sum = phi_k.cumsum(dim=2)
        num = torch.einsum("bhtd,bhtdv->bhtv", phi_q, kv)
        den = (phi_q * k_sum).sum(dim=-1, keepdim=True).clamp_min(self.config.norm_eps)
        return (num / den).to(v.dtype)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, dict]:
        b, t, _ = x.shape
        q = _qat_ste(
            self.q_norm(self.q_proj(x).reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)), self.qat_bits
        )
        k = _qat_ste(
            self.k_norm(self.k_proj(x).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)), self.qat_bits
        )
        v = _qat_ste(self.v_proj(x).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2), self.qat_bits)
        cos, sin = self.rotary(t, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)

        sparse_out = self._block_sparse_attention(q, k_exp, v_exp)
        linear_out = self._causal_linear_attention(q, k_exp, v_exp)

        alpha = (self.router(x).float() / self.router_temp).sigmoid().transpose(1, 2).unsqueeze(-1)
        hard = (alpha > 0.5).to(alpha.dtype)
        gate = (hard + alpha - alpha.detach()).to(sparse_out.dtype)
        fused = gate * sparse_out + (1.0 - gate) * linear_out
        out = self.out_proj(fused.transpose(1, 2).reshape(b, t, -1))
        if not type(x).__name__.endswith("FakeTensor") and x.device.type != "meta":
            self.last_telemetry = {"sla2_sparse_frac": float(alpha.detach().mean())}
        return out, x.new_zeros((), dtype=torch.float32), {"kv": (k, v), "v": v, "telemetry": self.last_telemetry}


def mixer(config, layer_idx):
    return SLA2Mixer(config)


def init(model):
    freeze_unused_shell(model)
