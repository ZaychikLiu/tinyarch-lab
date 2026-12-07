"""TNT (arXiv:2511.07343) + ATLAS (arXiv:2505.23735) two-stage Omega memory mixer.

Combines TNT's persistent global memory + periodic chunk-reset local memory
with ATLAS's Omega sliding-window inner objective, polynomial key-query lift,
and Newton-Schulz orthogonalized inner updates.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.norms import RMSNorm


def config_overrides(config):
    return {"pe": "nope"}


def check(config):
    for k in ("chunk_size", "omega_window", "ns_iters"):
        if type(config.option(k)) is not int or config.option(k) < 1:
            raise ValueError(f"{k} must be a positive integer")
    if config.option("poly_degree") not in (1, 2):
        raise ValueError("poly_degree must be 1 or 2")
    lr = config.option("inner_lr")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("inner_lr must be finite and positive")


def _newton_schulz(mat: Tensor, iters: int) -> Tensor:
    denom = mat.square().sum(dim=(-2, -1), keepdim=True).clamp_min(1e-2).sqrt()
    z = mat / denom
    transposed = z.shape[-2] > z.shape[-1]
    if transposed:
        z = z.transpose(-1, -2)
    for _ in range(iters):
        z = 1.5 * z - 0.5 * (z @ z.transpose(-1, -2)) @ z
    return z.transpose(-1, -2) if transposed else z


class TNTAtlasMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.chunk_size = int(config.option("chunk_size"))
        self.omega_window = int(config.option("omega_window"))
        self.ns_iters = int(config.option("ns_iters"))
        self.poly_degree = int(config.option("poly_degree"))
        self.inner_lr = float(config.option("inner_lr"))

        width = self.n_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, width, bias=False)
        self.k_proj = nn.Linear(config.d_model, width, bias=False)
        self.v_proj = nn.Linear(config.d_model, width, bias=False)
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.decay_proj = nn.Linear(config.d_model, 2 * self.n_heads)
        self.lr_proj = nn.Linear(config.d_model, 2 * self.n_heads)
        self.stage_gate = nn.Linear(config.d_model, self.n_heads)
        for mod in (self.decay_proj, self.lr_proj, self.stage_gate):
            mod.weight._tinyarch_role = "router"
            mod.bias._tinyarch_role = "router"
        self.out_norm = RMSNorm(self.head_dim, config.norm_eps)

    def _poly_map(self, z: Tensor) -> Tensor:
        z_norm = F.normalize(z, dim=-1)
        if self.poly_degree == 2:
            z_norm = F.normalize(z_norm + 0.5 * z_norm.square(), dim=-1)
        return z_norm

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, dict]:
        b, t, _ = x.shape
        h, d = self.n_heads, self.head_dim
        q = self._poly_map(self.q_proj(x).float().reshape(b, t, h, d).transpose(1, 2))
        k = self._poly_map(self.k_proj(x).float().reshape(b, t, h, d).transpose(1, 2))
        v = self.v_proj(x).float().reshape(b, t, h, d).transpose(1, 2)

        decays = self.decay_proj(x).float().reshape(b, t, 2, h).permute(2, 0, 3, 1).sigmoid()
        dec_g, dec_l = decays[0], decays[1]
        lrs = self.lr_proj(x).float().reshape(b, t, 2, h).permute(2, 0, 3, 1).sigmoid() * self.inner_lr
        eta_g, eta_l = lrs[0], lrs[1]
        gate = self.stage_gate(x).float().reshape(b, t, h).transpose(1, 2).sigmoid().unsqueeze(-1)

        m_global = q.new_zeros((b, h, d, d))
        m_local = q.new_zeros((b, h, d, d))
        outputs = []
        for i in range(t):
            chunk_start = (i // self.chunk_size) * self.chunk_size
            if i % self.chunk_size == 0:
                m_local = torch.zeros_like(m_local)

            w_start_g = max(0, i - self.omega_window + 1)
            kg = k[:, :, w_start_g : i + 1]
            vg = v[:, :, w_start_g : i + 1]
            err_g = vg - torch.einsum("bhwd,bhdv->bhwv", kg, m_global)
            grad_g = torch.einsum("bhwd,bhwv->bhdv", kg, err_g) / kg.shape[2]
            upd_g = _newton_schulz(grad_g, self.ns_iters)
            m_global = dec_g[:, :, i, None, None] * m_global + eta_g[:, :, i, None, None] * upd_g

            w_start_l = max(chunk_start, i - self.omega_window + 1)
            kl = k[:, :, w_start_l : i + 1]
            vl = v[:, :, w_start_l : i + 1]
            err_l = vl - torch.einsum("bhwd,bhdv->bhwv", kl, m_local)
            grad_l = torch.einsum("bhwd,bhwv->bhdv", kl, err_l) / kl.shape[2]
            upd_l = _newton_schulz(grad_l, self.ns_iters)
            m_local = dec_l[:, :, i, None, None] * m_local + eta_l[:, :, i, None, None] * upd_l

            qi = q[:, :, i]
            yg = torch.einsum("bhd,bhdv->bhv", qi, m_global)
            yl = torch.einsum("bhd,bhdv->bhv", qi, m_local)
            outputs.append(gate[:, :, i] * yg + (1.0 - gate[:, :, i]) * yl)

        y = torch.stack(outputs, dim=2) if outputs else v.new_empty(b, h, 0, d)
        y = self.out_norm(y).transpose(1, 2).reshape(b, t, -1).to(x.dtype)
        return self.out_proj(y), x.new_zeros((), dtype=torch.float32), {"v": v.to(x.dtype)}


def mixer(config, layer_idx):
    return TNTAtlasMixer(config)


def init(model):
    freeze_unused_shell(model)
