"""Portable normalization layers with FP32 reduction statistics."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _rms(x: Tensor, eps: float) -> Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps) * self.weight.to(x.dtype)


class ZeroCenteredRMSNorm(RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps)
        nn.init.zeros_(self.weight)
        # Offset parameter is centered around 0 (effective scale 1 + weight), so
        # decoupled weight decay pulls the effective scale toward 1 rather than 0.
        self.weight._tinyarch_allow_wd = True

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps) * (1.0 + self.weight).to(x.dtype)


class GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.gate = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x) * self.gate(x).sigmoid()


class DyT(nn.Module):
    def __init__(self, dim: int, alpha_init: float = 0.5):
        super().__init__()
        self.alpha_init = float(alpha_init)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.constant_(self.alpha, self.alpha_init)
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.weight.to(x.dtype) * torch.tanh(self.alpha.to(x.dtype) * x) + self.bias.to(x.dtype)


class ParamFreeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _rms(x, self.eps)


class SeedNorm(RMSNorm):
    """Stabilized RMS reference: scalar residual gain times channel scale.

    The scalar gain starts at 1/sqrt(2) for a two-branch residual sum;
    channel weights start at one, distinct from zero-centered RMS weights.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps)
        self.alpha = nn.Parameter(torch.tensor(2.0**-0.5))

    def reset_parameters(self) -> None:
        super().reset_parameters()
        nn.init.constant_(self.alpha, 2.0**-0.5)

    def forward(self, x: Tensor) -> Tensor:
        return self.alpha.to(x.dtype) * super().forward(x)


class AVNorm(nn.Module):
    """Adaptive RMS variance normalization with positive scale and affine bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.log_scale)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        return (_rms(x.float(), self.eps) * self.log_scale.float().exp() + self.bias.float()).to(x.dtype)


class Derf(nn.Module):
    """Learned error-function transform, arXiv:2512.10938."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.shift = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.gamma)
        nn.init.constant_(self.alpha, 0.5)
        nn.init.zeros_(self.shift)
        nn.init.zeros_(self.beta)

    def forward(self, x: Tensor) -> Tensor:
        return (
            self.gamma.float() * torch.erf(self.alpha.float() * x.float() + self.shift.float()) + self.beta.float()
        ).to(x.dtype)


class LayerNormWrapper(nn.LayerNorm):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps=eps)


class DyISRU(nn.Module):
    """Dynamic Inverse Square Root Unit normalization replacement (kexue.fm/10831)."""

    def __init__(self, dim: int, eps: float = 1e-6, alpha_init: float = 0.5):
        super().__init__()
        self.eps = eps
        self.alpha_init = float(alpha_init)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.constant_(self.alpha, self.alpha_init)
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        z = self.alpha.float() * x.float()
        isru = z * torch.rsqrt(z.square() + 1.0)
        return (self.weight.float() * isru + self.bias.float()).to(x.dtype)


class SiameseNorm(nn.Module):
    """Dual-branch centered + uncentered RMS normalization (arXiv:2602.08064)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.mix = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.mix)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        rms_branch = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        centered = xf - xf.mean(dim=-1, keepdim=True)
        std_branch = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + self.eps)
        gate = torch.sigmoid(self.mix.float())
        blended = (1.0 - gate) * rms_branch + gate * std_branch
        return (self.weight.float() * blended + self.bias.float()).to(x.dtype)


class GroupRMSNorm(nn.Module):
    """Group-wise RMSNorm with constant group size (falling back cleanly if dim < group_size)."""

    def __init__(self, dim: int, eps: float = 1e-6, group_size: int = 64):
        super().__init__()
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        self.dim = dim
        self.eps = eps
        self.group_size = int(group_size)
        if dim % self.group_size == 0:
            eff_group = self.group_size
        elif dim < self.group_size:
            eff_group = dim
        else:
            eff_group = math.gcd(dim, self.group_size)
        self.eff_group_size = eff_group
        self.num_groups = dim // eff_group
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float().reshape(*x.shape[:-1], self.num_groups, self.eff_group_size)
        normed = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)).reshape_as(x)
        return (normed * self.weight.float()).to(x.dtype)


def build_norm(norm_type: str, dim: int, eps: float = 1e-6, group_size: int = 64) -> nn.Module:
    norms = {
        "rmsnorm": RMSNorm,
        "zero_centered_rmsnorm": ZeroCenteredRMSNorm,
        "param_free_rmsnorm": ParamFreeRMSNorm,
        "seednorm": SeedNorm,
        "avnorm": AVNorm,
        "derf": Derf,
        "gated_norm": GatedNorm,
        "dyt": DyT,
        "dyisru": DyISRU,
        "siamese_norm": SiameseNorm,
        "group_rmsnorm": GroupRMSNorm,
        "layernorm": LayerNormWrapper,
    }
    if norm_type not in norms:
        raise ValueError(f"Unknown normalization: {norm_type}")
    if norm_type == "dyt":
        return DyT(dim)
    if norm_type == "group_rmsnorm":
        return GroupRMSNorm(dim, eps=eps, group_size=group_size)
    return norms[norm_type](dim, eps)
