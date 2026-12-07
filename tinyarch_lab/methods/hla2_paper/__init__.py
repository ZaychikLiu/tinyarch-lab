"""Masked second-order HLA with constant-size state and a dense oracle.

Unit forgetting gives tril(A Aᵀ), with A = tril(Q Kᵀ). With forgetting
enabled, the two product summaries and the correction each decay once
per step as specified by the paper's online updates.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell


def _normalize(numerator, denominator, eps):
    shifted = denominator + eps
    safe = torch.where(shifted < 0, shifted.clamp_max(-eps), shifted.clamp_min(eps))
    return numerator / safe


def dense(q, k, v, *, forget=None, normalize=True, eps=0.01):
    """Form explicit causal token-to-token weights for the numerical oracle."""
    dots = q @ k.transpose(-1, -2)
    if forget is None:
        a = dots.tril()
        weights = (a @ a.transpose(-1, -2)).tril()
    else:
        t = q.size(-2)
        positions = torch.arange(t, device=q.device)
        factors = forget.squeeze(-1).unsqueeze(-2).expand(*dots.shape)
        cumulative = factors.masked_fill(positions[:, None] >= positions, 1).cumprod(-1)
        decay = cumulative.transpose(-1, -2).tril()
        previous = F.pad(decay[..., :-1, :], (0, 0, 1, 0)).tril(-1)
        # For key i and source j, the correction carries C_(i-1) to t via G.
        pair = decay.unsqueeze(-1) * (decay.unsqueeze(-2) - previous.unsqueeze(-3))
        weights = ((dots.unsqueeze(-1) * dots.transpose(-1, -2).unsqueeze(-3)) * pair).sum(-2).tril()
    output = weights @ v
    return _normalize(output, weights.sum(-1, keepdim=True), eps) if normalize else output


def scan(q, k, v, state=None, *, forget=None, normalize=True, eps=0.01):
    """Read one consecutive chunk, carrying (S, C, G) into the next.

    The final column in C and G carries the analogous denominator summary.
    """
    values = torch.cat((v, torch.ones_like(v[..., :1])), dim=-1) if normalize else v
    if state is None:
        dims = k.shape[:2]
        covariance = k.new_zeros(*dims, k.size(-1), k.size(-1))
        cross = k.new_zeros(*dims, k.size(-1), values.size(-1))
        correction = torch.zeros_like(cross)
    else:
        covariance, cross, correction = state
    if forget is None:
        forget = torch.ones_like(k[..., :1])
    outputs = []
    for qt, kt, vt, ft in zip(*(x.unbind(-2) for x in (q, k, values, forget))):
        kt = kt.unsqueeze(-1)
        ft = ft.unsqueeze(-1)
        correction = ft * correction + kt * (kt.transpose(-1, -2) @ cross)
        covariance = ft * covariance + kt * kt.transpose(-1, -2)
        cross = ft * cross + qt.unsqueeze(-1) * vt.unsqueeze(-2)
        qt = qt.unsqueeze(-2)
        read = ((qt @ covariance) @ cross - qt @ correction).squeeze(-2)
        outputs.append(_normalize(read[..., :-1], read[..., -1:], eps) if normalize else read)
    return (torch.stack(outputs, -2) if outputs else v), (covariance, cross, correction)


class HLA2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.out = nn.Linear(size, config.d_model, bias=False)
        self.forget = nn.Linear(config.d_model, self.heads) if config.option("learned_forgetting") else None
        self.normalize = config.option("normalize")
        self.eps = config.option("normalizer_eps")

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        projected = self.qkv(x)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        q, k = F.softplus(q), F.softplus(k)
        forget = self.forget(x).to(dtype).transpose(1, 2).unsqueeze(-1).sigmoid() if self.forget is not None else None
        y, state = scan(q, k, v, initial_state, forget=forget, normalize=self.normalize, eps=self.eps)
        return self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)), x.new_zeros(()), {"final_states": state}


def mixer(config, layer_idx):
    return HLA2(config)


def check(config):
    eps = config.option("normalizer_eps")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("normalizer_eps must be positive and finite")


def init(model):
    freeze_unused_shell(model)
