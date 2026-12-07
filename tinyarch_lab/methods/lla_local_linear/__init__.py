"""Causal local linear regression with a Gaussian kernel and slope ridge."""

import math

import torch
from torch import nn

from tinyarch_lab.methods import freeze_unused_shell


def _intercept(q, k, v, past, bandwidth, ridge):
    relative = k.unsqueeze(-3) - q.unsqueeze(-2)
    positions = torch.arange(k.size(-2), device=k.device)
    queries = torch.arange(q.size(-2), device=q.device) + past
    masked = positions > queries.unsqueeze(-1)
    scores = -0.5 * (relative / bandwidth).square().sum(-1)
    weights = scores.masked_fill(masked, -torch.inf).softmax(-1)
    design = torch.cat((torch.ones_like(relative[..., :1]), relative), dim=-1)
    design_t = design.transpose(-1, -2) * weights.unsqueeze(-2)
    # The intercept is unpenalized, so a constant value field is reproduced.
    penalty = torch.diag_embed((torch.arange(design.size(-1), device=k.device) > 0).to(k.dtype) * ridge)
    covariance = design_t @ design + penalty
    return torch.linalg.solve(covariance, design_t @ v.unsqueeze(-3))[..., 0, :]


def dense(q, k, v, *, bandwidth=1.0, ridge=0.1):
    """Fit all causal query regressions in a single batch."""
    return _intercept(q, k, v, 0, bandwidth, ridge)


def scan(q, k, v, state=None, *, chunk_size=1, bandwidth=1.0, ridge=0.1):
    """Fit a new chunk, carrying the key/value history between calls."""
    past = 0 if state is None else state[0].size(-2)
    if state is not None:
        k = torch.cat((state[0], k), dim=-2)
        v = torch.cat((state[1], v), dim=-2)
    outputs = []
    for start in range(0, q.size(-2), chunk_size):
        end = min(start + chunk_size, q.size(-2))
        outputs.append(
            _intercept(
                q[..., start:end, :], k[..., : past + end, :], v[..., : past + end, :], past + start, bandwidth, ridge
            )
        )
    return torch.cat(outputs, dim=-2), (k, v)


class LocalLinearAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        check(config)
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.out = nn.Linear(size, config.d_model, bias=False)
        self.bandwidth, self.ridge = config.option("bandwidth"), config.option("ridge")
        self.chunk_size = config.option("chunk_size")

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        projected = self.qkv(x)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        y, state = scan(q, k, v, initial_state, chunk_size=self.chunk_size, bandwidth=self.bandwidth, ridge=self.ridge)
        return self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)), x.new_zeros(()), {"final_states": state}


def mixer(config, layer_idx):
    return LocalLinearAttention(config)


def check(config):
    for name, minimum in (("bandwidth", 1e-3), ("ridge", 1e-4)):
        value = config.option(name)
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be finite and at least {minimum:g}")
    size = config.option("chunk_size")
    if type(size) is not int or size < 1:
        raise ValueError("chunk_size must be a positive integer")


def init(model):
    freeze_unused_shell(model)
