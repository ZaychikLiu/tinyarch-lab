"""Causal Cubit kernel regression with bounded inverse value scaling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell


def feature_kernel(a, b, name, bandwidth):
    dots = a @ b.transpose(-1, -2)
    if name == "linear":
        return dots / a.size(-1)
    if name == "poly2":
        return (1 + dots / a.size(-1)).square()
    squared_distance = a.square().sum(-1, keepdim=True) + b.square().sum(-1).unsqueeze(-2) - 2 * dots
    return (-0.5 * squared_distance.clamp_min(0) / bandwidth**2).exp()


def dense(q, k, v, *, regression=None, kernel="rbf", bandwidth=1.0, ridge=0.1):
    """Reference that independently solves the damped system at each prefix."""
    regression = k if regression is None else regression
    outputs = []
    for t in range(1, q.size(-2) + 1):
        rows = regression[..., :t, :]
        causal = torch.ones((t, t), device=k.device, dtype=torch.bool).triu(1)
        gram = feature_kernel(rows, F.normalize(rows, dim=-1), kernel, bandwidth)
        gram = gram.masked_fill(causal, -torch.inf).softmax(-1)
        eye = torch.eye(t, device=k.device, dtype=k.dtype)
        alpha = torch.linalg.solve(gram + ridge * eye, v[..., :t, :])
        cross = feature_kernel(q[..., t - 1 : t, :], k[..., :t, :], kernel, bandwidth)
        outputs.append(cross.softmax(-1) @ alpha)
    return torch.cat(outputs, dim=-2)


def scan(q, k, v, state=None, *, regression=None, kernel="rbf", bandwidth=1.0, ridge=0.1):
    """Solve the causal regression system once for the extended history."""
    regression = k if regression is None else regression
    past = 0 if state is None else state[0].size(-2)
    if state is not None:
        past_regression = state[2] if len(state) == 3 else state[0]
        regression = torch.cat((past_regression, regression), dim=-2)
        k = torch.cat((state[0], k), dim=-2)
        v = torch.cat((state[1], v), dim=-2)
    length = k.size(-2)
    eye = torch.eye(length, dtype=k.dtype, device=k.device)
    keys = torch.arange(length, device=k.device)
    # Causal row normalization makes the damped kernel Gram lower triangular.
    gram = feature_kernel(regression, F.normalize(regression, dim=-1), kernel, bandwidth)
    gram = gram.masked_fill(keys > keys.unsqueeze(-1), -torch.inf).softmax(-1)
    alpha = torch.linalg.solve_triangular(gram + ridge * eye, v, upper=False)
    queries = torch.arange(q.size(-2), device=q.device) + past
    cross = feature_kernel(q, k, kernel, bandwidth)
    weights = cross.masked_fill(keys > queries.unsqueeze(-1), -torch.inf).softmax(-1)
    return weights @ alpha, (k, v, regression)


class Cubit(nn.Module):
    def __init__(self, config):
        super().__init__()
        check(config)
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.regression = nn.Linear(config.d_model, size, bias=False)
        self.scale = nn.Linear(config.d_model, self.heads, bias=False)
        self.out = nn.Linear(size, config.d_model, bias=False)
        self.kernel, self.bandwidth, self.ridge = (config.option(key) for key in ("kernel", "bandwidth", "ridge"))
        self.scale_min, self.scale_max = config.option("rescale_min"), config.option("rescale_max")

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        projected = self.qkv(x)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        regression = self.regression(x).to(dtype).reshape(b, t, self.heads, self.width).transpose(1, 2)
        fraction = self.scale(x).to(dtype).transpose(1, 2).unsqueeze(-1).sigmoid()
        scale = self.scale_min + (self.scale_max - self.scale_min) * fraction
        y, state = scan(
            q,
            k,
            v / scale,
            initial_state,
            regression=regression,
            kernel=self.kernel,
            bandwidth=self.bandwidth,
            ridge=self.ridge,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)), x.new_zeros(()), {"final_states": state}


def mixer(config, layer_idx):
    return Cubit(config)


def check(config):
    if config.option("kernel") not in ("rbf", "linear", "poly2"):
        raise ValueError("kernel must be rbf, linear or poly2")
    for name, minimum in (("bandwidth", 1e-3), ("ridge", 1e-4)):
        value = config.option(name)
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be finite and at least {minimum:g}")
    for name in ("rescale_min", "rescale_max"):
        value = config.option(name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if config.option("rescale_min") >= config.option("rescale_max"):
        raise ValueError("rescale_min must be smaller than rescale_max")


def init(model):
    freeze_unused_shell(model)
