"""GDN2 with a nonexpansive transition (I - k jᵀ) D for each token."""

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell


def project_write(k, j, decay):
    """Keep feasible writes and clip along the parallel-to-proposal segment.

    k is unit length and 0 < decay < 1. If the original segment misses the
    ellipsoid, bound the parallel endpoint to obtain a feasible anchor.
    """
    # (I - k jᵀ)ᵀ (I - k jᵀ) = I - kkᵀ + (j-k)(j-k)ᵀ.
    # Apply the ellipsoid metric via Sherman–Morrison.
    diagonal_inverse = decay.square() / ((1 - decay) * (1 + decay))
    weighted_key = diagonal_inverse * k
    denominator = 1 + (weighted_key * k).sum(-1, keepdim=True)

    def metric(x):
        return diagonal_inverse * x - weighted_key * ((weighted_key * x).sum(-1, keepdim=True) / denominator)

    coordinate = (j * k).sum(-1, keepdim=True) - 1
    radius = (1 + (weighted_key * k).sum(-1, keepdim=True).reciprocal()).sqrt()
    proposal = j - k
    perpendicular = proposal - coordinate * k
    projected_perp = metric(perpendicular)
    curvature = (perpendicular * projected_perp).sum(-1, keepdim=True)
    cross = coordinate * (k * projected_perp).sum(-1, keepdim=True)
    axial_slack = 1 - (coordinate / radius).square()
    # Both endpoints can lie outside while the ellipsoid crosses the segment.
    intersects = (cross < 0) & (-cross < curvature) & (cross.square() + curvature * axial_slack >= 0)
    anchor = torch.where(intersects, coordinate, coordinate.clamp(-radius, radius))
    offset = anchor * k
    direction = proposal - offset
    projected_direction = metric(direction)
    a = (direction * projected_direction).sum(-1, keepdim=True).clamp_min(0)
    b = (offset * projected_direction).sum(-1, keepdim=True)
    # For the parallel anchor, kᵀ M⁻¹ k = 1 / radius².
    slack = 1 - (anchor / radius).square()
    infeasible = (proposal * metric(proposal)).sum(-1, keepdim=True) > 1
    tiny = torch.finfo(j.dtype).tiny
    disc = (b.square() + a * slack).clamp_min(tiny).sqrt()
    # The rationalized root avoids cancellation for b >= 0.
    root = torch.where(b >= 0, slack / (disc + b).clamp_min(tiny), (disc - b) / a.clamp_min(tiny))
    return torch.where(infeasible, k + offset + root.clamp(0, 1) * direction, j)


def scan(q, k, j, v, decay, state=None):
    """Run a consecutive chunk and return its reads and carry state."""
    if state is None:
        state = v.new_zeros(*v.shape[:2], k.size(-1), v.size(-1))
    guarded = project_write(k, j, decay)
    outputs = []
    for qt, kt, jt, vt, dt in zip(*(x.unbind(-2) for x in (q, k, guarded, v, decay))):
        decayed = dt.unsqueeze(-1) * state
        residual = vt.unsqueeze(-2) - jt.unsqueeze(-2) @ decayed
        state = decayed + kt.unsqueeze(-1) * residual
        outputs.append((qt.unsqueeze(-2) @ state).squeeze(-2))
    return (torch.stack(outputs, -2) if outputs else v), state


class EllipsoidGDN2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkjvd = nn.Linear(config.d_model, 5 * size, bias=False)
        self.out = nn.Linear(size, config.d_model, bias=False)

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        projected = self.qkjvd(x)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, j, v, d = projected.to(dtype).reshape(b, t, 5, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        k = F.normalize(k, dim=-1)
        # A zero projected key still needs a unit direction for the metric identity.
        basis = torch.arange(self.width, device=x.device).eq(0).to(dtype)
        k = torch.where(k.square().sum(-1, keepdim=True) > 0.5, k, basis)
        decay = 0.9 + 0.099 * d.sigmoid()
        y, state = scan(q, k, j, v, decay, initial_state)
        mixed = self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype))
        return mixed, x.new_zeros(()), {"final_state": state, "final_states": state}


def mixer(config, layer_idx):
    return EllipsoidGDN2(config)


def init(model):
    freeze_unused_shell(model)
