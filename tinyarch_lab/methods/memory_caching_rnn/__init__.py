"""Delta recurrence with periodic state snapshots and query-driven retrieval."""

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell


def scan(q, k, v, decay, beta, state=None, *, snapshot_stride=2, max_snapshots=8, retrieval="gated", top_k=2):
    """Read a chunk and return live memory, segment key, snapshots and phase."""
    if state is None:
        live = v.new_zeros(*v.shape[:2], k.size(-1), v.size(-1))
        segment_key = k.new_zeros(*k.shape[:2], k.size(-1))
        snapshots: tuple[tuple[Any, Any], ...] = ()
        phase = 0
    else:
        live, segment_key, snapshots, phase = state
    outputs = []
    for qt, kt, vt, dt, bt in zip(*(x.unbind(-2) for x in (q, k, v, decay, beta))):
        faded = dt.unsqueeze(-1) * live
        key = kt.unsqueeze(-2)
        live = faded + kt.unsqueeze(-1) * (bt.unsqueeze(-1) * (vt.unsqueeze(-2) - key @ faded))
        query = qt.unsqueeze(-2)
        read = (query @ live).squeeze(-2)
        if retrieval != "off":
            segment_key = segment_key + kt
            phase += 1
            if snapshots:
                keys, memories = zip(*snapshots)
                scores = (query @ torch.stack(keys, -1)).squeeze(-2) / math.sqrt(q.size(-1))
                reads = (query.unsqueeze(-3) @ torch.stack(memories, dim=-3)).squeeze(-2)
                if retrieval == "sparse_topk":
                    scores, indices = scores.topk(min(top_k, len(snapshots)), dim=-1)
                    reads = reads.gather(-2, indices.unsqueeze(-1).expand(*indices.shape, v.size(-1)))
                weights = scores.softmax(-1)
                cached = (weights.unsqueeze(-1) * reads).sum(-2)
                if retrieval == "gated":
                    gate = (scores * weights).sum(-1, keepdim=True).sigmoid()
                    read = torch.lerp(read, cached, gate)
                else:
                    read = (read + cached) * 0.5
            # The boundary token is read before publishing its segment checkpoint.
            if phase == snapshot_stride:
                snapshots = (*snapshots, (F.normalize(segment_key, dim=-1), live))[-max_snapshots:]
                segment_key, phase = torch.zeros_like(segment_key), 0
        outputs.append(read)
    return (torch.stack(outputs, -2) if outputs else v), (live, segment_key, snapshots, phase)


class MemoryCachingRNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.gates = nn.Linear(config.d_model, 2 * self.heads, bias=False)
        self.out = nn.Linear(size, config.d_model, bias=False)
        self.options = {
            name: config.option(name) for name in ("snapshot_stride", "max_snapshots", "retrieval", "top_k")
        }

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        projected = self.qkv(x)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        d, beta = self.gates(x).to(dtype).reshape(b, t, 2, self.heads, 1).permute(2, 0, 3, 1, 4).sigmoid().unbind()
        y, state = scan(q, F.normalize(k, dim=-1), v, d, beta, initial_state, **self.options)
        return self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)), x.new_zeros(()), {"final_states": state}


def mixer(config, layer_idx):
    return MemoryCachingRNN(config)


def check(config):
    for name in ("snapshot_stride", "max_snapshots", "top_k"):
        value = config.option(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.option("retrieval") not in ("gated", "sparse_topk", "off"):
        raise ValueError("retrieval must be gated, sparse_topk or off")


def init(model):
    freeze_unused_shell(model)
