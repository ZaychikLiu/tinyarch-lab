"""Shared-QKV attention/SSM mixer with a prefix-to-state TransPoint.

Fractional TransPoints are relative to the configured context length so
prefill and decoding cross the same boundary even when called in pieces.
In layerwise mode the TransPoint is instead relative to the model depth.
The attention and recurrent branches share causal convolutional QKV.
The prefix converter uses the same learned step and decay as the SSM.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.mixers.linear import _apply_conv_module_step
from tinyarch_lab.models.mixers.modifiers import CausalShortConv1d


def scan(q, k, v, transpoint, state=None, *, step=None, decay=1.0):
    """Advance a chunk, with positive decay rates broadcast over [batch, head, 1]."""
    step = k.mean(-1, keepdim=True).sigmoid() if step is None else step
    if state is None:
        state = (k[..., :0, :], v[..., :0, :], step[..., :0, :])
    outputs = []
    start = 0
    if isinstance(state, tuple):
        keys, values = state[:2]
        steps = state[2] if len(state) == 3 else keys.mean(-1, keepdim=True).sigmoid()
        past = keys.size(-2)
        start = min(q.size(-2), max(transpoint - past, 0))
        if start:
            keys = torch.cat((keys, k[..., :start, :]), dim=-2)
            values = torch.cat((values, v[..., :start, :]), dim=-2)
            steps = torch.cat((steps, step[..., :start, :]), dim=-2)
            key_pos = torch.arange(past + start, device=q.device)
            query_pos = torch.arange(start, device=q.device) + past
            scores = q[..., :start, :] @ keys.transpose(-1, -2) / math.sqrt(k.size(-1))
            outputs.append(scores.masked_fill(key_pos > query_pos.unsqueeze(-1), -torch.inf).softmax(-1) @ values)
        if past + start >= transpoint:
            if past + start:
                # Reverse exclusive sum gives the elapsed time after each write.
                elapsed = F.pad(steps[..., 1:, :].flip(-2).cumsum(-2).flip(-2), (0, 0, 0, 1))
                prefix_decay = decay.unsqueeze(-2) if isinstance(decay, torch.Tensor) else decay
                state = keys.transpose(-1, -2) @ (steps * (-elapsed * prefix_decay).exp() * values)
            else:
                state = v.new_zeros(*v.shape[:2], k.size(-1), v.size(-1))
        else:
            state = (keys, values, steps)
    if start < q.size(-2):
        recurrent = []
        for ct, bt, xt, dt in zip(*(x[..., start:, :].unbind(-2) for x in (q, k, v, step))):
            retention = (-dt * decay).exp().unsqueeze(-1)
            state = retention * state + bt.unsqueeze(-1) * (dt * xt).unsqueeze(-2)
            recurrent.append((ct.unsqueeze(-2) @ state).squeeze(-2))
        outputs.append(torch.stack(recurrent, -2))
    return (torch.cat(outputs, dim=-2) if outputs else v), state


class TransMamba(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.conv_size = config.conv_kernel_size
        self.qkv_conv = CausalShortConv1d(3 * size, self.conv_size)
        self.step_proj = nn.Linear(config.d_model, self.heads)
        self.log_decay = nn.Parameter(torch.zeros(self.heads))
        self.out = nn.Linear(size, config.d_model, bias=False)
        frac, index = config.option("transpoint_frac"), config.option("transpoint_idx")
        if config.option("layerwise"):
            split = index if index >= 0 else math.floor(config.n_layers * frac)
            self.transpoint = math.inf if layer_idx < split else 0
        elif index >= 0:
            self.transpoint = index
        else:
            self.transpoint = math.inf if frac == 1 else math.floor(config.seq_len * frac)

    def forward(self, x, *, initial_state=None):
        b, t, _ = x.shape
        state, conv = initial_state, None
        if isinstance(initial_state, dict):
            state, conv = initial_state["state"], initial_state["conv"]
        projected, conv = _apply_conv_module_step(self.qkv_conv, self.qkv(x), conv, self.conv_size)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        step = self.step_proj(x).to(dtype).transpose(1, 2).unsqueeze(-1).sigmoid()
        decay = self.log_decay.to(dtype).exp().reshape(self.heads, 1)
        y, state = scan(q, k, v, self.transpoint, state, step=step, decay=decay)
        # Attention-only batches give the SSM parameters a zero gradient.
        aux = step[..., :0, :].sum() + decay[:0].sum()
        return (
            self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)),
            aux,
            {
                "final_states": {"state": state, "conv": conv},
            },
        )


def mixer(config, layer_idx):
    return TransMamba(config, layer_idx)


def check(config):
    frac, index = config.option("transpoint_frac"), config.option("transpoint_idx")
    if not 0 <= frac <= 1:
        raise ValueError("transpoint_frac must be in [0, 1]")
    limit = config.n_layers if config.option("layerwise") else config.seq_len
    if type(index) is not int or not -1 <= index <= limit:
        raise ValueError("transpoint_idx must be -1 or a valid prefix length")


def init(model):
    freeze_unused_shell(model)
