"""Matrix-valued nonlinear recurrence with a pre-tanh outer-product write."""

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.mixers.linear import _apply_conv_module_step
from tinyarch_lab.models.mixers.modifiers import CausalShortConv1d
from tinyarch_lab.models.norms import RMSNorm


def scan(q, k, v, forget, weight, state=None, *, residual=1.0):
    """Advance a chunk using a head-specific recurrent matrix on the value axis."""
    if state is None:
        state = v.new_zeros(*v.shape[:2], k.size(-1), v.size(-1))
    outputs = []
    for qt, kt, vt, ft in zip(*(x.unbind(-2) for x in (q, k, v, forget))):
        candidate = torch.tanh(state @ weight + kt.unsqueeze(-1) * vt.unsqueeze(-2))
        state = torch.lerp(candidate, state, ft.unsqueeze(-1))
        outputs.append((qt.unsqueeze(-2) @ state).squeeze(-2) + residual * vt)
    return (torch.stack(outputs, -2) if outputs else v), state


class MatrixRNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.width = config.n_heads, config.head_dim
        size = self.heads * self.width
        self.qkv = nn.Linear(config.d_model, 3 * size, bias=False)
        self.conv_size = config.conv_kernel_size
        self.qkv_conv = CausalShortConv1d(3 * size, self.conv_size)
        self.forget = nn.Linear(config.d_model, self.heads)
        self.log_forget_power = nn.Parameter(torch.zeros(self.heads, 1))
        self.weight = nn.Parameter(torch.eye(self.width).repeat(self.heads, 1, 1))
        self.residual = nn.Parameter(torch.ones(self.heads, self.width))
        self.output_gate = nn.Linear(config.d_model, size, bias=False)
        self.out_norm = RMSNorm(self.width, config.norm_eps)
        self.out = nn.Linear(size, config.d_model, bias=False)
        self.chunk_size = config.chunk_size

    def forward(self, x, *, initial_state=None, exec_mode=None):
        b, t, _ = x.shape
        state, conv = initial_state, None
        if isinstance(initial_state, dict):
            state, conv = initial_state["state"], initial_state["conv"]
        projected, conv = _apply_conv_module_step(self.qkv_conv, self.qkv(x), conv, self.conv_size)
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        q, k, v = projected.to(dtype).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind()
        raw_forget = self.forget(x).to(dtype).transpose(1, 2)
        forget = (-F.softplus(raw_forget) * self.log_forget_power.to(dtype).exp()).exp().unsqueeze(-1)
        weight = self.weight.to(dtype)
        residual = self.residual.to(dtype)
        if exec_mode == "chunkwise" and t > self.chunk_size:
            outputs = []
            for start in range(0, t, self.chunk_size):
                part = slice(start, start + self.chunk_size)
                y, state = scan(
                    q[..., part, :],
                    k[..., part, :],
                    v[..., part, :],
                    forget[..., part, :],
                    weight,
                    state,
                    residual=residual,
                )
                outputs.append(y)
            y = torch.cat(outputs, dim=-2)
        else:
            y, state = scan(q, k, v, forget, weight, state, residual=residual)
        gate = F.silu(self.output_gate(x).to(dtype)).reshape(b, t, self.heads, self.width).transpose(1, 2)
        y = self.out_norm(y * gate)
        extras = {"final_state": state, "final_states": {"state": state, "conv": conv}}
        return self.out(y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)), x.new_zeros(()), extras


def mixer(config, layer_idx):
    return MatrixRNN(config)


def init(model):
    freeze_unused_shell(model)
