"""Shared, kernel-independent attention modifiers."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._utils import safe_autocast_disabled


def _safe_float(t: Tensor) -> float:
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return 0.0
    from torch._subclasses.fake_tensor import is_fake

    if t.is_meta or is_fake(t):
        return 0.0
    return float(t.detach().float().cpu().item())


class CausalShortConv1d(nn.Module):
    """Depthwise convolution over B,T,D tensors."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, padding=kernel_size - 1)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2))


class DynamicShortConv1d(nn.Module):
    """Token-generated depthwise filters: y[t] = sum_l w[t,l] * x[t-l].

    Includes the current token, as in causal language-model convolutions;
    left padding is zero. Accumulation remains FP32 under BF16/autocast.
    """

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        if min(d_model, kernel_size) < 1:
            raise ValueError("Dynamic convolution dimensions must be positive")
        self.d_model, self.kernel_size = d_model, kernel_size
        self.filter_proj = nn.Linear(d_model, kernel_size * d_model)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        weights = self.filter_proj(x).reshape(b, t, self.kernel_size, d)
        with safe_autocast_disabled(x.device.type):
            history = F.pad(x.float(), (0, 0, self.kernel_size - 1, 0))
            output = torch.zeros_like(x, dtype=torch.float32)
            for lag in range(self.kernel_size):
                start = self.kernel_size - 1 - lag
                output = output + weights[:, :, lag].float() * history[:, start : start + t]
        return output.to(x.dtype)


class TiedKVShortConv(nn.Module):
    """One causal depthwise convolution, with identical weights for K and V."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        if min(dim, kernel_size) < 1:
            raise ValueError("Tied convolution dimensions must be positive")
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, padding=kernel_size - 1)

    def forward(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if k.shape != v.shape:
            raise ValueError("Tied K/V convolution requires matching B,T,D shapes")

        def convolve(x):
            return F.silu(self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2))

        return convolve(k), convolve(v)


def apply_learnable_sink(attn_out: Tensor, lse: Tensor, sink_bias: Tensor) -> Tensor:
    # LSE is B,H,T; bias is scalar or H (one independent sink per head).
    if lse.ndim == attn_out.ndim - 1:
        lse = lse.unsqueeze(-1)
    if sink_bias.ndim == 1:
        sink_bias = sink_bias.view(1, -1, 1, 1)
    return (torch.sigmoid(lse.float() - sink_bias.float()) * attn_out.float()).to(attn_out.dtype)


def apply_xsa(attn_out: Tensor, v: Tensor, eps: float = 1e-6) -> Tensor:
    o, vf = attn_out.float(), v.float()
    return (o - (o * vf).sum(-1, keepdim=True) / (vf.square().sum(-1, keepdim=True) + eps) * vf).to(attn_out.dtype)


class OutputGate(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, mode: str):
        super().__init__()
        if mode not in ("none", "headwise", "elementwise"):
            raise ValueError(f"Unknown output gate: {mode}")
        self.mode, self.n_heads, self.head_dim = mode, n_heads, head_dim
        self.proj = (
            None if mode == "none" else nn.Linear(d_model, n_heads if mode == "headwise" else n_heads * head_dim)
        )

    def forward(self, x: Tensor, out: Tensor) -> Tensor:
        if self.proj is None:
            return out
        g = self.proj(x).sigmoid().view(x.shape[0], x.shape[1], self.n_heads, -1).transpose(1, 2)
        return out * g


class CanonABCD(nn.Module):
    """One residual depthwise causal tap; instantiate separately at A/B/C/D.

    Zero-initialized so the module starts as identity, matching
    ``tinyarch_lab.methods.attnres_canon_abcd``.
    """

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        if min(d_model, kernel_size) < 1:
            raise ValueError("Canon dimensions must be positive")
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model, padding=kernel_size - 1)
        nn.init.zeros_(self.conv.weight)
        self.conv.weight._tinyarch_role = "gate_1d"
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
            self.conv.bias._tinyarch_role = "gate_1d"

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)


class DiffAttnV2(nn.Module):
    """Differential attention with published paired-Q or legacy split-QK mode.

    Published inputs have 2H adjacent paired query heads and H shared K/V
    heads. The result has H heads, token-wise sigmoid lambda, and no post norm.
    """

    def __init__(
        self, head_dim: int, mode: str = "split_gn", *, d_model: int | None = None, n_heads: int | None = None
    ):
        super().__init__()
        if mode not in {"published", "split_gn"}:
            raise ValueError("Unknown differential attention mode")
        if head_dim < 1 or (mode == "split_gn" and head_dim % 2):
            raise ValueError("Split differential attention requires an even head_dim")
        self.head_dim, self.mode = head_dim, mode
        if (d_model is None) != (n_heads is None):
            raise ValueError("Provide both d_model and n_heads for input-projected lambda")
        self.input_lambda = mode == "published" and d_model is not None
        self.lambda_proj = nn.Linear(d_model, n_heads) if self.input_lambda else nn.Linear(head_dim, 1)
        self.lambda_proj.weight._tinyarch_role = "router"
        self.norm_weight = nn.Parameter(torch.ones(head_dim)) if mode == "split_gn" else None
        self.norm_bias = nn.Parameter(torch.zeros(head_dim)) if mode == "split_gn" else None

    def weights(
        self, q: Tensor, k: Tensor, mask: Tensor, bias: Tensor | None = None, x: Tensor | None = None
    ) -> Tensor:
        with safe_autocast_disabled(q.device.type):
            if self.mode == "published":
                if q.shape[-3] != 2 * k.shape[-3]:
                    raise ValueError("Published differential attention needs twice as many Q heads as K heads")
                q_pairs = q.float().reshape(*q.shape[:-3], k.shape[-3], 2, q.shape[-2], q.shape[-1])
                q1, q2 = q_pairs[..., 0, :, :], q_pairs[..., 1, :, :]
                k1 = k2 = k.float()
            else:
                q1, q2 = q.float().chunk(2, -1)
                k1, k2 = k.float().chunk(2, -1)

            def score(a, b):
                if self.mode == "split_gn":
                    a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)
                    b = b * torch.rsqrt(b.square().mean(-1, keepdim=True) + 1e-6)
                s = a @ b.transpose(-1, -2) / (a.shape[-1] ** 0.5)
                if bias is not None:
                    s = s + bias.float()
                p = s.masked_fill(~mask, -torch.finfo(s.dtype).max).softmax(-1) * mask
                return p / p.sum(-1, keepdim=True).clamp_min(1e-20)

            if self.input_lambda:
                if x is None:
                    raise ValueError("Published input-projected lambda requires hidden states x")
                lam = F.linear(x.float(), self.lambda_proj.weight.float(), self.lambda_proj.bias.float())
                lam = lam.transpose(1, 2).unsqueeze(-1).sigmoid()
            else:
                lambda_input = q1 if self.mode == "published" else q.float()
                lam = F.linear(lambda_input, self.lambda_proj.weight.float(), self.lambda_proj.bias.float()).sigmoid()
            return score(q1, k1) - lam * score(q2, k2)

    def normalize(self, x: Tensor) -> Tensor:
        if self.mode == "published":
            return x
        assert self.norm_weight is not None and self.norm_bias is not None
        # One group per head AND token: sequence-wide GroupNorm breaks causality.
        y = x.float()
        y = (y - y.mean(-1, keepdim=True)) * torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + 1e-5)
        return (y * self.norm_weight.float() + self.norm_bias.float()).to(x.dtype)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None, *, x: Tensor | None = None
    ) -> Tensor:
        if mask is None:
            t, s = q.shape[-2], k.shape[-2]
            mask = torch.arange(s, device=q.device)[None, :] <= (torch.arange(t, device=q.device) + s - t)[:, None]
        with safe_autocast_disabled(q.device.type):
            return self.normalize(self.weights(q, k, mask, x=x) @ v.float()).to(v.dtype)


class CopyPasteLMHead(nn.Module):
    """Normalized log probabilities blending vocabulary and causal pointer copy.

    ``lm_logits`` optionally supplies a tied external head's logits. Repeated
    input IDs accumulate pointer probability; current input tokens are seen.
    """

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.copy_q = nn.Linear(d_model, d_model, bias=False)
        self.copy_k = nn.Linear(d_model, d_model, bias=False)
        self.p_copy = nn.Linear(d_model, 1)
        self.vocab_size = vocab_size

    def forward(self, x: Tensor, input_ids: Tensor, lm_logits: Tensor | None = None) -> Tensor:
        if input_ids.shape != x.shape[:2]:
            raise ValueError("input_ids must align with hidden tokens")
        logits = self.lm_head(x) if lm_logits is None else lm_logits
        q, k = self.copy_q(x), self.copy_k(x)
        gate = self.p_copy(x).float()
        with safe_autocast_disabled(x.device.type):
            scores = q.float() @ k.float().transpose(-1, -2) / x.shape[-1] ** 0.5
            t = x.shape[1]
            causal = torch.arange(t, device=x.device)[None, :] <= torch.arange(t, device=x.device)[:, None]
            pointer = scores.masked_fill(~causal, -torch.inf).softmax(-1)
            copy = scores.new_zeros((*x.shape[:2], self.vocab_size)).scatter_add(
                -1, input_ids[:, None, :].expand(-1, t, -1), pointer
            )
            # Preserve log-space stability even for saturated copy gates.
            return torch.logaddexp(
                F.logsigmoid(-gate) + logits.float().log_softmax(-1), F.logsigmoid(gate) + copy.clamp_min(1e-30).log()
            )


class ReplaySSMCache:
    """Owned snapshots and replay of a possibly in-place recurrent step function.

    ``step_fn(state, x_step)`` returns the new state. With no step function,
    this is an input buffer only. Rollback restores the nearest checkpoint
    and replays its retained prefix; returned states never alias checkpoints.
    """

    def __init__(self, step_fn=None, initial_state=None, checkpoint_interval: int = 16):
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")
        self.step_fn, self.checkpoint_interval = step_fn, checkpoint_interval
        self.inputs: list[Tensor] = []
        self.state = self._clone(initial_state)
        self.checkpoints = {0: self._clone(initial_state)}

    @staticmethod
    def _clone(value):
        if isinstance(value, Tensor):
            return value.detach().clone()
        if isinstance(value, dict):
            return {k: ReplaySSMCache._clone(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(ReplaySSMCache._clone(v) for v in value)
        import copy

        return copy.deepcopy(value)

    def push(self, x_step: Tensor):
        self.inputs.append(self._clone(x_step))
        if self.step_fn is not None:
            self.state = self.step_fn(self._clone(self.state), self._clone(x_step))
        if len(self.inputs) % self.checkpoint_interval == 0:
            self.checkpoints[len(self.inputs)] = self._clone(self.state)
        return self._clone(self.state)

    def rollback(self, n_tokens: int):
        if not isinstance(n_tokens, int) or not 0 <= n_tokens <= len(self.inputs):
            raise ValueError("rollback count must fit the retained input buffer")
        target = len(self.inputs) - n_tokens
        checkpoint = max(i for i in self.checkpoints if i <= target)
        state = self._clone(self.checkpoints[checkpoint])
        if self.step_fn is not None:
            for x in self.inputs[checkpoint:target]:
                state = self.step_fn(state, self._clone(x))
        self.state = state
        del self.inputs[target:]
        self.checkpoints = {i: s for i, s in self.checkpoints.items() if i <= target}
        return self._clone(state)
