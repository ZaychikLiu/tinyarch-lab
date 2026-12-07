"""Portable weight/activation quant-dequant experiments, not hardware kernels.

All format arithmetic uses FP32, so FP8/FP4 simulation also works on CPU/MPS.
The randomized Hadamard transform has deterministic signs and an explicit inverse.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..models._utils import safe_autocast_disabled
from .parity import _finite_report


def stochastic_round(x: Tensor, scale: Tensor, generator=None) -> Tensor:
    """Unbiased rounding to the lattice ``scale * Z`` (positive finite scales only)."""
    scale = torch.as_tensor(scale, device=x.device, dtype=torch.float32)
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError("scale must be positive")
    return _round_lattice(x, scale, generator)


def _round_lattice(x, scale, generator=None):
    y = x.float() / scale
    lo = y.floor()
    noise = torch.rand(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    return ((lo + (noise < y - lo)) * scale).to(x.dtype)


def _signs(n: int, device) -> Tensor:
    # Fixed integer hash, independent of global RNG and host/device RNG algorithms.
    i = torch.arange(n, device=device, dtype=torch.int64)
    bits = ((i * 1103515245 + 12345) >> 16) & 1
    return bits.float() * 2 - 1


def _hadamard(x: Tensor) -> Tensor:
    n = x.shape[-1]
    y = x.float()
    h = 1
    while h < n:
        z = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a, b = z[..., 0, :], z[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape_as(y)
        h *= 2
    return y / math.sqrt(n)


def fast_hadamard_transform(x: Tensor) -> Tensor:
    """Return orthogonal RHT ``H D x``, padding the last axis to a power of 2.

    The padded axis is retained: truncation would destroy orthogonality. Inverse
    is ``D H y`` followed by trimming to the original last-axis length.
    """
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("RHT requires a nonempty last dimension")
    n = 1 << (x.shape[-1] - 1).bit_length()
    y = F.pad(x.float(), (0, n - x.shape[-1]))
    return _hadamard(y * _signs(n, x.device)).to(x.dtype)


def _e4m3(x: Tensor, stochastic: bool = False, *, generator: torch.Generator | None = None) -> Tensor:
    """Finite E4M3: subnormal spacing 2^-9, normal exponents -6..8."""
    y = x.float().clamp(-448, 448)
    magnitude = y.abs()
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0**-6)))
    spacing = torch.pow(2.0, exponent - 3)
    if stochastic:
        return _round_lattice(y, spacing, generator=generator).clamp(-448, 448)
    return (torch.round(y / spacing) * spacing).clamp(-448, 448)


def _e2m1(x: Tensor, stochastic: bool = False, *, generator: torch.Generator | None = None) -> Tensor:
    levels = x.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    a = x.abs().clamp(max=6)
    idx = (a.unsqueeze(-1) >= levels).sum(-1).sub(1).clamp(0, 6)
    lo, hi = levels[idx], levels[idx + 1]
    if stochastic:
        noise = torch.rand(a.shape, device=a.device, dtype=a.dtype, generator=generator)
        use_hi = noise < (a - lo) / (hi - lo)
    else:
        # Round midpoint ties to the even encoding (IEEE-style nearest-even).
        fraction = (a - lo) / (hi - lo)
        use_hi = (fraction > 0.5) | ((fraction == 0.5) & ((idx & 1) == 1))
    return torch.where(use_hi, hi, lo) * x.sign()


def _blocks(x: Tensor, size: int) -> tuple[Tensor, int]:
    n = x.shape[-1]
    padded = F.pad(x, (0, (-n) % size))
    return padded.reshape(*x.shape[:-1], -1, size), n


def _four_over_six(
    x: Tensor,
    stochastic: bool = False,
    master: bool = True,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Block-32 E2M1 compute, optionally preceded by finite E3M2 master rounding.

    E3M2 uses bias 3, subnormal spacing 1/16 and maximum 28. Separate
    power-of-two scales model master storage and compute; no state is mutated.
    """
    shape = x.shape
    y = x.float().reshape(1) if x.ndim == 0 else x.float()
    blocks, width = _blocks(y, 32)
    tiny = torch.finfo(torch.float32).tiny
    if master:
        scale = torch.pow(
            2.0, torch.ceil(torch.log2((blocks.abs().amax(-1, keepdim=True) / 28).clamp_min(tiny))).clamp(-127, 127)
        )
        value = (blocks / scale).clamp(-28, 28)
        spacing = torch.pow(2.0, value.abs().clamp_min(0.25).log2().floor() - 2)
        value = (
            _round_lattice(value, spacing, generator=generator)
            if stochastic
            else torch.round(value / spacing) * spacing
        )
        blocks = value.clamp(-28, 28) * scale
    scale = torch.pow(
        2.0, torch.ceil(torch.log2((blocks.abs().amax(-1, keepdim=True) / 6).clamp_min(tiny))).clamp(-127, 127)
    )
    return (
        (_e2m1(blocks / scale, stochastic, generator=generator) * scale)
        .flatten(-2)[..., :width]
        .reshape(shape)
        .to(x.dtype)
    )


def apply_2_4_sparsity(tensor: Tensor) -> Tensor:
    """Keep the two largest magnitudes in each last-axis block of four.

    Returns a new tensor; selected zeros stay zero. Incomplete blocks are
    rejected because padding/trimming would violate exact 2:4 selection.
    """
    if tensor.ndim == 0 or tensor.shape[-1] % 4:
        raise ValueError("2:4 sparsity requires a last dimension divisible by four")
    blocks = tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // 4, 4)
    indices = blocks.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, indices, True)
    return torch.where(mask, blocks, 0).reshape_as(tensor)


@torch.no_grad()
def check_odo_precision(q: Tensor, k: Tensor, v: Tensor, dO: Tensor) -> dict[str, float]:
    """Measure OdO backward bias from storing O in BF16 (round-to-nearest).

    Uses unscaled, noncausal ``softmax(Q K^T) V`` as specified by this
    diagnostic. ONLY O is cast; both row reductions accumulate in FP32.
    """
    if min(q.ndim, k.ndim, v.ndim, dO.ndim) < 2:
        raise ValueError("OdO inputs require sequence and feature dimensions")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible attention dimensions")
    if any(not x.is_floating_point() for x in (q, k, v, dO)):
        raise TypeError("OdO inputs must be floating point")
    with safe_autocast_disabled(q.device.type):
        output = (q.float() @ k.float().mT).softmax(-1) @ v.float()
        if output.shape != dO.shape or output.numel() == 0:
            raise ValueError("dO must match the nonempty attention output")
        reference = (output * dO.float()).sum(-1)
        truncated = (output.to(torch.bfloat16).float() * dO.float()).sum(-1)
        difference = truncated - reference
    return _finite_report(
        {
            "max_abs_diff": float(difference.abs().max()),
            "mean_abs_diff": float(difference.abs().mean()),
            "mean_bias": float(difference.mean()),
        }
    )


class DelayedAmaxHistory:
    """Fixed-window ring buffer of historical tensor amax values for delayed FP8/FP4 scaling."""

    def __init__(self, history_len: int = 16):
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
            raise ValueError("history_len must be a positive integer")
        self.history_len = history_len
        self._values: deque[float] = deque(maxlen=history_len)

    @property
    def history(self) -> tuple[float, ...]:
        return tuple(self._values)

    @property
    def amax(self) -> float | None:
        return max(self._values) if self._values else None

    def record(self, x: Tensor | float) -> float:
        val = float(x.detach().abs().max()) if isinstance(x, Tensor) else float(abs(x))
        if not math.isfinite(val):
            raise ValueError("amax history value must be finite")
        self._values.append(val)
        return val


def _resolve_delayed_amax(delayed_amax_history: DelayedAmaxHistory | Sequence[float] | Tensor | None) -> float | None:
    if delayed_amax_history is None:
        return None
    if isinstance(delayed_amax_history, DelayedAmaxHistory):
        return delayed_amax_history.amax
    if isinstance(delayed_amax_history, Tensor):
        vals = delayed_amax_history.detach().float().reshape(-1).tolist()
    elif isinstance(delayed_amax_history, Sequence) and not isinstance(delayed_amax_history, (str, bytes)):
        vals = [float(v) for v in delayed_amax_history]
    else:
        raise TypeError("delayed_amax_history must be a DelayedAmaxHistory, sequence, or Tensor")
    if not vals:
        return None
    if any(not math.isfinite(v) or v < 0 for v in vals):
        raise ValueError("delayed_amax_history values must be finite and nonnegative")
    return float(max(vals))


def quantize_dequantize(
    x: Tensor,
    mode: str,
    stochastic_rounding: bool = False,
    *,
    per_token: bool = False,
    generator: torch.Generator | None = None,
    delayed_amax_history: DelayedAmaxHistory | Sequence[float] | Tensor | None = None,
) -> Tensor:
    """Simulate the named storage format and return the original shape/dtype.

    MX uses one power-of-two (UE8M0) scale per block. NVFP4 uses an E4M3
    block scale plus a tensor-level FP32 scale, and deliberately has no RHT.
    For activations, per_token=True limits tensor-scale statistics to each row.
    ``four_over_six`` rounds through E3M2 master storage before E2M1 compute;
    distortion measurement uses E2M1 alone for transient activations.
    """
    if mode == "fp32":
        return x.float()
    if mode in ("bf16", "fp16"):
        if not x.is_floating_point():
            raise TypeError("quantization expects floating point input")
        if x.numel() == 0:
            return x.clone()
        target_dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        if not stochastic_rounding:
            return x.to(target_dtype).to(x.dtype)
        finfo = torch.finfo(target_dtype)
        mantissa = 7 if target_dtype == torch.bfloat16 else 10
        min_exp = -126 if target_dtype == torch.bfloat16 else -14
        y = x.float()
        exponent = torch.floor(torch.log2(y.abs().clamp_min(2.0**min_exp)))
        spacing = torch.pow(2.0, exponent - mantissa)
        rounded = _round_lattice(y.clamp(-finfo.max, finfo.max), spacing, generator=generator)
        finite_mask = torch.isfinite(y) & (y.abs() <= finfo.max)
        return torch.where(finite_mask, rounded.to(target_dtype).float(), y.to(target_dtype).float()).to(x.dtype)
    valid = {"fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if mode not in valid:
        raise ValueError(f"Unknown precision mode: {mode}")
    if not x.is_floating_point():
        raise TypeError("quantization expects floating point input")
    if x.numel() == 0:
        return x.clone()
    if mode == "four_over_six":
        return _four_over_six(x, stochastic_rounding, generator=generator)
    hist_amax = _resolve_delayed_amax(delayed_amax_history)
    shape, dtype = x.shape, x.dtype
    y = x.float().reshape(1) if x.ndim == 0 else x.float()
    tiny = torch.finfo(torch.float32).tiny
    if mode == "fp8_tensor":
        if hist_amax is not None and not per_token:
            peak = torch.tensor(hist_amax, device=y.device, dtype=torch.float32)
        else:
            peak = y.abs().amax(-1, keepdim=True) if per_token else y.abs().max()
        scale = (peak / 448).clamp_min(tiny)
        return (_e4m3(y / scale, stochastic_rounding, generator=generator) * scale).reshape(shape).to(dtype)
    original_width = y.shape[-1]
    if mode == "mxfp4_rht":
        y = fast_hadamard_transform(y)
    width = y.shape[-1]
    size = {"fp8_block": 128, "mxfp8": 32, "mxfp4_rht": 32, "nvfp4": 16}[mode]
    blocks, _ = _blocks(y, size)
    peak = blocks.abs().amax(-1, keepdim=True)
    if hist_amax is not None and not per_token and mode != "nvfp4":
        peak = torch.full_like(peak, hist_amax)
    limit = 448.0 if mode in ("fp8_block", "mxfp8") else 6.0
    scale = (peak / limit).clamp_min(tiny)
    if mode in ("mxfp8", "mxfp4_rht"):
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale)).clamp(-127, 127))
    elif mode == "nvfp4":
        if hist_amax is not None and not per_token:
            peak_scale = torch.tensor(hist_amax / 6.0, device=y.device, dtype=torch.float32)
        else:
            peak_scale = scale.amax(-2, keepdim=True) if per_token else scale.max()
        tensor_scale = (peak_scale / 448).clamp_min(tiny)
        scale = (_e4m3(scale / tensor_scale) * tensor_scale).clamp_min(tiny)
    q = (
        _e4m3(blocks / scale, stochastic_rounding, generator=generator)
        if limit == 448.0
        else _e2m1(blocks / scale, stochastic_rounding, generator=generator)
    )
    y = (q * scale).flatten(-2)[..., :width]
    if mode == "mxfp4_rht":
        y = (_hadamard(y) * _signs(width, y.device))[..., :original_width]
    return y.reshape(shape).to(dtype)


def _logits(output) -> Tensor:
    return output["logits"] if isinstance(output, dict) else output


def _candidate_quant_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    protected: set[int] = set()
    if hasattr(model, "parameter_groups_by_role"):
        roles = model.parameter_groups_by_role()
        for role in ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd"):
            protected.update(id(p) for p in roles.get(role, []))
    islands = ("norm", "router", "lm_head", "beta", "decay", "dt_proj")
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and id(module.weight) not in protected
        and not any(word in name.lower() for word in islands)
        and not ("gate" in name.lower() and any(word in name.lower() for word in ("mixer", "attn", "attention")))
    ]


def _ste_qdq(
    x: Tensor,
    mode: str,
    *,
    stochastic_rounding: bool = False,
    is_weight: bool = False,
    generator: torch.Generator | None = None,
) -> Tensor:
    q = (
        _four_over_six(x.float(), stochastic=stochastic_rounding, master=is_weight, generator=generator)
        if mode == "four_over_six"
        else quantize_dequantize(
            x.float(),
            mode,
            stochastic_rounding=stochastic_rounding,
            per_token=not is_weight,
            generator=generator,
        )
    )
    return x.float() + (q - x.float()).detach()


class _AsymmetricQDQSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fwd_mode, bwd_mode, stochastic_rounding, is_weight, generator):
        ctx.bwd_mode = bwd_mode
        ctx.stochastic_rounding = stochastic_rounding
        ctx.is_weight = is_weight
        ctx.generator = generator
        ctx.x_dtype = x.dtype
        with torch.no_grad():
            q = (
                _four_over_six(x.float(), stochastic=stochastic_rounding, master=is_weight, generator=generator)
                if fwd_mode == "four_over_six"
                else quantize_dequantize(
                    x.float(),
                    fwd_mode,
                    stochastic_rounding=stochastic_rounding,
                    per_token=not is_weight,
                    generator=generator,
                )
            )
        return q.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None, None, None
        with torch.no_grad():
            if ctx.bwd_mode == "fp32":
                grad_q = grad_output.float()
            else:
                grad_q = (
                    _four_over_six(
                        grad_output.float(), stochastic=ctx.stochastic_rounding, master=False, generator=ctx.generator
                    )
                    if ctx.bwd_mode == "four_over_six"
                    else quantize_dequantize(
                        grad_output.float(),
                        ctx.bwd_mode,
                        stochastic_rounding=ctx.stochastic_rounding,
                        per_token=not ctx.is_weight,
                        generator=ctx.generator,
                    )
                )
        return grad_q.to(ctx.x_dtype), None, None, None, None, None


def asymmetric_qdq_ste(
    x: Tensor,
    fwd_mode: str = "nvfp4",
    bwd_mode: str = "mxfp8",
    *,
    stochastic_rounding: bool = False,
    is_weight: bool = False,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Asymmetric quantize-dequantize STE: ``fwd_mode`` in forward, ``bwd_mode`` on backward gradients."""
    valid = {"fp32", "bf16", "fp16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if fwd_mode not in valid or bwd_mode not in valid:
        raise ValueError(f"Unknown precision mode in asymmetric_qdq_ste: {fwd_mode!r}, {bwd_mode!r}")
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("asymmetric_qdq_ste requires a floating-point Tensor")
    if x.numel() == 0:
        return x.clone()
    return _AsymmetricQDQSTE.apply(x, fwd_mode, bwd_mode, bool(stochastic_rounding), bool(is_weight), generator)


@contextlib.contextmanager
def _temporary_attr(module, name, value):
    sentinel = object()
    original = module.__dict__.get(name, sentinel)
    setattr(module, name, value)
    try:
        yield
    finally:
        if original is sentinel:
            delattr(module, name)
        else:
            setattr(module, name, original)


@contextlib.contextmanager
def disable_precision_sim(model: nn.Module):
    """Temporarily restore unsimulated Linear calls and disable automatic simulation."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(_temporary_attr(model, "_disable_precision_sim", True))
        for module, forward in getattr(model, "_precision_original_forwards", {}).items():
            stack.enter_context(_temporary_attr(module, "forward", forward))
        if isinstance(getattr(model, "blocks", None), _CheckpointBlockList):
            view = model.blocks
            model.blocks = view.original_blocks
            stack.callback(setattr, model, "blocks", view)
        yield


class _CheckpointBlockCall:
    """Callable captured by ModularLM's checkpoint, retaining the exact Linear forwards."""

    def __init__(self, block, forwards):
        self.block = block
        self.forwards = [(module, forwards[module]) for module in block.modules() if module in forwards]

    def __getattr__(self, name):
        return getattr(self.block, name)

    def __call__(self, *args, **kwargs):
        with contextlib.ExitStack() as stack:
            for module, forward in self.forwards:
                if module.forward is not forward:
                    stack.enter_context(_temporary_attr(module, "forward", forward))
            return self.block(*args, **kwargs)


class _CheckpointBlockList(nn.ModuleList):
    """Keep the registered modules and parameter names, specializing indexed block calls."""

    def __init__(self, blocks, forwards):
        super().__init__(blocks)
        # The view already registers every child under its original name.
        object.__setattr__(self, "original_blocks", blocks)
        self.calls = [_CheckpointBlockCall(block, forwards) for block in blocks]

    def __getitem__(self, index):
        return self.calls[index]


@contextlib.contextmanager
def _simulated_forwards(model, forwards):
    with contextlib.ExitStack() as stack:
        stack.enter_context(disable_precision_sim(model))
        originals = {module: module.forward for module in forwards}
        stack.enter_context(_temporary_attr(model, "_precision_original_forwards", originals))
        for module, forward in forwards.items():
            stack.enter_context(_temporary_attr(module, "forward", forward))
        if (
            model.training
            and getattr(model, "_activation_checkpointing", False)
            and isinstance(getattr(model, "blocks", None), nn.ModuleList)
        ):
            # The checkpoint closure captures an indexed block during forward and
            # calls it again after the precision context exits. PyTorch replays RNG.
            blocks = model.blocks
            model.blocks = _CheckpointBlockList(blocks, forwards)
            stack.callback(setattr, model, "blocks", blocks)
        yield


@contextlib.contextmanager
def precision_sim_context(
    model: nn.Module,
    mode: str | None = None,
    *,
    stochastic_rounding: bool | None = None,
    generator: torch.Generator | None = None,
):
    """Temporarily simulate low-precision Linear ops via STE hooks without mutating weights."""
    cfg = getattr(model, "config", None)
    eff_mode = getattr(cfg, "precision_sim", "fp32") if mode is None else mode
    if eff_mode == "fp32":
        with disable_precision_sim(model):
            yield
        return
    valid = {"bf16", "fp16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if eff_mode not in valid:
        raise ValueError(f"Unknown precision mode: {eff_mode}")
    stochastic = (
        bool(getattr(cfg, "stochastic_rounding", False)) if stochastic_rounding is None else bool(stochastic_rounding)
    )
    candidates = _candidate_quant_linears(model)

    def _make_sim_forward(mod: nn.Linear, precision: str = eff_mode, sr: bool = stochastic):
        def simulate(input_tensor: Tensor) -> Tensor:
            inputs = _ste_qdq(input_tensor, precision, stochastic_rounding=sr, is_weight=False, generator=generator)
            weight = _ste_qdq(mod.weight, precision, stochastic_rounding=sr, is_weight=True, generator=generator)
            bias = mod.bias.float() if mod.bias is not None else None
            return F.linear(inputs, weight, bias).to(input_tensor.dtype)

        return simulate

    with _simulated_forwards(model, {module: _make_sim_forward(module) for _, module in candidates}):
        yield


def measure_precision_distortion(
    model,
    input_ids,
    modes=("bf16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"),
    *,
    stochastic_rounding: bool | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate quantized Linear inputs/weights without mutating any parameters.

    Norms, routers, output head, and linear-attention gates remain FP32 islands.
    This is numerical simulation; it makes no latency or hardware claims.
    """
    from .parity import compute_logit_parity

    training = [(module, module.training) for module in model.modules()]
    stochastic = (
        bool(getattr(getattr(model, "config", None), "stochastic_rounding", False))
        if stochastic_rounding is None
        else bool(stochastic_rounding)
    )
    results = {}
    try:
        model.eval()
        with torch.no_grad(), disable_precision_sim(model), safe_autocast_disabled(input_ids.device.type):
            reference = _logits(model(input_ids)).float().clone()
            for mode in modes:
                with precision_sim_context(model, mode, stochastic_rounding=stochastic):
                    candidate = _logits(model(input_ids)).float()
                parity = compute_logit_parity(reference, candidate)
                metrics = {
                    key: parity[key] for key in ("finite", "max_abs_diff", "cosine_sim", "top20_kl", "top1_flip_rate")
                }
                metrics["mse"] = float((reference - candidate).square().mean())
                results[mode] = _finite_report(metrics)
    finally:
        for module, flag in training:
            module.training = flag
    return results


def rht_protected_reduce(tensors, mode: str = "fp8_tensor", seed: int = 0) -> Tensor:
    """Sum quantized tensors in one common randomized Hadamard basis (FP32).

    Last axes are padded before rotation and trimmed only after inversion.
    Compare against ``sum(quantize_dequantize(x, mode) for x in tensors)``;
    RHT reduces outlier sensitivity, but does not guarantee lower error.
    """
    tensors = list(tensors)
    if not tensors or tensors[0].ndim == 0 or tensors[0].numel() == 0:
        raise ValueError("Expected nonempty tensors with a feature axis")
    first = tensors[0]
    if any(x.shape != first.shape or x.device != first.device or not x.is_floating_point() for x in tensors):
        raise ValueError("Reduction tensors must have matching shapes/devices and floating dtype")
    width = first.shape[-1]
    n = 1 << (width - 1).bit_length()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(2, (n,), generator=rng) * 2 - 1).to(first.device).float()
    transformed = [
        quantize_dequantize(_hadamard(F.pad(x.float(), (0, n - width)) * signs), mode).float() for x in tensors
    ]
    return (_hadamard(torch.stack(transformed).sum(0)) * signs)[..., :width]


def _quantize_sequence_v(v: Tensor, block_size: int, causal: bool) -> Tensor:
    """Sequence-axis E4M3 blocks, with power-of-two scales per feature."""
    pieces = []
    for start in range(0, v.shape[-2], block_size):
        block = v[..., start : start + block_size, :].float()
        peak = block.abs().cummax(-2).values if causal else block.abs().amax(-2, keepdim=True)
        scale = torch.pow(2.0, (peak / 448).clamp_min(torch.finfo(torch.float32).tiny).log2().ceil().clamp(-127, 127))
        pieces.append(_e4m3(block / scale) * scale)
    return torch.cat(pieces, dim=-2).to(v.dtype)


def quantize_v_causal_prefix(v: Tensor, mode: str = "mxfp8", block_size: int = 16) -> Tensor:
    """Quantize [ ..., sequence, feature ] with prefix-only sequence block scales.

    Each token's scale uses only earlier tokens in its block and itself. This
    is a causal reference representation, not a shared-scale MX hardware tile.
    """
    if v.ndim < 2 or v.numel() == 0 or not v.is_floating_point():
        raise ValueError("v must be a nonempty floating sequence/feature tensor")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be positive")
    if mode == "fp32":
        return v.float()
    if mode != "mxfp8":
        raise ValueError("Causal sequence quantization supports mxfp8 or fp32")
    return _quantize_sequence_v(v, block_size, causal=True)


@torch.no_grad()
def check_v_quant_causality_leak(q: Tensor, k: Tensor, v: Tensor, block_size: int = 16) -> dict[str, Any]:
    """Perturb each future V token; report maximal earlier-output changes.

    Q/K stay fixed and attention is causal. The naive path shares sequence
    scales; the prefix path cannot depend on a future outlier (MatX, 2026).
    """
    quantize_v_causal_prefix(v, block_size=block_size)
    if (
        q.ndim < 2
        or k.ndim < 2
        or q.shape[-2] != k.shape[-2]
        or k.shape[-2] != v.shape[-2]
        or q.shape[-1] != k.shape[-1]
    ):
        raise ValueError("Expected matching self-attention sequence lengths and Q/K features")
    length = v.shape[-2]
    with safe_autocast_disabled(q.device.type):
        scores = q.float() @ k.float().mT / math.sqrt(q.shape[-1])
        mask = torch.ones(length, length, device=q.device, dtype=torch.bool).tril()
        probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        base_naive = probs @ _quantize_sequence_v(v, block_size, False).float()
        base_causal = probs @ quantize_v_causal_prefix(v, block_size=block_size).float()
        naive_error = base_naive.new_zeros(())
        causal_error = base_causal.new_zeros(())
        finite = torch.isfinite(base_naive).all() & torch.isfinite(base_causal).all()
        for index in range(1, length):
            changed = v.clone()
            peak = v[..., : index + 1, :].float().abs().max().clamp_min(1.0)
            changed[..., index, :] = (peak * 1024).clamp_max(torch.finfo(v.dtype).max / 2).to(v.dtype)
            naive = probs @ _quantize_sequence_v(changed, block_size, False).float()
            causal = probs @ quantize_v_causal_prefix(changed, block_size=block_size).float()
            finite = finite & torch.isfinite(naive).all() & torch.isfinite(causal).all()
            naive_error = torch.maximum(naive_error, (naive[..., :index, :] - base_naive[..., :index, :]).abs().max())
            causal_error = torch.maximum(
                causal_error, (causal[..., :index, :] - base_causal[..., :index, :]).abs().max()
            )
        if not bool(finite & torch.isfinite(naive_error) & torch.isfinite(causal_error)):
            return {"finite": False, "naive_max_abs_diff": None, "causal_max_abs_diff": None, "leak_detected": None}
        return {
            "finite": True,
            "naive_max_abs_diff": float(naive_error),
            "causal_max_abs_diff": float(causal_error),
            "leak_detected": bool(naive_error > 0),
        }


KV_QUANT_MODES = (
    "fp8_e4m3",
    "k_smooth_fp8",
    "kivi_int4",
    "kivi_int2",
    "qjl_1bit",
    "turboquant_3bit",
)
PTQ_LINEAR_MODES = ("rtn_w4a16", "awq_w4a16", "smoothquant_w8a8", "quarot_w4a4")
_TURBOQUANT_3BIT_CENTROIDS = (
    -2.1519,
    -1.3439,
    -0.7560,
    -0.2451,
    0.2451,
    0.7560,
    1.3439,
    2.1519,
)


def _seeded_signs(n: int, device, seed: int) -> Tensor:
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.randint(2, (n,), generator=rng) * 2 - 1).to(device=device, dtype=torch.float32)


def _asym_int_quant_axis(x: Tensor, bits: int, group_size: int, axis: int) -> Tensor:
    qmax = (1 << bits) - 1
    tiny = torch.finfo(torch.float32).tiny
    moved = x.float().movedim(axis, -1)
    orig_len = moved.shape[-1]
    eff_group = max(1, min(group_size, orig_len))
    groups, _ = _blocks(moved, eff_group)
    if orig_len % eff_group:
        # Repeat the last observed value in padding so it cannot shift either extremum.
        groups[..., -1, orig_len % eff_group :] = moved[..., -1:]
    z_min = groups.amin(dim=-1, keepdim=True)
    z_max = groups.amax(dim=-1, keepdim=True)
    scale = ((z_max - z_min) / qmax).clamp_min(tiny)
    q = torch.round((groups - z_min) / scale).clamp(0, qmax)
    deq = (q * scale + z_min).flatten(-2)[..., :orig_len]
    return deq.movedim(-1, axis).to(x.dtype)


def _asym_int_quant_causal_seq(x: Tensor, bits: int, group_size: int) -> Tensor:
    """Asymmetric integer quant-dequant along sequence axis -2 using causal prefix min/max."""
    qmax = (1 << bits) - 1
    tiny = torch.finfo(torch.float32).tiny
    xf = x.float()
    seq_len = xf.shape[-2]
    eff_group = max(1, min(group_size, seq_len))
    pieces = []
    for start in range(0, seq_len, eff_group):
        block = xf[..., start : start + eff_group, :]
        z_min = block.cummin(dim=-2).values
        z_max = block.cummax(dim=-2).values
        scale = ((z_max - z_min) / qmax).clamp_min(tiny)
        q = torch.round((block - z_min) / scale).clamp(0, qmax)
        pieces.append(q * scale + z_min)
    return torch.cat(pieces, dim=-2).to(x.dtype)


def _causal_prefix_mean(x: Tensor) -> Tensor:
    """Running prefix mean along sequence axis -2 so token t never sees t' > t."""
    seq_len = x.shape[-2]
    counts_shape = [1] * x.ndim
    counts_shape[-2] = seq_len
    counts = torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype).reshape(counts_shape)
    return x.cumsum(dim=-2) / counts


def _quantize_kv_single(
    x: Tensor,
    mode: str,
    is_key: bool,
    group_size: int,
    seed: int,
    *,
    causal: bool = True,
) -> Tensor:
    xf = x.float()
    tiny = torch.finfo(torch.float32).tiny
    if mode == "fp8_e4m3":
        scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
        return (_e4m3(xf / scale) * scale).to(x.dtype)
    if mode == "k_smooth_fp8":
        if is_key:
            mu = _causal_prefix_mean(xf) if causal else xf.mean(dim=-2, keepdim=True)
            res = xf - mu
            scale = (res.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
            return (mu + _e4m3(res / scale) * scale).to(x.dtype)
        scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(tiny)
        return (_e4m3(xf / scale) * scale).to(x.dtype)
    if mode in ("kivi_int4", "kivi_int2"):
        bits = 4 if mode == "kivi_int4" else 2
        # KIVI quantizes K per-channel (sequence axis -2) and V per-token (feature axis -1).
        if is_key:
            if causal:
                return _asym_int_quant_causal_seq(xf, bits=bits, group_size=group_size).to(x.dtype)
            return _asym_int_quant_axis(xf, bits=bits, group_size=group_size, axis=-2).to(x.dtype)
        return _asym_int_quant_axis(xf, bits=bits, group_size=group_size, axis=-1).to(x.dtype)
    d = xf.shape[-1]
    n = 1 << (d - 1).bit_length()
    signs = _seeded_signs(n, xf.device, seed + (0 if is_key else 17))
    if mode == "qjl_1bit":
        mu = (_causal_prefix_mean(xf) if causal else xf.mean(dim=-2, keepdim=True)) if is_key else 0.0
        centered = xf - mu
        norm = centered.norm(dim=-1, keepdim=True)
        padded = F.pad(centered, (0, n - d))
        rot = _hadamard(padded * signs)
        sketch = torch.where(rot >= 0, 1.0, -1.0)
        scale = norm * math.sqrt(math.pi / (2.0 * n))
        recon = (_hadamard(sketch * scale) * signs)[..., :d]
        recon = torch.where(norm > 0, recon, torch.zeros_like(recon))
        return (mu + recon).to(x.dtype)
    if mode == "turboquant_3bit":
        norm = xf.norm(dim=-1, keepdim=True)
        padded = F.pad(xf, (0, n - d))
        rot = _hadamard(padded * signs)
        std = (rot.norm(dim=-1, keepdim=True) / math.sqrt(n)).clamp_min(tiny)
        z = rot / std
        centroids = xf.new_tensor(_TURBOQUANT_3BIT_CENTROIDS)
        idx = (z.unsqueeze(-1) - centroids).abs().argmin(dim=-1)
        q_rot = centroids[idx] * std
        recon = (_hadamard(q_rot) * signs)[..., :d]
        return torch.where(norm > 0, recon, torch.zeros_like(recon)).to(x.dtype)
    raise ValueError(f"Unknown KV quantization mode: {mode!r}")


def quantize_kv_cache(
    k: Tensor,
    v: Tensor | str | None = None,
    mode: str = "fp8_e4m3",
    *,
    group_size: int = 32,
    seed: int = 0,
    causal: bool = True,
) -> tuple[Tensor, Tensor] | Tensor:
    """Quantize/dequantize KV cache tensors under KV compression algorithms.

    When ``causal=True`` (the default), sequence-axis statistics for keys
    (K-smoothing means and KIVI channel min/max) use strictly causal prefix
    statistics so future tokens ``t' > t`` never leak into past tokens.
    """
    if isinstance(v, str):
        mode = v
        v_tensor = None
    else:
        v_tensor = v
    if mode not in KV_QUANT_MODES:
        raise ValueError(f"Unknown KV quantization mode: {mode!r}; expected one of {KV_QUANT_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not k.is_floating_point() or k.ndim < 2 or k.numel() == 0:
        raise ValueError("k must be a nonempty floating-point tensor with ndim >= 2")
    kq = _quantize_kv_single(k, mode, is_key=True, group_size=group_size, seed=seed, causal=causal)
    if v_tensor is None:
        return kq
    if not v_tensor.is_floating_point() or v_tensor.ndim < 2 or v_tensor.numel() == 0:
        raise ValueError("v must be a nonempty floating-point tensor with ndim >= 2")
    if k.shape[:-1] != v_tensor.shape[:-1]:
        raise ValueError("k and v must share batch/head/sequence leading dimensions")
    vq = _quantize_kv_single(v_tensor, mode, is_key=False, group_size=group_size, seed=seed, causal=causal)
    return kq, vq


@torch.no_grad()
def measure_kv_quant_distortion(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    modes: tuple[str, ...] = KV_QUANT_MODES,
    *,
    causal: bool = True,
    group_size: int = 32,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Measure KV-cache quantization distortion against FP32 causal/noncausal attention."""
    if any(not isinstance(t, Tensor) or not t.is_floating_point() or t.ndim < 2 or t.numel() == 0 for t in (q, k, v)):
        raise ValueError("q, k, v must be nonempty floating-point tensors with ndim >= 2")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2] or q.shape[:-2] != k.shape[:-2]:
        raise ValueError("Incompatible attention Q/K/V dimensions")
    tq, tk = q.shape[-2], k.shape[-2]
    if causal and tq > tk:
        raise ValueError("Causal queries cannot be longer than the KV cache")
    scale = 1.0 / math.sqrt(q.shape[-1])
    with safe_autocast_disabled(q.device.type):
        qf, kf, vf = q.float(), k.float(), v.float()
        if causal:
            row = torch.arange(tq, device=q.device) + tk - tq
            col = torch.arange(tk, device=q.device)
            mask = col[None, :] <= row[:, None]
        else:
            mask = torch.ones((tq, tk), device=q.device, dtype=torch.bool)
        scores_ref = (qf @ kf.mT) * scale
        scores_ref_masked = scores_ref.masked_fill(~mask, -torch.inf)
        probs_ref = scores_ref_masked.softmax(-1)
        out_ref = probs_ref @ vf
        k_norm = kf.norm().clamp_min(1e-12)
        v_norm = vf.norm().clamp_min(1e-12)
        results: dict[str, dict[str, float]] = {}
        for mode in modes:
            kq, vq = quantize_kv_cache(kf, vf, mode=mode, group_size=group_size, seed=seed, causal=causal)
            kqf, vqf = kq.float(), vq.float()
            scores_q = (qf @ kqf.mT) * scale
            probs_q = scores_q.masked_fill(~mask, -torch.inf).softmax(-1)
            out_q = probs_q @ vqf
            active_scores_diff = (scores_q - scores_ref).masked_select(mask)
            kl = (
                (probs_ref * (probs_ref.clamp_min(1e-20).log() - probs_q.clamp_min(1e-20).log()))
                .sum(-1)
                .mean()
                .clamp_min(0.0)
            )
            cos = F.cosine_similarity(
                out_ref.reshape(-1, out_ref.shape[-1]), out_q.reshape(-1, out_q.shape[-1]), dim=-1
            ).mean()
            results[mode] = _finite_report(
                {
                    "k_mse": float((kf - kqf).square().mean()),
                    "v_mse": float((vf - vqf).square().mean()),
                    "k_rel_error": float((kf - kqf).norm() / k_norm),
                    "v_rel_error": float((vf - vqf).norm() / v_norm),
                    "score_mse": float(active_scores_diff.square().mean()),
                    "score_max_abs_diff": float(active_scores_diff.abs().max()),
                    "attn_out_mse": float((out_ref - out_q).square().mean()),
                    "attn_out_max_abs_diff": float((out_ref - out_q).abs().max()),
                    "attn_out_cosine_sim": float(cos),
                    "attn_kl": float(kl),
                }
            )
        return results


def quantize_int_group(
    x: Tensor,
    bits: int = 4,
    group_size: int = 128,
    symmetric: bool = True,
    axis: int = -1,
) -> Tensor:
    """Group-wise symmetric or asymmetric integer quant-dequant along ``axis``."""
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("quantize_int_group requires a floating-point tensor")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer in [2, 8]")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if x.ndim == 0:
        raise ValueError("quantize_int_group requires at least 1 dimension")
    if axis < -x.ndim or axis >= x.ndim:
        raise ValueError("axis out of bounds")
    if x.numel() == 0:
        return x.clone()
    if not symmetric:
        return _asym_int_quant_axis(x, bits=bits, group_size=group_size, axis=axis)
    qmax = (1 << (bits - 1)) - 1
    tiny = torch.finfo(torch.float32).tiny
    moved = x.float().movedim(axis, -1)
    orig_len = moved.shape[-1]
    eff_group = max(1, min(group_size, orig_len))
    groups, _ = _blocks(moved, eff_group)
    scale = (groups.abs().amax(dim=-1, keepdim=True) / max(1, qmax)).clamp_min(tiny)
    q = torch.round(groups / scale).clamp(-qmax, qmax)
    deq = (q * scale).flatten(-2)[..., :orig_len]
    return deq.movedim(-1, axis).to(x.dtype)


def _awq_weight(wf, bias, activation_scale, samples, reference, alphas, group_size):
    best_weight = None
    best_error = None
    a16 = samples.half().float()
    for alpha in alphas:
        scale = activation_scale.pow(alpha).clamp(1e-4, 1e4)
        candidate = quantize_int_group(wf * scale, bits=4, group_size=group_size, symmetric=False) / scale
        error = (reference - F.linear(a16, candidate, bias)).square().mean()
        if best_weight is None:
            best_weight, best_error = candidate, error
        else:
            better = torch.isfinite(error) & (~torch.isfinite(best_error) | (error < best_error))
            best_weight = torch.where(better, candidate, best_weight)
            best_error = torch.where(better, error, best_error)
    return best_weight


@torch.no_grad()
def simulate_ptq_linear(
    x_or_linear: Tensor | nn.Linear,
    weight_or_x: Tensor,
    bias: Tensor | None = None,
    mode: str = "rtn_w4a16",
    *,
    group_size: int = 128,
    alpha: float | None = None,
    calib_x: Tensor | None = None,
) -> dict[str, Any]:
    """Simulate linear-layer PTQ under RTN W4A16, AWQ W4A16, SmoothQuant W8A8, or QuaRot W4A4.

    When ``calib_x`` is supplied, activation scales and AWQ alpha selection are
    computed strictly from ``calib_x`` so the evaluation input ``x`` never leaks
    into calibration scales.
    """
    if isinstance(x_or_linear, nn.Linear):
        x = weight_or_x
        weight = x_or_linear.weight
        bias = x_or_linear.bias if bias is None else bias
    else:
        x = x_or_linear
        weight = weight_or_x
    if mode not in PTQ_LINEAR_MODES:
        raise ValueError(f"Unknown PTQ mode: {mode!r}; expected one of {PTQ_LINEAR_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not isinstance(x, Tensor) or not isinstance(weight, Tensor):
        raise TypeError("Expected Tensor inputs")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError("PTQ simulation requires floating-point tensors")
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1] or x.numel() == 0 or weight.numel() == 0:
        raise ValueError("Incompatible x and weight shapes for linear projection")
    if calib_x is not None:
        if not isinstance(calib_x, Tensor) or not calib_x.is_floating_point():
            raise TypeError("calib_x must be a floating-point tensor")
        if calib_x.ndim < 1 or calib_x.shape[-1] != weight.shape[1] or calib_x.numel() == 0:
            raise ValueError("Incompatible calib_x shape for linear projection")
        if calib_x.device != x.device:
            raise ValueError("calib_x must share x device")
    if alpha is not None and (not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be finite and in [0, 1]")

    with safe_autocast_disabled(x.device.type):
        xf = x.float()
        wf = weight.float()
        bf = bias.float() if bias is not None else None
        calib_xf = calib_x.float() if calib_x is not None else xf
        ref = F.linear(xf, wf, bf)
        in_features = wf.shape[1]

        if mode == "rtn_w4a16":
            wq = quantize_int_group(wf, bits=4, group_size=group_size, symmetric=False)
            out = F.linear(xf.half().float(), wq, bf)
        elif mode == "awq_w4a16":
            s_x = calib_xf.reshape(-1, in_features).abs().mean(dim=0).clamp_min(1e-5)
            calib_ref = F.linear(calib_xf, wf, bf)
            alphas = (float(alpha),) if alpha is not None else (0.0, 0.25, 0.5, 0.75, 1.0)
            best_wq = _awq_weight(wf, bf, s_x, calib_xf, calib_ref, alphas, group_size)
            out = F.linear(xf.half().float(), best_wq, bf)
        elif mode == "smoothquant_w8a8":
            eff_alpha = 0.5 if alpha is None else float(alpha)
            s_x = calib_xf.reshape(-1, in_features).abs().amax(dim=0).clamp_min(1e-5)
            s_w = wf.abs().amax(dim=0).clamp_min(1e-5)
            s = (s_x.pow(eff_alpha) / s_w.pow(1.0 - eff_alpha)).clamp(1e-4, 1e4)
            xq = quantize_int_group(xf / s, bits=8, group_size=in_features, symmetric=True)
            wq = quantize_int_group(wf * s, bits=8, group_size=in_features, symmetric=True)
            out = F.linear(xq, wq, bf)
        else:  # quarot_w4a4
            x_rot = fast_hadamard_transform(xf)
            w_rot = fast_hadamard_transform(wf)
            g_sz = min(group_size, x_rot.shape[-1])
            xq = quantize_int_group(x_rot, bits=4, group_size=g_sz, symmetric=True)
            wq = quantize_int_group(w_rot, bits=4, group_size=g_sz, symmetric=True)
            out = F.linear(xq, wq, bf)

        diff = ref - out
        mse = float(diff.square().mean())
        max_abs = float(diff.abs().max())
        rel_err = float(diff.norm() / ref.norm().clamp_min(1e-12))
        cos = float(F.cosine_similarity(ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1]), dim=-1).mean())
        return _finite_report(
            {
                "output": out.to(x.dtype),
                "reference": ref.to(x.dtype),
                "mse": mse,
                "max_abs_diff": max_abs,
                "rel_error": rel_err,
                "cosine_sim": cos,
                "mode": mode,
                "scale_source": "calib" if calib_x is not None else "eval_fallback",
            }
        )


def _ptq_batch_inputs(batch, device: torch.device) -> tuple[Tensor, Tensor | None]:
    if isinstance(batch, dict):
        x = torch.as_tensor(batch["input_ids"], device=device)
        y = batch.get("targets", batch.get("labels"))
        y_t = torch.as_tensor(y, device=device) if y is not None else None
        return x, y_t
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return torch.as_tensor(batch[0], device=device), torch.as_tensor(batch[1], device=device)
    return torch.as_tensor(batch, device=device), None


@torch.no_grad()
def eval_quantized_model(
    model: nn.Module,
    eval_batches,
    *,
    calib_batches=None,
    mode: str = "rtn_w4a16",
    group_size: int = 128,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Evaluate PTQ-simulated model cleanly without eval-set calibration leakage or weight mutation.

    Data-dependent PTQ modes (``awq_w4a16`` and ``smoothquant_w8a8``) require
    ``calib_batches`` separate from ``eval_batches``. Caller model parameters,
    training flags, and forward hooks are never permanently modified.
    """
    from .parity import compute_logit_parity

    if mode not in PTQ_LINEAR_MODES:
        raise ValueError(f"Unknown PTQ mode: {mode!r}; expected one of {PTQ_LINEAR_MODES}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if alpha is not None and (not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be finite and in [0, 1]")
    if mode in ("awq_w4a16", "smoothquant_w8a8") and calib_batches is None:
        raise ValueError(f"PTQ mode {mode!r} requires calib_batches separate from eval_batches")

    eval_list = [eval_batches] if isinstance(eval_batches, (Tensor, dict)) else list(eval_batches)
    if not eval_list:
        raise ValueError("eval_batches must be nonempty")
    calib_list = (
        None
        if calib_batches is None
        else ([calib_batches] if isinstance(calib_batches, (Tensor, dict)) else list(calib_batches))
    )
    if calib_list is not None and not calib_list:
        raise ValueError("calib_batches must be nonempty when provided")

    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    training_flags = [(module, module.training) for module in model.modules()]
    candidates = _candidate_quant_linears(model)
    calibrated_layers: dict[int, dict[str, Tensor]] = {}

    try:
        model.eval()
        with disable_precision_sim(model), safe_autocast_disabled(device.type):
            # 1) Collect activation statistics strictly on calib_batches (never eval_batches).
            if calib_list is not None and mode in ("awq_w4a16", "smoothquant_w8a8"):
                stats: dict[int, dict[str, Any]] = {}
                calib_handles = []
                for _, mod in candidates:

                    def _make_capture(mod_id: int):
                        def capture_calib(m, args, output):
                            xf = args[0].detach().float().reshape(-1, m.weight.shape[1])
                            if xf.numel() == 0:
                                return
                            entry = stats.setdefault(
                                mod_id,
                                {
                                    "abs_sum": torch.zeros(xf.shape[1], device=xf.device, dtype=torch.float32),
                                    "abs_max": torch.zeros(xf.shape[1], device=xf.device, dtype=torch.float32),
                                    "count": 0,
                                    "samples": [],
                                },
                            )
                            entry["abs_sum"].add_(xf.abs().sum(dim=0))
                            entry["abs_max"] = torch.maximum(entry["abs_max"], xf.abs().amax(dim=0))
                            entry["count"] += xf.shape[0]
                            if mode == "awq_w4a16" and sum(s.shape[0] for s in entry["samples"]) < 256:
                                entry["samples"].append(
                                    xf[: max(1, 256 - sum(s.shape[0] for s in entry["samples"]))].clone()
                                )

                        return capture_calib

                    calib_handles.append(mod.register_forward_hook(_make_capture(id(mod))))
                try:
                    for batch in calib_list:
                        bx, _ = _ptq_batch_inputs(batch, device)
                        model(bx)
                finally:
                    for handle in calib_handles:
                        handle.remove()

                for _, mod in candidates:
                    wf = mod.weight.detach().float()
                    bf = mod.bias.detach().float() if mod.bias is not None else None
                    in_features = wf.shape[1]
                    entry = stats.get(id(mod))
                    if entry is None or entry["count"] == 0:
                        wq = quantize_int_group(
                            wf,
                            bits=4 if mode == "awq_w4a16" else 8,
                            group_size=group_size,
                            symmetric=(mode != "awq_w4a16"),
                        )
                        calibrated_layers[id(mod)] = {"wq": wq}
                    elif mode == "awq_w4a16":
                        s_x = (entry["abs_sum"] / entry["count"]).clamp_min(1e-5)
                        calib_xf = torch.cat(entry["samples"], dim=0)
                        calib_ref = F.linear(calib_xf, wf, bf)
                        alphas = (float(alpha),) if alpha is not None else (0.0, 0.25, 0.5, 0.75, 1.0)
                        best_wq = _awq_weight(wf, bf, s_x, calib_xf, calib_ref, alphas, group_size)
                        calibrated_layers[id(mod)] = {"wq": best_wq}
                    else:  # smoothquant_w8a8
                        eff_alpha = 0.5 if alpha is None else float(alpha)
                        s_x = entry["abs_max"].clamp_min(1e-5)
                        s_w = wf.abs().amax(dim=0).clamp_min(1e-5)
                        s = (s_x.pow(eff_alpha) / s_w.pow(1.0 - eff_alpha)).clamp(1e-4, 1e4)
                        wq = quantize_int_group(wf * s, bits=8, group_size=in_features, symmetric=True)
                        calibrated_layers[id(mod)] = {"wq": wq, "s": s}
            else:
                for _, mod in candidates:
                    wf = mod.weight.detach().float()
                    if mode == "rtn_w4a16":
                        calibrated_layers[id(mod)] = {
                            "wq": quantize_int_group(wf, bits=4, group_size=group_size, symmetric=False)
                        }
                    elif mode == "quarot_w4a4":
                        w_rot = fast_hadamard_transform(wf)
                        g_sz = min(group_size, w_rot.shape[-1])
                        calibrated_layers[id(mod)] = {
                            "wq": quantize_int_group(w_rot, bits=4, group_size=g_sz, symmetric=True)
                        }

            # 2) Run unquantized reference evaluation on eval_batches.
            ref_logits_list: list[Tensor] = []
            for batch in eval_list:
                bx, _ = _ptq_batch_inputs(batch, device)
                ref_logits_list.append(_logits(model(bx)).float().to("cpu", copy=True))

            # 3) Run frozen PTQ evaluation via temporary forward hooks (never modifying module weights).
            eval_handles = []
            for _, mod in candidates:
                layer_spec = calibrated_layers[id(mod)]

                def apply_ptq(m, args, output, spec=layer_spec):
                    xf = args[0].float()
                    bf = m.bias.float() if m.bias is not None else None
                    if mode == "smoothquant_w8a8" and "s" in spec:
                        in_features = m.weight.shape[1]
                        xq = quantize_int_group(xf / spec["s"], bits=8, group_size=in_features, symmetric=True)
                        return F.linear(xq, spec["wq"], bf).to(output.dtype)
                    if mode == "quarot_w4a4":
                        x_rot = fast_hadamard_transform(xf)
                        g_sz = min(group_size, x_rot.shape[-1])
                        xq = quantize_int_group(x_rot, bits=4, group_size=g_sz, symmetric=True)
                        return F.linear(xq, spec["wq"], bf).to(output.dtype)
                    if mode in ("awq_w4a16", "rtn_w4a16"):
                        xf = xf.half().float()
                    return F.linear(xf, spec["wq"], bf).to(output.dtype)

                eval_handles.append(mod.register_forward_hook(apply_ptq))

            cand_logits_list: list[Tensor] = []
            try:
                for batch in eval_list:
                    bx, _ = _ptq_batch_inputs(batch, device)
                    cand_logits_list.append(_logits(model(bx)).float().to("cpu", copy=True))
            finally:
                for handle in eval_handles:
                    handle.remove()

        ref_cat = torch.cat([t.reshape(-1, t.shape[-1]) for t in ref_logits_list], dim=0)
        cand_cat = torch.cat([t.reshape(-1, t.shape[-1]) for t in cand_logits_list], dim=0)
        parity = compute_logit_parity(ref_cat, cand_cat)
        return _finite_report(
            {
                "mode": mode,
                "finite": parity["finite"],
                "max_abs_diff": parity["max_abs_diff"],
                "cosine_sim": parity["cosine_sim"],
                "top20_kl": parity["top20_kl"],
                "top1_flip_rate": parity["top1_flip_rate"],
                "mse": float((ref_cat - cand_cat).square().mean()),
                "num_quantized_layers": len(candidates),
                "calibrated_from_calib_batches": calib_list is not None,
            }
        )
    finally:
        for module, flag in training_flags:
            module.training = flag


RECURRENT_STATE_QUANT_MODES = ("none", "int8", "int4")


def quantize_recurrent_state(state: Tensor, mode: str = "int8") -> Tensor:
    """LeapQuant symmetric STE quantization for GDN/KDA matrix recurrent states.

    Supports ``"none"``, ``"int8"``, and ``"int4"`` with per-matrix symmetric
    scaling and straight-through estimator gradients.
    """
    if not isinstance(state, Tensor) or not state.is_floating_point():
        raise TypeError("quantize_recurrent_state requires a floating-point tensor")
    if mode not in RECURRENT_STATE_QUANT_MODES:
        raise ValueError(f"Unknown recurrent state quant mode {mode!r}; expected one of {RECURRENT_STATE_QUANT_MODES}")
    if mode == "none" or state.numel() == 0:
        return state
    qmax = 127 if mode == "int8" else 7
    sf = state.float()
    reduce_dims = (-2, -1) if sf.ndim >= 2 else (-1,)
    tiny = torch.finfo(torch.float32).tiny
    scale = (sf.abs().amax(dim=reduce_dims, keepdim=True) / qmax).clamp_min(tiny)
    deq = torch.round(sf / scale).clamp(-qmax, qmax) * scale
    return (sf + (deq - sf).detach()).to(state.dtype)


def quantize_ifairy(x: Tensor, *, axis: int = -1, eps: float = 1e-8) -> Tensor:
    """iFairy {+-1, +-i} complex quantization with L2-optimal scale and STE.

    Accepts either complex tensors or real floating tensors whose ``axis``
    dimension is even (interleaved real/imaginary pairs).
    """
    if not isinstance(x, Tensor):
        raise TypeError("quantize_ifairy requires a Tensor")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if x.numel() == 0:
        return x.clone()
    if x.is_complex():
        re = x.real.float()
        im = x.imag.float()
        pick_re = re.abs() >= im.abs()
        q_re = torch.where(pick_re, torch.where(re >= 0, 1.0, -1.0), 0.0)
        q_im = torch.where(pick_re, 0.0, torch.where(im >= 0, 1.0, -1.0))
        scale = torch.maximum(re.abs(), im.abs()).mean().clamp_min(eps)
        q = torch.complex(q_re * scale, q_im * scale).to(x.dtype)
        return x + (q - x).detach()
    if not x.is_floating_point():
        raise TypeError("quantize_ifairy requires a complex or floating-point tensor")
    if x.ndim == 0 or axis < -x.ndim or axis >= x.ndim:
        raise ValueError("axis out of bounds")
    moved = x.float().movedim(axis, -1)
    if moved.shape[-1] % 2 != 0:
        raise ValueError("Real tensor axis for iFairy quantization must have even length")
    pairs = moved.reshape(*moved.shape[:-1], moved.shape[-1] // 2, 2)
    re = pairs[..., 0]
    im = pairs[..., 1]
    pick_re = re.abs() >= im.abs()
    q_re = torch.where(pick_re, torch.where(re >= 0, 1.0, -1.0), 0.0)
    q_im = torch.where(pick_re, 0.0, torch.where(im >= 0, 1.0, -1.0))
    scale = torch.maximum(re.abs(), im.abs()).mean().clamp_min(eps)
    deq = torch.stack((q_re * scale, q_im * scale), dim=-1).reshape_as(moved)
    deq_orig = deq.movedim(-1, axis)
    xf = x.float()
    return (xf + (deq_orig - xf).detach()).to(x.dtype)


class iFairyQuantizer(nn.Module):
    """Module wrapper for iFairy {+-1, +-i} complex quantization with STE."""

    def __init__(self, axis: int = -1, eps: float = 1e-8):
        super().__init__()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.axis = int(axis)
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        return quantize_ifairy(x, axis=self.axis, eps=self.eps)


def rat_lowrank_ste(weight: Tensor, rank: int = 8, bits: int = 4, group_size: int = 128) -> Tensor:
    """RAT low-rank residual adaptation + integer group quantization with STE."""
    if not isinstance(weight, Tensor) or not weight.is_floating_point():
        raise TypeError("rat_lowrank_ste requires a floating-point tensor")
    if weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("rat_lowrank_ste requires a nonempty 2D weight matrix")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer in [2, 8]")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    wf = weight.float()
    with torch.no_grad():
        wq = quantize_int_group(wf, bits=bits, group_size=group_size, symmetric=True)
        residual = wf - wq
        src = residual.cpu() if residual.device.type in ("mps", "xla") else residual
        u, s, vh = torch.linalg.svd(src, full_matrices=False)
        r = min(rank, s.shape[0])
        low_rank = ((u[:, :r] * s[:r]) @ vh[:r, :]).to(device=wf.device, dtype=torch.float32)
        w_hat = wq + low_rank
    return (wf + (w_hat - wf).detach()).to(weight.dtype)


def stq1_0_quant(
    x: Tensor,
    *,
    binary: bool = False,
    threshold_factor: float = 0.7,
    eps: float = 1e-8,
) -> Tensor:
    """STQ 1-bit binary ({-1, +1}) or ternary ({-1, 0, +1}) scaling with STE."""
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("stq1_0_quant requires a floating-point tensor")
    if not math.isfinite(threshold_factor) or threshold_factor < 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid STQ threshold_factor or eps")
    if x.numel() == 0:
        return x.clone()
    xf = x.float()
    with torch.no_grad():
        if binary:
            q = torch.where(xf >= 0, 1.0, -1.0)
            scale = xf.abs().mean().clamp_min(eps)
        else:
            thresh = float(threshold_factor) * xf.abs().mean()
            q = torch.where(xf > thresh, 1.0, torch.where(xf < -thresh, -1.0, 0.0))
            active = q != 0
            denom = active.sum().clamp_min(1)
            scale = (xf.abs() * active).sum() / denom
            scale = torch.where(active.any(), scale.clamp_min(eps), xf.new_tensor(eps))
        x_hat = q * scale
    return (xf + (x_hat - xf).detach()).to(x.dtype)


class MXFP4MoEHybridPolicy:
    """Role-routed precision policy (arXiv:2610.32229).

    Preserves BF16 attention and FP32 lm_head/router/norm precision islands
    while routing MoE expert projections (and optional dense MLP projections)
    to MXFP4-RHT or NVFP4.
    """

    VALID_MODES = frozenset(
        {
            "fp32",
            "bf16",
            "fp16",
            "fp8_tensor",
            "fp8_block",
            "mxfp8",
            "mxfp4_rht",
            "nvfp4",
            "four_over_six",
        }
    )

    def __init__(
        self,
        *,
        attention_mode: str = "bf16",
        moe_expert_mode: str = "mxfp4_rht",
        lm_head_mode: str = "fp32",
        router_mode: str = "fp32",
        norm_mode: str = "fp32",
        dense_mlp_mode: str = "mxfp4_rht",
        stochastic_rounding: bool = False,
    ):
        for field_name, val in (
            ("attention_mode", attention_mode),
            ("moe_expert_mode", moe_expert_mode),
            ("lm_head_mode", lm_head_mode),
            ("router_mode", router_mode),
            ("norm_mode", norm_mode),
            ("dense_mlp_mode", dense_mlp_mode),
        ):
            if val not in self.VALID_MODES:
                raise ValueError(f"Unsupported {field_name} {val!r}; expected one of {sorted(self.VALID_MODES)}")
        self.attention_mode = attention_mode
        self.moe_expert_mode = moe_expert_mode
        self.lm_head_mode = lm_head_mode
        self.router_mode = router_mode
        self.norm_mode = norm_mode
        self.dense_mlp_mode = dense_mlp_mode
        self.stochastic_rounding = bool(stochastic_rounding)

    @classmethod
    def nvfp4_experts(cls, *, stochastic_rounding: bool = False) -> MXFP4MoEHybridPolicy:
        """Preset routing MoE experts to NVFP4 with BF16 attention and FP32 lm_head."""
        return cls(
            attention_mode="bf16",
            moe_expert_mode="nvfp4",
            lm_head_mode="fp32",
            dense_mlp_mode="nvfp4",
            stochastic_rounding=stochastic_rounding,
        )

    def resolve_module_mode(self, name: str, module: nn.Module) -> str:
        low = name.lower()
        weight = getattr(module, "weight", None)
        role = getattr(weight, "_tinyarch_role", None) if weight is not None else None
        if role == "lm_head" or "lm_head" in low or "unembed" in low or low == "head" or low.endswith(".head"):
            return self.lm_head_mode
        if role == "router" or "router" in low or (".moe." in low and ".gate" in low):
            return self.router_mode
        if (
            role in ("norm_1d", "gate_1d", "memory_no_wd")
            or "norm" in low
            or any(k in low for k in ("beta", "decay", "dt_proj"))
        ):
            return self.norm_mode
        if "expert" in low or ".moe." in low or low.startswith("moe."):
            return self.moe_expert_mode
        if low.endswith("mixer.out_proj") or any(
            k in low
            for k in ("attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "wq", "wk", "wv", "wo")
        ):
            return self.attention_mode
        return self.dense_mlp_mode

    def plan_model(self, model: nn.Module) -> dict[str, str]:
        return {
            name: self.resolve_module_mode(name, module)
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        }

    @contextlib.contextmanager
    def apply(self, model: nn.Module):
        """Temporarily wrap Linear modules with role-routed STE precision simulation."""
        forwards = {}

        def _make_forward(mod: nn.Linear, mode: str):
            sr = self.stochastic_rounding

            def _sim(x: Tensor) -> Tensor:
                xq = _ste_qdq(x, mode, stochastic_rounding=sr, is_weight=False)
                wq = _ste_qdq(mod.weight, mode, stochastic_rounding=sr, is_weight=True)
                bias = mod.bias.float() if mod.bias is not None else None
                return F.linear(xq, wq, bias).to(x.dtype)

            return _sim

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                mode = self.resolve_module_mode(name, module)
                if mode != "fp32":
                    forwards[module] = _make_forward(module, mode)
        with _simulated_forwards(model, forwards):
            yield self


class LayerIndexPrecisionPolicy:
    """Layer-index-routed precision policy (e.g., FP4 on early layers, FP8 on final layers)."""

    VALID_MODES = MXFP4MoEHybridPolicy.VALID_MODES
    _LAYER_RE = re.compile(r"(?:^|\.)(?:blocks|layers|h)\.(\d+)(?:\.|$)")

    def __init__(
        self,
        *,
        early_mode: str = "nvfp4",
        late_mode: str = "mxfp8",
        late_layer_start: int | None = None,
        num_final_layers: int | None = None,
        late_fraction: float = 0.25,
        layer_modes: Mapping[int, str] | None = None,
        bwd_mode: str | None = None,
        lm_head_mode: str = "fp32",
        router_mode: str = "fp32",
        norm_mode: str = "fp32",
        embedding_mode: str = "fp32",
        stochastic_rounding: bool = False,
    ):
        for field_name, val in (
            ("early_mode", early_mode),
            ("late_mode", late_mode),
            ("lm_head_mode", lm_head_mode),
            ("router_mode", router_mode),
            ("norm_mode", norm_mode),
            ("embedding_mode", embedding_mode),
        ):
            if val not in self.VALID_MODES:
                raise ValueError(f"Unsupported {field_name} {val!r}; expected one of {sorted(self.VALID_MODES)}")
        if bwd_mode is not None and bwd_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported bwd_mode {bwd_mode!r}")
        if not math.isfinite(late_fraction) or not 0.0 <= late_fraction <= 1.0:
            raise ValueError("late_fraction must lie in [0, 1]")
        if late_layer_start is not None and (isinstance(late_layer_start, bool) or late_layer_start < 0):
            raise ValueError("late_layer_start must be nonnegative")
        if num_final_layers is not None and (isinstance(num_final_layers, bool) or num_final_layers < 0):
            raise ValueError("num_final_layers must be nonnegative")
        self.early_mode = early_mode
        self.late_mode = late_mode
        self.late_layer_start = late_layer_start
        self.num_final_layers = num_final_layers
        self.late_fraction = float(late_fraction)
        self.layer_modes: dict[int, str] = {}
        if layer_modes is not None:
            for k, v in layer_modes.items():
                if v not in self.VALID_MODES:
                    raise ValueError(f"Unsupported mode {v!r} for layer {k}")
                self.layer_modes[int(k)] = v
        self.bwd_mode = bwd_mode
        self.lm_head_mode = lm_head_mode
        self.router_mode = router_mode
        self.norm_mode = norm_mode
        self.embedding_mode = embedding_mode
        self.stochastic_rounding = bool(stochastic_rounding)

    @classmethod
    def _extract_layer_index(cls, name: str) -> int | None:
        m = cls._LAYER_RE.search(name)
        return int(m.group(1)) if m is not None else None

    def _infer_total_layers(self, model: nn.Module) -> int:
        if hasattr(model, "blocks") and isinstance(model.blocks, nn.ModuleList):
            return len(model.blocks)
        if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
            return len(model.layers)
        indices = [idx for name, _ in model.named_modules() if (idx := self._extract_layer_index(name)) is not None]
        return (max(indices) + 1) if indices else 0

    def resolve_module_mode(self, name: str, module: nn.Module, *, total_layers: int | None = None) -> str:
        low = name.lower()
        weight = getattr(module, "weight", None)
        role = getattr(weight, "_tinyarch_role", None) if weight is not None else None
        if role == "lm_head" or "lm_head" in low or "unembed" in low or low == "head" or low.endswith(".head"):
            return self.lm_head_mode
        if role == "embedding" or "embed" in low:
            return self.embedding_mode
        if role == "router" or "router" in low or (".moe." in low and ".gate" in low):
            return self.router_mode
        if (
            role in ("norm_1d", "gate_1d", "memory_no_wd")
            or "norm" in low
            or any(k in low for k in ("beta", "decay", "dt_proj"))
        ):
            return self.norm_mode
        layer_idx = self._extract_layer_index(name)
        if layer_idx is None:
            return self.early_mode
        if layer_idx in self.layer_modes:
            return self.layer_modes[layer_idx]
        if self.late_layer_start is not None:
            return self.late_mode if layer_idx >= self.late_layer_start else self.early_mode
        n_layers = total_layers if total_layers is not None else 0
        if self.num_final_layers is not None:
            cutoff = max(0, n_layers - self.num_final_layers)
            return self.late_mode if layer_idx >= cutoff else self.early_mode
        if n_layers >= 2 and self.late_fraction > 0:
            late_count = max(1, round(n_layers * self.late_fraction))
            return self.late_mode if layer_idx >= (n_layers - late_count) else self.early_mode
        return self.early_mode

    def plan_model(self, model: nn.Module) -> dict[str, str]:
        total_layers = self._infer_total_layers(model)
        return {
            name: self.resolve_module_mode(name, module, total_layers=total_layers)
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        }

    @contextlib.contextmanager
    def apply(self, model: nn.Module):
        """Temporarily wrap Linear modules with layer-index-routed STE precision simulation."""
        total_layers = self._infer_total_layers(model)
        forwards = {}

        def _make_forward(mod: nn.Linear, mode: str):
            sr = self.stochastic_rounding
            bwd = self.bwd_mode

            def _sim(x: Tensor) -> Tensor:
                if bwd is not None:
                    xq = asymmetric_qdq_ste(x, fwd_mode=mode, bwd_mode=bwd, stochastic_rounding=sr, is_weight=False)
                    wq = asymmetric_qdq_ste(
                        mod.weight, fwd_mode=mode, bwd_mode=bwd, stochastic_rounding=sr, is_weight=True
                    )
                else:
                    xq = _ste_qdq(x, mode, stochastic_rounding=sr, is_weight=False)
                    wq = _ste_qdq(mod.weight, mode, stochastic_rounding=sr, is_weight=True)
                bias = mod.bias.float() if mod.bias is not None else None
                return F.linear(xq, wq, bias).to(x.dtype)

            return _sim

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                mode = self.resolve_module_mode(name, module, total_layers=total_layers)
                if mode != "fp32" or self.bwd_mode is not None:
                    forwards[module] = _make_forward(module, mode)
        with _simulated_forwards(model, forwards):
            yield self


@torch.no_grad()
def compute_quant_block_stats(
    x: Tensor,
    mode: str = "nvfp4",
    *,
    per_token: bool = False,
    delayed_amax_history: DelayedAmaxHistory | Sequence[float] | Tensor | None = None,
) -> dict[str, Any]:
    """Report quantization exceedance, endpoint saturation, and underflow-to-zero fractions."""
    valid_modes = {"fp32", "bf16", "fp16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown precision mode: {mode!r}")
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("compute_quant_block_stats requires a floating-point Tensor")
    if x.numel() == 0:
        raise ValueError("compute_quant_block_stats requires a nonempty Tensor")

    y = x.detach().float().reshape(1) if x.ndim == 0 else x.detach().float()
    total = y.numel()
    finite = bool(torch.isfinite(y).all())
    if mode == "fp32":
        return _finite_report(
            {
                "mode": mode,
                "finite": finite,
                "total_elements": total,
                "quant_exceedance_frac": 0.0,
                "quant_endpoint_frac": 0.0,
                "quant_underflow_to_zero_frac": 0.0,
            }
        )
    if mode in ("bf16", "fp16"):
        target_dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        fmax = torch.finfo(target_dtype).max
        q = y.to(target_dtype).float()
        return _finite_report(
            {
                "mode": mode,
                "finite": finite,
                "total_elements": total,
                "quant_exceedance_frac": float((y.abs() > fmax).float().mean()),
                "quant_endpoint_frac": float((q.abs() == fmax).float().mean()),
                "quant_underflow_to_zero_frac": float(((y != 0) & (q == 0)).float().mean()),
            }
        )

    hist_amax = _resolve_delayed_amax(delayed_amax_history)
    tiny = torch.finfo(torch.float32).tiny
    if mode == "fp8_tensor":
        peak = (
            torch.tensor(hist_amax, device=y.device, dtype=torch.float32)
            if (hist_amax is not None and not per_token)
            else (y.abs().amax(-1, keepdim=True) if per_token else y.abs().max())
        )
        scale = (peak / 448.0).clamp_min(tiny)
        scaled = y / scale
        q = _e4m3(scaled)
        return _finite_report(
            {
                "mode": mode,
                "finite": finite,
                "total_elements": total,
                "quant_exceedance_frac": float((scaled.abs() > 448.0).float().mean()),
                "quant_endpoint_frac": float((q.abs() == 448.0).float().mean()),
                "quant_underflow_to_zero_frac": float(((y != 0) & (q == 0)).float().mean()),
            }
        )

    src = fast_hadamard_transform(y) if mode == "mxfp4_rht" else y
    size = {"fp8_block": 128, "mxfp8": 32, "mxfp4_rht": 32, "nvfp4": 16, "four_over_six": 32}[mode]
    blocks, _ = _blocks(src, size)
    # Track valid (non-padding) positions in the padded blocks.
    valid_mask = torch.ones_like(src, dtype=torch.bool)
    mask_blocks, _ = _blocks(valid_mask.float(), size)
    active = mask_blocks.bool()
    peak = blocks.abs().amax(-1, keepdim=True)
    if hist_amax is not None and not per_token and mode != "nvfp4":
        peak = torch.full_like(peak, hist_amax)
    limit = 448.0 if mode in ("fp8_block", "mxfp8") else 6.0
    scale = (peak / limit).clamp_min(tiny)
    if mode in ("mxfp8", "mxfp4_rht", "four_over_six"):
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale)).clamp(-127, 127))
    elif mode == "nvfp4":
        peak_scale = (
            torch.tensor(hist_amax / 6.0, device=src.device, dtype=torch.float32)
            if (hist_amax is not None and not per_token)
            else (scale.amax(-2, keepdim=True) if per_token else scale.max())
        )
        tensor_scale = (peak_scale / 448.0).clamp_min(tiny)
        scale = (_e4m3(scale / tensor_scale) * tensor_scale).clamp_min(tiny)
    scaled = blocks / scale
    q = _e4m3(scaled) if limit == 448.0 else _e2m1(scaled)
    scaled_active = scaled[active]
    q_active = q[active]
    src_active = blocks[active]
    return _finite_report(
        {
            "mode": mode,
            "finite": finite,
            "total_elements": int(src_active.numel()),
            "quant_exceedance_frac": float((scaled_active.abs() > limit).float().mean()),
            "quant_endpoint_frac": float((q_active.abs() == limit).float().mean()),
            "quant_underflow_to_zero_frac": float(((src_active != 0) & (q_active == 0)).float().mean()),
        }
    )
