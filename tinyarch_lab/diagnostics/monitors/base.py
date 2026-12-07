"""Base contract and shared read-only helpers for specialist diagnostic monitors."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, TypeGuard, overload

import torch
from torch import Tensor, nn

from tinyarch_lab.models.mixers.attention import _is_fake


def is_observable(value: Any) -> TypeGuard[Tensor]:
    """Return True when ``value`` is a non-empty, materialized tensor."""
    return isinstance(value, Tensor) and not _is_fake(value) and value.numel() > 0


def tensor_rms(value: Tensor) -> float:
    """Compute scalar RMS of a tensor in FP32 without mutating it."""
    return float(value.detach().float().square().mean().sqrt().item())


def safe_scalar(value: Any) -> float | None:
    """Convert a scalar tensor/number to a finite Python float, or None."""
    if isinstance(value, Tensor):
        if value.numel() != 1 or _is_fake(value):
            return None
        val = float(value.detach().float().item())
    elif isinstance(value, bool):
        return None
    elif isinstance(value, (int, float)):
        val = float(value)
    else:
        return None
    return val if math.isfinite(val) else None


@overload
def to_strict_json(value: Mapping[str, Any]) -> dict[str, Any]: ...


@overload
def to_strict_json(value: object) -> Any: ...


def to_strict_json(value: Any) -> Any:
    """Recursively convert tensors and scalars into strict JSON-serializable values."""
    if isinstance(value, Tensor):
        if _is_fake(value):
            return None
        if value.ndim == 0:
            return safe_scalar(value)
        return to_strict_json(value.detach().cpu().tolist())
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): to_strict_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_strict_json(v) for v in value]
    return value


@torch.no_grad()
def compute_tensor_effective_rank(tensor: Tensor, *, max_rows: int = 256) -> float | None:
    """Compute singular-value Shannon effective rank exp(H(sigma / sum sigma)) on 2D+ tensors."""
    if not is_observable(tensor) or tensor.ndim < 2:
        return None
    x = tensor.detach()
    if hasattr(x, "to_local"):
        x = x.to_local()
    x = x.to(device="cpu", dtype=torch.float64)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] > max_rows:
        step = max(1, x.shape[0] // max_rows)
        x = x[::step][:max_rows]
    if min(x.shape) == 0 or not bool(torch.isfinite(x).all()):
        return None
    scale = float(x.abs().max().item())
    if scale == 0.0:
        return 0.0
    try:
        s = torch.linalg.svdvals((x / scale).float()).double()
    except torch.linalg.LinAlgError:
        return None
    if not bool(torch.isfinite(s).all()):
        return None
    total = float(s.sum().item())
    if total <= 0.0:
        return 0.0
    p = s[s > 0] / total
    entropy = float(-(p * p.log()).sum().item())
    val = math.exp(entropy)
    return val if math.isfinite(val) else None


class SpecialistMonitor:
    """Read-only forward monitor attached via non-mutating PyTorch hooks.

    Subclasses must NEVER mutate model parameters, buffers, attributes, or
    fingerprints, and must return strict JSON-serializable scalars or nested
    summaries from ``summarize()``.
    """

    name: str = "base"

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        """Register read-only forward hooks via ``register_hook``."""
        raise NotImplementedError

    def begin_forward(self) -> None:
        """Reset per-forward transient tracking before a model forward pass."""

    def summarize(self) -> dict[str, Any]:
        """Return aggregated strict JSON-serializable diagnostic metrics."""
        raise NotImplementedError

    def reset(self) -> None:
        """Clear all accumulated observations."""
