"""TPU/XLA attention, linear retention, sharding, and static bucket padding."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import sys
import threading
import warnings
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models._utils import safe_autocast_disabled
from .kernels import _empty_attention, is_fake_tensor
from .tpu_xla import (
    TPUPlan,
    _move_module_to_device,
    _move_parameter_safe,
    collect_xla_metrics,
    get_active_tpu_mesh,
    parameter_sharding_spec,
    validate_tpu_plan,
)

_SPLASH_FALLBACK_REASONS: tuple[str, ...] = (
    "cpu_or_non_xla",
    "fake_tensor",
    "custom_mask",
    "causal_tq_lt_tk",
    "kernel_unavailable",
    "signature_mismatch",
)
_SPLASH_FALLBACK_LOCK = threading.Lock()
_SPLASH_FALLBACK_COUNTS: dict[str, int] = {reason: 0 for reason in _SPLASH_FALLBACK_REASONS}


def get_tpu_splash_fallback_stats() -> dict[str, int]:
    """Return a thread-safe snapshot of TPU splash attention fallback counts by reason."""
    with _SPLASH_FALLBACK_LOCK:
        return dict(_SPLASH_FALLBACK_COUNTS)


def reset_tpu_splash_fallback_stats() -> None:
    """Reset all TPU splash attention fallback counters to zero."""
    with _SPLASH_FALLBACK_LOCK:
        for reason in _SPLASH_FALLBACK_COUNTS:
            _SPLASH_FALLBACK_COUNTS[reason] = 0


def _record_splash_fallback(reason: str, *, warn_on_fallback: bool) -> None:
    with _SPLASH_FALLBACK_LOCK:
        _SPLASH_FALLBACK_COUNTS[reason] = _SPLASH_FALLBACK_COUNTS.get(reason, 0) + 1
    if warn_on_fallback:
        warnings.warn(
            f"tpu_splash_attention fell back to FP32 PyTorch reference ({reason})",
            RuntimeWarning,
            stacklevel=3,
        )


def _has_module(name: str) -> bool:
    """Return True if a potentially nested dotted module path resolves without raising."""
    mod = sys.modules.get(name)
    if mod is not None:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, OSError, RuntimeError, ValueError):
        return False


def _load_custom_kernel():
    name = "torch_xla.experimental.custom_kernel"
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    if _has_module(name):
        try:
            return importlib.import_module(name)
        except (ImportError, OSError, RuntimeError):
            return None
    return None


def tpu_kernel_dispatch_status() -> dict:
    """Report installed attention kernels and the preference for eligible XLA inputs."""
    has_torch_xla = _has_module("torch_xla")
    has_pallas = _has_module("jax.experimental.pallas")
    custom_kernel = _load_custom_kernel() if has_torch_xla else None
    has_flash = callable(getattr(custom_kernel, "flash_attention", None))
    has_splash = callable(getattr(custom_kernel, "tpu_splash_attention", None))
    attention_backend = "reference"
    if has_flash:
        attention_backend = "flash_attention"
    elif has_splash:
        attention_backend = "splash_attention"
    return {
        "has_torch_xla": has_torch_xla,
        "has_pallas": has_pallas,
        "has_custom_kernel": custom_kernel is not None,
        "has_flash_attention": has_flash,
        "has_splash_attention": has_splash,
        "attention_backend": attention_backend,
    }


def build_model_sharding_map(model: nn.Module, plan: TPUPlan) -> dict[str, tuple]:
    """Map every parameter name in ``model`` to its TPU GSPMD sharding spec."""
    validate_tpu_plan(plan)
    return {name: parameter_sharding_spec(tuple(param.shape), plan) for name, param in model.named_parameters()}


def _reference_splash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = True,
    window_size: int | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    t_q, t_k = q.shape[-2], k.shape[-2]
    if t_q == 0 or t_k == 0:
        return _empty_attention(q, k, v)
    scale = 1.0 / math.sqrt(q.shape[-1])
    with safe_autocast_disabled(q.device.type):
        scores = (q.float() @ k.float().transpose(-2, -1)) * scale

    allowed = torch.ones((t_q, t_k), dtype=torch.bool, device=q.device)
    if causal:
        allowed = allowed & torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=q.device), diagonal=t_k - t_q)
    if window_size is not None:
        q_pos = torch.arange(t_q, device=q.device).unsqueeze(1) + (t_k - t_q)
        k_pos = torch.arange(t_k, device=q.device).unsqueeze(0)
        if causal:
            allowed = allowed & ((q_pos - k_pos) >= 0) & ((q_pos - k_pos) < window_size)
        else:
            allowed = allowed & ((q_pos - k_pos).abs() < window_size)
    if mask is not None:
        allowed = allowed & mask.to(dtype=torch.bool, device=q.device)

    probs = scores.masked_fill(~allowed, -torch.finfo(torch.float32).max).softmax(dim=-1)
    probs = probs * allowed.to(probs.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    with safe_autocast_disabled(q.device.type):
        return (probs @ v.float()).to(q.dtype)


def tpu_splash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = True,
    window_size: int | None = None,
    mask: Tensor | None = None,
    partition_spec=None,
    mesh=None,
    warn_on_fallback: bool = False,
) -> Tensor:
    """Causal (+ optional sliding window) attention with Pallas/FlashAttention dispatch check.

    Eligible unaligned causal inputs are padded for FlashAttention. CPU,
    FakeTensor, masked, and unsupported inputs use the PyTorch FP32 reference.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must have shape [batch, heads, seq_len, head_dim]")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, v batch dimensions must match")
    if q.shape[1] < 1 or k.shape[1] < 1 or k.shape[1] != v.shape[1]:
        raise ValueError("k and v head counts must match and be positive")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("KV head count must divide query head count")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible q, k, v dimensions")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must share the same device")
    if window_size is not None and (isinstance(window_size, bool) or window_size < 1):
        raise ValueError("window_size must be a positive integer")
    if mask is not None:
        target_shape = (q.shape[0], q.shape[1], q.shape[-2], k.shape[-2])
        if mask.ndim > 4:
            raise ValueError(f"mask rank {mask.ndim} exceeds 4D attention score shape {target_shape}")
        try:
            broadcasted = torch.broadcast_shapes(tuple(mask.shape), target_shape)
        except RuntimeError as exc:
            raise ValueError(f"mask shape {tuple(mask.shape)} is not broadcastable to {target_shape}") from exc
        if broadcasted != target_shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} expands beyond attention shape {target_shape}")

    if q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    fallback_reason: str | None = None
    if is_fake_tensor(q, k, v):
        fallback_reason = "fake_tensor"
    elif q.device.type != "xla":
        fallback_reason = "cpu_or_non_xla"
    elif mask is not None:
        fallback_reason = "custom_mask"
    else:
        custom_kernel = _load_custom_kernel()
        has_flash = callable(getattr(custom_kernel, "flash_attention", None)) if custom_kernel is not None else False
        splash_fn = (
            custom_kernel.flash_attention
            if has_flash
            else getattr(custom_kernel, "tpu_splash_attention", None)
            if custom_kernel is not None
            else None
        )
        if custom_kernel is None or not callable(splash_fn):
            fallback_reason = "kernel_unavailable"
        else:
            t_q, t_k = q.shape[-2], k.shape[-2]
            if t_q == 0 or t_k == 0:
                return _empty_attention(q, k, v)
            try:
                params: dict[str, Any] = dict(inspect.signature(splash_fn).parameters)
            except (TypeError, ValueError):
                params = {}
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            supports_causal = has_var_kw or "causal" in params or "is_causal" in params
            supports_window = has_var_kw or "window_size" in params
            orig_d = q.shape[-1]
            flash_shape = (
                window_size is None
                and orig_d == v.shape[-1]
                and (orig_d % 128 == 0 or (orig_d >= 64 and orig_d % 64 == 0))
            )
            aligned_for_flash = flash_shape and t_q % 128 == 0 and t_k % 128 == 0
            pad_len = (-t_q) % 128 if has_flash and flash_shape and causal and t_q == t_k >= 128 else 0
            pad_d = (-orig_d) % 128 if has_flash and flash_shape else 0
            if causal and t_q < t_k:
                fallback_reason = "causal_tq_lt_tk"
            else:
                can_dispatch = (
                    (not has_flash or aligned_for_flash or pad_len > 0)
                    and ((not causal) or supports_causal)
                    and (window_size is None or supports_window)
                )
                if not can_dispatch:
                    fallback_reason = "signature_mismatch"
                else:
                    call_kwargs: dict[str, Any] = {}
                    if has_var_kw or "causal" in params:
                        call_kwargs["causal"] = causal
                    elif "is_causal" in params:
                        call_kwargs["is_causal"] = causal
                    if window_size is not None and supports_window:
                        call_kwargs["window_size"] = window_size
                    if has_var_kw or "sm_scale" in params:
                        call_kwargs["sm_scale"] = 1.0 / math.sqrt(orig_d)
                    if has_flash and mesh is None and partition_spec is None and q.device.type == "xla":
                        active_mesh = get_active_tpu_mesh()
                        if active_mesh is not None and hasattr(active_mesh, "mesh_shape"):
                            total_dev = math.prod(active_mesh.mesh_shape)
                            if total_dev > 0 and q.shape[0] > 0 and q.shape[0] % total_dev == 0:
                                mesh = active_mesh
                                partition_spec = (("data", "fsdp"), None, None, None)
                    if partition_spec is not None and (has_var_kw or "partition_spec" in params):
                        call_kwargs["partition_spec"] = partition_spec
                    if mesh is not None and (has_var_kw or "mesh" in params):
                        call_kwargs["mesh"] = mesh
                    target_dtype = torch.bfloat16 if q.dtype == torch.bfloat16 else torch.float32

                    def _prep(t: Tensor) -> Tensor:
                        if t.dtype != target_dtype:
                            t = t.float() if target_dtype == torch.float32 else t.to(target_dtype)
                        # Zero-pad head_dim (e.g. 64->128) and sequence tail when Pallas FlashAttention requires 128 alignment.
                        if pad_d or pad_len:
                            t = F.pad(t, (0, pad_d, 0, pad_len))
                        return t

                    if causal and t_q > t_k:
                        prefix = t_q - t_k
                        out_tail = splash_fn(_prep(q[:, :, prefix:, :]), _prep(k), _prep(v), **call_kwargs).to(q.dtype)
                        if pad_d:
                            out_tail = out_tail[..., :orig_d]
                        return torch.cat((q.new_zeros((q.shape[0], q.shape[1], prefix, orig_d)), out_tail), dim=-2)
                    out = splash_fn(_prep(q), _prep(k), _prep(v), **call_kwargs).to(q.dtype)
                    if pad_len or pad_d:
                        out = out[:, :, :t_q, :orig_d]
                    return out

    if fallback_reason is not None:
        _record_splash_fallback(fallback_reason, warn_on_fallback=warn_on_fallback)
    return _reference_splash_attention(q, k, v, causal=causal, window_size=window_size, mask=mask)


def tpu_chunkwise_linear_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay: Tensor,
    *,
    beta: Tensor | None = None,
    chunk_size: int = 64,
) -> Tensor:
    """Return q_t S_t as [B, H, T, D_v] in q's dtype from a zero initial state.

    Q/K are [B, H, T, D_k], V is [B, H, T, D_v], and gates are [B, H, T]
    or [B, H, T, 1]. FP32 decay is a retention factor clamped to [0, 1],
    with NaN mapped to zero. Without beta, S_t = gamma_t S_(t-1) + k_t v_t^T.
    With beta, S_t = gamma_t S_(t-1) + k_t beta_t (v_t^T - k_t^T gamma_t S_(t-1)).
    """
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("q, k, v must have matching [B, H, T] axes and q/k must have the same key dimension")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    for name, gate in (("decay", decay), ("beta", beta)):
        if gate is not None and gate.shape not in (q.shape[:3], (*q.shape[:3], 1)):
            raise ValueError(f"{name} must have shape [B, H, T] or [B, H, T, 1]")
    if any(x.device != q.device for x in (k, v, decay, beta) if x is not None):
        raise ValueError("q, k, v, decay, and beta must share a device")

    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if t == 0:
        return _empty_attention(q, k, v)
    pad_len = (-t) % chunk_size
    chunks = (t + pad_len) // chunk_size
    dtype = q.dtype

    def _chunk(x: Tensor, dim: int, pad_value: float = 0.0) -> Tensor:
        return F.pad(x.float().reshape(b, h, t, dim), (0, 0, 0, pad_len), value=pad_value).reshape(
            b, h, chunks, chunk_size, dim
        )

    with safe_autocast_disabled(q.device.type):
        qc, kc, vc = _chunk(q, dk), _chunk(k, dk), _chunk(v, dv)
        gamma = _chunk(decay, 1, pad_value=1.0).squeeze(-1).nan_to_num(nan=0.0).clamp(0.0, 1.0)
        # Each row starts at one source position. Source -1 represents the incoming
        # state. Products avoid division by a prefix that may be zero or underflow.
        sources = torch.arange(-1, chunk_size, device=q.device)
        factors = torch.where(sources[1:] > sources[:, None], gamma.unsqueeze(-2), 1.0)
        # Static prefix doubling also avoids cumprod's scalar branch in backward.
        for level in range((chunk_size - 1).bit_length()):
            shift = 1 << level
            factors = torch.cat((factors[..., :shift], factors[..., :-shift] * factors[..., shift:]), dim=-1)
        prefix = factors[..., 0, :].unsqueeze(-1)
        weights = factors[..., 1:, :].transpose(-1, -2).tril()
        attention = (qc @ kc.transpose(-1, -2)) * weights
        final_keys = (kc * weights[..., -1, :].unsqueeze(-1)).transpose(-1, -2)
        q_incoming = qc * prefix

        if beta is not None:
            bc = _chunk(beta, 1)
            # Solve both RHS terms for every chunk in parallel so the recurrent
            # loop only needs to subtract the prediction from the incoming state.
            lower = ((kc @ kc.transpose(-1, -2)) * weights * bc).tril(diagonal=-1)
            rhs = bc * torch.cat((vc, kc * prefix), dim=-1)
            if q.device.type == "xla":
                # Torch/XLA lowers this ATen variant in forward and backward.
                solved, _ = torch.triangular_solve(rhs, lower, upper=False, unitriangular=True)
            else:
                solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
            vc, key_prediction = solved.split((dv, dk), dim=-1)

        outputs = []
        state = qc.new_zeros((b, h, dk, dv))
        for c in range(chunks):
            writes = vc[:, :, c]
            if beta is not None:
                writes = writes - key_prediction[:, :, c] @ state
            outputs.append(q_incoming[:, :, c] @ state + attention[:, :, c] @ writes)
            state = prefix[:, :, c, -1:, :] * state + final_keys[:, :, c] @ writes
        return torch.cat(outputs, dim=2)[:, :, :t, :].to(dtype)


def pad_to_xla_bucket(
    tensor: Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    dim: int = -1,
    *,
    pad_value: float | int = 0,
) -> tuple[Tensor, int]:
    """Pad ``tensor`` along ``dim`` to the smallest bucket >= size to limit XLA recompilations."""
    if not buckets or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in buckets):
        raise ValueError("buckets must be a nonempty tuple of positive integers")
    if tensor.ndim == 0:
        raise ValueError("Cannot bucket-pad a scalar tensor")
    norm_dim = dim if dim >= 0 else tensor.ndim + dim
    if not 0 <= norm_dim < tensor.ndim:
        raise ValueError(f"dim {dim} out of range for tensor with {tensor.ndim} dims")

    size = int(tensor.shape[norm_dim])
    sorted_buckets = sorted(buckets)
    target = next((b for b in sorted_buckets if b >= size), size)
    pad_len = target - size
    if pad_len == 0:
        return tensor, size
    pad_spec = [0] * (2 * (tensor.ndim - 1 - norm_dim)) + [0, pad_len]
    return F.pad(tensor, pad_spec, value=pad_value), size


def build_varlen_attention_mask(
    cu_seqlens: Tensor,
    total_len: int | None = None,
    *,
    causal: bool = True,
    device: torch.device | None = None,
) -> Tensor:
    """Build a static block-diagonal attention mask from packed ``cu_seqlens`` boundaries."""
    if not isinstance(cu_seqlens, Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be a 1D integer boundary tensor with at least two entries")
    if cu_seqlens.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("cu_seqlens must have integer dtype")
    bounds = cu_seqlens.detach().cpu().tolist()
    if bounds[0] != 0 or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must start at 0 and increase strictly")
    active_len = int(bounds[-1])
    seq_len = active_len if total_len is None else int(total_len)
    if seq_len < active_len:
        raise ValueError("total_len must be >= cu_seqlens[-1]")
    target_device = cu_seqlens.device if device is None else device
    seg_ids = torch.full((seq_len,), -1, dtype=torch.long, device=target_device)
    for seg_idx, (start, end) in enumerate(zip(bounds, bounds[1:])):
        seg_ids[start:end] = seg_idx
    valid_q = seg_ids[:, None] >= 0
    same_seg = seg_ids[:, None] == seg_ids[None, :]
    mask = valid_q & same_seg
    if causal:
        pos = torch.arange(seq_len, device=target_device)
        mask = mask & (pos[None, :] <= pos[:, None])
    return mask


def pad_varlen_batch_to_xla_bucket(
    input_ids: Tensor,
    targets: Tensor,
    cu_seqlens: Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    *,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Pad packed varlen ``(input_ids, targets)`` to static XLA bucket length without adding a padding segment."""
    if input_ids.shape != targets.shape or input_ids.ndim not in (1, 2):
        raise ValueError("input_ids and targets must share 1D or 2D shape")
    if input_ids.ndim == 2 and input_ids.shape[0] != 1:
        raise ValueError("varlen batches require batch dimension 1")
    seq_len = int(input_ids.shape[-1])
    bounds = cu_seqlens.detach().cpu().tolist()
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != seq_len or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must strictly partition input_ids length")
    padded_x, orig_len = pad_to_xla_bucket(input_ids, buckets=buckets, dim=-1, pad_value=pad_token_id)
    padded_y, _ = pad_to_xla_bucket(targets, buckets=buckets, dim=-1, pad_value=ignore_index)
    return padded_x, padded_y, cu_seqlens, orig_len


def prepare_tpu_varlen_batch(
    input_ids: Tensor,
    targets: Tensor,
    cu_seqlens: Tensor,
    runtime: dict,
    *,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    pad_token_id: int = 0,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Bucket-pad a packed varlen batch and place it cleanly on the TPU mesh without batch-1 failure."""
    if runtime.get("dry_run"):
        raise ValueError("prepare_tpu_varlen_batch requires an activated TPU runtime")
    padded_x, padded_y, active_cu, orig_len = pad_varlen_batch_to_xla_bucket(
        input_ids, targets, cu_seqlens, buckets=buckets, pad_token_id=pad_token_id
    )
    dev = runtime["device"]
    plan = runtime["plan"]
    sharding = runtime["sharding"]
    mesh = runtime["mesh"]
    x_dev = padded_x.to(dev)
    y_dev = padded_y.to(dev)
    cu_dev = active_cu.to(dev)
    if x_dev.ndim >= 2 and x_dev.shape[0] % plan.num_devices == 0:
        spec = (("data", "fsdp"),) + (None,) * (x_dev.ndim - 1)
    else:
        spec = (None,) * x_dev.ndim
    sharding.mark_sharding(x_dev, mesh, spec)
    sharding.mark_sharding(y_dev, mesh, spec)
    return x_dev, y_dev, cu_dev, orig_len


def restore_tpu_checkpoint_state(model: nn.Module, optimizer, runtime: dict) -> None:
    """Re-shard model weights/buffers and relocate & re-shard optimizer state tensors on XLA."""
    if runtime.get("dry_run"):
        raise ValueError("restore_tpu_checkpoint_state requires an activated TPU runtime")
    dev = runtime["device"]
    plan = runtime["plan"]
    sharding = runtime["sharding"]
    mesh = runtime["mesh"]
    clear_fn = getattr(sharding, "clear_sharding", None)

    def _reshard(tensor: Tensor, spec: tuple) -> None:
        if tensor.numel() == 0:
            return
        if callable(clear_fn):
            clear_fn(tensor)
        sharding.mark_sharding(tensor, mesh, spec)

    param_remap = _move_module_to_device(model, dev)
    seen_reshard: set[int] = set()
    for param in model.parameters():
        if id(param) not in seen_reshard:
            seen_reshard.add(id(param))
            _reshard(param, parameter_sharding_spec(tuple(param.shape), plan))
    for buf in model.buffers():
        if id(buf) not in seen_reshard:
            seen_reshard.add(id(buf))
            _reshard(buf, parameter_sharding_spec(tuple(buf.shape), plan))
    sub_optimizers = getattr(optimizer, "optimizers", (optimizer,))
    for sub in sub_optimizers:
        inner = getattr(sub, "optimizer", sub)
        obj_remap: dict[int, object] = dict(param_remap)
        if hasattr(sub, "layout") and isinstance(getattr(sub, "layout", None), list):
            new_layout = []
            for proxy, parts in sub.layout:
                new_parts = (
                    [(param_remap.get(id(p), p), start, end) for (p, start, end) in parts]
                    if isinstance(parts, list)
                    else parts
                )
                if isinstance(proxy, nn.Parameter):
                    moved_proxy = _move_parameter_safe(proxy, dev)
                    _reshard(moved_proxy, parameter_sharding_spec(tuple(moved_proxy.shape), plan))
                    if moved_proxy is not proxy:
                        obj_remap[id(proxy)] = moved_proxy
                    new_layout.append((moved_proxy, new_parts))
                elif isinstance(proxy, Tensor):
                    moved_proxy = proxy if proxy.device == dev else proxy.to(dev)
                    _reshard(moved_proxy, parameter_sharding_spec(tuple(moved_proxy.shape), plan))
                    if moved_proxy is not proxy:
                        obj_remap[id(proxy)] = moved_proxy
                    new_layout.append((moved_proxy, new_parts))
                else:
                    new_layout.append((proxy, new_parts))
            sub.layout = new_layout
        if obj_remap:
            if sub is not inner:
                for group in getattr(sub, "param_groups", ()):
                    group["params"] = [obj_remap.get(id(p), p) for p in group.get("params", ())]
            for group in getattr(inner, "param_groups", ()):
                group["params"] = [obj_remap.get(id(p), p) for p in group.get("params", ())]
            inner_state = getattr(inner, "state", None)
            if isinstance(inner_state, dict):
                for old_id, new_obj in obj_remap.items():
                    for k_param in list(inner_state.keys()):
                        if id(k_param) == old_id:
                            inner_state[new_obj] = inner_state.pop(k_param)
                            break
        state = getattr(inner, "state", None)
        if not isinstance(state, dict):
            continue
        param_capturable: dict[int, bool] = {}
        for group in getattr(inner, "param_groups", ()):
            is_cap = bool(group.get("capturable", False))
            for p in group.get("params", ()):
                param_capturable[id(p)] = is_cap
        for param_obj, entry in state.items():
            if not isinstance(entry, dict):
                continue
            is_capturable = param_capturable.get(id(param_obj), False)
            for key, val in list(entry.items()):
                if isinstance(val, Tensor):
                    if key == "step" and val.ndim == 0 and not is_capturable:
                        continue
                    if val.device != dev:
                        val = val.to(dev)
                        entry[key] = val
                    if val.is_floating_point():
                        spec = (
                            parameter_sharding_spec(tuple(param_obj.shape), plan)
                            if (isinstance(param_obj, Tensor) and val.shape == param_obj.shape)
                            else parameter_sharding_spec(tuple(val.shape), plan)
                        )
                        _reshard(val, spec)
    runtime["xla_model"].mark_step()


_ORIG_COLLECT_XLA_METRICS = collect_xla_metrics


class XLARecompileWatcher:
    """Track step-over-step XLA compilation and HLO cache-miss deltas.

    Wraps ``collect_xla_metrics`` (or caller-supplied metrics dicts) and emits
    structured findings compatible with ``tinyarch_lab.diagnostics.rules``.
    """

    def __init__(
        self,
        *,
        warmup_steps: int = 2,
        max_step_compiles: int = 0,
        max_total_recompiles_after_warmup: int = 2,
        policy: str = "default",
        metrics_fn=None,
    ) -> None:
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if isinstance(max_step_compiles, bool) or not isinstance(max_step_compiles, int) or max_step_compiles < 0:
            raise ValueError("max_step_compiles must be a nonnegative integer")
        if (
            isinstance(max_total_recompiles_after_warmup, bool)
            or not isinstance(max_total_recompiles_after_warmup, int)
            or max_total_recompiles_after_warmup < 0
        ):
            raise ValueError("max_total_recompiles_after_warmup must be a nonnegative integer")
        if policy != "default":
            raise ValueError("Unknown diagnostics policy")
        self.warmup_steps = warmup_steps
        self.max_step_compiles = max_step_compiles
        self.max_total_recompiles_after_warmup = max_total_recompiles_after_warmup
        self.policy = policy
        self._metrics_fn = metrics_fn
        self._prev_metrics: dict | None = None
        self._history: list[dict] = []
        self._post_warmup_events: list[tuple[int, int]] = []
        self._post_warmup_total_compiles: int = 0
        self._next_step: int = 0

    def reset(self) -> None:
        """Clear accumulated observation history and compilation delta state."""
        self._prev_metrics = None
        self._history.clear()
        self._post_warmup_events.clear()
        self._post_warmup_total_compiles = 0
        self._next_step = 0

    def _read_metrics(self, metrics: dict | None) -> dict:
        if metrics is not None:
            return dict(metrics)
        if self._metrics_fn is not None:
            return dict(self._metrics_fn())
        if collect_xla_metrics is not _ORIG_COLLECT_XLA_METRICS:
            return dict(collect_xla_metrics())
        from . import tpu_xla

        return dict(tpu_xla.collect_xla_metrics())

    def _make_alert(
        self,
        code: str,
        metric: str,
        observed: int | float,
        threshold: int | float,
        *,
        first_step: int,
        last_step: int,
        samples: int,
        severity: str = "warning",
        scope: str = "run",
    ) -> dict:
        return {
            "code": code,
            "severity": severity,
            "metric": metric,
            "observed": observed,
            "threshold": threshold,
            "first_step": first_step,
            "last_step": last_step,
            "samples": samples,
            "scope": scope,
            "policy": self.policy,
        }

    def observe(self, step: int | None = None, metrics: dict | None = None) -> dict:
        """Record one step's XLA metrics, compute deltas, and return step alerts."""
        if step is None:
            step_idx = self._next_step
        else:
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError("step must be a nonnegative integer")
            step_idx = step
        self._next_step = step_idx + 1

        current = self._read_metrics(metrics)
        available = bool(current.get("available", True))
        compile_count = int(current.get("compile_count", 0))
        cached_compile_count = int(current.get("cached_compile_count", 0))
        compile_time_ms = float(current.get("compile_time_ms", 0.0))
        execute_count = int(current.get("execute_count", 0))
        hlo_cache_misses = int(
            current.get("hlo_cache_miss_count", current.get("uncached_compile_count", compile_count))
        )

        prev = self._prev_metrics or {}
        compile_delta = max(0, compile_count - int(prev.get("compile_count", 0)))
        cached_compile_delta = max(0, cached_compile_count - int(prev.get("cached_compile_count", 0)))
        prev_misses = int(
            prev.get("hlo_cache_miss_count", prev.get("uncached_compile_count", prev.get("compile_count", 0)))
        )
        hlo_cache_miss_delta = max(0, hlo_cache_misses - prev_misses)
        compile_time_delta_ms = max(0.0, compile_time_ms - float(prev.get("compile_time_ms", 0.0)))
        execute_delta = max(0, execute_count - int(prev.get("execute_count", 0)))

        self._prev_metrics = {
            **current,
            "compile_count": compile_count,
            "cached_compile_count": cached_compile_count,
            "compile_time_ms": compile_time_ms,
            "execute_count": execute_count,
            "hlo_cache_miss_count": hlo_cache_misses,
        }

        step_alerts: list[dict] = []
        effective_delta = max(compile_delta, hlo_cache_miss_delta)
        if available and step_idx >= self.warmup_steps:
            if effective_delta > self.max_step_compiles:
                self._post_warmup_events.append((step_idx, effective_delta))
                self._post_warmup_total_compiles += effective_delta
                step_alerts.append(
                    self._make_alert(
                        "xla_recompilation_detected",
                        "xla_compile_delta",
                        effective_delta,
                        self.max_step_compiles,
                        first_step=step_idx,
                        last_step=step_idx,
                        samples=1,
                        severity="warning",
                        scope="step",
                    )
                )
            if self._post_warmup_total_compiles > self.max_total_recompiles_after_warmup:
                step_alerts.append(
                    self._make_alert(
                        "xla_excessive_recompilation",
                        "xla_post_warmup_compiles",
                        self._post_warmup_total_compiles,
                        self.max_total_recompiles_after_warmup,
                        first_step=self._post_warmup_events[0][0],
                        last_step=self._post_warmup_events[-1][0],
                        samples=len(self._post_warmup_events),
                        severity="error",
                        scope="run",
                    )
                )

        record = {
            "step": step_idx,
            "available": available,
            "compile_count": compile_count,
            "compile_delta": compile_delta,
            "cached_compile_count": cached_compile_count,
            "cached_compile_delta": cached_compile_delta,
            "hlo_cache_miss_delta": hlo_cache_miss_delta,
            "compile_time_delta_ms": compile_time_delta_ms,
            "execute_delta": execute_delta,
            "post_warmup_compiles": self._post_warmup_total_compiles,
            "alerts": step_alerts,
        }
        self._history.append(record)
        return record

    def alerts(self) -> list[dict]:
        """Return aggregated run-level findings compatible with ``tinyarch_lab.diagnostics.rules``."""
        findings: list[dict] = []
        if self._post_warmup_events:
            findings.append(
                self._make_alert(
                    "xla_recompilation_detected",
                    "xla_compile_delta",
                    max(val for _, val in self._post_warmup_events),
                    self.max_step_compiles,
                    first_step=self._post_warmup_events[0][0],
                    last_step=self._post_warmup_events[-1][0],
                    samples=len(self._post_warmup_events),
                    severity="warning",
                    scope="run",
                )
            )
        if self._post_warmup_total_compiles > self.max_total_recompiles_after_warmup and self._post_warmup_events:
            findings.append(
                self._make_alert(
                    "xla_excessive_recompilation",
                    "xla_post_warmup_compiles",
                    self._post_warmup_total_compiles,
                    self.max_total_recompiles_after_warmup,
                    first_step=self._post_warmup_events[0][0],
                    last_step=self._post_warmup_events[-1][0],
                    samples=len(self._post_warmup_events),
                    severity="error",
                    scope="run",
                )
            )
        return findings

    def summary(self) -> dict:
        """Return a JSON-serializable summary of watched XLA compilation activity."""
        return {
            "steps_observed": len(self._history),
            "warmup_steps": self.warmup_steps,
            "post_warmup_recompiles": self._post_warmup_total_compiles,
            "recompile_steps": [s for s, _ in self._post_warmup_events],
            "alerts": self.alerts(),
        }
