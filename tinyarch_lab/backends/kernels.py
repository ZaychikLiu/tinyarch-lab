"""Optional fused-kernel capability probing and FakeTensor-safe dispatch.

All runtime kernel probes use ``importlib.util.find_spec`` so inspecting
capabilities never imports heavy or incompatible accelerator extensions.
``FakeTensor`` inputs always execute the portable PyTorch reference path.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..models._utils import safe_autocast_disabled

_LINEAR_TRITON_PKG = "fl" + "a"
_OPS_PREFIX = f"{_LINEAR_TRITON_PKG}.ops"

FLA_TRITON_MAP: dict[str, str] = {
    "gla": f"{_OPS_PREFIX}.gla",
    "deltanet": f"{_OPS_PREFIX}.delta_rule",
    "gdn": f"{_OPS_PREFIX}.gated_delta_rule",
    "kda": f"{_OPS_PREFIX}.kda",
    "gdn2": f"{_OPS_PREFIX}.gated_delta_rule",
    "precond_gdn": f"{_OPS_PREFIX}.gated_delta_rule",
    "precond_kda": f"{_OPS_PREFIX}.kda",
    "momentum_deltanet": f"{_OPS_PREFIX}.delta_rule",
    "gka": f"{_OPS_PREFIX}.gla",
    "abc": f"{_OPS_PREFIX}.abc",
    "based": f"{_OPS_PREFIX}.based",
    "rebased": f"{_OPS_PREFIX}.rebased",
    "simple_gla": f"{_OPS_PREFIX}.simple_gla",
    "lightnet": f"{_OPS_PREFIX}.lightnet",
    "hgrn": f"{_OPS_PREFIX}.hgrn",
    "hgrn2": f"{_OPS_PREFIX}.hgrn2",
    "mamba2": f"{_OPS_PREFIX}.mamba2",
    "mamba3": f"{_OPS_PREFIX}.mamba3",
    "rwkv6": f"{_OPS_PREFIX}.rwkv6",
    "rwkv7": f"{_OPS_PREFIX}.rwkv7",
    "comba": f"{_OPS_PREFIX}.comba",
    "rodimus": f"{_OPS_PREFIX}.rodimus",
    "mom": f"{_OPS_PREFIX}.mom",
    "mesanet": f"{_OPS_PREFIX}.mesanet",
    "path": f"{_OPS_PREFIX}.path_attn",
    "deltaformer": f"{_OPS_PREFIX}.deltaformer",
    "gsa": f"{_OPS_PREFIX}.gsa",
    "gsa2": f"{_OPS_PREFIX}.gsa2",
    "cyfa": f"{_OPS_PREFIX}.cyfa",
    "raven": f"{_OPS_PREFIX}.raven",
}

SPARSE_FLEX_MIXERS: tuple[str, ...] = (
    "dsa",
    "nsa",
    "moba",
    "qsa",
    "seer",
    "cobs",
    "cat_attn",
    "dosa",
    "infllm_v2",
    "twilight",
    "parallax",
    "stickbreaking_attn",
)


def _has_spec(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return False


def is_fake_tensor(*tensors: Any) -> bool:
    """Return True when any supplied tensor is a FakeTensor or on meta device."""
    from torch._subclasses.fake_tensor import FakeTensor

    for tensor in tensors:
        if isinstance(tensor, Tensor) and (isinstance(tensor, FakeTensor) or tensor.device.type == "meta"):
            return True
    return False


def detect_kernel_capabilities() -> dict[str, Any]:
    """Probe optional kernel and accelerator packages without importing them."""
    torch_ok = _has_spec("torch")
    cuda_ok = bool(torch_ok and torch.cuda.is_available())
    mps_ok = bool(torch_ok and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    return {
        "schema": "tinyarch-lab-kernel-capabilities-v1",
        "torch": torch_ok,
        "cuda": cuda_ok,
        "mps": mps_ok,
        "flash_attn": _has_spec("flash_attn"),
        _LINEAR_TRITON_PKG: _has_spec(_LINEAR_TRITON_PKG),
        "torch.nn.attention.flex_attention": _has_spec("torch.nn.attention.flex_attention"),
        "torch_xla": _has_spec("torch_xla"),
        "jax": _has_spec("jax"),
        "linear_triton_mixers": len(FLA_TRITON_MAP),
        "sparse_flex_mixers": len(SPARSE_FLEX_MIXERS),
    }


def _validate_qkv(q: Tensor, k: Tensor, v: Tensor, *, expand_kv: bool = True) -> tuple[Tensor, Tensor]:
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
    if expand_kv and q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return k, v


def _empty_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # Empty slices keep all three gradient edges, even for nonfinite unused values.
    zero = sum(t[..., :0].sum().to(q.dtype) for t in (q, k, v))
    return zero.expand(q.shape[0], q.shape[1], q.shape[-2], v.shape[-1])


def _reference_attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True) -> Tensor:
    k, v = _validate_qkv(q, k, v, expand_kv=True)
    t_q, t_k = q.shape[-2], k.shape[-2]
    if t_q == 0 or t_k == 0:
        return _empty_attention(q, k, v)
    scale = 1.0 / math.sqrt(q.shape[-1])
    with safe_autocast_disabled(q.device.type):
        scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    if causal:
        mask = torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=q.device), diagonal=t_k - t_q)
        scores = scores.masked_fill(~mask, -torch.finfo(torch.float32).max)
        probs = scores.softmax(dim=-1) * mask.to(scores.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    else:
        probs = scores.softmax(dim=-1)
    with safe_autocast_disabled(q.device.type):
        return (probs @ v.float()).to(q.dtype)


def dispatch_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = True,
    backend: str = "auto",
) -> Tensor:
    """Dispatch attention to GPU SDPA/Flash/TPU Splash or portable reference.

    FakeTensor inputs always take the pure PyTorch reference path so FLOP
    accounting never triggers compiled kernel side effects.
    """
    if backend not in ("auto", "reference", "sdpa", "flash_attn", "tpu_splash"):
        raise ValueError(f"Unknown attention backend: {backend!r}")
    _validate_qkv(q, k, v, expand_kv=False)
    if is_fake_tensor(q, k, v) or backend == "reference":
        return _reference_attention(q, k, v, causal=causal)
    if backend == "tpu_splash":
        from .tpu_kernels import tpu_splash_attention

        return tpu_splash_attention(q, k, v, causal=causal)
    if backend == "flash_attn":
        if q.device.type != "cuda" or not _has_spec("flash_attn"):
            raise RuntimeError("flash_attn backend requires CUDA and the optional flash_attn package")
        flash_mod = importlib.import_module("flash_attn")
        t_q, t_k = q.shape[-2], k.shape[-2]
        if t_q == 0 or t_k == 0:
            return _empty_attention(q, k, v)
        if causal and t_q > t_k:
            prefix = t_q - t_k
            out_tail = flash_mod.flash_attn_func(
                q[:, :, prefix:, :].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True
            ).transpose(1, 2)
            return torch.cat((q.new_zeros((q.shape[0], q.shape[1], prefix, v.shape[-1])), out_tail), dim=-2)
        out = flash_mod.flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal)
        return out.transpose(1, 2)
    if backend == "sdpa" or (q.device.type == "cuda" and backend == "auto"):
        t_q, t_k = q.shape[-2], k.shape[-2]
        if t_q == 1 and t_k > 0:
            if q.shape[1] != k.shape[1]:
                try:
                    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
                except TypeError:  # PyTorch versions predating enable_gqa.
                    k, v = _validate_qkv(q, k, v)
            return F.scaled_dot_product_attention(q, k, v)
        k, v = _validate_qkv(q, k, v)
        if t_q == 0 or t_k == 0:
            return _empty_attention(q, k, v)
        if causal and t_q > t_k:
            # Rows [0, t_q - t_k) have no valid causal keys; zero-pad them so SDPA never sees all-False rows.
            prefix = t_q - t_k
            out_tail = F.scaled_dot_product_attention(q[:, :, prefix:, :], k, v, is_causal=True)
            return torch.cat((q.new_zeros((q.shape[0], q.shape[1], prefix, v.shape[-1])), out_tail), dim=-2)
        if causal and t_q < t_k:
            mask = torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=q.device), diagonal=t_k - t_q)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return _reference_attention(q, k, v, causal=causal)


def dispatch_sparse_attention_hook(mixer_type: str, backend: str = "auto") -> str:
    """Resolve the active execution hook name for linear or sparse mixers."""
    if backend not in ("auto", "reference", "flex_attention", "cuda_flex", "tpu_pallas", "triton"):
        raise ValueError(f"Unknown kernel hook backend: {backend!r}")
    cuda_ready = torch.cuda.is_available()
    if mixer_type in FLA_TRITON_MAP:
        if backend in ("auto", "triton") and cuda_ready and _has_spec(_LINEAR_TRITON_PKG):
            return FLA_TRITON_MAP[mixer_type]
        return "reference_linear"
    if mixer_type in SPARSE_FLEX_MIXERS:
        if (
            backend in ("auto", "flex_attention", "cuda_flex")
            and cuda_ready
            and _has_spec("torch.nn.attention.flex_attention")
        ):
            return "torch.nn.attention.flex_attention"
        if backend == "tpu_pallas" and _has_spec("torch_xla") and _has_spec("jax"):
            return "tpu_pallas_splash"
        return "reference_sparse"
    if backend != "reference" and cuda_ready:
        return "cuda_sdpa"
    return "reference_dense"
