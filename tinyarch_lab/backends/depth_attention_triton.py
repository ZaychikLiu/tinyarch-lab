"""Bit-exact depth_attention Triton speedup with CPU/TPU fallback."""
from __future__ import annotations

import importlib.util
from functools import lru_cache

import torch
from torch import Tensor

from .kernels import is_fake_tensor


def triton_depth_attention_available() -> bool:
    """Return True when Triton and CUDA BF16 execution are available."""
    try:
        if importlib.util.find_spec("triton") is None:
            return False
        if importlib.util.find_spec("triton.language") is None:
            return False
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return False
    if not torch.cuda.is_available():
        return False
    is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(is_bf16):
        try:
            return bool(is_bf16())
        except Exception:
            return False
    return True


def can_use_fast_depth_attention(values: Tensor, query: Tensor, prev_bias: Tensor) -> bool:
    """Return True when inputs satisfy Triton BF16 depth_attention constraints."""
    if not triton_depth_attention_available():
        return False
    if is_fake_tensor(values, query, prev_bias):
        return False
    if values.ndim < 2:
        return False
    if values.device.type != "cuda" or query.device != values.device or prev_bias.device != values.device:
        return False
    if values.dtype != torch.bfloat16:
        return False
    if query.dtype not in (torch.float32, torch.bfloat16):
        return False
    if prev_bias.dtype not in (torch.float32, torch.bfloat16):
        return False
    s, d = values.shape[-2], values.shape[-1]
    if s < 1 or d < 4 or d % 4 != 0 or d > 8160:
        return False
    if query.ndim != 1 or query.shape[0] != d:
        return False
    if prev_bias.numel() != 1:
        return False
    return True


def _depth_attention_reference(
    values: Tensor,
    query: Tensor,
    prev_bias: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Portable FP32-statistic reference matching AttnResAggregator(depth_heads=1)."""
    vf = values.float()
    keys = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + eps)
    logits = (keys * query.float()).sum(-1)
    last = torch.arange(values.shape[-2], device=values.device) == values.shape[-2] - 1
    logits = logits + last * prev_bias.float().reshape(())
    weights = logits.softmax(-1).to(values.dtype)
    return (weights.unsqueeze(-1) * values).sum(-2)


@lru_cache(maxsize=1)
def _load_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _depth_attn_fwd_kernel(
        V_ptr,
        Q_ptr,
        Bias_ptr,
        Out_ptr,
        Weights_ptr,
        InvRms_ptr,
        stride_vn,
        stride_vs,
        stride_vd,
        stride_on,
        stride_od,
        stride_wn,
        stride_ws,
        S: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        bias_val = tl.load(Bias_ptr).to(tl.float32)

        m_max = -float("inf")
        for s in range(0, S):
            sum_sq = 0.0
            dot_vq = 0.0
            for d_off in range(0, D, BLOCK_D):
                cols = d_off + tl.arange(0, BLOCK_D)
                mask = cols < D
                v_val = tl.load(
                    V_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                q_val = tl.load(Q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                sum_sq += tl.sum(v_val * v_val, axis=0)
                dot_vq += tl.sum(v_val * q_val, axis=0)
            inv_rms = tl.rsqrt(sum_sq / D + EPS)
            logit = dot_vq * inv_rms + (bias_val if s == S - 1 else 0.0)
            tl.store(InvRms_ptr + row * stride_wn + s * stride_ws, inv_rms)
            tl.store(Weights_ptr + row * stride_wn + s * stride_ws, logit)
            m_max = tl.maximum(m_max, logit)

        denom = 0.0
        for s in range(0, S):
            logit = tl.load(Weights_ptr + row * stride_wn + s * stride_ws)
            w = tl.exp(logit - m_max)
            tl.store(Weights_ptr + row * stride_wn + s * stride_ws, w)
            denom += w

        inv_denom = 1.0 / denom
        for s in range(0, S):
            w = tl.load(Weights_ptr + row * stride_wn + s * stride_ws) * inv_denom
            tl.store(Weights_ptr + row * stride_wn + s * stride_ws, w)

        for d_off in range(0, D, BLOCK_D):
            cols = d_off + tl.arange(0, BLOCK_D)
            mask = cols < D
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for s in range(0, S):
                w = tl.load(Weights_ptr + row * stride_wn + s * stride_ws).to(tl.bfloat16).to(tl.float32)
                v_val = tl.load(
                    V_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc += w * v_val
            tl.store(
                Out_ptr + row * stride_on + cols * stride_od,
                acc.to(tl.bfloat16),
                mask=mask,
            )

    @triton.jit
    def _depth_attn_bwd_kernel(
        V_ptr,
        Q_ptr,
        Weights_ptr,
        InvRms_ptr,
        dOut_ptr,
        dV_ptr,
        dQ_ptr,
        dBias_row_ptr,
        stride_vn,
        stride_vs,
        stride_vd,
        stride_on,
        stride_od,
        stride_wn,
        stride_ws,
        S: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)

        c_sum = 0.0
        for s in range(0, S):
            w = tl.load(Weights_ptr + row * stride_wn + s * stride_ws)
            dw = 0.0
            for d_off in range(0, D, BLOCK_D):
                cols = d_off + tl.arange(0, BLOCK_D)
                mask = cols < D
                do_val = tl.load(
                    dOut_ptr + row * stride_on + cols * stride_od,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                v_val = tl.load(
                    V_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                dw += tl.sum(do_val * v_val, axis=0)
            c_sum += w * dw

        for s in range(0, S):
            w = tl.load(Weights_ptr + row * stride_wn + s * stride_ws)
            inv_rms = tl.load(InvRms_ptr + row * stride_wn + s * stride_ws)
            dw = 0.0
            dot_kq = 0.0
            for d_off in range(0, D, BLOCK_D):
                cols = d_off + tl.arange(0, BLOCK_D)
                mask = cols < D
                do_val = tl.load(
                    dOut_ptr + row * stride_on + cols * stride_od,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                v_val = tl.load(
                    V_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                q_val = tl.load(Q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                dw += tl.sum(do_val * v_val, axis=0)
                dot_kq += tl.sum((v_val * inv_rms) * q_val, axis=0)

            dlogit = w * (dw - c_sum)
            if s == S - 1:
                tl.store(dBias_row_ptr + row, dlogit)

            coeff_k = dlogit * inv_rms * (dot_kq / D)
            for d_off in range(0, D, BLOCK_D):
                cols = d_off + tl.arange(0, BLOCK_D)
                mask = cols < D
                do_val = tl.load(
                    dOut_ptr + row * stride_on + cols * stride_od,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                v_val = tl.load(
                    V_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                q_val = tl.load(Q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                k_val = v_val * inv_rms
                dv_val = w * do_val + dlogit * inv_rms * q_val - coeff_k * k_val
                tl.store(
                    dV_ptr + row * stride_vn + s * stride_vs + cols * stride_vd,
                    dv_val.to(tl.bfloat16),
                    mask=mask,
                )
                tl.atomic_add(dQ_ptr + cols, dlogit * k_val, mask=mask)

    return triton, _depth_attn_fwd_kernel, _depth_attn_bwd_kernel


class _DepthAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: Tensor, query: Tensor, prev_bias: Tensor, eps: float) -> Tensor:
        triton, fwd_kernel, _ = _load_triton_kernels()
        batch_shape = values.shape[:-2]
        s, d = values.shape[-2], values.shape[-1]
        v_flat = values.contiguous().reshape(-1, s, d)
        n = v_flat.shape[0]
        q_f32 = query.contiguous().float()
        b_f32 = prev_bias.contiguous().float().reshape(())
        out_flat = torch.empty((n, d), device=values.device, dtype=torch.bfloat16)
        weights = torch.empty((n, s), device=values.device, dtype=torch.float32)
        inv_rms = torch.empty((n, s), device=values.device, dtype=torch.float32)
        block_d = min(1024, triton.next_power_of_2(d))
        if n > 0:
            fwd_kernel[(n,)](
                v_flat,
                q_f32,
                b_f32,
                out_flat,
                weights,
                inv_rms,
                v_flat.stride(0),
                v_flat.stride(1),
                v_flat.stride(2),
                out_flat.stride(0),
                out_flat.stride(1),
                weights.stride(0),
                weights.stride(1),
                S=s,
                D=d,
                EPS=float(eps),
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(v_flat, q_f32, weights, inv_rms)
        ctx.batch_shape = batch_shape
        ctx.query_dtype = query.dtype
        ctx.bias_dtype = prev_bias.dtype
        ctx.bias_shape = prev_bias.shape
        return out_flat.reshape(*batch_shape, d)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        v_flat, q_f32, weights, inv_rms = ctx.saved_tensors
        triton, _, bwd_kernel = _load_triton_kernels()
        n, s, d = v_flat.shape
        do_flat = grad_out.contiguous().reshape(n, d).to(torch.bfloat16)
        dv_flat = torch.empty_like(v_flat)
        dq = torch.zeros_like(q_f32)
        dbias_row = torch.zeros((n,), device=v_flat.device, dtype=torch.float32)
        block_d = min(1024, triton.next_power_of_2(d))
        if n > 0:
            bwd_kernel[(n,)](
                v_flat,
                q_f32,
                weights,
                inv_rms,
                do_flat,
                dv_flat,
                dq,
                dbias_row,
                v_flat.stride(0),
                v_flat.stride(1),
                v_flat.stride(2),
                do_flat.stride(0),
                do_flat.stride(1),
                weights.stride(0),
                weights.stride(1),
                S=s,
                D=d,
                BLOCK_D=block_d,
            )
        dbias = dbias_row.sum().to(ctx.bias_dtype).reshape(ctx.bias_shape)
        return dv_flat.reshape(*ctx.batch_shape, s, d), dq.to(ctx.query_dtype), dbias, None


def fast_depth_attention(
    values: Tensor,
    query: Tensor,
    prev_bias: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Compute depth attention via fused BF16 Triton kernels when eligible, else FP32 ref."""
    if can_use_fast_depth_attention(values, query, prev_bias):
        return _DepthAttentionFn.apply(values, query, prev_bias, float(eps))
    return _depth_attention_reference(values, query, prev_bias, eps=eps)
