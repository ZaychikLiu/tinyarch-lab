"""Portable PyTorch references for precision and deterministic reduction tests.

Attention tensors use [..., sequence, feature] layout. Boolean masks mark valid
query/key pairs. Empty rows return zero and have log-sum-exp of negative infinity.
Integer products use exact int32 accumulation within each tile.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..models._utils import safe_autocast_disabled
from .precision import fast_hadamard_transform


def _attention_mask(q, k, mask, causal):
    if q.ndim < 2 or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected matching attention batch and feature dimensions")
    if not q.shape[-1] or not q.shape[-2] or not k.shape[-2]:
        raise ValueError("Attention requires nonempty sequence and feature dimensions")
    shape = (*q.shape[:-1], k.shape[-2])
    valid = torch.ones(shape, device=q.device, dtype=torch.bool)
    if mask is not None:
        if mask.dtype != torch.bool:
            raise ValueError("Attention mask must be boolean")
        valid = valid & mask
    if causal:
        valid = valid & (
            torch.arange(q.shape[-2], device=q.device)[:, None] >= torch.arange(k.shape[-2], device=q.device)
        )
    return valid


def _check_values(k, v):
    if k.shape[:-1] != v.shape[:-1] or not v.shape[-1]:
        raise ValueError("Expected matching key/value batch and sequence dimensions")


def _int_mm(a: Tensor, b: Tensor) -> Tensor:
    a, b = a.int(), b.int()
    if a.device.type == "cpu":
        return a @ b
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2, dtype=torch.int32)


def _int8(x: Tensor, dims, *, scale_floor=1e-30):
    peak = x.abs().amax(dim=dims, keepdim=True)
    scale = torch.where(peak > 0, (peak / 127).clamp_min(scale_floor), 1.0)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


@dataclass(frozen=True)
class SageBwdGradients:
    dQ: Tensor
    dK: Tensor
    dV: Tensor
    dS: Tensor


class _SageAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, op):
        out, lse = op._forward_reference(q, k, v, mask)
        ctx.save_for_backward(q, k, v, out, lse, mask)
        ctx.op = op
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, d_out, _d_lse):
        q, k, v, out, lse, mask = ctx.saved_tensors
        grads = ctx.op.backward(q, k, v, d_out, out, lse, mask)
        return grads.dQ.to(q.dtype), grads.dK.to(k.dtype), grads.dV.to(v.dtype), None, None


class SageBwdAttentionRef(nn.Module):
    """INT8 tiled forward and explicit approximate training adjoint.

    Calling the module returns (O, LSE) with an autograd VJP for O. LSE is
    saved as FP32 normalization metadata. backward() also exposes dS.
    """

    def __init__(self, query_tile=32, key_tile=32, *, causal=False, smooth_k=False, smooth_v=False):
        super().__init__()
        if min(query_tile, key_tile) < 1:
            raise ValueError("Tile sizes must be positive")
        self.query_tile, self.key_tile = query_tile, key_tile
        self.causal, self.smooth_k, self.smooth_v = causal, smooth_k, smooth_v

    def forward(self, q, k, v, mask=None):
        return _SageAutograd.apply(q, k, v, mask, self)

    @staticmethod
    def _center(x, mask):
        mean = x.sum(-2, keepdim=True) / mask.sum(-2, keepdim=True).clamp_min(1)
        return (x - mean).masked_fill(~mask, 0.0), mean

    def _scores(self, q, k, keep_key):
        centered_k, mean = self._center(k, keep_key) if self.smooth_k else (k, None)
        correction = q @ mean.mT if mean is not None else 0.0
        factor = q.shape[-1] ** -0.5
        keys = [_int8(tile, (-2, -1)) for tile in centered_k.split(self.key_tile, dim=-2)]
        rows = []
        for tile in q.split(self.query_tile, dim=-2):
            q_code, q_scale = _int8(tile, (-2, -1))
            rows.append(
                torch.cat([_int_mm(q_code, k_code.mT) * q_scale * k_scale * factor for k_code, k_scale in keys], dim=-1)
            )
        return torch.cat(rows, dim=-2) + correction * factor

    @torch.no_grad()
    def _forward_reference(self, q, k, v, mask=None):
        _check_values(k, v)
        valid = _attention_mask(q, k, mask, self.causal)
        if self.causal:
            # Causal scores cannot share a scale with future key/value outliers.
            rows = [
                self._forward_tiles(
                    q[..., i : i + 1, :], k[..., : i + 1, :], v[..., : i + 1, :], valid[..., i : i + 1, : i + 1]
                )
                for i in range(q.shape[-2])
            ]
            return torch.cat([row[0] for row in rows], -2), torch.cat([row[1] for row in rows], -1)
        return self._forward_tiles(q, k, v, valid)

    def _forward_tiles(self, q, k, v, valid):
        keep_key = valid.any(-2).unsqueeze(-1)
        with safe_autocast_disabled(q.device.type):
            keys = k.float().masked_fill(~keep_key, 0.0)
            scores = self._scores(q.float(), keys, keep_key).masked_fill(~valid, -torch.inf)
            lse = scores.logsumexp(dim=-1)
            anchor = torch.where(valid.any(-1), lse, 0.0)
            probabilities = (scores - anchor.unsqueeze(-1)).exp()
            values = v.float().masked_fill(~keep_key, 0.0)
            values, mean = self._center(values, keep_key) if self.smooth_v else (values, None)
            tiles = [_int8(tile, -2) for tile in values.split(self.key_tile, dim=-2)]
            output = torch.zeros((*q.shape[:-1], v.shape[-1]), device=q.device, dtype=torch.float32)
            for p, (code, scale) in zip(probabilities.split(self.key_tile, dim=-1), tiles):
                p_code, p_scale = _int8(p, -1)
                output.add_(_int_mm(p_code, code) * p_scale * scale)
            if mean is not None:
                output = output + torch.where(valid.any(-1, keepdim=True), mean, 0.0)
        return output, lse

    @torch.no_grad()
    def backward(self, q, k, v, d_out, out, lse, mask=None) -> SageBwdGradients:
        _check_values(k, v)
        valid = _attention_mask(q, k, mask, self.causal)
        if self.causal:
            nk = k.shape[-2]
            rows = [
                self._backward_tiles(
                    q[..., i : i + 1, :],
                    k[..., : i + 1, :],
                    v[..., : i + 1, :],
                    d_out[..., i : i + 1, :],
                    out[..., i : i + 1, :],
                    lse[..., i : i + 1],
                    valid[..., i : i + 1, : i + 1],
                )
                for i in range(q.shape[-2])
            ]
            return SageBwdGradients(
                torch.cat([row.dQ for row in rows], -2),
                sum(F.pad(row.dK, (0, 0, 0, nk - row.dK.shape[-2])) for row in rows),
                sum(F.pad(row.dV, (0, 0, 0, nk - row.dV.shape[-2])) for row in rows),
                torch.cat([F.pad(row.dS, (0, nk - row.dS.shape[-1])) for row in rows], -2),
            )
        return self._backward_tiles(q, k, v, d_out, out, lse, valid)

    def _backward_tiles(self, q, k, v, d_out, out, lse, valid) -> SageBwdGradients:
        keep_key = valid.any(-2).unsqueeze(-1)
        with safe_autocast_disabled(q.device.type):
            k = k.float().masked_fill(~keep_key, 0.0)
            v = v.float().masked_fill(~keep_key, 0.0)
            scores = self._scores(q.float(), k, keep_key).masked_fill(~valid, -torch.inf)
            anchor = torch.where(valid.any(-1), lse, 0.0)
            p = (scores - anchor.unsqueeze(-1)).exp()
            d_p = d_out.float() @ v.mT
            delta = (d_out.float() * out).sum(-1, keepdim=True)
            d_s = p * (d_p - delta)
            factor = q.shape[-1] ** -0.5
            dq_tiles, dk_tiles, dv_tiles = [], [], []
            keys = [_int8(tile, (-2, -1)) for tile in k.float().split(self.key_tile, -2)]
            q_grads = zip(q.float().split(self.query_tile, -2), d_out.float().split(self.query_tile, -2))
            for i, (q_tile, do_tile) in enumerate(q_grads):
                q_code, q_scale = _int8(q_tile, (-2, -1))
                do_code, do_scale = _int8(do_tile, (-2, -1))
                q_slice = slice(i * self.query_tile, i * self.query_tile + q_tile.shape[-2])
                d_q = torch.zeros_like(q_tile)
                for j, (k_code, k_scale) in enumerate(keys):
                    k_slice = slice(j * self.key_tile, j * self.key_tile + k_code.shape[-2])
                    ds_code, ds_scale = _int8(d_s[..., q_slice, k_slice], (-2, -1))
                    p_code, p_scale = _int8(p[..., q_slice, k_slice], (-2, -1))
                    d_q += _int_mm(ds_code, k_code) * ds_scale * k_scale
                    d_k = _int_mm(ds_code.mT, q_code) * ds_scale * q_scale
                    d_v = _int_mm(p_code.mT, do_code) * p_scale * do_scale
                    if i == 0:
                        dk_tiles.append(d_k)
                        dv_tiles.append(d_v)
                    else:
                        dk_tiles[j] += d_k
                        dv_tiles[j] += d_v
                dq_tiles.append(d_q)
            d_q = torch.cat(dq_tiles, dim=-2) * factor
            d_k = torch.cat(dk_tiles, dim=-2) * factor
            d_v = torch.cat(dv_tiles, dim=-2)
        return SageBwdGradients(d_q, d_k, d_v, d_s)


@dataclass(frozen=True)
class MXFP4Blocks:
    codes: Tensor
    scales: Tensor
    block_size: int
    matrix_blocks: bool
    dtype: torch.dtype

    def dequantize(self) -> Tensor:
        levels = self.scales.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = levels[(self.codes & 7).long()] * torch.where(self.codes < 8, 1.0, -1.0)
        scales = self.scales.repeat_interleave(self.block_size, dim=-1)
        if self.matrix_blocks:
            scales = scales.repeat_interleave(self.block_size, dim=-2)[..., : values.shape[-2], :]
        return (values * scales[..., : values.shape[-1]]).to(self.dtype)

    def transpose(self) -> MXFP4Blocks:
        if not self.matrix_blocks:
            raise ValueError("Only two-dimensional blocks share transpose codes and scales")
        return MXFP4Blocks(self.codes.mT, self.scales.mT, self.block_size, True, self.dtype)


class MXFP4MoEQuantizer:
    """E2M1 element codes with shared E8M0 powers of two and optional bin hysteresis.

    1D blocks follow the last axis. 2D blocks use one scale per square tile,
    so forward and transpose share the exact same code and scale tensors.
    """

    def __init__(self, block_size=32, *, stochastic=False, hysteresis=0.0):
        if block_size < 1 or not 0 <= hysteresis < 0.5:
            raise ValueError("Invalid MXFP4 block size or hysteresis")
        self.block_size, self.stochastic, self.hysteresis = block_size, stochastic, hysteresis

    def quantize(self, x: Tensor, *, matrix_blocks=False, previous=None, generator=None) -> MXFP4Blocks:
        if not x.ndim or not x.numel() or (matrix_blocks and x.ndim < 2):
            raise ValueError("Expected nonempty activation or matrix blocks")
        if previous is not None and (
            previous.codes.shape != x.shape
            or previous.matrix_blocks != matrix_blocks
            or previous.block_size != self.block_size
            or previous.codes.device != x.device
        ):
            raise ValueError("Previous codes must use the same block layout")
        b, n = self.block_size, x.shape[-1]
        if matrix_blocks:
            m = x.shape[-2]
            padded = F.pad(x.float(), (0, (-n) % b, 0, (-m) % b))
            peak = padded.reshape(*x.shape[:-2], math.ceil(m / b), b, math.ceil(n / b), b)
            peak = peak.abs().amax(dim=(-3, -1))
        else:
            padded = F.pad(x.float(), (0, (-n) % b))
            peak = padded.reshape(*x.shape[:-1], math.ceil(n / b), b).abs().amax(-1)
        exponent = (peak / 6).log2().ceil().clamp(-127, 127)
        scales = torch.where(peak > 0, torch.exp2(exponent), 1.0)
        expanded = scales.repeat_interleave(b, dim=-1)
        if matrix_blocks:
            expanded = expanded.repeat_interleave(b, dim=-2)[..., :m, :]
        magnitude = (x.float().abs() / expanded[..., :n]).clamp(max=6.0)
        levels = magnitude.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lo = torch.bucketize(magnitude.contiguous(), levels, right=True).sub(1).clamp(0, 6)
        fraction = (magnitude - levels[lo]) / (levels[lo + 1] - levels[lo])
        if self.stochastic:
            choose_high = torch.rand(fraction.shape, device=x.device, generator=generator) < fraction
        else:
            choose_high = (fraction > 0.5) | ((fraction == 0.5) & ((lo & 1) == 1))
        codes = (lo + choose_high + 8 * (x < 0)).to(torch.uint8)
        if previous is not None and self.hysteresis:
            old = previous.codes
            old_mag = (old & 7).long()
            same_scale = previous.scales == scales
            same_scale = same_scale.repeat_interleave(b, dim=-1)
            if matrix_blocks:
                same_scale = same_scale.repeat_interleave(b, dim=-2)[..., :m, :]
            near_boundary = (fraction - 0.5).abs() <= self.hysteresis
            keep = near_boundary & same_scale[..., :n] & ((old >= 8) == (x < 0))
            keep = keep & ((old_mag == lo) | (old_mag == lo + 1))
            codes = torch.where(keep, old, codes)
        return MXFP4Blocks(codes, scales, b, matrix_blocks, x.dtype)

    def linear(self, activations, weight: MXFP4Blocks, *, generator=None):
        """Compute y for one or more aligned expert matrices, using shared codes."""
        if not weight.matrix_blocks:
            raise ValueError("Expert weights require transpose-shared matrix blocks")
        x = self.quantize(activations, generator=generator).dequantize()
        return x.float() @ weight.dequantize().float().mT

    def input_gradient(self, d_out, weight: MXFP4Blocks, *, generator=None):
        """Compute dX from the same expert weight codes used by linear()."""
        return self.linear(d_out, weight.transpose(), generator=generator)

    def weight_gradient(self, d_out, activations, *, generator=None):
        """Map [..., tokens, out] and [..., tokens, in] to [..., out, in]."""
        if d_out.shape[:-1] != activations.shape[:-1] or d_out.ndim < 2:
            raise ValueError("Expected token-aligned d_out and activations")
        dy = fast_hadamard_transform(d_out.mT.float())
        x = fast_hadamard_transform(activations.mT.float())
        dy = self.quantize(dy, generator=generator).dequantize()
        x = self.quantize(x, generator=generator).dequantize()
        return dy @ x.mT


class QAFQuantPolicy:
    """FP4 forward throughout. Backward operands switch to BF16 at the boundary."""

    def __init__(self, switch_step: int, quantizer: MXFP4MoEQuantizer | None = None):
        if switch_step < 0:
            raise ValueError("switch_step must be nonnegative")
        self.switch_step = switch_step
        self.quantizer = quantizer if quantizer is not None else MXFP4MoEQuantizer()

    def format(self, step: int, *, backward=False) -> str:
        if step < 0:
            raise ValueError("step must be nonnegative")
        return "bf16" if backward and step >= self.switch_step else "mxfp4"

    def __call__(self, x, step: int, *, backward=False, **quantizer_options):
        if self.format(step, backward=backward) == "bf16":
            return x.to(torch.bfloat16)
        return self.quantizer.quantize(x, **quantizer_options).dequantize()


class MunitScalingHelper:
    @staticmethod
    @torch.no_grad()
    def init_weight_(weight, *, generator=None):
        return weight.normal_(generator=generator)

    @staticmethod
    def linear(x, weight, bias=None):
        return F.linear(x, weight * weight.shape[-1] ** -0.5, bias)

    @staticmethod
    def residual(x, branch, *, alpha=0.5, eps=1e-6):
        """Mix a unit-variance skip with a per-token RMS-normalized branch."""
        if not 0 <= alpha <= 1 or eps <= 0:
            raise ValueError("Expected alpha in [0, 1] and positive eps")
        normed = F.rms_norm(branch, (branch.shape[-1],), eps=eps)
        return math.sqrt(1 - alpha) * x + math.sqrt(alpha) * normed


class MultiMaxVocabHead(nn.Module):
    """SegLU logits, with independent slopes below and above a continuous knot."""

    def __init__(self, threshold=0.0):
        super().__init__()
        self.threshold = threshold
        self.head_slope = nn.Parameter(torch.ones(()))
        self.tail_slope = nn.Parameter(torch.ones(()))

    def forward(self, logits):
        offset = (logits - self.threshold).masked_fill(torch.isneginf(logits), 0.0)
        # Residual parameterization makes identity initialization exact even
        # for a nonzero threshold and floating-point cancellation.
        head = (self.head_slope - 1) * offset.clamp_min(0.0)
        tail = (self.tail_slope - 1) * offset.clamp_max(0.0)
        return logits + (head + tail).to(logits.dtype)


SegLU = MultiMaxVocabHead


class PreQuantScoreCentering(nn.Module):
    """Center valid scores in FP32 before casting or calling a QDQ function."""

    def __init__(self, dtype=torch.bfloat16, *, qdq=None):
        super().__init__()
        self.dtype, self.qdq = dtype, qdq

    def forward(self, scores, mask=None):
        scores = scores.float()
        valid = torch.isfinite(scores) if mask is None else mask & torch.isfinite(scores)
        masked = torch.where(valid, scores, 0.0)
        mean = masked.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
        centered = torch.where(valid, masked - mean, 0.0)
        centered = self.qdq(centered) if self.qdq is not None else centered.to(self.dtype)
        return centered.masked_fill(~valid, -torch.inf)


def _softmax_components(scores, valid):
    z = scores.masked_fill(~valid, -torch.inf)
    maximum, index = z.max(-1, keepdim=True)
    has_value = valid.any(-1, keepdim=True)
    shifted = z - torch.where(has_value, maximum, 0.0)
    other = shifted.scatter(-1, index, -torch.inf)
    log_denom = other.exp().sum(-1, keepdim=True).log1p()
    log_p = shifted - log_denom
    return log_p, maximum + log_denom, index


def _stable_vjp(p, tangent, index, valid, *, log=False):
    tangent = torch.where(valid, tangent, 0.0)
    anchor = tangent.gather(-1, index)
    if log:
        grad = tangent - p * tangent.sum(-1, keepdim=True)
    else:
        offsets = tangent - anchor
        grad = p * (offsets - (p * offsets).sum(-1, keepdim=True))
    # The pivot is the negative tail sum, retaining gradients below one ulp of 1.
    tail = grad.scatter(-1, index, 0.0)
    return tail.scatter(-1, index, -tail.sum(-1, keepdim=True)).masked_fill(~valid, 0.0)


class _StableSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, valid, log):
        log_p, lse, index = _softmax_components(scores, valid)
        p = log_p.exp()
        ctx.save_for_backward(p, index, valid)
        ctx.log = log
        return (log_p if log else p), lse.squeeze(-1)

    @staticmethod
    def backward(ctx, d_p, d_lse):
        p, index, valid = ctx.saved_tensors
        grad = _stable_vjp(p, d_p, index, valid, log=ctx.log)
        return grad + p * d_lse.unsqueeze(-1), None, None


class StableAttentionSoftmaxRef(nn.Module):
    def forward(self, scores, mask=None, *, return_lse=False, log=False):
        work = scores if scores.dtype == torch.float64 else scores.float()
        if work.shape[-1] == 0:
            return (work, work.logsumexp(-1)) if return_lse else work
        valid = torch.isfinite(work) if mask is None else mask & torch.isfinite(work)
        values, lse = _StableSoftmax.apply(work, valid, log)
        return (values, lse) if return_lse else values

    @staticmethod
    def vjp(scores, tangent, mask=None, *, log=False):
        work = scores if scores.dtype == torch.float64 else scores.float()
        if work.shape[-1] == 0:
            return work
        valid = torch.isfinite(work) if mask is None else mask & torch.isfinite(work)
        log_p, _, index = _softmax_components(work, valid)
        return _stable_vjp(log_p.exp(), tangent, index, valid, log=log)


class _PTGCIdentity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, clamp):
        ctx.save_for_backward(mask)
        ctx.clamp = clamp
        return x

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors
        return ctx.clamp.clip_gradient(grad, mask), None, None


class PTGCHiddenClamp(nn.Module):
    """Identity forward with an L2 cap on each token's hidden-state gradient."""

    def __init__(self, max_norm: float | None = 1.0, *, eps=1e-8):
        super().__init__()
        if (max_norm is not None and max_norm <= 0) or eps <= 0:
            raise ValueError("Expected positive gradient clamp and eps")
        self.max_norm, self.eps = max_norm, eps

    def _scales(self, grad, mask):
        dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32
        norm = grad.to(dtype).norm(dim=-1)
        if self.max_norm is None:
            return torch.ones_like(norm)
        scale = (self.max_norm / (norm + self.eps)).clamp(max=1.0)
        return scale if mask is None else torch.where(mask, scale, 1.0)

    def clip_gradient(self, grad, mask=None):
        return (grad * self._scales(grad, mask).unsqueeze(-1)).to(grad.dtype)

    @torch.no_grad()
    def clip_statistics(self, grad, mask=None):
        clipped = self._scales(grad, mask) < 1.0
        valid = torch.ones_like(clipped) if mask is None else mask.broadcast_to(clipped.shape)
        count = clipped.sum()
        return {"clipped": clipped, "count": count, "rate": count / valid.sum().clamp_min(1)}

    def forward(self, x, mask=None):
        if self.max_norm is None:
            return x
        return _PTGCIdentity.apply(x, mask, self)


class Any4Codebook(nn.Module):
    """A fitted 16-level scalar Lloyd–Max quantizer with two codes per byte."""

    def __init__(self, levels):
        super().__init__()
        levels = torch.as_tensor(levels)
        if levels.shape != (16,) or not torch.isfinite(levels).all() or (levels.diff() < 0).any():
            raise ValueError("Expected 16 sorted finite levels")
        self.register_buffer("levels", levels if levels.is_floating_point() else levels.float())

    @classmethod
    @torch.no_grad()
    def fit(cls, sample: Tensor, iterations=32):
        if not sample.numel() or iterations < 1 or not torch.isfinite(sample).all():
            raise ValueError("Expected finite samples and a positive iteration count")
        x = sample.reshape(-1).to(torch.float64 if sample.dtype == torch.float64 else torch.float32)
        levels = torch.quantile(x, (torch.arange(16, device=x.device, dtype=x.dtype) + 0.5) / 16)
        for _ in range(iterations):
            bins = torch.bucketize(x, (levels[1:] + levels[:-1]) / 2)
            sums = torch.zeros_like(levels).scatter_add_(0, bins, x)
            counts = torch.bincount(bins, minlength=16)
            levels = torch.where(counts > 0, sums / counts.clamp_min(1), levels).sort().values
        return cls(levels)

    def pack(self, x):
        codes = torch.bucketize(x.reshape(-1).to(self.levels), (self.levels[1:] + self.levels[:-1]) / 2)
        codes = F.pad(codes.to(torch.uint8), (0, codes.numel() % 2))
        return codes[::2] | (codes[1::2] << 4)

    def unpack(self, packed, shape):
        n = math.prod(shape)
        if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (n + 1) // 2:
            raise ValueError("Packed byte count does not match the requested Any4 shape")
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1)[:n]
        return self.levels[codes.long()].reshape(shape)

    def forward(self, x):
        return self.unpack(self.pack(x), x.shape).to(x)


class BitNet158IntRef(nn.Module):
    """Per-token INT8 activations and absmean-scaled ternary weights."""

    @staticmethod
    def quantize_weight(weight):
        work = weight.float()
        scale = work.abs().mean().clamp_min(torch.finfo(work.dtype).tiny)
        return (work / scale).round().clamp(-1, 1).to(torch.int8), scale

    def forward(self, x, weight, bias=None):
        aq, a_scale = _int8(x.float(), -1)
        wq, w_scale = self.quantize_weight(weight)
        result = _int_mm(aq, wq.mT) * a_scale * w_scale
        return result if bias is None else result + bias


class PolyComActivation(nn.Module):
    """Trainable polynomial of ReLU, or a sum of L2-normalized powers."""

    def __init__(self, coefficients=(0.0, 1.0, 0.0, 0.0), *, mode="relu", eps=1e-8):
        super().__init__()
        if mode not in ("relu", "norm") or not len(coefficients) or eps <= 0:
            raise ValueError("Invalid PolyCom coefficients, mode or eps")
        self.coefficients = nn.Parameter(torch.tensor(coefficients, dtype=torch.float32))
        self.mode, self.eps = mode, eps

    def forward(self, x):
        work = x if x.dtype == torch.float64 else x.float()
        coeffs = self.coefficients.to(work)
        if self.mode == "relu":
            z = work.relu()
            output = torch.zeros_like(z) + coeffs[-1]
            for coefficient in reversed(coeffs[:-1]):
                output = output * z + coefficient
        else:
            powers = [work.pow(degree) for degree in range(len(coeffs))]
            output = sum(c * p / p.norm(dim=-1, keepdim=True).clamp_min(self.eps) for c, p in zip(coeffs, powers))
        return output.to(x.dtype)


def _binary_reduce(nodes, merge):
    """Reduce aligned neighbors at each tree level, with a right identity."""
    while len(nodes) > 1:
        paired = [merge(nodes[i], nodes[i + 1]) for i in range(0, len(nodes) - 1, 2)]
        nodes = paired + nodes[-1:] if len(nodes) % 2 else paired
    return nodes[0]


def _fixed_feature_dot(x, y, tile):
    parts = [(left * right).sum(-1) for left, right in zip(x.split(tile, -1), y.split(tile, -1))]
    return _binary_reduce(parts, torch.add)


def _merge_attention(left, right):
    if left is None:
        return right
    if right is None:
        return left
    a, a_sum, a_value = left
    b, b_sum, b_value = right
    peak = torch.maximum(a, b)
    sa, sb = (a - peak).exp(), (b - peak).exp()
    return peak, sa * a_sum + sb * b_sum, sa * a_value + sb * b_value


class BatchInvariantAttentionRef(nn.Module):
    """Fixed feature tiles and a binary tree over absolute key tile indices.

    key_positions and query_positions optionally map padded or permuted inputs
    to their absolute positions. Masked keys can carry arbitrary position IDs.
    """

    def __init__(self, feature_tile=16, key_tile=16, *, causal=False):
        super().__init__()
        if min(feature_tile, key_tile) < 1:
            raise ValueError("Tile sizes must be positive")
        self.feature_tile, self.key_tile, self.causal = feature_tile, key_tile, causal

    def _row(self, q, k, v, valid, positions):
        keys: dict[int, dict[int, int]] = {}
        for column in valid.nonzero(as_tuple=True)[0].tolist():
            block, offset = divmod(int(positions[column]), self.key_tile)
            if block < 0:
                raise ValueError("Valid key positions must be nonnegative")
            offsets = keys.setdefault(block, {})
            if offset in offsets:
                raise ValueError("Valid key positions must be unique")
            offsets[offset] = column
        if not keys:
            return v.new_zeros(v.shape[-1]), q.new_full((), -torch.inf)
        nodes = {}
        for block, offsets in keys.items():
            ordered = sorted(offsets)
            slots = torch.tensor(ordered, device=q.device)
            columns = [offsets[offset] for offset in ordered]
            tile_k = k.new_zeros(self.key_tile, k.shape[-1]).index_copy(0, slots, k[columns])
            tile_v = v.new_zeros(self.key_tile, v.shape[-1]).index_copy(0, slots, v[columns])
            logits = _fixed_feature_dot(q, tile_k, self.feature_tile) * q.numel() ** -0.5
            keep = torch.zeros(self.key_tile, dtype=torch.bool, device=q.device).index_fill(0, slots, True)
            logits = logits.masked_fill(~keep, -torch.inf)
            peak = logits.max()
            p = (logits - peak).exp()
            nodes[block] = peak, p.sum(), (p[:, None] * tile_v).sum(0)
        # Empty subtrees are exact identities. The sparse tree also handles a
        # long prefix ending at a high absolute position without allocating it.
        while len(nodes) > 1:
            parents = {child // 2 for child in nodes}
            nodes = {i: _merge_attention(nodes.get(2 * i), nodes.get(2 * i + 1)) for i in parents}
        peak, total, value = next(iter(nodes.values()))
        return value / total, peak + total.log()

    def forward(self, q, k, v, mask=None, *, key_positions=None, query_positions=None, return_lse=False):
        _check_values(k, v)
        if q.ndim >= 4 and q.ndim == k.ndim and q.shape[-3] != k.shape[-3]:
            if not k.shape[-3] or q.shape[:-3] != k.shape[:-3] or q.shape[-3] % k.shape[-3]:
                raise ValueError("Query heads must be an integer multiple of key/value heads")
            copies = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(copies, dim=-3)
            v = v.repeat_interleave(copies, dim=-3)
        valid = _attention_mask(q, k, mask, False)
        batch, nq, nk = q.shape[:-2], q.shape[-2], k.shape[-2]
        if key_positions is None:
            key_positions = torch.arange(nk, device=q.device)
        if query_positions is None:
            query_positions = torch.arange(nq, device=q.device)
        if any(t.is_floating_point() or t.dtype == torch.bool for t in (key_positions, query_positions)):
            raise ValueError("Absolute positions must be integers")
        if q.ndim >= 4 and key_positions.shape == (*batch[:-1], nk):
            key_positions = key_positions.unsqueeze(-2)
        if q.ndim >= 4 and query_positions.shape == (*batch[:-1], nq):
            query_positions = query_positions.unsqueeze(-2)
        kp = key_positions.broadcast_to((*batch, nk)).reshape(-1, nk)
        qp = query_positions.broadcast_to((*batch, nq)).reshape(-1, nq)
        valid = valid.reshape(-1, nq, nk)
        if self.causal:
            valid = valid & (qp.unsqueeze(-1) >= kp.unsqueeze(-2))
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        queries = q.to(dtype).reshape(-1, nq, q.shape[-1])
        keys = k.to(dtype).reshape(-1, nk, k.shape[-1])
        values = v.to(dtype).reshape(-1, nk, v.shape[-1])
        if not len(queries):
            out = values.new_empty((*batch, nq, v.shape[-1]))
            lse = queries.new_empty((*batch, nq))
        else:
            rows = [
                self._row(queries[b, i], keys[b], values[b], valid[b, i], kp[b])
                for b in range(len(queries))
                for i in range(nq)
            ]
            out = torch.stack([row[0] for row in rows]).reshape(*batch, nq, v.shape[-1])
            lse = torch.stack([row[1] for row in rows]).reshape(*batch, nq)
        return (out, lse) if return_lse else out


class TPSizeInvariantLinearRef(nn.Module):
    """Simulate input-feature TP shards and reduce fixed global feature tiles.

    Pass the full tensors, or paired activation/weight shard sequences in global
    feature order. Shard boundaries do not change the floating-point reduction.
    """

    def __init__(self, feature_tile=16):
        super().__init__()
        if feature_tile < 1:
            raise ValueError("feature_tile must be positive")
        self.feature_tile = feature_tile

    def forward(self, x, weight, bias=None, *, tp_size=None):
        if not isinstance(x, Tensor) or not isinstance(weight, Tensor):
            if isinstance(x, Tensor) or isinstance(weight, Tensor) or not len(x) or len(x) != len(weight):
                raise ValueError("Expected matching activation and weight shard sequences")
            if any(a.shape[-1] != w.shape[-1] for a, w in zip(x, weight)):
                raise ValueError("Each shard must have matching feature widths")
            if tp_size is not None and tp_size != len(x):
                raise ValueError("tp_size does not match the number of shards")
            x, weight = torch.cat(tuple(x), dim=-1), torch.cat(tuple(weight), dim=-1)
        elif tp_size is not None:
            if not 1 <= tp_size <= x.shape[-1]:
                raise ValueError("tp_size must be between one and the input width")
            return self(x.tensor_split(tp_size, -1), weight.tensor_split(tp_size, -1), bias)
        if weight.ndim != 2 or not x.shape[-1] or x.shape[-1] != weight.shape[-1]:
            raise ValueError("Expected matching nonempty input features")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x, weight = x.to(dtype), weight.to(dtype)
        rows = x.reshape(-1, x.shape[-1])
        if not len(rows):
            return x.new_empty((*x.shape[:-1], weight.shape[0]))
        out = torch.stack([_fixed_feature_dot(row, weight, self.feature_tile) for row in rows])
        out = out.reshape(*x.shape[:-1], weight.shape[0])
        return out if bias is None else out + bias


class RequestKeyedGumbelRNG:
    """Stateless FP64 Gumbels from a request, decode step and global vocab ID."""

    def __init__(self, seed: int):
        self.seed = int(seed)

    def _draw(self, request_id, step, vocab_id):
        key = json.dumps([self.seed, request_id, step, vocab_id], ensure_ascii=True, separators=(",", ":")).encode(
            "ascii"
        )
        bits = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") >> 12
        u = (bits + 0.5) * 2.0**-52
        return -math.log(-math.log(u))

    def __call__(self, request_ids, step: int, vocab_ids, *, device=None):
        if isinstance(request_ids, Tensor):
            request_ids = request_ids.tolist()
        if isinstance(vocab_ids, Tensor):
            device = vocab_ids.device if device is None else device
            vocab_ids = vocab_ids.tolist()
        ids = tuple(int(v) for v in vocab_ids)
        requests = tuple(request_ids)
        if not all(isinstance(req, (str, int)) for req in requests):
            raise ValueError("Request IDs must be integers or strings")
        return torch.tensor(
            [[self._draw(req, int(step), v) for v in ids] for req in requests], device=device, dtype=torch.float64
        ).reshape(len(requests), len(ids))


class ALPPerturbedPolicy(nn.Module):
    """Add sigma[layer] * epsilon to a tensor using learned positive layer scales."""

    def __init__(self, num_layers: int, sigma_init=0.01):
        super().__init__()
        if num_layers < 1 or sigma_init <= 0:
            raise ValueError("Expected positive layer count and initial scale")
        inverse_softplus = sigma_init + math.log(-math.expm1(-sigma_init))
        self.raw_sigma = nn.Parameter(torch.full((num_layers,), inverse_softplus))

    @property
    def sigma(self):
        return F.softplus(self.raw_sigma)

    def forward(self, x, layer: int, epsilon=None, *, generator=None):
        if not 0 <= layer < self.raw_sigma.numel():
            raise ValueError("Layer index out of range")
        if epsilon is None:
            epsilon = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        if epsilon.shape != x.shape:
            raise ValueError("Noise must match the perturbed tensor")
        return x + self.sigma[layer].to(x) * epsilon.to(x)
