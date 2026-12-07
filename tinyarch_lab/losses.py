"""Fixed-shape language-model scoring rules and logit softcaps."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor


def apply_softcap(logits: Tensor, cap: float, mode: str = "tanh") -> Tensor:
    if cap <= 0:
        return logits
    if mode == "tanh":
        return cap * torch.tanh(logits / cap)
    if mode == "isru":
        return cap * logits * torch.rsqrt(logits.square() + cap * cap)
    raise ValueError(f"Unknown softcap mode: {mode}")


def entmax_probs(logits: Tensor, alpha: float = 1.5, n_iters: int = 40) -> Tensor:
    """Return alpha-entmax probabilities over the final (vocabulary) axis."""
    if not 1.0 < alpha <= 2.0:
        raise ValueError("entmax requires 1 < alpha <= 2")
    if n_iters < 1:
        raise ValueError("n_iters must be positive")
    scaled = (logits - logits.amax(dim=-1, keepdim=True)) * (alpha - 1.0)
    lower = torch.full_like(scaled[..., :1], -1.0)
    upper = torch.zeros_like(lower)
    # Fixed iterations and tensor selection preserve shapes under FakeTensorMode.
    for _ in range(n_iters):
        threshold = (lower + upper) * 0.5
        probs = (scaled - threshold).clamp_min(0).pow(1.0 / (alpha - 1.0))
        excess = probs.sum(dim=-1, keepdim=True) > 1.0
        lower = torch.where(excess, threshold, lower)
        upper = torch.where(excess, upper, threshold)
    probs = (scaled - (lower + upper) * 0.5).clamp_min(0).pow(1.0 / (alpha - 1.0))
    return probs / probs.sum(dim=-1, keepdim=True)


class _FenchelYoungTsallis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat_logits, flat_targets, alpha):
        z = flat_logits.float()
        q = entmax_probs(z, alpha)
        z_y = z.gather(-1, flat_targets.unsqueeze(-1)).squeeze(-1)
        entropy = (1.0 - q.pow(alpha).sum(-1)) / (alpha * (alpha - 1.0))
        ctx.save_for_backward(q, flat_targets)
        # The conjugate includes POSITIVE entropy, giving gradient q - e_y.
        return entropy + (q * z).sum(-1) - z_y

    @staticmethod
    def backward(ctx, grad_out):
        q, targets = ctx.saved_tensors
        grad_z = q.scatter_add(-1, targets.unsqueeze(-1), -torch.ones_like(targets.unsqueeze(-1), dtype=q.dtype))
        return grad_z * grad_out.unsqueeze(-1), None, None


def compute_lm_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    mode: str = "cross_entropy",
    alpha: float = 1.5,
    ignore_index: int = -100,
    reduction: str = "mean",
    stable_cancellation: bool = False,
) -> Tensor:
    """Score flattened [tokens, vocabulary] logits against [tokens] targets.

    Alternative objectives accumulate in FP32; an all-ignored batch returns zero.
    Cross entropy preserves PyTorch's native reduction semantics unless
    ``stable_cancellation=True``, which uses Barron's underflow/cancellation-safe
    FP32 logsumexp formulation (arXiv:2610.31642).
    """
    if mode == "cross_entropy" and not stable_cancellation:
        return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Unknown reduction: {reduction}")
    valid = targets != ignore_index
    safe_targets = torch.where(valid, targets, 0)
    if mode == "cross_entropy":
        z = logits.float()
        argmax = z.argmax(dim=-1, keepdim=True)
        m = z.gather(-1, argmax).squeeze(-1)
        z_y = z.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        other_mask = torch.ones_like(z, dtype=torch.bool).scatter_(-1, argmax, False)
        diff = torch.where(other_mask, z - m.unsqueeze(-1), float("-inf"))
        log_z_norm = torch.log1p(torch.exp(diff).sum(dim=-1))
        margin_gap = torch.where(safe_targets == argmax.squeeze(-1), torch.zeros_like(m), m - z_y)
        losses = margin_gap + log_z_norm
    elif mode == "brier":
        p = F.softmax(logits.float(), dim=-1)
        p_y = p.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        losses = p.square().sum(dim=-1) - 2.0 * p_y + 1.0
    elif mode == "spherical":
        if not alpha > 1.0:
            raise ValueError("spherical requires alpha > 1")
        q = F.softmax(logits.float(), dim=-1).clamp_min(1e-12)
        q_y = q.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        norm_alpha = q.pow(alpha).sum(-1).pow((alpha - 1.0) / alpha).clamp_min(1e-12)
        losses = (1.0 - q_y.pow(alpha - 1.0) / norm_alpha) / (alpha - 1.0)
    elif mode == "renyi":
        if not 0.0 < alpha < 1.0:
            raise ValueError("renyi requires 0 < alpha < 1")
        log_q = F.log_softmax(logits.float(), dim=-1)
        log_sum_q_alpha = torch.logsumexp(alpha * log_q, dim=-1)
        log_q_y = log_q.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        losses = (log_sum_q_alpha + alpha * ((alpha - 1.0) * log_q_y - log_sum_q_alpha).exp() - alpha) / (1.0 - alpha)
    elif mode == "tsallis_fy":
        losses = _FenchelYoungTsallis.apply(logits, safe_targets, alpha)
    else:
        raise ValueError(f"Unknown LM loss mode: {mode}")
    losses = losses * valid
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / valid.sum().clamp_min(1)


def _validate_mep_inputs(logits: Tensor, targets: Tensor, margin: float) -> tuple[Tensor, Tensor, int]:
    if not isinstance(logits, Tensor) or not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")
    if logits.ndim < 1 or logits.shape[-1] < 2 or logits.numel() == 0:
        raise ValueError("logits must be nonempty with vocabulary size >= 2")
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets must match logits leading dimensions")
    if (
        not isinstance(margin, (int, float))
        or isinstance(margin, bool)
        or margin < 0
        or not torch.isfinite(torch.tensor(float(margin)))
    ):
        raise ValueError("margin must be finite and nonnegative")
    vocab = logits.shape[-1]
    return logits.float().reshape(-1, vocab), targets.reshape(-1), vocab


def l2_mep(logits: Tensor, targets: Tensor, *, margin: float = 1.0, ignore_index: int = -100) -> Tensor:
    """Differentiable Euclidean Margin-Enforcing Projection (kexue.fm/11784).

    Projects each logit vector onto {z' : z'_y - z'_j >= margin for all j != y},
    minimizing ||z' - z||_2^2. Ignored positions are returned unchanged.
    """
    z, tgt, vocab = _validate_mep_inputs(logits, targets, margin)
    valid = tgt != ignore_index
    safe_tgt = torch.where(valid, tgt, 0)
    z_y = z.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    non_target = torch.ones_like(z, dtype=torch.bool).scatter_(-1, safe_tgt.unsqueeze(-1), False)
    z_other = z[non_target].reshape(z.shape[0], vocab - 1)
    s_sorted, _ = (z_other + float(margin)).sort(dim=-1, descending=True)
    k_idx = torch.arange(1, vocab, device=z.device, dtype=z.dtype)
    t_cand = (z_y.unsqueeze(-1) + s_sorted.cumsum(dim=-1)) / (k_idx + 1.0)
    k = (s_sorted > t_cand).sum(dim=-1)
    t_active = t_cand.gather(-1, (k - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    t = torch.where(k > 0, t_active, z_y)
    proj = torch.minimum(z, (t - float(margin)).unsqueeze(-1))
    proj = proj.scatter(-1, safe_tgt.unsqueeze(-1), t.unsqueeze(-1))
    proj = torch.where(valid.unsqueeze(-1), proj, z)
    return proj.reshape_as(logits).to(logits.dtype)


def l1_mep(logits: Tensor, targets: Tensor, *, margin: float = 1.0, ignore_index: int = -100) -> Tensor:
    """Differentiable L1 Margin-Enforcing Projection (kexue.fm/11784).

    Projects each logit vector onto {z' : z'_y - z'_j >= margin for all j != y},
    minimizing ||z' - z||_1. Ignored positions are returned unchanged.
    """
    z, tgt, vocab = _validate_mep_inputs(logits, targets, margin)
    valid = tgt != ignore_index
    safe_tgt = torch.where(valid, tgt, 0)
    z_y = z.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    non_target = torch.ones_like(z, dtype=torch.bool).scatter_(-1, safe_tgt.unsqueeze(-1), False)
    z_other = z[non_target].reshape(z.shape[0], vocab - 1)
    s_sorted, _ = (z_other + float(margin)).sort(dim=-1, descending=True)
    if vocab >= 3:
        t_one = 0.5 * (z_y + s_sorted[..., 0])
        t_two = torch.maximum(z_y, s_sorted[..., 1])
        t = torch.where(s_sorted[..., 1] > z_y, t_two, torch.where(s_sorted[..., 0] > z_y, t_one, z_y))
    else:
        t = torch.where(s_sorted[..., 0] > z_y, 0.5 * (z_y + s_sorted[..., 0]), z_y)
    proj = torch.minimum(z, (t - float(margin)).unsqueeze(-1))
    proj = proj.scatter(-1, safe_tgt.unsqueeze(-1), t.unsqueeze(-1))
    proj = torch.where(valid.unsqueeze(-1), proj, z)
    return proj.reshape_as(logits).to(logits.dtype)


def output_z_loss(logits: Tensor, targets: Tensor | None = None, ignore_index: int = -100) -> Tensor:
    """PaLM / OLMo-2 FP32 logsumexp(logits)^2 z-loss averaged over valid tokens."""
    z_sq = torch.logsumexp(logits.float(), dim=-1).square()
    if targets is None:
        return z_sq.mean()
    valid = targets.ne(ignore_index)
    if valid.shape != z_sq.shape:
        valid = valid.reshape(z_sq.shape)
    return (z_sq * valid).sum() / valid.sum().clamp_min(1)


def differentiable_lse_aux_loss(lse: Tensor, threshold: float = 20.0) -> Tensor:
    """Mean squared excess of attention logsumexp, accumulated in FP32.

    The returned scalar retains the graph so adding it to the training loss
    suppresses excessive attention logits; values below threshold cost zero.
    """
    if not lse.is_floating_point() or lse.numel() == 0:
        raise ValueError("lse must be a nonempty floating point tensor")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return (lse.float() - threshold).clamp_min(0).square().mean()


def accumulate_varlen_token_loss(
    losses_per_microbatch: Iterable[Tensor],
    valid_tokens_per_microbatch: Iterable[int | float],
) -> Tensor:
    """Combine scalar microbatch mean losses using exact valid-token weights.

    Zero-token microbatches contribute nothing (their mean may be NaN). An
    entirely empty accumulation is rejected; gradients retain token weighting.
    """
    losses, counts = list(losses_per_microbatch), list(valid_tokens_per_microbatch)
    if not losses or len(losses) != len(counts):
        raise ValueError("Expected equally sized nonempty loss/count lists")
    terms, total = [], 0
    for loss, count in zip(losses, counts):
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise ValueError("Each loss must be a scalar mean tensor")
        count_value = float(count)
        if not math.isfinite(count_value) or count_value < 0 or count_value != int(count_value):
            raise ValueError("Valid token counts must be nonnegative integers")
        count = int(count_value)
        if count:
            terms.append(loss.float().reshape(()) * count)
            total += count
    if not total:
        raise ValueError("At least one valid token is required")
    return torch.stack(terms).sum() / total


class _StableDistillCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher):
        s, t = student.float(), teacher.detach().float()
        teacher_prob = t.softmax(-1)
        ctx.save_for_backward(s, t, teacher_prob)
        ctx.student_dtype = student.dtype
        return -(teacher_prob * s.log_softmax(-1)).sum(-1).mean()

    @staticmethod
    def backward(ctx, grad_output):
        s, t, teacher_prob = ctx.saved_tensors
        # expm1 preserves small differences that subtracting two softmaxes loses.
        difference = s - t
        difference = difference - difference.mean(-1, keepdim=True)
        nearby = difference.abs().amax(-1, keepdim=True) < 0.5
        residual = torch.expm1(torch.where(nearby, difference, torch.zeros_like(difference)))
        mean_residual = (teacher_prob * residual).sum(-1, keepdim=True)
        stable = teacher_prob * (residual - mean_residual) / (1 + mean_residual)
        gradient = torch.where(nearby, stable, s.softmax(-1) - teacher_prob)
        # Recover the dominant coordinate from the zero-sum identity.
        index = teacher_prob.argmax(-1, keepdim=True)
        others = gradient.scatter(-1, index, 0.0)
        gradient = others.scatter(-1, index, -others.sum(-1, keepdim=True))
        count = s.numel() // s.shape[-1]
        return (gradient * (grad_output / count)).to(ctx.student_dtype), None


def stable_distill_ce_loss(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    """Mean soft-target CE with cancellation-safe first-order student gradients.

    Teacher targets are detached. The expm1 identity avoids subtracting nearly
    equal softmax probabilities (arXiv:2610.31642); equal logits give zero
    gradient exactly. This reference custom backward does not support Hessians.
    """
    if student_logits.shape != teacher_logits.shape or student_logits.ndim < 1 or student_logits.numel() == 0:
        raise ValueError("Student/teacher need matching nonempty vocabulary tensors")
    if any(not x.is_floating_point() or not bool(torch.isfinite(x).all()) for x in (student_logits, teacher_logits)):
        raise ValueError("Distillation logits must be finite floating point values")
    if student_logits.device != teacher_logits.device:
        raise ValueError("Student and teacher must share a device")
    return _StableDistillCE.apply(student_logits, teacher_logits)
