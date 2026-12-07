"""Portable outcome-reward policy gradients; final two axes are group and token.

Log probabilities have shape (..., G, T), rewards (..., G), and masks match
log probabilities. Inputs from rollout/reference policies are always detached.
These are reference objectives, not distributed trainer implementations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def _mean(x: Tensor, mask: Tensor, token_average: bool = True) -> Tensor:
    mask = mask.to(x.dtype)
    x = torch.where(mask.bool(), x, torch.zeros_like(x))
    if token_average:
        return (x * mask).sum() / mask.sum().clamp_min(1)
    valid = mask.sum(-1) > 0
    means = (x * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return (means * valid).sum() / valid.sum().clamp_min(1)


def group_advantages(rewards: Tensor, norm_mode: str = "group_std", *, mask: Tensor | None = None) -> Tensor:
    """Center valid completions per prompt. A token mask or response mask is accepted."""
    if mask is None:
        valid = torch.ones_like(rewards, dtype=torch.bool)
    elif mask.ndim == rewards.ndim + 1:
        valid = mask.bool().any(-1)
    else:
        valid = mask.bool()
    if rewards.ndim < 1 or rewards.numel() == 0 or rewards.shape != valid.shape:
        raise ValueError("rewards must be nonempty and match completion validity")
    if norm_mode not in ("group_std", "batch_std", "none", "group_mean"):
        raise ValueError("unknown reward normalization")
    r = torch.where(valid, rewards.detach().double(), 0.0)
    if not torch.isfinite(r).all():
        raise ValueError("valid rewards must be finite")
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    # Center relative to a group member so equal rewards yield exactly zero.
    first = r.gather(-1, valid.long().argmax(-1, keepdim=True))
    shifted = torch.where(valid, r - first, 0.0)
    advantage = torch.where(valid, shifted - shifted.sum(-1, keepdim=True) / count, 0.0)
    if norm_mode == "group_std":
        std = (advantage.square().sum(-1, keepdim=True) / count).sqrt()
        advantage = advantage / std.clamp_min(1e-8)
    elif norm_mode == "batch_std":
        std = (advantage.square().sum() / valid.sum().clamp_min(1)).sqrt()
        advantage = advantage / std.clamp_min(1e-8)
    return advantage.float()


def _policy_loss(
    cur, old, ref, advantage, mask, low, high, kl_coef, token_average, correction=None, *, k3_full_grad=False
):
    if cur.shape != mask.shape or old.shape != cur.shape or ref.shape != cur.shape:
        raise ValueError("log probabilities and mask must have identical shapes")
    valid = mask.bool()
    cur = torch.where(valid, cur.float(), 0)
    old = torch.where(valid, old.detach().float(), 0)
    ref = torch.where(valid, ref.detach().float(), 0)
    ratio = (cur - old).clamp(-60, 60).exp()
    advantage = advantage.detach()
    if advantage.ndim == cur.ndim - 1:
        advantage = advantage.unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - low, 1 + high) * advantage)
    if correction is not None:
        surrogate = surrogate * correction.detach()
    if k3_full_grad:
        kl = full_grad_k3_kl(cur, ref, old, mask, reduction="none")
    else:
        delta = ref - cur
        kl = delta.clamp(-60, 60).expm1() - delta
    return _mean(-surrogate + kl_coef * kl, mask, token_average)


def grpo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    clip_eps=0.2,
    kl_coef=0.04,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """Group-normalized clipped PPO surrogate, averaged equally by response."""
    return _policy_loss(
        logp_cur,
        logp_old,
        logp_ref,
        group_advantages(rewards, norm_mode, mask=mask),
        mask,
        clip_eps,
        clip_eps,
        kl_coef,
        False,
        correction,
        k3_full_grad=k3_full_grad,
    )


def dapo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    eps_low=0.2,
    eps_high=0.28,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """Asymmetric clipping with global valid-token averaging."""
    return _policy_loss(
        logp_cur,
        logp_old,
        logp_ref,
        group_advantages(rewards, norm_mode, mask=mask),
        mask,
        eps_low,
        eps_high,
        kl_coef,
        True,
        correction,
        k3_full_grad=k3_full_grad,
    )


def reinforce_pp_loss(
    logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.2, kl_coef=0.04, *, correction=None, k3_full_grad=False
):
    """Outcome-only REINFORCE++ with global reward whitening and PPO clipping."""
    valid = mask.bool().any(-1)
    advantage = group_advantages(rewards.flatten(), "group_std", mask=valid.flatten()).reshape_as(rewards)
    return _policy_loss(
        logp_cur,
        logp_old,
        logp_ref,
        advantage,
        mask,
        clip_eps,
        clip_eps,
        kl_coef,
        True,
        correction,
        k3_full_grad=k3_full_grad,
    )


def rloo_loss(
    logp_cur, logp_old, logp_ref, rewards, mask, clip_eps=0.2, kl_coef=0.04, *, correction=None, k3_full_grad=False
):
    """Leave-one-out reward baseline with a clipped off-policy surrogate."""
    if rewards.shape[-1] < 2:
        raise ValueError("RLOO requires at least two completions per prompt")
    valid = mask.bool().any(-1)
    count = valid.sum(-1, keepdim=True)
    if (count == 1).any():
        raise ValueError("RLOO requires at least two valid completions per active prompt")
    centered = group_advantages(rewards, "none", mask=valid)
    advantage = centered * count / (count - 1).clamp_min(1)
    return _policy_loss(
        logp_cur,
        logp_old,
        logp_ref,
        advantage,
        mask,
        clip_eps,
        clip_eps,
        kl_coef,
        False,
        correction,
        k3_full_grad=k3_full_grad,
    )


def opo_length_weighted_baseline(rewards: Tensor, lengths: Tensor) -> Tensor:
    """Return one baseline per group, retaining a broadcastable last axis."""
    if rewards.shape != lengths.shape:
        raise ValueError("rewards and lengths must match")
    lengths = lengths.detach().float().clamp_min(0)
    reward = torch.where(lengths > 0, rewards.detach().float(), 0.0)
    return (reward * lengths).sum(-1, keepdim=True) / lengths.sum(-1, keepdim=True).clamp_min(1)


def maxrl_pass_at_k_loss(logp_cur: Tensor, rewards: Tensor, mask: Tensor) -> Tensor:
    """Finite-group MaxRL: maximize likelihood of sampled verified successes.

    Nonnegative rewards select successes and normalization is per prompt.
    All-failed groups contribute zero; this is not a differentiable empirical
    pass@k score.
    """
    if logp_cur.ndim < 2 or min(logp_cur.shape) == 0:
        raise ValueError("Expected nonempty (..., group, token) logp_cur")
    if logp_cur.shape != mask.shape or rewards.shape != logp_cur.shape[:-1]:
        raise ValueError("Expected aligned (..., group, token) logps/mask and (..., group) rewards")
    valid = mask.bool()
    if not torch.isfinite(rewards[valid.any(-1)]).all():
        raise ValueError("valid rewards must be finite")
    weights_tok = torch.where(valid, mask.detach().float(), 0.0)
    seq_logp = (torch.where(valid, logp_cur.float(), 0.0) * weights_tok).sum(-1)
    seq_valid = valid.any(-1)
    r = torch.where(seq_valid, rewards.detach().float().clamp_min(0.0), 0.0)
    r_sum = r.sum(-1, keepdim=True)
    safe_sum = torch.where(r_sum > 0, r_sum, torch.ones_like(r_sum))
    success_weights = torch.where(r_sum > 0, r / safe_sum, torch.zeros_like(r))
    return -(success_weights * seq_logp).sum() / seq_valid.any(-1).sum().clamp_min(1)


def length_penalty_reward(rewards: Tensor, lengths: Tensor, penalty=0.01, target_length=0):
    return rewards - penalty * (lengths - target_length).clamp_min(0).to(rewards.dtype)


def tis_mis_correction(logp_train, logp_infer, advantages, mask, clip_max=2.0, level="sequence"):
    """Return detached corrected advantages using capped IS and outlier masking.

    Ratio is pi_train/pi_infer (sampling policy). Sequence level uses the SUM
    of token log ratios. Ratios below 1/clip_max are masked; upper ratios cap at
    clip_max. Padding never contributes to either ratio or output.
    """
    if clip_max < 1 or level not in ("sequence", "token"):
        raise ValueError("clip_max must be >=1 and level sequence or token")
    delta = torch.where(mask.bool(), logp_train.detach().float() - logp_infer.detach().float(), 0)
    if level == "sequence":
        delta = delta.sum(-1, keepdim=True)
    ratio = delta.clamp(-60, 60).exp()
    weight = ratio.clamp(max=clip_max) * (ratio >= 1 / clip_max)
    a = advantages.detach()
    if a.ndim == mask.ndim - 1:
        a = a.unsqueeze(-1)
    return a * weight * mask


def _ratio_inputs(cur, old, ref, rewards, mask):
    if (
        cur.shape != old.shape
        or cur.shape != ref.shape
        or cur.shape != mask.shape
        or rewards.shape != cur.shape[:-1]
        or cur.ndim < 2
    ):
        raise ValueError("Expected aligned (..., group, token) logps and (..., group) rewards")
    valid = mask.bool()
    cur = torch.where(valid, cur.float(), 0)
    old = torch.where(valid, old.detach().float(), 0)
    ref = torch.where(valid, ref.detach().float(), 0)
    return cur, old, ref


def _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, token_average, *, old=None, k3_full_grad=False):
    if kl_coef < 0:
        raise ValueError("kl_coef must be nonnegative")
    if correction is not None:
        surrogate = surrogate * correction.detach()
    if k3_full_grad:
        kl = full_grad_k3_kl(cur, ref, old, mask, reduction="none")
    else:
        delta = ref - cur
        kl = delta.clamp(-60, 60).expm1() - delta
    return _mean(-surrogate + kl_coef * kl, mask, token_average)


def gspo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    clip_eps=0.2,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """GSPO: clip the geometric mean token ratio, weighting responses equally."""
    if not 0 <= clip_eps < 1:
        raise ValueError("clip_eps must be in [0, 1)")
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    ratio = (((cur - old) * mask).sum(-1, keepdim=True) / lengths).clamp(-60, 60).exp()
    advantage = group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage)
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, False, old=old, k3_full_grad=k3_full_grad)


def dr_grpo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    clip_eps=0.2,
    kl_coef=0.0,
    *,
    max_completion_length=None,
    correction=None,
    k3_full_grad=False,
):
    """Group-mean baseline without whitening, with a fixed token denominator.

    Every response uses the same maximum completion length, including responses
    with padding. By default this is the supplied token-axis capacity.
    """
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    capacity = cur.shape[-1] if max_completion_length is None else max_completion_length
    if capacity < cur.shape[-1] or capacity <= 0:
        raise ValueError("max_completion_length must cover the token-axis capacity")
    loss = _policy_loss(
        cur,
        old,
        ref,
        group_advantages(rewards, "none", mask=mask),
        mask,
        clip_eps,
        clip_eps,
        kl_coef,
        True,
        correction,
        k3_full_grad=k3_full_grad,
    )
    return loss * mask.sum() / (mask.bool().any(-1).sum().clamp_min(1) * capacity)


def gmpo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    clip_eps=0.4,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """GMPO: pessimistic token clipping followed by geometric aggregation.

    clip_eps bounds log importance ratios, so the ratio interval is
    [exp(-clip_eps), exp(clip_eps)]. See arXiv:2507.20673, Eq. 4.
    """
    if clip_eps < 0:
        raise ValueError("clip_eps must be nonnegative")
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    log_ratio = (cur - old).clamp(-60, 60)
    clipped_log = log_ratio.clamp(-clip_eps, clip_eps)
    advantage = group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1)
    # Multiplication by a negative advantage reverses the pessimistic choice.
    pessimistic_log = torch.where(
        advantage >= 0, torch.minimum(log_ratio, clipped_log), torch.maximum(log_ratio, clipped_log)
    )
    ratio = ((pessimistic_log * mask).sum(-1, keepdim=True) / lengths).exp()
    return _finish_surrogate(
        ratio * advantage, cur, ref, mask, kl_coef, correction, False, old=old, k3_full_grad=k3_full_grad
    )


def cispo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    eps_low=0.2,
    eps_high=0.28,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """Clip detached IS weights, leaving the log-policy gradient active."""
    if not 0 <= eps_low <= 1 or eps_high < 0:
        raise ValueError("Invalid IS clipping bounds")
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    weight = (cur.detach() - old).clamp(-60, 60).exp().clamp(1 - eps_low, 1 + eps_high)
    surrogate = weight * group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1) * cur
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, True, old=old, k3_full_grad=k3_full_grad)


def sapo_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    tau_pos=1.0,
    tau_neg=1.05,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """SAPO sigmoid surrogate, arXiv:2511.20347 Eq. 6; temperatures are slopes."""
    if tau_pos <= 0 or tau_neg <= 0:
        raise ValueError("SAPO temperatures must be positive")
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    advantage = group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1)
    tau = torch.where(advantage > 0, tau_pos, tau_neg)
    ratio = (cur - old).clamp(-60, 60).exp()
    surrogate = (4 / tau) * torch.sigmoid(tau * (ratio - 1)) * advantage
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, False, old=old, k3_full_grad=k3_full_grad)


def reinforce_zero_loss(
    logp_cur,
    logp_old,
    logp_ref,
    rewards,
    mask,
    kl_coef=0.0,
    norm_mode="group_std",
    *,
    correction=None,
    k3_full_grad=False,
):
    """Unclipped token IS objective; old logps MUST be the actual sampling policy.

    Train/inference numerical alignment is the caller's responsibility. No
    PPO clipping is applied; log ratios are bounded to [-60, 60] for finite
    FP32 exponentiation.
    """
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    surrogate = (cur - old).clamp(-60, 60).exp() * group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1)
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, True, old=old, k3_full_grad=k3_full_grad)


def vimco_loss(log_weights: Tensor, logp_samples: Tensor, mask: Tensor | None = None) -> Tensor:
    """VIMCO surrogate for a log-mean importance-weight bound (Mnih, 2016).

    log_weights has shape (..., K), K>=2. logp_samples is (..., K), or token
    logps (..., K, T) with a matching mask. Keep log_weights differentiable
    for the direct bound gradient, e.g. log_joint - logp_samples. Sampling must
    be on-policy. The returned value is the negative bound with its estimator
    gradient, including the leave-one-out geometric baseline score term.
    """
    if mask is not None:
        if mask.shape != logp_samples.shape or logp_samples.shape[:-1] != log_weights.shape:
            raise ValueError("Token logps/mask must align with sample log weights")
        logp_samples = (torch.where(mask.bool(), logp_samples.float(), 0) * mask).sum(-1)
    if log_weights.shape != logp_samples.shape or log_weights.ndim < 1 or log_weights.shape[-1] < 2:
        raise ValueError("VIMCO needs matching (..., K) tensors with K >= 2")
    logw = log_weights.float()
    k = logw.shape[-1]
    log_k = logw.new_tensor(k).log()
    bound = torch.logsumexp(logw, -1) - log_k
    # Replace only sample i by the geometric mean of the other K-1 weights.
    loo = (logw.sum(-1, keepdim=True) - logw) / (k - 1)
    eye = torch.eye(k, device=logw.device, dtype=torch.bool)
    replaced = torch.where(eye, loo.unsqueeze(-1), logw.unsqueeze(-2))
    baseline = torch.logsumexp(replaced, -1) - log_k
    score = ((bound.unsqueeze(-1) - baseline).detach() * logp_samples).sum(-1)
    return -(bound + score - score.detach()).mean()


def _reduce_pair_logp(logp: Tensor, mask: Tensor | None, *, average: bool) -> tuple[Tensor, Tensor | None]:
    if mask is not None:
        if mask.shape != logp.shape:
            raise ValueError("logp and mask must have identical shapes")
        valid = mask.bool()
        masked = torch.where(valid, logp.float(), 0.0)
        counts = valid.to(torch.float32).sum(-1)
        total = masked.sum(-1)
        return (total / counts.clamp_min(1) if average else total), counts > 0
    if logp.ndim >= 2:
        return (logp.float().mean(-1) if average else logp.float().sum(-1)), None
    return logp.float(), None


def _pair_mean(loss: Tensor, chosen_valid: Tensor | None, rejected_valid: Tensor | None) -> Tensor:
    valid = chosen_valid
    if rejected_valid is not None:
        valid = rejected_valid if valid is None else (valid & rejected_valid)
    if valid is None:
        return loss.mean()
    weights = valid.to(loss.dtype)
    return (torch.where(valid, loss, 0.0) * weights).sum() / weights.sum().clamp_min(1)


def dpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    ref_chosen_logp: Tensor,
    ref_rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Direct Preference Optimization loss (Rafailov et al., 2023)."""
    if beta <= 0 or not math.isfinite(beta):
        raise ValueError("beta must be positive and finite")
    if not 0.0 <= label_smoothing <= 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5]")
    if chosen_logp.shape != ref_chosen_logp.shape or rejected_logp.shape != ref_rejected_logp.shape:
        raise ValueError("Policy and reference log probabilities must match in shape")
    pi_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=False)
    pi_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=False)
    ref_w, _ = _reduce_pair_logp(ref_chosen_logp.detach(), chosen_mask, average=False)
    ref_l, _ = _reduce_pair_logp(ref_rejected_logp.detach(), rejected_mask, average=False)
    if pi_w.shape != pi_l.shape:
        raise ValueError("Reduced chosen and rejected sequence shapes must match")
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    loss = -F.logsigmoid(logits)
    if label_smoothing > 0.0:
        loss = (1.0 - label_smoothing) * loss - label_smoothing * F.logsigmoid(-logits)
    return _pair_mean(loss, valid_w, valid_l)


def simpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Tensor:
    """Reference-free length-normalized preference loss (Meng et al., 2024)."""
    if beta <= 0 or not math.isfinite(beta) or gamma < 0 or not math.isfinite(gamma):
        raise ValueError("beta must be positive and gamma nonnegative")
    avg_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=True)
    avg_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=True)
    if avg_w.shape != avg_l.shape:
        raise ValueError("Reduced chosen and rejected sequence shapes must match")
    loss = -F.logsigmoid(beta * (avg_w - avg_l) - gamma)
    return _pair_mean(loss, valid_w, valid_l)


def orpo_loss(
    chosen_logp: Tensor,
    rejected_logp: Tensor,
    chosen_mask: Tensor | None = None,
    rejected_mask: Tensor | None = None,
    lam: float = 0.1,
) -> Tensor:
    """Monolithic SFT plus log-odds-ratio preference loss (Hong et al., 2024)."""
    if lam < 0 or not math.isfinite(lam):
        raise ValueError("lam must be nonnegative and finite")
    avg_w, valid_w = _reduce_pair_logp(chosen_logp, chosen_mask, average=True)
    avg_l, valid_l = _reduce_pair_logp(rejected_logp, rejected_mask, average=True)
    if avg_w.shape != avg_l.shape:
        raise ValueError("Reduced chosen and rejected sequence shapes must match")

    def _log_odds(avg_logp: Tensor) -> Tensor:
        safe = avg_logp.clamp(max=-1e-7)
        log_1m_p = (-torch.expm1(safe)).clamp_min(1e-7).log()
        return avg_logp - log_1m_p

    log_odds_ratio = _log_odds(avg_w) - _log_odds(avg_l)
    loss = -avg_w + lam * (-F.logsigmoid(log_odds_ratio))
    return _pair_mean(loss, valid_w, valid_l)


def high_entropy_token_mask(
    token_entropy: Tensor,
    mask: Tensor | None = None,
    top_frac: float = 0.2,
) -> Tensor:
    """Select the top ``top_frac`` highest-entropy valid tokens (Wang et al., 2025)."""
    if not 0.0 <= top_frac <= 1.0 or not math.isfinite(top_frac):
        raise ValueError("top_frac must be in [0, 1]")
    if mask is not None and mask.shape != token_entropy.shape:
        raise ValueError("mask must match token_entropy shape")
    valid = torch.ones_like(token_entropy, dtype=torch.bool) if mask is None else mask.bool()
    out = torch.zeros_like(token_entropy, dtype=torch.float32, memory_format=torch.contiguous_format)
    flat_valid = valid.reshape(-1)
    n_valid = int(flat_valid.sum().item())
    if n_valid == 0 or top_frac == 0.0:
        return out
    if top_frac == 1.0:
        return valid.to(torch.float32)
    flat_ent = token_entropy.detach().float().reshape(-1)
    valid_idx = flat_valid.nonzero(as_tuple=False).squeeze(-1)
    k = min(n_valid, max(1, math.ceil(top_frac * n_valid)))
    chosen = valid_idx[flat_ent[valid_idx].topk(k).indices]
    out.view(-1).scatter_(0, chosen, 1.0)
    return out


def clip_cov_mask(
    logp_cur: Tensor,
    advantages: Tensor,
    mask: Tensor | None = None,
    top_frac: float = 0.002,
) -> Tensor:
    """Mask out the top ``top_frac`` positive-covariance tokens to prevent entropy collapse."""
    if not 0.0 <= top_frac <= 1.0 or not math.isfinite(top_frac):
        raise ValueError("top_frac must be in [0, 1]")
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError("mask must match logp_cur shape")
    adv = advantages.detach().float()
    if adv.ndim == logp_cur.ndim - 1 and adv.shape == logp_cur.shape[:-1]:
        adv = adv.unsqueeze(-1).expand_as(logp_cur)
    elif adv.shape != logp_cur.shape:
        raise ValueError("advantages must match logp_cur or its leading dimensions")
    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    keep = valid.to(torch.float32).contiguous()
    n_valid = int(valid.sum().item())
    if n_valid == 0 or top_frac == 0.0:
        return keep
    logp_f = logp_cur.detach().float()
    valid_f = valid.to(torch.float32)
    mean_logp = (torch.where(valid, logp_f, 0.0) * valid_f).sum() / n_valid
    mean_adv = (torch.where(valid, adv, 0.0) * valid_f).sum() / n_valid
    cov = (logp_f - mean_logp) * (adv - mean_adv)
    pos_mask = valid & (cov > 0)
    n_pos = int(pos_mask.sum().item())
    if n_pos == 0:
        return keep
    k = min(n_pos, max(1, math.ceil(top_frac * n_valid)))
    pos_idx = pos_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    top_pos = pos_idx[cov.reshape(-1)[pos_idx].topk(k).indices]
    keep.view(-1).scatter_(0, top_pos, 0.0)
    return keep


def asymmetric_advantage_weight(
    advantages: Tensor,
    pos_weight: float = 0.1,
    neg_weight: float = 1.0,
) -> Tensor:
    """Return detached W-REINFORCE asymmetric weights for positive vs non-positive advantages."""
    if pos_weight < 0 or neg_weight < 0 or not (math.isfinite(pos_weight) and math.isfinite(neg_weight)):
        raise ValueError("pos_weight and neg_weight must be finite and nonnegative")
    adv = advantages.detach()
    dtype = adv.dtype if adv.is_floating_point() else torch.float32
    pos = torch.full_like(adv, pos_weight, dtype=dtype)
    neg = torch.full_like(adv, neg_weight, dtype=dtype)
    return torch.where(adv > 0, pos, neg)


def implicit_prm_loss(
    logp_cur: Tensor,
    logp_ref: Tensor,
    outcome_labels: Tensor,
    mask: Tensor | None = None,
    beta: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """PRIME implicit process reward loss and detached token-level rewards."""
    if beta <= 0 or not math.isfinite(beta):
        raise ValueError("beta must be positive and finite")
    if logp_cur.shape != logp_ref.shape or logp_cur.ndim < 1:
        raise ValueError("logp_cur and logp_ref must have identical nonempty shapes")
    if outcome_labels.shape != logp_cur.shape[:-1]:
        raise ValueError("outcome_labels must match leading dimensions of logp_cur")
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError("mask must match logp_cur shape")
    labels = outcome_labels.detach().float()
    if not torch.isfinite(labels).all() or (labels < 0).any() or (labels > 1).any():
        raise ValueError("outcome_labels must be finite and in [0, 1]")
    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    token_rewards = beta * torch.where(valid, logp_cur.float() - logp_ref.detach().float(), 0.0)
    seq_rewards = token_rewards.sum(-1)
    bce = F.binary_cross_entropy_with_logits(seq_rewards, labels, reduction="none")
    if mask is not None:
        seq_valid = valid.any(-1)
        weights = seq_valid.to(bce.dtype)
        prm_loss = (torch.where(seq_valid, bce, 0.0) * weights).sum() / weights.sum().clamp_min(1)
    else:
        prm_loss = bce.mean()
    return prm_loss, token_rewards.detach()


def decoupled_gae(
    rewards: Tensor,
    values: Tensor,
    mask: Tensor | None = None,
    gamma: float = 1.0,
    lam_actor: float = 0.95,
    lam_critic: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """VC-PPO decoupled GAE using distinct lambda parameters for actor and critic."""
    if rewards.shape != values.shape or rewards.ndim < 1:
        raise ValueError("rewards and values must have identical nonempty shapes")
    if mask is not None and mask.shape != rewards.shape:
        raise ValueError("mask must match rewards shape")
    if not (0.0 <= gamma <= 1.0 and 0.0 <= lam_actor <= 1.0 and 0.0 <= lam_critic <= 1.0):
        raise ValueError("gamma, lam_actor, and lam_critic must lie in [0, 1]")
    r = rewards.detach().float()
    v = values.detach().float()
    valid = torch.ones_like(r, dtype=torch.bool) if mask is None else mask.bool()
    valid_f = valid.to(torch.float32)
    r = torch.where(valid, r, 0.0)
    v = torch.where(valid, v, 0.0)
    t_steps = r.shape[-1]
    actor_adv = torch.zeros_like(r)
    critic_adv = torch.zeros_like(r)
    next_actor = torch.zeros_like(r[..., 0])
    next_critic = torch.zeros_like(r[..., 0])
    next_v = torch.zeros_like(r[..., 0])
    next_valid = torch.zeros_like(valid_f[..., 0])
    for t in range(t_steps - 1, -1, -1):
        vt = valid_f[..., t]
        delta = (r[..., t] + gamma * next_v * next_valid - v[..., t]) * vt
        next_actor = (delta + gamma * lam_actor * next_valid * next_actor) * vt
        next_critic = (delta + gamma * lam_critic * next_valid * next_critic) * vt
        actor_adv[..., t] = next_actor
        critic_adv[..., t] = next_critic
        next_v = v[..., t]
        next_valid = vt
    value_targets = (v + critic_adv) * valid_f
    return actor_adv, value_targets


def ppo_value_loss(
    values: Tensor,
    old_values: Tensor,
    returns: Tensor,
    mask: Tensor | None = None,
    clip_eps: float = 0.2,
) -> Tensor:
    """Clipped PPO value function loss."""
    if values.shape != old_values.shape or values.shape != returns.shape:
        raise ValueError("values, old_values, and returns must have identical shapes")
    if mask is not None and mask.shape != values.shape:
        raise ValueError("mask must match values shape")
    if clip_eps < 0 or not math.isfinite(clip_eps):
        raise ValueError("clip_eps must be finite and nonnegative")
    valid = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.bool()
    v = torch.where(valid, values.float(), 0.0)
    old_v = torch.where(valid, old_values.detach().float(), 0.0)
    ret = torch.where(valid, returns.detach().float(), 0.0)
    v_clipped = old_v + (v - old_v).clamp(-clip_eps, clip_eps)
    vf_loss = 0.5 * torch.maximum((v - ret).square(), (v_clipped - ret).square())
    active = torch.ones_like(v) if mask is None else mask
    return _mean(vf_loss, active, token_average=True)


def soft_overlong_reward(
    rewards: Tensor,
    lengths: Tensor,
    max_len: int,
    cache_len: int,
    penalty: float = 1.0,
) -> Tensor:
    """DAPO soft overlong punishment ramping linearly over [max_len - cache_len, max_len]."""
    if rewards.shape != lengths.shape:
        raise ValueError("rewards and lengths must match")
    if max_len < 1 or cache_len < 0 or cache_len > max_len:
        raise ValueError("Require max_len >= 1 and 0 <= cache_len <= max_len")
    if penalty < 0 or not math.isfinite(penalty):
        raise ValueError("penalty must be finite and nonnegative")
    lens = lengths.detach().float().clamp_min(0)
    if cache_len == 0:
        frac = (lens > max_len).to(torch.float32)
    else:
        soft_start = max_len - cache_len
        frac = ((lens - soft_start) / cache_len).clamp(0.0, 1.0)
    return rewards - (penalty * frac).to(rewards.dtype)


def agentic_staleness_mask(
    action_mask: Tensor,
    token_policy_version: Tensor,
    current_version: int,
    max_staleness: int = 2,
    truncated: Tensor | None = None,
) -> Tensor:
    """Filter action tokens by policy-version staleness and optional truncation flags."""
    if action_mask.shape != token_policy_version.shape:
        raise ValueError("action_mask and token_policy_version must match in shape")
    if current_version < 0 or max_staleness < 0:
        raise ValueError("current_version and max_staleness must be nonnegative")
    age = current_version - token_policy_version.detach()
    keep = action_mask.bool() & (age >= 0) & (age <= max_staleness)
    if truncated is not None:
        if truncated.ndim == action_mask.ndim - 1 and truncated.shape == action_mask.shape[:-1]:
            not_trunc = ~truncated.bool().unsqueeze(-1)
        elif truncated.shape == action_mask.shape:
            not_trunc = ~truncated.bool()
        else:
            raise ValueError("truncated must match action_mask or its leading sequence shape")
        keep = keep & not_trunc
    return keep.to(torch.float32)


def opo_loss(
    logp_cur: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    rewards: Tensor,
    mask: Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    *,
    correction: Tensor | None = None,
    k3_full_grad: bool = False,
) -> Tensor:
    """OPO: token-averaged clipped surrogate with length-weighted group baseline."""
    cur, old, ref = _ratio_inputs(logp_cur, logp_old, logp_ref, rewards, mask)
    if clip_eps < 0 or kl_coef < 0:
        raise ValueError("clip_eps and kl_coef must be nonnegative")
    lengths = torch.where(mask.bool(), mask.detach().float(), 0.0).sum(-1)
    baseline = opo_length_weighted_baseline(rewards, lengths)
    advantage = torch.where(lengths > 0, rewards.detach().float() - baseline, 0.0)
    return _policy_loss(
        cur, old, ref, advantage, mask, clip_eps, clip_eps, kl_coef, True, correction, k3_full_grad=k3_full_grad
    )


def full_grad_k3_kl(
    logp_cur: Tensor,
    logp_ref: Tensor,
    logp_old: Tensor | None = None,
    mask: Tensor | None = None,
    *,
    baseline: Tensor | float = 0.0,
    token_average: bool = True,
    reduction: str = "mean",
) -> Tensor:
    """Off-policy importance-sampled full-gradient K3 KL estimator (arXiv:2512.21852).

    Computes:
        ratio.detach() * (expm1(ref - cur) - (ref - cur))
        + (ratio - ratio.detach()) * (k3.detach() - baseline)

    The second term supplies the unbiased score-function gradient contribution
    with optional baseline control variate while leaving forward KL expectation
    exact under off-policy importance weighting.
    """
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be 'mean' or 'none'")
    if logp_cur.shape != logp_ref.shape or logp_cur.ndim < 1:
        raise ValueError("logp_cur and logp_ref must have identical nonempty shapes")
    if logp_old is not None and logp_old.shape != logp_cur.shape:
        raise ValueError("logp_old must match logp_cur shape")
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError("mask must match logp_cur shape")

    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    cur = torch.where(valid, logp_cur.float(), 0.0)
    ref = torch.where(valid, logp_ref.detach().float(), 0.0)
    old = cur.detach() if logp_old is None else torch.where(valid, logp_old.detach().float(), 0.0)

    delta = (ref - cur).clamp(-60.0, 60.0)
    k3 = delta.expm1() - delta
    ratio = (cur - old).clamp(-60.0, 60.0).exp()
    base = baseline.detach().float() if isinstance(baseline, Tensor) else float(baseline)
    control_variate = (ratio - ratio.detach()) * (k3.detach() - base)
    kl_est = torch.where(valid, ratio.detach() * k3 + control_variate, 0.0)
    if reduction == "none":
        return kl_est
    active = torch.ones_like(cur) if mask is None else mask
    return _mean(kl_est, active, token_average=token_average)


def gppo_surrogate_loss(
    logp_cur: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    rewards: Tensor | None,
    mask: Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    kl_coef: float = 0.0,
    norm_mode: str = "group_std",
    *,
    advantages: Tensor | None = None,
    outside_grad_scale: float = 1.0,
    correction: Tensor | None = None,
    k3_full_grad: bool = False,
) -> Tensor:
    """Gradient-Preserving Clipping Policy Optimization (GPPO, arXiv:2508.07629).

    Forward value matches standard asymmetric clipped PPO/GRPO surrogate, while
    outside-bound tokens retain a bounded, non-zero gradient via a stopped-scale
    clipping boundary instead of hard-zeroing gradients.
    """
    if not 0.0 <= eps_low < 1.0 or eps_high < 0.0 or not math.isfinite(eps_high):
        raise ValueError("Require eps_low in [0, 1) and finite nonnegative eps_high")
    if (
        isinstance(outside_grad_scale, bool)
        or not math.isfinite(outside_grad_scale)
        or outside_grad_scale <= 0.0
        or outside_grad_scale > 1.0
    ):
        raise ValueError("outside_grad_scale must lie in (0, 1]")
    if logp_cur.shape != logp_old.shape or logp_cur.shape != logp_ref.shape or logp_cur.shape != mask.shape:
        raise ValueError("logp_cur, logp_old, logp_ref, and mask must have identical shapes")

    valid = mask.bool()
    cur = torch.where(valid, logp_cur.float(), 0.0)
    old = torch.where(valid, logp_old.detach().float(), 0.0)
    ref = torch.where(valid, logp_ref.detach().float(), 0.0)

    if advantages is not None:
        adv = advantages.detach().float()
        if adv.ndim == cur.ndim - 1 and adv.shape == cur.shape[:-1]:
            adv = adv.unsqueeze(-1)
        elif adv.shape != cur.shape:
            raise ValueError("advantages must match logp_cur or its leading shape")
    else:
        if rewards is None:
            raise ValueError("Provide either rewards or explicit advantages")
        if rewards.shape != cur.shape[:-1]:
            raise ValueError("rewards must match leading dimensions of logp_cur")
        adv = group_advantages(rewards, norm_mode, mask=mask).unsqueeze(-1)

    log_ratio = (cur - old).clamp(-60.0, 60.0)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    # Forward equals clipped_ratio; backward wrt cur equals outside_grad_scale * clipped_ratio.
    soft_clipped = clipped_ratio.detach() * (1.0 + outside_grad_scale * (log_ratio - log_ratio.detach()))
    use_boundary = ((ratio > 1 + eps_high) & (adv > 0)) | ((ratio < 1 - eps_low) & (adv < 0))
    surrogate = torch.where(use_boundary, soft_clipped, ratio) * torch.where(valid, adv, 0.0)
    return _finish_surrogate(surrogate, cur, ref, mask, kl_coef, correction, True, old=old, k3_full_grad=k3_full_grad)


def score_centering_logits(trainer_logits: Tensor, sampler_logits: Tensor) -> Tensor:
    """Train-inference mismatch logit centering STE: z_p + sg(z_q - z_p)."""
    if trainer_logits.shape != sampler_logits.shape:
        raise ValueError("trainer_logits and sampler_logits must have identical shapes")
    if not trainer_logits.is_floating_point() or not sampler_logits.is_floating_point():
        raise TypeError("trainer_logits and sampler_logits must be floating-point tensors")
    return trainer_logits + (sampler_logits.detach().to(trainer_logits.dtype) - trainer_logits).detach()


class ScoreCenteringSTE:
    """Straight-through score-centering helper for rollout/trainer logit mismatch."""

    def __call__(self, trainer_logits: Tensor, sampler_logits: Tensor) -> Tensor:
        return score_centering_logits(trainer_logits, sampler_logits)

    forward = __call__

    @staticmethod
    def log_probs(
        trainer_logits: Tensor,
        sampler_logits: Tensor,
        action_ids: Tensor | None = None,
    ) -> Tensor:
        """Compute centered log-probabilities (or gathered action log-probabilities)."""
        centered = score_centering_logits(trainer_logits, sampler_logits)
        log_p = F.log_softmax(centered.float(), dim=-1)
        if action_ids is None:
            return log_p
        if action_ids.shape != centered.shape[:-1]:
            raise ValueError("action_ids must match centered logits leading shape")
        return log_p.gather(-1, action_ids.long().unsqueeze(-1)).squeeze(-1)


def cppo_non_uniform_mask(
    logp_cur: Tensor,
    logp_old: Tensor,
    mask: Tensor | None = None,
    *,
    base_eps: float = 0.2,
    position_decay: float = 0.5,
    prefix_budget: float = 2.0,
    soft_weight: bool = False,
) -> Tensor:
    """CPPO token-position and cumulative-prefix-drift trust-region mask (arXiv:2606.10968)."""
    if logp_cur.shape != logp_old.shape or logp_cur.ndim < 1 or logp_cur.shape[-1] == 0:
        raise ValueError("logp_cur and logp_old must have identical nonempty shapes")
    if mask is not None and mask.shape != logp_cur.shape:
        raise ValueError("mask must match logp_cur shape")
    if isinstance(base_eps, bool) or not math.isfinite(base_eps) or base_eps <= 0.0:
        raise ValueError("base_eps must be finite and positive")
    if isinstance(position_decay, bool) or not math.isfinite(position_decay) or not 0.0 <= position_decay < 1.0:
        raise ValueError("position_decay must lie in [0, 1)")
    if isinstance(prefix_budget, bool) or not math.isfinite(prefix_budget) or prefix_budget <= 0.0:
        raise ValueError("prefix_budget must be finite and positive")

    valid = torch.ones_like(logp_cur, dtype=torch.bool) if mask is None else mask.bool()
    drift = torch.where(valid, (logp_cur.detach().float() - logp_old.detach().float()).abs(), 0.0)
    length = valid.sum(-1, keepdim=True)
    ordinal = valid.long().cumsum(-1) - 1
    pos_norm = torch.where(length > 1, ordinal / (length - 1).clamp_min(1), 1.0)
    # Earlier tokens get tighter thresholds (1 - position_decay) * base_eps -> base_eps at tail.
    eps_t = base_eps * (1.0 - position_decay * (1.0 - pos_norm))
    cum_drift = drift.cumsum(dim=-1)
    within_token = drift <= eps_t
    within_prefix = cum_drift <= prefix_budget
    if soft_weight:
        token_w = torch.exp(-(drift / eps_t.clamp_min(1e-8)).square())
        prefix_w = (1.0 - (cum_drift - drift) / prefix_budget).clamp(0.0, 1.0)
        return torch.where(valid, token_w * prefix_w, torch.zeros_like(drift))
    return (valid & within_token & within_prefix).to(torch.float32)


def optimal_token_baseline(
    rewards: Tensor,
    mask: Tensor,
    *,
    logits: Tensor | None = None,
    action_ids: Tensor | None = None,
    logp: Tensor | None = None,
    grad_norm_sq: Tensor | None = None,
    per_token: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Minimum-variance critic-free token baseline weighted by squared policy gradient norm proxy."""
    if mask.ndim < 2 or min(mask.shape) == 0:
        raise ValueError("mask must have shape (..., group, token) with nonempty dims")
    if rewards.shape != mask.shape[:-1]:
        raise ValueError("rewards must have shape mask.shape[:-1]")
    if not torch.isfinite(rewards[mask.bool().any(-1)]).all():
        raise ValueError("valid rewards must be finite")
    if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")

    valid = mask.bool()
    seq_valid = valid.any(-1, keepdim=True)
    r = torch.where(seq_valid, rewards.detach().float().unsqueeze(-1), 0.0)

    if grad_norm_sq is not None:
        if grad_norm_sq.shape != mask.shape:
            raise ValueError("grad_norm_sq must match mask shape")
        w = grad_norm_sq.detach().float().clamp_min(0.0)
    elif logits is not None:
        if logits.shape[:-1] != mask.shape or action_ids is None or action_ids.shape != mask.shape:
            raise ValueError("logits [..., V] and action_ids [...] must match mask shape")
        probs = F.softmax(logits.detach().float(), dim=-1)
        p_a = probs.gather(-1, action_ids.masked_fill(~valid, 0).long().unsqueeze(-1)).squeeze(-1)
        # Exact squared L2 norm of d/dz log pi(a): (1 - p_a)^2 + sum_{v != a} p_v^2
        w = (1.0 - 2.0 * p_a + probs.square().sum(dim=-1)).clamp_min(0.0)
    elif logp is not None:
        if logp.shape != mask.shape:
            raise ValueError("logp must match mask shape")
        p_a = logp.detach().float().clamp(max=0.0).exp()
        w = (1.0 - p_a).square()
    else:
        w = torch.ones_like(mask, dtype=torch.float32)

    w = torch.where(valid, w, torch.zeros_like(w))
    observed = valid if per_token else seq_valid
    fallback = torch.where(observed, r, 0.0).sum(-2, keepdim=True) / observed.sum(-2, keepdim=True).clamp_min(1)
    if per_token:
        w_sum = w.sum(dim=-2, keepdim=True)
        num = (w * r).sum(dim=-2, keepdim=True)
        return torch.where(w_sum > eps, num / w_sum.clamp_min(eps), fallback)
    seq_w = w.sum(dim=-1, keepdim=True)
    w_sum = seq_w.sum(dim=-2, keepdim=True)
    num = (seq_w * r).sum(dim=-2, keepdim=True)
    return torch.where(w_sum > eps, num / w_sum.clamp_min(eps), fallback)


class OptimalTokenBaseline:
    """Critic-free minimum-variance token-level baseline weighted by policy gradient norm proxy."""

    def __init__(self, *, per_token: bool = True, eps: float = 1e-8) -> None:
        if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")
        self.per_token = bool(per_token)
        self.eps = float(eps)

    def compute_baseline(self, rewards: Tensor, mask: Tensor, **kwargs: Any) -> Tensor:
        return optimal_token_baseline(rewards, mask, per_token=self.per_token, eps=self.eps, **kwargs)

    def advantages(self, rewards: Tensor, mask: Tensor, **kwargs: Any) -> Tensor:
        baseline = self.compute_baseline(rewards, mask, **kwargs)
        r = rewards.detach().float().unsqueeze(-1)
        return torch.where(mask.bool(), r - baseline, 0.0)


def delta_belief_intrinsic_reward(
    target_log_probs: Tensor,
    *,
    initial_log_probs: Tensor | None = None,
    mask: Tensor | None = None,
    outcome_rewards: Tensor | None = None,
    intrinsic_coef: float = 1.0,
    clip_negative: bool = True,
    step_penalty: float = 0.0,
) -> Tensor:
    """DeltaBelief-RL dense intrinsic reward: log p(target|h_t) - log p(target|h_{t-1})."""
    if target_log_probs.ndim < 1 or target_log_probs.shape[-1] == 0:
        raise ValueError("target_log_probs must have nonempty step dimension")
    if mask is not None and mask.shape != target_log_probs.shape:
        raise ValueError("mask must match target_log_probs shape")
    if isinstance(intrinsic_coef, bool) or not math.isfinite(intrinsic_coef) or intrinsic_coef < 0.0:
        raise ValueError("intrinsic_coef must be finite and nonnegative")
    if isinstance(step_penalty, bool) or not math.isfinite(step_penalty):
        raise ValueError("step_penalty must be finite")

    logp = target_log_probs.detach().float()
    valid = torch.ones_like(logp, dtype=torch.bool) if mask is None else mask.bool()
    logp = torch.where(valid, logp, 0.0)
    if not torch.isfinite(logp).all():
        raise ValueError("valid target_log_probs must be finite")
    if initial_log_probs is not None and initial_log_probs.shape != logp.shape[:-1]:
        raise ValueError("initial_log_probs must match leading shape target_log_probs.shape[:-1]")
    positions = torch.arange(logp.shape[-1], device=logp.device)
    last = torch.where(valid, positions, -1).cummax(-1).values
    prior = F.pad(last[..., :-1], (1, 0), value=-1)
    initial = logp if initial_log_probs is None else initial_log_probs.detach().float().unsqueeze(-1)
    prev = torch.where(prior >= 0, logp.gather(-1, prior.clamp_min(0)), initial)
    delta = logp - prev
    if clip_negative:
        delta = delta.clamp_min(0.0)
    dense = intrinsic_coef * delta - float(step_penalty)
    dense = torch.where(valid, dense, torch.zeros_like(dense))

    if outcome_rewards is not None:
        out_r = outcome_rewards.detach().float()
        if out_r.shape == logp.shape:
            dense = dense + torch.where(valid, out_r, torch.zeros_like(out_r))
        elif out_r.shape == logp.shape[:-1]:
            # Add outcome reward on the last valid step per sequence.
            idx = valid.long().cumsum(dim=-1)
            last_mask = valid & (idx == idx.amax(dim=-1, keepdim=True))
            dense = dense + torch.where(last_mask, out_r.unsqueeze(-1), torch.zeros_like(dense))
        else:
            raise ValueError("outcome_rewards must match target_log_probs or its leading shape")
    return dense


class DeltaBeliefRL:
    """Intrinsic credit assignment helper using DeltaBelief step rewards."""

    def __init__(
        self,
        *,
        intrinsic_coef: float = 1.0,
        clip_negative: bool = True,
        step_penalty: float = 0.0,
    ) -> None:
        self.intrinsic_coef = float(intrinsic_coef)
        self.clip_negative = bool(clip_negative)
        self.step_penalty = float(step_penalty)

    def rewards(
        self,
        target_log_probs: Tensor,
        *,
        initial_log_probs: Tensor | None = None,
        mask: Tensor | None = None,
        outcome_rewards: Tensor | None = None,
    ) -> Tensor:
        return delta_belief_intrinsic_reward(
            target_log_probs,
            initial_log_probs=initial_log_probs,
            mask=mask,
            outcome_rewards=outcome_rewards,
            intrinsic_coef=self.intrinsic_coef,
            clip_negative=self.clip_negative,
            step_penalty=self.step_penalty,
        )


@dataclass
class SamplerReplayRecord:
    """Recorded sampler tensors for RLVR trainer-sampler replay (arXiv:2611.41862)."""

    hidden_states: Tensor
    sampler_logits: Tensor
    action_ids: Tensor
    mask: Tensor
    routing_masks: Tensor | None = None
    sampler_logp: Tensor | None = None


def sampler_replay_surrogate_loss(
    trainer_logits: Tensor,
    record: SamplerReplayRecord,
    advantages: Tensor,
    *,
    trainer_hidden_states: Tensor | None = None,
    trainer_routing_masks: Tensor | None = None,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    hidden_align_coef: float = 0.1,
    routing_align_coef: float = 0.05,
    use_score_centering: bool = False,
) -> Tensor:
    """RLVR Sampler Replay surrogate aligning trainer gradients with sampler tensors (arXiv:2611.41862)."""
    if trainer_logits.shape != record.sampler_logits.shape or trainer_logits.ndim < 2:
        raise ValueError("trainer_logits must match record.sampler_logits shape [..., T, V]")
    if record.action_ids.shape != trainer_logits.shape[:-1] or record.mask.shape != trainer_logits.shape[:-1]:
        raise ValueError("record.action_ids and record.mask must match leading [..., T] shape")
    if clip_eps < 0 or kl_coef < 0 or hidden_align_coef < 0 or routing_align_coef < 0:
        raise ValueError("clip_eps, kl_coef, hidden_align_coef, and routing_align_coef must be nonnegative")

    valid = record.mask.bool()
    logits_for_policy = (
        score_centering_logits(trainer_logits, record.sampler_logits) if use_score_centering else trainer_logits
    )
    cur_all_logp = F.log_softmax(logits_for_policy.float(), dim=-1)
    cur_logp = cur_all_logp.gather(-1, record.action_ids.long().unsqueeze(-1)).squeeze(-1)

    if record.sampler_logp is not None:
        if record.sampler_logp.shape != cur_logp.shape:
            raise ValueError("record.sampler_logp must match [..., T] shape")
        old_logp = record.sampler_logp.detach().float()
    else:
        samp_all_logp = F.log_softmax(record.sampler_logits.detach().float(), dim=-1)
        old_logp = samp_all_logp.gather(-1, record.action_ids.long().unsqueeze(-1)).squeeze(-1)

    adv = advantages.detach().float()
    if adv.ndim == cur_logp.ndim - 1 and adv.shape == cur_logp.shape[:-1]:
        adv = adv.unsqueeze(-1)
    elif adv.shape != cur_logp.shape:
        raise ValueError("advantages must match [..., T] or leading shape")

    cur_masked = torch.where(valid, cur_logp, torch.zeros_like(cur_logp))
    old_masked = torch.where(valid, old_logp, torch.zeros_like(old_logp))
    ratio = (cur_masked - old_masked).clamp(-60.0, 60.0).exp()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv)

    total = -_mean(surrogate, record.mask, token_average=True)
    if kl_coef > 0.0:
        delta = (old_masked - cur_masked).clamp(-60.0, 60.0)
        kl = delta.expm1() - delta
        total = total + kl_coef * _mean(kl, record.mask, token_average=True)

    if trainer_hidden_states is not None and hidden_align_coef > 0.0:
        if trainer_hidden_states.shape != record.hidden_states.shape:
            raise ValueError("trainer_hidden_states must match record.hidden_states shape")
        h_diff = (trainer_hidden_states.float() - record.hidden_states.detach().float()).square().mean(dim=-1)
        total = total + hidden_align_coef * _mean(h_diff, record.mask, token_average=True)

    if trainer_routing_masks is not None and record.routing_masks is not None and routing_align_coef > 0.0:
        if trainer_routing_masks.shape != record.routing_masks.shape:
            raise ValueError("trainer_routing_masks must match record.routing_masks shape")
        if trainer_routing_masks.shape[: record.mask.ndim] != record.mask.shape:
            raise ValueError("routing_masks leading dims must match record.mask")
        r_diff = (trainer_routing_masks.float() - record.routing_masks.detach().float()).square()
        while r_diff.ndim > record.mask.ndim:
            r_diff = r_diff.mean(dim=-1)
        total = total + routing_align_coef * _mean(r_diff, record.mask, token_average=True)

    return total


def estimate_sampler_replay_overhead(
    batch_tokens: int | None = None,
    d_model: int | None = None,
    vocab_size: int | None = None,
    n_layers: int = 1,
    n_experts: int = 0,
    top_k: int = 0,
    *,
    hidden_bytes: int = 2,
    logit_bytes: int = 2,
    route_bytes: int = 1,
    include_logits: bool = True,
    bandwidth_gb_s: float = 400.0,
    record: SamplerReplayRecord | None = None,
) -> dict[str, Any]:
    """Quantify exact per-step memory & bandwidth overhead of RLVR Sampler Replay (#16398 critique)."""
    if record is not None:
        batch_tokens = int(record.action_ids.numel())
        d_model = int(record.hidden_states.shape[-1])
        vocab_size = int(record.sampler_logits.shape[-1])
        hidden_bytes = int(record.hidden_states.element_size())
        logit_bytes = int(record.sampler_logits.element_size())
        if record.routing_masks is not None:
            route_bytes = int(record.routing_masks.element_size())
            tail = record.routing_masks.shape[record.action_ids.ndim :]
            if len(tail) >= 2:
                n_layers = int(tail[0])
                n_experts = int(math.prod(tail[1:]))
            elif len(tail) == 1:
                n_experts = int(tail[0])

    if batch_tokens is None or d_model is None or vocab_size is None:
        raise ValueError("Provide (batch_tokens, d_model, vocab_size) or a SamplerReplayRecord")
    if batch_tokens < 1 or d_model < 1 or vocab_size < 1 or n_layers < 1:
        raise ValueError("batch_tokens, d_model, vocab_size, and n_layers must be positive")
    if n_experts < 0 or top_k < 0 or hidden_bytes < 1 or logit_bytes < 1 or route_bytes < 1:
        raise ValueError("Invalid expert or byte-width parameters")
    if isinstance(bandwidth_gb_s, bool) or not math.isfinite(bandwidth_gb_s) or bandwidth_gb_s <= 0.0:
        raise ValueError("bandwidth_gb_s must be finite and positive")

    hidden_state_bytes = int(batch_tokens) * int(n_layers) * int(d_model) * int(hidden_bytes)
    logits_bytes = (
        int(batch_tokens) * int(vocab_size) * int(logit_bytes)
        if include_logits
        else int(batch_tokens) * int(logit_bytes)
    )
    route_width = max(int(n_experts), int(top_k))
    routing_mask_bytes = int(batch_tokens) * int(n_layers) * route_width * int(route_bytes) if route_width > 0 else 0
    action_id_bytes = int(batch_tokens) * 8

    mask_bytes = sampler_logp_bytes = 0
    if record is not None:
        hidden_state_bytes = record.hidden_states.nbytes
        logits_bytes = record.sampler_logits.nbytes
        routing_mask_bytes = 0 if record.routing_masks is None else record.routing_masks.nbytes
        action_id_bytes = record.action_ids.nbytes
        mask_bytes = record.mask.nbytes
        sampler_logp_bytes = 0 if record.sampler_logp is None else record.sampler_logp.nbytes
    total_replay_bytes = (
        hidden_state_bytes + logits_bytes + routing_mask_bytes + action_id_bytes + mask_bytes + sampler_logp_bytes
    )
    logp_only_baseline_bytes = action_id_bytes + (sampler_logp_bytes or int(batch_tokens) * int(logit_bytes))
    transfer_ms = (total_replay_bytes / (float(bandwidth_gb_s) * 1e9)) * 1e3

    return {
        "batch_tokens": int(batch_tokens),
        "d_model": int(d_model),
        "vocab_size": int(vocab_size),
        "n_layers": int(n_layers),
        "hidden_state_bytes": hidden_state_bytes,
        "logits_bytes": logits_bytes,
        "routing_mask_bytes": routing_mask_bytes,
        "action_id_bytes": action_id_bytes,
        "mask_bytes": mask_bytes,
        "sampler_logp_bytes": sampler_logp_bytes,
        "total_replay_bytes": total_replay_bytes,
        "bytes_per_token": float(total_replay_bytes / batch_tokens),
        "memory_gb": float(total_replay_bytes / (1024**3)),
        "memory_decimal_gb": float(total_replay_bytes / 1e9),
        "transfer_ms_per_step": float(transfer_ms),
        "bandwidth_gb_s": float(bandwidth_gb_s),
        "logits_share_of_overhead": float(logits_bytes / max(1, total_replay_bytes)),
        "logp_only_baseline_bytes": logp_only_baseline_bytes,
        "overhead_vs_logp_only_ratio": float(total_replay_bytes / max(1, logp_only_baseline_bytes)),
    }
