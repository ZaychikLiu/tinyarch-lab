"""Opt-in RL objectives and rollout primitives.

Token tensors use the final axis for response positions. Masks mark sampled
actions, including when a trajectory contains padding or environment context.
Rollout probabilities, rewards and baselines are fixed targets for the actor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _masked_mean(values: Tensor, mask: Tensor, dim: int | None = None) -> Tensor:
    return values.masked_fill(~mask, 0).sum(dim) / mask.sum(dim).clamp_min(1)


def _scores(logp: Tensor, old: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if logp.shape != old.shape or logp.shape != mask.shape:
        raise ValueError("log-probabilities and action mask must have matching shapes")
    mask = mask.bool()
    dtype = torch.promote_types(logp.dtype, torch.float32)
    return logp.to(dtype).masked_fill(~mask, 0), old.detach().to(dtype).masked_fill(~mask, 0), mask


def _token_advantage(advantage: Tensor, logp: Tensor) -> Tensor:
    if advantage.shape == logp.shape[:-1]:
        advantage = advantage.unsqueeze(-1)
    if advantage.shape not in (logp.shape, (*logp.shape[:-1], 1)):
        raise ValueError("advantage must be provided per response or per action")
    return advantage.detach().to(logp).expand_as(logp)


class FlowRL(nn.Module):
    """Prompt flow head and trajectory balance, arXiv:2509.15207 Eqs. 6–7.

    Current/reference/old log-probabilities and action masks are [B, G, T].
    Prompt states may be pooled [B, H] or accompanied by a [B, P] prompt mask.
    """

    def __init__(self, hidden_size: int, beta: float = 15.0, clip_eps: float = 0.2):
        super().__init__()
        if beta < 0 or not 0 <= clip_eps < 1:
            raise ValueError("beta must be nonnegative and clip_eps in [0, 1)")
        self.beta = beta
        self.clip_eps = clip_eps
        self.partition = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def log_z(self, prompt_hidden: Tensor, prompt_mask: Tensor | None = None) -> Tensor:
        if prompt_hidden.ndim == 3:
            if prompt_mask is None or prompt_mask.shape != prompt_hidden.shape[:2]:
                raise ValueError("unpooled prompt states require a matching prompt mask")
            prompt_hidden = _masked_mean(prompt_hidden, prompt_mask.bool().unsqueeze(-1), dim=1)
        elif prompt_hidden.ndim != 2 or prompt_mask is not None:
            raise ValueError("expected [B, H] pooled or [B, P, H] unpooled prompt states")
        return self.partition(prompt_hidden).squeeze(-1)

    def forward(
        self,
        prompt_hidden: Tensor,
        logp_cur: Tensor,
        logp_old: Tensor,
        logp_ref: Tensor,
        rewards: Tensor,
        mask: Tensor,
        prompt_mask: Tensor | None = None,
    ) -> Tensor:
        if logp_cur.ndim != 3 or rewards.shape != logp_cur.shape[:-1]:
            raise ValueError("expected [B, G, T] log-probabilities and [B, G] rewards")
        if logp_ref.shape != logp_cur.shape or prompt_hidden.shape[0] != logp_cur.shape[0]:
            raise ValueError("reference scores and prompt states must match the rollout batch")
        current, old, mask = _scores(logp_cur, logp_old, mask)
        valid = mask.any(-1)
        rewards = rewards.detach().to(current).masked_fill(~valid, 0)
        centered = rewards - _masked_mean(rewards, valid, -1).unsqueeze(-1)
        std = _masked_mean(centered.square(), valid, -1).sqrt()
        normalized = centered / std.clamp_min(1e-8).unsqueeze(-1)
        log_weight = (current.detach() - old).sum(-1)
        weight = log_weight.clamp(math.log1p(-self.clip_eps), math.log1p(self.clip_eps)).exp()
        reference = logp_ref.detach().to(current).masked_fill(~mask, 0)
        residual = (
            self.log_z(prompt_hidden, prompt_mask).unsqueeze(-1)
            + _masked_mean(current - reference, mask, -1)
            - self.beta * normalized
        )
        return _masked_mean(weight * residual.square(), valid)


def _verifier_success(outcomes: Tensor) -> Tensor:
    if not ((outcomes == -1) | (outcomes == 0) | (outcomes == 1)).all():
        raise ValueError("expected binary verifier outcomes encoded as {0, 1} or {-1, 1}")
    return outcomes == 1


def _signed_reinforce(
    logp_cur: Tensor, logp_old: Tensor, success: Tensor, mask: Tensor, positive: float, negative: float, clip_eps: float
) -> Tensor:
    if success.shape != logp_cur.shape[:-1] or not 0 <= clip_eps < 1:
        raise ValueError("expected one binary verifier result per response and clip_eps in [0, 1)")
    current, old, mask = _scores(logp_cur, logp_old, mask)
    success = _verifier_success(success).unsqueeze(-1)
    selected = mask & ((success & (positive > 0)) | (~success & (negative > 0)))
    # The inactive branch must also stay finite for backward, especially for PSR.
    log_ratio = current - old
    positive_loss = -positive * log_ratio.clamp_max(math.log1p(clip_eps)).exp()
    negative_log_ratio = log_ratio.masked_fill(~(selected & ~success), 0)
    negative_loss = negative * negative_log_ratio.clamp_min(math.log1p(-clip_eps)).exp()
    per_response = _masked_mean(torch.where(success, positive_loss, negative_loss), selected, -1)
    return _masked_mean(per_response, selected.any(-1))


def NSR(logp_cur: Tensor, logp_old: Tensor, success: Tensor, mask: Tensor, clip_eps: float = 0.2) -> Tensor:
    """Negative verifier samples with fixed advantage -1 and lower PPO clip."""
    return _signed_reinforce(logp_cur, logp_old, success, mask, 0.0, 1.0, clip_eps)


def PSR(logp_cur: Tensor, logp_old: Tensor, success: Tensor, mask: Tensor, clip_eps: float = 0.2) -> Tensor:
    """Positive verifier samples with fixed advantage +1 and upper PPO clip."""
    return _signed_reinforce(logp_cur, logp_old, success, mask, 1.0, 0.0, clip_eps)


def W_REINFORCE(
    logp_cur: Tensor,
    logp_old: Tensor,
    success: Tensor,
    mask: Tensor,
    lambda_positive: float = 0.1,
    clip_eps: float = 0.2,
) -> Tensor:
    """Signed verifier training with positive magnitude lambda and negative magnitude one."""
    if lambda_positive < 0:
        raise ValueError("lambda_positive must be nonnegative")
    return _signed_reinforce(logp_cur, logp_old, success, mask, lambda_positive, 1.0, clip_eps)


@dataclass
class REPO_Controller:
    """Entropy feedback for REPO-D, REPO-R and ADAPO (arXiv:2603.11682 §5)."""

    mode: Literal["REPO-D", "REPO-R", "ADAPO"] = "REPO-R"
    zeta: float = 1e-3
    eps_high: float = 0.28
    initial_entropy: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("REPO-D", "REPO-R", "ADAPO"):
            raise ValueError("mode must be REPO-D, REPO-R or ADAPO")
        if not math.isfinite(self.zeta) or not 0.2 <= self.eps_high <= 0.32:
            raise ValueError("expected a finite zeta and eps_high in [0.2, 0.32]")

    def update(self, entropy: float) -> None:
        if not math.isfinite(entropy):
            raise ValueError("entropy must be finite")
        if self.initial_entropy is None:
            self.initial_entropy = entropy
            return
        if entropy == self.initial_entropy:
            return
        below = entropy < self.initial_entropy
        if self.mode == "ADAPO":
            self.eps_high = min(0.32, max(0.2, self.eps_high * (1.05 if below else 0.95)))
            return
        lower, upper = (1e-3, 10.0) if self.mode == "REPO-D" else (1e-4, 0.05)
        growing = below == (self.zeta >= 0)
        scale = self.zeta * (2.0 if growing else 0.5)
        if abs(scale) < lower:
            scale = -scale
        self.zeta = math.copysign(min(upper, max(lower, abs(scale))), scale)

    @torch.no_grad()
    def adjust(self, advantage: Tensor, logp: Tensor, *, entropy_drift: Tensor | None = None) -> Tensor:
        advantage = _token_advantage(advantage, logp)
        if self.mode == "ADAPO":
            return advantage
        if self.mode == "REPO-D":
            if entropy_drift is None:
                raise ValueError("REPO-D needs a first-order entropy drift estimate")
            beta = -self.zeta * _token_advantage(entropy_drift, logp)
        else:
            beta = self.zeta * advantage.abs()
        return advantage - beta * logp


@torch.no_grad()
def compute_token_entropy_covariance(advantage: Tensor, logp: Tensor, mask: Tensor) -> Tensor:
    """Token contributions to the masked population covariance, Eq. 10 in arXiv:2505.22617."""
    if mask.shape != logp.shape:
        raise ValueError("action mask and scores must have matching shapes")
    mask = mask.bool()
    logp = logp.to(torch.promote_types(torch.float32, logp.dtype))
    advantage = _token_advantage(advantage, logp)
    centered_a = (advantage - _masked_mean(advantage, mask)).masked_fill(~mask, 0)
    centered_logp = (logp - _masked_mean(logp, mask)).masked_fill(~mask, 0)
    return centered_a * centered_logp


def _binary_kl(logp_cur: Tensor, logp_old: Tensor) -> Tensor:
    """KL(Bernoulli(old) || Bernoulli(current)), evaluated from log probabilities."""
    old = logp_old.exp()
    old_tail = -logp_old.expm1()
    tiny = torch.finfo(logp_cur.dtype).tiny
    head = old * (logp_old.clamp_min(math.log(tiny)) - logp_cur.clamp_min(math.log(tiny)))
    tail = old_tail * (old_tail.clamp_min(tiny).log() - (-logp_cur.expm1()).clamp_min(tiny).log())
    return (head + tail).clamp_min(0)


def KL_Cov_Loss(
    logp_cur: Tensor,
    logp_old: Tensor,
    advantage: Tensor,
    mask: Tensor,
    *,
    fraction: float = 0.002,
    beta: float = 1.0,
    token_kl: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Add rollout-to-learner KL only on the top-covariance actions.

    Pass categorical token KL when full distributions are available. The default
    uses the sampled action versus its complement. Drift is the negative
    covariance, with selected and remaining contributions on the original scale.
    """
    if not 0 <= fraction <= 1 or beta < 0:
        raise ValueError("expected fraction in [0, 1] and nonnegative beta")
    current, old, mask = _scores(logp_cur, logp_old, mask)
    advantage = _token_advantage(advantage, current).masked_fill(~mask, 0)
    covariance = compute_token_entropy_covariance(advantage, current, mask)
    valid_indices = mask.flatten().nonzero(as_tuple=True)[0]
    count = math.floor(fraction * valid_indices.numel())
    order = covariance.flatten()[valid_indices].argsort(descending=True, stable=True)
    targeted = torch.zeros_like(mask).flatten()
    targeted[valid_indices[order[:count]]] = True
    targeted = targeted.reshape_as(mask)
    if token_kl is not None and token_kl.shape != mask.shape:
        raise ValueError("token_kl must have action shape")
    penalty = _binary_kl(current, old) if token_kl is None else token_kl.to(current)
    loss = _masked_mean(-(current - old).exp() * advantage + beta * penalty.masked_fill(~targeted, 0), mask)
    denominator = mask.sum().clamp_min(1)
    selected_drift = -covariance.masked_fill(~targeted, 0).sum() / denominator
    remaining_drift = -covariance.masked_fill(targeted, 0).sum() / denominator
    return loss, {
        "selected": targeted,
        "covariance": covariance,
        "entropy_drift": selected_drift + remaining_drift,
        "selected_drift": selected_drift,
        "remaining_drift": remaining_drift,
    }


class ReinforceAda:
    """Sequential binary-outcome allocation and discounted Beta pass-rate estimates."""

    def __init__(
        self,
        positive_quota: int,
        negative_quota: int,
        max_samples: int,
        *,
        discount: float = 0.9,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        if min(positive_quota, negative_quota, max_samples) < 1:
            raise ValueError("quotas and sample budget must be positive")
        if not 0 <= discount <= 1 or min(alpha, beta) <= 0:
            raise ValueError("invalid discount or Beta prior")
        self.positive_quota = positive_quota
        self.negative_quota = negative_quota
        self.max_samples = max_samples
        self.discount = discount
        self.alpha = alpha
        self.beta = beta
        self.counts: dict[Hashable, tuple[float, float]] = {}

    def estimate(self, prompt: Hashable) -> float:
        wins, losses = self.counts.get(prompt, (0.0, 0.0))
        return (wins + self.alpha) / (wins + losses + self.alpha + self.beta)

    def update(self, prompt: Hashable, outcomes: Sequence[int]) -> None:
        if not all(outcome in (0, 1) for outcome in outcomes):
            raise ValueError("expected binary verifier outcomes")
        wins, losses = self.counts.get(prompt, (0.0, 0.0))
        self.counts[prompt] = (
            self.discount * wins + sum(outcomes),
            self.discount * losses + len(outcomes) - sum(outcomes),
        )

    def collect(
        self,
        prompt: Hashable,
        sample: Callable[[Hashable], tuple[object, int]],
    ) -> tuple[list[tuple[object, int]], float]:
        """Sample until both quotas or the budget are met. Return the pre-update estimate."""
        observations = []
        positive = 0
        p_hat = self.estimate(prompt)
        for _ in range(self.max_samples):
            payload, reward = sample(prompt)
            if reward not in (0, 1):
                raise ValueError("expected a binary verifier outcome")
            observations.append((payload, reward))
            positive += reward
            if positive >= self.positive_quota and len(observations) - positive >= self.negative_quota:
                break
        self.update(prompt, [reward for _, reward in observations])
        return observations, p_hat

    @staticmethod
    @torch.no_grad()
    def advantage(rewards: Tensor, p_hat: Tensor | float, utility_derivative: Callable[[Tensor], Tensor]) -> Tensor:
        dtype = torch.promote_types(rewards.dtype, torch.float32)
        estimate = torch.as_tensor(p_hat, device=rewards.device, dtype=dtype)
        if estimate.shape == rewards.shape[:-1] and estimate.ndim:
            estimate = estimate.unsqueeze(-1)
        if not ((estimate >= 0) & (estimate <= 1)).all():
            raise ValueError("pass-rate estimates must lie in [0, 1]")
        return utility_derivative(estimate) * (rewards - estimate)


@dataclass
class BroRL_Tracker:
    """Running coverage and admission metrics for large per-prompt rollout groups."""

    attempted_groups: int = 0
    mixed_groups: int = 0
    attempted_rollouts: int = 0
    successful_rollouts: int = 0

    @torch.no_grad()
    def update(self, success: Tensor, valid: Tensor | None = None) -> Tensor:
        """Record [B, G] binary verifier results and return the mixed-outcome group mask."""
        if success.ndim != 2:
            raise ValueError("expected a [B, G] binary verifier tensor")
        valid = torch.ones_like(success, dtype=torch.bool) if valid is None else valid.bool()
        if valid.shape != success.shape:
            raise ValueError("valid rollout mask must match verifier results")
        success = _verifier_success(success)
        wins, losses = valid & success, valid & ~success
        mixed = wins.any(-1) & losses.any(-1)
        self.attempted_groups += int(valid.any(-1).sum())
        self.mixed_groups += int(mixed.sum())
        self.attempted_rollouts += int(valid.sum())
        self.successful_rollouts += int(wins.sum())
        return mixed

    def metrics(self) -> dict[str, float]:
        return {
            "rollouts_per_prompt": self.attempted_rollouts / max(1, self.attempted_groups),
            "mixed_group_fraction": self.mixed_groups / max(1, self.attempted_groups),
            "pass_rate": self.successful_rollouts / max(1, self.attempted_rollouts),
        }


@torch.no_grad()
def cumulative_optimal_token_baseline(
    returns: Tensor,
    score_energy: Tensor,
    mask: Tensor,
    *,
    leave_one_out: bool = False,
) -> Tensor:
    """OTB Eq. 8 for [B, G, T] score energy, with [B, G] or [B, G, T] returns.

    Returns a baseline at each valid action. Leave-one-out excludes the target
    trajectory from the empirical group estimate. With zero energy the fallback
    is the corresponding live trajectories' unweighted mean.
    """
    if score_energy.ndim != 3 or score_energy.shape != mask.shape:
        raise ValueError("expected [B, G, T] score energy and action mask")
    mask = mask.bool()
    dtype = torch.promote_types(torch.float32, score_energy.dtype)
    energy = score_energy.to(dtype).masked_fill(~mask, 0)
    if not torch.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("score energy must be finite and nonnegative on actions")
    returns = _token_advantage(returns, energy).masked_fill(~mask, 0)
    prefix_energy = energy.cumsum(-1).masked_fill(~mask, 0)
    weighted = prefix_energy * returns

    def group_sum(values: Tensor) -> Tensor:
        if not leave_one_out:
            return values.sum(-2, keepdim=True)
        # Summing first and subtracting self can round away every other trajectory.
        zero = torch.zeros_like(values[:, :1])
        before = torch.cat((zero, values[:, :-1].cumsum(1)), dim=1)
        after = torch.cat((values[:, 1:].flip(1).cumsum(1).flip(1), zero), dim=1)
        return before + after

    numerator, denominator = group_sum(weighted), group_sum(prefix_energy)
    fallback_sum, count = group_sum(returns), group_sum(mask)
    fallback = fallback_sum / count.clamp_min(1)
    safe_denominator = torch.where(denominator > 0, denominator, 1.0)
    return torch.where(denominator > 0, numerator / safe_denominator, fallback).masked_fill(~mask, 0)


class AC2_Critic(nn.Module):
    """Partial value head and action-chunk supervision from arXiv:2609.39247.

    The rollout driver supplies per-problem readiness and runs the requested
    horizon. Train the actor on fresh chunk tokens and keep the replay prefix
    in context. The critic regresses the starting state to detached group means.
    """

    def __init__(self, hidden_size: int, chunk_size: int = 10_000, audit_fraction: float = 0.25):
        super().__init__()
        if chunk_size < 1 or not 0 <= audit_fraction <= 1:
            raise ValueError("invalid action chunk size or audit fraction")
        self.head = nn.Linear(hidden_size, 1)
        self.chunk_size = chunk_size
        self.audit_fraction = audit_fraction

    def forward(self, prefix_hidden: Tensor) -> Tensor:
        return self.head(prefix_hidden).squeeze(-1)

    @torch.no_grad()
    def rollout_plan(
        self,
        ready: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return full-rollout and audit flags per problem. Other rollouts use chunk_size."""
        ready = ready.bool()
        audit = ready & (torch.rand(ready.shape, device=ready.device, generator=generator) < self.audit_fraction)
        return ~ready | audit, audit

    def chunk_objective(
        self,
        start_hidden: Tensor,
        end_hidden: Tensor,
        terminal: Tensor,
        rewards: Tensor,
        valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return critic MSE and detached advantages for end states [B, G, H]."""
        if (
            start_hidden.ndim != 2
            or end_hidden.ndim != 3
            or end_hidden.shape[0] != start_hidden.shape[0]
            or end_hidden.shape[:-1] != rewards.shape
            or rewards.shape != terminal.shape
        ):
            raise ValueError("expected [B, H] starts, [B, G, H] ends and [B, G] rewards/flags")
        if valid is not None and valid.shape != rewards.shape:
            raise ValueError("continuation mask must match rewards")
        valid = torch.ones_like(terminal, dtype=torch.bool) if valid is None else valid.bool()
        start = self(start_hidden)
        with torch.no_grad():
            endpoint = torch.where(terminal.bool(), rewards, self(end_hidden))
            target = _masked_mean(endpoint, valid, -1)
            baseline = torch.where(valid.sum(-1) == 1, start.detach(), target)
            advantage = (endpoint - baseline.unsqueeze(-1)).masked_fill(~valid, 0)
        return _masked_mean((start - target).square(), valid.any(-1)), advantage


class VinePPO:
    """VinePPO step values from auxiliary rollouts and PPO on the original trajectory."""

    def __init__(self, continuations: int = 9, gamma: float = 1.0, clip_eps: float = 0.2):
        if continuations < 1 or not 0 <= gamma <= 1 or not 0 <= clip_eps < 1:
            raise ValueError("invalid VinePPO continuation count, discount or clip range")
        self.continuations, self.gamma, self.clip_eps = continuations, gamma, clip_eps

    def values(self, boundaries: Sequence[object], continuation_return: Callable[[object], float]) -> Tensor:
        """Evaluate each nonterminal boundary. The final boundary is terminal."""
        if len(boundaries) < 2:
            raise ValueError("at least a start and a terminal boundary are required")
        with torch.no_grad():
            values = [
                sum(continuation_return(state) for _ in range(self.continuations)) / self.continuations
                for state in boundaries[:-1]
            ]
        return torch.tensor([*values, 0.0])

    def __call__(
        self, logp_cur: Tensor, logp_old: Tensor, mask: Tensor, step_ids: Tensor, step_rewards: Tensor, values: Tensor
    ) -> Tensor:
        """Broadcast boundary TD advantages to the original actions via step_ids."""
        current, old, mask = _scores(logp_cur, logp_old, mask)
        if (
            step_ids.shape != mask.shape
            or step_rewards.shape[:-1] != mask.shape[:-1]
            or values.shape != (*step_rewards.shape[:-1], step_rewards.shape[-1] + 1)
        ):
            raise ValueError("expected per-action step IDs and one value per boundary")
        advantage = (step_rewards + self.gamma * values[..., 1:] - values[..., :-1]).detach()
        advantage = advantage.to(current).gather(-1, step_ids.masked_fill(~mask, 0))
        ratio = (current - old).exp()
        clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
        return -_masked_mean(torch.minimum(ratio * advantage, clipped * advantage), mask)


def _distribution_tv(
    current_probs: Tensor,
    old_probs: Tensor,
    shape: torch.Size,
    *,
    top_k: int | None = None,
    action_ids: Tensor | None = None,
) -> Tensor:
    """Full TV or TV over behavior top-k, sampled action and one residual bin."""
    if current_probs.shape != old_probs.shape or current_probs.shape[:-1] != shape:
        raise ValueError("categorical probabilities must have shape [*actions, vocab]")
    dtype = torch.promote_types(torch.float32, current_probs.dtype)
    difference = current_probs.detach().to(dtype) - old_probs.detach().to(dtype)
    if top_k is None:
        return difference.abs().sum(-1) * 0.5
    if action_ids is None or action_ids.shape != shape or not 1 <= top_k <= difference.shape[-1]:
        raise ValueError("top-k TV requires aligned sampled action IDs and valid k")
    top = old_probs.detach().topk(top_k, dim=-1).indices
    sampled = action_ids.unsqueeze(-1)
    top_differences = difference.gather(-1, top)
    sampled_difference = difference.gather(-1, sampled).squeeze(-1)
    sampled_difference = sampled_difference.masked_fill((top == sampled).any(-1), 0)
    tail_difference = -top_differences.sum(-1) - sampled_difference
    return (top_differences.abs().sum(-1) + sampled_difference.abs() + tail_difference.abs()) * 0.5


def DPPO(
    logp_cur: Tensor,
    logp_behavior: Tensor,
    advantage: Tensor,
    mask: Tensor,
    *,
    delta: float,
    current_probs: Tensor | None = None,
    behavior_probs: Tensor | None = None,
    top_k: int | None = None,
    action_ids: Tensor | None = None,
) -> Tensor:
    """Directional policy optimization with binary, top-k or full TV (Eq. 12)."""
    if delta < 0 or (current_probs is None) != (behavior_probs is None):
        raise ValueError("expected a nonnegative delta and both or neither categorical distribution")
    current, behavior, mask = _scores(logp_cur, logp_behavior, mask)
    advantage = _token_advantage(advantage, current).masked_fill(~mask, 0)
    log_ratio = current - behavior
    if current_probs is None:
        if top_k is not None:
            raise ValueError("top-k TV requires both categorical distributions")
        divergence = (current.detach().exp() - behavior.exp()).abs()
    else:
        if action_ids is not None:
            if action_ids.shape != mask.shape:
                raise ValueError("action IDs must match the action mask")
            action_ids = action_ids.masked_fill(~mask, 0)
        divergence = _distribution_tv(current_probs, behavior_probs, mask.shape, top_k=top_k, action_ids=action_ids)
    keep = (advantage * log_ratio.detach() <= 0) | (divergence <= delta)
    ratio = log_ratio.masked_fill(~(mask & keep), 0).exp()
    return -_masked_mean((ratio * advantage).masked_fill(~keep, 0), mask)


def DRPO(logp_cur: Tensor, logp_behavior: Tensor, advantage: Tensor, mask: Tensor, *, delta: float) -> Tensor:
    """Smooth binary-TV trust-region surrogate, arXiv:2606.09821 Eq. 8."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    current, behavior, mask = _scores(logp_cur, logp_behavior, mask)
    advantage = _token_advantage(advantage, current).masked_fill(~mask, 0)
    # Leave exponent headroom for the advantage, trust-region penalty, and their gradients.
    max_log_ratio = 0.5 * math.log(torch.finfo(logp_cur.dtype).max)
    log_ratio = (current - behavior).clamp_max(max_log_ratio)
    ratio = log_ratio.exp()
    # (pi - mu) * (rho - 1) avoids squaring a large ratio before weighting by mu.
    penalty = advantage.abs() * (current.exp() - behavior.exp()) * log_ratio.expm1() / (2 * delta)
    return -_masked_mean(ratio * advantage - penalty, mask)


def position_tv_cppo(
    logp_cur: Tensor,
    logp_behavior: Tensor,
    advantage: Tensor,
    mask: Tensor,
    *,
    delta: float,
    prefix_delta: float,
    weight_floor: float,
    current_probs: Tensor | None = None,
    behavior_probs: Tensor | None = None,
) -> Tensor:
    """CPPO position-weighted token and prefix TV constraints, arXiv:2606.10968 Eq. 10."""
    if delta < 0 or prefix_delta < 0 or not 0 < weight_floor <= 1:
        raise ValueError("invalid CPPO constraints")
    if (current_probs is None) != (behavior_probs is None):
        raise ValueError("both categorical distributions are required for full TV")
    current, behavior, mask = _scores(logp_cur, logp_behavior, mask)
    advantage = _token_advantage(advantage, current).masked_fill(~mask, 0)
    log_ratio = current - behavior
    if current_probs is None:
        tv = (current.detach().exp() - behavior.exp()).abs()
    else:
        tv = _distribution_tv(current_probs, behavior_probs, mask.shape)
    position = (mask.cumsum(-1) - 1).clamp_min(0)
    span = (mask.sum(-1, keepdim=True) - 1).clamp_min(1)
    weight = (1 - (1 - weight_floor) * position / span).to(tv).masked_fill(~mask, 0)
    weighted_tv = tv.masked_fill(~mask, 0) * weight
    prior_weight = weight.cumsum(-1) - weight
    feasible = (weighted_tv <= delta) & (weighted_tv.cumsum(-1) <= delta + prefix_delta * prior_weight)
    keep = feasible | (advantage * log_ratio.detach() <= 0)
    ratio = log_ratio.masked_fill(~(mask & keep), 0).exp()
    return -_masked_mean((ratio * advantage).masked_fill(~keep, 0), mask)


def RIPO(logp_cur: Tensor, logp_old: Tensor, advantage: Tensor, mask: Tensor, *, delta: float) -> Tensor:
    """Riemannian isometric clipping with eps = sqrt(delta / pi_old)."""
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    current, old, mask = _scores(logp_cur, logp_old, mask)
    advantage = _token_advantage(advantage, current).masked_fill(~mask, 0)
    eps = math.sqrt(delta) * (-0.5 * old).exp() if delta else torch.zeros_like(old)
    log_ratio = current - old
    upper = torch.minimum(log_ratio, eps.log1p())
    lower = torch.maximum(log_ratio, (-eps.clamp_max(1)).log1p())
    return -_masked_mean(torch.where(advantage >= 0, upper, lower).exp() * advantage, mask)


def FlashREINFORCE(
    logp_cur: Tensor, logp_behavior: Tensor, rewards: Tensor, mask: Tensor, *, delta: float = 0.05
) -> tuple[Tensor, Tensor]:
    """One rollout per prompt, batch-centered rewards and whole-trajectory Bernoulli KL gate."""
    if logp_cur.ndim != 2 or rewards.shape != logp_cur.shape[:-1] or delta < 0:
        raise ValueError("expected [B, T] singleton rollouts, [B] rewards and nonnegative delta")
    current, old, mask = _scores(logp_cur, logp_behavior, mask)
    valid = mask.any(-1)
    with torch.no_grad():
        fixed_rewards = rewards.to(current)
        advantage = (fixed_rewards - _masked_mean(fixed_rewards, valid)).masked_fill(~valid, 0)
        accepted = valid & (_masked_mean(_binary_kl(current, old), mask, -1) <= delta)
        log_ratio = (current - old).masked_fill(~accepted.unsqueeze(-1), 0)
    per_response = _masked_mean(log_ratio.exp() * current, mask, -1)
    loss = -_masked_mean((advantage * per_response).masked_fill(~accepted, 0), valid)
    return loss, accepted


def CREINFORCE_NegativeFilter(
    logp_cur: Tensor, logp_old: Tensor, success: Tensor, mask: Tensor, *, fraction: float = 0.1, clip_eps: float = 0.2
) -> Tensor:
    """Balanced positive/negative PPO terms with top-probability negative tokens masked."""
    if success.shape != logp_cur.shape[:-1] or not 0 <= fraction <= 1 or not 0 <= clip_eps < 1:
        raise ValueError("invalid verifier outcomes or filter and clip fractions")
    current, old, mask = _scores(logp_cur, logp_old, mask)
    success = _verifier_success(success)
    valid = mask.any(-1)
    order = current.detach().masked_fill(~mask, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    ranks = order.argsort(-1)
    cutoff = (fraction * mask.sum(-1, keepdim=True)).floor()
    remaining = (ranks >= cutoff) & mask & ~success.unsqueeze(-1)
    log_ratio = current - old
    positive = log_ratio.clamp_max(math.log1p(clip_eps)).exp()
    negative = log_ratio.masked_fill(~remaining, 0).clamp_min(math.log1p(-clip_eps)).exp()
    positive_mean = _masked_mean(_masked_mean(positive, mask, -1), valid & success)
    negative_mean = _masked_mean(_masked_mean(negative.masked_fill(~remaining, 0), mask, -1), valid & ~success)
    return 0.5 * (negative_mean - positive_mean)


def build_tool_return_action_mask(
    action_mask: Tensor,
    tool_return_mask: Tensor,
    *,
    context_mask: Tensor | None = None,
) -> Tensor:
    """Exclude tool observations and injected context from a token action mask."""
    if tool_return_mask.shape != action_mask.shape:
        raise ValueError("tool_return_mask must match action_mask")
    valid = action_mask.bool() & ~tool_return_mask.bool()
    if context_mask is not None:
        if context_mask.shape != action_mask.shape:
            raise ValueError("context_mask must match action_mask")
        valid = valid & ~context_mask.bool()
    return valid


@dataclass(frozen=True)
class PRLStep:
    """One step's aligned [tokens] artifacts from the actual rollout."""

    token_ids: Tensor
    behavior_logprobs: Tensor
    action_mask: Tensor
    reward: float = 0.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.token_ids.ndim != 1 or self.token_ids.dtype != torch.long:
            raise ValueError("step token_ids must be an int64 vector")
        if self.behavior_logprobs.shape != self.token_ids.shape or self.action_mask.shape != self.token_ids.shape:
            raise ValueError("behavior_logprobs and action_mask must align with token_ids")
        if self.behavior_logprobs.device != self.token_ids.device or self.action_mask.device != self.token_ids.device:
            raise ValueError("step tensors must share a device")
        if not self.behavior_logprobs.is_floating_point():
            raise ValueError("behavior_logprobs must be floating point")
        if not ((self.action_mask == 0) | (self.action_mask == 1)).all():
            raise ValueError("step action_mask must be binary")
        action_logs = self.behavior_logprobs[self.action_mask.bool()]
        if not torch.isfinite(action_logs).all() or (action_logs > 0).any():
            raise ValueError("sampled actions require finite behavior log-probabilities <= 0")
        if not math.isfinite(self.reward) or not math.isfinite(self.weight):
            raise ValueError("step reward and signed weight must be finite")


@dataclass(frozen=True)
class PRLStepEdit:
    """Replace the reward, signed loss weight or context at one step."""

    index: int
    reward: float | None = None
    weight: float | None = None
    context_ids: Tensor | None = None


class PRL_StepTransformPipeline:
    """Apply PRL edits after rollout and before constructing advantages.

    A reroll callback receives the retained prefix and returns newly sampled
    suffix steps with their own behavior log-probabilities. The input and
    fork remain separate trajectories so callers can recompute group rewards.
    """

    def __call__(
        self,
        steps: Sequence[PRLStep],
        edits: Sequence[PRLStepEdit] = (),
        *,
        fork_at: int | None = None,
        reroll: Callable[[tuple[PRLStep, ...]], Sequence[PRLStep]] | None = None,
    ) -> tuple[tuple[PRLStep, ...], ...]:
        updated = list(steps)
        for edit in edits:
            if not 0 <= edit.index < len(updated):
                raise ValueError("step edit index is outside the trajectory")
            step = updated[edit.index]
            if edit.context_ids is not None:
                ids = edit.context_ids.to(device=step.token_ids.device)
                if not torch.equal(ids, step.token_ids):
                    # A retained suffix was sampled under the original prefix.
                    for index in range(edit.index + 1, len(updated)):
                        following = updated[index]
                        updated[index] = replace(following, action_mask=torch.zeros_like(following.action_mask))
                step = replace(
                    step,
                    token_ids=ids,
                    behavior_logprobs=step.behavior_logprobs.new_zeros(ids.shape),
                    action_mask=step.action_mask.new_zeros(ids.shape),
                )
            updated[edit.index] = replace(
                step,
                reward=step.reward if edit.reward is None else edit.reward,
                weight=step.weight if edit.weight is None else edit.weight,
            )

        trajectory = tuple(updated)
        if fork_at is None and reroll is None:
            return (trajectory,)
        if fork_at is None or reroll is None or not 0 <= fork_at <= len(trajectory):
            raise ValueError("reroll requires a valid prefix length and a sampler callback")
        prefix = trajectory[:fork_at]
        # Isolate stored rollout tensors from a sampler's mutable input buffers.
        suffix = tuple(reroll(tuple(self._snapshot(step) for step in prefix)))
        if any(not isinstance(step, PRLStep) for step in suffix):
            raise ValueError("reroll must return sampled PRLStep records")
        return trajectory, prefix + suffix

    @staticmethod
    def _snapshot(step: PRLStep) -> PRLStep:
        return replace(
            step,
            token_ids=step.token_ids.detach().clone(),
            behavior_logprobs=step.behavior_logprobs.detach().clone(),
            action_mask=step.action_mask.detach().clone(),
        )

    @staticmethod
    def token_batch(steps: Sequence[PRLStep]) -> dict[str, Tensor]:
        """Flatten the action artifacts and retain the index into [steps] rewards."""
        if not steps:
            raise ValueError("a token batch requires at least one step")
        mask = torch.cat([step.action_mask.bool() for step in steps])
        logs = torch.cat([step.behavior_logprobs.detach() for step in steps])
        weights = torch.cat([step.behavior_logprobs.new_full(step.token_ids.shape, step.weight) for step in steps])
        return {
            "token_ids": torch.cat([step.token_ids for step in steps]),
            "behavior_logprobs": logs,
            "action_mask": mask,
            "step_indices": torch.cat(
                [step.token_ids.new_full(step.token_ids.shape, index) for index, step in enumerate(steps)]
            ),
            "step_weights": torch.where(mask, weights, 0.0),
            "step_rewards": logs.new_tensor([step.reward for step in steps]),
        }


class DynamicVocabPruningIS:
    """Min-p constrained importance sampling (arXiv:2512.23087, §5).

    Each policy renormalizes on its own support. The returned coverage flag
    identifies learner actions missed by the sampler at observed prefixes.
    Full trajectory IS requires sampler coverage of the target policy.
    """

    def __init__(self, min_p: float = math.exp(-13)):
        if not 0 < min_p <= 1:
            raise ValueError("min_p must be in (0, 1]")
        self.min_p = min_p

    def log_probs(self, logits: Tensor) -> Tensor:
        """Return normalized [*, vocabulary] log-probabilities on min-p support."""
        if not logits.is_floating_point() or logits.ndim < 1 or not logits.shape[-1]:
            raise ValueError("logits must be floating point and include a vocabulary axis")
        scores = logits if logits.dtype == torch.float64 else logits.float()
        peak = scores.amax(-1, keepdim=True)
        if not torch.isfinite(peak).all():
            raise ValueError("each logit row needs a finite maximum")
        cutoff = scores.new_tensor(math.log(self.min_p))
        if self.min_p < 1:
            # A threshold tie can round down by one ULP when subtracting log probabilities.
            cutoff = torch.nextafter(cutoff, cutoff.new_tensor(-torch.inf))
        support = (scores - peak) >= cutoff
        return scores.masked_fill(~support, -torch.inf).log_softmax(-1)

    def sample(self, logits: Tensor, *, generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        """Draw from the constrained sampler and record its actual log-probability."""
        log_probs = self.log_probs(logits.detach())
        vocab = log_probs.shape[-1]
        ids = torch.multinomial(log_probs.exp().reshape(-1, vocab), 1, generator=generator)
        ids = ids.reshape(*log_probs.shape[:-1], 1)
        return ids.squeeze(-1), log_probs.gather(-1, ids).squeeze(-1)

    def __call__(
        self,
        learner_logits: Tensor,
        sampler_logits: Tensor,
        actions: Tensor,
        mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return token logs, token ratios and joint ratios for [*, tokens] actions.

        Learner-excluded actions have log-probability -inf and zero weight.
        Use learner_action_mask before forming a log-probability surrogate.
        Joint ratios accumulate in FP64 where supported and saturate at the dtype's exponent limit.
        """
        if learner_logits.shape != sampler_logits.shape or learner_logits.shape[:-1] != actions.shape:
            raise ValueError("learner and sampler logits must match action shape plus vocabulary")
        if actions.ndim < 1 or actions.dtype != torch.long:
            raise ValueError("actions must be an int64 tensor with a tokens axis")
        valid = _offpolicy_mask(actions, mask)
        if ((actions[valid] < 0) | (actions[valid] >= learner_logits.shape[-1])).any():
            raise ValueError("active actions must be vocabulary indices")
        ids = torch.where(valid, actions, 0).unsqueeze(-1)
        learner = self.log_probs(torch.where(valid.unsqueeze(-1), learner_logits, 0.0))
        sampler = self.log_probs(torch.where(valid.unsqueeze(-1), sampler_logits.detach(), 0.0))
        logp = torch.where(valid, learner.gather(-1, ids).squeeze(-1), 0.0)
        logmu = torch.where(valid, sampler.gather(-1, ids).squeeze(-1), 0.0)
        if not torch.isfinite(logmu[valid]).all():
            raise ValueError("an active action lies outside sampler support")
        log_ratio = logp.detach() - logmu
        joint_dtype = torch.float32 if log_ratio.device.type == "mps" else torch.float64
        joint_log_ratio = log_ratio.sum(-1, dtype=joint_dtype)
        return {
            "learner_logp": logp,
            "sampler_logp": logmu,
            "token_ratio": self._finite_exp(log_ratio),
            "trajectory_ratio": self._finite_exp(joint_log_ratio),
            "learner_action_mask": valid & torch.isfinite(logp),
            "coverage": valid & ~(torch.isfinite(learner) & torch.isneginf(sampler)).any(-1),
        }

    @staticmethod
    def _finite_exp(log_ratio: Tensor) -> Tensor:
        limit = log_ratio.new_tensor(math.log(torch.finfo(log_ratio.dtype).max))
        # The rounded logarithm of finfo.max can itself exponentiate to inf.
        return log_ratio.clamp_max(torch.nextafter(limit, limit.new_tensor(-torch.inf))).exp()


def _offpolicy_mask(values: Tensor, mask: Tensor | None) -> Tensor:
    if mask is not None and mask.shape != values.shape:
        raise ValueError("mask must match the token tensor")
    return torch.ones_like(values, dtype=torch.bool) if mask is None else mask.bool()


def _offpolicy_values(values: Tensor, valid: Tensor) -> Tensor:
    if not values.is_floating_point() or values.shape != valid.shape:
        raise ValueError("values must be floating point and match the token mask")
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    return torch.where(valid, values, 0.0)


def _offpolicy_ess(weights: Tensor) -> Tensor:
    if weights.numel() == 0:
        return weights.new_zeros((), dtype=torch.float64)
    weights = weights.double()
    scaled = weights / weights.max().clamp_min(torch.finfo(weights.dtype).tiny)
    return scaled.sum().square() / scaled.square().sum().clamp_min(torch.finfo(weights.dtype).tiny)


def separated_importance_sampling(
    logp_cur: Tensor,
    logp_old: Tensor,
    logp_mu: Tensor,
    mask: Tensor | None = None,
    *,
    correction_cap: float | None = None,
    accepted_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Keep detached sampler correction c separate from the differentiable PPO ratio ρ.

    ESS is computed for c before capping, after capping and after the final
    acceptance mask. Absent active tokens yield zero ESS.
    """
    valid = _offpolicy_mask(logp_cur, mask)
    accepted = valid if accepted_mask is None else valid & _offpolicy_mask(logp_cur, accepted_mask)
    cur = _offpolicy_values(logp_cur, valid)
    old = _offpolicy_values(logp_old.detach(), valid)
    mu = _offpolicy_values(logp_mu.detach(), valid)
    if not (torch.isfinite(cur).all() and torch.isfinite(old).all() and torch.isfinite(mu).all()):
        raise ValueError("active sampled log-probabilities must be finite")
    if correction_cap is not None and (not math.isfinite(correction_cap) or correction_cap <= 0):
        raise ValueError("correction_cap must be finite and positive")
    c = (old - mu).exp()
    rho = (cur - old).exp()
    if not torch.isfinite(c).all() or not torch.isfinite(rho).all():
        raise ValueError("importance ratios overflowed the input precision")
    capped = c if correction_cap is None else c.clamp_max(correction_cap)
    return {
        "c": c,
        "rho": rho,
        "c_used": torch.where(accepted, capped, 0.0),
        "raw_ess": _offpolicy_ess(c[valid]),
        "capped_ess": _offpolicy_ess(capped[valid]),
        "accepted_ess": _offpolicy_ess(capped[accepted]),
    }


class DeepSeekV32NegSeqReject:
    """DeepSeek-V3.2 Eq. 9 with the rollout engine's actual log probabilities."""

    def __init__(self, threshold: float = 0.5):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        self.threshold = threshold

    def __call__(self, logp_cur: Tensor, logp_mu: Tensor, advantages: Tensor, mask: Tensor) -> Tensor:
        """Keep active tokens except where their advantage is negative in a divergent sequence."""
        if logp_cur.ndim < 1:
            raise ValueError("log-probabilities must include a tokens axis")
        valid = _offpolicy_mask(logp_cur, mask)
        cur = _offpolicy_values(logp_cur.detach(), valid)
        mu = _offpolicy_values(logp_mu.detach(), valid)
        if not torch.isfinite(mu).all() or torch.isnan(cur).any() or torch.isposinf(cur).any():
            raise ValueError("invalid active sampler or learner log-probability")
        adv = advantages.detach()
        if adv.shape == cur.shape[:-1]:
            adv = adv.unsqueeze(-1).expand_as(cur)
        if adv.shape != cur.shape or not torch.isfinite(adv[valid]).all():
            raise ValueError("advantages must be finite and token- or sequence-aligned")
        avg_log_ratio = (mu - cur).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
        return valid & ~((adv < 0) & (avg_log_ratio > self.threshold))


class SamplerReplayHiddenInjector:
    """Replay activations with the live trainer's backward path (arXiv:2611.41862)."""

    def __call__(self, trainer_hidden: Tensor, sampler_hidden: Tensor) -> Tensor:
        if trainer_hidden.shape != sampler_hidden.shape or not trainer_hidden.is_floating_point():
            raise ValueError("trainer and sampler must have aligned floating-point hidden states")
        sampler = sampler_hidden.detach().to(trainer_hidden)
        # Algebraically h + sg(h_mu - h), with an exact sampled forward value.
        return sampler + (trainer_hidden - trainer_hidden.detach())

    @staticmethod
    def activation_trust_weights(
        trainer_hidden: Tensor,
        sampler_hidden: Tensor,
        *,
        tau: float,
        layer_dim: int = 0,
    ) -> Tensor:
        """Return stop-gradient ATW weights from [layers, *, tokens, hidden] activations."""
        if trainer_hidden.shape != sampler_hidden.shape or trainer_hidden.ndim < 3:
            raise ValueError("hidden states must have identical layer, token and feature axes")
        if not -trainer_hidden.ndim <= layer_dim < trainer_hidden.ndim - 1 or layer_dim == -1:
            raise ValueError("layer_dim must be distinct from the final hidden axis")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        h = trainer_hidden.detach().float()
        h_mu = sampler_hidden.detach().to(h)
        if not torch.isfinite(h).all() or not torch.isfinite(h_mu).all():
            raise ValueError("hidden states must be finite")
        distance = (1.0 - F.cosine_similarity(h, h_mu, dim=-1)).clamp(0.0, 2.0)
        return (1.0 - distance.amax(dim=layer_dim % h.ndim) / tau).clamp_min(0.0)


class TopKScoreCentering:
    """Token-level score centering with q(tail) proportional to p(tail)."""

    def __call__(
        self,
        learner_logits: Tensor,
        sampler_topk_ids: Tensor,
        sampler_topk_logprobs: Tensor,
        actions: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Return a [*, tokens] surrogate with gradient ∇log p(y) - E_q[∇log p]."""
        if learner_logits.shape[:-1] != actions.shape or actions.dtype != torch.long:
            raise ValueError("learner logits must align with int64 actions")
        if (
            sampler_topk_ids.shape != sampler_topk_logprobs.shape
            or sampler_topk_ids.shape[:-1] != actions.shape
            or sampler_topk_ids.dtype != torch.long
            or not sampler_topk_logprobs.is_floating_point()
            or sampler_topk_ids.ndim != learner_logits.ndim
        ):
            raise ValueError("sampler top-k IDs and log-probabilities must be aligned")
        valid = _offpolicy_mask(actions, mask)
        vocab = learner_logits.shape[-1]
        k = sampler_topk_ids.shape[-1]
        if not 1 <= k <= vocab:
            raise ValueError("sampler head must contain between 1 and vocabulary-size entries")
        head_ids = torch.where(valid.unsqueeze(-1), sampler_topk_ids, torch.arange(k, device=actions.device))
        ids = torch.where(valid, actions, 0)
        if ((head_ids < 0) | (head_ids >= vocab)).any() or ((ids < 0) | (ids >= vocab)).any():
            raise ValueError("active IDs must be vocabulary indices")
        sorted_ids = head_ids.sort(dim=-1).values
        if (sorted_ids[..., 1:] == sorted_ids[..., :-1]).any():
            raise ValueError("each sampler head must contain unique token IDs")
        scores = torch.where(valid.unsqueeze(-1), learner_logits, 0.0)
        if not torch.isfinite(scores).all():
            raise ValueError("active learner logits must be finite")
        scores = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32)
        scores = scores - scores.detach().amax(-1, keepdim=True)
        head_scores = scores.gather(-1, head_ids)
        sampled_scores = scores.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        q_head_logs = torch.where(valid.unsqueeze(-1), sampler_topk_logprobs.detach().double(), -torch.inf)
        q_head = q_head_logs.exp()
        q_mass = q_head.sum(-1, keepdim=True)
        if not torch.isfinite(q_head).all() or (q_mass > 1.0 + 1e-6).any():
            raise ValueError("sampler log-probabilities must have head mass at most one")
        expected_head = (q_head.to(head_scores) * head_scores).sum(-1)
        if k == vocab:
            if ((q_mass.squeeze(-1) - 1.0).abs()[valid] > 1e-6).any():
                raise ValueError("a full sampler head must have unit probability mass")
            expected_tail_score = torch.zeros_like(expected_head)
        else:
            q_tail = (1.0 - q_mass.squeeze(-1)).clamp_min(0.0).to(scores)
            # Its gradient is the softmax conditional on the tail, even if the
            # learner's total tail probability would underflow.
            tail = scores.scatter(-1, head_ids, -torch.inf)
            tail_peak = tail.detach().amax(-1, keepdim=True)
            tail_partition = (tail - tail_peak).logsumexp(-1)
            expected_tail_score = q_tail * (tail_partition - tail_partition.detach())
        # In the centered gradient the two full-vocabulary normalizers cancel.
        centered_score = sampled_scores - expected_head - expected_tail_score
        return torch.where(valid, centered_score, 0.0)


def full_grad_trajectory_k3_kl(
    logp_cur: Tensor,
    logp_ref: Tensor,
    logp_behavior: Tensor | None = None,
    mask: Tensor | None = None,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Estimate Eπ[Σ K3] with direct and trajectory score-function gradients.

    Supply actual behavior log-probabilities for a trajectory drawn from a
    different policy with sufficient support. The reduction averages over
    trajectories containing at least one action.
    """
    if logp_cur.ndim < 1 or reduction not in ("mean", "none"):
        raise ValueError("log probabilities need a token axis and reduction must be mean or none")
    valid = _offpolicy_mask(logp_cur, mask)
    cur = _offpolicy_values(logp_cur, valid)
    ref = _offpolicy_values(logp_ref.detach(), valid)
    mu = cur.detach() if logp_behavior is None else _offpolicy_values(logp_behavior.detach(), valid)
    if not (torch.isfinite(cur).all() and torch.isfinite(ref).all() and torch.isfinite(mu).all()):
        raise ValueError("active log-probabilities must be finite")
    delta = ref - cur
    k3 = (delta.expm1() - delta).sum(-1)
    score = cur.sum(-1)
    ratio = (cur.detach() - mu).sum(-1).exp()
    kl = ratio * (k3 + k3.detach() * (score - score.detach()))
    if not torch.isfinite(kl).all():
        raise ValueError("trajectory KL exceeded available numerical range")
    if reduction == "none":
        return kl
    return kl.sum() / valid.any(-1).sum().clamp_min(1)


class PPRS_Shaping:
    """Tev-Gym progress-potential rewards (arXiv:2610.18868, Eq. 4)."""

    def __init__(self, shaping_scale: float = 0.25):
        if not math.isfinite(shaping_scale) or shaping_scale < 0:
            raise ValueError("shaping_scale must be finite and nonnegative")
        self.shaping_scale = shaping_scale

    def __call__(
        self,
        potentials: Tensor,
        passes: Tensor,
        mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Shape [*, steps] transitions from [*, steps+1] workspace potentials."""
        if potentials.ndim < 1 or potentials.shape[-1] < 2 or potentials.shape[:-1] != passes.shape:
            raise ValueError("potentials need initial and next states plus one pass flag per trajectory")
        if not ((passes == 0) | (passes == 1)).all():
            raise ValueError("passes must contain binary verifier results")
        valid = _offpolicy_mask(potentials[..., 1:], mask)
        if (valid[..., 1:] & ~valid[..., :-1]).any():
            raise ValueError("the valid steps must form a contiguous prefix")
        state_mask = torch.cat((valid.any(-1, keepdim=True), valid), -1)
        phi = potentials.detach().to(torch.float64 if potentials.dtype == torch.float64 else torch.float32)
        if not ((phi[state_mask] >= 0) & (phi[state_mask] <= 1)).all():
            raise ValueError("active workspace potentials must be in [0, 1]")
        phi = torch.where(state_mask, phi, 0.0)
        lengths = valid.sum(-1)
        if (passes.bool() & (lengths == 0)).any():
            raise ValueError("a passing trajectory must have a terminal action")
        increments = torch.where(valid, phi.diff(dim=-1), 0.0)
        step_shaping = self.shaping_scale * increments
        terminal = torch.arange(valid.shape[-1], device=valid.device) == (lengths - 1).unsqueeze(-1)
        return {
            "step_shaping": step_shaping,
            "step_rewards": step_shaping + terminal * passes.detach().to(phi).unsqueeze(-1),
            "trajectory_rewards": passes.detach().to(phi) + step_shaping.sum(-1),
        }


class RLEP_ExperiencePool:
    """Per-prompt FIFO of verified successes with original behavior artifacts."""

    def __init__(self, capacity_per_prompt: int):
        if not isinstance(capacity_per_prompt, int) or isinstance(capacity_per_prompt, bool) or capacity_per_prompt < 1:
            raise ValueError("capacity_per_prompt must be a positive integer")
        self.capacity_per_prompt = capacity_per_prompt
        self._pool: dict[str, list[tuple[PRLStep, ...]]] = {}

    def add(self, prompt_id: str, rollout: Sequence[PRLStep], *, verified_success: bool) -> bool:
        """Store a copy of a verified rollout for subsequent same-prompt replay."""
        if not verified_success:
            return False
        if not any(step.action_mask.any() for step in rollout):
            raise ValueError("a verified rollout must contain sampled actions")
        snapshot = tuple(PRL_StepTransformPipeline._snapshot(step) for step in rollout)
        entries = self._pool.setdefault(prompt_id, [])
        entries.append(snapshot)
        del entries[: -self.capacity_per_prompt]
        return True

    def mix(
        self,
        prompt_id: str,
        fresh: Sequence[Sequence[PRLStep]],
        replay_count: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[tuple[PRLStep, ...], ...]:
        """Append up to replay_count uniform same-prompt draws without replacement."""
        if not isinstance(replay_count, int) or isinstance(replay_count, bool) or replay_count < 0:
            raise ValueError("replay_count must be a nonnegative integer")
        entries = self._pool.get(prompt_id, ())
        count = min(replay_count, len(entries))
        mixed = [tuple(rollout) for rollout in fresh]
        if count:
            for index in torch.randperm(len(entries), generator=generator)[:count].tolist():
                mixed.append(tuple(PRL_StepTransformPipeline._snapshot(step) for step in entries[index]))
        return tuple(mixed)


class PassAtKAdvantage:
    """Binary Pass@K U-statistic and leave-(k−1)-out policy advantages.

    New completions must be independent draws for each prompt. Sum the
    returned advantages times trajectory scores within each prompt before
    averaging over prompts (arXiv:2505.15201).
    """

    def __init__(self, k: int):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k

    def _counts(self, rewards: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        if rewards.ndim < 1:
            raise ValueError("rewards must have a final axis of independent completions")
        valid = _offpolicy_mask(rewards, mask)
        if not ((rewards[valid] == 0) | (rewards[valid] == 1)).all():
            raise ValueError("active rewards must be binary")
        n = valid.sum(-1, keepdim=True)
        if (n < self.k).any():
            raise ValueError("each group must have at least k active completions")
        failures = ((rewards == 0) & valid).sum(-1, keepdim=True)
        return valid, n, failures

    @staticmethod
    def _log_all_fail(failures: Tensor, n: Tensor, draws: int) -> Tensor:
        # Sum log ratios of falling factorials to avoid loss of precision near zero.
        log_prob = torch.zeros_like(n, dtype=torch.float64)
        for index in range(draws):
            fraction = (n - failures).double() / (n - index)
            log_prob = log_prob + (-fraction.clamp_max(1.0)).log1p()
        return log_prob

    def estimate(self, rewards: Tensor, mask: Tensor | None = None) -> Tensor:
        """Unbiased estimate 1 − C(failures, k) / C(n, k) per prompt."""
        _, n, failures = self._counts(rewards, mask)
        return (-self._log_all_fail(failures, n, self.k).expm1()).squeeze(-1)

    def __call__(self, rewards: Tensor, mask: Tensor | None = None) -> Tensor:
        """Return score coefficients for the averaged maximum over k-subsets."""
        valid, n, failures = self._counts(rewards, mask)
        others_fail = self._log_all_fail(failures.minimum(n - 1), n - 1, self.k - 1).exp()
        return torch.where(valid & rewards.eq(1), (self.k / n.double()) * others_fail, 0.0)
