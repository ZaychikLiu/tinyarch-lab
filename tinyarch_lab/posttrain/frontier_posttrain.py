"""CPU reference objectives for post-training.

Losses consume next-token-aligned logits. The trainer utilities expose model
and sampling boundaries explicitly so the same completion can be scored by
both roles without treating teacher-generated completions as on-policy data.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .peft_distill_merge import (
    LoRALinear,
    _log_probs,
    _masked_mean,
    context_distillation_loss,
    merge_models,
    opd_loss,
)


def _target_mask(logits: Tensor, targets: Tensor, mask: Tensor | None) -> Tensor:
    if logits.shape[:-1] != targets.shape or targets.dtype != torch.long:
        raise ValueError("long target IDs must match the token dimensions of logits")
    valid = targets.ne(-100)
    if mask is not None:
        if mask.shape != targets.shape:
            raise ValueError("mask must match target dimensions")
        valid = valid & mask.bool()
    return valid


def _gather_tokens(logits: Tensor, tokens: Tensor, valid: Tensor) -> Tensor:
    return logits.gather(-1, tokens.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)


def _as_logits(output: Tensor | Mapping[str, Tensor]) -> Tensor:
    return output if isinstance(output, Tensor) else output["logits"]


def _response_logits(model: Callable, context: Tensor, response: Tensor) -> Tensor:
    if context.ndim != 2 or response.ndim != 2 or context.shape[0] != response.shape[0]:
        raise ValueError("context and response must be [batch, tokens] with matching batches")
    if context.shape[1] == 0 or response.shape[1] == 0:
        raise ValueError("context and response must each include at least one token")
    inputs = torch.cat((context, response[:, :-1]), dim=1)
    logits = _as_logits(model(inputs))
    if logits.ndim != 3 or logits.shape[:2] != inputs.shape:
        raise ValueError("model must return next-token logits at every input position")
    return logits[:, -response.shape[1] :]


class TailSFT_Response(nn.Module):
    """TailSFT over complete responses (arXiv:2608.25756, Algorithm 1).

    Each row is one response. Ignore prompt/padding positions with `mask` or
    `-100`. Ties retain original batch order in ascending score order.
    """

    def __init__(self, drop_quantile: float = 0.5):
        super().__init__()
        if not 0 <= drop_quantile < 1:
            raise ValueError("drop_quantile must be in [0, 1)")
        self.drop_quantile = drop_quantile

    def forward(
        self, student_logits: Tensor, reference_logits: Tensor, targets: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        if targets.ndim != 2:
            raise ValueError("targets must contain one complete response per row")
        valid = _target_mask(student_logits, targets, mask)
        student, reference = _log_probs(student_logits, reference_logits)
        nll = -_gather_tokens(student, targets, valid)
        with torch.no_grad():
            rows = valid.any(dim=1).nonzero(as_tuple=True)[0]
            excess = nll + _gather_tokens(reference, targets, valid)
            scores = excess.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
            order = scores[rows].argsort(stable=True)
            retained = rows[order[math.floor(rows.numel() * self.drop_quantile) :]]
            keep = torch.zeros_like(valid.any(1))
            keep[retained] = True
        supervise = valid & keep[:, None]
        return nll.masked_fill(~supervise, 0).sum() / supervise.sum().clamp_min(1)


class GEM_SFTLoss(nn.Module):
    """GEM (arXiv:2408.16673 §5.3), with a detached auxiliary distribution."""

    def __init__(self, beta: float = 0.7, h: str = "linear"):
        super().__init__()
        if not math.isfinite(beta) or beta <= 0 or h not in {"linear", "log_sigmoid"}:
            raise ValueError("beta must be positive and h must be linear or log_sigmoid")
        self.beta, self.h = beta, h

    def forward(self, logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
        valid = _target_mask(logits, targets, mask)
        active = logits[valid].float()
        target = active.gather(-1, targets[valid].unsqueeze(-1)).squeeze(-1)
        difference = active - target.unsqueeze(-1)
        with torch.no_grad():
            weights = (active / self.beta).softmax(-1)
            if self.h == "log_sigmoid":
                weights = weights * (0.01 * difference).sigmoid()
        return (weights * difference).sum() / max(active.shape[0], 1)


def _masked_log_probs(student: Tensor, teacher: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    if student.shape != teacher.shape:
        raise ValueError("student and teacher logits must be position/vocabulary aligned")
    if valid.shape != student.shape[:-1]:
        raise ValueError("mask must match token dimensions")
    # Mask logits before log-softmax so NaN padding cannot enter its backward pass.
    return _log_probs(torch.where(valid.unsqueeze(-1), student, 0.0), torch.where(valid.unsqueeze(-1), teacher, 0.0))


def _kl_cells(prob: Tensor, logp: Tensor, logq: Tensor) -> Tensor:
    supported = prob.ne(0)
    difference = torch.where(supported, logp, 0.0) - torch.where(supported, logq, 0.0)
    return prob * difference


def _jsd(log_student: Tensor, log_teacher: Tensor, teacher_weight: float) -> Tensor:
    shared_zero = log_student.isneginf() & log_teacher.isneginf()
    log_mixed = torch.logaddexp(
        torch.where(shared_zero, 0.0, log_teacher) + math.log(teacher_weight),
        torch.where(shared_zero, 0.0, log_student) + math.log1p(-teacher_weight),
    )
    return teacher_weight * _kl_cells(log_teacher.exp(), log_teacher, log_mixed).sum(-1) + (
        1 - teacher_weight
    ) * _kl_cells(log_student.exp(), log_student, log_mixed).sum(-1)


def _response_mean(values: Tensor, mask: Tensor) -> Tensor:
    if values.shape != mask.shape or values.ndim not in {1, 2}:
        raise ValueError("GKD expects a matching [batch, time] or [time] response mask")
    valid = mask.bool()
    lengths = valid.sum(-1)
    means = values.masked_fill(~valid, 0).sum(-1) / lengths.clamp_min(1)
    return means.sum() / lengths.ne(0).sum().clamp_min(1)


class SelfDistillationCL(nn.Module):
    """SDFT with expert demo context and an EMA copy of the student.

    Pass the student's prompt-only sampled responses. Context tensors are
    unpadded and the demonstration precedes the prompt. After each optimizer
    step call `update_teacher()`. Forward KL is the paper's empirical default.
    """

    def __init__(
        self,
        student: nn.Module,
        decay: float = 0.99,
        divergence: str = "forward_kl",
        *,
        stable_cancellation: bool = True,
    ):
        super().__init__()
        if not 0 <= decay < 1 or divergence not in {"forward_kl", "reverse_kl"}:
            raise ValueError("decay must be in [0, 1) and divergence must be a KL direction")
        self.student = student
        self.teacher = copy.deepcopy(student).requires_grad_(False).eval()
        self.decay, self.divergence = decay, divergence
        self.stable_cancellation = bool(stable_cancellation)

    def train(self, mode: bool = True) -> SelfDistillationCL:
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self) -> None:
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters(), strict=True):
            teacher.lerp_(student, 1 - self.decay)
        for teacher, student in zip(self.teacher.buffers(), self.student.buffers(), strict=True):
            teacher.copy_(student)

    def forward(self, prompt_ids: Tensor, demo_ids: Tensor, response_ids: Tensor, mask: Tensor | None = None) -> Tensor:
        student = _response_logits(self.student, prompt_ids, response_ids)
        with torch.no_grad():
            teacher_context = torch.cat((demo_ids, prompt_ids), dim=1)
            teacher = _response_logits(self.teacher, teacher_context, response_ids)
        valid = torch.ones_like(response_ids, dtype=torch.bool) if mask is None else mask.bool()
        if self.divergence == "forward_kl":
            return context_distillation_loss(student, teacher, valid, stable_cancellation=self.stable_cancellation)
        return opd_loss(student, teacher, valid, stable_cancellation=self.stable_cancellation)


class SDPO_OEL(nn.Module):
    """Distill feedback-conditioned (SDPO) or experience-conditioned (OEL) logits.

    Score the same student rollout prefixes in both branches. In the OEL
    branch, the caller supplies insights extracted from prior interactions as
    privileged teacher context. The SDPO stability variant uses symmetric JSD.
    """

    def __init__(self, mode: str = "sdpo"):
        super().__init__()
        if mode not in {"sdpo", "oel"}:
            raise ValueError("mode must be sdpo or oel")
        self.mode = mode

    def forward(self, student_logits: Tensor, contextual_teacher_logits: Tensor, mask: Tensor) -> Tensor:
        valid = mask.to(device=student_logits.device, dtype=torch.bool)
        student, teacher = _masked_log_probs(student_logits, contextual_teacher_logits, valid)
        if self.mode == "oel":
            distance = _kl_cells(student.exp(), student, teacher).sum(-1)
        else:
            distance = _jsd(student, teacher, 0.5)
        return _masked_mean(torch.where(valid, distance, 0.0), mask)


class LiveOPD_GKD_MiniLLM(nn.Module):
    """Live same-prefix GKD or MiniLLM's single-step and future-return loss.

    GKD defaults to symmetric JSD. For MiniLLM pass sampled token IDs and,
    with teacher-mixed or stale rollouts, their actual behavior log-probs.
    The MiniLLM loss covers the KD term, excluding the optional pretraining CE.
    """

    def __init__(self, mode: str = "gkd", teacher_weight: float = 0.5):
        super().__init__()
        if mode not in {"gkd", "minillm"} or not 0 <= teacher_weight <= 1:
            raise ValueError("mode must be gkd or minillm, with teacher_weight in [0, 1]")
        self.mode, self.teacher_weight = mode, teacher_weight

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        mask: Tensor,
        sampled_tokens: Tensor | None = None,
        rollout_logp: Tensor | None = None,
    ) -> Tensor:
        if self.mode == "gkd":
            valid = mask.to(device=student_logits.device, dtype=torch.bool)
            student, teacher = _masked_log_probs(student_logits, teacher_logits, valid)
            if self.teacher_weight == 0:
                distance = _kl_cells(teacher.exp(), teacher, student).sum(-1)
            elif self.teacher_weight == 1:
                distance = _kl_cells(student.exp(), student, teacher).sum(-1)
            else:
                distance = _jsd(student, teacher, self.teacher_weight)
            return _response_mean(distance, valid)

        if sampled_tokens is None or sampled_tokens.ndim != 2:
            raise ValueError("MiniLLM needs sampled token IDs of shape [batch, time]")
        student, teacher = _log_probs(student_logits, teacher_logits)
        valid = _target_mask(student, sampled_tokens, mask)
        picked = _gather_tokens(student, sampled_tokens, valid)
        single_step = (student.exp() * (student - teacher)).sum(-1)
        with torch.no_grad():
            reward = (_gather_tokens(teacher, sampled_tokens, valid) - picked).masked_fill(~valid, 0)
            future_sum = reward.flip(1).cumsum(1).flip(1) - reward
            future_count = valid.flip(1).cumsum(1).flip(1) - valid.long()
            future_return = future_sum / future_count.clamp_min(1)
            weight = 1.0
            if rollout_logp is not None:
                if rollout_logp.shape != picked.shape:
                    raise ValueError("rollout_logp must match sampled token dimensions")
                log_ratio = (picked - rollout_logp).masked_fill(~valid, 0)
                weight = log_ratio.exp()
        per_token = weight * (single_step - picked * future_return)
        return per_token.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)

    def score_rollouts(
        self,
        student: nn.Module,
        teacher: nn.Module,
        prompt_ids: Tensor,
        response_ids: Tensor,
        mask: Tensor,
        rollout_logp: Tensor | None = None,
    ) -> Tensor:
        student_logits = _response_logits(student, prompt_ids, response_ids)
        with torch.no_grad():
            teacher_logits = _response_logits(teacher, prompt_ids, response_ids)
        return self(student_logits, teacher_logits, mask, response_ids, rollout_logp)


class MOPD_CISPO_Loss(nn.Module):
    """Forge V2.0 MOPD with one frozen domain expert per response.

    Inputs are sampled-token log probabilities. Expert rows are indexed by
    domain ID. Both the clipped importance weight and advantage are detached.
    """

    def __init__(self, importance_cap: float = 1.2, advantage_low: float = 5.0, advantage_high: float = 5.0):
        super().__init__()
        if not all(math.isfinite(v) and v > 0 for v in (importance_cap, advantage_low, advantage_high)):
            raise ValueError("importance cap and advantage bounds must be positive and finite")
        self.importance_cap = importance_cap
        self.advantage_low, self.advantage_high = advantage_low, advantage_high

    def forward(
        self, logp_current: Tensor, logp_rollout: Tensor, expert_logp: Tensor, domain_ids: Tensor, mask: Tensor
    ) -> Tensor:
        if logp_current.ndim != 2 or logp_rollout.shape != logp_current.shape:
            raise ValueError("current and rollout log-probs must be aligned [batch, time]")
        if expert_logp.ndim != 3 or expert_logp.shape[1:] != logp_current.shape:
            raise ValueError("expert_logp must be [experts, batch, time]")
        if domain_ids.shape != logp_current.shape[:1] or domain_ids.dtype != torch.long:
            raise ValueError("domain_ids must contain one long expert ID per response")
        if (domain_ids < 0).any() or (domain_ids >= expert_logp.shape[0]).any():
            raise ValueError("domain IDs must index available experts")
        if mask.shape != logp_current.shape:
            raise ValueError("mask must match log-prob dimensions")
        valid = mask.bool()
        current = logp_current.float()[valid]
        with torch.no_grad():
            routed = expert_logp[domain_ids, torch.arange(len(domain_ids), device=domain_ids.device)]
            rollout = logp_rollout.float()[valid]
            advantage = (routed.float()[valid] - rollout).clamp(-self.advantage_low, self.advantage_high)
            importance = (current - rollout).clamp_max(math.log(self.importance_cap)).exp()
        return -(importance * advantage * current).sum() / max(current.numel(), 1)


class DataFreeOPD_SelfPlay(nn.Module):
    """DF-OPD (arXiv:2609.14193): teacher asks, student samples, teacher scores.

    The question sampler returns prompt IDs given the teacher. The response
    sampler receives the student and generated prompts and returns completion
    IDs and a validity mask, or also behavior log-probs as a third item.
    The default objective is the paper's detached top-k reverse-KL surrogate.
    """

    def __init__(self, objective: LiveOPD_GKD_MiniLLM | None = None, top_k: int = 16):
        super().__init__()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.objective, self.top_k = objective, top_k

    def forward(
        self, sample_questions: Callable, sample_responses: Callable, student: nn.Module, teacher: nn.Module
    ) -> Tensor:
        with torch.no_grad():
            prompt_ids = sample_questions(teacher)
            response_ids, mask, *behavior = sample_responses(student, prompt_ids)
        if len(behavior) > 1:
            raise ValueError("response sampler may return at most one behavior log-prob tensor")
        if self.objective is not None:
            return self.objective.score_rollouts(student, teacher, prompt_ids, response_ids, mask, *behavior)

        student_logits = _response_logits(student, prompt_ids, response_ids)
        with torch.no_grad():
            teacher_logits = _response_logits(teacher, prompt_ids, response_ids)
        student_logp, teacher_logp = _log_probs(student_logits, teacher_logits)
        with torch.no_grad():
            picked, indices = student_logp.topk(min(self.top_k, student_logp.shape[-1]), dim=-1)
            advantage = teacher_logp.gather(-1, indices) - picked
            weight = picked.softmax(-1) * advantage
        loss = -(weight * student_logp.gather(-1, indices)).sum(-1)
        return _masked_mean(loss, mask)


def _prob_kl(p: Tensor, q: Tensor) -> Tensor:
    floor = torch.finfo(p.dtype).tiny
    return (p * (p.clamp_min(floor).log() - q.clamp_min(floor).log())).sum(-1)


def _temperature_scores(logits: Tensor, temperature: float) -> Tensor:
    scores = logits.float()
    return (scores - scores.amax(-1, keepdim=True).detach()) / temperature


@dataclass(frozen=True)
class SparseKDRecord:
    """Detached top-k teacher IDs, probabilities, and residual mass per position."""

    indices: Tensor
    probabilities: Tensor
    residual: Tensor
    vocab_size: int
    temperature: float = 1.0

    @classmethod
    @torch.no_grad()
    def from_logits(cls, teacher_logits: Tensor, k: int, temperature: float = 1.0) -> SparseKDRecord:
        vocab_size = teacher_logits.shape[-1]
        if not 1 <= k <= vocab_size or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("k must be within the vocabulary and temperature must be positive")
        teacher = _temperature_scores(teacher_logits, temperature).softmax(-1)
        probabilities, indices = teacher.topk(k, dim=-1)
        residual = teacher.scatter(-1, indices, 0).sum(-1, keepdim=True)
        return cls(indices, probabilities, residual, vocab_size, temperature)

    def loss(self, student_logits: Tensor, mask: Tensor) -> Tensor:
        """Forward KL on cached cells and their complement, with T² scaling."""
        if student_logits.shape != (*self.indices.shape[:-1], self.vocab_size):
            raise ValueError("student logits must match the recorded token dimensions and vocabulary")
        if mask.shape != student_logits.shape[:-1]:
            raise ValueError("mask must match token dimensions")
        valid = mask.to(device=student_logits.device, dtype=torch.bool)
        indices = self.indices.to(student_logits.device)
        student = _temperature_scores(torch.where(valid.unsqueeze(-1), student_logits, 0.0), self.temperature)
        kept = student.gather(-1, indices)
        target = self.probabilities
        if indices.shape[-1] < self.vocab_size:
            tail = student.scatter(-1, indices, -torch.inf)
            peak = tail.amax(-1, keepdim=True).detach()
            empty = peak.isneginf()
            # The empty complement has log mass -inf and contributes no gradient.
            centered = tail.masked_fill(empty, 0.0) - peak.masked_fill(empty, 0.0)
            tail_mass = peak + centered.logsumexp(-1, keepdim=True)
            kept = torch.cat((kept, tail_mass), -1)
            target = torch.cat((target, self.residual), -1)
        projected = kept.log_softmax(-1)
        target = torch.where(valid.unsqueeze(-1), target.detach().to(projected), 0.0)
        distance = _kl_cells(target, target.log(), projected).sum(-1)
        return self.temperature**2 * _masked_mean(torch.where(valid, distance, 0.0), mask)


class CrossTokenizerBPM_Distill(nn.Module):
    """Byte-prefix marginalization (arXiv:2607.22334) on prealigned teacher rows.

    `project` returns student-vocabulary cells and a final residual bin. An
    empty byte token is a special token and is routed to residual, unless
    explicitly paired by the optional stop-token bridge.
    """

    def __init__(
        self,
        teacher_token_bytes: Sequence[bytes],
        student_token_bytes: Sequence[bytes],
        beta: float = 0.5,
        reverse_skew: float = 0.1,
    ):
        super().__init__()
        if not teacher_token_bytes or not student_token_bytes:
            raise ValueError("teacher and student vocabularies must be nonempty")
        if not 0 <= beta <= 1 or not 0 < reverse_skew <= 1:
            raise ValueError("beta must be in [0, 1] and reverse_skew in (0, 1]")
        if any(not isinstance(token, bytes) for token in (*teacher_token_bytes, *student_token_bytes)):
            raise TypeError("token vocabularies must contain decoded bytes")
        self.teacher_token_bytes = tuple(teacher_token_bytes)
        self.student_size = len(student_token_bytes)
        self.beta, self.reverse_skew = beta, reverse_skew
        self.student_ids: dict[bytes, int] = {}
        for index, token in enumerate(student_token_bytes):
            if token:
                self.student_ids.setdefault(token, index)
        self.register_buffer("boundary_routes", self._routes(b""), persistent=False)

    def _routes(self, observed_prefix: bytes) -> Tensor:
        routes = []
        for token in self.teacher_token_bytes:
            if not token.startswith(observed_prefix):
                routes.append(-1)
                continue
            suffix = token[len(observed_prefix) :]
            index = next(
                (self.student_ids[suffix[:n]] for n in range(len(suffix), 0, -1) if suffix[:n] in self.student_ids),
                self.student_size,
            )
            routes.append(index)
        return torch.tensor(routes, dtype=torch.long)

    @torch.no_grad()
    def project(
        self,
        teacher_logits: Tensor,
        observed_prefixes: Sequence[bytes] | None = None,
        *,
        stop_student_ids: Tensor | None = None,
        teacher_stop_ids: Sequence[int] = (),
        spanning: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Pool teacher mass, optionally conditioning on already emitted bytes.

        Prefixes follow flattened token order. For a spanning correction
        supply (destination student IDs, source bin IDs, realized teacher
        path probabilities), aligned by position. A zero correction leaves
        the row intact. Stop rows use a nonnegative `stop_student_ids` entry.
        """
        if teacher_logits.shape[-1] != len(self.teacher_token_bytes):
            raise ValueError("teacher logits must match teacher vocabulary")
        token_shape = teacher_logits.shape[:-1]
        logits = teacher_logits.detach().float().flatten(0, -2) if token_shape else teacher_logits[None].float()
        if observed_prefixes is None:
            routes = self.boundary_routes.to(logits.device).expand_as(logits)
        else:
            if len(observed_prefixes) != logits.shape[0] or any(
                not isinstance(prefix, bytes) for prefix in observed_prefixes
            ):
                raise ValueError("observed_prefixes must provide one byte prefix per position")
            unique = {prefix: self._routes(prefix) for prefix in set(observed_prefixes)}
            routes = (
                torch.stack([unique[prefix] for prefix in observed_prefixes]).to(logits.device)
                if unique
                else (self.boundary_routes.to(logits.device).expand_as(logits))
            )
        compatible = routes.ge(0)
        if stop_student_ids is not None:
            if stop_student_ids.shape != token_shape or stop_student_ids.dtype != torch.long:
                raise ValueError("stop_student_ids must provide a long ID or -1 for each position")
            stop_ids = stop_student_ids.flatten().to(logits.device)
            if ((stop_ids < -1) | (stop_ids >= self.student_size)).any():
                raise ValueError("student stop token IDs must be -1 or valid vocabulary IDs")
            if (stop_ids >= 0).any() and not teacher_stop_ids:
                raise ValueError("student stop rows need at least one teacher stop ID")
            if any(not 0 <= index < logits.shape[-1] for index in teacher_stop_ids):
                raise ValueError("teacher stop token IDs must be valid vocabulary IDs")
            teacher_stops = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
            teacher_stops[list(teacher_stop_ids)] = True
            stop_routes = torch.where(teacher_stops, stop_ids[:, None], self.student_size)
            routes = torch.where(stop_ids[:, None] >= 0, stop_routes, routes)
            compatible = routes.ge(0)
        conditioned = logits.masked_fill(~compatible, -torch.inf)
        if not torch.isfinite(conditioned.logsumexp(-1)).all():
            raise ValueError("each row needs finite teacher mass compatible with its byte prefix")
        routing = routes.masked_fill(~compatible, self.student_size)
        projected = logits.new_zeros(logits.shape[0], self.student_size + 1)
        projected.scatter_add_(-1, routing, conditioned.softmax(-1))
        if spanning is not None:
            destination, source, mass = spanning
            if any(v.shape != token_shape for v in spanning):
                raise ValueError("spanning correction must align with token dimensions")
            if destination.dtype != torch.long or source.dtype != torch.long:
                raise ValueError("spanning destination and source must be long indices")
            destination = destination.reshape(-1, 1).to(projected.device)
            source = source.reshape(-1, 1).to(projected.device)
            mass = mass.reshape(-1, 1).to(projected)
            if ((destination < 0) | (destination >= self.student_size)).any() or (
                (source < 0) | (source > self.student_size)
            ).any():
                raise ValueError("invalid spanning destination or source cell")
            available = projected.gather(-1, source)
            if not torch.isfinite(mass).all() or (mass < 0).any() or (mass > available + 1e-7).any():
                raise ValueError("spanning mass must come from the supplied source cell")
            transfer = mass.minimum(available)
            projected.scatter_add_(-1, source, -transfer)
            projected.scatter_add_(-1, destination, transfer)
        return projected.reshape(*token_shape, self.student_size + 1)

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        mask: Tensor,
        observed_prefixes: Sequence[bytes] | None = None,
        **project_kwargs,
    ) -> Tensor:
        if student_logits.shape != (*teacher_logits.shape[:-1], self.student_size):
            raise ValueError("student logits must match aligned positions and student vocabulary")
        teacher = self.project(teacher_logits, observed_prefixes, **project_kwargs).to(student_logits.device)
        student = student_logits.float().softmax(-1)
        support = teacher[..., :-1] > 0
        explicit = student.masked_fill(~support, 0)
        residual = student.masked_fill(support, 0).sum(-1, keepdim=True)
        projected = torch.cat((explicit, residual), -1)
        if self.beta == 0:
            distance = _prob_kl(teacher, projected)
        elif self.beta == 1:
            distance = _prob_kl(projected, (1 - self.reverse_skew) * teacher + self.reverse_skew * projected)
        else:
            mixed = self.beta * teacher + (1 - self.beta) * projected
            distance = self.beta * _prob_kl(teacher, mixed) + (1 - self.beta) * _prob_kl(projected, mixed)
        return _masked_mean(distance, mask)


class CartridgesPrefixTrainer(nn.Module):
    """Train per-layer KV prefixes against frozen full-context teacher logits.

    Each initial (key, value) pair is [KV heads, prefix positions, head dim].
    The model-specific `prefix_forward(model, input_ids, cache)` consumes
    these pairs with a broadcast batch dimension [B, H, P, D]. It must
    preserve gradients to the supplied cache and return aligned logits.
    """

    def __init__(
        self, frozen_model: nn.Module, initial_cache: Sequence[tuple[Tensor, Tensor]], prefix_forward: Callable
    ):
        super().__init__()
        if not initial_cache or any(k.ndim != 3 or v.shape != k.shape for k, v in initial_cache):
            raise ValueError("initial_cache must have matched [heads, prefix, dimension] pairs")
        if any(
            any(size < 1 for size in k.shape) or k.shape[1] != initial_cache[0][0].shape[1] for k, _ in initial_cache
        ):
            raise ValueError("all layers must share a positive prefix length")
        self.model = frozen_model.requires_grad_(False).eval()
        self.keys = nn.ParameterList([nn.Parameter(k.detach().clone()) for k, _ in initial_cache])
        self.values = nn.ParameterList([nn.Parameter(v.detach().clone()) for _, v in initial_cache])
        self.prefix_forward = prefix_forward

    def train(self, mode: bool = True) -> CartridgesPrefixTrainer:
        super().train(mode)
        self.model.eval()
        return self

    def prefix_cache(self, batch_size: int) -> tuple[tuple[Tensor, Tensor], ...]:
        return tuple(
            (k.unsqueeze(0).expand(batch_size, -1, -1, -1), v.unsqueeze(0).expand(batch_size, -1, -1, -1))
            for k, v in zip(self.keys, self.values, strict=True)
        )

    def student_logits(self, input_ids: Tensor) -> Tensor:
        return _as_logits(self.prefix_forward(self.model, input_ids, self.prefix_cache(input_ids.shape[0])))

    def forward(self, input_ids: Tensor, teacher_logits: Tensor, mask: Tensor) -> Tensor:
        return context_distillation_loss(self.student_logits(input_ids), teacher_logits, mask)


def WSMDecayWeights(decay: Tensor | Sequence[float]) -> Tensor:
    """Return checkpoint weights from a sequence of update multipliers (WSM Eq. 5).

    Input contains only w₁…wₖ. Output includes the base checkpoint c₀ and
    uses an implicit leading 1 and trailing 0 when taking differences.
    """
    values = torch.as_tensor(decay)
    if not values.is_floating_point():
        values = values.float()
    if values.ndim != 1 or not torch.isfinite(values).all():
        raise ValueError("decay must be a one-dimensional finite sequence")
    padded = torch.cat((values.new_ones(1), values, values.new_zeros(1)))
    weights = padded[:-1] - padded[1:]
    if (weights < 0).any():
        raise ValueError("decay must be non-increasing in [0, 1]")
    return weights


class Antidoom_FTPO(nn.Module):
    """Liquid AI's final-token multi-chosen margin and two-part logit tether."""

    def __init__(
        self,
        margin: float = 2,
        untargeted_weight: float = 0.4,
        targeted_weight: float = 0.05,
        targeted_tolerance: float = 1,
    ):
        super().__init__()
        if (
            not math.isfinite(margin)
            or margin <= 0
            or not all(math.isfinite(v) and v >= 0 for v in (untargeted_weight, targeted_weight, targeted_tolerance))
        ):
            raise ValueError("margin must be positive and regularization parameters nonnegative and finite")
        self.margin = margin
        self.untargeted_weight = untargeted_weight
        self.targeted_weight, self.targeted_tolerance = targeted_weight, targeted_tolerance

    @staticmethod
    def first_offending_token(
        tokens: Sequence[int] | Tensor, *, min_repeats: int = 4, min_total_tokens: int = 4, max_period: int = 128
    ) -> int | None:
        """Find the first token of the first repeat in an exact token-space tandem run."""
        if min_repeats < 2 or min_total_tokens < 2 or max_period < 1:
            raise ValueError("repeat limits must define at least two occurrences")
        if isinstance(tokens, Tensor):
            if tokens.ndim != 1:
                raise ValueError("tokens must be one-dimensional")
            tokens = tokens.tolist()
        token_ids = tuple(tokens)
        length = len(token_ids)
        for offending in range(1, length):
            max_candidate = min(offending, max_period, (length - offending) // (min_repeats - 1))
            for period in range(1, max_candidate + 1):
                runs = max(min_repeats, math.ceil(min_total_tokens / period))
                start = offending - period
                if start + runs * period > length:
                    continue
                pattern = token_ids[start:offending]
                if token_ids[offending : start + runs * period] == pattern * (runs - 1):
                    return offending
        return None

    def forward(
        self,
        logits: Tensor,
        reference_logits: Tensor,
        chosen_ids: Tensor,
        rejected_ids: Tensor,
        chosen_mask: Tensor | None = None,
    ) -> Tensor:
        if logits.ndim != 2 or logits.shape != reference_logits.shape:
            raise ValueError("logits must be aligned [batch, vocabulary] at the offending position")
        if chosen_ids.ndim != 2 or chosen_ids.shape[0] != logits.shape[0] or chosen_ids.dtype != torch.long:
            raise ValueError("chosen_ids must contain long token IDs [batch, alternatives]")
        valid = chosen_ids.ne(-100)
        if chosen_mask is not None:
            if chosen_mask.shape != chosen_ids.shape:
                raise ValueError("chosen_mask must match chosen IDs")
            valid = valid & chosen_mask.bool()
        if rejected_ids.shape != (logits.shape[0],) or rejected_ids.dtype != torch.long:
            raise ValueError("rejected_ids must have one long token ID per batch row")
        if not valid.any(-1).all() or ((chosen_ids == rejected_ids[:, None]) & valid).any():
            raise ValueError("each row requires a chosen token distinct from the rejected token")
        logits = logits.float()
        chosen = chosen_ids.masked_fill(~valid, 0)
        rejected = rejected_ids[:, None]
        gap = self.margin - (logits.gather(-1, chosen) - logits.gather(-1, rejected))
        weights = (gap / self.margin).clamp(0, 1)
        preference = (F.softplus(gap) * weights).masked_fill(~valid, 0).sum(1) / valid.sum(1)
        targeted = torch.zeros_like(logits, dtype=torch.bool)
        rows = torch.arange(logits.shape[0], device=logits.device)[:, None].expand_as(chosen)
        targeted[rows[valid], chosen[valid]] = True
        targeted.scatter_(-1, rejected, True)
        delta = logits - reference_logits.detach().float()
        untargeted_mse = _masked_mean(delta.square(), ~targeted)
        targeted_mse = _masked_mean((delta.abs() - self.targeted_tolerance).clamp_min(0).square(), targeted)
        return preference.sum() / max(logits.shape[0], 1) + (
            self.untargeted_weight * untargeted_mse + self.targeted_weight * targeted_mse
        )


class SparseMemoryFinetuning(nn.Module):
    """TF-IDF value updates after frozen retrieval (arXiv:2510.15103).

    Give the module retrieved slot IDs and normalized lookup weights. Each row
    is its own optimizer parameter so inactive rows have no gradient, step
    counter, momentum update, or weight decay under ordinary SGD and AdamW.
    Clear gradients with zero_grad(set_to_none=True) before each update window.
    This CPU reference stores rows independently, without a fused lookup kernel.
    """

    def __init__(self, values: Tensor, background_doc_freq: Tensor, num_background_batches: int, top_t: int):
        super().__init__()
        if values.ndim != 2 or not values.is_floating_point() or not 1 <= top_t <= values.shape[0]:
            raise ValueError("values must be a float table and top_t must fit its rows")
        df = torch.as_tensor(background_doc_freq, device=values.device, dtype=torch.float64)
        if (
            num_background_batches < 1
            or df.shape != (values.shape[0],)
            or not torch.isfinite(df).all()
            or (df != df.floor()).any()
            or (df < 0).any()
            or (df > num_background_batches).any()
        ):
            raise ValueError("background_doc_freq must count background batches per slot")
        self.values = nn.ParameterList(nn.Parameter(row.detach().clone()) for row in values)
        self.register_buffer("idf", (math.log1p(num_background_batches) - df.log1p()).detach())
        self.register_buffer("selected_slots", torch.empty(0, device=values.device, dtype=torch.long), persistent=False)
        self.top_t = top_t

    @property
    def value_table(self) -> Tensor:
        return torch.stack([row.detach() for row in self.values])

    def rank_slots(self, indices: Tensor, token_mask: Tensor | None = None) -> Tensor:
        if indices.ndim < 1 or indices.dtype != torch.long or indices.device != self.idf.device:
            raise ValueError("indices must be a long tensor [..., retrieval_k] on the table device")
        if indices.numel() and (indices.min() < 0 or indices.max() >= len(self.values)):
            raise ValueError("retrieved slot ID is outside the table")
        if token_mask is not None and token_mask.shape != indices.shape[:-1]:
            raise ValueError("token_mask must match retrieval token dimensions")
        active_indices = indices if token_mask is None else indices[token_mask.to(indices.device).bool()]
        counts = torch.bincount(active_indices.flatten(), minlength=len(self.values))
        slots = counts.nonzero().flatten()
        tfidf = counts[slots] * self.idf[slots] / counts.sum().clamp_min(1)
        return slots[tfidf.argsort(descending=True, stable=True)[: self.top_t]]

    def forward(self, indices: Tensor, weights: Tensor | None = None, token_mask: Tensor | None = None) -> Tensor:
        """Read all [..., retrieval_k] positions and sum the weighted values."""
        if weights is not None and weights.shape != indices.shape:
            raise ValueError("weights must match indices")
        self.selected_slots = self.rank_slots(indices, token_mask)
        if indices.numel() == 0:
            output = self.values[0].new_zeros((*indices.shape[:-1], self.values[0].numel()))
            return output.requires_grad_(self.training and torch.is_grad_enabled())
        selected = set(self.selected_slots.tolist()) if self.training else set()
        slots, inverse = indices.unique(return_inverse=True, sorted=True)
        rows = [self.values[i] if i in selected else self.values[i].detach() for i in slots.tolist()]
        gathered = torch.stack(rows)[inverse]
        if token_mask is not None:
            # Padding occurrences use the same values and cannot train selected rows.
            gathered = torch.where(token_mask.to(indices.device).bool()[..., None, None], gathered, gathered.detach())
        if weights is not None:
            gathered = gathered * weights.detach().to(gathered).unsqueeze(-1)
        output = gathered.sum(-2)
        if self.training and torch.is_grad_enabled() and not selected:
            # A fully masked step can backpropagate without creating optimizer state.
            output.requires_grad_()
        return output


class _KITELayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.attn_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def _heads(self, tensor: Tensor) -> Tensor:
        return tensor.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)

    def read(self, hidden: Tensor, query_input: Tensor, kv: tuple[Tensor, Tensor]) -> Tensor:
        q = self._heads(self.q_proj(query_input))  # [B, heads, Q, head_dim]
        key, value = kv  # [B, heads, K, head_dim]
        first_q = key.shape[-2] - q.shape[-2]
        query_pos = torch.arange(first_q, key.shape[-2], device=q.device)
        key_pos = torch.arange(key.shape[-2], device=q.device)
        attended = F.scaled_dot_product_attention(q, key, value, query_pos[:, None] >= key_pos)
        hidden = hidden + self.o_proj(attended.transpose(1, 2).flatten(-2))
        return hidden + self.ffn(self.ffn_norm(hidden))


class _KITEPrefillerLayer(_KITELayer):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__(d_model, n_heads)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, hidden: Tensor, past: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        query_input = self.attn_norm(hidden)
        key = self._heads(self.k_proj(query_input))
        value = self._heads(self.v_proj(query_input))
        if past is not None:
            key = torch.cat((past[0], key), dim=-2)
            value = torch.cat((past[1], value), dim=-2)
        return self.read(hidden, query_input, (key, value)), (key, value)


_KITECache = tuple[tuple[Tensor, Tensor], ...]


class KITEPrefiller(nn.Module):
    """Stage-1 dense causal source for the KITE reference."""

    def __init__(self, vocab_size: int, d_model: int, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        if min(vocab_size, d_model, n_heads, n_layers) < 1 or d_model % n_heads:
            raise ValueError("KITE needs positive dimensions and d_model divisible by n_heads")
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(_KITEPrefillerLayer(d_model, n_heads) for _ in range(n_layers))
        self.output_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def encode(self, input_ids: Tensor, cache: _KITECache | None = None) -> tuple[Tensor, Tensor, _KITECache]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be [batch, nonempty sequence]")
        if cache is not None and len(cache) != len(self.layers):
            raise ValueError("cache must contain one KV pair per Prefiller layer")
        embedding = hidden = self.embedding(input_ids)
        memory = []
        for i, layer in enumerate(self.layers):
            hidden, kv = layer(hidden, None if cache is None else cache[i])
            memory.append(kv)
        return embedding, hidden, tuple(memory)

    def forward(self, input_ids: Tensor) -> Tensor:
        _, hidden, _ = self.encode(input_ids)
        return self.head(self.output_norm(hidden))


class KITEUpcycleModule(nn.Module):
    """Dense KITE/SST reference (arXiv:2609.27294, §2 and §3.2).

    Each decoder layer reads the aligned Prefiller KV and writes no cache.
    The source is a miniature dense causal model with LayerNorm and no explicit
    positional embedding. Prefill and incremental decode share the training graph.
    """

    def __init__(self, vocab_size: int, d_model: int, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self._expand(KITEPrefiller(vocab_size, d_model, n_heads, n_layers))

    @classmethod
    def from_prefiller(cls, source: KITEPrefiller) -> KITEUpcycleModule:
        """Copy a stage-1 checkpoint and seed the Decoder's query/readout/FFN."""
        if not isinstance(source, KITEPrefiller):
            raise TypeError("source must be a KITEPrefiller")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model._expand(copy.deepcopy(source))
        model.train(source.training)
        return model

    def _expand(self, prefiller: KITEPrefiller) -> None:
        self.prefiller = prefiller
        self.decoder = nn.ModuleList()
        for source in prefiller.layers:
            decoder = _KITELayer(source.q_proj.in_features, source.n_heads)
            decoder.to(source.q_proj.weight)
            source_state = source.state_dict()
            decoder.load_state_dict({name: source_state[name] for name in decoder.state_dict()})
            self.decoder.append(decoder)

    def _predict(self, embedding: Tensor, hidden: Tensor, cache: _KITECache) -> Tensor:
        def rms(x: Tensor) -> Tensor:
            values = x if x.dtype == torch.float64 else x.float()
            return (values * (values.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).to(x)

        decoded = rms(embedding) + rms(hidden)
        for layer, kv in zip(self.decoder, cache):
            decoded = layer.read(decoded, layer.attn_norm(decoded), kv)
        return self.prefiller.head(self.prefiller.output_norm(decoded))

    def forward(self, input_ids: Tensor) -> Tensor:
        return self._predict(*self.prefiller.encode(input_ids))

    def prefill(self, input_ids: Tensor) -> tuple[Tensor, _KITECache]:
        embedding, hidden, cache = self.prefiller.encode(input_ids)
        return self._predict(embedding[:, -1:], hidden[:, -1:], cache)[:, 0], cache

    def decode(self, input_ids: Tensor, cache: _KITECache) -> tuple[Tensor, _KITECache]:
        if input_ids.ndim != 2 or input_ids.shape[1] != 1:
            raise ValueError("decode expects one new token per sequence")
        embedding, hidden, cache = self.prefiller.encode(input_ids, cache)
        return self._predict(embedding, hidden, cache)[:, 0], cache


def _adapter_svd(tensor: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    work = tensor if tensor.dtype in (torch.float32, torch.float64) else tensor.float()
    u, s, vh = torch.linalg.svd(work, full_matrices=False)
    return u, s, vh


class PiSSA(LoRALinear):
    """Adapt the leading components of the pretrained weight SVD (arXiv:2404.02948)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0):
        if not 1 <= rank <= min(base_linear.weight.shape) or alpha <= 0 or not math.isfinite(alpha):
            raise ValueError("rank must fit the matrix and alpha must be positive and finite")
        super().__init__(copy.deepcopy(base_linear), rank, alpha)
        with torch.no_grad():
            left, singular, right = _adapter_svd(self.base.weight)
            scale = (singular[:rank] / self.scaling).sqrt()
            self.lora_A.copy_(scale[:, None] * right[:rank])
            self.lora_B.copy_(left[:, :rank] * scale)
            self.base.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))


class LoRA_GA(LoRALinear):
    """Gradient-SVD initialization with the initial adapter cancelled in the base."""

    def __init__(
        self, base_linear: nn.Linear, weight_gradient: Tensor, rank: int = 4, alpha: float = 8.0, gamma: float = 16.0
    ):
        if weight_gradient.shape != base_linear.weight.shape or not torch.isfinite(weight_gradient).all():
            raise ValueError("weight_gradient must be finite and have the base weight shape")
        if not 1 <= 2 * rank <= min(weight_gradient.shape):
            raise ValueError("twice the rank must fit the gradient matrix")
        if not (alpha > 0 and gamma > 0 and math.isfinite(alpha) and math.isfinite(gamma)):
            raise ValueError("alpha and gamma must be positive and finite")
        super().__init__(copy.deepcopy(base_linear), rank, alpha, rslora=True)
        with torch.no_grad():
            left, _, right = _adapter_svd(weight_gradient.detach())
            scale = self.out_features**0.25 / math.sqrt(gamma)
            self.lora_A.copy_(scale * right[:rank])
            self.lora_B.copy_(scale * left[:, rank : 2 * rank])
            self.base.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))


class OFTv2(nn.Module):
    """Input-side blockwise Cayley rotation (arXiv:2506.19847).

    `neumann_order` is retained for compatibility with existing callers.
    """

    def __init__(self, base_linear: nn.Linear, block_size: int = 4, neumann_order: int = 5):
        super().__init__()
        if block_size < 2 or base_linear.in_features % block_size or neumann_order < 1:
            raise ValueError("OFTv2 requires divisible input blocks and positive Neumann order")
        self.base = copy.deepcopy(base_linear).requires_grad_(False)
        self.block_size = block_size
        self.neumann_order = neumann_order
        row, col = torch.triu_indices(block_size, block_size, offset=1, device=base_linear.weight.device)
        self.register_buffer("_row", row, persistent=False)
        self.register_buffer("_col", col, persistent=False)
        self.rotation = nn.Parameter(base_linear.weight.new_zeros(base_linear.in_features // block_size, row.numel()))

    def forward(self, x: Tensor) -> Tensor:
        skew = self.rotation.new_zeros(self.rotation.shape[0], self.block_size, self.block_size)
        skew[:, self._row, self._col] = self.rotation
        # The stored coefficients parameterize -S in the original Neumann series.
        skew = (skew.transpose(-2, -1) - skew).to(torch.promote_types(x.dtype, torch.float32))
        identity = torch.eye(self.block_size, dtype=skew.dtype, device=skew.device)
        rotation = torch.linalg.solve(identity + skew, identity - skew)
        blocks = x.unflatten(-1, (-1, self.block_size))
        rotated = torch.einsum("...bi,bji->...bj", blocks, rotation.to(blocks))
        return self.base(rotated.flatten(-2))


class ReLoRA(LoRALinear):
    """Low-rank adapter with caller-scheduled merge and optimizer restart."""

    @torch.no_grad()
    def merge_and_reset(self, optimizer: torch.optim.Optimizer) -> None:
        """Preserve the effective weight and reset both adapter optimizer states."""
        self.base.weight.copy_(self.weight)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B.zero_()
        for param in (self.lora_A, self.lora_B):
            param.grad = None
            optimizer.state.pop(param, None)


class ESFT:
    """Select and unfreeze task-relevant routed experts (EMNLP 2024, §3.2)."""

    @staticmethod
    def select(
        route_weights: Tensor, threshold: float, *, mode: str = "gate", token_mask: Tensor | None = None
    ) -> Tensor:
        """Select the smallest top relevance prefix covering threshold mass.

        Route weights contain zeros for unselected experts. Supply [batch, time,
        experts] for per-example averages, or [time, experts] for one example.
        """
        if not 0 < threshold <= 1 or mode not in {"gate", "token"}:
            raise ValueError("expected threshold in (0, 1] and gate or token mode")
        if route_weights.ndim not in (2, 3) or not torch.isfinite(route_weights).all() or (route_weights < 0).any():
            raise ValueError("route_weights must be finite, nonnegative token-by-expert scores")
        relevance = route_weights.detach().double() if mode == "gate" else route_weights.gt(0).double()
        mask = torch.ones_like(relevance[..., 0], dtype=torch.bool) if token_mask is None else token_mask
        if mask.shape != relevance.shape[:-1]:
            raise ValueError("token_mask must match token dimensions")
        mask = mask.to(device=relevance.device, dtype=torch.bool)
        counts = mask.sum(-1)
        per_example = (relevance * mask.unsqueeze(-1)).sum(-2) / counts.clamp_min(1).unsqueeze(-1)
        scores = per_example.reshape(-1, relevance.shape[-1]).sum(0)
        ranked = scores.argsort(descending=True, stable=True)
        ranked = ranked[scores[ranked] > 0]
        if ranked.numel() == 0:
            raise ValueError("at least one routed token is required")
        mass = scores[ranked].cumsum(0)
        covered = (mass < threshold * mass[-1]).sum().item()
        return ranked[: covered + 1]

    @classmethod
    def apply(
        cls,
        model: nn.Module,
        routes: Mapping[str, Tensor],
        threshold: float,
        *,
        mode: str = "gate",
        token_masks: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Freeze the model and enable selected experts under named MoE layers.

        Each named layer must expose a ModuleList at experts. The routes' final
        axis must follow that list. Configure the optimizer after selection.
        """
        if not routes:
            raise ValueError("at least one named MoE layer is required")
        selections = {}
        modules = {}
        for name, route in routes.items():
            layer = model.get_submodule(name)
            experts = getattr(layer, "experts", None)
            if not isinstance(experts, nn.ModuleList) or route.ndim < 2 or route.shape[-1] != len(experts):
                raise ValueError(f"route scores must match the experts at layer {name!r}")
            mask = None if token_masks is None else token_masks.get(name)
            selections[name] = cls.select(route, threshold, mode=mode, token_mask=mask)
            modules[name] = experts
        model.requires_grad_(False)
        for param in model.parameters():
            param.grad = None
        for name, ids in selections.items():
            for expert_id in ids.tolist():
                modules[name][expert_id].requires_grad_(True)
        return selections


class FisherMaskSFT:
    """Fit a fixed global top-Fisher mask from individual example NLLs."""

    def __init__(self, model: nn.Module, example_losses: Tensor, density: float):
        if example_losses.ndim != 1 or not example_losses.numel() or not 0 < density <= 1:
            raise ValueError("provide individual example losses and density in (0, 1]")
        self.params = {name: param for name, param in model.named_parameters() if param.requires_grad}
        if not self.params:
            raise ValueError("the model has no trainable parameters")
        if not torch.isfinite(example_losses).all():
            raise ValueError("example_losses must be finite")
        params = tuple(self.params.values())
        scores = [torch.zeros_like(param, dtype=torch.float64) for param in params]
        for i, loss in enumerate(example_losses.unbind()):
            gradients = torch.autograd.grad(
                loss, params, allow_unused=True, retain_graph=i + 1 < example_losses.numel()
            )
            for score, grad in zip(scores, gradients):
                if grad is not None:
                    score.add_(grad.detach().double().square())
        flat = torch.cat([score.flatten().cpu() for score in scores])
        if not torch.isfinite(flat).all():
            raise ValueError("empirical Fisher scores must be finite")
        chosen = flat.argsort(descending=True, stable=True)[: math.ceil(density * flat.numel())]
        active = torch.zeros_like(flat, dtype=torch.bool)
        active[chosen] = True
        self.masks = {
            name: mask.reshape(param.shape).to(param.device)
            for (name, param), mask in zip(self.params.items(), active.split([p.numel() for p in params]))
        }

    def mask_gradients(self) -> None:
        for name, param in self.params.items():
            mask = self.masks[name]
            if not mask.any():
                param.grad = None
            elif param.grad is not None:
                param.grad.masked_fill_(~mask, 0)

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """Apply a dense SGD/Adam(W) step while protecting unselected coordinates."""
        self.mask_gradients()
        frozen = []
        for name, param in self.params.items():
            mask = ~self.masks[name]
            if param.grad is None or not mask.any():
                continue
            state = {
                key: value[mask].clone()
                for key, value in optimizer.state.get(param, {}).items()
                if isinstance(value, Tensor) and value.ndim > 0 and value.shape == param.shape
            }
            frozen.append((param, mask, param[mask].clone(), state))
        try:
            optimizer.step()
        finally:
            for param, mask, values, state in frozen:
                param[mask] = values
                for key, value in optimizer.state.get(param, {}).items():
                    if isinstance(value, Tensor) and value.ndim > 0 and value.shape == param.shape:
                        value[mask] = state.get(key, 0)


class TaskArithmetic:
    """Combine signed task vectors relative to one pretrained checkpoint."""

    @staticmethod
    def merge(
        base: Mapping[str, Tensor], tuned: Sequence[Mapping[str, Tensor]], coefficients: Sequence[float] | None = None
    ) -> dict[str, Tensor]:
        coeffs = [1.0] * len(tuned) if coefficients is None else list(coefficients)
        if not tuned or len(coeffs) != len(tuned) or not all(math.isfinite(w) for w in coeffs):
            raise ValueError("expected tuned checkpoints and one finite coefficient per checkpoint")
        if any(set(checkpoint) != set(base) for checkpoint in tuned):
            raise ValueError("all checkpoint keys must match the base")
        result = {}
        for name, source in base.items():
            values = [checkpoint[name] for checkpoint in tuned]
            if source.is_complex() or any(v.shape != source.shape or v.dtype != source.dtype for v in values):
                raise ValueError(f"incompatible checkpoint tensor {name!r}")
            if source.is_floating_point():
                reference = source.detach().double()
                combined = reference.clone()
                for weight, value in zip(coeffs, values):
                    combined.add_(value.detach().to(reference) - reference, alpha=weight)
                result[name] = combined.to(source)
            else:
                if any(not torch.equal(value.to(source.device), source) for value in values):
                    raise ValueError(f"nonfloating buffer differs from base at {name!r}")
                result[name] = source.detach().clone()
        return result


class ShadowFT:
    """Graft a paired base model's fine-tuning delta onto its instruct variant."""

    @staticmethod
    def merge(
        base: Mapping[str, Tensor],
        tuned_base: Mapping[str, Tensor],
        instruct: Mapping[str, Tensor],
        strength: float = 1.0,
    ) -> dict[str, Tensor]:
        # The two task vectors share the original base. The experiment owns base tuning.
        return TaskArithmetic.merge(base, (instruct, tuned_base), (1.0, strength))


class GreedyModelSoups:
    """Select a uniform soup by held-out score (Wortsman et al., ICML 2022)."""

    @staticmethod
    def merge(
        checkpoints: Sequence[Mapping[str, Tensor]], evaluate: Callable[[Mapping[str, Tensor]], float]
    ) -> tuple[dict[str, Tensor], list[int]]:
        if not checkpoints:
            raise ValueError("at least one checkpoint is required")

        def score(checkpoint: Mapping[str, Tensor]) -> float:
            value = float(evaluate(checkpoint))
            if not math.isfinite(value):
                raise ValueError("validation scores must be finite")
            return value

        scores = [score(checkpoint) for checkpoint in checkpoints]
        order = sorted(range(len(checkpoints)), key=scores.__getitem__, reverse=True)
        selected = [order[0]]
        best = scores[order[0]]
        soup = {name: value.detach().clone() for name, value in checkpoints[order[0]].items()}
        for index in order[1:]:
            candidate = merge_models([checkpoints[i] for i in (*selected, index)])
            candidate_score = score(candidate)
            if candidate_score >= best:
                selected.append(index)
                best, soup = candidate_score, candidate
        return soup, selected


def _maximum_assignment(scores: Tensor) -> Tensor:
    """Exact square assignment via successive shortest augmenting paths."""
    if not torch.isfinite(scores).all():
        raise ValueError("assignment scores must be finite")
    cost = (-scores.detach()).tolist()
    size = len(cost)
    row_potential = [0.0] * (size + 1)
    col_potential = [0.0] * (size + 1)
    matched_row = [0] * (size + 1)
    previous = [0] * (size + 1)
    for row in range(1, size + 1):
        matched_row[0] = row
        reduced = [math.inf] * (size + 1)
        visited = [False] * (size + 1)
        col = 0
        for _ in range(size):
            visited[col] = True
            match = matched_row[col]
            delta, next_col = math.inf, 0
            for candidate in range(1, size + 1):
                if visited[candidate]:
                    continue
                distance = cost[match - 1][candidate - 1] - row_potential[match] - col_potential[candidate]
                if distance < reduced[candidate]:
                    reduced[candidate], previous[candidate] = distance, col
                if reduced[candidate] < delta:
                    delta, next_col = reduced[candidate], candidate
            for candidate in range(size + 1):
                if visited[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    col_potential[candidate] -= delta
                else:
                    reduced[candidate] -= delta
            col = next_col
            if matched_row[col] == 0:
                break
        else:
            raise RuntimeError("assignment search exhausted the available columns")
        for _ in range(size):
            if col == 0:
                break
            prior = previous[col]
            matched_row[col] = matched_row[prior]
            col = prior
        if col:
            raise RuntimeError("assignment path did not reach its starting column")
    assignment = torch.empty(size, dtype=torch.long)
    for col in range(1, size + 1):
        assignment[matched_row[col] - 1] = col - 1
    return assignment


class C2M3_CycleAlign:
    """Align multiple checkpoints in a common neuron basis before averaging.

    Each permutation label identifies a coupled set of state-dict axes. For a
    two-layer MLP the hidden label belongs on the first weight's output axis,
    first bias, and second weight's input axis. This CPU Frank-Wolfe reference
    uses the first model to fix the basis, initializes with slice matching,
    and uses a finite-grid line search.
    """

    def __init__(self, axes: Mapping[str, Sequence[str | None]], max_steps: int = 32):
        if not axes or max_steps < 1:
            raise ValueError("provide permutation axes and a positive iteration budget")
        self.axes = {name: tuple(labels) for name, labels in axes.items()}
        self.max_steps = max_steps

    @staticmethod
    def _map_tensor(tensor: Tensor, labels: Sequence[str | None], maps: Mapping[str, Tensor]) -> Tensor:
        for dim, label in enumerate(labels):
            if label is not None:
                axis_first = tensor.movedim(dim, 0)
                aligned = maps[label] @ axis_first.reshape(axis_first.shape[0], -1)
                tensor = aligned.reshape_as(axis_first).movedim(0, dim)
        return tensor

    @torch.enable_grad()
    def align(self, checkpoints: Sequence[Mapping[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Return each checkpoint's universe-to-source permutation indices."""
        if len(checkpoints) < 2:
            raise ValueError("cycle alignment requires at least two checkpoints")
        first = checkpoints[0]
        if not self.axes.keys() <= first.keys() or any(state.keys() != first.keys() for state in checkpoints):
            raise ValueError("checkpoint keys must agree and contain the permutation spec")
        sizes: dict[str, int] = {}
        selected: dict[str, tuple[str | None, ...]] = {}
        for name, labels in self.axes.items():
            ref = first[name]
            if len(labels) != ref.ndim or not ref.is_floating_point():
                raise ValueError(f"permutation spec must name axes of a floating tensor: {name!r}")
            if any(state[name].shape != ref.shape or state[name].dtype != ref.dtype for state in checkpoints):
                raise ValueError(f"incompatible tensor {name!r}")
            if all(label is None for label in labels):
                continue
            selected[name] = labels
            for size, label in zip(ref.shape, labels):
                if label is not None and (size < 1 or sizes.setdefault(label, size) != size):
                    raise ValueError(f"permutation label {label!r} has inconsistent axis size")
        if not sizes:
            raise ValueError("permutation spec must contain at least one label")
        work = [
            {name: state[name].detach().to(device="cpu", dtype=torch.float64) for name in selected}
            for state in checkpoints
        ]
        if any(not torch.isfinite(value).all() for state in work for value in state.values()):
            raise ValueError("permuted checkpoint tensors must be finite")

        # A common scale keeps the squared objective finite and preserves relative tensor weights.
        scale = (
            max((float(value.abs().amax()) for state in work for value in state.values() if value.numel()), default=0.0)
            or 1.0
        )
        work = [{name: value / scale for name, value in state.items()} for state in work]
        identity = {label: torch.eye(size, dtype=torch.float64) for label, size in sizes.items()}
        relaxed = [[matrix.clone() for matrix in identity.values()] for _ in work[1:]]

        def objective(variables: list[list[Tensor]]) -> Tensor:
            maps = [identity] + [dict(zip(sizes, tensors)) for tensors in variables]
            pairwise = torch.zeros((), dtype=torch.float64)
            for name, labels in selected.items():
                tensors = [self._map_tensor(state[name], labels, mapping) for state, mapping in zip(work, maps)]
                # Squaring the sum and removing self terms counts each distinct pair twice.
                total = sum(tensors)
                pairwise = pairwise + (total.square().sum() - sum(t.square().sum() for t in tensors)) / 2
            return pairwise

        def vertex(ref: Tensor, scores: Tensor) -> Tensor:
            permutation = _maximum_assignment(scores)
            return torch.zeros_like(ref).scatter_(1, permutation.reshape(-1, 1), 1)

        # Sorting each axis slice gives a warm start invariant to permutations
        # of the other axes. The objective still fits all tensors jointly.
        signatures: list[dict[str, list[Tensor]]] = [{label: [] for label in sizes} for _ in work]
        for name, labels in selected.items():
            for axis, label in enumerate(labels):
                if label is not None:
                    for state, signature in zip(work, signatures):
                        slices = state[name].movedim(axis, 0).reshape(sizes[label], -1)
                        signature[label].append(slices.sort(dim=-1).values)

        def unit_features(slices: list[Tensor]) -> Tensor:
            features = torch.cat(slices, dim=1)
            if features.shape[1] == 0:
                return features
            peak = features.abs().amax(1, keepdim=True)
            scaled = features / torch.where(peak > 0, peak, 1.0)
            norm = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
            return scaled / torch.where(norm > 0, norm, 1.0)

        for col, label in enumerate(sizes):
            first_features = unit_features(signatures[0][label])
            for row, signature in zip(relaxed, signatures[1:]):
                row[col] = vertex(identity[label], first_features @ unit_features(signature[label]).T)
        best_discrete = relaxed
        best_value = float(objective(relaxed))

        for _ in range(self.max_steps):
            variables = [[matrix.detach().requires_grad_() for matrix in row] for row in relaxed]
            value = objective(variables)
            gradients = iter(torch.autograd.grad(value, [matrix for row in variables for matrix in row]))
            target = [[vertex(matrix, next(gradients)) for matrix in row] for row in relaxed]
            old_value = float(value.detach())
            next_relaxed = relaxed
            next_value = old_value
            for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = [
                    [a.lerp(b, step) for a, b in zip(row, destination)] for row, destination in zip(relaxed, target)
                ]
                trial_value = float(objective(trial))
                if trial_value > next_value:
                    next_value, next_relaxed = trial_value, trial
            rounded = [[vertex(matrix, matrix) for matrix in row] for row in next_relaxed]
            for trial in (target, rounded):
                trial_value = float(objective(trial))
                if trial_value > best_value:
                    best_value, best_discrete = trial_value, trial
            if next_value <= old_value + 1e-12:
                break
            relaxed = next_relaxed
        return [
            {label: matrix.argmax(-1) for label, matrix in mapping.items()}
            for mapping in [identity] + [dict(zip(sizes, row)) for row in best_discrete]
        ]

    def merge(self, checkpoints: Sequence[Mapping[str, Tensor]]) -> dict[str, Tensor]:
        aligned = []
        for checkpoint, indices in zip(checkpoints, self.align(checkpoints)):
            state = {}
            for name, tensor in checkpoint.items():
                for axis, label in enumerate(self.axes.get(name, ())):
                    if label is not None:
                        tensor = tensor.index_select(axis, indices[label].to(tensor.device))
                state[name] = tensor
            aligned.append(state)
        return merge_models(aligned)
