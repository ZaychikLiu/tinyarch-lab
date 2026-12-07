"""Diffusion objectives and small, inspectable decoding mechanisms.

The samplers accept model callbacks and exercise decoding policy on CPU.
D2F and Jacobi Forcing expose state in their traces without requiring a
particular KV cache or parallel verification kernel.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .diffusion import _diffusion_time


def _boolean_mask(mask: Tensor, ids: Tensor) -> Tensor:
    if mask.dtype != torch.bool or mask.shape != ids.shape or mask.device != ids.device:
        raise ValueError("mask must be boolean and match the tokens' shape and device")
    return mask


def reweighted_variational_dlm_loss(
    logits: Tensor,
    targets: Tensor,
    corrupted_mask: Tensor,
    t,
    *,
    weight=1.0,
    proposal_density=1.0,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Linear mask schedule from arXiv:2511.19664 §5.1, in nats per valid token.

    Inputs are [batch, length, vocab] and [batch, length]. Weight and
    proposal density may be scalars, per-example/token values, or functions
    of time. The density is relative to uniform time, with positive support
    throughout (0, 1]. Monotonicity is checked at the supplied times.
    """
    if targets.ndim != 2 or logits.shape[:-1] != targets.shape:
        raise ValueError("expected logits [batch, length, vocab] and targets [batch, length]")
    valid = targets.ne(-100)
    if valid_mask is not None:
        valid &= _boolean_mask(valid_mask, targets)
    masked = _boolean_mask(corrupted_mask, targets) & valid
    time = _diffusion_time(t, targets)

    def at_time(value):
        value = torch.as_tensor(value(time) if callable(value) else value, device=time.device, dtype=time.dtype)
        return torch.broadcast_to(value[:, None] if value.ndim == 1 else value, targets.shape)

    weights = at_time(weight)
    density = at_time(proposal_density)
    if bool((~weights.isfinite() | (weights < 0)).any()):
        raise ValueError("weights must be finite and nonnegative")
    if bool((~density.isfinite() | (density <= 0)).any()):
        raise ValueError("proposal density must be finite and strictly positive")
    times, order = torch.broadcast_to(time, targets.shape).flatten().sort()
    ordered = weights.flatten()[order]
    if bool(((ordered[1:] < ordered[:-1]) | ((times[1:] == times[:-1]) & (ordered[1:] != ordered[:-1]))).any()):
        raise ValueError("weight must be a nondecreasing function of time")
    masked_logits = torch.where(masked[..., None], logits.float(), 0.0)
    ce = F.cross_entropy(masked_logits.transpose(1, 2), targets.masked_fill(~masked, -100), reduction="none")
    ratio = torch.where(masked, weights, 0.0) / torch.where(masked, density, 1.0)
    return ((ce / time) * ratio).sum() / valid.sum().clamp_min(1)


def _probs(logits: Tensor, mask_id: int, temperature: float, pad_id: int | None = None) -> Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    blocked = [mask_id] if pad_id is None else [mask_id, pad_id]
    if any(not 0 <= token < logits.size(-1) for token in blocked):
        raise ValueError("mask and pad token IDs must be inside the vocabulary")
    scores = logits.float() / temperature
    scores[..., blocked] = -torch.inf
    probabilities = scores.softmax(-1)
    if not bool(probabilities.isfinite().all()):
        raise ValueError("each position needs at least one valid prediction")
    return probabilities


def _logits(output) -> Tensor:
    return output if isinstance(output, Tensor) else output["logits"]


@dataclass(frozen=True)
class CorrectorSampler:
    """Predict with MaskedDiffusionLM.sample, then revise low-confidence editable tokens."""

    corrections: int = 0
    remask_fraction: float = 0.25

    def __post_init__(self):
        if self.corrections < 0 or not 0 < self.remask_fraction <= 1:
            raise ValueError("corrections must be nonnegative and remask_fraction in (0, 1]")

    @torch.no_grad()
    def sample(
        self,
        model,
        input_ids: Tensor,
        *,
        editable_mask: Tensor | None = None,
        steps: int = 8,
        temperature: float = 1.0,
        generator=None,
    ) -> Tensor:
        mask_id = model.mask_token_id
        editable = input_ids.eq(mask_id) if editable_mask is None else _boolean_mask(editable_mask, input_ids)
        start = input_ids.masked_fill(editable, mask_id)
        tokens = model.sample(input_ids=start, steps=steps, temperature=temperature, generator=generator)
        tokens = torch.where(editable, tokens, input_ids)
        if self.corrections == 0 or not bool(editable.any()):
            return tokens
        counts = (editable.sum(-1) * self.remask_fraction).ceil().long()
        was_training = model.training
        model.eval()
        try:
            for _ in range(self.corrections):
                probabilities = _probs(
                    _logits(model(tokens)), mask_id, temperature, getattr(model, "pad_token_id", None)
                )
                indices = tokens.masked_fill(~editable, 0)
                confidence = probabilities.gather(-1, indices[..., None]).squeeze(-1)
                ranks = confidence.masked_fill(~editable, torch.inf).argsort(stable=True).argsort()
                remask = (ranks < counts[:, None]) & editable
                revised = model.sample(
                    input_ids=tokens.masked_fill(remask, mask_id),
                    steps=steps,
                    temperature=temperature,
                    generator=generator,
                )
                tokens = torch.where(remask, revised, tokens)
        finally:
            model.train(was_training)
        return tokens


@dataclass(frozen=True)
class AdaptiveParallelDecoding:
    """APD Algorithm 1 (arXiv:2506.00413), with an injected conditional scorer."""

    R: float = 0.5

    def __post_init__(self):
        if not 0 <= self.R <= 1:
            raise ValueError("R must be in [0, 1]")

    @torch.no_grad()
    def step(
        self, marginal_logits: Tensor, ar_logits, *, gumbels: Tensor | None = None, generator=None
    ) -> tuple[Tensor, Tensor]:
        """Return draft [batch, time] and accepted lengths [batch].

        The AR callback receives the draft and returns logits conditioned on
        the committed prefix and earlier draft tokens. Precomputed aligned
        conditional logits are also accepted.
        """
        if marginal_logits.ndim != 3 or not all(marginal_logits.shape):
            raise ValueError("expected nonempty marginal logits [batch, time, vocab]")
        if not marginal_logits.is_floating_point() or bool(
            (marginal_logits.isnan() | marginal_logits.isposinf()).any() or (~marginal_logits.isfinite().any(-1)).any()
        ):
            raise ValueError("each marginal row needs finite support and may only exclude tokens with -inf")
        if gumbels is None:
            gumbels = -torch.empty_like(marginal_logits).exponential_(generator=generator).log()
        if gumbels.shape != marginal_logits.shape or not bool(gumbels.isfinite().all()):
            raise ValueError("expected finite shared Gumbels matching marginal logits")
        draft = (marginal_logits + gumbels).argmax(-1)
        conditional = ar_logits(draft) if callable(ar_logits) else ar_logits
        if conditional.shape != marginal_logits.shape:
            raise ValueError("conditional and marginal logits must share shape")
        product = marginal_logits if self.R == 1 else conditional
        if 0 < self.R < 1:
            product = self.R * marginal_logits + (1 - self.R) * conditional
        if bool((product.isnan() | product.isposinf()).any() or (~product.isfinite().any(-1)).any()):
            raise ValueError("each product-logit row needs finite support")
        target = (product + gumbels).argmax(-1)
        # The first position is always sampled from the diffusion marginal.
        accepted = 1 + (draft[:, 1:] == target[:, 1:]).cumprod(-1).sum(-1)
        return draft, accepted

    @torch.no_grad()
    def sample(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        marginal,
        conditional,
        *,
        eos_token_id: int | None = None,
        generator=None,
    ) -> Tensor:
        """Decode one [1, length] prompt with variable acceptance per call."""
        _single_prompt(prompt, max_new_tokens)
        tokens = prompt.clone()
        limit = prompt.size(1) + max_new_tokens
        while tokens.size(1) < limit:
            remaining = limit - tokens.size(1)
            logits = _logits(marginal(tokens, remaining))
            if logits.shape[:2] != (1, remaining):
                raise ValueError("marginal must score every remaining position")
            draft, count = self.step(
                logits,
                lambda ids, _tokens=tokens: _logits(conditional(_tokens, ids)),
                generator=generator,
            )
            tokens = torch.cat((tokens, draft[:, : int(count[0])]), dim=1)
            end = _eos_end(tokens, prompt.size(1), eos_token_id)
            if end is not None:
                return tokens[:, :end]
        return tokens


def _single_prompt(prompt: Tensor, limit: int):
    if prompt.ndim != 2 or prompt.size(0) != 1 or prompt.dtype != torch.long or limit < 0:
        raise ValueError("expected a long [1, length] prompt and nonnegative generation limit")


def _eos_end(tokens: Tensor, start: int, eos_id: int | None) -> int | None:
    if eos_id is not None:
        hits = tokens[0, start:].eq(eos_id).nonzero()
        if hits.numel():
            return start + int(hits[0, 0]) + 1
    return None


def _confirm(probs: Tensor, missing: Tensor, threshold: float, force: bool) -> tuple[Tensor, Tensor]:
    confidence, proposed = probs.max(-1)
    selected = missing & (confidence > threshold)
    if force and bool(missing.any()) and not bool(selected.any()):
        selected[confidence.masked_fill(~missing, -torch.inf).argmax()] = True
    return selected, proposed


@dataclass(frozen=True)
class D2F_PipelineScheduler:
    """Overlapping blocks with semi/full activation as in arXiv:2508.09192 §4.3."""

    block_size: int = 16
    tau_add: float = 0.1
    tau_act: float = 0.95
    tau_conf: float = 0.9

    def __post_init__(self):
        if self.block_size < 1 or not (0 <= self.tau_add <= self.tau_act <= 1 and 0 <= self.tau_conf <= 1):
            raise ValueError("invalid block size or pipeline thresholds")

    @torch.no_grad()
    def sample(
        self,
        denoise,
        prompt: Tensor,
        max_new_tokens: int,
        *,
        mask_token_id: int,
        eos_token_id: int | None = None,
        temperature: float = 1.0,
        complete_eos_block: bool = False,
    ) -> tuple[Tensor, list[dict]]:
        """Return a greedy completion including prompt and a per-forward block trace."""
        _single_prompt(prompt, max_new_tokens)
        if mask_token_id == eos_token_id:
            raise ValueError("EOS and mask token must differ")
        start = prompt.size(1)
        limit = start + max_new_tokens
        tokens = prompt.clone()
        blocks: list[slice] = []
        trace: list[dict[str, Any]] = []
        while True:
            eos_end = _eos_end(tokens, start, eos_token_id)
            if eos_end is not None:
                finish = eos_end
                if complete_eos_block:
                    finish = next(block.stop for block in blocks if block.stop >= eos_end)
                if not bool(tokens[:, start:finish].eq(mask_token_id).any()):
                    return tokens[:, :eos_end], trace

            def progress(block, cur_tokens):
                return float(cur_tokens[0, block].ne(mask_token_id).float().mean())

            if (
                tokens.size(1) < limit
                and eos_end is None
                and (not blocks or progress(blocks[-1], tokens) >= self.tau_add)
            ):
                left = tokens.size(1)
                width = min(self.block_size, limit - left)
                tokens = torch.cat((tokens, tokens.new_full((1, width), mask_token_id)), dim=1)
                blocks.append(slice(left, left + width))
            active = [i for i, block in enumerate(blocks) if progress(block, tokens) < 1]
            if not active:
                return tokens, trace
            full = [i for i in active if i == 0 or progress(blocks[i - 1], tokens) >= self.tau_act]
            probs = _probs(_logits(denoise(tokens)), mask_token_id, temperature)
            counts = {}
            for i in active:
                part = tokens[0, blocks[i]]
                take, proposed = _confirm(probs[0, blocks[i]], part.eq(mask_token_id), self.tau_conf, i in full)
                part[take] = proposed[take]
                counts[i] = int(take.sum())
            trace.append(
                {
                    "full": tuple(full),
                    "semi": tuple(i for i in active if i not in full),
                    "confirmed": counts,
                    "canvas_length": tokens.size(1),
                }
            )


@dataclass(frozen=True)
class JacobiForcing_Recycle:
    """Greedy causal verification with overlapping draft blocks and an n-gram pool."""

    block_size: int = 4
    blocks: int = 2
    pool_size: int = 64

    def __post_init__(self):
        if self.block_size < 1 or self.blocks < 1 or self.pool_size < 0:
            raise ValueError("need positive block size and block count and nonnegative pool size")

    @torch.no_grad()
    def sample(
        self, verify, prompt: Tensor, max_new_tokens: int, *, draft_token_id: int, eos_token_id: int | None = None
    ) -> tuple[Tensor, list[dict]]:
        """verify(prefix, drafts) returns greedy next IDs aligned to each draft position.

        drafts is [branches, lookahead] and predictions must be causal in the
        draft: prediction i depends only on prefix and draft[:i].
        """
        _single_prompt(prompt, max_new_tokens)
        tokens = prompt.clone()
        pool: deque[tuple[int, ...]] = deque(maxlen=self.pool_size)
        draft = tokens.new_empty((0,))
        remaining = max_new_tokens
        trace: list[dict[str, Any]] = []
        while remaining:
            width = min(self.block_size * self.blocks, remaining)
            fill = tokens.new_full((width - draft.numel(),), draft_token_id)
            draft = torch.cat((draft, fill))
            active = min(self.block_size, width)
            candidates = [tuple(draft.tolist())]
            if tokens.numel():
                last = int(tokens[0, -1])
                for gram in pool:
                    if gram[0] == last:
                        tail = gram[1 : width + 1]
                        candidate = tail + candidates[0][len(tail) :]
                        if candidate not in candidates:
                            candidates.append(candidate)
            proposals = tokens.new_tensor(candidates)
            predictions = verify(tokens, proposals)
            if predictions.shape != proposals.shape or predictions.dtype != torch.long:
                raise ValueError("verify must return greedy token IDs matching drafts")

            matches = proposals[:, :active].eq(predictions[:, :active]).cumprod(-1).sum(-1)
            branch = int(matches.argmax())
            matched = int(matches[branch])
            accepted = min(matched + 1, active)
            chosen = predictions[branch]
            tokens = torch.cat((tokens, chosen[None, :accepted]), dim=1)
            trace.append({"candidates": len(candidates), "branch": branch, "accepted": accepted, "lookahead": width})
            end = _eos_end(tokens, prompt.size(1), eos_token_id)
            if end is not None:
                return tokens[:, :end], trace
            # Pseudo-active predictions seed the next round and get verified
            # again after their preceding context has been committed.
            draft = chosen[accepted:]
            if self.pool_size:
                for row in predictions.tolist():
                    for i in range(max(0, accepted - 1), width - 1):
                        pool.append(tuple(row[i : i + self.block_size + 1]))
            remaining -= accepted
        return tokens, trace


@dataclass(frozen=True)
class LetEOSLead_DLM:
    """Always mask response EOS at training; grow the decoding canvas by blocks."""

    mask_token_id: int
    eos_token_id: int
    block_size: int = 64
    confidence_threshold: float = 0.9

    def __post_init__(self):
        if self.mask_token_id == self.eos_token_id or self.block_size < 1 or not 0 <= self.confidence_threshold <= 1:
            raise ValueError("need distinct EOS and mask IDs, positive blocks and threshold in [0, 1]")

    def corrupt(
        self, clean: Tensor, t, *, editable_mask: Tensor | None = None, generator=None
    ) -> tuple[Tensor, Tensor]:
        time = _diffusion_time(t, clean, allow_zero=True)
        editable = editable_mask if editable_mask is not None else clean.ne(-100)
        editable = _boolean_mask(editable, clean) & clean.ne(-100)
        random = torch.rand(clean.shape, device=clean.device, generator=generator)
        corrupted = editable & (clean.eq(self.eos_token_id) | (random < time))
        return clean.masked_fill(corrupted, self.mask_token_id), corrupted

    @torch.no_grad()
    def sample(self, denoise, prompt: Tensor, max_new_tokens: int, *, temperature: float = 1.0) -> Tensor:
        # Both decoders confirm by confidence. Full activation plus an
        # addition threshold of one enforces serial canvas growth.
        scheduler = D2F_PipelineScheduler(self.block_size, 1.0, 1.0, self.confidence_threshold)
        tokens, _ = scheduler.sample(
            denoise,
            prompt,
            max_new_tokens,
            mask_token_id=self.mask_token_id,
            eos_token_id=self.eos_token_id,
            temperature=temperature,
            complete_eos_block=True,
        )
        return tokens


@dataclass(frozen=True)
class FourierSampler_DLM:
    """Sequence-axis sliding rFFT passband and adaptive priority (arXiv:2601.23182)."""

    bandwidth: float = 0.4
    beta_min: float = 0.0
    beta_max: float = 0.6
    history_size: int = 20

    def __post_init__(self):
        if not 0 < self.bandwidth <= 1 or not 0 <= self.beta_min <= self.beta_max < math.inf or self.history_size < 1:
            raise ValueError("invalid spectral bandwidth, weights or history size")

    def filter(self, hidden: Tensor, step: int, steps: int) -> Tensor:
        """Filter [batch, length, hidden] features. Full bandwidth is identity."""
        if hidden.ndim != 3 or hidden.size(1) == 0 or not 0 <= step < steps:
            raise ValueError("expected [batch, length, hidden] and 0 <= step < steps")
        if self.bandwidth == 1:
            return hidden
        spectrum = torch.fft.rfft(hidden.float() if hidden.dtype in (torch.float16, torch.bfloat16) else hidden, dim=1)
        bins = spectrum.size(1)
        width = max(1, int(self.bandwidth * bins))
        offset = step * (bins - width) // max(1, steps - 1)
        frequencies = torch.arange(bins, device=hidden.device)
        band = (frequencies >= offset) & (frequencies < offset + width)
        return torch.fft.irfft(spectrum * band[None, :, None], n=hidden.size(1), dim=1).to(hidden.dtype)

    @torch.no_grad()
    def sample(
        self, denoise, input_ids: Tensor, *, mask_token_id: int, steps: int, temperature: float = 1.0, generator=None
    ) -> Tensor:
        """Denoise with a callback returning (logits, hidden), both [B,L,*].

        The identity window disables spectral guidance for a paired
        confidence-only control using the same draws and reveal schedule.
        """
        if input_ids.ndim != 2 or steps < 1:
            raise ValueError("expected [batch, length] tokens and positive steps")
        tokens = input_ids.clone()
        mask = tokens.eq(mask_token_id)
        count = mask.sum(-1)
        history: deque[Tensor] = deque(maxlen=self.history_size)
        for step in range(steps):
            if not bool(mask.any()):
                break
            logits, hidden = denoise(tokens)
            probabilities = _probs(logits, mask_token_id, temperature)
            proposed = torch.multinomial(probabilities.flatten(0, 1), 1, generator=generator).reshape_as(tokens)
            priority = probabilities.gather(-1, proposed[..., None]).squeeze(-1)
            if self.bandwidth < 1 and self.beta_max > 0:
                if hidden.shape[:2] != tokens.shape:
                    raise ValueError("hidden features must align with tokens")
                filtered = self.filter(hidden, step, steps)
                energy = filtered.float().square().sum(-1)
                score = energy / (energy.amax(-1, keepdim=True) + 1e-5)
                confidence = probabilities.amax(-1)
                n = mask.sum(-1).clamp_min(1)
                mean = (confidence * mask).sum(-1) / n
                variance = ((confidence - mean[:, None]).square() * mask).sum(-1) / n
                history.append(variance)
                past = torch.stack(tuple(history))
                percentile = (past < variance).float().mean(0)
                # A variance at the lower end of the history gives the FFT
                # score more influence over which tokens are revealed.
                cdf = torch.special.ndtr(3 * (percentile - 0.5))
                beta = self.beta_min + (1 - cdf) * (self.beta_max - self.beta_min)
                priority = priority + beta[:, None] * score
            ranks = priority.masked_fill(~mask, -torch.inf).argsort(descending=True, stable=True).argsort()
            remaining = count * (steps - step - 1) // steps
            reveal = mask & (ranks < (mask.sum(-1) - remaining)[:, None])
            tokens = torch.where(reveal, proposed, tokens)
            mask &= ~reveal
        return tokens


@dataclass(frozen=True)
class ExactUniformCategoricalELBO:
    """Discrete uniform-state ELBO with the D3PM posterior-mixture parameterization.

    Alphas are cumulative retention rates, from 1 at clean data to 0 at the
    uniform prior. 'Exact' refers to summing the full posterior KL over
    predecessor categories. The training loss estimates the expectation
    over noisy canvases by forward corruption at each schedule step.
    """

    alphas: tuple[float, ...]

    def __post_init__(self):
        alphas = tuple(self.alphas)
        if len(alphas) < 2 or alphas[0] != 1 or alphas[-1] != 0 or not all(s > t for s, t in zip(alphas, alphas[1:])):
            raise ValueError("alphas must decrease strictly from 1 to 0")
        object.__setattr__(self, "alphas", alphas)

    def _posterior(self, clean_probs: Tensor, noisy: Tensor, step: int) -> Tensor:
        alpha_s, alpha_t = self.alphas[step - 1 : step + 1]
        vocab = clean_probs.size(-1)
        observed = F.one_hot(noisy, vocab).to(clean_probs.dtype)
        q_t = alpha_t * observed + (1 - alpha_t) / vocab
        mixture = clean_probs / q_t
        q_s = alpha_s * mixture + (1 - alpha_s) / vocab * mixture.sum(-1, keepdim=True)
        retention = alpha_t / alpha_s
        return q_s * (retention * observed + (1 - retention) / vocab)

    def step_loss(self, logits: Tensor, clean: Tensor, noisy: Tensor, step: int) -> Tensor:
        """Per-token KL at one reverse transition, with reconstruction at step 1."""
        if (
            not 1 <= step < len(self.alphas)
            or logits.shape[:-1] != clean.shape
            or clean.shape != noisy.shape
            or logits.size(-1) < 2
        ):
            raise ValueError("invalid reverse step or mismatched [batch, length, vocab] logits")
        logits = logits if logits.dtype == torch.float64 else logits.float()
        clean_probs = F.one_hot(clean, logits.size(-1)).to(logits.dtype)
        if step == 1:
            return -logits.log_softmax(-1).gather(-1, clean[..., None]).squeeze(-1)
        truth = self._posterior(clean_probs, noisy, step)
        predicted = self._posterior(logits.softmax(-1), noisy, step)
        return (truth * (truth.log() - predicted.log())).sum(-1)

    def loss(self, denoise, clean: Tensor, vocab_size: int, *, generator=None) -> Tensor:
        """Mean per-token negative ELBO, using denoise(noisy, step) for logits."""
        if clean.ndim != 2 or clean.numel() == 0 or vocab_size < 2:
            raise ValueError("expected nonempty [batch, length] and vocabulary size >= 2")
        if bool(((clean < 0) | (clean >= vocab_size)).any()):
            raise ValueError("clean token outside vocabulary")
        transitions = []
        for step, alpha in enumerate(self.alphas[1:], start=1):
            replacement = torch.randint(vocab_size, clean.shape, device=clean.device, generator=generator)
            retain = torch.rand(clean.shape, device=clean.device, generator=generator) < alpha
            noisy = torch.where(retain, clean, replacement)
            logits = _logits(denoise(noisy, step))
            if logits.size(-1) != vocab_size:
                raise ValueError("logits must use the forward vocabulary")
            transitions.append(self.step_loss(logits, clean, noisy, step).mean())
        # The prior KL is zero because alpha_T = 0 and the prior is uniform.
        return torch.stack(transitions).sum()


@dataclass(frozen=True)
class MDMPrime_Digits:
    """Invertible fixed-width, most-significant-first base-b subtokens (arXiv:2505.18495)."""

    vocab_size: int
    base: int
    digits: int | None = None

    def __post_init__(self):
        if not 2 <= self.vocab_size <= torch.iinfo(torch.long).max or not 2 <= self.base <= torch.iinfo(torch.long).max:
            raise ValueError("invalid vocabulary size or base")
        width = self.digits
        if width is None:
            width, largest = 1, self.vocab_size - 1
            while largest >= self.base:
                largest //= self.base
                width += 1
        if width < 1 or self.base ** min(width, 63) < self.vocab_size:
            raise ValueError("insufficient digit capacity")
        object.__setattr__(self, "digits", width)

    def encode(self, ids: Tensor) -> Tensor:
        """Map [...] token IDs to [..., digits]. The digit mask ID is base."""
        if ids.dtype != torch.long or bool(((ids < 0) | (ids >= self.vocab_size)).any()):
            raise ValueError("expected long tensor of vocabulary token IDs")
        assert self.digits is not None
        parts = []
        for _ in range(self.digits):
            parts.append(ids.remainder(self.base))
            ids = ids.div(self.base, rounding_mode="floor")
        return torch.stack(parts[::-1], dim=-1)

    def decode(self, codes: Tensor) -> Tensor:
        """Invert [..., digits]; unused codewords and masked digits are errors."""
        if (
            codes.dtype != torch.long
            or codes.ndim < 1
            or codes.size(-1) != self.digits
            or bool(((codes < 0) | (codes >= self.base)).any())
        ):
            raise ValueError("invalid base-b subtoken IDs or width")
        ids = torch.zeros_like(codes[..., 0])
        for part in codes.unbind(-1):
            max_prefix = (self.vocab_size - 1 - part).div(self.base, rounding_mode="floor")
            if bool((ids > max_prefix).any()):
                raise ValueError("codeword outside vocabulary")
            ids = ids * self.base + part
        return ids
