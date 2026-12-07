"""CPU reference controllers for reasoning and speculative decoding.

Model forward passes are supplied as callbacks. Probability rows predict the
next token on their own causal prefix, including the row used for a bonus token.
No kernel timing or trained draft quality is implied by these references.
"""

from __future__ import annotations

import codecs
import heapq
import math
from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from decimal import MAX_EMAX, MIN_ETINY, Decimal, InvalidOperation
from threading import RLock
from typing import Any, cast

import torch
from torch import Tensor, nn

from .decoding import mtp_speculative_verify, stochastic_speculative_verify


def _snapshot_inference_state(cache: Any) -> Any:
    # KV tensors may come directly from differentiable kernels. deepcopy
    # cannot copy non-leaf tensors, and serving does not retain gradients.
    memo: dict[int, Any] = {}
    pending, seen = [cache], set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, Tensor):
            memo[id(item)] = item.detach().clone()
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
        elif is_dataclass(item) and not isinstance(item, type):
            pending.extend(getattr(item, descriptor.name, None) for descriptor in fields(item))
    return deepcopy(cache, memo)


def _probabilities(rows: Tensor) -> None:
    if (
        rows.ndim < 1
        or rows.shape[-1] == 0
        or not rows.is_floating_point()
        or not torch.isfinite(rows).all()
        or (rows < 0).any()
        or not torch.allclose(
            rows.double().sum(-1), torch.ones_like(rows[..., 0], dtype=torch.float64), atol=1e-5, rtol=1e-5
        )
    ):
        raise ValueError("Expected finite normalized probability rows")


def _log_probs(logits: Tensor) -> Tensor:
    if (
        logits.ndim != 1
        or not logits.is_floating_point()
        or torch.isnan(logits).any()
        or torch.isposinf(logits).any()
        or not torch.isfinite(logits).any()
    ):
        raise ValueError("Expected one vocabulary row with at least one finite logit")
    return logits.double().log_softmax(-1)


@dataclass(frozen=True)
class DraftBlock:
    """Tokens [T] and conditional proposal probabilities [T,V]."""

    tokens: Tensor
    probabilities: Tensor


class DSpark_Drafter:
    """Anchor-plus-mask backbone with a low-rank Markov correction (2607.05147)."""

    _anchor_predicts = True

    def __init__(self, backbone: Callable[[Tensor], Tensor], output_weight: Tensor, left: Tensor, right: Tensor):
        # Output weight [V,D]; Markov table factorization [V,r] @ [r,V].
        if (
            output_weight.ndim != 2
            or left.ndim != 2
            or right.ndim != 2
            or output_weight.shape[0] != left.shape[0]
            or right.shape != (left.shape[1], left.shape[0])
            or min(left.shape) == 0
            or any(x.dtype != output_weight.dtype or x.device != output_weight.device for x in (left, right))
            or not output_weight.is_floating_point()
        ):
            raise ValueError("Expected compatible floating [V,D], [V,r], [r,V] weights")
        self.backbone = backbone
        self.output_weight = output_weight
        self.left = left
        self.right = right

    def _correct(self, logits: Tensor, previous: int) -> Tensor:
        return logits + self.left[previous] @ self.right

    @torch.no_grad()
    def propose(
        self,
        anchor: int,
        mask_token: int,
        length: int,
        generator: torch.Generator | None = None,
        *,
        stochastic: bool = False,
    ) -> DraftBlock:
        vocab, dim = self.output_weight.shape
        device = self.output_weight.device
        if not 0 <= anchor < vocab or mask_token < 0 or length < 0:
            raise ValueError("Invalid anchor, mask token, or draft length")
        if not length:
            return DraftBlock(
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty((0, vocab), dtype=torch.float64, device=device),
            )
        start = 0 if self._anchor_predicts else 1
        block = torch.full((length + start,), mask_token, dtype=torch.long, device=device)
        block[0] = anchor
        features = self.backbone(block)  # [T + start,D], single parallel pass
        if features.shape != (len(block), dim):
            raise ValueError("Backbone must return one feature vector per block position")
        base = features[start:] @ self.output_weight.T
        tokens, rows = [], []
        previous = anchor
        for logits in base:
            row = _log_probs(self._correct(logits, previous)).exp()
            previous = (
                int(torch.multinomial(row, 1, generator=generator))
                if stochastic or generator is not None
                else int(row.argmax())
            )
            tokens.append(previous)
            rows.append(row)
        return DraftBlock(torch.tensor(tokens, device=device), torch.stack(rows))

    @staticmethod
    def confidence(q: Tensor, p: Tensor) -> Tensor:
        """Conditional acceptance probability, equal to one minus TV distance."""
        if q.shape != p.shape or q.device != p.device:
            raise ValueError("Draft and target rows must align")
        _probabilities(q)
        _probabilities(p)
        q, p = q.double(), p.double()
        return (1 - 0.5 * (q / q.sum(-1, keepdim=True) - p / p.sum(-1, keepdim=True)).abs().sum(-1)).clamp(0, 1)

    @staticmethod
    def allocate_prefixes(
        confidences: Sequence[Sequence[float]], sps: Callable[[int], float], *, stop_on_drop: bool = False
    ) -> tuple[int, ...]:
        """Maximize expected emitted tokens times profiled steps per second.

        Confidence rows MUST be independent of sampled draft tokens when this
        function is used to truncate a stochastic draft. The first-drop option
        reproduces the stopping rule on the supplied profile.
        """
        candidates = []
        for request, row in enumerate(confidences):
            survival = 1.0
            for position, confidence in enumerate(row, 1):
                if not 0 <= confidence <= 1:
                    raise ValueError("Confidence must be in [0,1]")
                survival *= confidence
                if survival or not stop_on_drop:
                    candidates.append((-survival, request, position))
        requests = len(confidences)
        if not requests:
            return ()
        lengths = [0] * requests
        best = tuple(lengths)
        expected = float(requests)
        rate = sps(requests)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("SPS must be finite and nonnegative")
        best_score = expected * rate
        for batch, (negative_survival, request, position) in enumerate(sorted(candidates), requests + 1):
            lengths[request] = position
            expected -= negative_survival
            rate = sps(batch)
            if not math.isfinite(rate) or rate < 0:
                raise ValueError("SPS must be finite and nonnegative")
            score = expected * rate
            if score > best_score:
                best_score, best = score, tuple(lengths)
            elif stop_on_drop:
                break
        return best

    @staticmethod
    def verify(
        draft: DraftBlock, target_probs: Tensor, generator: torch.Generator | None = None, *, stochastic: bool = False
    ) -> dict[str, Any]:
        """Verify aligned rows; stochastic verification requires a sampled draft."""
        tokens, q, p = draft.tokens, draft.probabilities, target_probs
        if (
            tokens.ndim != 1
            or tokens.dtype not in (torch.int32, torch.int64)
            or q.ndim != 2
            or p.ndim != 2
            or q.shape[0] != len(tokens)
            or q.shape[1] != p.shape[1]
            or len(p) not in (len(tokens), len(tokens) + 1)
            or tokens.device != p.device
            or q.device != p.device
            or (tokens < 0).any()
            or (tokens >= p.shape[1]).any()
        ):
            raise ValueError("Expected aligned draft and target vocabulary distributions")
        if stochastic or generator is not None:
            return cast(dict[str, Any], stochastic_speculative_verify(tokens, q, p, generator))
        _probabilities(p)
        accepted = mtp_speculative_verify(tokens, p[: len(tokens)])
        output = tokens[:accepted]
        if accepted < len(p):
            output = torch.cat((output, p[accepted].argmax().view(1).to(tokens.dtype)))
        return {"tokens": output, "accepted_prefix_length": accepted, "rejected": accepted < len(tokens)}


class DFlash2_Drafter(DSpark_Drafter):
    """DFlash2-style conditional selector over the backbone's top-k support."""

    _anchor_predicts = False

    def __init__(
        self, backbone: Callable[[Tensor], Tensor], output_weight: Tensor, left: Tensor, right: Tensor, *, top_k: int
    ):
        super().__init__(backbone, output_weight, left, right)
        if not 1 <= top_k <= output_weight.shape[0]:
            raise ValueError("top_k must be inside the vocabulary")
        self.top_k = top_k

    def _correct(self, logits: Tensor, previous: int) -> Tensor:
        ids = logits.argsort(descending=True, stable=True)[: self.top_k]
        scores = logits[ids] + self.left[previous] @ self.right[:, ids]
        return torch.full_like(logits, -torch.inf).scatter(0, ids, scores)


class DSpine_Gate(nn.Module):
    """Cross-depth adjacent injection using each layer's pre-write features."""

    def forward(self, features: Tensor, layers: Sequence[tuple[Tensor, Tensor]]) -> Tensor:
        """Inject over [T,D] or [...,T,D]; preserve the first position."""
        if features.ndim < 2 or features.shape[-2] < 1:
            raise ValueError("Expected a nonempty position dimension")
        dim = features.shape[-1]
        for projection, gate_weight in layers:
            if projection.shape != (dim, dim) or gate_weight.shape not in ((2 * dim,), (dim, 2 * dim)):
                raise ValueError("Expected [D,D] projection and [2D] or [D,2D] gate")
            prev = features[..., :-1, :]
            curr = features[..., 1:, :]
            gate_input = torch.cat((prev, curr), dim=-1)
            gate = gate_input @ gate_weight.unsqueeze(0).T if gate_weight.ndim == 1 else gate_input @ gate_weight.T
            curr = curr + gate.sigmoid() * (prev @ projection.T)
            features = torch.cat((features[..., :1, :], curr), dim=-2)
        return features


TokenPath = tuple[int, ...]
ScoreRows = Callable[[TokenPath], Tensor]


class JetSpec_Tree:
    """Prefix-closed candidate tree ranked by cumulative causal log probability."""

    def __init__(self, paths: Sequence[TokenPath], scores: dict[TokenPath, float] | None = None):
        closure: set[TokenPath] = {()}
        for path in paths:
            closure.update(tuple(path[:i]) for i in range(1, len(path) + 1))
        self.paths = tuple(sorted(closure - {()}, key=lambda path: (len(path), path)))
        self.scores = dict(scores) if scores is not None else {}

    @classmethod
    def build(cls, logits: ScoreRows, *, max_depth: int, width: int, budget: int) -> JetSpec_Tree:
        if max_depth < 0 or width < 1 or budget < 0:
            raise ValueError("Invalid tree depth, width, or node budget")
        frontier: list[tuple[float, TokenPath]] = [(0.0, ())]
        scores: dict[TokenPath, float] = {}
        while frontier and len(scores) < budget:
            cost, path = heapq.heappop(frontier)
            if path:
                scores[path] = -cost
            if len(path) == max_depth or len(scores) == budget:
                continue
            row = _log_probs(logits(path))
            for token in row.argsort(descending=True, stable=True)[:width].tolist():
                if torch.isfinite(row[token]):
                    heapq.heappush(frontier, (cost - float(row[token]), (*path, token)))
        return cls(tuple(scores), scores)

    def verify(self, target_logits: ScoreRows) -> TokenPath:
        """Emit the longest target-greedy path and its next target token."""
        candidates = set(self.paths)
        path: TokenPath = ()
        while True:
            path = (*path, int(_log_probs(target_logits(path)).argmax()))
            if path not in candidates:
                return path


def _aligned_rows(prefix: TokenPath, tokens: Tensor, distribution: ScoreRows) -> Tensor:
    path = tokens.tolist()
    return torch.stack([distribution((*prefix, *path[:i])) for i in range(len(path) + 1)])


class TriForce_Hierarchy:
    """A three-tier speculation round (2404.11912), with causal cache callbacks."""

    @staticmethod
    def verify(
        draft: DraftBlock,
        retrieved_target: ScoreRows,
        full_target: ScoreRows,
        generator: torch.Generator | None = None,
        *,
        prefix: TokenPath = (),
        stochastic: bool = False,
    ) -> dict[str, Any]:
        retrieved = _aligned_rows(prefix, draft.tokens, retrieved_target)
        intermediate = DSpark_Drafter.verify(draft, retrieved, generator, stochastic=stochastic)
        tokens = intermediate["tokens"]
        next_draft = DraftBlock(tokens, retrieved[: len(tokens)])
        result = DSpark_Drafter.verify(
            next_draft, _aligned_rows(prefix, tokens, full_target), generator, stochastic=stochastic
        )
        return {**result, "retrieval_accepted_prefix_length": intermediate["accepted_prefix_length"]}


class SpeculativeSpeculativeDecoding:
    """Outcome-keyed next-round speculation (2603.03251 §3).

    The cache is scoped to one verification round. A thread executor can overlap
    next-round drafts with the target call. Draft callbacks own their own RNG.
    """

    def __init__(self):
        self.hits = self.misses = 0
        self._lock = RLock()

    def step(
        self,
        prefix: TokenPath,
        proposal: DraftBlock,
        predicted_outcomes: Sequence[tuple[int, int]],
        draft: Callable[[TokenPath], DraftBlock],
        target: ScoreRows,
        *,
        generator: torch.Generator | None = None,
        stochastic: bool = False,
        executor: Executor | None = None,
    ) -> tuple[dict[str, Any], DraftBlock]:
        proposed = tuple(proposal.tokens.tolist())
        if any(not 0 <= accepted <= len(proposed) or token < 0 for accepted, token in predicted_outcomes):
            raise ValueError("Invalid predicted verification outcome")

        def speculate() -> dict[tuple[int, int], DraftBlock]:
            return {
                (k, token): draft((*prefix, *proposed[:k], token)) for k, token in dict.fromkeys(predicted_outcomes)
            }

        future = executor.submit(speculate) if executor is not None else None
        cache = speculate() if future is None else None
        try:
            result = DSpark_Drafter.verify(
                proposal, _aligned_rows(prefix, proposal.tokens, target), generator, stochastic=stochastic
            )
        except BaseException:
            if future is not None:
                future.cancel()
            raise
        if future is not None:
            cache = future.result()
        assert cache is not None
        outcome = (result["accepted_prefix_length"], int(result["tokens"][-1]))
        if outcome in cache:
            with self._lock:
                self.hits += 1
            return result, cache[outcome]
        next_proposal = draft((*prefix, *result["tokens"].tolist()))
        with self._lock:
            self.misses += 1
        return result, next_proposal


@dataclass(frozen=True)
class HybridState:
    """Branch-owned KV, recurrent and ShortConv payloads."""

    kv: Any
    recurrent: Any
    shortconv: Any

    def snapshot(self) -> HybridState:
        return HybridState(*_snapshot_inference_state((self.kv, self.recurrent, self.shortconv)))


HybridStep = Callable[[HybridState], tuple[Tensor, Callable[[int], HybridState]]]


class SpecPilot_HybridVerify:
    """Approximate best-first pruning and exact branch-local target verification.

    Each callback reads its private input snapshot and returns next-token logits
    and a transition for that prefix. All transitions are isolated, including
    in-place updates to recurrent or convolution state. Only the verified path
    and its final exact token are published.
    """

    def __init__(self, initial_state: HybridState, exact_step: HybridStep, approximate_step: HybridStep):
        self._state = initial_state.snapshot()
        self.exact_step = exact_step
        self.approximate_step = approximate_step
        self._lock = RLock()

    @property
    def state(self) -> HybridState:
        with self._lock:
            return self._state.snapshot()

    @torch.no_grad()
    def verify(
        self, tree: JetSpec_Tree, beam_width: int, *, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        if beam_width < 0:
            raise ValueError("Verification budget must be nonnegative")
        children: dict[TokenPath, list[int]] = {}
        for path in tree.paths:
            children.setdefault(path[:-1], []).append(path[-1])
        with self._lock:
            kept: list[TokenPath] = []
            frontier: list[tuple[float, TokenPath, HybridState]] = [(0.0, (), self._state)]
            while frontier and len(kept) < beam_width:
                cost, path, state = heapq.heappop(frontier)
                if path:
                    kept.append(path)
                if path not in children or len(kept) == beam_width:
                    continue
                logits, _ = self.approximate_step(state.snapshot())
                row = _log_probs(logits)
                for token in children[path]:
                    if not 0 <= token < len(row):
                        raise ValueError("Candidate token outside vocabulary")
                    if torch.isfinite(row[token]):
                        _, advance = self.approximate_step(state.snapshot())
                        next_state = advance(token).snapshot()
                        heapq.heappush(frontier, (cost - float(row[token]), (*path, token), next_state))

            kept_children: dict[TokenPath, list[int]] = {}
            for path in kept:
                kept_children.setdefault(path[:-1], []).append(path[-1])
            states: dict[TokenPath, HybridState] = {(): self._state}
            exact_rows: dict[TokenPath, Tensor] = {}
            for path in [(), *kept]:
                logits, _ = self.exact_step(states[path].snapshot())
                exact_rows[path] = _log_probs(logits)
                for token in kept_children.get(path, ()):
                    child = (*path, token)
                    _, advance = self.exact_step(states[path].snapshot())
                    states[child] = advance(token).snapshot()

            cur_path: TokenPath = ()
            while True:
                row = exact_rows[cur_path]
                token = int(row.argmax() if generator is None else torch.multinomial(row.exp(), 1, generator=generator))
                next_path = (*cur_path, token)
                if next_path not in states:
                    _, advance = self.exact_step(states[cur_path].snapshot())
                    self._state = advance(token).snapshot()
                    return {
                        "tokens": next_path,
                        "accepted_prefix_length": len(cur_path),
                        "verified_paths": tuple(kept),
                    }
                cur_path = next_path


@dataclass(frozen=True)
class DeepConfStep:
    logprobs: Tensor
    answer: Hashable | None = None


@dataclass(frozen=True)
class DeepConfResult:
    answer: Hashable | None
    scores: tuple[float, ...]
    votes: dict[Hashable, float]
    trace_count: int
    tokens: int
    pruned_traces: int
    threshold: float | None


class DeepConf:
    """Lowest-group confidence, online trace pruning, and weighted voting."""

    def __init__(
        self,
        top_k: int,
        window_size: int,
        warmup_traces: int,
        keep_fraction: float = 0.9,
        consensus_threshold: float = 0.95,
    ):
        if min(top_k, window_size, warmup_traces) < 1:
            raise ValueError("top_k, window_size, and warmup_traces must be positive")
        if not 0 < keep_fraction <= 1 or not 0 < consensus_threshold <= 1:
            raise ValueError("Keeping and consensus fractions must be in (0, 1]")
        self.top_k = top_k
        self.window_size = window_size
        self.warmup_traces = warmup_traces
        self.keep_fraction = keep_fraction
        self.consensus_threshold = consensus_threshold

    def token_confidence(self, logprobs: Tensor) -> Tensor:
        """Negative mean of the k largest log probabilities per vocabulary row."""
        if logprobs.ndim < 1 or logprobs.shape[-1] < self.top_k:
            raise ValueError("Each row must contain at least top_k log probabilities")
        if not logprobs.is_floating_point() or torch.isnan(logprobs).any() or (logprobs > 0).any():
            raise ValueError("Expected nonpositive floating-point log probabilities")
        top = logprobs.topk(self.top_k, dim=-1).values
        if not torch.isfinite(top).all():
            raise ValueError("Each row must contain at least top_k finite log probabilities")
        return -top.mean(dim=-1)

    def trace_score(self, logprobs: Tensor) -> float:
        if logprobs.ndim != 2 or logprobs.shape[0] == 0:
            raise ValueError("Expected a nonempty [steps, vocabulary] trace")
        confidence = self.token_confidence(logprobs).tolist()
        width = min(len(confidence), self.window_size)
        return min(math.fsum(confidence[start : start + width]) / width for start in range(len(confidence) - width + 1))

    @staticmethod
    def _result(
        scores: list[float], votes: dict[Hashable, float], tokens: int, pruned: int, threshold: float | None
    ) -> DeepConfResult:
        answer = max(votes, key=votes.__getitem__) if votes else None
        return DeepConfResult(answer, tuple(scores), votes, len(scores), tokens, pruned, threshold)

    def offline(self, logprobs_and_answer: Iterable[tuple[Tensor, Hashable]]) -> DeepConfResult:
        """Aggregate all completed traces using their lowest-group confidence."""
        scores: list[float] = []
        votes: dict[Hashable, float] = {}
        tokens = 0
        for logprobs, answer in logprobs_and_answer:
            score = self.trace_score(logprobs)
            scores.append(score)
            if answer is not None:
                votes[answer] = votes.get(answer, 0.0) + score
            tokens += len(logprobs)
        return self._result(scores, votes, tokens, 0, None)

    def run(
        self,
        trace_factory: Callable[[int], Iterator[Tensor | DeepConfStep]],
        trace_budget: int,
        *,
        prune: bool = True,
        early_stop: bool | None = None,
        prune_off: bool = False,
    ) -> DeepConfResult:
        """Consume lazy streams with a return value or a final DeepConfStep answer."""
        if prune_off:
            prune, early_stop = False, False
        if early_stop is None:
            early_stop = prune
        if trace_budget < 0 or (prune and trace_budget < self.warmup_traces):
            raise ValueError("Trace budget must be nonnegative and cover any required warmup")
        warmup_count = min(self.warmup_traces, trace_budget)
        scores: list[float] = []
        votes: dict[Hashable, float] = {}
        warmup_votes: list[tuple[Hashable | None, float]] = []
        tokens = pruned = 0
        threshold = None
        for index in range(trace_budget):
            stream = iter(trace_factory(index))
            window: deque[float] = deque(maxlen=self.window_size)
            score = math.inf
            answer = None
            stopped = False
            try:
                while True:
                    try:
                        step = next(stream)
                    except StopIteration as final:
                        answer = final.value
                        break
                    logprobs = step.logprobs if isinstance(step, DeepConfStep) else step
                    window.append(float(self.token_confidence(logprobs)))
                    tokens += 1
                    if isinstance(step, DeepConfStep):
                        answer = step.answer
                    if len(window) == self.window_size:
                        score = min(score, math.fsum(window) / self.window_size)
                        if prune and threshold is not None and score < threshold and answer is None:
                            stopped = True
                            break
                    if answer is not None:
                        break
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
            if not window:
                raise ValueError("Each trace must provide at least one token")
            if score == math.inf:
                score = math.fsum(window) / len(window)
            scores.append(score)
            pruned += int(stopped)
            if index < warmup_count:
                warmup_votes.append((answer, score))
                if index + 1 < warmup_count:
                    continue
                ordered = sorted(scores)
                rank = (len(ordered) - 1) * (1 - self.keep_fraction)
                lower, upper = math.floor(rank), math.ceil(rank)
                threshold = (ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])) if prune else None
                for warmup_answer, warmup_score in warmup_votes:
                    if warmup_answer is not None and (threshold is None or warmup_score >= threshold):
                        votes[warmup_answer] = votes.get(warmup_answer, 0.0) + warmup_score
            elif answer is not None and (threshold is None or score >= threshold):
                votes[answer] = votes.get(answer, 0.0) + score
            total_weight = math.fsum(votes.values())
            if early_stop and total_weight and max(votes.values()) >= self.consensus_threshold * total_weight:
                break
        return self._result(scores, votes, tokens, pruned, threshold)


@dataclass(frozen=True)
class PaCoReRound:
    input_context: tuple[int, ...]
    trajectories: tuple[tuple[int, ...], ...]
    messages: tuple[tuple[int, ...], ...]
    synthesis: tuple[int, ...]


@dataclass(frozen=True)
class PaCoReResult:
    answer: tuple[int, ...]
    rounds: tuple[PaCoReRound, ...]
    generated_tokens: int
    message_tokens: int
    synthesis_tokens: int
    max_context_tokens: int


class PaCoRe:
    """Reference round scheduler with isolated branches and bounded communication.

    The generation budget covers exploration and synthesis across all rounds.
    Compact is deterministic extraction and its output is tracked separately.
    """

    def __init__(self, rounds: int, branches: int, generation_budget: int, context_budget: int, message_budget: int):
        if min(rounds, branches, context_budget, message_budget) < 1:
            raise ValueError("Rounds, branches, and context/message budgets must be positive")
        if generation_budget < rounds * (branches + 1):
            raise ValueError("Generation budget must cover every trajectory and synthesis call")
        self.rounds, self.branches = rounds, branches
        self.generation_budget, self.context_budget = generation_budget, context_budget
        self.message_budget = message_budget

    def run(
        self,
        prompt: Sequence[int],
        generate: Callable[[tuple[int, ...], int, int, int], Sequence[int]],
        compact: Callable[[tuple[int, ...], int], Sequence[int]],
        synthesize: Callable[[tuple[int, ...], tuple[tuple[int, ...], ...], int], Sequence[int]],
        *,
        executor: Executor | None = None,
    ) -> PaCoReResult:
        prompt = tuple(prompt)
        room = self.context_budget - len(prompt)
        if room <= self.branches:
            raise ValueError("Context must fit the prompt, one token per message, and synthesis")
        history = []
        guide: tuple[int, ...] = ()
        generated = message_tokens = synthesis_tokens = 0
        max_context = len(prompt)
        slots = self.rounds * (self.branches + 1)
        for round_index in range(self.rounds):
            context = prompt + guide
            available = self.context_budget - len(context)
            limit = min(available, (self.generation_budget - generated) // slots)
            if executor is None:
                raw_trajectories = [generate(context, limit, round_index, branch) for branch in range(self.branches)]
            else:
                futures = [
                    executor.submit(generate, context, limit, round_index, branch) for branch in range(self.branches)
                ]
                raw_trajectories = [future.result() for future in futures]
            trajectories = tuple(tuple(result) for result in raw_trajectories)
            messages: list[tuple[int, ...]] = []
            for branch_index, trajectory in enumerate(trajectories):
                if len(trajectory) > limit:
                    raise ValueError("Trajectory generator exceeded the supplied budget")
                generated += len(trajectory)
                slots -= 1
                max_context = max(max_context, len(context) + len(trajectory))
                remaining_messages = self.branches - branch_index
                message_limit = min(
                    self.message_budget, (room - 1 - sum(len(m) for m in messages)) // remaining_messages
                )
                message = tuple(compact(trajectory, message_limit))
                if len(message) > message_limit:
                    raise ValueError("Compactor exceeded the supplied budget")
                messages.append(message)
                message_tokens += len(message)
            message_length = sum(len(m) for m in messages)
            future_guide_room = room if round_index + 1 == self.rounds else room - 1
            limit = min(room - message_length, future_guide_room, (self.generation_budget - generated) // slots)
            guide = tuple(synthesize(prompt, tuple(messages), limit))
            if len(guide) > limit:
                raise ValueError("Synthesizer exceeded the supplied budget")
            generated += len(guide)
            synthesis_tokens += len(guide)
            slots -= 1
            max_context = max(max_context, len(prompt) + message_length + len(guide))
            history.append(PaCoReRound(context, trajectories, tuple(messages), guide))
        return PaCoReResult(guide, tuple(history), generated, message_tokens, synthesis_tokens, max_context)


class MultiverseDAG:
    """Branch-local generation with topologically ordered synchronization."""

    def __init__(self) -> None:
        self._parents: dict[Hashable, tuple[Hashable, ...]] = {}
        self._tokens: dict[Hashable, tuple[int, ...]] = {}
        self._generated: set[Hashable] = set()

    def add_node(self, name: Hashable, tokens: Sequence[int] = (), parents: Sequence[Hashable] = ()) -> None:
        parents = tuple(parents)
        if name in self._parents or len(set(parents)) != len(parents):
            raise ValueError("Node names and parent edges must be unique")
        if name in parents or any(parent not in self._parents for parent in parents):
            raise ValueError("Parents must be existing nodes other than the child")
        self._parents[name] = parents
        self._tokens[name] = tuple(tokens)

    def _ancestors(self, name: Hashable) -> set[Hashable]:
        eligible = {name}
        pending = [name]
        while pending:
            child = pending.pop()
            for parent in self._parents[child]:
                if parent not in eligible:
                    eligible.add(parent)
                    pending.append(parent)
        return eligible

    def add_dependency(self, name: Hashable, parent: Hashable) -> None:
        if name in self._ancestors(parent):
            raise ValueError("A dependency would create a cycle")
        if parent in self._parents[name]:
            raise ValueError("A dependency already exists")
        if any(name in self._ancestors(node) for node in self._generated):
            raise ValueError("Dependencies of generated nodes are already committed")
        self._parents[name] += (parent,)

    def _topological_order(self) -> tuple[Hashable, ...]:
        remaining = list(self._parents)
        ordered: dict[Hashable, None] = {}
        while remaining:
            ready = next(name for name in remaining if all(p in ordered for p in self._parents[name]))
            remaining.remove(ready)
            ordered[ready] = None
        return tuple(ordered)

    def context(self, name: Hashable) -> tuple[int, ...]:
        visible = self._ancestors(name)
        return tuple(token for node in self._topological_order() if node in visible for token in self._tokens[node])

    def causal_mask(self) -> Tensor:
        """Boolean attention mask in topological token order; True means visible."""
        owners = [node for node in self._topological_order() for _ in self._tokens[node]]
        ancestors = {node: self._ancestors(node) for node in self._parents}
        return torch.tensor(
            [[j <= i and key in ancestors[query] for j, key in enumerate(owners)] for i, query in enumerate(owners)],
            dtype=torch.bool,
        ).reshape(len(owners), len(owners))

    def fork(self, name: Hashable, parent: Hashable, tokens: Sequence[int] = ()) -> None:
        self.add_node(name, tokens, (parent,))

    def sync(self, name: Hashable, parents: Sequence[Hashable], tokens: Sequence[int] = ()) -> None:
        if len(parents) < 2:
            raise ValueError("Synchronization requires at least two parents")
        self.add_node(name, tokens, parents)

    def generate(
        self, name: Hashable, next_token: Callable[[tuple[int, ...]], int], max_new_tokens: int
    ) -> tuple[int, ...]:
        if max_new_tokens < 0:
            raise ValueError("Generation limit must be nonnegative")
        if any(name != node and name in self._ancestors(node) for node in self._generated):
            raise ValueError("Cannot extend a parent after its descendant has generated")
        context = self.context(name)
        emitted: list[int] = []
        for _ in range(max_new_tokens):
            token = next_token(context + tuple(emitted))
            emitted.append(token)
        self._tokens[name] += tuple(emitted)
        if emitted:
            self._generated.add(name)
        return tuple(emitted)


@dataclass(frozen=True)
class SuffixDecodeResult:
    tokens: tuple[int, ...]
    accepted_tokens: int
    proposed_nodes: int
    verification_steps: int


class SuffixDecoding:
    """Count-based suffix proposals with exact greedy target verification."""

    def __init__(self, max_context: int = 8, max_depth: int = 4, max_nodes: int = 16, min_probability: float = 0.0):
        if min(max_context, max_depth, max_nodes) < 1 or not 0 <= min_probability <= 1:
            raise ValueError("Suffix, depth, and node budgets must be positive, with probability in [0, 1]")
        self.max_context, self.max_depth, self.max_nodes = max_context, max_depth, max_nodes
        self.min_probability = min_probability
        self._continuations: dict[tuple[int, ...], Counter[int]] = {}

    def observe(self, tokens: Sequence[int]) -> None:
        """Index one prompt or prior generation without crossing record boundaries."""
        tokens = tuple(tokens)
        for end in range(1, len(tokens)):
            for length in range(1, min(self.max_context + self.max_depth - 1, end) + 1):
                counts = self._continuations.setdefault(tokens[end - length : end], Counter())
                counts[tokens[end]] += 1

    def propose(self, prefix: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        """Return a prefix-closed tree as paths, bounded by depth and node count."""
        prefix = tuple(prefix)
        context = next(
            (
                prefix[-length:]
                for length in range(min(self.max_context, len(prefix)), 0, -1)
                if prefix[-length:] in self._continuations
            ),
            (),
        )
        if not context:
            return ()
        frontier: list[tuple[float, tuple[int, ...]]] = []
        paths: list[tuple[int, ...]] = []

        def expand(path: tuple[int, ...], weight: float) -> None:
            counts = self._continuations.get(context + path)
            if not counts:
                return
            total = sum(counts.values())
            for token, frequency in counts.items():
                probability = weight * frequency / total
                if probability >= self.min_probability:
                    heapq.heappush(frontier, (-probability, path + (token,)))

        expand((), 1.0)
        while frontier and len(paths) < self.max_nodes:
            score, path = heapq.heappop(frontier)
            paths.append(path)
            if len(path) < self.max_depth:
                expand(path, -score)
        return tuple(paths)

    def decode(
        self,
        prefix: Sequence[int],
        target: Callable[[tuple[int, ...]], int | Tensor],
        max_new_tokens: int,
        *,
        eos_token: int | None = None,
    ) -> SuffixDecodeResult:
        """Verify one target path per tree; use the target token on any mismatch.

        This CPU reference makes scalar target calls along the selected path.
        verification_steps counts proposal rounds, independently of model calls.
        """
        if max_new_tokens < 0:
            raise ValueError("Generation limit must be nonnegative")
        context = tuple(prefix)
        generated: list[int] = []
        accepted = proposed = steps = 0
        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            paths = {path for path in self.propose(context + tuple(generated)) if len(path) <= remaining}
            proposed += len(paths)
            steps += 1
            path: tuple[int, ...] = ()
            while len(generated) < max_new_tokens:
                value = target(context + tuple(generated))
                if isinstance(value, Tensor):
                    if (
                        value.ndim != 1
                        or not torch.isfinite(value).any()
                        or torch.isnan(value).any()
                        or torch.isposinf(value).any()
                    ):
                        raise ValueError("Target logits must be a vocabulary row with finite support")
                    value = int(value.argmax())
                generated.append(value)
                path += (value,)
                matched = path in paths
                accepted += int(matched)
                if value == eos_token:
                    return SuffixDecodeResult(tuple(generated), accepted, proposed, steps)
                if not matched:
                    break
        return SuffixDecodeResult(tuple(generated), accepted, proposed, steps)


@dataclass(frozen=True)
class SparseRepairResult:
    tokens: tuple[int, ...]
    cache: Any
    repair_steps: tuple[int, ...]
    replayed_tokens: int


class SparseRepairer_Controller:
    """Algorithm 1 entropy trigger with request-local dense cache checkpoints.

    Cache callbacks receive isolated snapshots and return a full updated cache
    plus a normalized next-token distribution. Dense refresh starts from the
    last successful dense snapshot and replays precisely the unrepaired suffix.
    """

    def __init__(self, entropy_threshold: float, min_interval: int):
        if math.isnan(entropy_threshold) or entropy_threshold < 0 or min_interval < 1:
            raise ValueError("Entropy threshold must be nonnegative and minimum interval positive")
        self.entropy_threshold = entropy_threshold
        self.min_interval = min_interval

    @staticmethod
    def _validate_probs(probs: Tensor) -> None:
        if (
            probs.ndim != 1
            or not probs.is_floating_point()
            or not torch.isfinite(probs).all()
            or (probs < 0).any()
            or not math.isclose(float(probs.double().sum()), 1.0, abs_tol=1e-6)
        ):
            raise ValueError("Expected one normalized probability row")

    def run(
        self,
        prompt: Sequence[int],
        dense_prefill: Callable[[tuple[int, ...]], tuple[Any, Tensor]],
        sparse_step: Callable[[int, Any], tuple[Any, Tensor]],
        dense_refresh: Callable[[tuple[int, ...], Any], tuple[Any, Tensor]],
        max_new_tokens: int,
        *,
        sample: Callable[[Tensor], int] | None = None,
        eos_token: int | None = None,
    ) -> SparseRepairResult:
        if max_new_tokens < 0:
            raise ValueError("Generation limit must be nonnegative")
        cache, probs = dense_prefill(tuple(prompt))
        self._validate_probs(probs)
        cache = _snapshot_inference_state(cache)
        clean_cache = _snapshot_inference_state(cache)
        tokens, repair_steps = [], []
        repaired_at = replayed = 0
        for step in range(1, max_new_tokens + 1):
            token = int(probs.argmax()) if sample is None else sample(probs.clone())
            if not 0 <= token < probs.numel():
                raise ValueError("Sampled token ID is outside the vocabulary")
            tokens.append(token)
            candidate, sparse_probs = sparse_step(token, _snapshot_inference_state(cache))
            self._validate_probs(sparse_probs)
            if token == eos_token:
                cache = candidate
                break
            entropy = float(torch.special.entr(sparse_probs.double()).sum())
            if entropy >= self.entropy_threshold and step - repaired_at >= self.min_interval:
                suffix = tuple(tokens[repaired_at:step])
                repaired_cache, dense_probs = dense_refresh(suffix, _snapshot_inference_state(clean_cache))
                self._validate_probs(dense_probs)
                new_checkpoint = _snapshot_inference_state(repaired_cache)
                cache, probs, clean_cache = repaired_cache, dense_probs, new_checkpoint
                repaired_at = step
                repair_steps.append(step)
                replayed += len(suffix)
            else:
                cache, probs = candidate, sparse_probs
        return SparseRepairResult(tuple(tokens), _snapshot_inference_state(cache), tuple(repair_steps), replayed)


@dataclass(frozen=True)
class AttentionPruneResult:
    indices: Tensor
    retained_mass: float
    used_fallback: bool


class Twilight_vAttention_AdaptivePrune:
    """Select then top-p prune, with exact mass verification as a CPU oracle.

    Candidate mass is measured against the full attention distribution. A row
    failing the required mass falls back to all unmasked positions.
    """

    def __init__(self, top_p: float = 0.9, min_retained_mass: float = 0.9):
        if not 0 < top_p <= 1 or not 0 < min_retained_mass <= 1:
            raise ValueError("Attention mass fractions must be in (0, 1]")
        self.top_p, self.min_retained_mass = top_p, min_retained_mass

    def prune(self, logits: Tensor, candidates: Sequence[int] | Tensor | None = None) -> AttentionPruneResult:
        if (
            logits.ndim != 1
            or not logits.is_floating_point()
            or not torch.isfinite(logits).any()
            or torch.isnan(logits).any()
            or torch.isposinf(logits).any()
        ):
            raise ValueError("Expected one logits row allowing -inf masks with finite support")
        eligible = torch.isfinite(logits).nonzero(as_tuple=True)[0]
        if candidates is None:
            selected = eligible
        else:
            selected = torch.as_tensor(candidates, device=logits.device)
            if selected.ndim != 1 or (
                selected.numel()
                and selected.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
            ):
                raise ValueError("Candidates must be a vector of integer token positions")
            selected = selected.to(torch.long).unique(sorted=True)
            if ((selected < 0) | (selected >= logits.numel())).any():
                raise ValueError("Candidate positions must be within the logits row")
            selected = selected[torch.isfinite(logits[selected])]
        if not selected.numel():
            return AttentionPruneResult(eligible, 1.0, True)
        scores = logits[selected].double()
        order = scores.argsort(descending=True, stable=True)
        conditional_probs = scores[order].softmax(dim=0)
        if self.top_p < 1:
            order = order[conditional_probs.cumsum(dim=0) - conditional_probs < self.top_p]
        indices = selected[order].sort().values
        retained = float(logits.double().softmax(dim=0)[indices].sum())
        if retained + 1e-12 < self.min_retained_mass:
            return AttentionPruneResult(eligible, 1.0, True)
        return AttentionPruneResult(indices, min(retained, 1.0), False)

    def attend(
        self, query: Tensor, keys: Tensor, values: Tensor, candidates: Sequence[int] | Tensor | None = None
    ) -> tuple[Tensor, AttentionPruneResult]:
        if (
            query.ndim != 1
            or not query.numel()
            or keys.ndim != 2
            or values.ndim != 2
            or keys.shape != (values.shape[0], query.numel())
        ):
            raise ValueError("Expected query[D], keys[T,D], and values[T,V]")
        logits = keys.double().matmul(query.double()) / math.sqrt(query.numel())
        report = self.prune(logits, candidates)
        output = logits[report.indices].softmax(dim=0) @ values[report.indices].double()
        return output.to(values.dtype), report


class PENCIL_ScratchReduction:
    """Reduce C CALL thoughts SEP answer RETURN to C answer, including nesting."""

    def __init__(self, call_token: int, sep_token: int, return_token: int, prompt: Sequence[int] = ()):
        if len({call_token, sep_token, return_token}) != 3:
            raise ValueError("Reduction markers must be distinct")
        self.call_token, self.sep_token, self.return_token = call_token, sep_token, return_token
        self._context = list(prompt)
        self._frames: list[tuple[int, int | None]] = []
        self.generated_tokens = self.erased_tokens = 0
        self.peak_context = len(self._context)

    @property
    def context(self) -> tuple[int, ...]:
        return tuple(self._context)

    def step(self, token: int, *, invalidate: Callable[[int], None] | None = None) -> int | None:
        """Append one token and return the first invalidated KV position on reduction."""
        position = len(self._context)
        if token == self.call_token:
            self._frames.append((position, None))
        elif token in (self.sep_token, self.return_token):
            if not self._frames:
                raise ValueError("Reduction marker is outside a generated CALL span")
            start, separator = self._frames[-1]
            if token == self.sep_token:
                if separator is not None:
                    raise ValueError("A CALL span may contain one SEP marker")
                self._frames[-1] = start, position
            elif separator is None:
                raise ValueError("RETURN requires a completed SEP marker")
            elif invalidate is not None:
                invalidate(start)
        self._context.append(token)
        self.generated_tokens += 1
        self.peak_context = max(self.peak_context, len(self._context))
        if token != self.return_token:
            return None
        start, separator = self._frames.pop()
        assert separator is not None
        answer = self._context[separator + 1 : -1]
        self.erased_tokens += len(self._context) - start - len(answer)
        self._context[start:] = answer
        return start

    def run(
        self,
        next_token: Callable[[tuple[int, ...]], int],
        max_new_tokens: int,
        *,
        eos_token: int | None = None,
        invalidate: Callable[[int], None] | None = None,
    ) -> tuple[int, ...]:
        if max_new_tokens < 0 or eos_token in {self.call_token, self.sep_token, self.return_token}:
            raise ValueError("Require a nonnegative limit and EOS distinct from the reduction markers")
        for _ in range(max_new_tokens):
            token = next_token(self.context)
            self.step(token, invalidate=invalidate)
            if token == eos_token:
                break
        return self.context


@dataclass(frozen=True)
class EditedContextReuse:
    prefix_length: int
    suffix_length: int
    old_suffix_start: int | None
    new_suffix_start: int | None
    keys: Tensor | None
    values: Tensor | None
    exact: bool


@dataclass(frozen=True)
class _EditedContextEntry:
    tokens: tuple[int, ...]
    positions: Tensor
    keys: Tensor
    values: Tensor


class EditedContextSuffixCache:
    """Request-scoped exact prefix and optional approximate edited-suffix reuse.

    Returned tensors concatenate the exact prefix and the relocated suffix.
    Tokens in the intervening gap and after the suffix still need prefilling.
    """

    def __init__(self) -> None:
        self._entries: dict[Hashable, _EditedContextEntry] = {}

    @staticmethod
    def _positions(tokens: tuple[int, ...], positions: Sequence[int] | Tensor | None) -> Tensor:
        if positions is None:
            return torch.arange(len(tokens))
        indices = torch.as_tensor(positions, device="cpu")
        if indices.shape != (len(tokens),) or (
            indices.numel() and indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        ):
            raise ValueError("Positions must contain one absolute integer index per token")
        indices = indices.to(torch.long)
        if (indices < 0).any():
            raise ValueError("Positions must be nonnegative")
        return indices

    def insert(
        self,
        namespace: Hashable,
        tokens: Sequence[int],
        keys: Tensor,
        values: Tensor,
        *,
        positions: Sequence[int] | Tensor | None = None,
    ) -> None:
        tokens = tuple(tokens)
        if (
            keys.ndim < 1
            or values.ndim < 1
            or keys.shape[0] != len(tokens)
            or values.shape[0] != len(tokens)
            or keys.device != values.device
        ):
            raise ValueError("KV tensors must share a device and have one leading row per token")
        indices = self._positions(tokens, positions)
        self._entries[namespace] = _EditedContextEntry(tokens, indices.clone(), keys.clone(), values.clone())

    def reuse(
        self,
        namespace: Hashable,
        new_tokens: Sequence[int],
        *,
        positions: Sequence[int] | Tensor | None = None,
        rotate_keys: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
        allow_approximate: bool = False,
    ) -> EditedContextReuse:
        new_tokens = tuple(new_tokens)
        indices = self._positions(new_tokens, positions)
        entry = self._entries.get(namespace)
        if entry is None:
            return EditedContextReuse(0, 0, None, None, None, None, True)
        prefix_length = 0
        for old, new, old_pos, new_pos in zip(entry.tokens, new_tokens, entry.positions, indices):
            if old != new or old_pos != new_pos:
                break
            prefix_length += 1
        keys, values = entry.keys[:prefix_length], entry.values[:prefix_length]
        if allow_approximate:
            largest = min(len(entry.tokens), len(new_tokens)) - prefix_length
            for width in range(largest, 0, -1):
                old_start = len(entry.tokens) - width
                old_positions = entry.positions[old_start:]
                for new_start in range(prefix_length, len(new_tokens) - width + 1):
                    stop = new_start + width
                    if entry.tokens[old_start:] != new_tokens[new_start:stop]:
                        continue
                    new_positions = indices[new_start:stop]
                    suffix_keys = entry.keys[old_start:]
                    if not torch.equal(old_positions, new_positions):
                        if rotate_keys is None:
                            continue
                        rotated = rotate_keys(suffix_keys.clone(), old_positions.clone(), new_positions.clone())
                        if (
                            rotated.shape != suffix_keys.shape
                            or rotated.dtype != suffix_keys.dtype
                            or rotated.device != suffix_keys.device
                        ):
                            raise ValueError("Key relocation must preserve tensor shape, dtype, and device")
                        suffix_keys = rotated
                    return EditedContextReuse(
                        prefix_length,
                        width,
                        old_start,
                        new_start,
                        torch.cat((keys, suffix_keys)),
                        torch.cat((values, entry.values[old_start:])),
                        False,
                    )
        return EditedContextReuse(prefix_length, 0, None, None, keys.clone(), values.clone(), True)


_JSON_TYPES = frozenset({"null", "boolean", "number", "integer", "string", "array", "object"})
_JSON_SCHEMA_KEYS = frozenset({"type", "enum", "const", "properties", "required", "additionalProperties", "items"})
_JSON_SPACE = " \t\r\n"
_JSON_DIGITS = "0123456789"
_JSON_HEX = "0123456789abcdefABCDEF"
_JSON_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_JSON_NUMBER_END = frozenset({"zero", "integer", "fraction", "exponent"})


class _InvalidJSONPrefix(ValueError):
    pass


@dataclass
class _ByteJSONFrame:
    schema: Mapping[str, Any]
    value: dict[str, Any] | list[Any]
    state: str
    key: str = ""


def _check_byte_schema(schema: Mapping[str, Any]) -> None:
    if not isinstance(schema, Mapping) or set(schema) - _JSON_SCHEMA_KEYS:
        raise ValueError("Unsupported byte recognizer schema keyword")
    kinds = schema.get("type", tuple(_JSON_TYPES))
    if isinstance(kinds, str):
        kinds = (kinds,)
    if (
        not isinstance(kinds, (tuple, list))
        or not kinds
        or not all(isinstance(kind, str) and kind in _JSON_TYPES for kind in kinds)
    ):
        raise ValueError("Expected JSON primitive or container types")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    alternatives = schema.get("enum", [None])
    if (
        not isinstance(properties, Mapping)
        or not isinstance(required, (tuple, list))
        or not all(isinstance(key, str) for key in [*properties, *required])
        or not isinstance(alternatives, (tuple, list))
        or not alternatives
    ):
        raise ValueError("Malformed properties, required, or enum constraint")
    for child in properties.values():
        _check_byte_schema(child)
    if "items" in schema:
        _check_byte_schema(schema["items"])
    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, bool):
        _check_byte_schema(additional)


def _byte_schema_allows(schema: Mapping[str, Any], kind: str) -> bool:
    types = schema.get("type", _JSON_TYPES)
    if isinstance(types, str):
        types = (types,)
    if kind not in types and not (kind == "number" and "integer" in types):
        return False
    permitted: tuple[type[Any], ...]
    if kind == "number":
        permitted = (int, float, Decimal)
    else:
        permitted_map: dict[str, tuple[type[Any], ...]] = {
            "null": (type(None),),
            "boolean": (bool,),
            "string": (str,),
            "array": (list,),
            "object": (dict,),
        }
        permitted = permitted_map[kind]
    if "const" in schema and type(schema["const"]) not in permitted:
        return False
    return "enum" not in schema or any(type(option) in permitted for option in schema["enum"])


def _byte_json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_byte_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_byte_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, Decimal) and isinstance(right, float):
        return left == Decimal(str(right))
    return bool(left == right)


class SchemaConstrainedByteRecognizer:
    """Incremental UTF-8 JSON grammar with a documented JSON Schema subset.

    Supports type, enum, const, properties, required, additionalProperties, and
    homogeneous items. Duplicate object keys and unpaired surrogates are
    rejected. feed() commits only valid prefixes, and fork() isolates branches.
    """

    def __init__(self, schema: Mapping[str, Any] | None = None) -> None:
        self._schema: Mapping[str, Any]
        if schema is None:
            self._schema = {}
        else:
            self._schema = dict(deepcopy(dict(schema))) if isinstance(schema, dict) else deepcopy(dict(schema))
        _check_byte_schema(self._schema)
        self._utf8 = codecs.getincrementaldecoder("utf-8")()
        self._frames: list[_ByteJSONFrame] = []
        self._root_complete = False
        self._string_mode: str | None = None
        self._string = ""
        self._escape = False
        self._hex: str | None = None
        self._high_surrogate: int | None = None
        self._literal = ""
        self._literal_value: Any = None
        self._number_state = ""
        self._number = ""

    def fork(self) -> SchemaConstrainedByteRecognizer:
        return deepcopy(self)

    def feed(self, data: bytes) -> bool:
        candidate = self.fork()
        if not candidate._read_bytes(data):
            return False
        self.__dict__.update(candidate.__dict__)
        return True

    def _read_bytes(self, data: bytes) -> bool:
        try:
            for char in self._utf8.decode(data):
                self._advance(char)
            if self._number_state and not self._number_prefix_possible():
                return False
            if self._utf8.getstate()[0] and (
                self._string_mode is None or self._escape or self._hex is not None or self._high_surrogate is not None
            ):
                return False
        except (UnicodeDecodeError, _InvalidJSONPrefix):
            return False
        return True

    @property
    def accepting(self) -> bool:
        if self._root_complete:
            return True
        if not self._frames and self._number_state in _JSON_NUMBER_END:
            try:
                self._validate_value(self._schema, self._number_value())
            except _InvalidJSONPrefix:
                return False
            return True
        return False

    def allowed_tokens(self, token_bytes: Mapping[int, bytes]) -> tuple[int, ...]:
        return tuple(token for token, data in token_bytes.items() if data and self.fork()._read_bytes(data))

    def _value_schema(self) -> Mapping[str, Any]:
        if not self._frames:
            return self._schema
        frame = self._frames[-1]
        if isinstance(frame.value, list):
            return cast(Mapping[str, Any], frame.schema.get("items", {}))
        properties = frame.schema.get("properties", {})
        if frame.key in properties:
            return cast(Mapping[str, Any], properties[frame.key])
        additional = frame.schema.get("additionalProperties", True)
        if additional is False:
            raise _InvalidJSONPrefix("Unexpected object property")
        return {} if additional is True else additional

    @staticmethod
    def _validate_value(schema: Mapping[str, Any], value: Any) -> None:
        if "const" in schema and not _byte_json_equal(value, schema["const"]):
            raise _InvalidJSONPrefix("Value differs from the schema constant")
        if "enum" in schema and not any(_byte_json_equal(value, option) for option in schema["enum"]):
            raise _InvalidJSONPrefix("Value is absent from the schema enum")
        if isinstance(value, dict) and set(schema.get("required", ())) - value.keys():
            raise _InvalidJSONPrefix("Object is missing required properties")
        types = schema.get("type")
        if isinstance(types, str):
            types = (types,)
        if isinstance(value, Decimal) and types and "integer" in types and "number" not in types:
            if value != value.to_integral_value():
                raise _InvalidJSONPrefix("Value is not an integer")

    def _finish_value(self, value: Any) -> None:
        self._validate_value(self._value_schema(), value)
        if not self._frames:
            self._root_complete = True
            return
        frame = self._frames[-1]
        if isinstance(frame.value, list):
            frame.value.append(value)
        else:
            frame.value[frame.key] = value
        frame.state = "end"

    def _start_value(self, char: str) -> None:
        kinds = {"{": "object", "[": "array", '"': "string", "t": "boolean", "f": "boolean", "n": "null"}
        kind = kinds.get(char, "number" if char in "-" + _JSON_DIGITS else "")
        schema = self._value_schema()
        if not _byte_schema_allows(schema, kind):
            raise _InvalidJSONPrefix("Token cannot start a value permitted by the schema")
        if char == "{":
            self._frames.append(_ByteJSONFrame(schema, {}, "first_key"))
        elif char == "[":
            self._frames.append(_ByteJSONFrame(schema, [], "first_value"))
        elif char == '"':
            self._string_mode = "value"
            self._check_string_prefix()
        elif char in "tfn":
            self._literal, self._literal_value = {"t": ("rue", True), "f": ("alse", False), "n": ("ull", None)}[char]
            self._validate_value(schema, self._literal_value)
        else:
            self._number = char
            self._number_state = {"-": "sign", "0": "zero"}.get(char, "integer")

    def _check_string_prefix(self) -> None:
        if self._string_mode == "key":
            frame = self._frames[-1]
            if frame.schema.get("additionalProperties", True) is False:
                assert isinstance(frame.value, dict)
                unused = set(frame.schema.get("properties", {})) - frame.value.keys()
                if not any(key.startswith(self._string) for key in unused):
                    raise _InvalidJSONPrefix("Unexpected object property prefix")
        else:
            schema = self._value_schema()
            options = schema.get("enum")
            if "const" in schema:
                options = (schema["const"],)
            if options is not None and not any(
                isinstance(option, str) and option.startswith(self._string) for option in options
            ):
                raise _InvalidJSONPrefix("String prefix disagrees with the schema")

    def _string_char(self, char: str) -> None:
        if self._hex is not None:
            if char not in _JSON_HEX:
                raise _InvalidJSONPrefix("Invalid Unicode escape")
            self._hex += char
            if len(self._hex) < 4:
                return
            codepoint = int(self._hex, 16)
            self._hex = None
            high = self._high_surrogate
            if high is not None:
                if not 0xDC00 <= codepoint <= 0xDFFF:
                    raise _InvalidJSONPrefix("Expected the low Unicode surrogate")
                codepoint = 0x10000 + ((high - 0xD800) << 10) + codepoint - 0xDC00
                self._high_surrogate = None
            elif 0xD800 <= codepoint <= 0xDBFF:
                self._high_surrogate = codepoint
                return
            elif 0xDC00 <= codepoint <= 0xDFFF:
                raise _InvalidJSONPrefix("Unexpected low Unicode surrogate")
            char = chr(codepoint)
        elif self._escape:
            self._escape = False
            if char == "u":
                self._hex = ""
                return
            if self._high_surrogate is not None or char not in _JSON_ESCAPES:
                raise _InvalidJSONPrefix("Invalid escape sequence")
            char = _JSON_ESCAPES[char]
        elif char == "\\":
            self._escape = True
            return
        elif self._high_surrogate is not None or ord(char) < 0x20:
            raise _InvalidJSONPrefix("Invalid character in JSON string")
        elif char == '"':
            if self._string_mode == "key":
                frame = self._frames[-1]
                if self._string in frame.value:
                    raise _InvalidJSONPrefix("Duplicate object property")
                frame.key, frame.state = self._string, "colon"
                self._value_schema()
            else:
                self._finish_value(self._string)
            self._string_mode, self._string = None, ""
            return
        self._string += char
        self._check_string_prefix()

    def _number_value(self) -> Decimal:
        try:
            return Decimal(self._number)
        except InvalidOperation as exc:
            raise _InvalidJSONPrefix("Number is outside the supported decimal range") from exc

    def _number_prefix_possible(self) -> bool:
        schema = self._value_schema()
        mantissa, marker, exponent = self._number.lower().partition("e")
        digits = mantissa.lstrip("-").replace(".", "").lstrip("0")
        types = schema.get("type", _JSON_TYPES)
        if isinstance(types, str):
            types = (types,)
        integer_only = "integer" in types and "number" not in types
        if marker:
            value = Decimal(mantissa)
            # The adjusted exponent and the least stored digit must both fit Decimal.
            exp = value.as_tuple().exponent
            assert isinstance(exp, int)
            lower = MIN_ETINY - exp
            upper = MAX_EMAX - value.adjusted()
            if integer_only and digits:
                lower = max(lower, len(digits.rstrip("0")) - 1 - value.adjusted())
            given = exponent.lstrip("+-").lstrip("0")
            if exponent:
                limit = -lower if exponent.startswith("-") else upper
                limit_digits = str(limit)
                if limit < 0 or (len(given), given) > (len(limit_digits), limit_digits):
                    return False
        options = (schema["const"],) if "const" in schema else schema.get("enum")
        if options is None:
            return True

        for option in options:
            if type(option) not in (int, float, Decimal):
                continue
            target = Decimal(str(option)) if isinstance(option, float) else Decimal(option)
            if not target.is_finite():
                continue
            try:
                self._validate_value(schema, target)
            except _InvalidJSONPrefix:
                continue
            if not target:
                if not digits:
                    return True
                continue
            if mantissa.startswith("-") != target.is_signed():
                continue
            coefficient = "".join(map(str, target.as_tuple().digits)).rstrip("0")
            if not marker:
                if coefficient.startswith(digits) or digits.rstrip("0") == coefficient:
                    return True
            elif digits.rstrip("0") == coefficient:
                # The fixed mantissa has exactly one exponent that gives the target.
                shift = target.adjusted() - value.adjusted()
                if not lower <= shift <= upper:
                    continue
                if exponent and shift and exponent.startswith("-") != (shift < 0):
                    continue
                if str(abs(shift)).startswith(given):
                    return True
        return False

    def _number_char(self, char: str) -> bool:
        state = self._number_state
        next_state = ""
        if char in _JSON_DIGITS:
            if state == "sign":
                next_state = "zero" if char == "0" else "integer"
            else:
                next_state = {
                    "integer": "integer",
                    "dot": "fraction",
                    "fraction": "fraction",
                    "exp": "exponent",
                    "exp_sign": "exponent",
                    "exponent": "exponent",
                }.get(state, "")
        elif char == "." and state in {"zero", "integer"}:
            next_state = "dot"
        elif char in "eE" and state in {"zero", "integer", "fraction"}:
            next_state = "exp"
        elif char in "+-" and state == "exp":
            next_state = "exp_sign"
        if next_state:
            self._number += char
            self._number_state = next_state
            return True
        if state not in _JSON_NUMBER_END or char not in _JSON_SPACE + ",]}":
            raise _InvalidJSONPrefix("Invalid JSON number")
        self._finish_value(self._number_value())
        self._number_state, self._number = "", ""
        return False

    def _advance(self, char: str) -> None:
        if self._string_mode is not None:
            self._string_char(char)
            return
        if self._literal:
            if char != self._literal[0]:
                raise _InvalidJSONPrefix("Invalid literal")
            self._literal = self._literal[1:]
            if not self._literal:
                self._finish_value(self._literal_value)
            return
        if self._number_state and self._number_char(char):
            return
        if char in _JSON_SPACE:
            return
        if self._root_complete:
            raise _InvalidJSONPrefix("Trailing content after the root value")
        if not self._frames:
            self._start_value(char)
            return
        frame = self._frames[-1]
        object_frame = isinstance(frame.value, dict)
        close = "}" if object_frame else "]"
        if char == close and frame.state in {"first_key", "first_value", "end"}:
            self._frames.pop()
            self._finish_value(frame.value)
        elif frame.state in {"first_key", "key"} and char == '"':
            self._string_mode = "key"
            self._check_string_prefix()
        elif frame.state == "colon" and char == ":":
            frame.state = "value"
        elif frame.state == "end" and char == ",":
            frame.state = "key" if object_frame else "value"
        elif frame.state in {"first_value", "value"}:
            self._start_value(char)
        else:
            raise _InvalidJSONPrefix("Unexpected JSON delimiter")
