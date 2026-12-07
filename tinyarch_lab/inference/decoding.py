"""Small CPU reference implementations of serving and decoding mechanisms.

Prefix caching stores caller-provided block payloads, not synthetic hit estimates.
Speculative verification provides both greedy acceptance and distribution-
preserving stochastic acceptance/residual sampling. Latent thoughts reuse ModularLM's actual stack
and append hidden states as continuous embeddings; full prefixes are recomputed.
"""

from __future__ import annotations

import inspect
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.lm import ModularLM
from ..models.norms import build_norm


@dataclass
class _PrefixNode:
    children: dict[Hashable, _PrefixNode] = field(default_factory=dict)
    value: Any = None


class RadixPrefixCache:
    """Radix tree over hashable block keys, sharing prefixes across sessions.

    ``lookup`` returns (matched block count, payloads). Hits and misses count
    blocks, including all unmatched suffix blocks. Payloads can be KV tensors;
    ownership/lifetime and eviction are deliberately left to the caller.
    """

    def __init__(self) -> None:
        self.root = _PrefixNode()
        self.hits = self.misses = self.requests = 0

    def insert(self, block_keys: Sequence[Hashable], values: Sequence[Any] | None = None) -> None:
        if values is not None and len(values) != len(block_keys):
            raise ValueError("Provide one payload per block key")
        node = self.root
        for i, key in enumerate(block_keys):
            node = node.children.setdefault(key, _PrefixNode())
            if values is not None:
                node.value = values[i]

    def lookup(self, block_keys: Sequence[Hashable]) -> tuple[int, list[Any]]:
        node, values = self.root, []
        for key in block_keys:
            if key not in node.children:
                break
            node = node.children[key]
            values.append(node.value)
        matched = len(values)
        self.requests += 1
        self.hits += matched
        self.misses += len(block_keys) - matched
        return matched, values

    @property
    def hit_rate(self) -> float:
        return self.hits / max(1, self.hits + self.misses)

    def stats(self) -> dict[str, int | float]:
        return {"hits": self.hits, "misses": self.misses, "requests": self.requests, "hit_rate": self.hit_rate}

    def clear(self) -> None:
        self.root = _PrefixNode()
        self.hits = self.misses = self.requests = 0


def batch_invariant_linear_reduce(x: Tensor, weight: Tensor, tile_k: int = 16) -> Tensor:
    """Compute x @ weight.T with a batch-independent FP32 accumulation order.

    This deliberately slow reference never invokes shape-selected GEMM kernels.
    Each tile and its K elements are added in fixed order. FP64 inputs retain
    FP64 accumulation; lower precision inputs accumulate in FP32.
    """
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("Expected x[..., K] and weight[O, K]")
    if tile_k < 1 or x.device != weight.device:
        raise ValueError("tile_k must be positive and devices must match")
    dtype = torch.promote_types(x.dtype, weight.dtype)
    if not dtype.is_floating_point:
        raise TypeError("Floating point inputs are required")
    accum_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    a, w = x.to(accum_dtype), weight.to(accum_dtype)
    result = torch.zeros((*x.shape[:-1], weight.shape[0]), device=x.device, dtype=accum_dtype)
    for start in range(0, x.shape[-1], tile_k):
        subtotal = torch.zeros_like(result)
        for k in range(start, min(start + tile_k, x.shape[-1])):
            subtotal = subtotal + a[..., k, None] * w[:, k]
        result = result + subtotal
    return result.to(dtype)


def batch_invariant_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm with a fixed-order FP32 last-dimension reduction.

    Each feature is accumulated in the same order regardless of batch shape;
    the result retains x's dtype. This is a portable reference, not a fused kernel.
    """
    if x.ndim < 1 or x.shape[-1] == 0 or weight.shape != (x.shape[-1],):
        raise ValueError("Expected x[..., D] and weight[D] with D > 0")
    if x.device != weight.device or not eps > 0:
        raise ValueError("Devices must match and eps must be positive")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError("Floating point inputs are required")
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        squared_sum = torch.zeros_like(xf[..., :1])
        for k in range(x.shape[-1]):
            squared_sum = squared_sum + xf[..., k : k + 1].square()
        scale = torch.rsqrt(squared_sum / x.shape[-1] + eps)
        return (xf * scale * weight.float()).to(x.dtype)


def sample_deterministic_fp64(
    logits: Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    min_p: float = 0.05,
    generator: torch.Generator | None = None,
) -> Tensor:
    """FP64 Gumbel-max after nucleus and relative-probability filtering.

    A seeded generator makes repeated calls reproducible on the same backend.
    MPS uses CPU arithmetic because MPS does not support FP64 (use a CPU RNG).
    This does not promise identical streams under arbitrary batch regrouping.
    """
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError("Require temperature >= 0, top_p in (0,1], min_p in [0,1]")
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError("A nonempty vocabulary dimension is required")
    device = torch.device("cpu") if logits.device.type == "mps" else logits.device
    scores = logits.to(device=device, dtype=torch.float64)
    if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(-1).all():
        raise ValueError("Each row needs finite logits, without NaN or positive infinity")
    if temperature == 0:
        return scores.argmax(-1).to(logits.device)
    scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    ordered, indices = scores.sort(dim=-1, descending=True, stable=True)
    probabilities = ordered.softmax(-1)
    keep = probabilities.cumsum(-1) - probabilities < top_p
    keep &= probabilities >= min_p * probabilities[..., :1]
    filtered = torch.full_like(scores, -torch.inf)
    filtered.scatter_(-1, indices, ordered.masked_fill(~keep, -torch.inf))
    uniform = torch.rand(scores.shape, dtype=torch.float64, device=device, generator=generator)
    uniform = uniform.clamp(min=torch.finfo(torch.float64).tiny, max=1 - torch.finfo(torch.float64).eps)
    return (filtered - (-uniform.log()).log()).argmax(-1).to(logits.device)


class ConstrainedMaskDecoder:
    """Enforce an allowed-ID set or a grammar callback on each prefix.

    A callback receives a one-dimensional token prefix and returns allowed IDs
    (or a boolean vocabulary mask). Grammar state belongs to that callback.
    """

    def __init__(self, allowed_tokens: Sequence[int] | Callable[[Tensor], Any]):
        self.allowed_tokens = allowed_tokens

    def mask_logits(self, logits: Tensor, prefix: Tensor | None = None) -> Tensor:
        if logits.ndim not in (1, 2):
            raise ValueError("Expected [vocab] or [batch, vocab] logits")
        rows = logits.unsqueeze(0) if logits.ndim == 1 else logits
        masks = []
        for i in range(rows.shape[0]):
            if callable(self.allowed_tokens):
                if prefix is None:
                    raise ValueError("Grammar callbacks require a token prefix")
                allowed = self.allowed_tokens(prefix if prefix.ndim == 1 else prefix[i])
            else:
                allowed = self.allowed_tokens
            allowed = torch.as_tensor(allowed, device=logits.device)
            mask = torch.zeros(rows.shape[-1], device=logits.device, dtype=torch.bool)
            if allowed.dtype == torch.bool:
                if allowed.shape != mask.shape:
                    raise ValueError("Boolean grammar mask must match vocabulary")
                mask = allowed
            else:
                ids = allowed.long()
                if ids.ndim != 1 or (ids < 0).any() or (ids >= rows.shape[-1]).any():
                    raise ValueError("Allowed IDs must be a vector inside the vocabulary")
                mask[ids] = True
            if not mask.any():
                raise ValueError("Grammar permits no tokens")
            masks.append(mask)
        result = rows.masked_fill(~torch.stack(masks), -torch.inf)
        return result.squeeze(0) if logits.ndim == 1 else result

    def sample(self, logits: Tensor, prefix: Tensor | None = None, **kwargs: Any) -> Tensor:
        return sample_deterministic_fp64(self.mask_logits(logits, prefix), **kwargs)

    __call__ = mask_logits


def mtp_speculative_verify(draft_tokens: Tensor, target_logits_per_pos: Tensor) -> int | Tensor:
    """Accepted greedy prefix length; logits MUST predict the aligned draft token.

    Returns an int for [T] drafts, or a tensor for batched [..., T] drafts.
    Target logits must have been computed conditioned on preceding draft tokens.
    """
    if draft_tokens.ndim < 1 or target_logits_per_pos.shape[:-1] != draft_tokens.shape:
        raise ValueError("Expected drafts [..., T] and aligned target logits [..., T, V]")
    matches = draft_tokens.eq(target_logits_per_pos.argmax(-1))
    accepted = matches.long().cumprod(-1).sum(-1)
    return int(accepted) if accepted.ndim == 0 else accepted


class LatentReasoningController:
    """Continuous hidden-state thoughts followed by ordinary token decoding.

    Requires memory-free models and excludes shift1_fbt, whose custom forward
    cannot be represented by the shared stack entry point. No learned reasoning
    benefit is implied for a model that has not been trained with latent steps.
    """

    def __init__(self, model: ModularLM, thought_steps: int = 2):
        if thought_steps < 0:
            raise ValueError("thought_steps must be nonnegative")
        if thought_steps and (model.config.memory_aug != "none" or model.config.loop_mode == "shift1_fbt"):
            raise ValueError("Latent steps require memory-free models without shift1_fbt")
        if thought_steps and model.config.ffn in ("moe", "latent_moe") and model.config.moe_balance == "hash":
            raise ValueError("Hash-routed experts require discrete IDs for latent tokens")
        self.model, self.thought_steps = model, thought_steps

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Expected nonempty [batch, sequence] prompt")
        ids = input_ids
        embedded = self.model.token_embedding(ids)
        if self.thought_steps == 0:
            logits = self.model(ids, collect_telemetry=False)["logits"]
            return {"logits": logits, "embeddings": embedded, "latent_ids": ids, "thoughts": embedded[:, :0]}
        result = self.model._stack(embedded, ids, None, None, False)
        thoughts = []
        for _ in range(self.thought_steps):
            thought = result["hidden"][:, -1:]
            thoughts.append(thought)
            embedded = torch.cat((embedded, thought), dim=1)
            ids = torch.cat((ids, torch.zeros_like(ids[:, :1])), dim=1)
            result = self.model._stack(embedded, ids, None, None, False)
        return {
            "logits": self.model._logits(result["hidden"], ids),
            "embeddings": embedded,
            "latent_ids": ids,
            "thoughts": torch.cat(thoughts, 1) if thoughts else embedded[:, :0],
        }

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int = 8, **sampling: Any) -> Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        training = self.model.training
        self.model.eval()
        try:
            state = self.forward(input_ids)
            embedded, ids, logits = state["embeddings"], state["latent_ids"], state["logits"]
            generated = []
            for i in range(max_new_tokens):
                token = sample_deterministic_fp64(logits[:, -1], **sampling).unsqueeze(1)
                generated.append(token)
                if i + 1 < max_new_tokens:
                    ids = torch.cat((ids, token), 1)
                    if self.thought_steps == 0:
                        logits = self.model(ids, collect_telemetry=False)["logits"]
                        continue
                    embedded = torch.cat((embedded, self.model.token_embedding(token)), 1)
                    result = self.model._stack(embedded, ids, None, None, False)
                    logits = self.model._logits(result["hidden"], ids)
            return torch.cat([input_ids, *generated], 1)
        finally:
            self.model.train(training)

    def best_of_n(self, input_ids: Tensor, n: int, score_fn: Callable[[Tensor], float], **kwargs: Any) -> Tensor:
        if n < 1:
            raise ValueError("n must be positive")
        candidates = [self.generate(input_ids, **kwargs) for _ in range(n)]
        return max(candidates, key=score_fn)

    def majority_vote(
        self, input_ids: Tensor, n: int, answer_fn: Callable[[Tensor], Hashable] | None = None, **kwargs: Any
    ) -> Tensor:
        if n < 1 or input_ids.shape[0] != 1:
            raise ValueError("Majority voting requires n >= 1 and one prompt")
        candidates = [self.generate(input_ids, **kwargs) for _ in range(n)]
        key = answer_fn or (lambda sequence: tuple(sequence[0, input_ids.shape[1] :].tolist()))
        answers = [key(candidate) for candidate in candidates]
        winner = Counter(answers).most_common(1)[0][0]
        return candidates[answers.index(winner)]


@torch.no_grad()
def stochastic_speculative_verify(
    draft_tokens: Tensor,
    draft_probs: Tensor,
    target_probs: Tensor,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Verify one [T] draft using aligned [T,V] distributions (Leviathan 2023).

    Target may have T+1 rows to emit a bonus token after full acceptance.
    Returns tokens, accepted_prefix_length, and whether a replacement was drawn.
    """
    if draft_tokens.ndim != 1 or draft_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("draft_tokens must be an integer [T] tensor")
    n = draft_tokens.numel()
    if (
        draft_probs.ndim != 2
        or target_probs.ndim != 2
        or draft_probs.shape[0] != n
        or target_probs.shape[0] not in (n, n + 1)
        or draft_probs.shape[1] != target_probs.shape[1]
        or draft_probs.shape[1] == 0
    ):
        raise ValueError("Expected draft [T,V] and target [T or T+1,V] probabilities")
    if draft_probs.device != target_probs.device or draft_tokens.device != target_probs.device:
        raise ValueError("All inputs must share a device")
    for probs in (draft_probs, target_probs):
        if (
            not torch.isfinite(probs).all()
            or (probs < 0).any()
            or not torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=1e-5, rtol=1e-5)
        ):
            raise ValueError("Probability rows must be finite, nonnegative and normalized")
    if (draft_tokens < 0).any() or (draft_tokens >= draft_probs.shape[-1]).any():
        raise ValueError("Draft token outside vocabulary")
    for i in range(n):
        token = draft_tokens[i]
        q_raw, p_raw = draft_probs[i, token], target_probs[i, token]
        if q_raw <= 0:
            raise ValueError("A sampled draft token must have positive draft probability")
        q_row = draft_probs[i].double()
        q_row = q_row / q_row.sum()
        p_row = target_probs[i].double()
        p_row = p_row / p_row.sum()
        q_tok, p_tok = q_row[token], p_row[token]
        if torch.rand((), dtype=torch.float64, device=p_raw.device, generator=generator) >= (p_tok / q_tok).clamp(
            max=1
        ):
            residual = (p_row - q_row).clamp_min(0)
            res_sum = residual.sum()
            dist = residual / res_sum if res_sum > 0 else p_row
            replacement = torch.multinomial(dist, 1, generator=generator).to(draft_tokens.dtype)
            return {"tokens": torch.cat((draft_tokens[:i], replacement)), "accepted_prefix_length": i, "rejected": True}
    output = draft_tokens.clone()
    if target_probs.shape[0] == n + 1:
        bonus_row = target_probs[-1].double()
        bonus_row = bonus_row / bonus_row.sum()
        bonus = torch.multinomial(bonus_row, 1, generator=generator).to(draft_tokens.dtype)
        output = torch.cat((output, bonus))
    return {"tokens": output, "accepted_prefix_length": n, "rejected": False}


@torch.no_grad()
def jacobi_parallel_decode(model, prompt_ids, max_new_tokens=8, max_iters=8):
    """Synchronous Jacobi proposals, with exact greedy completion if unconverged.

    Requires a deterministic causal model. Counts all recomputed input tokens,
    including the serial completion needed when the iteration budget is short.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1 or max_new_tokens < 0 or max_iters < 0:
        raise ValueError("Require a nonempty [B,T] prompt and nonnegative budgets")
    was_training = model.training
    model.eval()
    tokens = torch.cat((prompt_ids, prompt_ids[:, -1:].expand(-1, max_new_tokens)), 1)
    length, count, iterations, certified = prompt_ids.shape[1], 0, 0, 0
    try:
        for _ in range(min(max_iters, max_new_tokens)):
            inputs = tokens[:, :-1]
            result = model(inputs)
            logits = result["logits"] if isinstance(result, dict) else result
            proposed = logits[:, length - 1 :].argmax(-1)
            count += inputs.numel()
            iterations += 1
            unchanged = torch.equal(tokens[:, length:], proposed)
            tokens[:, length:] = proposed
            certified += 1
            if unchanged:
                certified = max_new_tokens
                break
        # Each synchronous causal sweep certifies at least one further token.
        for i in range(certified, max_new_tokens):
            inputs = tokens[:, : length + i]
            result = model(inputs)
            logits = result["logits"] if isinstance(result, dict) else result
            tokens[:, length + i] = logits[:, -1].argmax(-1)
            count += inputs.numel()
        return {
            "tokens": tokens,
            "iterations": iterations,
            "recomputed_tokens": count,
            "serial_completion_tokens": max_new_tokens - certified,
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def streamed_gumbel_argmax(hidden, weight, tile_v=64, generator=None):
    """Vocab-tiled FP32 projection with RNG indexed in vocabulary-major order.

    One RNG draw per vocabulary index makes noise independent of tile_v. This
    reference avoids a full logits/noise tensor; it does not claim fused speed.
    """
    if hidden.ndim < 1 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[1] or weight.shape[0] < 1 or tile_v < 1:
        raise ValueError("Require hidden[...,D], weight[V,D], V>0 and tile_v>0")
    if hidden.device != weight.device or not torch.isfinite(hidden).all() or not torch.isfinite(weight).all():
        raise ValueError("Inputs must be finite and share a device")
    best = torch.full(hidden.shape[:-1], -torch.inf, device=hidden.device)
    ids = torch.zeros(hidden.shape[:-1], dtype=torch.long, device=hidden.device)
    row_max = best
    for start in range(0, weight.shape[0], tile_v):
        tile = batch_invariant_linear_reduce(hidden.float(), weight[start : start + tile_v].float())
        row_max = torch.maximum(row_max, tile.amax(-1))
    for start in range(0, weight.shape[0], tile_v):
        # Fixed reduction order also prevents tile-dependent GEMM rounding.
        logits = batch_invariant_linear_reduce(hidden.float(), weight[start : start + tile_v].float())
        for j in range(logits.shape[-1]):
            u = torch.rand(hidden.shape[:-1], device=hidden.device, generator=generator)
            u = u.clamp(torch.finfo(u.dtype).tiny, 1 - torch.finfo(u.dtype).eps)
            score = (logits[..., j] - row_max) - (-u.log()).log()
            better = score > best
            best = torch.where(better, score, best)
            ids = torch.where(better, start + j, ids)
    return ids


def _default_answer_key(candidate: Any) -> Hashable:
    if isinstance(candidate, Tensor):
        return tuple(candidate.detach().cpu().reshape(-1).tolist())
    if isinstance(candidate, Hashable):
        return candidate
    return repr(candidate)


def weighted_majority_vote(
    candidates: Sequence[Any],
    scores: Sequence[float] | Tensor,
    answer_fn: Callable[[Any], Hashable] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Aggregate candidate scores by canonical answer and return ``(winner, info)``."""
    if not candidates:
        raise ValueError("candidates must be nonempty")
    if isinstance(scores, Tensor):
        score_list = [float(x) for x in scores.detach().cpu().reshape(-1).tolist()]
    else:
        score_list = [float(x) for x in scores]
    if len(score_list) != len(candidates):
        raise ValueError("candidates and scores must have the same length")
    if any(not math.isfinite(s) for s in score_list):
        raise ValueError("scores must be finite")

    if min(score_list) < 0.0:
        max_s = max(score_list)
        exps = [math.exp(s - max_s) for s in score_list]
        total_e = sum(exps)
        weights = [e / total_e for e in exps]
    else:
        weights = score_list

    key_fn = answer_fn or _default_answer_key
    answer_weights: dict[Hashable, float] = defaultdict(float)
    answer_counts: dict[Hashable, int] = defaultdict(int)
    first_idx: dict[Hashable, int] = {}
    best_idx: dict[Hashable, int] = {}

    for idx, (cand, raw_s, w) in enumerate(zip(candidates, score_list, weights)):
        ans = key_fn(cand)
        answer_weights[ans] += w
        answer_counts[ans] += 1
        if ans not in first_idx:
            first_idx[ans] = idx
            best_idx[ans] = idx
        elif raw_s > score_list[best_idx[ans]]:
            best_idx[ans] = idx

    winner_ans = max(
        answer_weights,
        key=lambda a: (answer_weights[a], answer_counts[a], -first_idx[a]),
    )
    info = {
        "winner_answer": winner_ans,
        "answer_weights": dict(answer_weights),
        "answer_counts": dict(answer_counts),
        "winner_weight": float(answer_weights[winner_ans]),
        "total_weight": float(sum(answer_weights.values())),
        "num_candidates": len(candidates),
    }
    return candidates[best_idx[winner_ans]], info


def _positional_arity(fn: Callable[..., Any]) -> int:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 2
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 2
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            count += 1
    return count


def _aggregate_step_scores(step_scores: Sequence[float], agg: str) -> float:
    if not step_scores:
        return 0.0
    if agg == "min":
        return min(step_scores)
    if agg == "prod":
        if any(s < 0 for s in step_scores):
            raise ValueError("agg='prod' requires nonnegative step scores")
        return math.prod(step_scores)
    if agg == "last":
        return step_scores[-1]
    if agg == "mean":
        return sum(step_scores) / len(step_scores)
    return sum(step_scores)


def prm_step_beam_search(
    expand_fn: Callable[..., Sequence[Any]],
    prm_score_fn: Callable[..., Any],
    prompt: Any,
    *,
    beam_width: int = 4,
    branch_factor: int = 2,
    max_steps: int = 8,
    agg: str = "min",
) -> dict[str, Any]:
    """Process-reward-guided step-level beam search."""
    if beam_width < 1 or branch_factor < 1 or max_steps < 1:
        raise ValueError("beam_width, branch_factor, and max_steps must be positive")
    if agg not in {"min", "prod", "last", "mean", "sum"}:
        raise ValueError("agg must be one of 'min', 'prod', 'last', 'mean', 'sum'")

    expand_arity = _positional_arity(expand_fn)
    score_arity = _positional_arity(prm_score_fn)

    beams: list[dict[str, Any]] = [{"state": prompt, "step_scores": [], "score": 0.0, "done": False}]
    steps_run = 0
    for _ in range(max_steps):
        if all(beam["done"] for beam in beams):
            break
        steps_run += 1
        candidates: list[dict[str, Any]] = []
        for beam in beams:
            if beam["done"]:
                candidates.append(beam)
                continue
            expansions = expand_fn(beam["state"], branch_factor) if expand_arity >= 2 else expand_fn(beam["state"])
            expansion_list = list(expansions)[:branch_factor]
            if not expansion_list:
                candidates.append({**beam, "done": True})
                continue
            for item in expansion_list:
                if isinstance(item, dict) and "state" in item:
                    next_state = item["state"]
                    is_done = bool(item.get("done", False))
                elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], bool):
                    next_state, is_done = item
                else:
                    next_state, is_done = item, False

                raw = prm_score_fn(prompt, next_state) if score_arity >= 2 else prm_score_fn(next_state)
                if isinstance(raw, Tensor):
                    flat = [float(x) for x in raw.detach().cpu().reshape(-1).tolist()]
                    if len(flat) > 1:
                        step_scores = flat
                    elif len(flat) == 1:
                        step_scores = [*beam["step_scores"], flat[0]]
                    else:
                        raise ValueError("prm_score_fn returned an empty tensor")
                elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                    step_scores = [float(x) for x in raw]
                else:
                    step_scores = [*beam["step_scores"], float(raw)]
                if any(not math.isfinite(s) for s in step_scores):
                    raise ValueError("prm_score_fn must return finite scores")
                agg_score = _aggregate_step_scores(step_scores, agg)
                candidates.append(
                    {
                        "state": next_state,
                        "step_scores": step_scores,
                        "score": agg_score,
                        "done": is_done,
                    }
                )
        candidates.sort(key=lambda b: b["score"], reverse=True)
        beams = candidates[:beam_width]

    best = beams[0]
    return {
        "best": best["state"],
        "best_score": best["score"],
        "best_step_scores": list(best["step_scores"]),
        "beams": [
            {
                "state": b["state"],
                "score": b["score"],
                "step_scores": list(b["step_scores"]),
                "done": b["done"],
            }
            for b in beams
        ],
        "steps": steps_run,
        "agg": agg,
    }


class BudgetForcingController:
    """Enforce min/max thinking token bounds (s1 budget forcing)."""

    def __init__(
        self,
        min_think_tokens: int,
        max_think_tokens: int,
        end_think_id: int,
        wait_token_id: int | None = None,
    ) -> None:
        if min_think_tokens < 0 or max_think_tokens < min_think_tokens:
            raise ValueError("Require 0 <= min_think_tokens <= max_think_tokens")
        if end_think_id < 0 or (wait_token_id is not None and wait_token_id < 0):
            raise ValueError("Token IDs must be nonnegative")
        if wait_token_id == end_think_id:
            raise ValueError("wait_token_id must differ from end_think_id")
        self.min_think_tokens = int(min_think_tokens)
        self.max_think_tokens = int(max_think_tokens)
        self.end_think_id = int(end_think_id)
        self.wait_token_id = None if wait_token_id is None else int(wait_token_id)
        self.think_tokens = 0
        self.finished = False

    def reset(self) -> None:
        self.think_tokens = 0
        self.finished = False

    def should_suppress_end(self, think_tokens: int | None = None) -> bool:
        count = self.think_tokens if think_tokens is None else think_tokens
        return count < self.min_think_tokens

    def should_force_end(self, think_tokens: int | None = None) -> bool:
        count = self.think_tokens if think_tokens is None else think_tokens
        return count >= self.max_think_tokens

    def mask_logits(self, logits: Tensor, think_tokens: int | None = None) -> Tensor:
        if logits.ndim < 1 or self.end_think_id >= logits.shape[-1]:
            raise ValueError("logits must include end_think_id in the vocabulary axis")
        count = self.think_tokens if think_tokens is None else think_tokens
        if count >= self.max_think_tokens:
            forced = torch.full_like(logits, -torch.inf)
            end_val = logits[..., self.end_think_id]
            forced[..., self.end_think_id] = torch.where(torch.isfinite(end_val), end_val, torch.zeros_like(end_val))
            return forced
        if count < self.min_think_tokens:
            masked = logits.clone()
            masked[..., self.end_think_id] = -torch.inf
            return masked
        return logits

    def step(self, token_id: int | Tensor, think_tokens: int | None = None) -> int | Tensor:
        stateless = think_tokens is not None
        count = self.think_tokens if think_tokens is None else think_tokens
        if count < self.min_think_tokens and self.wait_token_id is None:
            premature = (
                token_id.eq(self.end_think_id).any() if isinstance(token_id, Tensor) else token_id == self.end_think_id
            )
            if premature:
                raise ValueError("Apply mask_logits before sampling or configure wait_token_id")
        if isinstance(token_id, Tensor):
            out = token_id.clone()
            if count >= self.max_think_tokens:
                out.fill_(self.end_think_id)
                if not stateless:
                    self.finished = True
            elif count < self.min_think_tokens and self.wait_token_id is not None:
                is_end = out.eq(self.end_think_id)
                out = torch.where(is_end, torch.full_like(out, self.wait_token_id), out)
                if not stateless:
                    self.think_tokens += 1
            else:
                if not stateless:
                    if bool(out.eq(self.end_think_id).all().item()):
                        self.finished = True
                    else:
                        self.think_tokens += 1
            return out

        tok = int(token_id)
        if count >= self.max_think_tokens:
            if not stateless:
                self.finished = True
            return self.end_think_id
        if tok == self.end_think_id:
            if count < self.min_think_tokens and self.wait_token_id is not None:
                if not stateless:
                    self.think_tokens += 1
                return self.wait_token_id
            if not stateless:
                self.finished = True
            return self.end_think_id
        if not stateless:
            self.think_tokens += 1
        return tok

    __call__ = mask_logits


class Eagle3DraftHead(nn.Module):
    """EAGLE-3 multi-layer feature fusion draft head with Training-Time Test unrolling."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        *,
        n_heads: int | None = None,
        d_ff: int | None = None,
        token_embedding: nn.Embedding | None = None,
        lm_head: nn.Linear | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model < 1 or vocab_size < 1:
            raise ValueError("d_model and vocab_size must be positive")
        heads = math.gcd(d_model, 4) if n_heads is None else int(n_heads)
        if heads < 1 or d_model % heads != 0:
            raise ValueError("n_heads must be positive and divide d_model")
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.n_heads = heads
        self.head_dim = self.d_model // self.n_heads
        hidden_ff = max(self.d_model, round(2.75 * self.d_model)) if d_ff is None else int(d_ff)

        self.token_embedding = (
            token_embedding if token_embedding is not None else nn.Embedding(self.vocab_size, self.d_model)
        )
        self.lm_head = lm_head if lm_head is not None else nn.Linear(self.d_model, self.vocab_size, bias=False)

        self.fc = nn.Linear(3 * self.d_model, self.d_model, bias=False)
        self.feature_norm = build_norm("rmsnorm", self.d_model, norm_eps)
        self.embed_proj = nn.Linear(2 * self.d_model, self.d_model, bias=False)

        self.attn_norm = build_norm("rmsnorm", self.d_model, norm_eps)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.mlp_norm = build_norm("rmsnorm", self.d_model, norm_eps)
        self.w_gate = nn.Linear(self.d_model, hidden_ff, bias=False)
        self.w_up = nn.Linear(self.d_model, hidden_ff, bias=False)
        self.w_down = nn.Linear(hidden_ff, self.d_model, bias=False)

        self.out_norm = build_norm("rmsnorm", self.d_model, norm_eps)

    def fuse_features(self, hidden_states: Sequence[Tensor] | Tensor) -> Tensor:
        if not isinstance(hidden_states, Tensor):
            if not isinstance(hidden_states, (tuple, list)) or len(hidden_states) != 3:
                raise ValueError("Eagle3DraftHead requires exactly 3 target hidden layers [h_low, h_mid, h_high]")
            base_shape = hidden_states[0].shape
            if len(base_shape) != 3 or base_shape[-1] != self.d_model:
                raise ValueError("Target hidden states must have shape [batch, seq_len, d_model]")
            if any(h.shape != base_shape for h in hidden_states[1:]):
                raise ValueError("Target hidden layers must have identical shapes")
            cat = torch.cat(hidden_states, dim=-1)
            return self.fc(cat)
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must be [batch, seq_len, d_model or 3*d_model]")
        if hidden_states.shape[-1] == 3 * self.d_model:
            return self.fc(hidden_states)
        if hidden_states.shape[-1] == self.d_model:
            return hidden_states
        raise ValueError("hidden_states last dim must equal d_model or 3*d_model")

    def forward(self, hidden_states: Sequence[Tensor] | Tensor, next_tokens: Tensor) -> dict[str, Tensor]:
        fused = self.fuse_features(hidden_states)
        if next_tokens.ndim != 2 or next_tokens.shape != fused.shape[:2]:
            raise ValueError("next_tokens must have shape [batch, seq_len] matching hidden_states")
        tok_emb = self.token_embedding(next_tokens).to(fused.dtype)
        x = self.embed_proj(torch.cat((tok_emb, self.feature_norm(fused)), dim=-1))

        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~causal, -torch.finfo(torch.float32).max)
            probs = scores.softmax(dim=-1)
            attn_out = (probs @ v.float()).to(x.dtype).transpose(1, 2).contiguous().view(b, t, self.d_model)
        x = x + self.o_proj(attn_out)

        m = self.mlp_norm(x)
        x = x + self.w_down(F.silu(self.w_gate(m)) * self.w_up(m))
        logits = self.lm_head(self.out_norm(x))
        return {"logits": logits, "hidden": x}

    def ttt_unroll_loss(
        self,
        hidden_states: Sequence[Tensor] | Tensor,
        input_ids: Tensor,
        target_logits: Tensor | None = None,
        *,
        targets: Tensor | None = None,
        unroll_steps: int = 3,
        decay: float = 0.8,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Training-Time Test unrolled draft loss over multi-step self-generated features."""
        if unroll_steps < 1 or decay <= 0 or not math.isfinite(decay):
            raise ValueError("unroll_steps must be >= 1 and decay must be positive")
        if input_ids.ndim != 2 or input_ids.shape[1] < 2:
            raise ValueError("input_ids must have shape [batch, seq_len >= 2]")
        g = self.fuse_features(hidden_states)
        if g.shape[:2] != input_ids.shape:
            raise ValueError("hidden_states batch/seq_len must match input_ids")
        t_len = input_ids.shape[1]
        if target_logits is not None:
            if target_logits.shape != (input_ids.shape[0], t_len, self.vocab_size):
                raise ValueError("target_logits must have shape [batch, seq_len, vocab_size]")
            t_logits_all = target_logits.detach().float()
            hard_targets = None
        else:
            t_logits_all = None
            if targets is None:
                hard_targets = F.pad(input_ids[:, 1:], (0, 1), value=-100)
            else:
                if targets.shape != input_ids.shape:
                    raise ValueError("targets must match input_ids shape")
                hard_targets = targets
        if mask is not None and mask.shape != input_ids.shape:
            raise ValueError("mask must match input_ids shape")

        steps = min(unroll_steps, t_len - 1)
        total_loss = g.new_zeros((), dtype=torch.float32)
        total_weight = 0.0
        cur_state = g
        for k in range(steps):
            length = t_len - 1 - k
            step_in_h = cur_state[:, :length]
            step_toks = input_ids[:, 1 + k : t_len]
            out = self.forward(step_in_h, step_toks)
            draft_logits = out["logits"].float()
            cur_state = out["hidden"]
            if t_logits_all is not None:
                active = (
                    mask[:, 1 + k : t_len].bool() if mask is not None else torch.ones_like(step_toks, dtype=torch.bool)
                )
                if not active.any():
                    continue
                tgt_logp = t_logits_all[:, 1 + k : t_len].masked_fill(~active[..., None], 0).log_softmax(-1)
                draft_logp = draft_logits.log_softmax(-1)
                prob = tgt_logp.exp()
                per_tok = (prob * (tgt_logp - draft_logp).masked_fill(prob == 0, 0)).sum(-1)
                if mask is not None:
                    w_mask = mask[:, 1 + k : t_len].to(per_tok.dtype)
                    step_loss = (torch.where(w_mask.bool(), per_tok, 0.0) * w_mask).sum() / w_mask.sum().clamp_min(1)
                else:
                    step_loss = per_tok.mean()
            else:
                assert hard_targets is not None
                step_tgt = hard_targets[:, 1 + k : t_len]
                valid = step_tgt.ne(-100)
                if mask is not None:
                    valid = valid & mask[:, 1 + k : t_len].bool()
                if not valid.any():
                    continue
                per_tok = F.cross_entropy(
                    draft_logits.reshape(-1, self.vocab_size),
                    step_tgt.masked_fill(~valid, -100).reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(step_tgt)
                w_mask = valid.to(per_tok.dtype)
                step_loss = (torch.where(valid, per_tok, 0.0) * w_mask).sum() / w_mask.sum().clamp_min(1)
            weight = decay**k
            total_loss = total_loss + weight * step_loss
            total_weight += weight
        return total_loss / total_weight if total_weight else cur_state.reshape(-1)[:0].sum()


def build_tree_attention_mask(parents: Sequence[int] | Tensor) -> Tensor:
    """Build an [N, N] boolean ancestor-inclusive attention mask from parent indices."""
    parent_list = parents.detach().cpu().tolist() if isinstance(parents, Tensor) else list(parents)
    n = len(parent_list)
    if n == 0:
        raise ValueError("parents must be nonempty")
    for i, p in enumerate(parent_list):
        if isinstance(p, bool) or not isinstance(p, int) or p < -1 or p >= n or p == i:
            raise ValueError(f"Invalid parent index {p!r} at node {i}")
    device = parents.device if isinstance(parents, Tensor) else torch.device("cpu")
    mask = torch.zeros((n, n), dtype=torch.bool, device=device)
    for i in range(n):
        cur = i
        steps = 0
        while cur != -1:
            mask[i, cur] = True
            cur = parent_list[cur]
            steps += 1
            if steps > n:
                raise ValueError("Cycle detected in tree parent indices")
    return mask


@torch.no_grad()
def tree_speculative_verify(
    tree_tokens: Tensor,
    parent_indices: Sequence[int] | Tensor,
    draft_probs: Tensor,
    target_probs: Tensor,
    stochastic: bool = True,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Verify a speculative token tree (greedy or SpecInfer exact residual sampling)."""
    if tree_tokens.ndim != 1 or tree_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("tree_tokens must be a 1-D integer tensor")
    n = tree_tokens.numel()
    if n == 0:
        raise ValueError("tree_tokens must be nonempty")
    parent_list = parent_indices.detach().cpu().tolist() if isinstance(parent_indices, Tensor) else list(parent_indices)
    if len(parent_list) != n:
        raise ValueError("parent_indices must match tree_tokens length")
    build_tree_attention_mask(parent_list)

    if (
        draft_probs.ndim != 2
        or target_probs.ndim != 2
        or draft_probs.shape[0] != n
        or target_probs.shape[0] not in (n, n + 1)
        or draft_probs.shape[1] != target_probs.shape[1]
        or draft_probs.shape[1] == 0
    ):
        raise ValueError("Expected draft_probs [N, V] and target_probs [N or N+1, V]")
    if draft_probs.device != target_probs.device or tree_tokens.device != target_probs.device:
        raise ValueError("All inputs must share a device")
    for probs in (draft_probs, target_probs):
        if (
            not torch.isfinite(probs).all()
            or (probs < 0).any()
            or not torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=1e-5, rtol=1e-5)
        ):
            raise ValueError("Probability rows must be finite, nonnegative and normalized")
    if (tree_tokens < 0).any() or (tree_tokens >= draft_probs.shape[-1]).any():
        raise ValueError("Tree token outside vocabulary")

    children: dict[int, list[int]] = defaultdict(list)
    for idx, p in enumerate(parent_list):
        children[p].append(idx)

    has_root_row = target_probs.shape[0] == n + 1
    accepted_indices: list[int] = []
    accepted_tokens: list[Tensor] = []
    cur_parent = -1
    rejected = False
    bonus_token: Tensor | None = None

    while True:
        kids = children.get(cur_parent, [])
        if not kids:
            if has_root_row and cur_parent >= 0:
                p_bonus = target_probs[cur_parent + 1]
                if stochastic:
                    p_bonus_norm = p_bonus.double()
                    p_bonus_norm = p_bonus_norm / p_bonus_norm.sum()
                    bonus_token = torch.multinomial(p_bonus_norm, 1, generator=generator).to(tree_tokens.dtype)
                else:
                    bonus_token = p_bonus.argmax(-1, keepdim=True).to(tree_tokens.dtype)
            break

        p_base = target_probs[cur_parent + 1] if has_root_row else target_probs[kids[0]]
        if not stochastic:
            target_tok = p_base.argmax(-1)
            matched_child = next((c for c in kids if tree_tokens[c].eq(target_tok)), None)
            if matched_child is not None:
                accepted_indices.append(matched_child)
                accepted_tokens.append(tree_tokens[matched_child : matched_child + 1])
                cur_parent = matched_child
            else:
                rejected = True
                bonus_token = target_tok.unsqueeze(0).to(tree_tokens.dtype)
                break
        else:
            p_cur = p_base.double()
            p_cur = p_cur / p_cur.sum()
            accepted_child = None
            for child in kids:
                tok = tree_tokens[child]
                q_raw = draft_probs[child]
                if q_raw[tok] <= 0:
                    raise ValueError("A sampled draft token must have positive draft probability")
                q = q_raw.double()
                q = q / q.sum()
                q_tok = q[tok]
                p_tok = p_cur[tok]
                u = torch.rand((), dtype=torch.float64, device=p_cur.device, generator=generator)
                if u < (p_tok / q_tok).clamp(max=1.0):
                    accepted_child = child
                    break
                residual = (p_cur - q).clamp_min(0.0)
                res_sum = residual.sum()
                if res_sum > 0:
                    p_cur = residual / res_sum
                else:
                    # Residual mass is exhausted; never reset p_cur to another target row.
                    break

            if accepted_child is not None:
                accepted_indices.append(accepted_child)
                accepted_tokens.append(tree_tokens[accepted_child : accepted_child + 1])
                cur_parent = accepted_child
            else:
                rejected = True
                p_draw = p_cur / p_cur.sum()
                bonus_token = torch.multinomial(p_draw, 1, generator=generator).to(tree_tokens.dtype)
                break

    if bonus_token is not None:
        accepted_tokens.append(bonus_token)
    out_tokens = torch.cat(accepted_tokens, dim=0) if accepted_tokens else tree_tokens.new_empty((0,))
    return {
        "tokens": out_tokens,
        "accepted_indices": accepted_indices,
        "accepted_length": len(accepted_indices),
        "accepted_prefix_length": len(accepted_indices),
        "rejected": rejected,
    }


@dataclass
class _BoundedPrefixNode:
    key: Hashable | None = None
    parent: _BoundedPrefixNode | None = None
    children: dict[Hashable, _BoundedPrefixNode] = field(default_factory=dict)
    tier: str | None = None  # 'hbm' | 'dram' | None (root)
    value: Any = None
    last_access: float = 0.0
    access_seq: int = 0
    depth: int = 0


class BoundedPrefixCacheSimulator:
    """Bounded HBM/DRAM radix prefix cache with LRU leaf eviction, TTL expiry, and SSM replay metrics."""

    def __init__(
        self,
        hbm_blocks: int,
        dram_blocks: int = 0,
        ttl_s: float = 300.0,
        block_tokens: int = 16,
        ssm_checkpoint_stride: int | None = None,
        pcie_gb_s: float = 64.0,
        block_bytes: int = 1024 * 1024,
    ) -> None:
        if hbm_blocks < 0 or dram_blocks < 0 or (hbm_blocks + dram_blocks) < 1:
            raise ValueError("Require hbm_blocks >= 0, dram_blocks >= 0, and total capacity >= 1")
        if ttl_s <= 0 or not math.isfinite(ttl_s):
            raise ValueError("ttl_s must be positive and finite")
        if block_tokens < 1:
            raise ValueError("block_tokens must be positive")
        if ssm_checkpoint_stride is not None and ssm_checkpoint_stride < 1:
            raise ValueError("ssm_checkpoint_stride must be positive when set")
        if pcie_gb_s <= 0 or not math.isfinite(pcie_gb_s) or block_bytes < 1:
            raise ValueError("pcie_gb_s and block_bytes must be positive")

        self.hbm_blocks = int(hbm_blocks)
        self.dram_blocks = int(dram_blocks)
        self.ttl_s = float(ttl_s)
        self.block_tokens = int(block_tokens)
        self.ssm_checkpoint_stride = None if ssm_checkpoint_stride is None else int(ssm_checkpoint_stride)
        self.pcie_gb_s = float(pcie_gb_s)
        self.block_bytes = int(block_bytes)

        self.root = _BoundedPrefixNode(tier=None, depth=0)
        self._hbm_count = 0
        self._dram_count = 0
        self._seq = 0
        self._last_time = 0.0

        self.requests = 0
        self.hits = 0
        self.hbm_hits = 0
        self.dram_hits = 0
        self.misses = 0
        self.evictions = 0
        self.demotions = 0
        self.promotions = 0
        self.ttl_evictions = 0
        self.total_matched_tokens = 0
        self.ssm_recompute_tokens = 0
        self.pcie_transfer_bytes = 0
        self.pcie_transfer_ms = 0.0

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _resolve_time(self, now: float | None) -> float:
        if now is None:
            return self._last_time
        t = float(now)
        if not math.isfinite(t):
            raise ValueError("now must be finite")
        if t > self._last_time:
            self._last_time = t
        return t

    def _all_nodes(self) -> list[_BoundedPrefixNode]:
        nodes: list[_BoundedPrefixNode] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children.values())
        return nodes

    def _remove_subtree(self, node: _BoundedPrefixNode) -> int:
        removed = 0
        stack = [node]
        while stack:
            cur = stack.pop()
            stack.extend(cur.children.values())
            if cur.tier == "hbm":
                self._hbm_count -= 1
            elif cur.tier == "dram":
                self._dram_count -= 1
            removed += 1
        if node.parent is not None and node.key in node.parent.children:
            del node.parent.children[node.key]
        return removed

    def purge_expired(self, now: float | None = None) -> int:
        """Remove all blocks whose idle time reaches or exceeds ``ttl_s``."""
        now_t = self._resolve_time(now)
        expired_roots: list[_BoundedPrefixNode] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if now_t - node.last_access >= self.ttl_s:
                expired_roots.append(node)
            else:
                stack.extend(node.children.values())
        removed = 0
        for node in expired_roots:
            removed += self._remove_subtree(node)
        self.ttl_evictions += removed
        return removed

    def _evict_dram_leaf(self, protected: set[int] | None = None) -> bool:
        protected = protected or set()
        leaves = [
            node
            for node in self._all_nodes()
            if node.tier == "dram" and not node.children and id(node) not in protected
        ]
        if not leaves:
            return False
        victim = min(leaves, key=lambda n: (n.last_access, n.access_seq))
        assert victim.parent is not None
        del victim.parent.children[victim.key]
        self._dram_count -= 1
        self.evictions += 1
        return True

    def _evict_hbm_leaf(self, protected: set[int] | None = None) -> tuple[bool, int]:
        """Evict one HBM leaf (demoting to DRAM if available). Returns (evicted, pcie_bytes)."""
        protected = protected or set()
        leaves = [
            node
            for node in self._all_nodes()
            if node.tier == "hbm"
            and id(node) not in protected
            and all(child.tier != "hbm" for child in node.children.values())
        ]
        if not leaves:
            return False, 0
        victim = min(leaves, key=lambda n: (n.last_access, n.access_seq))
        if self.dram_blocks > 0:
            pcie_bytes = 0
            while self._dram_count >= self.dram_blocks:
                if not self._evict_dram_leaf(protected):
                    break
            if self._dram_count < self.dram_blocks:
                victim.tier = "dram"
                self._hbm_count -= 1
                self._dram_count += 1
                self.demotions += 1
                pcie_bytes += self.block_bytes
                return True, pcie_bytes
        if not victim.children:
            assert victim.parent is not None
            del victim.parent.children[victim.key]
            self._hbm_count -= 1
            self.evictions += 1
            return True, 0
        return False, 0

    def _protected_ancestors(self, node: _BoundedPrefixNode) -> set[int]:
        ids: set[int] = set()
        cur: _BoundedPrefixNode | None = node
        while cur is not None and cur is not self.root:
            ids.add(id(cur))
            cur = cur.parent
        return ids

    def access(
        self,
        block_keys: Sequence[Hashable],
        *,
        now: float | None = None,
        insert_missing: bool = True,
        values: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Lookup ``block_keys``, promote DRAM hits, insert missing suffix blocks, and report metrics."""
        if values is not None and len(values) != len(block_keys):
            raise ValueError("Provide one payload per block key")
        now_t = self._resolve_time(now)
        expired_now = self.purge_expired(now_t)

        matched_nodes: list[_BoundedPrefixNode] = []
        scan = self.root
        for key in block_keys:
            nxt = scan.children.get(key)
            if nxt is None:
                break
            matched_nodes.append(nxt)
            scan = nxt
        pinned_branch = {id(m) for m in matched_nodes}

        node = self.root
        matched = 0
        req_hbm_hits = 0
        req_dram_hits = 0
        req_promotions = 0
        req_pcie_bytes = 0
        matched_values: list[Any] = []

        for child in matched_nodes:
            child.last_access = now_t
            child.access_seq = self._next_seq()
            if child.tier == "hbm":
                req_hbm_hits += 1
            else:
                req_dram_hits += 1
                req_pcie_bytes += self.block_bytes
                if self.hbm_blocks > 0:
                    self._dram_count -= 1  # Reserve the incoming block’s slot for demotion.
                    protected = pinned_branch | self._protected_ancestors(child)
                    while self._hbm_count >= self.hbm_blocks:
                        evicted, demote_bytes = self._evict_hbm_leaf(protected)
                        req_pcie_bytes += demote_bytes
                        if not evicted:
                            break
                    if self._hbm_count < self.hbm_blocks:
                        child.tier = "hbm"
                        self._hbm_count += 1
                        req_promotions += 1
                        self.promotions += 1
                    else:
                        self._dram_count += 1
            matched_values.append(child.value)
            matched += 1
            node = child

        req_misses = len(block_keys) - matched
        inserted = 0
        if insert_missing and req_misses > 0:
            for offset, key in enumerate(block_keys[matched:]):
                val = None if values is None else values[matched + offset]
                protected = self._protected_ancestors(node)
                placed_tier: str | None = None
                if self.hbm_blocks > 0 and (node is self.root or node.tier == "hbm"):
                    while self._hbm_count >= self.hbm_blocks:
                        evicted, demote_bytes = self._evict_hbm_leaf(protected)
                        req_pcie_bytes += demote_bytes
                        if not evicted:
                            break
                    if self._hbm_count < self.hbm_blocks:
                        placed_tier = "hbm"
                if placed_tier is None and self.dram_blocks > 0:
                    while self._dram_count >= self.dram_blocks:
                        if not self._evict_dram_leaf(protected):
                            break
                    if self._dram_count < self.dram_blocks:
                        placed_tier = "dram"
                if placed_tier is None:
                    break
                new_node = _BoundedPrefixNode(
                    key=key,
                    parent=node,
                    tier=placed_tier,
                    value=val,
                    last_access=now_t,
                    access_seq=self._next_seq(),
                    depth=node.depth + 1,
                )
                node.children[key] = new_node
                if placed_tier == "hbm":
                    self._hbm_count += 1
                else:
                    self._dram_count += 1
                node = new_node
                inserted += 1

        matched_tokens = matched * self.block_tokens
        total_tokens = len(block_keys) * self.block_tokens
        suffix_tokens = req_misses * self.block_tokens
        if self.ssm_checkpoint_stride is not None:
            ssm_checkpoint_tokens = (matched_tokens // self.ssm_checkpoint_stride) * self.ssm_checkpoint_stride
            ssm_recompute_tokens = matched_tokens - ssm_checkpoint_tokens
        else:
            ssm_checkpoint_tokens = matched_tokens
            ssm_recompute_tokens = 0
        total_recompute_tokens = suffix_tokens + ssm_recompute_tokens
        pcie_ms = req_pcie_bytes / (self.pcie_gb_s * 1e9) * 1e3

        self.requests += 1
        self.hits += matched
        self.hbm_hits += req_hbm_hits
        self.dram_hits += req_dram_hits
        self.misses += req_misses
        self.total_matched_tokens += matched_tokens
        self.ssm_recompute_tokens += ssm_recompute_tokens
        self.pcie_transfer_bytes += req_pcie_bytes
        self.pcie_transfer_ms += pcie_ms

        return {
            "matched_blocks": matched,
            "hbm_hits": req_hbm_hits,
            "dram_hits": req_dram_hits,
            "misses": req_misses,
            "inserted_blocks": inserted,
            "expired_blocks": expired_now,
            "promotions": req_promotions,
            "matched_tokens": matched_tokens,
            "total_tokens": total_tokens,
            "ssm_checkpoint_tokens": ssm_checkpoint_tokens,
            "ssm_recompute_tokens": ssm_recompute_tokens,
            "total_recompute_tokens": total_recompute_tokens,
            "pcie_transfer_bytes": req_pcie_bytes,
            "pcie_transfer_ms": pcie_ms,
            "values": matched_values,
        }

    def insert(
        self,
        block_keys: Sequence[Hashable],
        values: Sequence[Any] | None = None,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        return self.access(block_keys, now=now, insert_missing=True, values=values)

    def lookup(
        self,
        block_keys: Sequence[Hashable],
        *,
        now: float | None = None,
    ) -> tuple[int, list[Any]]:
        res = self.access(block_keys, now=now, insert_missing=False)
        return res["matched_blocks"], res["values"]

    @property
    def hit_rate(self) -> float:
        return self.hits / max(1, self.hits + self.misses)

    def stats(self) -> dict[str, int | float]:
        return {
            "hbm_used": self._hbm_count,
            "dram_used": self._dram_count,
            "hbm_capacity": self.hbm_blocks,
            "dram_capacity": self.dram_blocks,
            "hits": self.hits,
            "hbm_hits": self.hbm_hits,
            "dram_hits": self.dram_hits,
            "misses": self.misses,
            "requests": self.requests,
            "hit_rate": self.hit_rate,
            "evictions": self.evictions,
            "demotions": self.demotions,
            "promotions": self.promotions,
            "ttl_evictions": self.ttl_evictions,
            "total_matched_tokens": self.total_matched_tokens,
            "ssm_recompute_tokens": self.ssm_recompute_tokens,
            "pcie_transfer_bytes": self.pcie_transfer_bytes,
            "pcie_transfer_ms": self.pcie_transfer_ms,
        }

    def clear(self) -> None:
        self.root = _BoundedPrefixNode(tier=None, depth=0)
        self._hbm_count = 0
        self._dram_count = 0
        self._seq = 0
        self._last_time = 0.0
        self.requests = 0
        self.hits = 0
        self.hbm_hits = 0
        self.dram_hits = 0
        self.misses = 0
        self.evictions = 0
        self.demotions = 0
        self.promotions = 0
        self.ttl_evictions = 0
        self.total_matched_tokens = 0
        self.ssm_recompute_tokens = 0
        self.pcie_transfer_bytes = 0
        self.pcie_transfer_ms = 0.0


class SparseRepairerDecoder:
    """Entropy-triggered full-attention KV refresh for sparse-attention decoding (arXiv:2611.38285).

    Monitors next-token Shannon entropy from sparse attention; when entropy exceeds
    ``entropy_threshold``, triggers a full-attention KV refresh that recomputes
    accumulated KV drift and optionally swaps in full-attention logits.
    """

    def __init__(
        self,
        entropy_threshold: float = 1.5,
        *,
        sparse_attention_ratio: float = 0.25,
        full_refresh_overhead: float = 1.0,
        sparse_step_cost: float | None = None,
    ) -> None:
        if isinstance(entropy_threshold, bool) or not math.isfinite(entropy_threshold) or entropy_threshold < 0.0:
            raise ValueError("entropy_threshold must be finite and nonnegative")
        if (
            isinstance(sparse_attention_ratio, bool)
            or not math.isfinite(sparse_attention_ratio)
            or not 0.0 < sparse_attention_ratio <= 1.0
        ):
            raise ValueError("sparse_attention_ratio must lie in (0, 1]")
        if (
            isinstance(full_refresh_overhead, bool)
            or not math.isfinite(full_refresh_overhead)
            or full_refresh_overhead <= 0.0
        ):
            raise ValueError("full_refresh_overhead must be finite and positive")
        if sparse_step_cost is not None and (
            isinstance(sparse_step_cost, bool) or not math.isfinite(sparse_step_cost) or sparse_step_cost <= 0.0
        ):
            raise ValueError("sparse_step_cost must be finite and positive")

        self.entropy_threshold = float(entropy_threshold)
        self.sparse_attention_ratio = float(sparse_attention_ratio)
        self.full_refresh_overhead = float(full_refresh_overhead)
        self.sparse_step_cost = (
            float(sparse_step_cost)
            if sparse_step_cost is not None
            else self.sparse_attention_ratio * self.full_refresh_overhead
        )

        self.steps = 0
        self.refresh_count = 0
        self.accumulated_drift_tokens = 0
        self.total_drift_recomputed_tokens = 0
        self.entropy_history: list[float] = []
        self.refresh_steps: list[int] = []

    @staticmethod
    def shannon_entropy(logits: Tensor) -> Tensor:
        """Compute numerically stable next-token Shannon entropy in nats along the vocabulary axis."""
        if logits.ndim < 1 or logits.shape[-1] == 0:
            raise ValueError("logits must have a nonempty vocabulary axis")
        scores = logits.float()
        if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(dim=-1).all():
            raise ValueError("Each row needs finite logits without NaN or +inf")
        log_probs = F.log_softmax(scores, dim=-1)
        probs = log_probs.exp()
        return -(probs * torch.where(probs > 0.0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)

    @property
    def refresh_rate(self) -> float:
        return self.refresh_count / max(1, self.steps)

    @property
    def estimated_latency_savings(self) -> float:
        if self.steps == 0:
            return 0.0
        baseline_cost = self.steps * self.full_refresh_overhead
        actual_cost = self.steps * self.sparse_step_cost + self.refresh_count * self.full_refresh_overhead
        return (baseline_cost - actual_cost) / baseline_cost

    def reset(self) -> None:
        self.steps = 0
        self.refresh_count = 0
        self.accumulated_drift_tokens = 0
        self.total_drift_recomputed_tokens = 0
        self.entropy_history.clear()
        self.refresh_steps.clear()

    def step(
        self,
        sparse_logits: Tensor,
        *,
        full_logits: Tensor | None = None,
        kv_drift_fn: Callable[[], Any] | None = None,
        full_logits_fn: Callable[[], Tensor] | None = None,
    ) -> dict[str, Any]:
        """Evaluate one decoding step; refresh KV cache via full attention if entropy exceeds threshold."""
        if full_logits is not None and full_logits.shape != sparse_logits.shape:
            raise ValueError("full_logits must match sparse_logits shape")
        entropy = self.shannon_entropy(sparse_logits)
        refresh_mask = entropy > self.entropy_threshold
        max_entropy = float(entropy.max().item())
        mean_entropy = float(entropy.mean().item())
        triggered = bool(refresh_mask.any().item())

        recomputed = 0
        refresh_result: Any = None
        if triggered:
            if kv_drift_fn is not None:
                refresh_result = kv_drift_fn()
            if full_logits_fn is not None:
                output_logits = full_logits_fn()
                if output_logits.shape != sparse_logits.shape:
                    raise ValueError("full_logits_fn must return logits matching sparse_logits shape")
            elif full_logits is not None:
                output_logits = full_logits
            else:
                output_logits = sparse_logits
        else:
            output_logits = sparse_logits

        self.steps += 1
        self.accumulated_drift_tokens += 1
        self.entropy_history.append(mean_entropy)

        if triggered:
            self.refresh_count += 1
            recomputed = self.accumulated_drift_tokens
            self.total_drift_recomputed_tokens += recomputed
            self.accumulated_drift_tokens = 0
            self.refresh_steps.append(self.steps)

        return {
            "logits": output_logits,
            "entropy": entropy,
            "max_entropy": max_entropy,
            "mean_entropy": mean_entropy,
            "refreshed": triggered,
            "refresh_mask": refresh_mask,
            "recomputed_drift_tokens": recomputed,
            "refresh_result": refresh_result,
            "refresh_count": self.refresh_count,
            "refresh_rate": self.refresh_rate,
            "estimated_latency_savings": self.estimated_latency_savings,
        }

    def decode_sequence(
        self,
        sparse_logits_seq: Tensor,
        full_logits_seq: Tensor | None = None,
        *,
        kv_drift_fn: Callable[[int], Any] | None = None,
    ) -> dict[str, Any]:
        """Process a ``[seq, vocab]`` or ``[batch, seq, vocab]`` sequence step by step."""
        if sparse_logits_seq.ndim not in (2, 3) or sparse_logits_seq.shape[-2] == 0:
            raise ValueError("Expected sparse_logits_seq of shape [seq, vocab] or [batch, seq, vocab]")
        if full_logits_seq is not None and full_logits_seq.shape != sparse_logits_seq.shape:
            raise ValueError("full_logits_seq must match sparse_logits_seq shape")
        seq_len = sparse_logits_seq.shape[-2]
        out_steps: list[Tensor] = []
        entropies: list[Tensor] = []
        refreshed_flags: list[bool] = []
        for t in range(seq_len):
            s_t = sparse_logits_seq[t] if sparse_logits_seq.ndim == 2 else sparse_logits_seq[:, t]
            f_t = None
            if full_logits_seq is not None:
                f_t = full_logits_seq[t] if full_logits_seq.ndim == 2 else full_logits_seq[:, t]
            cb = (lambda _t=t: kv_drift_fn(_t)) if kv_drift_fn is not None else None
            res = self.step(s_t, full_logits=f_t, kv_drift_fn=cb)
            out_steps.append(res["logits"])
            entropies.append(res["entropy"])
            refreshed_flags.append(res["refreshed"])
        stack_dim = 0 if sparse_logits_seq.ndim == 2 else 1
        return {
            "logits": torch.stack(out_steps, dim=stack_dim),
            "entropies": torch.stack(entropies, dim=stack_dim),
            "refreshed_flags": refreshed_flags,
            "refresh_count": self.refresh_count,
            "refresh_rate": self.refresh_rate,
            "total_drift_recomputed_tokens": self.total_drift_recomputed_tokens,
            "estimated_latency_savings": self.estimated_latency_savings,
        }

    def stats(self) -> dict[str, Any]:
        baseline_cost = self.steps * self.full_refresh_overhead
        actual_cost = self.steps * self.sparse_step_cost + self.refresh_count * self.full_refresh_overhead
        return {
            "steps": self.steps,
            "refresh_count": self.refresh_count,
            "refresh_rate": self.refresh_rate,
            "accumulated_drift_tokens": self.accumulated_drift_tokens,
            "total_drift_recomputed_tokens": self.total_drift_recomputed_tokens,
            "estimated_latency_savings": self.estimated_latency_savings,
            "estimated_speedup": (baseline_cost / actual_cost) if actual_cost > 0 else 1.0,
            "refresh_steps": list(self.refresh_steps),
        }


class LoopCDDecoder:
    """Zero-training Loop Contrastive Decoding (arXiv:2610.02185).

    Contrasts deep terminal-loop logits against shallow early-loop logits:
        logits_cd = (1 + alpha) * logits_deep - alpha * logits_shallow
    masked by the adaptive plausibility constraint:
        logits_deep >= log(beta) + max(logits_deep).
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.1,
        *,
        temperature: float = 1.0,
        top_p: float = 0.95,
        min_p: float = 0.0,
    ) -> None:
        if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and nonnegative")
        if isinstance(beta, bool) or not math.isfinite(beta) or not 0.0 < beta <= 1.0:
            raise ValueError("beta must lie in (0, 1]")
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and nonnegative")
        if not 0.0 < top_p <= 1.0 or not 0.0 <= min_p <= 1.0:
            raise ValueError("Require top_p in (0, 1] and min_p in [0, 1]")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.min_p = float(min_p)

    def contrastive_logits(self, logits_deep: Tensor, logits_shallow: Tensor) -> Tensor:
        """Compute plausibility-masked loop contrastive logits."""
        if logits_deep.shape != logits_shallow.shape:
            raise ValueError("logits_deep and logits_shallow must have identical shapes")
        if logits_deep.ndim < 1 or logits_deep.shape[-1] == 0:
            raise ValueError("logits must have a nonempty vocabulary axis")
        deep = logits_deep.float()
        shallow = logits_shallow.float()
        if (
            torch.isnan(deep).any()
            or torch.isposinf(deep).any()
            or torch.isnan(shallow).any()
            or torch.isposinf(shallow).any()
        ):
            raise ValueError("logits must not contain NaN or +inf")
        if not torch.isfinite(deep).any(dim=-1).all():
            raise ValueError("Each logits_deep row must contain at least one finite entry")

        max_deep = deep.amax(dim=-1, keepdim=True)
        threshold = math.log(self.beta) + max_deep
        plausible = deep >= threshold
        safe_shallow = torch.where(torch.isfinite(shallow), shallow, deep)
        raw_cd = (1.0 + self.alpha) * deep - self.alpha * safe_shallow
        safe_cd = torch.where(plausible, raw_cd, torch.full_like(raw_cd, -torch.inf))
        return safe_cd

    def decode_from_loop_logits(
        self,
        loop_logits: Sequence[Tensor] | Tensor,
        *,
        deep_idx: int = -1,
        shallow_idx: int = 0,
    ) -> Tensor:
        """Select shallow and deep passes from stacked/listed per-loop logits and apply LoopCD."""
        if isinstance(loop_logits, Tensor):
            if loop_logits.ndim < 2 or loop_logits.shape[0] < 2:
                raise ValueError("loop_logits tensor must have shape [n_loops >= 2, ..., vocab]")
            return self.contrastive_logits(loop_logits[deep_idx], loop_logits[shallow_idx])
        seq = list(loop_logits)
        if len(seq) < 2:
            raise ValueError("loop_logits sequence must contain at least 2 loop passes")
        return self.contrastive_logits(seq[deep_idx], seq[shallow_idx])

    def sample(
        self,
        logits_deep: Tensor,
        logits_shallow: Tensor,
        *,
        generator: torch.Generator | None = None,
        **sampling_kwargs: Any,
    ) -> Tensor:
        """Sample next token IDs from plausibility-masked LoopCD logits."""
        cd_logits = self.contrastive_logits(logits_deep, logits_shallow)
        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            **sampling_kwargs,
        }
        return sample_deterministic_fp64(cd_logits, generator=generator, **kwargs)

    __call__ = contrastive_logits


class TerminalLoopCacheController:
    """Terminal-loop KV and short-conv cache sharing for 1-pass decode (vLLM #69028).

    Given multi-loop prefill KV (and optional short-conv) caches of shape
    ``[n_loops, n_layers, ...]``, when ``loop_share_cache=True`` promotes the
    terminal loop pass's state into pass-0 slots, drops the remaining ``n_loops - 1``
    redundant slots, reports exact compression factor, and runs 1-pass decode.
    """

    def __init__(
        self,
        *,
        loop_share_cache: bool = True,
        terminal_loop_idx: int = -1,
    ) -> None:
        self.loop_share_cache = bool(loop_share_cache)
        self.terminal_loop_idx = int(terminal_loop_idx)

    def compress_prefill_cache(
        self,
        kv_cache: Tensor,
        conv_cache: Tensor | None = None,
    ) -> dict[str, Any]:
        """Promote terminal loop pass into pass-0 slots and drop redundant loop cache slots."""
        if kv_cache.ndim < 3 or kv_cache.shape[0] < 1 or kv_cache.shape[1] < 1:
            raise ValueError("kv_cache must have shape [n_loops >= 1, n_layers >= 1, ...]")
        n_loops, n_layers = int(kv_cache.shape[0]), int(kv_cache.shape[1])
        if conv_cache is not None:
            if conv_cache.ndim < 3 or conv_cache.shape[0] != n_loops or conv_cache.shape[1] != n_layers:
                raise ValueError("conv_cache must have shape [n_loops, n_layers, ...] matching kv_cache")
        term_idx = self.terminal_loop_idx
        if term_idx < -n_loops or term_idx >= n_loops:
            raise ValueError(f"terminal_loop_idx {term_idx} out of range for n_loops={n_loops}")
        resolved_idx = term_idx if term_idx >= 0 else (n_loops + term_idx)

        orig_bytes = kv_cache.numel() * kv_cache.element_size() + (
            conv_cache.numel() * conv_cache.element_size() if conv_cache is not None else 0
        )

        if self.loop_share_cache:
            # Promote terminal pass state directly into pass-0 slot [1, n_layers, ...]
            retained_kv = kv_cache[resolved_idx : resolved_idx + 1].clone()
            retained_conv = conv_cache[resolved_idx : resolved_idx + 1].clone() if conv_cache is not None else None
            dropped_slots = n_loops - 1
            decode_passes = 1
        else:
            retained_kv = kv_cache.clone()
            retained_conv = conv_cache.clone() if conv_cache is not None else None
            dropped_slots = 0
            decode_passes = n_loops

        comp_bytes = retained_kv.numel() * retained_kv.element_size() + (
            retained_conv.numel() * retained_conv.element_size() if retained_conv is not None else 0
        )
        compression_factor = orig_bytes / max(1, comp_bytes)

        return {
            "kv_cache": retained_kv,
            "conv_cache": retained_conv,
            "pass0_kv": retained_kv[0],
            "pass0_conv": retained_conv[0] if retained_conv is not None else None,
            "n_loops_original": n_loops,
            "n_loops_retained": int(retained_kv.shape[0]),
            "n_layers": n_layers,
            "terminal_loop_idx": resolved_idx,
            "dropped_slots": dropped_slots,
            "compression_factor": float(compression_factor),
            "original_bytes": int(orig_bytes),
            "compressed_bytes": int(comp_bytes),
            "decode_passes": decode_passes,
            "loop_share_cache": self.loop_share_cache,
        }

    def decode_step(
        self,
        step_fn: Callable[..., Any],
        token_ids: Tensor,
        compressed_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Run 1-pass decode (when ``loop_share_cache=True``) or full multi-loop decode."""
        kv_buf = compressed_state["kv_cache"]
        conv_buf = compressed_state.get("conv_cache")
        if kv_buf.ndim < 3 or kv_buf.shape[0] < 1:
            raise ValueError('compressed_state["kv_cache"] must have shape [n_slots >= 1, n_layers, ...]')
        n_slots = int(kv_buf.shape[0])
        passes = 1 if self.loop_share_cache else n_slots
        arity = _positional_arity(step_fn)

        updated_kv = list(kv_buf.clone().unbind(0))
        updated_conv = conv_buf.clone() if conv_buf is not None else None
        last_logits: Tensor | None = None

        for p in range(passes):
            kv_slot = updated_kv[p]
            conv_slot = updated_conv[p] if updated_conv is not None else None
            if arity >= 3:
                out = step_fn(token_ids, kv_slot, conv_slot)
            elif arity == 2:
                out = step_fn(token_ids, kv_slot)
            else:
                out = step_fn(token_ids)

            if isinstance(out, dict):
                last_logits = out["logits"]
                if "kv_cache" in out and out["kv_cache"] is not None:
                    updated_kv[p] = out["kv_cache"]
                if updated_conv is not None and "conv_cache" in out and out["conv_cache"] is not None:
                    updated_conv[p] = out["conv_cache"]
            elif isinstance(out, tuple):
                last_logits = out[0]
                if len(out) >= 2 and out[1] is not None:
                    updated_kv[p] = out[1]
                if updated_conv is not None and len(out) >= 3 and out[2] is not None:
                    updated_conv[p] = out[2]
            else:
                last_logits = out

        updated_kv = torch.stack(updated_kv)
        next_state = {
            **compressed_state,
            "kv_cache": updated_kv,
            "conv_cache": updated_conv,
            "pass0_kv": updated_kv[0],
            "pass0_conv": updated_conv[0] if updated_conv is not None else None,
        }
        return {
            "logits": last_logits,
            "state": next_state,
            "passes_executed": passes,
            "loop_share_cache": self.loop_share_cache,
        }


class MarconiPrefixEvictionEstimator:
    """FLOP-vs-byte hybrid SSM/KV prefix cache eviction policy (arXiv:2411.19379).

    Hybrid models combine linear-growth attention KV caches with fixed-size
    recurrent SSM states whose recomputation FLOPs grow with prefix length.
    Eviction ranks candidates by:
        utility = recency_weight * norm_recency + flop_weight * norm_flop_efficiency
    where ``flop_efficiency = saved_flops / (kv_bytes + ssm_bytes)``.
    """

    def __init__(
        self,
        *,
        flop_weight: float = 1.0,
        recency_weight: float = 1.0,
        flops_per_token_ssm: float = 1.0,
        flops_per_token_attn: float = 1.0,
    ) -> None:
        for name, val, _allow_zero in (
            ("flop_weight", flop_weight, True),
            ("recency_weight", recency_weight, True),
            ("flops_per_token_ssm", flops_per_token_ssm, True),
            ("flops_per_token_attn", flops_per_token_attn, True),
        ):
            if isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self.flop_weight = float(flop_weight)
        self.recency_weight = float(recency_weight)
        self.flops_per_token_ssm = float(flops_per_token_ssm)
        self.flops_per_token_attn = float(flops_per_token_attn)

    def estimate_entry_flops(
        self,
        prefix_tokens: int,
        *,
        kv_bytes: float,
        ssm_bytes: float = 0.0,
        saved_flops: float | None = None,
    ) -> dict[str, float]:
        """Compute saved FLOPs, total cache bytes, and FLOP efficiency (FLOPs/byte)."""
        if isinstance(prefix_tokens, bool) or prefix_tokens < 0:
            raise ValueError("prefix_tokens must be nonnegative")
        if (
            isinstance(kv_bytes, bool)
            or isinstance(ssm_bytes, bool)
            or not math.isfinite(kv_bytes)
            or not math.isfinite(ssm_bytes)
            or kv_bytes < 0.0
            or ssm_bytes < 0.0
        ):
            raise ValueError("kv_bytes and ssm_bytes must be finite and nonnegative")
        total_bytes = float(kv_bytes) + float(ssm_bytes)
        if total_bytes <= 0.0:
            raise ValueError("Total cache footprint kv_bytes + ssm_bytes must be positive")
        if saved_flops is not None:
            if isinstance(saved_flops, bool) or not math.isfinite(saved_flops) or saved_flops < 0.0:
                raise ValueError("saved_flops must be finite and nonnegative")
            flops = float(saved_flops)
        else:
            t = float(prefix_tokens)
            ssm_part = t * self.flops_per_token_ssm if ssm_bytes > 0.0 else 0.0
            attn_part = (0.5 * t * (t + 1.0)) * self.flops_per_token_attn if kv_bytes > 0.0 else 0.0
            flops = ssm_part + attn_part
        return {
            "saved_flops": float(flops),
            "total_bytes": total_bytes,
            "kv_bytes": float(kv_bytes),
            "ssm_bytes": float(ssm_bytes),
            "flop_efficiency": float(flops / total_bytes),
        }

    def score_candidates(self, entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score and sort cache entries ascending by eviction utility (first = evict first)."""
        if not entries:
            return []
        enriched: list[dict[str, Any]] = []
        recencies: list[float] = []
        efficiencies: list[float] = []
        for idx, entry in enumerate(entries):
            key = entry.get("key", entry.get("id", idx))
            last_access = float(entry.get("last_access", 0.0))
            if not math.isfinite(last_access):
                raise ValueError("last_access must be finite")
            kv_b = float(entry.get("kv_bytes", 0.0))
            ssm_b = float(entry.get("ssm_bytes", 0.0))
            prefix_tokens = int(entry.get("prefix_tokens", 0))
            saved_flops = entry.get("saved_flops")
            metrics = self.estimate_entry_flops(
                prefix_tokens,
                kv_bytes=kv_b,
                ssm_bytes=ssm_b,
                saved_flops=saved_flops,
            )
            recencies.append(last_access)
            efficiencies.append(metrics["flop_efficiency"])
            enriched.append(
                {
                    "key": key,
                    "last_access": last_access,
                    "prefix_tokens": prefix_tokens,
                    **metrics,
                }
            )

        min_r, max_r = min(recencies), max(recencies)
        span_r = max_r - min_r
        min_e, max_e = min(efficiencies), max(efficiencies)
        span_e = max_e - min_e

        for item in enriched:
            norm_rec = (item["last_access"] - min_r) / span_r if span_r > 0.0 else 1.0
            norm_eff = (item["flop_efficiency"] - min_e) / span_e if span_e > 0.0 else 1.0
            item["norm_recency"] = float(norm_rec)
            item["norm_flop_efficiency"] = float(norm_eff)
            item["utility"] = float(self.recency_weight * norm_rec + self.flop_weight * norm_eff)

        enriched.sort(key=lambda d: (d["utility"], d["last_access"], -d["flop_efficiency"]))
        return enriched

    def select_victims(
        self,
        entries: Sequence[dict[str, Any]],
        bytes_to_free: float,
    ) -> dict[str, Any]:
        """Select lowest-utility cache entries until at least ``bytes_to_free`` bytes are freed."""
        if isinstance(bytes_to_free, bool) or not math.isfinite(bytes_to_free) or bytes_to_free < 0.0:
            raise ValueError("bytes_to_free must be finite and nonnegative")
        scored = self.score_candidates(entries)
        evicted: list[dict[str, Any]] = []
        retained: list[dict[str, Any]] = []
        freed = 0.0
        flops_lost = 0.0
        for item in scored:
            if freed < bytes_to_free:
                evicted.append(item)
                freed += item["total_bytes"]
                flops_lost += item["saved_flops"]
            else:
                retained.append(item)
        return {
            "evicted_keys": [item["key"] for item in evicted],
            "retained_keys": [item["key"] for item in retained],
            "freed_bytes": float(freed),
            "shortfall_bytes": float(max(0.0, bytes_to_free - freed)),
            "saved_flops_lost": float(flops_lost),
            "scored_entries": scored,
        }

    def compare_against_lru(
        self,
        entries: Sequence[dict[str, Any]],
        bytes_to_free: float,
    ) -> dict[str, Any]:
        """Compare Marconi FLOP-aware eviction against pure LRU (``flop_weight=0.0``)."""
        marconi = self.select_victims(entries, bytes_to_free)
        lru_est = MarconiPrefixEvictionEstimator(
            flop_weight=0.0,
            recency_weight=max(self.recency_weight, 1.0),
            flops_per_token_ssm=self.flops_per_token_ssm,
            flops_per_token_attn=self.flops_per_token_attn,
        )
        lru = lru_est.select_victims(entries, bytes_to_free)
        return {
            "marconi_evicted_keys": marconi["evicted_keys"],
            "lru_evicted_keys": lru["evicted_keys"],
            "marconi_flops_lost": marconi["saved_flops_lost"],
            "lru_flops_lost": lru["saved_flops_lost"],
            "flops_saved_vs_lru": float(lru["saved_flops_lost"] - marconi["saved_flops_lost"]),
        }
