"""Token-weighted language evaluation and deterministic, synthetic micro probes.

These probes measure next-token exact match on explicitly encoded tasks; they are
not the full RULER benchmark or a proof of a model's circuit complexity class.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F


def _device(model):
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


@contextmanager
def _evaluation(model):
    # Restore every submodule's flag, including intentionally frozen/eval layers.
    flags = [(module, module.training) for module in model.modules()] if hasattr(model, "modules") else []
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in flags:
            module.training = training


def _logits(model, inputs):
    output = model(inputs)
    if isinstance(output, Mapping):
        output = output["logits"]
    elif hasattr(output, "logits"):
        output = output.logits
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 3:
        raise ValueError("model must return logits of shape [batch, sequence, vocabulary]")
    return output.float()


def _batch(batch, device, pad_id=-100):
    meta = batch if isinstance(batch, Mapping) else {}
    inputs = torch.as_tensor(meta.get("input_ids", batch), dtype=torch.long, device=device)
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
    if inputs.ndim != 2:
        raise ValueError("input_ids must have one or two dimensions")
    explicit = "targets" in meta or "labels" in meta
    if "cu_seqlens" in meta and not explicit:
        raise ValueError("packed batches require explicitly aligned targets or labels")
    if explicit:
        targets = torch.as_tensor(meta.get("targets", meta.get("labels")), dtype=torch.long, device=device)
        if targets.ndim == 1:
            targets = targets.unsqueeze(0)
    else:
        targets, inputs = inputs[:, 1:], inputs[:, :-1]
    if inputs.shape != targets.shape or inputs.numel() == 0:
        raise ValueError("inputs and targets must have matching, nonempty shapes")
    valid = (targets != pad_id) & (targets != -100)
    if "loss_mask" in meta:
        mask = torch.as_tensor(meta["loss_mask"], dtype=torch.bool, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != targets.shape:
            raise ValueError("loss_mask must align with targets")
        valid &= mask
    return inputs, targets, valid, meta


def _segments(meta, inputs):
    """Validate flat packed boundaries; each segment is an independent sequence."""
    if "cu_seqlens" not in meta:
        return [(0, inputs.shape[1])]
    boundaries = torch.as_tensor(meta["cu_seqlens"])
    if (
        inputs.shape[0] != 1
        or boundaries.ndim != 1
        or boundaries.numel() < 2
        or boundaries.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    ):
        raise ValueError("cu_seqlens requires one flat sequence and a 1D integer boundary array")
    values = boundaries.tolist()
    if values[0] != 0 or values[-1] != inputs.shape[1] or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("cu_seqlens must increase strictly from 0 to the packed token count")
    segments = list(zip(values, values[1:]))
    if "max_seqlen" in meta and int(meta["max_seqlen"]) != max(b - a for a, b in segments):
        raise ValueError("max_seqlen does not match cu_seqlens")
    return segments


def _nll(model, inputs, targets, valid, meta):
    # Reference-safe varlen evaluation: separate calls reset attention/recurrent
    # context and positions, without assuming a model implements packed kernels.
    losses = []
    for start, end in _segments(meta, inputs):
        logits = _logits(model, inputs[:, start:end])
        segment_targets = targets[:, start:end]
        segment_valid = valid[:, start:end]
        if logits.shape[:2] != segment_targets.shape:
            raise ValueError("logits do not align with targets")
        safe_targets = segment_targets.masked_fill(~segment_valid, -100)
        loss = F.cross_entropy(
            logits.flatten(0, 1), safe_targets.flatten(), reduction="none", ignore_index=-100
        ).reshape(segment_targets.shape)
        if not torch.where(segment_valid, torch.isfinite(loss), True).all():
            raise ValueError("non-finite NLL encountered on scored targets")
        losses.append(loss)
    return torch.cat(losses, dim=1)


def _positions(meta, inputs):
    positions = [torch.arange(1, end - start + 1, device=inputs.device) for start, end in _segments(meta, inputs)]
    return torch.cat(positions).expand_as(inputs)


def _byte_count(meta, targets, valid):
    """Count only scored target bytes; never infer byte length from token IDs."""
    if "num_bytes" in meta:
        count = float(meta["num_bytes"])
    else:
        lengths = meta.get("target_byte_lengths", meta.get("bytes_per_token"))
        if lengths is None and "tokenizer" in meta:
            tokenizer = meta["tokenizer"]
            ids = (
                targets.detach().cpu()[valid.detach().cpu()] if targets.device.type == "xla" else targets[valid]
            ).tolist()
            lengths = tokenizer.bytes_per_token(ids)
            lengths = torch.as_tensor(lengths).detach().cpu().to(torch.float64)
            if lengths.ndim != 1 or lengths.numel() != len(ids):
                raise ValueError("tokenizer must return one byte length per scored token")
            count = float(lengths.sum())
            if not torch.isfinite(lengths).all() or (lengths < 0).any():
                raise ValueError("byte lengths must be finite and nonnegative")
            return count
        if lengths is None:
            raise ValueError(
                "exact BPB requires num_bytes (scored targets only), target_byte_lengths, or tokenizer metadata"
            )
        lengths = torch.as_tensor(lengths).detach().cpu().to(torch.float64)
        if lengths.ndim == 1 and targets.shape[0] == 1:
            lengths = lengths.unsqueeze(0)
        if lengths.shape != targets.shape:
            raise ValueError("target_byte_lengths must align with targets")
        if not torch.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("byte lengths must be finite and nonnegative")
        count = float(lengths[valid.detach().cpu()].sum())
    if not math.isfinite(count) or count < 0:
        raise ValueError("num_bytes must be finite and nonnegative")
    return count


def evaluate_bpb_and_cdf(model, token_batches, pad_id=-100) -> dict:
    """Compute FP32 NLL, exact BPB, and empirical token NLL quantiles.

    Batches may be mappings with aligned input_ids/targets (or labels), or raw
    sequences shifted internally. Exact BPB requires mapping metadata:
    ``num_bytes`` for scored targets, aligned ``target_byte_lengths``, or a
    ``tokenizer`` exposing bytes_per_token(ids). Special tokens carry zero bytes.
    Packed cu_seqlens are evaluated as independent model calls. Quantiles retain
    all scored token NLLs in CPU memory.
    """
    losses, total_bytes = [], 0.0
    with _evaluation(model):
        for batch in token_batches:
            x, y, valid, meta = _batch(batch, _device(model), pad_id)
            total_bytes += _byte_count(meta, y, valid)
            nll = _nll(model, x, y, valid, meta)
            if x.device.type == "xla":
                losses.append(nll.detach().cpu()[valid.detach().cpu()])
            else:
                losses.append(nll[valid].cpu())
    values = torch.cat(losses) if losses else torch.empty(0)
    if not values.numel() or total_bytes <= 0:
        raise ValueError("evaluation requires scored tokens and positive target byte count")
    # NumPy's partition-based quantile has no torch.quantile 2**24-element limit.
    import numpy as np

    total_nll = float(values.sum(dtype=torch.float64))
    names = ("p50", "p90", "p95", "p99", "p99.9")
    cutoffs = np.quantile(values.numpy(), [0.5, 0.9, 0.95, 0.99, 0.999], overwrite_input=True)
    quantiles = dict(zip(names, map(float, cutoffs)))
    return {
        "val_loss": total_nll / values.numel(),
        "val_bpb": total_nll / (total_bytes * math.log(2)),
        "nll_quantiles": quantiles,
        "num_tokens": values.numel(),
        "num_bytes": total_bytes,
        **quantiles,
    }


def evaluate_long_ppl_slope(model, long_batches, bucket_edges=(16, 32, 64, 128)) -> dict:
    """Fit mean token loss vs log target position, using inclusive bucket ends.

    Targets are at positions 1..T (zero-based source-token positions after a
    next-token shift), reset at each packed segment. Overflow is retained. The slope is descriptive evidence,
    not proof of causal use of distant context; compare controlled baselines.
    """
    edges = tuple(bucket_edges)
    if not edges or any(int(e) != e or e <= 0 for e in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("bucket_edges must be strictly increasing positive integers")
    sums, log_sums, counts = [0.0] * (len(edges) + 1), [0.0] * (len(edges) + 1), [0] * (len(edges) + 1)
    with _evaluation(model):
        for batch in long_batches:
            x, y, valid, meta = _batch(batch, _device(model))
            nll = _nll(model, x, y, valid, meta)
            positions = _positions(meta, x)
            buckets = torch.bucketize(positions.contiguous(), torch.tensor(edges, device=y.device), right=False)
            for idx in range(len(counts)):
                mask = valid & (buckets == idx)
                counts[idx] += int(mask.sum())
                sums[idx] += float(nll[mask].detach().cpu().double().sum())
                log_sums[idx] += float(positions[mask].detach().cpu().double().log().sum())
    if not sum(counts):
        raise ValueError("evaluation requires scored tokens")
    labels = [f"1-{edges[0]}"] + [f"{a + 1}-{b}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1] + 1}+"]
    xs = [s / n for s, n in zip(log_sums, counts) if n]
    ys = [s / n for s, n in zip(sums, counts) if n]
    xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
    denominator = sum((x - xm) ** 2 for x in xs)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denominator if denominator else None
    return {
        "loss_by_bucket": {key: s / n if n else None for key, s, n in zip(labels, sums, counts)},
        "tokens_by_bucket": dict(zip(labels, counts)),
        "slope": slope,
        "slope_vs_log_t": slope,
    }


def _validate_probe(vocab_size, seq_len):
    if vocab_size < 16 or seq_len < 8:
        raise ValueError("micro probes require vocab_size >= 16 and seq_len >= 8")


def _score(model, prompts, answers):
    # Prompts always have equal length, so no padding changes recurrent states.
    with _evaluation(model):
        x = torch.tensor(prompts, dtype=torch.long, device=_device(model))
        targets = torch.tensor(answers, dtype=torch.long, device=x.device)
        logits = _logits(model, x)[:, -1]
        correct = int((logits.argmax(-1) == targets).sum())
        loss = float(F.cross_entropy(logits, targets))
    return {"accuracy": correct / len(answers), "correct": correct, "trials": len(answers), "loss": loss}


def evaluate_phonebook(model, vocab_size, seq_len, n_pairs_list=(4, 8, 16), seed=42) -> dict:
    """Retrieve a value after [key,value] records followed by [query,key].

    Keys/values use separate vocabulary ranges; each key is queried across four
    independently drawn books. Noise token 0 and query marker 1 are reserved.
    """
    _validate_probe(vocab_size, seq_len)
    rng, results = random.Random(seed), {}
    midpoint = (vocab_size + 2) // 2
    for n_pairs in n_pairs_list:
        if not isinstance(n_pairs, int) or n_pairs <= 0 or n_pairs > midpoint - 2 or 2 * n_pairs + 2 > seq_len:
            raise ValueError("pair count must fit unique keys and sequence length")
        prompts, answers = [], []
        for _ in range(4):
            keys = rng.sample(range(2, midpoint), n_pairs)
            values = [rng.randrange(midpoint, vocab_size) for _ in keys]
            records = list(itertools.chain.from_iterable(zip(keys, values)))
            for key, value in zip(keys, values):
                prompts.append(records + [0] * (seq_len - len(records) - 2) + [1, key])
                answers.append(value)
        results[n_pairs] = _score(model, prompts, answers)
    if not results:
        raise ValueError("n_pairs_list cannot be empty")
    return {"by_n_pairs": results, "seed": seed, "task": "phonebook_exact_match"}


def evaluate_ruler_micro(model, vocab_size, seq_len, seed=42) -> dict:
    """Three token-coded retrieval tasks, not official RULER scores.

    niah: [1,value] amid zero noise, query 1. variable_tracking: repeated
    [variable,value] assignments, query [1,variable], return latest value.
    freq_aggregation: count a stream over tokens 4..7, query 1, return mode.
    """
    _validate_probe(vocab_size, seq_len)
    rng, result = random.Random(seed), {}
    for task in ("niah", "variable_tracking", "freq_aggregation"):
        prompts, answers = [], []
        for _ in range(32):
            if task == "niah":
                answer = rng.randrange(4, vocab_size)
                prompt = [0] * (seq_len - 1) + [1]
                position = rng.randrange(seq_len - 2)
                prompt[position : position + 2] = [1, answer]
            elif task == "variable_tracking":
                records: list[int] = []
                state: dict[int, int] = {}
                # Both variables assigned initially, then overwritten randomly.
                for i in range((seq_len - 2) // 2):
                    key = 2 + i if i < 2 else rng.choice((2, 3))
                    value = rng.randrange(4, vocab_size)
                    records.extend((key, value))
                    state[key] = value
                key = rng.choice((2, 3))
                prompt = records + [0] * (seq_len - len(records) - 2) + [1, key]
                answer = state[key]
            else:
                # Force a unique mode without a positional answer shortcut.
                answer = rng.randrange(4, 8)
                others = [x for x in range(4, 8) if x != answer]
                stream = [answer] * ((seq_len - 1) // 2 + 1)
                stream += [rng.choice(others) for _ in range(seq_len - 1 - len(stream))]
                rng.shuffle(stream)
                prompt = stream + [1]
            prompts.append(prompt)
            answers.append(answer)
        result[task] = _score(model, prompts, answers)
    return {**result, "seed": seed, "benchmark": "ruler_inspired_micro"}


def evaluate_state_tracking_nc1(model, vocab_size, seq_len, depth=8, seed=42) -> dict:
    """Token-coded parity, sum mod 5, and noncommutative S5 tracking.

    Operation tokens 2/3 encode a transposition (0 1) and a 5-cycle. The
    Queries [1,2] and [1,3] select parity and sum mod 5 respectively. The
    permutation query [1,point] asks for the image of a point (tokens 4..8).
    These finite micro probes do not establish NC1/TC0 class separation.
    """
    _validate_probe(vocab_size, seq_len)
    if not isinstance(depth, int) or depth < 1 or depth + 2 > seq_len:
        raise ValueError("depth must be positive and leave room for a two-token query")
    rng, results = random.Random(seed), {}
    for task in ("parity", "modular_sum", "permutation_group"):
        prompts, answers = [], []
        for _ in range(32):
            if task == "parity":
                values = [rng.randrange(2) for _ in range(depth)]
                operations, answer, query = [v + 4 for v in values], sum(values) % 2 + 4, [1, 2]
            elif task == "modular_sum":
                values = [rng.randrange(5) for _ in range(depth)]
                operations, answer, query = [v + 4 for v in values], sum(values) % 5 + 4, [1, 3]
            else:
                operations = [rng.choice((2, 3)) for _ in range(depth)]
                point = rng.randrange(5)
                state = point
                for op in operations:
                    state = (1 - state if state < 2 else state) if op == 2 else (state + 1) % 5
                answer, query = state + 4, [1, point + 4]
            prompts.append(operations + [0] * (seq_len - depth - 2) + query)
            answers.append(answer)
        results[task] = _score(model, prompts, answers)
    return {**results, "depth": depth, "seed": seed}


def compute_pass_at_k_and_pass_pow_k(trial_successes: list[list[bool]], k: int) -> dict:
    """Return pass@k and both IID plug-in and finite-sample estimates of pass^k."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1 or not trial_successes:
        raise ValueError("k must be a positive integer and tasks cannot be empty")
    per_task = []
    for trials in trial_successes:
        if len(trials) < k or any(not isinstance(value, bool) for value in trials):
            raise ValueError("each task needs at least k boolean trials")
        n, c = len(trials), sum(trials)
        # Product form avoids huge binomial coefficients for long trial lists.
        failure = 0.0 if n - c < k else math.prod((n - c - i) / (n - i) for i in range(k))
        all_success = 0.0 if c < k else math.prod((c - i) / (n - i) for i in range(k))
        per_task.append(
            {
                "n": n,
                "c": c,
                "pass@k": 1 - failure,
                "pass^k": (c / n) ** k,
                "pass^k_without_replacement": all_success,
            }
        )
    means = {
        key: sum(task[key] for task in per_task) / len(per_task)
        for key in ("pass@k", "pass^k", "pass^k_without_replacement")
    }
    return {"k": k, **means, "pass^k_estimator": "iid_plugin", "per_task": per_task}


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Pure-stdlib regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value for |t| = t_abs with df >= 1."""
    if t_abs <= 0.0:
        return 1.0
    if not math.isfinite(t_abs):
        return 0.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x)))


_T_CRIT_ALPHA_005: dict[int, float] = {
    1: 12.706204736174698,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
}


def _student_t_crit(alpha: float, df: int) -> float:
    """Exact two-sided Student-t critical value for given alpha in (0, 1) and df >= 1."""
    if math.isclose(alpha, 0.05, rel_tol=0.0, abs_tol=1e-12) and df in _T_CRIT_ALPHA_005:
        return _T_CRIT_ALPHA_005[df]
    if df == 1:
        return 1.0 / math.tan(0.5 * math.pi * alpha)
    if df == 2:
        return math.sqrt(2.0 / (alpha * (2.0 - alpha)) - 2.0)
    lo, hi = 0.0, 1.0
    while _student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _cluster_labels(ids):
    labels = []
    for value in ids:
        if hasattr(value, "item"):
            if getattr(value, "ndim", 0) != 0:
                raise ValueError("cluster IDs must be scalar")
            value = value.item()
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError("cluster IDs must be hashable scalar labels") from exc
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("cluster IDs must be finite")
        labels.append(value)
    return labels


def paired_clustered_bootstrap(
    scores_a,
    scores_b,
    *,
    cluster_ids=None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Cluster-aware paired CI for ``mean(a - b)`` using t-interval for 2<=k<5 and bootstrap for k>=5."""

    def _to_floats(seq, name):
        if isinstance(seq, torch.Tensor):
            items = seq.detach().cpu().reshape(-1).tolist()
        else:
            items = list(seq)
        out = []
        for x in items:
            v = float(x)
            if not math.isfinite(v):
                raise ValueError(f"{name} must contain finite numeric scores")
            out.append(v)
        return out

    a = _to_floats(scores_a, "scores_a")
    b = _to_floats(scores_b, "scores_b")
    if not a or len(a) != len(b):
        raise ValueError("scores_a and scores_b must be equally sized nonempty sequences")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not 0.0 < alpha < 1.0
    ):
        raise ValueError("alpha must lie strictly in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    n = len(a)
    if cluster_ids is None:
        clusters_list = list(range(n))
    else:
        clusters_list = _cluster_labels(cluster_ids)
        if len(clusters_list) != n:
            raise ValueError("cluster_ids must match scores_a length")

    cluster_buckets: dict = {}
    cluster_a_sums: dict = {}
    cluster_b_sums: dict = {}
    for idx, cid in enumerate(clusters_list):
        if cid not in cluster_buckets:
            cluster_buckets[cid] = [0.0, 0]
            cluster_a_sums[cid] = 0.0
            cluster_b_sums[cid] = 0.0
        cluster_buckets[cid][0] += a[idx] - b[idx]
        cluster_buckets[cid][1] += 1
        cluster_a_sums[cid] += a[idx]
        cluster_b_sums[cid] += b[idx]

    cids = list(cluster_buckets.keys())
    sums = [pair[0] for pair in cluster_buckets.values()]
    counts = [pair[1] for pair in cluster_buckets.values()]
    n_clusters = len(sums)

    mean_a = sum(cluster_a_sums[c] / cluster_buckets[c][1] for c in cids) / n_clusters
    mean_b = sum(cluster_b_sums[c] / cluster_buckets[c][1] for c in cids) / n_clusters
    observed_diff = mean_a - mean_b

    if n_clusters == 1:
        return {
            "mean_a": float(mean_a),
            "mean_b": float(mean_b),
            "mean_diff": float(observed_diff),
            "ci_low": float(observed_diff),
            "ci_high": float(observed_diff),
            "alpha": float(alpha),
            "std_error": 0.0,
            "p_value": 1.0,
            "significant": False,
            "method": "paired_cluster_single",
            "num_samples": n,
            "num_clusters": n_clusters,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    if n_clusters < 5:
        cluster_a_means = [cluster_a_sums[cid] / max(1, cluster_buckets[cid][1]) for cid in cids]
        cluster_b_means = [cluster_b_sums[cid] / max(1, cluster_buckets[cid][1]) for cid in cids]
        mean_a_c = sum(cluster_a_means) / n_clusters
        mean_b_c = sum(cluster_b_means) / n_clusters
        cluster_means = [ma - mb for ma, mb in zip(cluster_a_means, cluster_b_means)]
        d_bar = mean_a_c - mean_b_c
        df = n_clusters - 1
        var_d = sum((d - d_bar) ** 2 for d in cluster_means) / df
        se = math.sqrt(max(0.0, var_d) / n_clusters)
        df_eff = df
        if se == 0.0 and n > n_clusters:
            cluster_mean_map = dict(zip(cids, cluster_means))
            within_ss = sum(((a[idx] - b[idx]) - cluster_mean_map[clusters_list[idx]]) ** 2 for idx in range(n))
            df_within = n - n_clusters
            within_var = within_ss / df_within if df_within >= 1 else 0.0
            within_se = math.sqrt(max(0.0, within_var) / n)
            if within_se > 0.0:
                se = within_se
                df_eff = df_within
        t_crit = _student_t_crit(float(alpha), df_eff)
        if se > 0.0:
            t_stat = d_bar / se
            ci_low = d_bar - t_crit * se
            ci_high = d_bar + t_crit * se
            p_value = _student_t_two_sided_p(abs(t_stat), df_eff)
        else:
            scale = max(1.0, abs(mean_a_c), abs(mean_b_c))
            if abs(d_bar) <= 1e-12 * scale:
                d_bar = 0.0
                ci_low = 0.0
                ci_high = 0.0
                p_value = 1.0
            else:
                ci_low = d_bar
                ci_high = d_bar
                p_value = 0.0
        significant = bool(((ci_low > 0.0) or (ci_high < 0.0)) and (p_value < alpha))
        return {
            "mean_a": float(mean_a_c),
            "mean_b": float(mean_b_c),
            "mean_diff": float(d_bar),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "alpha": float(alpha),
            "std_error": float(se),
            "p_value": float(p_value),
            "significant": significant,
            "method": "paired_cluster_t",
            "df": df_eff,
            "t_crit": float(t_crit),
            "num_samples": n,
            "num_clusters": n_clusters,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choices(range(n_clusters), k=n_clusters)
        boot_diffs.append(sum(sums[idx] / counts[idx] for idx in drawn) / n_clusters)

    sorted_diffs = sorted(boot_diffs)

    def _quantile(vals: list[float], q: float) -> float:
        if len(vals) == 1:
            return vals[0]
        pos = q * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = min(len(vals) - 1, lo + 1)
        frac = pos - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    ci_low = _quantile(sorted_diffs, alpha / 2.0)
    ci_high = _quantile(sorted_diffs, 1.0 - alpha / 2.0)
    boot_mean = sum(boot_diffs) / n_resamples
    if n_resamples > 1:
        se = math.sqrt(sum((d - boot_mean) ** 2 for d in boot_diffs) / (n_resamples - 1))
    else:
        se = 0.0
    cnt_le = sum(1 for d in boot_diffs if d <= 0.0)
    cnt_ge = sum(1 for d in boot_diffs if d >= 0.0)
    p_value = min(1.0, 2.0 * (min(cnt_le, cnt_ge) + 1) / (n_resamples + 1))

    return {
        "mean_a": float(mean_a),
        "mean_b": float(mean_b),
        "mean_diff": float(observed_diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "alpha": float(alpha),
        "std_error": float(se),
        "p_value": float(p_value),
        "significant": bool(((ci_low > 0.0) or (ci_high < 0.0)) and (p_value < alpha)),
        "method": "paired_cluster_bootstrap",
        "num_samples": n,
        "num_clusters": n_clusters,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def min_k_percent_pp(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    k_frac: float = 0.2,
) -> dict:
    """Compute Min-K%++ (normalized token log-prob) and raw Min-K% scores."""
    if not isinstance(logits, torch.Tensor) or logits.ndim not in (2, 3) or logits.numel() == 0:
        raise ValueError("logits must be a nonempty 2D or 3D tensor")
    if logits.shape[-1] < 2 or not logits.is_floating_point():
        raise ValueError("logits must be floating point with vocabulary size >= 2")
    targets = torch.as_tensor(targets, dtype=torch.long, device=logits.device)
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets must match logits leading dimensions")
    if (
        isinstance(k_frac, bool)
        or not isinstance(k_frac, (int, float))
        or not math.isfinite(k_frac)
        or not 0.0 < k_frac <= 1.0
    ):
        raise ValueError("k_frac must lie in (0, 1]")

    valid = targets != -100
    if mask is not None:
        m = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
        if m.shape != targets.shape:
            raise ValueError("mask must match targets shape")
        valid = valid & m
    if not bool(valid.any()):
        raise ValueError("At least one valid token is required")

    safe_targets = torch.where(valid, targets, 0)
    if bool(((safe_targets < 0) | (safe_targets >= logits.shape[-1])).any()):
        raise ValueError("targets contain out-of-vocabulary token IDs")

    with torch.no_grad():
        logits_f = logits.detach().double()
        if not bool(torch.isfinite(logits_f).all()):
            raise ValueError("logits must be finite")
        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = log_probs.exp()
        mu = (probs * log_probs).sum(dim=-1)
        var = (probs * (log_probs - mu.unsqueeze(-1)).square()).sum(dim=-1).clamp_min(0.0)
        target_logp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        z_scores = torch.where(
            var > 1e-12,
            (target_logp - mu) / var.sqrt().clamp_min(1e-12),
            torch.zeros_like(target_logp),
        )

        valid_z = z_scores[valid]
        valid_lp = target_logp[valid]
        k = max(1, int(math.floor(k_frac * valid_z.numel())))
        min_k_pp = float(valid_z.topk(k, largest=False).values.mean().item())
        min_k_lp = float(valid_lp.topk(k, largest=False).values.mean().item())

        per_seq: list[float] = []
        if logits.ndim == 3:
            for row_idx in range(logits.shape[0]):
                row_valid = valid[row_idx]
                if bool(row_valid.any()):
                    rz = z_scores[row_idx][row_valid]
                    rk = max(1, int(math.floor(k_frac * rz.numel())))
                    per_seq.append(float(rz.topk(rk, largest=False).values.mean().item()))
        else:
            per_seq.append(min_k_pp)

    return {
        "min_k_pp_score": min_k_pp,
        "min_k_logprob": min_k_lp,
        "mean_z_score": float(valid_z.mean().item()),
        "mean_logprob": float(valid_lp.mean().item()),
        "k_frac": float(k_frac),
        "k_tokens": k,
        "num_valid_tokens": int(valid_z.numel()),
        "per_sequence_scores": per_seq,
    }


def _coerce_noise_scores(values: Sequence[float] | float, name: str) -> list[float]:
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        seq: list[Any] = [values]
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        seq = list(values)
    else:
        raise TypeError(f"{name} must be a number or sequence of numbers")
    if not seq:
        raise ValueError(f"{name} must be nonempty")
    out: list[float] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"{name} entries must be finite numbers")
        out.append(float(item))
    return out


def compare_against_noise_floor(
    candidate_scores: Sequence[float] | float,
    baseline_scores: Sequence[float] | float,
    *,
    cluster_ids: Sequence[Any] | None = None,
    baseline_cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = True,
    z_threshold: float = 2.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate whether candidate scores clear the multi-seed baseline noise floor."""
    if isinstance(z_threshold, bool) or not math.isfinite(z_threshold) or z_threshold < 0:
        raise ValueError("z_threshold must be finite and nonnegative")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly in (0, 1)")
    if not isinstance(lower_is_better, bool):
        raise ValueError("lower_is_better must be a boolean")
    cand_raw = _coerce_noise_scores(candidate_scores, "candidate_scores")
    base_raw = _coerce_noise_scores(baseline_scores, "baseline_scores")

    cand_buckets: dict[Any, list[float]] | None = None
    clusters_list: list[Any] | None = None
    if cluster_ids is not None:
        clusters_list = _cluster_labels(cluster_ids)
        if len(clusters_list) != len(cand_raw):
            raise ValueError("cluster_ids must match candidate_scores length")
        cand_buckets = {}
        for idx, cid in enumerate(clusters_list):
            cand_buckets.setdefault(cid, []).append(cand_raw[idx])
        cand = [sum(vals) / len(vals) for vals in cand_buckets.values()]
    else:
        cand = list(cand_raw)

    base_buckets: dict[Any, list[float]] | None = None
    base_clusters_list: list[Any] | None = None
    if baseline_cluster_ids is not None:
        base_clusters_list = _cluster_labels(baseline_cluster_ids)
        if len(base_clusters_list) != len(base_raw):
            raise ValueError("baseline_cluster_ids must match baseline_scores length")
        base_buckets = {}
        for idx, cid in enumerate(base_clusters_list):
            base_buckets.setdefault(cid, []).append(base_raw[idx])
        base = [sum(vals) / len(vals) for vals in base_buckets.values()]
    elif cand_buckets is not None and clusters_list is not None:
        if len(base_raw) == len(cand_raw):
            base_clusters_list = clusters_list
            base_buckets = {}
            for idx, cid in enumerate(clusters_list):
                base_buckets.setdefault(cid, []).append(base_raw[idx])
            base = [sum(vals) / len(vals) for vals in base_buckets.values()]
        elif len(base_raw) == len(cand_buckets):
            base_clusters_list = list(cand_buckets.keys())
            base_buckets = {cid: [base_raw[i]] for i, cid in enumerate(base_clusters_list)}
            base = list(base_raw)
        else:
            base = list(base_raw)
    else:
        base = list(base_raw)

    base_mean = sum(base) / len(base)
    cand_mean = sum(cand) / len(cand)
    base_var = sum((x - base_mean) ** 2 for x in base) / (len(base) - 1) if len(base) >= 2 else 0.0
    cand_var = sum((x - cand_mean) ** 2 for x in cand) / (len(cand) - 1) if len(cand) >= 2 else 0.0
    base_std = math.sqrt(base_var)
    cand_std = math.sqrt(cand_var)

    paired_clusters = bool(
        cand_buckets is not None and base_buckets is not None and set(cand_buckets) == set(base_buckets)
    )
    df = 0
    if paired_clusters:
        assert cand_buckets is not None and base_buckets is not None
        cids = list(cand_buckets.keys())
        cand_map = {cid: sum(cand_buckets[cid]) / len(cand_buckets[cid]) for cid in cids}
        base_map = {cid: sum(base_buckets[cid]) / len(base_buckets[cid]) for cid in cids}
        diffs = [
            (base_map[cid] - cand_map[cid]) if lower_is_better else (cand_map[cid] - base_map[cid]) for cid in cids
        ]
        k = len(diffs)
        improvement = sum(diffs) / k
        if k >= 2:
            diff_var = sum((d - improvement) ** 2 for d in diffs) / (k - 1)
            standard_error = math.sqrt(max(0.0, diff_var) / k)
            df = k - 1
            if standard_error == 0.0:
                if (
                    baseline_cluster_ids is None
                    and len(base_raw) == len(cand_raw)
                    and len(cand_raw) > k
                    and clusters_list is not None
                ):
                    diff_map = dict(zip(cids, diffs))
                    within_ss = sum(
                        (
                            ((base_raw[i] - cand_raw[i]) if lower_is_better else (cand_raw[i] - base_raw[i]))
                            - diff_map[clusters_list[i]]
                        )
                        ** 2
                        for i in range(len(cand_raw))
                    )
                    df_w = len(cand_raw) - k
                    within_se = math.sqrt(max(0.0, within_ss / df_w) / len(cand_raw)) if df_w >= 1 else 0.0
                    if within_se > 0.0:
                        standard_error = within_se
                        df = df_w
                if standard_error == 0.0 and (len(cand_raw) > k or len(base_raw) > k):
                    df_c = len(cand_raw) - k if (clusters_list is not None and len(cand_raw) > k) else 0
                    within_var_c = (
                        sum((cand_raw[i] - cand_map[clusters_list[i]]) ** 2 for i in range(len(cand_raw))) / df_c
                        if df_c >= 1 and clusters_list is not None
                        else 0.0
                    )
                    df_b = len(base_raw) - k if (base_clusters_list is not None and len(base_raw) > k) else 0
                    within_var_b = (
                        sum((base_raw[i] - base_map[base_clusters_list[i]]) ** 2 for i in range(len(base_raw))) / df_b
                        if df_b >= 1 and base_clusters_list is not None
                        else 0.0
                    )
                    within_se = math.sqrt(
                        (within_var_c / len(cand_raw) if df_c >= 1 else 0.0)
                        + (within_var_b / len(base_raw) if df_b >= 1 else 0.0)
                    )
                    if within_se > 0.0:
                        standard_error = within_se
                        df = df_c + df_b
        else:
            standard_error = 0.0
            df = 0
    else:
        improvement = (base_mean - cand_mean) if lower_is_better else (cand_mean - base_mean)
        if len(base) >= 2 and len(cand) >= 2:
            se2_b = base_var / len(base)
            se2_c = cand_var / len(cand)
            standard_error = math.sqrt(se2_b + se2_c)
            if se2_b > 0.0 and se2_c > 0.0:
                df_num = (se2_b + se2_c) ** 2
                df_den = (se2_b**2) / (len(base) - 1) + (se2_c**2) / (len(cand) - 1)
                df = max(1, int(math.floor(df_num / df_den)))
            elif se2_b > 0.0:
                df = len(base) - 1
            elif se2_c > 0.0:
                df = len(cand) - 1
        elif len(base) >= 2:
            standard_error = base_std
            df = len(base) - 1
        elif len(cand) >= 2:
            standard_error = math.sqrt(cand_var / len(cand))
            df = len(cand) - 1
        else:
            standard_error = 0.0

        if standard_error == 0.0 and (
            (cand_buckets is not None and len(cand_buckets) >= 2 and len(cand_raw) > len(cand_buckets))
            or (base_buckets is not None and len(base_buckets) >= 2 and len(base_raw) > len(base_buckets))
        ):
            df_c = (
                len(cand_raw) - len(cand_buckets)
                if (
                    cand_buckets is not None
                    and clusters_list is not None
                    and len(cand_buckets) >= 2
                    and len(cand_raw) > len(cand_buckets)
                )
                else 0
            )
            cand_map = (
                {cid: sum(vals) / len(vals) for cid, vals in cand_buckets.items()} if cand_buckets is not None else {}
            )
            within_var_c = (
                sum((cand_raw[i] - cand_map[clusters_list[i]]) ** 2 for i in range(len(cand_raw))) / df_c
                if df_c >= 1 and clusters_list is not None
                else 0.0
            )
            df_b = (
                len(base_raw) - len(base_buckets)
                if (
                    base_buckets is not None
                    and base_clusters_list is not None
                    and len(base_buckets) >= 2
                    and len(base_raw) > len(base_buckets)
                )
                else 0
            )
            base_map = (
                {cid: sum(vals) / len(vals) for cid, vals in base_buckets.items()} if base_buckets is not None else {}
            )
            within_var_b = (
                sum((base_raw[i] - base_map[base_clusters_list[i]]) ** 2 for i in range(len(base_raw))) / df_b
                if df_b >= 1 and base_clusters_list is not None
                else 0.0
            )
            within_se = math.sqrt(
                (within_var_c / len(cand_raw) if df_c >= 1 else 0.0)
                + (within_var_b / len(base_raw) if df_b >= 1 else 0.0)
            )
            if within_se > 0.0:
                standard_error = within_se
                df = df_c + df_b

    eff_threshold = float(z_threshold)
    if df >= 1:
        eff_threshold = max(eff_threshold, _student_t_crit(float(alpha), df))

    if standard_error > 0.0:
        z_score = improvement / standard_error
        clears = bool(improvement > 0.0 and z_score > eff_threshold)
        if clears:
            verdict = "significant_improvement"
        elif improvement < 0.0 and abs(z_score) > eff_threshold:
            verdict = "regression"
        else:
            verdict = "within_noise"
    else:
        z_score = 0.0
        clears = False
        verdict = "within_noise"

    rel_pct = (100.0 * improvement / abs(base_mean)) if base_mean != 0.0 else 0.0
    return {
        "candidate_mean": cand_mean,
        "candidate_std": cand_std,
        "candidate_count": len(cand),
        "baseline_mean": base_mean,
        "baseline_std": base_std,
        "baseline_count": len(base),
        "noise_floor": base_std,
        "standard_error": standard_error,
        "improvement": improvement,
        "relative_improvement_pct": rel_pct,
        "z_score": z_score,
        "z_threshold": eff_threshold,
        "df": df,
        "paired": paired_clusters,
        "lower_is_better": lower_is_better,
        "clears_noise_floor": clears,
        "verdict": verdict,
    }
