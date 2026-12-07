"""MDS-6 (tinyarch-lab-diag-v1) mechanistic diagnostic suite.

Evaluates six complementary axes in one fast, deterministic pass on CPU or GPU:
1. recall_needle       -- multi-query associative recall / NIAH with distractors
2. state_tracking      -- parity, modular sum, non-commutative S5, and Dyck depth
3. copy_induction      -- out-of-distribution exact copy and delayed induction
4. long_context_slope  -- position-wise NLL slope with explicit extrapolation handling
5. tokenizer_audit_bpb -- tokenizer compression parity, exact BPB, and Min-K%++
6. spike_forensics     -- gradient norm, activation outlier, and spike telemetry
"""

from __future__ import annotations

import itertools
import math
import random
import time
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import torch
import torch.nn.functional as F

from .eval import (
    _device,
    _evaluation,
    _logits,
    compare_against_noise_floor,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    min_k_percent_pp,
    paired_clustered_bootstrap,
)
from .tokenizer import ByteTokenizer, audit_tokenizer

MDS6_AXES: tuple[str, ...] = (
    "recall_needle",
    "state_tracking",
    "copy_induction",
    "long_context_slope",
    "tokenizer_audit_bpb",
    "spike_forensics",
)

_CRITICAL_ALERTS = frozenset(
    {
        "nonfinite_weights_gradients_or_telemetry",
        "gradient_explosion",
        "attention_logit_explosion",
        "hidden_state_explosion",
        "activation_outliers",
        "linear_attention_state_explosion",
        "excessive_effective_learning_rate",
        "attention_entropy_collapse",
        "loss_tail_spike",
    }
)


class _ProjectedMicroByteTokenizer:
    """Lightweight byte adapter for micro vocabularies smaller than 259."""

    def __init__(self, vocab_size: int):
        self.vocab_size = int(vocab_size)
        self._byte_tok = ByteTokenizer()
        self.sha256_fingerprint = f"projected-byte-v{self.vocab_size}:{self._byte_tok.sha256_fingerprint[:16]}"

    def encode(self, text: str) -> list[int]:
        raw = self._byte_tok.encode(text)
        return [t % self.vocab_size for t in raw] or [0]

    def decode(self, token_ids) -> str:
        safe = [int(t) % 256 for t in token_ids]
        return self._byte_tok.decode(safe, errors="replace")

    def bytes_per_token(self, token_ids) -> list[int] | int:
        if isinstance(token_ids, Integral) and not isinstance(token_ids, bool):
            return 1
        return [1 for _ in token_ids]


def _infer_vocab_and_seq(model, vocab_size: int | None, seq_len: int | None) -> tuple[int, int]:
    cfg = getattr(model, "config", None)
    v = vocab_size
    if v is None:
        v = getattr(cfg, "vocab_size", None)
    if v is None:
        v = getattr(model, "vocab", None)
    if v is None and hasattr(model, "lm_head") and hasattr(model.lm_head, "out_features"):
        v = model.lm_head.out_features
    if v is None:
        probe = torch.zeros((1, 2), dtype=torch.long, device=_device(model))
        v = int(_logits(model, probe).shape[-1])
    s = seq_len if seq_len is not None else getattr(cfg, "seq_len", None)
    if s is None:
        s = 32
    v_int, s_int = int(v), int(s)
    if v_int < 16 or s_int < 8:
        raise ValueError("MDS-6 diagnostics require vocab_size >= 16 and seq_len >= 8")
    return v_int, s_int


def _axis_stats(
    trial_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = False,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    if cluster_ids is None:
        cluster_ids = range(len(trial_scores))
    paired = paired_clustered_bootstrap(
        trial_scores,
        baseline_scores,
        cluster_ids=cluster_ids,
        n_resamples=n_bootstrap,
        seed=seed,
    )
    nf = compare_against_noise_floor(
        trial_scores,
        baseline_scores,
        cluster_ids=cluster_ids,
        lower_is_better=lower_is_better,
        z_threshold=2.0,
    )
    directional = (paired["mean_diff"] < 0.0) if lower_is_better else (paired["mean_diff"] > 0.0)
    above = bool(nf["clears_noise_floor"] and paired["significant"] and directional)
    return {
        "above_noise_floor": above,
        "noise_floor_stats": nf,
        "paired_stats": paired,
    }


def _eval_recall_needle(model, v_size: int, probe_len: int, n_trials: int, seed: int, n_boot: int) -> dict[str, Any]:
    rng = random.Random(seed + 101)
    device = _device(model)
    mid = (v_size + 2) // 2
    n_pairs = min(4, max(2, (probe_len - 4) // 3), max(2, mid - 2))
    n_mqar = n_trials // 2
    prompts: list[list[int]] = []
    answers: list[int] = []
    cand_sets: list[list[int]] = []
    clusters: list[int] = []

    for idx in range(n_trials):
        if idx < n_mqar:
            keys = rng.sample(range(2, mid), n_pairs)
            vals = [rng.randrange(mid, v_size) for _ in keys]
            records = list(itertools.chain.from_iterable(zip(keys, vals)))
            gap = probe_len - len(records) - 2
            distractors = [rng.choice((0, *range(2, mid))) if d % 2 == 0 else 0 for d in range(max(0, gap))]
            q_idx = rng.randrange(n_pairs)
            prompt = records + distractors + [1, keys[q_idx]]
            ans = vals[q_idx]
            cands = list(dict.fromkeys(vals))
            clusters.append(0)
        else:
            ans = rng.randrange(4, v_size)
            decoys = [rng.randrange(4, v_size) for _ in range(probe_len - 1)]
            for i in range(0, len(decoys), 2):
                decoys[i] = 0
            pos = rng.randrange(max(1, probe_len - 3))
            decoys[pos : pos + 2] = [1, ans]
            prompt = decoys[: probe_len - 1] + [1]
            cands = list(range(4, v_size))
            clusters.append(1)
        prompts.append(prompt)
        answers.append(ans)
        cand_sets.append(cands)

    x = torch.tensor(prompts, dtype=torch.long, device=device)
    y = torch.tensor(answers, dtype=torch.long, device=device)
    logits = _logits(model, x)[:, -1]
    preds = logits.argmax(-1)
    hits = (preds == y).float().tolist()
    cand_hits = []
    for row_idx, cands in enumerate(cand_sets):
        best_cand = max(cands, key=lambda tok: float(logits[row_idx, tok].item()))
        cand_hits.append(1.0 if best_cand == answers[row_idx] else 0.0)
    loss = float(F.cross_entropy(logits, y).item())
    chance = 1.0 / v_size
    stats = _axis_stats(hits, [chance] * n_trials, cluster_ids=clusters, n_bootstrap=n_boot, seed=seed + 101)
    mqar_acc = sum(hits[:n_mqar]) / max(1, n_mqar)
    niah_acc = sum(hits[n_mqar:]) / max(1, n_trials - n_mqar)
    score = max(0.0, min(1.0, sum(hits) / len(hits)))
    return {
        "score": float(score),
        "raw": {
            "exact_acc": float(score),
            "mqar_acc": float(mqar_acc),
            "niah_distractor_acc": float(niah_acc),
            "candidate_restricted_acc": float(sum(cand_hits) / len(cand_hits)),
            "loss": loss,
            "n_pairs": n_pairs,
            "probe_len": probe_len,
            "trials": n_trials,
        },
        "random_chance_floor": float(chance),
        **stats,
    }


def _eval_state_tracking(model, v_size: int, probe_len: int, n_trials: int, seed: int, n_boot: int) -> dict[str, Any]:
    rng = random.Random(seed + 202)
    device = _device(model)
    depth = max(2, min(8, probe_len - 4))
    tasks = ("parity", "modular_sum", "permutation_group", "dyck_depth")
    prompts: list[list[int]] = []
    answers: list[int] = []
    task_labels: list[str] = []
    clusters: list[int] = []

    for idx in range(n_trials):
        t_idx = idx % len(tasks)
        task = tasks[t_idx]
        pad = [0] * (probe_len - depth - 2)
        if task == "parity":
            vals = [rng.randrange(2) for _ in range(depth)]
            ops = [v + 4 for v in vals]
            query = [1, 2]
            ans = (sum(vals) % 2) + 4
        elif task == "modular_sum":
            vals = [rng.randrange(5) for _ in range(depth)]
            ops = [v + 4 for v in vals]
            query = [1, 3]
            ans = (sum(vals) % 5) + 4
        elif task == "permutation_group":
            ops = [rng.choice((2, 3)) for _ in range(depth)]
            point = rng.randrange(5)
            state = point
            for op in ops:
                state = (1 - state if state < 2 else state) if op == 2 else (state + 1) % 5
            query = [1, point + 4]
            ans = state + 4
        else:
            ops = []
            d = 0
            for _ in range(depth):
                if d == 0:
                    op = 2
                elif d >= 4:
                    op = 3
                else:
                    op = rng.choice((2, 3))
                ops.append(op)
                d = min(4, d + 1) if op == 2 else max(0, d - 1)
            query = [1, 9]
            ans = d + 4
        prompts.append(ops + pad + query)
        answers.append(ans)
        task_labels.append(task)
        clusters.append(t_idx)

    x = torch.tensor(prompts, dtype=torch.long, device=device)
    y = torch.tensor(answers, dtype=torch.long, device=device)
    logits = _logits(model, x)[:, -1]
    preds = logits.argmax(-1)
    hits = (preds == y).float().tolist()
    cand_logits = logits[:, 4:9]
    cand_preds = cand_logits.argmax(-1) + 4
    cand_acc = float((cand_preds == y).float().mean().item())
    loss = float(F.cross_entropy(logits, y).item())
    by_task = {
        t: sum(h for h, lbl in zip(hits, task_labels) if lbl == t) / max(1, sum(1 for lbl in task_labels if lbl == t))
        for t in tasks
    }
    chance = 1.0 / v_size
    stats = _axis_stats(hits, [chance] * n_trials, cluster_ids=clusters, n_bootstrap=n_boot, seed=seed + 202)
    score = max(0.0, min(1.0, sum(hits) / len(hits)))
    return {
        "score": float(score),
        "raw": {
            "overall_acc": float(score),
            "parity_acc": float(by_task["parity"]),
            "modular_sum_acc": float(by_task["modular_sum"]),
            "s5_permutation_acc": float(by_task["permutation_group"]),
            "dyck_depth_acc": float(by_task["dyck_depth"]),
            "candidate_restricted_acc": cand_acc,
            "restricted_chance_floor": 0.2,
            "loss": loss,
            "depth": depth,
            "trials": n_trials,
        },
        "random_chance_floor": float(chance),
        **stats,
    }


def _eval_copy_induction(model, v_size: int, probe_len: int, n_trials: int, seed: int, n_boot: int) -> dict[str, Any]:
    rng = random.Random(seed + 303)
    device = _device(model)
    ood_lo = max(4, v_size // 2)
    n_copy = n_trials // 2
    pat_len = min(4, max(3, (probe_len - 2) // 2))
    prompts: list[list[int]] = []
    answers: list[int] = []
    clusters: list[int] = []

    for idx in range(n_trials):
        if idx < n_copy:
            pool = list(range(ood_lo, v_size))
            pat = rng.sample(pool, min(pat_len, len(pool)))
            while len(pat) < pat_len:
                pat.append(rng.randrange(ood_lo, v_size))
            prefix = pat[:-1]
            ans = pat[-1]
            gap_len = max(0, probe_len - len(pat) - 1 - len(prefix))
            filler = [rng.randrange(2, ood_lo) if ood_lo > 2 else 0 for _ in range(gap_len)]
            prompt = pat + filler + [1] + prefix
            prompt = prompt[-probe_len:]
            clusters.append(0)
        else:
            a = rng.randrange(4, v_size)
            b = rng.randrange(4, v_size)
            filler_choices = [t for t in range(2, min(v_size, 8)) if t != a] or [0]
            delay_len = max(2, probe_len - 3)
            delay = [rng.choice(filler_choices) for _ in range(delay_len)]
            prompt = [a, b] + delay + [a]
            prompt = prompt[-probe_len:]
            ans = b
            clusters.append(1)
        prompts.append(prompt)
        answers.append(ans)

    x = torch.tensor(prompts, dtype=torch.long, device=device)
    y = torch.tensor(answers, dtype=torch.long, device=device)
    logits = _logits(model, x)[:, -1]
    preds = logits.argmax(-1)
    hits = (preds == y).float().tolist()
    loss = float(F.cross_entropy(logits, y).item())
    chance = 1.0 / v_size
    stats = _axis_stats(hits, [chance] * n_trials, cluster_ids=clusters, n_bootstrap=n_boot, seed=seed + 303)
    ood_acc = sum(hits[:n_copy]) / max(1, n_copy)
    ind_acc = sum(hits[n_copy:]) / max(1, n_trials - n_copy)
    score = max(0.0, min(1.0, sum(hits) / len(hits)))
    return {
        "score": float(score),
        "raw": {
            "overall_acc": float(score),
            "ood_copy_acc": float(ood_acc),
            "delayed_induction_acc": float(ind_acc),
            "delay_tokens": max(2, probe_len - 3),
            "pattern_len": pat_len,
            "loss": loss,
            "trials": n_trials,
        },
        "random_chance_floor": float(chance),
        **stats,
    }


def _eval_long_context_slope(
    model, v_size: int, s_len: int, allow_extrapolation: bool, seed: int, n_boot: int
) -> dict[str, Any]:
    device = _device(model)
    in_len = min(s_len, 96)
    gen = torch.Generator(device="cpu").manual_seed(seed + 404)
    in_batch = torch.randint(0, v_size, (1, in_len + 1), generator=gen, dtype=torch.long, device="cpu").to(device)
    edges = tuple(sorted({max(2, in_len // 4), max(3, in_len // 2), max(4, (3 * in_len) // 4)} - {in_len}))
    edges = tuple(e for e in edges if 1 <= e < in_len - 1) or (max(2, in_len // 2),)
    in_slope_res = evaluate_long_ppl_slope(model, [in_batch], bucket_edges=edges)

    extrap_len = min(s_len * 2, 192) if allow_extrapolation and s_len <= 128 else None
    extrap_res = None
    extrap_supported = False
    extrap_error: str | None = None
    eval_batch = in_batch
    if extrap_len is not None and extrap_len > in_len:
        try:
            ext_gen = torch.Generator(device="cpu").manual_seed(seed + 405)
            ext_batch = torch.randint(
                0, v_size, (1, extrap_len + 1), generator=ext_gen, dtype=torch.long, device="cpu"
            ).to(device)
            ext_edges = tuple(e for e in (in_len // 2, in_len, (in_len + extrap_len) // 2) if 1 <= e < extrap_len - 1)
            extrap_res = evaluate_long_ppl_slope(model, [ext_batch], bucket_edges=ext_edges)
            extrap_supported = True
            eval_batch = ext_batch
        except (RuntimeError, ValueError, IndexError) as exc:
            extrap_supported = False
            extrap_error = type(exc).__name__

    active_res = extrap_res if extrap_res is not None else in_slope_res
    raw_slope = active_res["slope"] if active_res["slope"] is not None else 0.0

    # Paired early-vs-late position gains on the active sequence.
    logits = _logits(model, eval_batch[:, :-1])
    targets = eval_batch[:, 1:]
    pos_nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").tolist()
    half = max(1, len(pos_nll) // 2)
    early = pos_nll[:half]
    late = pos_nll[-half:]
    pair_n = min(len(early), len(late))
    gains = [early[i] - late[i] for i in range(pair_n)]
    stats = _axis_stats(gains, [0.0] * pair_n, n_bootstrap=n_boot, seed=seed + 404)

    clamped_slope = max(-6.0, min(6.0, float(raw_slope)))
    score = 1.0 / (1.0 + math.exp(clamped_slope))
    return {
        "score": float(score),
        "raw": {
            "slope": float(raw_slope),
            "in_window_slope": float(in_slope_res["slope"] or 0.0),
            "extrapolated_slope": float(extrap_res["slope"])
            if extrap_res and extrap_res["slope"] is not None
            else None,
            "in_window_len": in_len,
            "extrapolated_len": extrap_len if extrap_supported else None,
            "extrapolation_supported": extrap_supported,
            "extrapolation_error": extrap_error,
            "clamped": False,
            "loss_by_bucket": active_res["loss_by_bucket"],
            "tokens_by_bucket": active_res["tokens_by_bucket"],
        },
        "random_chance_floor": 0.5,
        **stats,
    }


def _eval_tokenizer_audit_bpb(model, tokenizer, v_size: int, s_len: int, seed: int, n_boot: int) -> dict[str, Any]:
    device = _device(model)
    if tokenizer is not None:
        tok = tokenizer
        tok_mode = "custom"
    elif v_size == 259:
        tok = ByteTokenizer()
        tok_mode = "byte_exact"
    else:
        tok = _ProjectedMicroByteTokenizer(v_size)
        tok_mode = "vocab_projected_micro"

    samples = {
        "en": ["The quick brown fox jumps over the lazy dog."],
        "code": ["def add(a, b): return a + b"],
        "math": ["mean(x) = sum(x_i) / n >= 0"],
    }
    tok_audit = audit_tokenizer(tok, samples)

    corpus = "The quick brown fox jumps over the lazy dog. def add(a, b): return a + b\nmean(x) = sum(x_i) / n >= 0"
    if hasattr(tok, "encode_with_byte_lengths"):
        ids, byte_widths = tok.encode_with_byte_lengths(corpus)
    else:
        ids = list(tok.encode(corpus))
        byte_widths = list(tok.bytes_per_token(ids))
    if not ids or any(t < 0 or t >= v_size for t in ids):
        raise ValueError("Diagnostic corpus produced empty or out-of-vocabulary tokens")
    target_len = max(8, min(s_len, 48))
    while len(ids) < target_len + 1:
        ids = ids + ids
        byte_widths = byte_widths + byte_widths
    seq = ids[: target_len + 1]
    x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([seq[1:]], dtype=torch.long, device=device)
    logits = _logits(model, x)
    token_nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
    byte_lengths = byte_widths[1 : len(seq)]
    if len(byte_lengths) != len(seq) - 1 or any(b < 0 for b in byte_lengths) or sum(byte_lengths) <= 0:
        raise ValueError("Diagnostic corpus requires exact target byte lengths")
    bpb_res = evaluate_bpb_and_cdf(
        model,
        [{"input_ids": x, "targets": y, "target_byte_lengths": byte_lengths}],
    )
    mk = min_k_percent_pp(logits, y, k_frac=0.2)
    val_bpb = float(bpb_res["val_bpb"])
    mean_bytes = sum(byte_lengths) / len(byte_lengths)
    chance_bpb = math.log2(v_size) / mean_bytes
    token_bpbs = [float(nll.item()) / math.log(2.0) / mean_bytes for nll in token_nll]
    stats = _axis_stats(
        token_bpbs,
        [chance_bpb] * len(token_bpbs),
        lower_is_better=True,
        n_bootstrap=n_boot,
        seed=seed + 505,
    )
    score = max(0.0, min(1.0, (chance_bpb - val_bpb) / max(chance_bpb, 1e-6)))
    return {
        "score": float(score),
        "raw": {
            "val_bpb": val_bpb,
            "val_loss": float(bpb_res["val_loss"]),
            "chance_bpb": float(chance_bpb),
            "nll_quantiles": bpb_res["nll_quantiles"],
            "min_k_pp_score": float(mk["min_k_pp_score"]),
            "min_k_logprob": float(mk["min_k_logprob"]),
            "bytes_per_token": float(tok_audit["bytes_per_token"]),
            "roundtrip_exact_rate": float(tok_audit["roundtrip_exact_rate"]),
            "domain_parity_vs_en": tok_audit["domain_parity_vs_en"],
            "tokenizer_mode": tok_mode,
        },
        "random_chance_floor": 0.0,
        **stats,
    }


def _eval_spike_forensics(
    model,
    v_size: int,
    s_len: int,
    telemetry_history: Sequence[dict[str, Any]] | None,
    run_grad_probe: bool,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if telemetry_history is not None:
        rows = list(telemetry_history)
        grad_norms = [float(r["grad_norm"]) for r in rows if r.get("grad_norm") is not None]
        losses = [float(r["loss"]) for r in rows if r.get("loss") is not None]
        alerts = sorted({str(a) for r in rows for a in (r.get("alerts") or [])})
        spike_detected = any(bool(r.get("spike_detected", False)) for r in rows)
        measured = bool(rows) and len(grad_norms) == len(losses) == len(rows)
        finite = measured and all(math.isfinite(x) for x in grad_norms + losses)
        critical = sorted(a for a in alerts if a in _CRITICAL_ALERTS)
        root_cause = next(
            (
                str(r.get("root_cause"))
                for r in reversed(rows)
                if r.get("root_cause") and r.get("root_cause") != "healthy"
            ),
            "healthy" if not spike_detected and not critical else "telemetry_alert",
        )
        max_grad = max(grad_norms, default=0.0)
        mean_loss = (sum(losses) / len(losses)) if losses else 0.0
        source_mode = "telemetry_history"
    else:
        from tinyarch_lab.optim.telemetry import InternalHealthMonitor, SpikeForensicsTracker

        device = _device(model)
        probe_len = min(8, s_len)
        gen = torch.Generator(device="cpu").manual_seed(seed + 606)
        batch = torch.randint(0, v_size, (2, probe_len + 1), generator=gen, dtype=torch.long, device="cpu").to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        trainable = [p for p in model.parameters() if p.requires_grad] if hasattr(model, "parameters") else []
        saved_grads = [(p, p.grad.detach().clone() if p.grad is not None else None) for p in trainable]
        try:
            for p in trainable:
                p.grad = None
            with torch.enable_grad():
                out = model(x, y, collect_telemetry=True) if hasattr(model, "config") else model(x)
                if isinstance(out, dict):
                    logits = out["logits"]
                    loss = out.get("loss")
                else:
                    logits = out
                    loss = None
                if loss is None:
                    loss = F.cross_entropy(logits.float().reshape(-1, v_size), y.reshape(-1))
                measured = False
                if run_grad_probe and trainable and isinstance(loss, torch.Tensor) and loss.requires_grad:
                    loss.backward()
                    measured = any(p.grad is not None for p in trainable)
                monitor = InternalHealthMonitor()
                health = monitor.collect_step(model, out if isinstance(out, dict) else {"logits": logits}, 1)
                tracker = SpikeForensicsTracker()
                forensics = tracker.observe_step(
                    model, 1, loss, outputs=out if isinstance(out, dict) else {"logits": logits}
                )
        finally:
            for p, prev in saved_grads:
                p.grad = prev

        alerts = sorted({str(a) for a in health.get("alerts", [])})
        critical = sorted(a for a in alerts if a in _CRITICAL_ALERTS)
        spike_detected = bool(forensics.get("spike_detected", False))
        root_cause = str(forensics.get("root_cause", "healthy"))
        max_grad = float(forensics.get("grad_norm", health.get("grad_norm", 0.0)))
        mean_loss = float(forensics.get("loss", float(loss.detach())))
        finite = (
            measured
            and math.isfinite(max_grad)
            and math.isfinite(mean_loss)
            and not any(a == "nonfinite_weights_gradients_or_telemetry" for a in alerts)
        )
        source_mode = "micro_grad_probe"

    healthy = bool(
        finite
        and not spike_detected
        and not critical
        and root_cause in ("healthy", "benign_wd_end_of_training_grad_rise")
    )
    if not healthy:
        score = 0.0
    elif alerts:
        score = 0.75
    else:
        score = 1.0
    stats = _axis_stats([score], [0.5], n_bootstrap=min(n_boot, 50), seed=seed + 606)
    return {
        "score": float(score),
        "raw": {
            "healthy": healthy,
            "measured": measured,
            "finite": finite,
            "spike_detected": spike_detected,
            "root_cause": root_cause,
            "max_grad_norm": max_grad,
            "mean_loss": mean_loss,
            "alerts": alerts,
            "critical_alerts": critical,
            "source_mode": source_mode,
        },
        "random_chance_floor": 0.5,
        **stats,
    }


def run_mds6_diagnostics(
    model,
    *,
    tokenizer=None,
    eval_seed: int = 42,
    seed: int | None = None,
    vocab_size: int | None = None,
    seq_len: int | None = None,
    n_trials: int = 16,
    allow_extrapolation: bool = True,
    telemetry_history: Sequence[dict[str, Any]] | None = None,
    run_grad_probe: bool = True,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Run the fast, deterministic MDS-6 mechanistic diagnostic suite (tinyarch-lab-diag-v1)."""
    eff_seed = eval_seed if seed is None else seed
    if isinstance(eff_seed, bool) or not isinstance(eff_seed, int):
        raise ValueError("eval_seed/seed must be an integer")
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 4:
        raise ValueError("n_trials must be an integer >= 4")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 10:
        raise ValueError("n_bootstrap must be an integer >= 10")

    started = time.perf_counter()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(eff_seed)
            v_size, s_len = _infer_vocab_and_seq(model, vocab_size, seq_len)
            probe_len = min(s_len, 32)
            with _evaluation(model):
                axes: dict[str, dict[str, Any]] = {
                    "recall_needle": _eval_recall_needle(model, v_size, probe_len, n_trials, eff_seed, n_bootstrap),
                    "state_tracking": _eval_state_tracking(model, v_size, probe_len, n_trials, eff_seed, n_bootstrap),
                    "copy_induction": _eval_copy_induction(model, v_size, probe_len, n_trials, eff_seed, n_bootstrap),
                    "long_context_slope": _eval_long_context_slope(
                        model, v_size, s_len, allow_extrapolation, eff_seed, n_bootstrap
                    ),
                    "tokenizer_audit_bpb": _eval_tokenizer_audit_bpb(
                        model, tokenizer, v_size, s_len, eff_seed, n_bootstrap
                    ),
                }
                axes["spike_forensics"] = _eval_spike_forensics(
                    model, v_size, s_len, telemetry_history, run_grad_probe, eff_seed, n_bootstrap
                )
    finally:
        torch.set_num_threads(threads)

    axis_scores = {axis: float(axes[axis]["score"]) for axis in MDS6_AXES}
    composite = sum(axis_scores.values()) / len(MDS6_AXES)
    above = [axis for axis in MDS6_AXES if axes[axis]["above_noise_floor"]]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "schema": "tinyarch-lab-diag-v1",
        "seed": eff_seed,
        "vocab_size": v_size,
        "seq_len": s_len,
        "axes": axes,
        "axis_scores": axis_scores,
        "composite_score": float(composite),
        "axes_above_noise_floor": above,
        "all_finite": all(math.isfinite(v) for v in axis_scores.values()),
        "elapsed_ms": float(elapsed_ms),
    }


def _format_chat_messages_fallback(messages: Sequence[dict[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        parts.append(f"<|{role}|>\n{content}\n")
    return "".join(parts)


def check_chat_template_incremental_parity(
    tokenizer: Any,
    messages: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Verify multi-turn incremental chat formatting produces exact prefix token alignment."""
    msgs = list(
        messages
        if messages is not None
        else (
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
            {"role": "user", "content": "Compute 2+2."},
        )
    )
    if len(msgs) < 2:
        raise ValueError("messages must contain at least 2 turns")

    has_template = callable(getattr(tokenizer, "apply_chat_template", None))

    def _encode_prefix(sub_msgs: Sequence[dict[str, str]]) -> tuple[str | None, list[int]]:
        if has_template:
            ids = list(tokenizer.apply_chat_template(sub_msgs, tokenize=True))
            try:
                txt = str(tokenizer.apply_chat_template(sub_msgs, tokenize=False))
            except Exception:
                txt = None
            return txt, [int(t) for t in ids]
        txt = _format_chat_messages_fallback(sub_msgs)
        return txt, [int(t) for t in tokenizer.encode(txt)]

    full_text, full_ids = _encode_prefix(msgs)
    prefix_mismatches: list[dict[str, Any]] = []
    for turn_idx in range(1, len(msgs)):
        prefix_text, prefix_ids = _encode_prefix(msgs[:turn_idx])
        ids_match = len(prefix_ids) <= len(full_ids) and full_ids[: len(prefix_ids)] == prefix_ids
        text_match = True
        if full_text is not None and prefix_text is not None:
            text_match = full_text.startswith(prefix_text)
        if not ids_match or not text_match:
            mismatch_pos = next(
                (i for i, (a, b) in enumerate(zip(prefix_ids, full_ids)) if a != b),
                min(len(prefix_ids), len(full_ids)),
            )
            prefix_mismatches.append(
                {
                    "turn_count": turn_idx,
                    "ids_match": ids_match,
                    "text_match": text_match,
                    "first_mismatch_idx": mismatch_pos,
                    "prefix_len": len(prefix_ids),
                    "full_len": len(full_ids),
                }
            )

    text_vs_token_mismatch = False
    if has_template and full_text is not None and callable(getattr(tokenizer, "encode", None)):
        try:
            re_encoded = [int(t) for t in tokenizer.encode(full_text)]
            text_vs_token_mismatch = re_encoded != full_ids
        except Exception:
            text_vs_token_mismatch = False

    passed = not prefix_mismatches and not text_vs_token_mismatch
    return {
        "schema": "tinyarch-lab-chat-parity-v1",
        "passed": passed,
        "has_apply_chat_template": has_template,
        "num_turns": len(msgs),
        "full_token_count": len(full_ids),
        "prefix_mismatches": prefix_mismatches,
        "text_vs_token_mismatch": text_vs_token_mismatch,
    }


def _find_embedding_weight(model: Any) -> tuple[str, torch.Tensor]:
    for attr_path in (
        "token_embedding",
        "tok_emb",
        "token_emb",
        "embed_tokens",
        "wte",
        "transformer.wte",
        "model.embed_tokens",
        "lm_head",
    ):
        obj = model
        for part in attr_path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and isinstance(getattr(obj, "weight", None), torch.Tensor):
            return attr_path, obj.weight.detach()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding):
            return name or "embedding", module.weight.detach()
    raise ValueError("Could not locate token embedding weights on model")


def audit_glitch_token_embeddings(
    model: Any,
    *,
    tokenizer: Any | None = None,
    z_threshold: float = 4.0,
    min_norm_ratio: float = 0.05,
) -> dict[str, Any]:
    """Detect collapsed, non-finite, or extreme-norm outlier token embeddings."""
    if z_threshold <= 0 or min_norm_ratio < 0:
        raise ValueError("z_threshold must be > 0 and min_norm_ratio >= 0")
    layer_name, weight = _find_embedding_weight(model)
    w = weight.float().cpu()
    if w.ndim != 2 or w.shape[0] == 0:
        raise ValueError(f"Expected 2D embedding table, got shape {tuple(w.shape)}")

    finite_rows = torch.isfinite(w).all(dim=-1)
    non_finite_ids = torch.nonzero(~finite_rows, as_tuple=False).flatten().tolist()
    safe_w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    norms = safe_w.norm(dim=-1)
    mean_norm = float(norms.mean().item())
    median_norm = float(norms.median().item())
    std_norm = float(norms.std(unbiased=False).item())

    dead_cutoff = min_norm_ratio * max(median_norm, 1e-12)
    dead_mask = finite_rows & (norms < dead_cutoff)
    if std_norm > 1e-12:
        z_scores = (norms - mean_norm) / std_norm
        outlier_mask = finite_rows & (z_scores.abs() > z_threshold)
    else:
        z_scores = torch.zeros_like(norms)
        outlier_mask = torch.zeros_like(finite_rows)

    dead_ids = torch.nonzero(dead_mask, as_tuple=False).flatten().tolist()
    outlier_ids = torch.nonzero(outlier_mask, as_tuple=False).flatten().tolist()
    flagged_ids = sorted(set(non_finite_ids) | set(dead_ids) | set(outlier_ids))

    flagged_samples: list[dict[str, Any]] = []
    for tid in flagged_ids[:16]:
        sample: dict[str, Any] = {
            "token_id": int(tid),
            "norm": float(norms[tid].item()),
            "z_score": float(z_scores[tid].item()),
            "non_finite": tid in non_finite_ids,
            "dead": tid in dead_ids,
            "outlier": tid in outlier_ids,
        }
        if tokenizer is not None and callable(getattr(tokenizer, "decode", None)):
            try:
                sample["decoded_repr"] = repr(tokenizer.decode([int(tid)]))
            except Exception:
                pass
        flagged_samples.append(sample)

    return {
        "schema": "tinyarch-lab-glitch-embed-v1",
        "embedding_layer": layer_name,
        "vocab_size": int(w.shape[0]),
        "embed_dim": int(w.shape[1]),
        "mean_norm": mean_norm,
        "median_norm": median_norm,
        "std_norm": std_norm,
        "min_norm": float(norms.min().item()),
        "max_norm": float(norms.max().item()),
        "num_non_finite": len(non_finite_ids),
        "num_dead_tokens": len(dead_ids),
        "num_outlier_tokens": len(outlier_ids),
        "glitch_token_ids": flagged_ids[:64],
        "flagged_samples": flagged_samples,
        "passed": len(flagged_ids) == 0,
    }
