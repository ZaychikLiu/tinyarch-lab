"""Fair T0-v2 HPO sweep, multi-seed CRN evaluation, and ledger helpers.

Implements matched-budget Warmup-Stable-Decay Successive Halving (WSD-SH),
Common Random Numbers (CRN) multi-seed aggregation with clustered bootstrap
confidence intervals and noise-floor checks, plus MDS-6 + FairnessLedger wiring.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

from tinyarch_lab.data.diagnostics import run_mds6_diagnostics
from tinyarch_lab.data.eval import compare_against_noise_floor, paired_clustered_bootstrap
from tinyarch_lab.protocol.fairness import _CRITICAL_ALERTS, FairnessLedger, evaluate_fairness_ledger


def _finite_rank_value(val: Any, lower_is_better: bool) -> float:
    if isinstance(val, bool):
        return float("inf")
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float("inf")
    if not math.isfinite(num):
        return float("inf")
    return num if lower_is_better else -num


def _is_run_healthy(run: dict[str, Any]) -> bool:
    health = run.get("health") or {}
    if not isinstance(health, dict):
        return False
    records = [health, *(run.get("health_curve") or ())]
    if not any(records):
        return False
    for entry in records:
        if not isinstance(entry, dict):
            return False
        if (
            entry.get("healthy") is False
            or entry.get("finite") is False
            or bool(entry.get("spike_detected"))
            or any(str(a) in _CRITICAL_ALERTS for a in (entry.get("alerts") or ()))
        ):
            return False
        gn = entry.get("pre_clip_grad_norm")
        if gn is None:
            gn = entry.get("grad_norm")
        if gn is not None:
            try:
                gn_val = float(gn)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(gn_val) or gn_val > 100.0:
                return False

    for metric_key in ("final_loss", "val_loss", "val_bpb"):
        val = run.get(metric_key)
        if val is not None:
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(fval):
                return False

    curve_losses: list[float] = []
    for pt in run.get("learning_curve") or ():
        if isinstance(pt, dict) and pt.get("train_loss") is not None:
            try:
                lv = float(pt["train_loss"])
            except (TypeError, ValueError):
                return False
            if not math.isfinite(lv):
                return False
            curve_losses.append(lv)
    if len(curve_losses) >= 4:
        med = statistics.median(curve_losses)
        if max(curve_losses) > max(5.0 * abs(med), med + 10.0):
            return False

    return True


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and values[order[end]] == values[order[idx]]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        for pos in range(idx, end):
            ranks[order[pos]] = avg_rank
        idx = end
    return ranks


def check_early_stop_rank_correlation(
    early_scores: Sequence[float] | Mapping[str, float],
    final_scores: Sequence[float] | Mapping[str, float],
    *,
    schedule_compressed: bool = False,
    lower_is_better: bool = True,
    min_rho: float = 0.5,
) -> dict[str, Any]:
    """Detect rank inversion between early-stop scores and final scores via Spearman rho."""
    if (
        isinstance(min_rho, bool)
        or not isinstance(min_rho, (int, float))
        or not math.isfinite(min_rho)
        or not -1.0 <= min_rho <= 1.0
    ):
        raise ValueError("min_rho must lie in [-1.0, 1.0]")
    if isinstance(early_scores, Mapping) and isinstance(final_scores, Mapping):
        if set(early_scores) != set(final_scores):
            raise ValueError("early_scores and final_scores mappings must share identical keys")
        keys = sorted(early_scores)
        early = [float(early_scores[k]) for k in keys]
        final = [float(final_scores[k]) for k in keys]
    elif isinstance(early_scores, Mapping) or isinstance(final_scores, Mapping):
        raise TypeError("early_scores and final_scores must both be mappings or both be sequences")
    else:
        early = [float(v) for v in early_scores]
        final = [float(v) for v in final_scores]
    if len(early) != len(final) or len(early) < 2:
        raise ValueError("early_scores and final_scores must have equal length >= 2")
    if any(not math.isfinite(v) for v in early + final):
        raise ValueError("early_scores and final_scores must be finite")

    early_ranks = _average_ranks(early)
    final_ranks = _average_ranks(final)
    n = len(early)
    mean_e = sum(early_ranks) / n
    mean_f = sum(final_ranks) / n
    num = sum((er - mean_e) * (fr - mean_f) for er, fr in zip(early_ranks, final_ranks))
    den_e = sum((er - mean_e) ** 2 for er in early_ranks)
    den_f = sum((fr - mean_f) ** 2 for fr in final_ranks)
    denom = math.sqrt(den_e * den_f)
    rho = (num / denom) if denom > 0.0 else 0.0
    rho = max(-1.0, min(1.0, float(rho)))

    best_early_idx = min(range(n), key=lambda i: early[i] if lower_is_better else -early[i])
    best_final_idx = min(range(n), key=lambda i: final[i] if lower_is_better else -final[i])
    rank_inversion = bool(rho < float(min_rho))
    warning: str | None = None
    if rank_inversion and schedule_compressed:
        warning = "early_stop_rank_inversion_under_compressed_schedule"
    elif rank_inversion:
        warning = "early_stop_rank_inversion_detected"
    elif schedule_compressed:
        warning = "schedule_compressed_early_stop_risk"
    return {
        "spearman_rho": rho,
        "n_arms": n,
        "min_rho_threshold": float(min_rho),
        "rank_inversion_detected": rank_inversion,
        "rank_preserved": not rank_inversion,
        "schedule_compressed": bool(schedule_compressed),
        "top1_preserved": best_early_idx == best_final_idx,
        "early_ranks": early_ranks,
        "final_ranks": final_ranks,
        "warning": warning,
    }


def select_anchored_lr(
    train_fn: Callable[[float, float, int, int], dict[str, Any]],
    *,
    lr_grid: Sequence[float] = (1.5e-3, 3.0e-3, 5.0e-3, 8.0e-3),
    wd_grid: Sequence[float] = (0.01,),
    total_steps: int = 16,
    rungs: Sequence[int] | None = None,
    eta: int = 2,
    seed: int = 42,
    metric_key: str = "val_bpb",
    lower_is_better: bool = True,
    step_flops: float | None = None,
    hpo_schedule: str = "wsd_sh",
    elr_matched: bool = False,
    top_rung_seeds: Sequence[int] | int | None = None,
) -> dict[str, Any]:
    """Run matched-budget WSD-SH hyperparameter tuning over an ``(lr, wd)`` grid.

    Every arm shares the exact same candidate grid, rung lengths, and halving
    factor ``eta``, guaranteeing identical HPO budgets (``wsd_sh_matched=True``).
    When ``elr_matched=True``, scales ``weight_decay`` inversely with ``lr`` so
    effective learning rate ``lr * weight_decay`` stays constant along each
    ``wd_grid`` curve. When ``top_rung_seeds`` is provided, the final rung
    evaluates surviving candidates across multiple seeds and averages metrics.
    ``train_fn`` is invoked as ``train_fn(lr, weight_decay, steps, seed)``.
    """
    if not lr_grid or not wd_grid:
        raise ValueError("lr_grid and wd_grid must produce at least one configuration")
    lr_vals = [float(lr) for lr in lr_grid]
    wd_vals = [float(wd) for wd in wd_grid]
    if any(not math.isfinite(lr) or lr <= 0.0 for lr in lr_vals):
        raise ValueError("lr_grid values must be finite and positive")
    if any(not math.isfinite(wd) or wd < 0.0 for wd in wd_vals):
        raise ValueError("wd_grid values must be finite and nonnegative")
    if elr_matched:
        ref_lr = math.exp(sum(math.log(lr) for lr in lr_vals) / len(lr_vals))
        candidates = [(lr, wd * (ref_lr / lr)) for lr in lr_vals for wd in wd_vals]
    else:
        candidates = [(lr, wd) for lr in lr_vals for wd in wd_vals]

    if top_rung_seeds is None:
        top_seeds = [int(seed)]
    elif isinstance(top_rung_seeds, int) and not isinstance(top_rung_seeds, bool):
        if top_rung_seeds < 1:
            raise ValueError("top_rung_seeds integer count must be >= 1")
        top_seeds = [int(seed) + idx * 97 for idx in range(top_rung_seeds)]
    elif isinstance(top_rung_seeds, Sequence) and not isinstance(top_rung_seeds, (str, bytes)):
        top_seeds = [int(s) for s in top_rung_seeds]
        if not top_seeds:
            raise ValueError("top_rung_seeds sequence cannot be empty")
    else:
        raise ValueError("top_rung_seeds must be None, positive int, or sequence of ints")

    if rungs is None:
        if total_steps <= 4:
            rung_list = [int(total_steps)]
        elif total_steps <= 8:
            rung_list = sorted({max(2, total_steps // 2), int(total_steps)})
        else:
            rung_list = sorted({max(4, total_steps // 3), max(6, (2 * total_steps) // 3), int(total_steps)})
    else:
        rung_list = sorted({max(1, int(r)) for r in rungs})

    eta_val = max(2, int(eta))
    active = list(candidates)
    history: list[dict[str, Any]] = []
    rung_evals = 0
    total_hpo_steps = 0
    best_entry: tuple[float, float, float, dict[str, Any]] | None = None

    for rung_idx, steps in enumerate(rung_list):
        is_top_rung = rung_idx == len(rung_list) - 1
        seeds_for_rung = top_seeds if is_top_rung else [int(seed)]
        scored: list[tuple[tuple[int, float], float, float, dict[str, Any]]] = []
        for lr, wd in active:
            seed_runs: list[dict[str, Any]] = []
            seed_metrics: list[float] = []
            seed_unhealthy = False
            for s_val in seeds_for_rung:
                rung_evals += 1
                total_hpo_steps += int(steps)
                try:
                    run = train_fn(lr, wd, steps, s_val)
                    raw_metric = run.get(metric_key)
                    r_val = _finite_rank_value(raw_metric, lower_is_better)
                    m_val = (
                        float(raw_metric)
                        if (
                            isinstance(raw_metric, (int, float))
                            and not isinstance(raw_metric, bool)
                            and math.isfinite(r_val)
                        )
                        else float("nan")
                    )
                    if not (math.isfinite(r_val) and _is_run_healthy(run)):
                        seed_unhealthy = True
                except (FloatingPointError, RuntimeError) as exc:
                    run = {"health": {"alerts": [type(exc).__name__]}}
                    m_val = float("nan")
                    seed_unhealthy = True
                seed_runs.append(run)
                seed_metrics.append(m_val)
            all_finite = all(math.isfinite(v) for v in seed_metrics)
            mean_metric = (sum(seed_metrics) / len(seed_metrics)) if all_finite else float("nan")
            rank_val = _finite_rank_value(mean_metric, lower_is_better) if all_finite else float("inf")
            unhealthy = int(seed_unhealthy or not math.isfinite(rank_val))
            rep_run = dict(seed_runs[0])
            if len(seed_runs) > 1:
                rep_run["top_rung_runs"] = seed_runs
                rep_run["top_rung_seeds"] = list(seeds_for_rung)
                if math.isfinite(mean_metric):
                    rep_run[metric_key] = mean_metric
            history.append(
                {
                    "rung": rung_idx,
                    "steps": int(steps),
                    "lr": lr,
                    "weight_decay": wd,
                    "elr": lr * wd,
                    "seeds": list(seeds_for_rung),
                    metric_key: mean_metric if math.isfinite(mean_metric) else None,
                    "healthy": unhealthy == 0,
                }
            )
            scored.append(((unhealthy, rank_val), lr, wd, rep_run))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        top_rank, top_lr, top_wd, top_run = scored[0]
        if top_rank[0]:
            raise ValueError(f"No healthy finite HPO candidate at rung {rung_idx}")
        top_metric = float(top_run[metric_key])
        best_entry = (top_lr, top_wd, top_metric, top_run)

        if is_top_rung or len(scored) == 1:
            active = [(top_lr, top_wd)]
        else:
            keep = max(1, math.ceil(len(scored) / eta_val))
            active = [(lr, wd) for _, lr, wd, _ in scored[:keep]]

    assert best_entry is not None
    best_lr, best_wd, best_metric, best_run = best_entry
    hpo_flops = float(step_flops) * total_hpo_steps if step_flops is not None else None
    return {
        "best_lr": best_lr,
        "best_weight_decay": best_wd,
        "best_elr": best_lr * best_wd,
        "best_metric": best_metric,
        "best_run": best_run,
        "trials_evaluated": len(candidates),
        "rung_evaluations": rung_evals,
        "total_hpo_steps": total_hpo_steps,
        "total_hpo_flops": hpo_flops,
        "rungs": rung_list,
        "hpo_schedule": hpo_schedule,
        "elr_matched": bool(elr_matched),
        "wd_tuned": len({wd for _, wd in candidates}) > 1,
        "top_rung_seeds": list(top_seeds),
        "wsd_sh_matched": True,
        "history": history,
    }


def _extract_sample_vector(
    runs: Sequence[dict[str, Any]],
    metric_key: str,
    seeds: Sequence[int],
) -> tuple[list[float], list[int]]:
    """Build evaluation vectors and cluster IDs across CRN seeds.

    Uses per-sequence validation BPB vectors when available (and matching
    ``metric_key == 'val_bpb'``) so clustered bootstrap and z-tests reflect
    intra-seed and inter-seed variance; otherwise falls back to scalar seed scores.
    """
    if metric_key == "val_bpb" and all(
        isinstance(r.get("val_bpb_samples"), Sequence) and len(r["val_bpb_samples"]) > 0 for r in runs
    ):
        vals: list[float] = []
        clusters: list[int] = []
        for seed, r in zip(seeds, runs):
            for v in r["val_bpb_samples"]:
                vals.append(float(v))
                # Cluster at seed granularity so intra-seed validation batches are not treated as independent seeds.
                clusters.append(int(seed))
        return vals, clusters
    vals = [float(r[metric_key]) for r in runs]
    clusters = [int(s) for s in seeds[: len(vals)]]
    return vals, clusters


def run_multiseed_crn(
    run_seed_fn: Callable[[int], dict[str, Any]],
    *,
    seeds: Sequence[int] = (42, 137, 2026),
    baseline_runs: Sequence[dict[str, Any]] | None = None,
    baseline_scores: Sequence[float] | None = None,
    metric_key: str = "val_bpb",
    random_chance_floor: float | None = None,
    lower_is_better: bool = True,
    n_resamples: int = 500,
    alpha: float = 0.05,
    z_threshold: float = 2.0,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Execute ``run_seed_fn`` over CRN seeds and compute CRN uncertainty stats."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    if len(set(seed_list)) != len(seed_list):
        raise ValueError("CRN seed IDs must be unique")
    runs = [run_seed_fn(seed) for seed in seed_list]
    if any("seed" in run and int(run["seed"]) != seed for run, seed in zip(runs, seed_list)):
        raise ValueError("Candidate seed IDs do not match requested CRN seeds")
    seed_scores = [float(r[metric_key]) for r in runs]
    mean = sum(seed_scores) / len(seed_scores)
    std = statistics.stdev(seed_scores) if len(seed_scores) >= 2 else 0.0

    cand_samples, cand_clusters = _extract_sample_vector(runs, metric_key, seed_list)

    # Confidence interval of the candidate mean itself via paired bootstrap vs 0.
    zero_ref = [0.0] * len(cand_samples)
    self_boot = paired_clustered_bootstrap(
        cand_samples,
        zero_ref,
        cluster_ids=cand_clusters,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=bootstrap_seed,
    )

    paired_boot: dict[str, Any] | None = None
    base_samples: list[float] | None = None
    if baseline_runs is not None:
        base_runs_list = list(baseline_runs)
        if len(base_runs_list) != len(runs) or any("seed" not in r for r in base_runs_list):
            raise ValueError("baseline_runs must include one matching entry per CRN seed ID")
        by_seed = {int(br["seed"]): br for br in base_runs_list}
        if set(by_seed) != set(seed_list):
            raise ValueError("baseline_runs seed IDs do not match CRN seeds")
        base_samples, base_clusters = _extract_sample_vector([by_seed[s] for s in seed_list], metric_key, seed_list)
        if base_clusters != cand_clusters:
            raise ValueError("Paired baseline and candidate sample counts differ by seed")
    elif baseline_scores is not None:
        base_list = [float(x) for x in baseline_scores]
        if len(base_list) == len(cand_samples):
            base_samples = base_list
        elif len(base_list) == len(seed_scores) and all(
            isinstance(r.get("val_bpb_samples"), Sequence) and len(r["val_bpb_samples"]) > 0 for r in runs
        ):
            expanded: list[float] = []
            for base_val, r in zip(base_list, runs):
                expanded.extend([base_val] * len(r["val_bpb_samples"]))
            base_samples = expanded
        else:
            raise ValueError("baseline_scores must align with CRN seeds or samples")

    if base_samples is not None and len(base_samples) == len(cand_samples):
        paired_boot = paired_clustered_bootstrap(
            cand_samples,
            base_samples,
            cluster_ids=cand_clusters,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=bootstrap_seed + 1,
        )

    # Noise-floor comparison prefers explicit random-chance baseline when supplied,
    # otherwise compares against paired baseline scores if multi-sample.
    noise_ref: list[float] | None = None
    if random_chance_floor is not None and math.isfinite(float(random_chance_floor)):
        noise_ref = [float(random_chance_floor)] * len(cand_samples)
    elif base_samples is not None:
        noise_ref = base_samples

    noise_stats: dict[str, Any] | None = None
    above_noise_floor = False
    if noise_ref is not None and (len(cand_samples) >= 2 or len(noise_ref) >= 2):
        noise_stats = compare_against_noise_floor(
            cand_samples,
            noise_ref,
            cluster_ids=cand_clusters,
            lower_is_better=lower_is_better,
            z_threshold=z_threshold,
        )
        above_noise_floor = bool(noise_stats["clears_noise_floor"])

    # Compute per-metric seed standard deviations when present on all seed runs.
    metric_seed_stds: dict[str, float] = {metric_key: float(std)}
    for extra_key in (
        "val_loss",
        "mqar_acc",
        "induction_acc",
        "copy_induction",
        "state_tracking",
        "extrap_val_bpb",
        "extrap_mqar_acc",
    ):
        if all(
            extra_key in r and isinstance(r[extra_key], (int, float)) and math.isfinite(float(r[extra_key]))
            for r in runs
        ):
            vals = [float(r[extra_key]) for r in runs]
            metric_seed_stds[extra_key] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0

    # Pick representative seed run closest to the multi-seed mean (preferring seed 0 on ties).
    rep_idx = min(range(len(runs)), key=lambda i: abs(seed_scores[i] - mean))

    return {
        "seeds": seed_list,
        "runs": runs,
        "representative_run": runs[rep_idx],
        "mean": float(mean),
        "std": float(std),
        "seed_std": float(std),
        "metric_seed_stds": metric_seed_stds,
        "seed_scores": seed_scores,
        "sample_scores": cand_samples,
        "cluster_ids": cand_clusters,
        "ci_low": float(self_boot["ci_low"]),
        "ci_high": float(self_boot["ci_high"]),
        "ci_95": {
            "ci_low": float(self_boot["ci_low"]),
            "ci_high": float(self_boot["ci_high"]),
            "seed_std": float(std),
        },
        "paired_ci": paired_boot,
        "paired_bootstrap": paired_boot,
        "above_noise_floor": above_noise_floor,
        "noise_floor_stats": noise_stats,
        "noise_floor": (
            {
                "floor": float(
                    random_chance_floor if random_chance_floor is not None else noise_stats["baseline_mean"]
                ),
                "noise_floor": float(noise_stats["noise_floor"]),
                "delta_noise_band": (
                    float(paired_boot.get("std_error", 0.0)) * float(z_threshold)
                    if paired_boot is not None
                    else float(std) * float(z_threshold)
                ),
                "z_score": float(noise_stats["z_score"]),
                "above_noise_floor": above_noise_floor,
                "clears_noise_floor": bool(noise_stats["clears_noise_floor"]),
            }
            if noise_stats is not None
            else None
        ),
    }


def aggregate_seed_health(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate losses, health entries, and max grad norm across all seed runs."""
    losses: list[float] = []
    health_entries: list[dict[str, Any]] = []
    grad_norms: list[float] = []
    for run in runs:
        curve = run.get("learning_curve") or ()
        if curve:
            for pt in curve:
                if isinstance(pt, Mapping) and pt.get("train_loss") is not None:
                    losses.append(float(pt["train_loss"]))
        elif run.get("val_loss") is not None:
            losses.append(float(run["val_loss"]))
        h_rep = run.get("health")
        if isinstance(h_rep, Mapping):
            health_entries.append(dict(h_rep))
        for hc in run.get("health_curve") or ():
            if isinstance(hc, Mapping):
                health_entries.append(dict(hc))
    for entry in health_entries:
        for gk in ("pre_clip_grad_norm", "max_grad_norm", "grad_norm"):
            gv = entry.get(gk)
            if gv is not None and not isinstance(gv, bool) and isinstance(gv, (int, float)) and math.isfinite(gv):
                grad_norms.append(float(gv))
    return {
        "losses": losses,
        "health_entries": health_entries,
        "max_grad_norm": max(grad_norms) if grad_norms else None,
    }


def evaluate_run_fairness(
    model: Any | None,
    *,
    rel_flops_err: float | None = None,
    cumulative_flops_err: float | None = None,
    rel_tokens_err: float | None = None,
    rel_params_err: float | None = None,
    candidate_audit: dict[str, Any] | None = None,
    anchor_audit: dict[str, Any] | None = None,
    candidate_tokens: float | None = None,
    anchor_tokens: float | None = None,
    cumulative_flops: float | None = None,
    expected_cumulative_flops: float | None = None,
    cache_bytes_ratio: float | None = None,
    anchor_protocol_valid: bool = True,
    anchor_above_noise_floor: bool = True,
    losses: Sequence[float] | None = None,
    final_loss: float | None = None,
    max_grad_norm: float | None = None,
    grad_norm_threshold: float = 100.0,
    health_report: dict[str, Any] | None = None,
    health_curve: Sequence[dict[str, Any]] | None = None,
    candidate_scores: Sequence[float] | None = None,
    baseline_scores: Sequence[float] | None = None,
    paired_bootstrap: Mapping[str, Any] | None = None,
    sesoi: float = 0.005,
    random_chance_floor: float | None = None,
    cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = True,
    lr_tuned: bool | None = None,
    anchor_lr_tuned: bool | None = None,
    candidate_hpo_trials: int | None = None,
    anchor_hpo_trials: int | None = None,
    candidate_hpo_flops: float | None = None,
    anchor_hpo_flops: float | None = None,
    wsd_sh_matched: bool | None = None,
    hpo_budget_matched: bool | None = None,
    hpo_schedule: str | None = None,
    eval_mode: str = "unweighted_bpb_probe",
    probe_loss_weight_eval: float = 1.0,
    circular_probe_detected: bool = False,
    is_anchor: bool = False,
    max_rel_flops_err: float = 0.01,
    max_rel_params_err: float | None = 0.15,
    seed: int = 42,
    mds6_trials: int = 8,
    mds6_bootstrap: int = 200,
    run_grad_probe: bool = True,
    **fairness_kwargs: Any,
) -> dict[str, Any]:
    """Run MDS-6 diagnostics (when model provided) and evaluate FairnessLedger."""
    mds6: dict[str, Any] | None = None
    if model is not None:
        mds6 = run_mds6_diagnostics(
            model,
            eval_seed=seed,
            n_trials=mds6_trials,
            allow_extrapolation=True,
            telemetry_history=health_curve,
            run_grad_probe=run_grad_probe,
            n_bootstrap=mds6_bootstrap,
        )

    ledger: FairnessLedger = evaluate_fairness_ledger(
        rel_flops_err=rel_flops_err,
        cumulative_flops_err=cumulative_flops_err,
        rel_tokens_err=rel_tokens_err,
        rel_params_err=rel_params_err,
        candidate_audit=candidate_audit,
        anchor_audit=anchor_audit,
        candidate_tokens=int(candidate_tokens) if candidate_tokens is not None else None,
        anchor_tokens=int(anchor_tokens) if anchor_tokens is not None else None,
        cumulative_flops=cumulative_flops,
        expected_cumulative_flops=expected_cumulative_flops,
        cache_bytes_ratio=cache_bytes_ratio,
        anchor_protocol_valid=anchor_protocol_valid,
        anchor_above_noise_floor=anchor_above_noise_floor,
        losses=losses,
        final_loss=final_loss,
        max_grad_norm=max_grad_norm,
        grad_norm_threshold=grad_norm_threshold,
        health_report=health_report,
        health_curve=health_curve,
        candidate_scores=candidate_scores,
        baseline_scores=baseline_scores,
        paired_bootstrap=paired_bootstrap,
        sesoi=sesoi,
        random_chance_floor=random_chance_floor,
        cluster_ids=cluster_ids,
        lower_is_better=lower_is_better,
        seed=seed,
        lr_tuned=lr_tuned,
        anchor_lr_tuned=anchor_lr_tuned,
        candidate_hpo_trials=candidate_hpo_trials,
        anchor_hpo_trials=anchor_hpo_trials,
        candidate_hpo_flops=candidate_hpo_flops,
        anchor_hpo_flops=anchor_hpo_flops,
        wsd_sh_matched=wsd_sh_matched,
        hpo_budget_matched=hpo_budget_matched,
        hpo_schedule=hpo_schedule,
        eval_mode=cast("Literal['unweighted_bpb_probe', 'oracle', 'loss_only']", eval_mode),
        probe_loss_weight_eval=probe_loss_weight_eval,
        circular_probe_detected=circular_probe_detected,
        is_anchor=is_anchor,
        max_rel_flops_err=max_rel_flops_err,
        max_rel_params_err=max_rel_params_err,
        **fairness_kwargs,
    )
    return {
        "mds6": mds6,
        "fairness": ledger.to_dict(),
    }
