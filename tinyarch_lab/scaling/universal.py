"""Universal Scaling Law (arXiv:2611.35517) trajectory collapse, prediction, and downstream transforms.

Pure CPU + NumPy + math implementation with zero external solver dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

VALID_SCHEDULES: tuple[str, ...] = (
    "cosine",
    "wsd",
    "wsd_cosine",
    "wsd_linear",
    "wsd_1sqrt",
    "constant",
)

MIN_PARAMS_THRESHOLD = 10_000_000
MIN_TPP_THRESHOLD = 10


def _validate_schedule_params(
    schedule: str,
    warmup_frac: float,
    decay_frac: float,
    min_lr_ratio: float | None,
) -> float:
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"Unknown schedule {schedule!r}; expected one of {VALID_SCHEDULES}")
    if isinstance(warmup_frac, bool) or not math.isfinite(warmup_frac) or not 0.0 <= warmup_frac < 1.0:
        raise ValueError("warmup_frac must be finite and lie in [0.0, 1.0)")
    if isinstance(decay_frac, bool) or not math.isfinite(decay_frac) or not 0.0 <= decay_frac <= 1.0:
        raise ValueError("decay_frac must be finite and lie in [0.0, 1.0]")
    default_min = 0.0 if schedule == "wsd_linear" else 0.1
    min_ratio = default_min if min_lr_ratio is None else float(min_lr_ratio)
    if isinstance(min_lr_ratio, bool) or not math.isfinite(min_ratio) or not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_lr_ratio must lie in [0.0, 1.0]")
    return min_ratio


def _as_unit_interval_array(x: float | Sequence[float] | np.ndarray) -> tuple[np.ndarray, bool]:
    is_scalar = np.ndim(x) == 0
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must be finite")
    if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
        raise ValueError("x must lie in [0.0, 1.0]")
    return np.clip(arr, 0.0, 1.0), is_scalar


def schedule_shape(
    x: float | Sequence[float] | np.ndarray,
    *,
    schedule: str = "cosine",
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_lr_ratio: float | None = None,
) -> float | np.ndarray:
    """Vectorized learning-rate multiplier s(x) for x in [0, 1] matching tinyarch_lab/train.py."""
    min_ratio = _validate_schedule_params(schedule, warmup_frac, decay_frac, min_lr_ratio)
    x_arr, is_scalar = _as_unit_interval_array(x)

    out = np.ones_like(x_arr, dtype=np.float64)
    if warmup_frac > 0.0:
        warmup_mask = x_arr <= warmup_frac
        out = np.where(warmup_mask, x_arr / warmup_frac, out)
    else:
        warmup_mask = np.zeros_like(x_arr, dtype=bool)

    if schedule != "constant":
        post_mask = ~warmup_mask
        if schedule == "cosine":
            progress = np.clip((x_arr - warmup_frac) / (1.0 - warmup_frac), 0.0, 1.0)
            cos_val = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(math.pi * progress))
            out = np.where(post_mask, cos_val, out)
        else:
            if decay_frac == 0.0:
                decay_progress = np.zeros_like(x_arr, dtype=np.float64)
            else:
                decay_start = max(warmup_frac, 1.0 - decay_frac)
                span = max(1e-12, 1.0 - decay_start)
                decay_progress = np.clip((x_arr - decay_start) / span, 0.0, 1.0)
            if schedule in ("wsd", "wsd_cosine"):
                decay_val = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(math.pi * decay_progress))
            elif schedule == "wsd_linear":
                decay_val = min_ratio + (1.0 - min_ratio) * (1.0 - decay_progress)
            else:  # wsd_1sqrt
                decay_val = min_ratio + (1.0 - min_ratio) * (1.0 - np.sqrt(decay_progress))
            out = np.where(post_mask, decay_val, out)

    if is_scalar:
        return float(out.item())
    return out


def _schedule_integral(
    x: np.ndarray | float,
    *,
    schedule: str,
    warmup_frac: float,
    decay_frac: float,
    min_lr_ratio: float | None,
) -> np.ndarray:
    """Exact analytical cumulative integral S(x) = int_0^x s(u) du."""
    min_ratio = _validate_schedule_params(schedule, warmup_frac, decay_frac, min_lr_ratio)
    x_arr, _ = _as_unit_interval_array(x)

    if warmup_frac > 0.0:
        x_w = np.minimum(x_arr, warmup_frac)
        warmup_int = 0.5 * (x_w**2) / warmup_frac
    else:
        warmup_int = np.zeros_like(x_arr, dtype=np.float64)

    if schedule == "constant":
        post_int = np.maximum(0.0, x_arr - warmup_frac)
    elif schedule == "cosine":
        span = 1.0 - warmup_frac
        p = np.clip((x_arr - warmup_frac) / span, 0.0, 1.0)
        post_int = span * (min_ratio * p + 0.5 * (1.0 - min_ratio) * (p + np.sin(math.pi * p) / math.pi))
    else:
        decay_start = 1.0 if decay_frac == 0.0 else max(warmup_frac, 1.0 - decay_frac)
        stable_int = np.maximum(0.0, np.minimum(x_arr, decay_start) - warmup_frac)
        decay_span = 1.0 - decay_start
        if decay_span <= 1e-12:
            decay_int = np.zeros_like(x_arr, dtype=np.float64)
        else:
            q = np.clip((x_arr - decay_start) / decay_span, 0.0, 1.0)
            if schedule in ("wsd", "wsd_cosine"):
                decay_int = decay_span * (min_ratio * q + 0.5 * (1.0 - min_ratio) * (q + np.sin(math.pi * q) / math.pi))
            elif schedule == "wsd_linear":
                decay_int = decay_span * (min_ratio * q + (1.0 - min_ratio) * (q - 0.5 * (q**2)))
            else:  # wsd_1sqrt
                decay_int = decay_span * (min_ratio * q + (1.0 - min_ratio) * (q - (2.0 / 3.0) * (q**1.5)))
        post_int = stable_int + decay_int

    return warmup_int + post_int


def closed_form_phi(
    x: float | Sequence[float] | np.ndarray,
    *,
    A: float = 1.0,
    Q: float = 0.5,
    R: float = 0.2,
    S0: float = 0.05,
    schedule: str = "cosine",
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_lr_ratio: float | None = None,
) -> float | np.ndarray:
    """Closed-form universal curve Phi(x) = f(x) / f(1) with f(x) = A*(S(x) + S0)^(-Q) + R*s(x)."""
    for name, val, allow_zero in (("A", A, False), ("Q", Q, False), ("R", R, True), ("S0", S0, False)):
        if isinstance(val, bool) or not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
            bound_desc = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} must be finite and {bound_desc}")

    x_arr, is_scalar = _as_unit_interval_array(x)
    S_x = _schedule_integral(
        x_arr,
        schedule=schedule,
        warmup_frac=warmup_frac,
        decay_frac=decay_frac,
        min_lr_ratio=min_lr_ratio,
    )
    s_x = np.asarray(
        schedule_shape(
            x_arr,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        ),
        dtype=np.float64,
    )
    S_1 = float(
        _schedule_integral(
            1.0,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        ).item()
    )
    s_1 = float(
        schedule_shape(
            1.0,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        )
    )

    f_x = float(A) * np.power(S_x + float(S0), -float(Q)) + float(R) * s_x
    f_1 = float(A) * ((S_1 + float(S0)) ** (-float(Q))) + float(R) * s_1
    phi = f_x / f_1
    if is_scalar:
        return float(phi.item())
    return phi


def fit_closed_form_phi(
    grid_x: Sequence[float] | np.ndarray,
    target_phi: Sequence[float] | np.ndarray,
    *,
    schedule: str = "cosine",
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_lr_ratio: float | None = None,
) -> dict[str, Any]:
    """Fit parametric closed-form Phi(x) parameters (A, Q, R, S0) to a normalized curve."""
    gx, _ = _as_unit_interval_array(grid_x)
    target = np.asarray(target_phi, dtype=np.float64)
    if gx.ndim != 1 or target.ndim != 1 or gx.shape[0] != target.shape[0] or gx.shape[0] < 3:
        raise ValueError("grid_x and target_phi must be 1D sequences of matching length >= 3")
    if not np.all(np.isfinite(target)):
        raise ValueError("target_phi must be finite")

    S_x = _schedule_integral(
        gx,
        schedule=schedule,
        warmup_frac=warmup_frac,
        decay_frac=decay_frac,
        min_lr_ratio=min_lr_ratio,
    )
    s_x = np.asarray(
        schedule_shape(
            gx,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        ),
        dtype=np.float64,
    )
    S_1 = float(
        _schedule_integral(
            1.0,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        ).item()
    )
    s_1 = float(
        schedule_shape(
            1.0,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        )
    )

    def eval_phi(q_val: float, s0_val: float, r_val: float) -> np.ndarray:
        g1 = np.power(S_x + s0_val, -q_val)
        g1_1 = (S_1 + s0_val) ** (-q_val)
        return (g1 + r_val * s_x) / (g1_1 + r_val * s_1)

    candidates: list[tuple[float, float, float, float]] = []
    for q_init in (0.15, 0.35, 0.5, 0.8, 1.3, 2.0):
        for s0_init in (0.005, 0.02, 0.05, 0.15, 0.4):
            for r_init in (0.02, 0.08, 0.25, 0.75, 1.5):
                pred = eval_phi(q_init, s0_init, r_init)
                sse = float(np.sum((pred - target) ** 2))
                candidates.append((sse, q_init, s0_init, r_init))
    candidates.sort(key=lambda item: item[0])

    r_log_lo = math.log(1e-8)
    r_log_hi = math.log(25.0)

    def unpack(theta: np.ndarray) -> tuple[float, float, float]:
        q_v = float(math.exp(np.clip(theta[0], math.log(0.02), math.log(5.0))))
        s0_v = float(math.exp(np.clip(theta[1], math.log(1e-4), math.log(10.0))))
        r_v = float(math.exp(np.clip(theta[2], r_log_lo, r_log_hi)))
        return q_v, s0_v, r_v

    def bound(theta: np.ndarray) -> np.ndarray:
        out = theta.copy()
        out[0] = np.clip(out[0], math.log(0.02), math.log(5.0))
        out[1] = np.clip(out[1], math.log(1e-4), math.log(10.0))
        out[2] = np.clip(out[2], r_log_lo, r_log_hi)
        return out

    best: tuple[float, tuple[float, float, float], np.ndarray] | None = None
    for _, q_init, s0_init, r_init in candidates[:3]:
        theta = np.array([math.log(q_init), math.log(s0_init), math.log(max(r_init, 0.02))], dtype=np.float64)
        damping = 1e-3
        for _ in range(100):
            q_v, s0_v, r_v = unpack(theta)
            pred = eval_phi(q_v, s0_v, r_v)
            res = pred - target
            cost = float(res @ res)
            jac = np.empty((gx.shape[0], 3), dtype=np.float64)
            eps = 1e-6
            for k in range(3):
                step = np.zeros(3, dtype=np.float64)
                step[k] = eps
                tp = bound(theta + step)
                tm = bound(theta - step)
                dt = float(tp[k] - tm[k])
                if dt > 0:
                    pp = eval_phi(*unpack(tp))
                    pm = eval_phi(*unpack(tm))
                    jac[:, k] = (pp - pm) / dt
                else:
                    jac[:, k] = 0.0
            h = jac.T @ jac
            try:
                delta = np.linalg.solve(
                    h + damping * np.diag(np.maximum(np.diag(h), 1e-10)),
                    -jac.T @ res,
                )
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            cand = bound(theta + delta)
            cand_res = eval_phi(*unpack(cand)) - target
            new_cost = float(cand_res @ cand_res)
            if new_cost < cost:
                theta = cand
                damping = max(damping / 3.0, 1e-12)
                if cost - new_cost < 1e-16 or float(np.linalg.norm(delta)) < 1e-9:
                    break
            else:
                damping = min(damping * 10.0, 1e12)
        q_v, s0_v, r_v = unpack(theta)
        pred = eval_phi(q_v, s0_v, r_v)
        sse = float(np.sum((pred - target) ** 2))
        if best is None or sse < best[0]:
            best = (sse, (q_v, s0_v, r_v), pred)

    assert best is not None
    sse, (best_Q, best_S0, best_R), fitted = best
    rmse = float(math.sqrt(sse / gx.shape[0]))
    sst = float(np.sum((target - float(np.mean(target))) ** 2))
    r2 = (1.0 - sse / sst) if sst > 1e-15 else (1.0 if sse < 1e-20 else 0.0)
    return {
        "A": 1.0,
        "Q": float(best_Q),
        "R": float(best_R),
        "S0": float(best_S0),
        "rmse": rmse,
        "r2": float(r2),
        "fitted_phi": fitted.tolist(),
        "schedule": schedule,
        "warmup_frac": float(warmup_frac),
        "decay_frac": float(decay_frac),
        "min_lr_ratio": min_lr_ratio,
    }


def _extract_positive_scalar(run: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in run and run[key] is not None:
            val = run[key]
            if isinstance(val, (list, tuple, np.ndarray)):
                arr = np.asarray(val, dtype=np.float64)
                if arr.size == 0:
                    raise ValueError(f"{key} cannot be empty")
                scalar = float(arr.reshape(-1)[-1])
            else:
                if isinstance(val, bool):
                    raise ValueError(f"{key} must be numeric, not bool")
                scalar = float(val)
            if not math.isfinite(scalar) or scalar <= 0.0:
                raise ValueError(f"{key} must be finite and positive")
            return scalar
    return None


def _parse_runs(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(runs, (str, bytes, dict)) or len(runs) < 2:
        raise ValueError("At least 2 runs are required for universal collapse")
    parsed: list[dict[str, Any]] = []
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            raise ValueError(f"Run {idx} must be a dict")
        if "steps" in run and run["steps"] is not None:
            steps_raw = run["steps"]
        elif "tokens" in run and isinstance(run["tokens"], (list, tuple, np.ndarray)):
            steps_raw = run["tokens"]
        else:
            raise ValueError(f"Run {idx} requires 'steps' (or a sequence under 'tokens')")
        if "losses" not in run or run["losses"] is None:
            raise ValueError(f"Run {idx} requires 'losses'")
        steps = np.asarray(steps_raw, dtype=np.float64)
        losses = np.asarray(run["losses"], dtype=np.float64)
        if steps.ndim != 1 or losses.ndim != 1 or steps.shape[0] != losses.shape[0]:
            raise ValueError(f"Run {idx} steps and losses must be 1D sequences of equal length")
        if steps.shape[0] < 3:
            raise ValueError(f"Run {idx} must contain at least 3 points")
        if not np.all(np.isfinite(steps)) or np.any(steps <= 0.0):
            raise ValueError(f"Run {idx} steps must be finite and positive")
        if not np.all(np.isfinite(losses)) or np.any(losses <= 0.0):
            raise ValueError(f"Run {idx} losses must be finite and positive")
        order = np.argsort(steps)
        steps = steps[order]
        losses = losses[order]
        if np.any(np.diff(steps) <= 0.0):
            raise ValueError(f"Run {idx} steps must be strictly increasing")

        run = dict(run)
        for key in (
            "params",
            "N",
            "n",
            "n_params",
            "active_params",
            "tokens",
            "D",
            "d",
            "n_tokens",
            "compute",
            "C",
            "c",
            "flops",
            "tpp",
        ):
            if isinstance(run.get(key), (list, tuple, np.ndarray)):
                values = np.asarray(run[key], dtype=np.float64)
                if values.shape != steps.shape:
                    raise ValueError(f"Run {idx} {key} must have one value per checkpoint")
                run[key] = values[order]
        n_params = _extract_positive_scalar(run, ("params", "N", "n", "n_params", "active_params"))
        d_tokens = _extract_positive_scalar(run, ("tokens", "D", "d", "n_tokens"))
        compute = _extract_positive_scalar(run, ("compute", "C", "c", "flops"))
        if compute is None and n_params is not None and d_tokens is not None:
            compute = 6.0 * n_params * d_tokens
        tpp = _extract_positive_scalar(run, ("tpp",))
        if tpp is None and n_params is not None and d_tokens is not None:
            tpp = d_tokens / n_params

        parsed.append(
            {
                "raw": run,
                "steps": steps,
                "losses": losses,
                "T": float(steps[-1]),
                "L_T": float(losses[-1]),
                "params": n_params,
                "tokens": d_tokens,
                "compute": compute,
                "tpp": tpp,
            }
        )
    return parsed


def _build_scale_regime_guard(
    parsed: list[dict[str, Any]],
    *,
    schedule: str,
    warmup_frac: float,
    decay_frac: float,
    min_lr_ratio: float,
    common_support: bool,
) -> dict[str, Any]:
    warnings: list[str] = []
    extrapolation_valid = True

    params_vals = [r["params"] for r in parsed if r["params"] is not None]
    tpp_vals = [r["tpp"] for r in parsed if r["tpp"] is not None]
    min_params = float(min(params_vals)) if len(params_vals) == len(parsed) and params_vals else None
    min_tpp = float(min(tpp_vals)) if len(tpp_vals) == len(parsed) and tpp_vals else None

    if len(params_vals) < len(parsed):
        warnings.append(
            "Parameter count (params/N) omitted on one or more runs; cannot verify >=10M parameter scale regime."
        )
        extrapolation_valid = False
    elif min_params is not None and min_params < MIN_PARAMS_THRESHOLD:
        warnings.append(
            f"Micro-scale regime detected (min params={min_params:.0f} < {MIN_PARAMS_THRESHOLD}, e.g. T0): "
            "extrapolation from micro-scale runs is not valid for large-scale predictions."
        )
        extrapolation_valid = False

    if len(tpp_vals) < len(parsed):
        warnings.append("Tokens-per-parameter (tpp) omitted on one or more runs; cannot verify >=10 TPP regime.")
        extrapolation_valid = False
    elif min_tpp is not None and min_tpp < MIN_TPP_THRESHOLD:
        warnings.append(
            f"Under-trained regime (min TPP={min_tpp:.2f} < {MIN_TPP_THRESHOLD}): "
            "collapse exponents may reflect transient under-training."
        )
        extrapolation_valid = False

    if not common_support:
        warnings.append("The fitted grid extends outside common checkpoint support.")
        extrapolation_valid = False
    if any(
        r["params"] is not None
        and r["tokens"] is not None
        and not math.isclose(r["tpp"], r["tokens"] / r["params"], rel_tol=1e-6)
        for r in parsed
    ):
        warnings.append("Reported TPP differs from terminal tokens divided by parameter count.")
        extrapolation_valid = False
    if tpp_vals and not all(math.isclose(v, tpp_vals[0], rel_tol=1e-6) for v in tpp_vals):
        warnings.append("Runs do not share a fixed TPP.")
        extrapolation_valid = False
    if (schedule.startswith("wsd") and decay_frac == 0) or min_lr_ratio == 1:
        warnings.append("The learning-rate schedule has no effective decay.")
        extrapolation_valid = False
    schedule_params = {"warmup_frac": warmup_frac, "decay_frac": decay_frac, "min_lr_ratio": min_lr_ratio}
    for key, expected in schedule_params.items():
        if any(r["raw"].get(key) is not None and not math.isclose(float(r["raw"][key]), expected) for r in parsed):
            warnings.append(f"Run {key} differs from the fitted schedule.")
            extrapolation_valid = False

    run_schedules = {str(r["raw"].get("schedule")).lower() for r in parsed if r["raw"].get("schedule") is not None}
    if schedule == "constant" or "constant" in run_schedules:
        warnings.append(
            "Constant learning-rate schedule lacks an explicit decay phase; "
            "universal scaling collapse and terminal extrapolation are invalid under constant LR."
        )
        extrapolation_valid = False
    if len(run_schedules) > 1 or (len(run_schedules) == 1 and next(iter(run_schedules)) != str(schedule).lower()):
        warnings.append(
            f"Mixed or mismatched run schedules ({sorted(run_schedules)}) vs fit schedule {schedule!r}; "
            "extrapolation is invalid."
        )
        extrapolation_valid = False

    return {
        "min_params_threshold": MIN_PARAMS_THRESHOLD,
        "min_tpp_threshold": MIN_TPP_THRESHOLD,
        "observed_min_params": float(min(params_vals)) if params_vals else None,
        "observed_min_tpp": float(min(tpp_vals)) if tpp_vals else None,
        "all_runs_have_params": len(params_vals) == len(parsed),
        "all_runs_have_tpp": len(tpp_vals) == len(parsed),
        "observed_run_schedules": sorted(run_schedules),
        "schedule": schedule,
        "extrapolation_valid": extrapolation_valid,
        "warnings": warnings,
    }


def _nelder_mead_2d(
    fn,
    x0: tuple[float, float],
    step_scales: tuple[float, float],
    bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    max_iter: int = 160,
) -> tuple[float, float, float]:
    (lo0, hi0), (lo1, hi1) = bounds

    def clamp(pt: np.ndarray) -> np.ndarray:
        return np.array([min(max(float(pt[0]), lo0), hi0), min(max(float(pt[1]), lo1), hi1)], dtype=np.float64)

    p0 = clamp(np.array(x0, dtype=np.float64))
    s0 = step_scales[0] if p0[0] + step_scales[0] <= hi0 else -step_scales[0]
    s1 = step_scales[1] if p0[1] - step_scales[1] >= lo1 else step_scales[1]
    p1 = clamp(np.array([p0[0] + s0, p0[1]], dtype=np.float64))
    p2 = clamp(np.array([p0[0], p0[1] + (s1 if p0[1] - step_scales[1] < lo1 else -step_scales[1])], dtype=np.float64))
    if abs(p1[0] - p0[0]) < 1e-12:
        p1[0] = clamp(np.array([p0[0] + 0.1 * (hi0 - lo0), p0[1]], dtype=np.float64))[0]
    if abs(p2[1] - p0[1]) < 1e-12:
        p2[1] = clamp(np.array([p0[0], p0[1] + 0.1 * (hi1 - lo1)], dtype=np.float64))[1]

    simplex = [p0, p1, p2]
    vals = [float(fn(p[0], p[1])) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(3), key=vals.__getitem__)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if (
            vals[2] - vals[0] < 1e-13
            and max(
                float(np.linalg.norm(simplex[1] - simplex[0])),
                float(np.linalg.norm(simplex[2] - simplex[0])),
            )
            < 1e-9
        ):
            break

        centroid = 0.5 * (simplex[0] + simplex[1])
        xr = clamp(2.0 * centroid - simplex[2])
        fr = float(fn(xr[0], xr[1]))
        if vals[0] <= fr < vals[1]:
            simplex[2], vals[2] = xr, fr
            continue
        if fr < vals[0]:
            xe = clamp(centroid + 2.0 * (xr - centroid))
            fe = float(fn(xe[0], xe[1]))
            if fe < fr:
                simplex[2], vals[2] = xe, fe
            else:
                simplex[2], vals[2] = xr, fr
            continue
        # Contraction
        if fr < vals[2]:
            xc = clamp(centroid + 0.5 * (xr - centroid))
            fc = float(fn(xc[0], xc[1]))
            if fc <= fr:
                simplex[2], vals[2] = xc, fc
                continue
        else:
            xc = clamp(centroid + 0.5 * (simplex[2] - centroid))
            fc = float(fn(xc[0], xc[1]))
            if fc < vals[2]:
                simplex[2], vals[2] = xc, fc
                continue
        # Shrink
        for idx in (1, 2):
            simplex[idx] = clamp(simplex[0] + 0.5 * (simplex[idx] - simplex[0]))
            vals[idx] = float(fn(simplex[idx][0], simplex[idx][1]))

    order = sorted(range(3), key=vals.__getitem__)
    best_p = simplex[order[0]]
    return float(vals[order[0]]), float(best_p[0]), float(best_p[1])


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def fit_universal_collapse(
    runs: Sequence[dict[str, Any]],
    *,
    x_min: float = 0.1,
    n_grid: int = 100,
    fit_parametric: bool = True,
    schedule: str = "cosine",
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_lr_ratio: float | None = None,
) -> dict[str, Any]:
    """Fit universal curve collapse (T_offset, L_offset) across multi-scale loss trajectories."""
    min_ratio = _validate_schedule_params(schedule, warmup_frac, decay_frac, min_lr_ratio)
    if isinstance(x_min, bool) or not math.isfinite(x_min) or not 0.0 < x_min < 0.95:
        raise ValueError("x_min must lie in (0.0, 0.95)")
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 5:
        raise ValueError("n_grid must be an integer >= 5")

    parsed = _parse_runs(runs)
    n_runs = len(parsed)
    grid_x = np.linspace(float(x_min), 1.0, n_grid, dtype=np.float64)

    min_l_t = min(r["L_T"] for r in parsed)
    max_l_0 = max(float(r["losses"][0]) for r in parsed)
    l_span = max(0.05, max_l_0 - min_l_t)
    l_upper = min_l_t - max(1e-5, 1e-4 * max(1.0, abs(min_l_t)))
    l_lower = min(0.0, min_l_t - 4.0 * l_span) - 0.5 * l_span

    min_T = min(r["T"] for r in parsed)
    max_T = max(r["T"] for r in parsed)
    shared_horizon = (max_T - min_T) <= 1e-9 * max(1.0, max_T)
    collapse_warnings: list[str] = []
    if shared_horizon:
        collapse_warnings.append("shared_horizon_t_offset_fixed_zero")

    t_full_support_upper = min((x_min * r["T"] - float(r["steps"][0])) / (1.0 - x_min) for r in parsed)
    if shared_horizon or t_full_support_upper <= 0.0:
        t_upper = 0.0
        if not shared_horizon:
            collapse_warnings.append("t_offset_clamped_zero_by_first_checkpoint")
    else:
        t_upper = float(t_full_support_upper)

    def evaluate(t_off: float, l_off: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float]:
        if t_off < 0.0 or l_off >= min_l_t - 1e-9:
            return 1e12, np.zeros(n_grid), np.zeros((n_runs, n_grid)), np.zeros((n_runs, n_grid), dtype=bool), 1e9, 0.0

        y_mat = np.empty((n_runs, n_grid), dtype=np.float64)
        valid = np.empty((n_runs, n_grid), dtype=bool)
        for i, r in enumerate(parsed):
            t_vals = grid_x * (r["T"] + t_off) - t_off
            s_arr = r["steps"]
            l_arr = r["losses"]
            tol = 1e-9 * max(1.0, float(r["T"]))
            valid[i] = (t_vals >= s_arr[0] - tol) & (t_vals <= r["T"] + tol)
            interp_l = np.interp(np.clip(t_vals, s_arr[0], r["T"]), s_arr, l_arr)
            denom = r["L_T"] - l_off
            y_mat[i] = (interp_l - l_off) / denom

        counts = valid.sum(axis=0)
        active_cols = counts >= 2
        if int(active_cols.sum()) < max(3, n_grid // 3) or any(
            int((valid[i] & active_cols).sum()) < 2 for i in range(n_runs)
        ):
            return 1e12, np.zeros(n_grid), y_mat, valid, 1e9, 0.0

        mean_phi = np.empty(n_grid, dtype=np.float64)
        for j in range(n_grid):
            if counts[j] >= 1:
                mean_phi[j] = float(np.mean(y_mat[valid[:, j], j]))
            else:
                mean_phi[j] = float("nan")
        if np.any(~np.isfinite(mean_phi)):
            finite_mask = np.isfinite(mean_phi)
            mean_phi = np.interp(grid_x, grid_x[finite_mask], mean_phi[finite_mask])

        active_mask = valid & active_cols[None, :]
        diffs = (y_mat - mean_phi[None, :])[active_mask]
        active_vals = y_mat[active_mask]
        sse = float(np.sum(diffs**2))
        sst = float(np.sum((active_vals - float(np.mean(active_vals))) ** 2))
        n_active = int(active_mask.sum())
        rmse = float(math.sqrt(sse / max(1, n_active)))
        if sst > 1e-15:
            r2 = 1.0 - sse / sst
            obj = sse / sst
        else:
            r2 = 1.0 if sse < 1e-20 else 0.0
            obj = sse
        return obj, mean_phi, y_mat, valid, rmse, r2

    l_grid = np.unique(
        np.concatenate(
            [
                np.linspace(max(0.0, l_lower), l_upper, 17),
                np.linspace(l_lower, l_upper, 13),
            ]
        )
    )

    if t_upper <= 0.0:
        l_coarse = [(evaluate(0.0, float(l_cand))[0], float(l_cand)) for l_cand in l_grid]
        best_l_idx = min(range(len(l_grid)), key=lambda idx: l_coarse[idx][0])
        lo = float(l_grid[max(0, best_l_idx - 1)])
        hi = float(l_grid[min(len(l_grid) - 1, best_l_idx + 1)])
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        left = hi - ratio * (hi - lo)
        right = lo + ratio * (hi - lo)
        fl = evaluate(0.0, left)[0]
        fr = evaluate(0.0, right)[0]
        for _ in range(60):
            if fl < fr:
                hi, right, fr = right, left, fl
                left = hi - ratio * (hi - lo)
                fl = evaluate(0.0, left)[0]
            else:
                lo, left, fl = left, right, fr
                right = lo + ratio * (hi - lo)
                fr = evaluate(0.0, right)[0]
        best_t = 0.0
        best_l = 0.5 * (lo + hi)
    else:
        t_grid = np.unique(
            np.clip(
                np.concatenate(
                    [
                        np.array([0.0]),
                        np.linspace(0.0, t_upper, 13),
                        np.geomspace(min(t_upper, max(1e-6, 1e-3 * min_T)), t_upper, 12),
                    ]
                ),
                0.0,
                t_upper,
            )
        )

        coarse: list[tuple[float, float, float]] = []
        for t_cand in t_grid:
            for l_cand in l_grid:
                obj, *_ = evaluate(float(t_cand), float(l_cand))
                coarse.append((obj, float(t_cand), float(l_cand)))
        coarse.sort(key=lambda item: item[0])

        # Always include best candidate at T_offset=0 as a seed too
        zero_t_best = min((item for item in coarse if item[1] == 0.0), key=lambda item: item[0])
        seeds = coarse[:3] + [zero_t_best]

        best_opt: tuple[float, float, float] | None = None
        step_t = max(1e-4, 0.1 * t_upper)
        step_l = max(1e-4, 0.1 * (l_upper - l_lower))
        for _, t_seed, l_seed in seeds:
            val, t_res, l_res = _nelder_mead_2d(
                lambda t_v, l_v: evaluate(t_v, l_v)[0],
                (t_seed, l_seed),
                (step_t, step_l),
                ((0.0, t_upper), (l_lower, l_upper)),
            )
            if best_opt is None or val < best_opt[0]:
                best_opt = (val, t_res, l_res)

        assert best_opt is not None
        _, best_t, best_l = best_opt
    objective, mean_phi, y_mat, valid, collapse_rmse, collapse_r2 = evaluate(best_t, best_l)
    if objective >= 1e12:
        raise ValueError("Insufficient shared checkpoint support for trajectory collapse")
    per_run_rmse = [
        float(math.sqrt(float(np.mean((y_mat[i, valid[i]] - mean_phi[valid[i]]) ** 2)))) for i in range(n_runs)
    ]

    parametric_phi = (
        fit_closed_form_phi(
            grid_x,
            mean_phi,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        )
        if fit_parametric
        else None
    )

    return {
        "T_offset": float(best_t),
        "L_offset": float(best_l),
        "grid_x": grid_x.tolist(),
        "mean_phi": mean_phi.tolist(),
        "collapse_rmse": float(collapse_rmse),
        "collapse_r2": float(collapse_r2),
        "per_run_rmse": per_run_rmse,
        "normalized_curves": [row.tolist() for row in y_mat],
        "valid_support_fraction": float(valid.mean()),
        "valid_mask": valid.tolist(),
        "parametric_phi": parametric_phi,
        "scale_regime_guard": _build_scale_regime_guard(
            parsed,
            schedule=schedule,
            warmup_frac=warmup_frac,
            decay_frac=decay_frac,
            min_lr_ratio=min_ratio,
            common_support=bool(valid.all()),
        ),
        "warnings": collapse_warnings,
        "schedule": schedule,
        "x_min": float(x_min),
        "n_grid": int(n_grid),
    }


def _resolve_scale_values(parsed: list[dict[str, Any]], scale_key: str) -> np.ndarray:
    alias_map = {
        "compute": ("compute", "C", "c", "flops"),
        "params": ("params", "N", "n", "n_params", "active_params"),
        "tokens": ("tokens", "D", "d", "n_tokens"),
    }
    vals: list[float] = []
    for idx, entry in enumerate(parsed):
        if scale_key in ("compute", "params", "tokens") and entry.get(scale_key) is not None:
            v = float(entry[scale_key])
        else:
            keys = alias_map.get(scale_key, (scale_key,))
            extracted = _extract_positive_scalar(entry["raw"], keys)
            if extracted is None:
                raise ValueError(f"Run {idx} is missing scale_key {scale_key!r}")
            v = extracted
        vals.append(v)
    arr = np.asarray(vals, dtype=np.float64)
    if np.ptp(np.log(arr)) <= 0.0:
        raise ValueError(f"At least two distinct {scale_key!r} values are required to identify beta")
    return arr


def fit_universal_scaling_law(
    runs: Sequence[dict[str, Any]],
    *,
    scale_key: str = "compute",
    beta_bounds: tuple[float, float] = (0.01, 1.5),
    n_beta_grid: int = 120,
    **collapse_kwargs: Any,
) -> dict[str, Any]:
    """Fit full-trajectory Universal Scaling Law L(s, x) = L_star + alpha * s^(-beta) * Phi(x)."""
    if len(beta_bounds) != 2 or any(isinstance(b, bool) or not math.isfinite(b) or b <= 0.0 for b in beta_bounds):
        raise ValueError("beta_bounds must be a pair of finite positive floats")
    beta_lo, beta_hi = float(beta_bounds[0]), float(beta_bounds[1])
    if beta_lo >= beta_hi:
        raise ValueError("beta_bounds requires low < high")
    if isinstance(n_beta_grid, bool) or not isinstance(n_beta_grid, int) or n_beta_grid < 5:
        raise ValueError("n_beta_grid must be an integer >= 5")

    parsed = _parse_runs(runs)
    scales = _resolve_scale_values(parsed, scale_key)
    collapse = fit_universal_collapse(runs, **collapse_kwargs)

    grid_x = np.asarray(collapse["grid_x"], dtype=np.float64)
    mean_phi = np.asarray(collapse["mean_phi"], dtype=np.float64)
    t_off = float(collapse["T_offset"])
    l_off = float(collapse["L_offset"])

    n_runs = len(parsed)
    n_grid = grid_x.shape[0]
    loss_mat = np.empty((n_runs, n_grid), dtype=np.float64)
    valid = np.empty((n_runs, n_grid), dtype=bool)
    projected_amplitudes: list[float] = []
    projected_endpoints: list[float] = []

    for i, r in enumerate(parsed):
        t_vals = grid_x * (r["T"] + t_off) - t_off
        s_arr = r["steps"]
        l_arr = r["losses"]
        tol = 1e-9 * max(1.0, float(r["T"]))
        valid[i] = (t_vals >= s_arr[0] - tol) & (t_vals <= r["T"] + tol)
        interp_l = np.interp(np.clip(t_vals, s_arr[0], r["T"]), s_arr, l_arr)
        loss_mat[i] = interp_l

        m_i = valid[i]
        phi_i = mean_phi[m_i]
        x_i = grid_x[m_i]
        y_tilde = interp_l[m_i] - l_off
        denom = _trapezoid(phi_i**2, x_i)
        q_i = _trapezoid(phi_i * y_tilde, x_i) / max(denom, 1e-15)
        projected_amplitudes.append(float(q_i))
        projected_endpoints.append(float(l_off + q_i))

    log_scales = np.log(scales)
    log_s_ref = float(np.mean(log_scales))
    s_ref = math.exp(log_s_ref)
    rel_log_s = log_scales - log_s_ref

    y_all = loss_mat[valid]
    y_min = float(np.min(y_all))
    l_star_upper = max(0.0, y_min - 1e-6 - 1e-12) if y_min > 1e-6 else 0.99 * y_min
    y_mean = float(np.mean(y_all))
    y_centered = y_all - y_mean
    sst = float(np.sum(y_centered**2))
    run_idx, col_idx = np.where(valid)

    def solve_for_beta(beta_val: float) -> tuple[float, float, float]:
        scale_factor = np.exp(-beta_val * rel_log_s)
        z_all = scale_factor[run_idx] * mean_phi[col_idx]
        z_mean = float(np.mean(z_all))
        z_centered = z_all - z_mean
        var_z = float(np.sum(z_centered**2))
        if var_z <= 1e-30:
            return 1e30, min(max(y_mean, 0.0), l_star_upper), 0.0
        z_sq_sum = max(float(np.sum(z_all**2)), 1e-30)
        cov_zy = float(np.sum(z_centered * y_centered))
        alpha_tilde = cov_zy / var_z
        l_star = y_mean - alpha_tilde * z_mean
        if l_star < 0.0:
            l_star = 0.0
            alpha_tilde = float(np.sum(z_all * y_all)) / z_sq_sum
        elif l_star > l_star_upper:
            l_star = l_star_upper
            alpha_tilde = float(np.sum(z_all * (y_all - l_star))) / z_sq_sum
        if alpha_tilde <= 0.0:
            alpha_tilde = 1e-12
            l_star = min(max(y_mean - alpha_tilde * z_mean, 0.0), l_star_upper)
        residuals = y_all - (l_star + alpha_tilde * z_all)
        sse = float(np.sum(residuals**2))
        return sse, float(l_star), float(alpha_tilde)

    beta_grid = np.linspace(beta_lo, beta_hi, n_beta_grid, dtype=np.float64)
    grid_losses = [solve_for_beta(float(b))[0] for b in beta_grid]
    best_idx = min(range(len(beta_grid)), key=grid_losses.__getitem__)

    lo = float(beta_grid[max(0, best_idx - 1)])
    hi = float(beta_grid[min(len(beta_grid) - 1, best_idx + 1)])
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = hi - ratio * (hi - lo)
    right = lo + ratio * (hi - lo)
    fl = solve_for_beta(left)[0]
    fr = solve_for_beta(right)[0]
    for _ in range(60):
        if fl < fr:
            hi, right, fr = right, left, fl
            left = hi - ratio * (hi - lo)
            fl = solve_for_beta(left)[0]
        else:
            lo, left, fl = left, right, fr
            right = lo + ratio * (hi - lo)
            fr = solve_for_beta(right)[0]

    best_beta = 0.5 * (lo + hi)
    sse, best_l_star, alpha_tilde = solve_for_beta(best_beta)
    best_alpha = alpha_tilde * math.exp(best_beta * log_s_ref)
    fit_rmse = float(math.sqrt(sse / max(1, y_all.shape[0])))
    fit_r2 = (1.0 - sse / sst) if sst > 1e-15 else (1.0 if sse < 1e-20 else 0.0)

    return {
        "L_star": float(best_l_star),
        "alpha": float(best_alpha),
        "beta": float(best_beta),
        "scale_key": scale_key,
        "scale_ref": float(s_ref),
        "T_offset": float(t_off),
        "L_offset": float(l_off),
        "grid_x": grid_x.tolist(),
        "mean_phi": mean_phi.tolist(),
        "projected_endpoints": projected_endpoints,
        "projected_amplitudes": projected_amplitudes,
        "fit_rmse": fit_rmse,
        "fit_r2": float(fit_r2),
        "collapse_rmse": float(collapse["collapse_rmse"]),
        "collapse_r2": float(collapse["collapse_r2"]),
        "parametric_phi": collapse["parametric_phi"],
        "scale_regime_guard": collapse["scale_regime_guard"],
        "valid_support_fraction": collapse["valid_support_fraction"],
        "warnings": list(collapse.get("warnings", [])),
        "schedule": collapse["schedule"],
    }


def predict_early_stop_trajectory(
    law: dict[str, Any],
    target_scale: float,
    *,
    observed_steps: Sequence[float] | None = None,
    observed_losses: Sequence[float] | None = None,
    total_steps: float | None = None,
    anomaly_threshold: float = 0.05,
) -> dict[str, Any]:
    """Predict full trajectory from fitted Universal Scaling Law and optionally detect early anomalies."""
    if isinstance(target_scale, bool) or not math.isfinite(target_scale) or target_scale <= 0.0:
        raise ValueError("target_scale must be finite and positive")
    if isinstance(anomaly_threshold, bool) or not math.isfinite(anomaly_threshold) or anomaly_threshold <= 0.0:
        raise ValueError("anomaly_threshold must be finite and positive")

    l_star = float(law["L_star"])
    alpha = float(law["alpha"])
    beta = float(law["beta"])
    t_off = float(law["T_offset"])
    grid_x = np.asarray(law["grid_x"], dtype=np.float64)
    mean_phi = np.asarray(law["mean_phi"], dtype=np.float64)

    guard = law.get("scale_regime_guard")
    if isinstance(guard, dict):
        extrapolation_valid = bool(guard.get("extrapolation_valid", True))
        warnings = list(guard.get("warnings", []))
    else:
        extrapolation_valid = True
        warnings = []

    amp = alpha * (float(target_scale) ** (-beta))
    param_phi = law.get("parametric_phi")
    if isinstance(param_phi, dict):
        phi_grid = np.asarray(
            closed_form_phi(
                grid_x,
                A=float(param_phi["A"]),
                Q=float(param_phi["Q"]),
                R=float(param_phi["R"]),
                S0=float(param_phi["S0"]),
                schedule=str(param_phi.get("schedule", law.get("schedule", "cosine"))),
                warmup_frac=float(param_phi.get("warmup_frac", 0.05)),
                decay_frac=float(param_phi.get("decay_frac", 0.2)),
                min_lr_ratio=param_phi.get("min_lr_ratio"),
            ),
            dtype=np.float64,
        )
        phi_terminal = 1.0
    else:
        phi_grid = mean_phi
        phi_terminal = float(mean_phi[-1])

    predicted_losses = l_star + amp * phi_grid
    predicted_terminal = float(l_star + amp * phi_terminal)

    result: dict[str, Any] = {
        "target_scale": float(target_scale),
        "scale_key": law.get("scale_key", "compute"),
        "steps_norm": grid_x.tolist(),
        "predicted_losses": predicted_losses.tolist(),
        "predicted_terminal_loss": predicted_terminal,
        "extrapolation_valid": extrapolation_valid,
        "warnings": warnings,
    }

    obs_flags = (observed_steps is not None, observed_losses is not None, total_steps is not None)
    if any(obs_flags):
        if not all(obs_flags):
            raise ValueError("Provide observed_steps, observed_losses, and total_steps together")
        assert observed_steps is not None and observed_losses is not None and total_steps is not None
        if isinstance(total_steps, bool) or not math.isfinite(total_steps) or total_steps <= 0.0:
            raise ValueError("total_steps must be finite and positive")
        obs_s = np.asarray(observed_steps, dtype=np.float64)
        obs_l = np.asarray(observed_losses, dtype=np.float64)
        if obs_s.ndim != 1 or obs_l.ndim != 1 or obs_s.shape[0] != obs_l.shape[0] or obs_s.shape[0] == 0:
            raise ValueError("observed_steps and observed_losses must be nonempty 1D sequences of equal length")
        if not np.all(np.isfinite(obs_s)) or np.any(obs_s <= 0.0) or np.any(obs_s > float(total_steps)):
            raise ValueError("observed_steps must be finite and lie in (0, total_steps]")
        if not np.all(np.isfinite(obs_l)):
            raise ValueError("observed_losses must be finite")

        x_obs = (obs_s + t_off) / (float(total_steps) + t_off)
        prefix_fraction = float(np.max(obs_s) / float(total_steps))

        if isinstance(param_phi, dict):
            phi_obs = np.asarray(
                closed_form_phi(
                    np.clip(x_obs, 0.0, 1.0),
                    A=float(param_phi["A"]),
                    Q=float(param_phi["Q"]),
                    R=float(param_phi["R"]),
                    S0=float(param_phi["S0"]),
                    schedule=str(param_phi.get("schedule", law.get("schedule", "cosine"))),
                    warmup_frac=float(param_phi.get("warmup_frac", 0.05)),
                    decay_frac=float(param_phi.get("decay_frac", 0.2)),
                    min_lr_ratio=param_phi.get("min_lr_ratio"),
                ),
                dtype=np.float64,
            )
            obs_l_fit = obs_l
            has_fit_support = True
        else:
            in_support = (x_obs >= float(grid_x[0]) - 1e-12) & (x_obs <= 1.0 + 1e-12)
            has_fit_support = bool(np.any(in_support))
            if has_fit_support:
                phi_obs = np.interp(x_obs[in_support], grid_x, mean_phi)
                obs_l_fit = obs_l[in_support]
            else:
                warnings.append(
                    "All observed steps precede collapse support [x_min, 1.0] and parametric_phi is unavailable; "
                    "falling back to unanchored law prediction."
                )
                phi_obs = np.empty(0, dtype=np.float64)
                obs_l_fit = np.empty(0, dtype=np.float64)

        if has_fit_support:
            pred_obs = l_star + amp * phi_obs
            prefix_rmse = float(math.sqrt(float(np.mean((obs_l_fit - pred_obs) ** 2))))
            phi_sq_sum = float(np.sum(phi_obs**2))
            hat_delta = max(float(np.sum(phi_obs * (obs_l_fit - l_star))) / max(phi_sq_sum, 1e-15), 1e-9)
            anchored_terminal = float(l_star + hat_delta * phi_terminal)
            anchored_losses = l_star + hat_delta * phi_grid
            term_rel_dev = abs(anchored_terminal - predicted_terminal) / max(abs(predicted_terminal), 1e-12)
            prefix_rel_rmse = prefix_rmse / max(float(np.mean(np.abs(pred_obs))), 1e-12)
            relative_deviation = float(max(term_rel_dev, prefix_rel_rmse))
        else:
            prefix_rmse = 0.0
            anchored_terminal = predicted_terminal
            anchored_losses = predicted_losses
            term_rel_dev = 0.0
            relative_deviation = 0.0

        result.update(
            {
                "anchored_terminal_loss": anchored_terminal,
                "anchored_losses": anchored_losses.tolist(),
                "prefix_fraction": prefix_fraction,
                "prefix_rmse": prefix_rmse,
                "terminal_relative_deviation": float(term_rel_dev),
                "relative_deviation": relative_deviation,
                "anomaly_threshold": float(anomaly_threshold),
                "anomaly_detected": bool(relative_deviation > anomaly_threshold),
            }
        )
    return result


def logit_accuracy(
    acc: float | Sequence[float] | np.ndarray,
    random_chance_floor: float = 0.0,
    *,
    clamp_eps: float = 1e-3,
) -> float | np.ndarray:
    """Compute chance-floor-adjusted logit(p) = log(p / (1 - p))."""
    if (
        isinstance(random_chance_floor, bool)
        or not math.isfinite(random_chance_floor)
        or not 0.0 <= random_chance_floor < 1.0
    ):
        raise ValueError("random_chance_floor must lie in [0.0, 1.0)")
    if isinstance(clamp_eps, bool) or not math.isfinite(clamp_eps) or not 0.0 < clamp_eps < 0.5:
        raise ValueError("clamp_eps must lie in (0.0, 0.5)")
    is_scalar = np.ndim(acc) == 0
    arr = np.asarray(acc, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("acc must be finite")
    if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
        raise ValueError("acc must lie in [0.0, 1.0]")
    arr = np.clip(arr, 0.0, 1.0)
    p = (arr - float(random_chance_floor)) / (1.0 - float(random_chance_floor))
    p = np.clip(p, clamp_eps, 1.0 - clamp_eps)
    out = np.log(p / (1.0 - p))
    if is_scalar:
        return float(out.item())
    return out


def inverse_logit_accuracy(
    logit_val: float | Sequence[float] | np.ndarray,
    random_chance_floor: float = 0.0,
) -> float | np.ndarray:
    """Invert chance-floor-adjusted logit(p) back to raw accuracy."""
    if (
        isinstance(random_chance_floor, bool)
        or not math.isfinite(random_chance_floor)
        or not 0.0 <= random_chance_floor < 1.0
    ):
        raise ValueError("random_chance_floor must lie in [0.0, 1.0)")
    is_scalar = np.ndim(logit_val) == 0
    arr = np.asarray(logit_val, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("logit_val must be finite")
    clipped = np.clip(arr, -60.0, 60.0)
    p = 1.0 / (1.0 + np.exp(-clipped))
    acc = float(random_chance_floor) + (1.0 - float(random_chance_floor)) * p
    if is_scalar:
        return float(acc.item())
    return acc


def log_perplexity(ppl: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
    """Compute natural log of perplexity (= cross-entropy in nats)."""
    is_scalar = np.ndim(ppl) == 0
    arr = np.asarray(ppl, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("perplexity must be finite and positive")
    out = np.log(arr)
    if is_scalar:
        return float(out.item())
    return out


def transform_downstream_trajectory(
    steps: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    *,
    metric: str = "acc",
    random_chance_floor: float = 0.0,
    offset: float = 0.0,
) -> dict[str, Any]:
    """Transform downstream accuracy or perplexity checkpoints into scaling-law coordinates."""
    s_arr = np.asarray(steps, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    if s_arr.ndim != 1 or v_arr.ndim != 1 or s_arr.shape[0] != v_arr.shape[0] or s_arr.shape[0] == 0:
        raise ValueError("steps and values must be nonempty 1D sequences of equal length")
    if not np.all(np.isfinite(s_arr)) or np.any(s_arr <= 0.0):
        raise ValueError("steps must be finite and positive")
    if not np.all(np.isfinite(v_arr)):
        raise ValueError("values must be finite")
    if isinstance(offset, bool) or not math.isfinite(offset):
        raise ValueError("offset must be finite")

    off = float(offset)
    kind = metric.lower()
    if kind in ("acc", "accuracy", "acc_norm", "em"):
        transformed = np.asarray(logit_accuracy(v_arr, random_chance_floor=random_chance_floor), dtype=np.float64)
        neg = -transformed
        loss_proxy = np.logaddexp(0.0, neg + off)
    elif kind in ("ppl", "perplexity"):
        transformed = np.asarray(log_perplexity(v_arr), dtype=np.float64)
        loss_proxy = np.maximum(transformed + off, 1e-12)
    else:
        raise ValueError(f"Unsupported downstream metric {metric!r}; expected 'acc' or 'ppl'")

    return {
        "steps": s_arr.tolist(),
        "metric": metric,
        "random_chance_floor": float(random_chance_floor),
        "offset": off,
        "shift": off,
        "transformed": transformed.tolist(),
        "losses": loss_proxy.tolist(),
    }


def make_synthetic_scaling_family(
    *,
    schedule: str = "cosine",
    params_list: Sequence[float] = (20_000_000.0, 60_000_000.0, 180_000_000.0, 540_000_000.0),
    tpp: float = 20.0,
    tokens_per_step: float = 524_288.0,
    n_checkpoints: int = 41,
    L_star: float = 1.75,
    alpha: float = 15.0,
    beta: float = 0.08,
    scale_key: str = "compute",
    T_offset: float | None = None,
    T_offset_frac: float = 0.04,
    A: float = 1.0,
    Q: float = 0.5,
    R: float = 0.2,
    S0: float = 0.05,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_lr_ratio: float | None = None,
    noise_std: float = 0.0,
    include_constant_lr_variance: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic generator producing fixed-TPP multi-scale runs obeying Universal Scaling Law."""
    _validate_schedule_params(schedule, warmup_frac, decay_frac, min_lr_ratio)
    if len(params_list) < 2:
        raise ValueError("params_list must contain at least 2 scales")
    if any(isinstance(n, bool) or not math.isfinite(n) or n <= 0.0 for n in params_list):
        raise ValueError("params_list entries must be finite and positive")
    if isinstance(tpp, bool) or not math.isfinite(tpp) or tpp <= 0.0:
        raise ValueError("tpp must be finite and positive")
    if isinstance(tokens_per_step, bool) or not math.isfinite(tokens_per_step) or tokens_per_step <= 0.0:
        raise ValueError("tokens_per_step must be finite and positive")
    if isinstance(n_checkpoints, bool) or not isinstance(n_checkpoints, int) or n_checkpoints < 3:
        raise ValueError("n_checkpoints must be an integer >= 3")
    if isinstance(noise_std, bool) or not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be finite and nonnegative")

    min_tokens = min(float(n) * float(tpp) for n in params_list)
    min_steps = min_tokens / float(tokens_per_step)
    t_off = float(T_offset_frac) * min_steps if T_offset is None else float(T_offset)
    if not math.isfinite(t_off) or t_off < 0.0:
        raise ValueError("T_offset must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    n_scales = len(params_list)
    runs: list[dict[str, Any]] = []
    for idx, n_params in enumerate(params_list):
        n_val = float(n_params)
        d_val = n_val * float(tpp)
        c_val = 6.0 * n_val * d_val
        total_steps = d_val / float(tokens_per_step)
        steps = np.linspace(0.05 * total_steps, total_steps, n_checkpoints, dtype=np.float64)
        x_vals = (steps + t_off) / (total_steps + t_off)
        phi_vals = np.asarray(
            closed_form_phi(
                x_vals,
                A=A,
                Q=Q,
                R=R,
                S0=S0,
                schedule=schedule,
                warmup_frac=warmup_frac,
                decay_frac=decay_frac,
                min_lr_ratio=min_lr_ratio,
            ),
            dtype=np.float64,
        )
        scale_val = {"compute": c_val, "params": n_val, "tokens": d_val}.get(scale_key, c_val)
        amp = float(alpha) * (scale_val ** (-float(beta)))
        if schedule == "constant" and include_constant_lr_variance:
            rel = idx / max(1, n_scales - 1)
            plateau_mix = (1.0 - rel) * 0.75
            effective_phi = (1.0 - plateau_mix) * phi_vals + plateau_mix * (1.0 + 0.15 * np.sin(2.5 * math.pi * x_vals))
            lr_noise = amp * (0.08 + 0.14 * (1.0 - rel)) * np.cos(4.0 * math.pi * x_vals + idx)
            losses = np.maximum(
                1e-4,
                float(L_star) + amp * effective_phi + lr_noise + rng.normal(0.0, 0.03 * amp, size=x_vals.shape),
            )
        else:
            losses = float(L_star) + amp * phi_vals
        if noise_std > 0.0:
            losses = np.maximum(1e-4, losses + rng.normal(0.0, noise_std, size=losses.shape))
        runs.append(
            {
                "params": n_val,
                "tokens": d_val,
                "compute": c_val,
                "tpp": float(tpp),
                "schedule": schedule,
                "steps": steps.tolist(),
                "losses": losses.tolist(),
                "warmup_frac": warmup_frac,
                "decay_frac": decay_frac,
                "min_lr_ratio": min_lr_ratio,
                "synthetic_reference": True,
                "truth": {
                    "L_star": float(L_star),
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "T_offset": float(t_off),
                    "A": float(A),
                    "Q": float(Q),
                    "R": float(R),
                    "S0": float(S0),
                    "schedule": schedule,
                },
            }
        )
    return runs


def compute_multi_stage_effective_steps(
    stage_steps: Sequence[float],
    stage_lrs: Sequence[float],
    *,
    distance_scale: float = 1.0,
    noise_scale: float = 1.0,
    base_lr: float | None = None,
) -> dict[str, Any]:
    """Compute effective steps and stage efficiencies for multi-stage LR schedules (kexue.fm/11879).

    Under the excess-loss bound ``B_k = (d + n * sum_{j<=k} eta_j^2 dT_j) / (sum_{j<=k} eta_j dT_j)``,
    equating ``B_k`` to the optimal single-stage bound ``2 * sqrt(d * n / T_eff)`` yields
    ``T_eff_k = 4 * d * n * S_k^2 / (d + n * V_k)^2 <= T_k``.
    When ``base_lr`` is supplied, ``d`` is calibrated so ``base_lr`` is optimal for ``stage_steps[0]``.
    """
    steps_arr = np.asarray(stage_steps, dtype=np.float64)
    lrs_arr = np.asarray(stage_lrs, dtype=np.float64)
    if steps_arr.ndim != 1 or lrs_arr.ndim != 1 or steps_arr.size == 0 or steps_arr.size != lrs_arr.size:
        raise ValueError("stage_steps and stage_lrs must be nonempty 1D sequences of equal length")
    if not np.all(np.isfinite(steps_arr)) or np.any(steps_arr <= 0.0):
        raise ValueError("stage_steps must be finite and positive")
    if not np.all(np.isfinite(lrs_arr)) or np.any(lrs_arr <= 0.0):
        raise ValueError("stage_lrs must be finite and positive")
    if isinstance(noise_scale, bool) or not math.isfinite(noise_scale) or noise_scale <= 0.0:
        raise ValueError("noise_scale must be finite and positive")
    if isinstance(distance_scale, bool) or not math.isfinite(distance_scale) or distance_scale <= 0.0:
        raise ValueError("distance_scale must be finite and positive")
    if base_lr is not None and (isinstance(base_lr, bool) or not math.isfinite(base_lr) or base_lr <= 0.0):
        raise ValueError("base_lr must be finite and positive when provided")

    n_val = float(noise_scale)
    d_val = (float(base_lr) ** 2) * float(steps_arr[0]) * n_val if base_lr is not None else float(distance_scale)

    cum_steps = np.cumsum(steps_arr)
    s_cum = np.cumsum(lrs_arr * steps_arr)
    v_cum = np.cumsum((lrs_arr**2) * steps_arr)
    denom = d_val + n_val * v_cum
    t_eff = (4.0 * d_val * n_val * (s_cum**2)) / (denom**2)
    t_eff = np.minimum(t_eff, cum_steps)
    efficiencies = t_eff / cum_steps
    regrets = np.sqrt(cum_steps / np.maximum(t_eff, 1e-30)) - 1.0
    bounds = denom / s_cum

    return {
        "stage_steps": steps_arr.tolist(),
        "stage_lrs": lrs_arr.tolist(),
        "cumulative_steps": cum_steps.tolist(),
        "effective_steps": t_eff.tolist(),
        "step_efficiencies": efficiencies.tolist(),
        "relative_regrets": regrets.tolist(),
        "excess_bounds": bounds.tolist(),
        "min_efficiency": float(np.min(efficiencies)),
        "max_regret": float(np.max(regrets)),
        "final_effective_steps": float(t_eff[-1]),
        "distance_scale": float(d_val),
        "noise_scale": n_val,
    }


def plan_multi_stage_lrs(
    stage_steps: Sequence[float],
    *,
    strategy: str = "minimax",
    base_lr: float = 1.0,
    distance_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> dict[str, Any]:
    """Plan greedy or minimax multi-stage learning rates maximizing stage efficiency (kexue.fm/11879).

    - ``greedy``: chooses each stage LR ``eta_k`` sequentially to maximize ``T_eff_k`` given prior stages.
    - ``minimax``: jointly optimizes ``(eta_1, ..., eta_K)`` to maximize ``min_k (T_eff_k / T_k)``.
    """
    if strategy not in ("greedy", "minimax"):
        raise ValueError("strategy must be 'greedy' or 'minimax'")
    steps_arr = np.asarray(stage_steps, dtype=np.float64)
    if steps_arr.ndim != 1 or steps_arr.size == 0:
        raise ValueError("stage_steps must be a nonempty 1D sequence")
    if not np.all(np.isfinite(steps_arr)) or np.any(steps_arr <= 0.0):
        raise ValueError("stage_steps must be finite and positive")
    if isinstance(noise_scale, bool) or not math.isfinite(noise_scale) or noise_scale <= 0.0:
        raise ValueError("noise_scale must be finite and positive")
    if isinstance(distance_scale, bool) or not math.isfinite(distance_scale) or distance_scale <= 0.0:
        raise ValueError("distance_scale must be finite and positive")
    if base_lr is not None and (isinstance(base_lr, bool) or not math.isfinite(base_lr) or base_lr <= 0.0):
        raise ValueError("base_lr must be finite and positive when provided")

    n_val = float(noise_scale)
    d_val = (float(base_lr) ** 2) * float(steps_arr[0]) * n_val if base_lr is not None else float(distance_scale)

    k_stages = int(steps_arr.size)
    greedy_lrs = np.empty(k_stages, dtype=np.float64)
    s_prev = 0.0
    v_prev = 0.0
    for idx in range(k_stages):
        dt = float(steps_arr[idx])
        disc = (n_val * s_prev) ** 2 + n_val * dt * (d_val + n_val * v_prev)
        eta = (-n_val * s_prev + math.sqrt(disc)) / (n_val * dt)
        greedy_lrs[idx] = eta
        s_prev += eta * dt
        v_prev += (eta**2) * dt

    if strategy == "greedy" or k_stages == 1:
        summary = compute_multi_stage_effective_steps(steps_arr, greedy_lrs, distance_scale=d_val, noise_scale=n_val)
        return {"strategy": strategy, **summary}

    cum_steps = np.cumsum(steps_arr)

    def min_eff(log_lrs: np.ndarray) -> float:
        lrs = np.exp(np.clip(log_lrs, -30.0, 20.0))
        s_c = np.cumsum(lrs * steps_arr)
        v_c = np.cumsum((lrs**2) * steps_arr)
        t_eff = (4.0 * d_val * n_val * (s_c**2)) / ((d_val + n_val * v_c) ** 2)
        return float(np.min(t_eff / cum_steps))

    opt_at_cum = np.sqrt(d_val / (n_val * cum_steps))
    opt_at_final = np.full(k_stages, float(opt_at_cum[-1]), dtype=np.float64)
    geom_mid = np.sqrt(greedy_lrs * opt_at_cum)
    seeds = [
        np.log(greedy_lrs),
        np.log(opt_at_cum),
        np.log(geom_mid),
        np.log(0.5 * (greedy_lrs + opt_at_final)),
    ]

    best_x = seeds[0].copy()
    best_val = min_eff(best_x)
    for seed_x in seeds:
        x = seed_x.copy()
        val = min_eff(x)
        # Coordinate + simplex pattern search over log LRs for exact deterministic minimax.
        step_size = 0.25
        for _ in range(40):
            improved = False
            for j in range(k_stages):
                for sign in (-1.0, 1.0):
                    cand = x.copy()
                    cand[j] += sign * step_size
                    c_val = min_eff(cand)
                    if c_val > val + 1e-13:
                        x, val = cand, c_val
                        improved = True
            # Also try joint scaling shift
            for sign in (-1.0, 1.0):
                cand = x + sign * step_size
                c_val = min_eff(cand)
                if c_val > val + 1e-13:
                    x, val = cand, c_val
                    improved = True
            if not improved:
                step_size *= 0.5
                if step_size < 1e-8:
                    break
        if val > best_val:
            best_val = val
            best_x = x

    minimax_lrs = np.exp(best_x)
    summary = compute_multi_stage_effective_steps(steps_arr, minimax_lrs, distance_scale=d_val, noise_scale=n_val)
    return {"strategy": "minimax", **summary}


class FarseerBNSLFitter:
    """Piecewise / Broken Neural Scaling Law (BNSL) and Farseer surface trajectory helper."""

    def __init__(self, *, n_breaks: int = 1, fixed_E: float | None = None) -> None:
        if isinstance(n_breaks, bool) or not isinstance(n_breaks, int) or n_breaks < 0 or n_breaks > 2:
            raise ValueError("n_breaks must be 0, 1, or 2")
        if fixed_E is not None and (isinstance(fixed_E, bool) or not math.isfinite(fixed_E) or fixed_E < 0.0):
            raise ValueError("fixed_E must be finite and nonnegative")
        self.n_breaks = int(n_breaks)
        self.fixed_E = None if fixed_E is None else float(fixed_E)
        self.trajectory_params_: dict[str, Any] | None = None
        self.surface_params_: dict[str, Any] | None = None

    @staticmethod
    def _eval_bnsl(
        x: np.ndarray,
        e_val: float,
        a_val: float,
        b0: float,
        breaks: Sequence[tuple[float, float, float]],
    ) -> np.ndarray:
        log_term = math.log(max(a_val, 1e-30)) - b0 * np.log(x)
        for d_i, b_i, f_i in breaks:
            ratio_log = (np.log(x) - math.log(d_i)) / f_i
            # log(1 + exp(ratio_log)) stably via logaddexp
            softplus = np.logaddexp(0.0, ratio_log)
            log_term = log_term - (b_i * f_i) * softplus
        return e_val + np.exp(np.clip(log_term, -80.0, 80.0))

    def fit_trajectory(
        self,
        x: Sequence[float] | np.ndarray,
        losses: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Fit a 1D Broken Neural Scaling Law trajectory ``E + a * x^-b0 * prod (1 + (x/d_i)^(1/f_i))^(-b_i*f_i)``."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(losses, dtype=np.float64)
        if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("x and losses must be 1D sequences of equal length")
        min_pts = 3 + 3 * self.n_breaks + int(self.fixed_E is None)
        if x_arr.shape[0] < max(3, min_pts):
            raise ValueError(f"Need at least {max(3, min_pts)} points to fit n_breaks={self.n_breaks}")
        if not np.all(np.isfinite(x_arr)) or np.any(x_arr <= 0.0):
            raise ValueError("x must be finite and positive")
        if not np.all(np.isfinite(y_arr)) or np.any(y_arr <= 0.0):
            raise ValueError("losses must be finite and positive")
        if np.ptp(np.log(x_arr)) <= 0.0:
            raise ValueError("x must span at least two distinct values")

        order = np.argsort(x_arr)
        x_s = x_arr[order]
        y_s = y_arr[order]
        if self.fixed_E is not None and self.fixed_E >= float(np.min(y_s)):
            raise ValueError("fixed_E must lie strictly below all observed losses")

        log_x = np.log(x_s)
        lx_min, lx_max = float(np.min(log_x)), float(np.max(log_x))
        lx_mid = 0.5 * (lx_min + lx_max)
        y_min = float(np.min(y_s))
        y_scale = float(np.mean(y_s))
        fixed_e = self.fixed_E
        free_e = fixed_e is None
        m = self.n_breaks

        def unpack(theta: np.ndarray) -> tuple[float, float, float, list[tuple[float, float, float]]]:
            idx = 0
            if fixed_e is None:
                e_val = float(np.clip(theta[idx], 0.0, y_min * (1.0 - 1e-8)))
                idx += 1
            else:
                e_val = float(fixed_e)
            a_val = float(math.exp(np.clip(theta[idx], -30.0, 30.0)))
            b0 = float(math.exp(np.clip(theta[idx + 1], math.log(1e-3), math.log(5.0))))
            idx += 2
            brks: list[tuple[float, float, float]] = []
            for _ in range(m):
                d_i = float(math.exp(np.clip(theta[idx], lx_min - 1.0, lx_max + 1.0)))
                b_i = float(np.clip(theta[idx + 1], -3.0, 4.0))
                f_i = float(math.exp(np.clip(theta[idx + 2], math.log(0.05), math.log(3.0))))
                idx += 3
                brks.append((d_i, b_i, f_i))
            return e_val, a_val, b0, brks

        def bound(theta: np.ndarray) -> np.ndarray:
            out = theta.copy()
            idx = 0
            if free_e:
                out[idx] = np.clip(out[idx], 0.0, y_min * (1.0 - 1e-8))
                idx += 1
            out[idx] = np.clip(out[idx], -30.0, 30.0)
            out[idx + 1] = np.clip(out[idx + 1], math.log(1e-3), math.log(5.0))
            idx += 2
            for _ in range(m):
                out[idx] = np.clip(out[idx], lx_min - 1.0, lx_max + 1.0)
                out[idx + 1] = np.clip(out[idx + 1], -3.0, 4.0)
                out[idx + 2] = np.clip(out[idx + 2], math.log(0.05), math.log(3.0))
                idx += 3
            return out

        def predict_theta(theta: np.ndarray) -> np.ndarray:
            e_val, a_val, b0, brks = unpack(theta)
            return self._eval_bnsl(x_s, e_val, a_val, b0, brks)

        seeds: list[np.ndarray] = []
        e_inits = [0.5 * y_min, 0.8 * y_min, 0.1 * y_min] if fixed_e is None else [float(fixed_e)]
        for e0 in e_inits:
            for b0_init in (0.15, 0.45):
                a0 = max(1e-4, float(y_s[0] - e0)) * (float(x_s[0]) ** b0_init)
                vec = ([e0] if free_e else []) + [math.log(a0), math.log(b0_init)]
                for k in range(m):
                    frac = (k + 1) / (m + 1)
                    d_log = lx_min + frac * (lx_max - lx_min)
                    vec.extend([d_log, 0.25, math.log(0.35)])
                seeds.append(bound(np.asarray(vec, dtype=np.float64)))

        best: tuple[float, np.ndarray, np.ndarray] | None = None
        dim = seeds[0].size
        for theta0 in seeds:
            theta = theta0.copy()
            damping = 1e-2
            for _ in range(120):
                pred = predict_theta(theta)
                res = (pred - y_s) / y_scale
                cost = float(res @ res)
                jac = np.empty((x_s.size, dim), dtype=np.float64)
                eps = 1e-6
                for j in range(dim):
                    step = np.zeros(dim, dtype=np.float64)
                    step[j] = eps
                    tp = bound(theta + step)
                    tm = bound(theta - step)
                    dt = float(tp[j] - tm[j])
                    if dt > 0.0:
                        jac[:, j] = ((predict_theta(tp) - predict_theta(tm)) / y_scale) / dt
                    else:
                        jac[:, j] = 0.0
                h = jac.T @ jac
                try:
                    delta = np.linalg.solve(
                        h + damping * np.diag(np.maximum(np.diag(h), 1e-10)),
                        -jac.T @ res,
                    )
                except np.linalg.LinAlgError:
                    damping *= 10.0
                    continue
                cand = bound(theta + delta)
                c_res = (predict_theta(cand) - y_s) / y_scale
                new_cost = float(c_res @ c_res)
                if new_cost < cost:
                    theta = cand
                    damping = max(damping / 3.0, 1e-12)
                    if cost - new_cost < 1e-15 or float(np.linalg.norm(delta)) < 1e-8:
                        break
                else:
                    damping = min(damping * 10.0, 1e12)
            pred = predict_theta(theta)
            sse = float(np.sum((pred - y_s) ** 2))
            if best is None or sse < best[0]:
                best = (sse, theta, pred)

        assert best is not None
        sse, best_theta, best_pred = best
        e_val, a_val, b0, brks = unpack(best_theta)
        rmse = float(math.sqrt(sse / x_s.size))
        sst = float(np.sum((y_s - float(np.mean(y_s))) ** 2))
        r2 = (1.0 - sse / sst) if sst > 1e-15 else (1.0 if sse < 1e-20 else 0.0)

        # Effective local exponent -d log(L - E) / d log x
        eff_slopes = np.full_like(x_s, b0, dtype=np.float64)
        for d_i, b_i, f_i in brks:
            z = (np.log(x_s) - math.log(d_i)) / f_i
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
            eff_slopes = eff_slopes + b_i * sig

        fitted_orig = self._eval_bnsl(x_arr, e_val, a_val, b0, brks)
        params = {
            "E": e_val,
            "a": a_val,
            "b0": b0,
            "breaks": [{"d": d_i, "b": b_i, "f": f_i} for d_i, b_i, f_i in brks],
            "rmse": rmse,
            "r2": float(r2),
            "fitted_losses": fitted_orig.tolist(),
            "effective_exponents": eff_slopes.tolist(),
            "mid_log_x": lx_mid,
        }
        self.trajectory_params_ = params
        return params

    def predict_trajectory(self, x: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
        """Predict losses from the most recently fitted 1D BNSL trajectory."""
        if self.trajectory_params_ is None:
            raise RuntimeError("Call fit_trajectory before predict_trajectory")
        is_scalar = np.ndim(x) == 0
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("x must be finite and positive")
        brks = [(b["d"], b["b"], b["f"]) for b in self.trajectory_params_["breaks"]]
        out = self._eval_bnsl(
            arr,
            float(self.trajectory_params_["E"]),
            float(self.trajectory_params_["a"]),
            float(self.trajectory_params_["b0"]),
            brks,
        )
        return float(out.item()) if is_scalar else out

    def fit_farseer_surface(self, points: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Fit Farseer N-dependent data-scaling law ``L(N, D) = E + U(N) + B(N) * D^(-A(N))``."""
        if len(points) < 4:
            raise ValueError("At least 4 (N, D, loss) observations are required")
        n_vals = np.array([float(p.get("N", p.get("n", p.get("params", 0.0)))) for p in points], dtype=np.float64)
        d_vals = np.array([float(p.get("D", p.get("d", p.get("tokens", 0.0)))) for p in points], dtype=np.float64)
        y_vals = np.array([float(p.get("loss", p.get("L", 0.0))) for p in points], dtype=np.float64)
        if not (
            np.all(np.isfinite(n_vals) & (n_vals > 0))
            and np.all(np.isfinite(d_vals) & (d_vals > 0))
            and np.all(np.isfinite(y_vals) & (y_vals > 0))
        ):
            raise ValueError("N, D, and loss must be finite and positive")
        unique_n = np.unique(n_vals)
        if unique_n.size < 2 or np.ptp(np.log(d_vals)) <= 0.0:
            raise ValueError("Both N and D must span at least two distinct scales")

        # Fit per-N data scaling: L(N, D) ~ L_inf(N) + B(N) * D^(-A(N))
        e_global = float(self.fixed_E) if self.fixed_E is not None else max(0.0, float(np.min(y_vals)) * 0.7)
        per_n_fits: list[dict[str, float]] = []
        valid_n: list[float] = []
        a_list: list[float] = []
        b_list: list[float] = []
        u_list: list[float] = []

        for n_i in unique_n:
            mask = n_vals == n_i
            if int(np.sum(mask)) < 2:
                continue
            d_sub = d_vals[mask]
            y_sub = y_vals[mask]
            if np.ptp(np.log(d_sub)) <= 0.0:
                continue
            order = np.argsort(d_sub)
            d_sub, y_sub = d_sub[order], y_sub[order]

            def sse_for_a(a_cand: float, _d_sub=d_sub, _y_sub=y_sub) -> tuple[float, float, float]:
                z = _d_sub ** (-a_cand)
                z_mean = float(np.mean(z))
                y_mean = float(np.mean(_y_sub))
                var_z = float(np.sum((z - z_mean) ** 2))
                if var_z <= 1e-20:
                    return float("inf"), 1.0, max(0.0, float(np.min(_y_sub)) - e_global)
                b_cand = max(1e-8, float(np.sum((z - z_mean) * (_y_sub - y_mean))) / var_z)
                c0 = max(e_global, y_mean - b_cand * z_mean)
                pred = c0 + b_cand * z
                return float(np.sum((pred - _y_sub) ** 2)), float(b_cand), max(0.0, c0 - e_global)

            a_grid = np.linspace(0.05, 1.2, 60)
            grid_res = [(sse_for_a(float(ac))[0], idx_a) for idx_a, ac in enumerate(a_grid)]
            best_idx_a = min(grid_res, key=lambda item: item[0])[1]
            lo_a = float(a_grid[max(0, best_idx_a - 1)])
            hi_a = float(a_grid[min(len(a_grid) - 1, best_idx_a + 1)])
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            l_a = hi_a - gr * (hi_a - lo_a)
            r_a = lo_a + gr * (hi_a - lo_a)
            fl_a, fr_a = sse_for_a(l_a)[0], sse_for_a(r_a)[0]
            for _ in range(36):
                if fl_a < fr_a:
                    hi_a, r_a, fr_a = r_a, l_a, fl_a
                    l_a = hi_a - gr * (hi_a - lo_a)
                    fl_a = sse_for_a(l_a)[0]
                else:
                    lo_a, l_a, fl_a = l_a, r_a, fr_a
                    r_a = lo_a + gr * (hi_a - lo_a)
                    fr_a = sse_for_a(r_a)[0]
            best_a = 0.5 * (lo_a + hi_a)
            _, best_b, best_u = sse_for_a(best_a)
            valid_n.append(float(n_i))
            a_list.append(best_a)
            b_list.append(best_b)
            u_list.append(best_u)
            per_n_fits.append({"N": float(n_i), "A_N": best_a, "B_N": best_b, "U_N": best_u})

        if len(valid_n) < 2:
            raise ValueError("Farseer surface requires >= 2 model sizes N, each with >= 2 distinct D values")

        vn = np.asarray(valid_n, dtype=np.float64)
        log_vn = np.log(vn)
        # Fit smooth power/log-linear laws for A(N), log B(N), and U(N) ~ c_u * N^(-alpha_u)
        a_slope, a_intercept = np.polyfit(log_vn, np.asarray(a_list, dtype=np.float64), 1)
        b_slope, b_intercept = np.polyfit(log_vn, np.log(np.maximum(b_list, 1e-12)), 1)
        u_arr = np.maximum(np.asarray(u_list, dtype=np.float64), 1e-8)
        u_slope, u_intercept = np.polyfit(log_vn, np.log(u_arr), 1)

        def eval_surface(n_in: float | np.ndarray, d_in: float | np.ndarray) -> np.ndarray:
            n_a = np.asarray(n_in, dtype=np.float64)
            d_a = np.asarray(d_in, dtype=np.float64)
            ln = np.log(n_a)
            a_n = np.clip(a_slope * ln + a_intercept, 0.02, 2.0)
            b_n = np.exp(np.clip(b_slope * ln + b_intercept, -30.0, 30.0))
            u_n = np.exp(np.clip(u_slope * ln + u_intercept, -30.0, 30.0))
            return e_global + u_n + b_n * np.power(d_a, -a_n)

        preds = eval_surface(n_vals, d_vals)
        sse = float(np.sum((preds - y_vals) ** 2))
        sst = float(np.sum((y_vals - float(np.mean(y_vals))) ** 2))
        r2 = (1.0 - sse / sst) if sst > 1e-15 else (1.0 if sse < 1e-20 else 0.0)
        rmse = float(math.sqrt(sse / y_vals.size))

        surface = {
            "E": e_global,
            "per_N_fits": per_n_fits,
            "A_log_slope": float(a_slope),
            "A_log_intercept": float(a_intercept),
            "B_log_slope": float(b_slope),
            "B_log_intercept": float(b_intercept),
            "U_log_slope": float(u_slope),
            "U_log_intercept": float(u_intercept),
            "r2": float(r2),
            "rmse": rmse,
            "predicted_losses": preds.tolist(),
        }
        self.surface_params_ = surface
        return surface

    def predict_surface(
        self,
        n_params: float | np.ndarray,
        d_tokens: float | np.ndarray,
    ) -> float | np.ndarray:
        """Predict loss ``L(N, D)`` using the fitted Farseer N-dependent power-law surface."""
        if self.surface_params_ is None:
            raise RuntimeError("Call fit_farseer_surface before predict_surface")
        is_scalar = np.ndim(n_params) == 0 and np.ndim(d_tokens) == 0
        n_a = np.asarray(n_params, dtype=np.float64)
        d_a = np.asarray(d_tokens, dtype=np.float64)
        if np.any(n_a <= 0) or np.any(d_a <= 0) or not (np.all(np.isfinite(n_a)) and np.all(np.isfinite(d_a))):
            raise ValueError("n_params and d_tokens must be finite and positive")
        sp = self.surface_params_
        ln = np.log(n_a)
        a_n = np.clip(sp["A_log_slope"] * ln + sp["A_log_intercept"], 0.02, 2.0)
        b_n = np.exp(np.clip(sp["B_log_slope"] * ln + sp["B_log_intercept"], -30.0, 30.0))
        u_n = np.exp(np.clip(sp["U_log_slope"] * ln + sp["U_log_intercept"], -30.0, 30.0))
        out = float(sp["E"]) + u_n + b_n * np.power(d_a, -a_n)
        return float(out.item()) if is_scalar else out

    def optimal_allocation(self, compute: float) -> dict[str, float]:
        """Compute Farseer-optimal ``(N, D)`` under ``C = 6 N D`` via golden-section search."""
        if self.surface_params_ is None:
            raise RuntimeError("Call fit_farseer_surface before optimal_allocation")
        if isinstance(compute, bool) or not math.isfinite(compute) or compute < 6.0:
            raise ValueError("compute must be finite and >= 6")
        log_prod = math.log(compute / 6.0)
        lo, hi = 0.0, log_prod
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)

        def loss_at(log_n: float) -> float:
            return float(self.predict_surface(math.exp(log_n), math.exp(log_prod - log_n)))

        fl, fr = loss_at(left), loss_at(right)
        for _ in range(72):
            if fl < fr:
                hi, right, fr = right, left, fl
                left = hi - ratio * (hi - lo)
                fl = loss_at(left)
            else:
                lo, left, fl = left, right, fr
                right = lo + ratio * (hi - lo)
                fr = loss_at(right)
        best_ln = 0.5 * (lo + hi)
        n_opt = math.exp(best_ln)
        d_opt = math.exp(log_prod - best_ln)
        return {
            "C": float(compute),
            "N": n_opt,
            "D": d_opt,
            "tpp": d_opt / n_opt,
            "loss": loss_at(best_ln),
        }
