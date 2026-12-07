"""CPU-only scaling fits. N is a parameter count and D is a token count.

Without audited compute, C = 6 N D is the analytical convention. Points with C
use their measured cost curve and constrain allocation to observed sizes.
For MoE, supply effective N explicitly when desired;
this statistical N is not the active parameter count used to estimate FLOPs.
The coupled law is E + A N^-alpha + B D^-beta + G N^-alpha D^-beta.
Its interaction is a phenomenological model, not a reproduction of Farseer.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def moe_effective_params(n_active: float, n_total: float) -> float:
    """Geometric-mean capacity proxy, in the same units as the inputs."""
    if not (math.isfinite(n_active) and math.isfinite(n_total) and 0 < n_active <= n_total):
        raise ValueError("Require finite 0 < n_active <= n_total")
    return math.sqrt(n_active) * math.sqrt(n_total)


def _value(point: dict, keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in point:
            return float(point[key])
    raise ValueError(f"Point is missing {keys[0]} (accepted aliases: {keys})")


def _data(points: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.array([_value(p, ("N", "n", "params", "n_params")) for p in points])
    d = np.array([_value(p, ("D", "d", "tokens", "n_tokens")) for p in points])
    y = np.array([_value(p, ("loss", "L", "l")) for p in points])
    if not len(n) or not all(np.all(np.isfinite(x) & (x > 0)) for x in (n, d, y)):
        raise ValueError("N, D, and loss must be finite and positive")
    return n, d, y


def _cost_curve(points: list[dict], n: np.ndarray, d: np.ndarray):
    compute_keys = ("C", "compute", "flops")
    audited_points = [any(k in p for k in compute_keys) or "flops_per_token" in p for p in points]
    audited = any(audited_points)
    if audited and not all(audited_points):
        raise ValueError("Audited compute must be supplied for every fit point")
    if audited:
        observed_c = np.array(
            [
                _value(p, compute_keys) if any(k in p for k in compute_keys) else float(p["flops_per_token"]) * tokens
                for p, tokens in zip(points, d)
            ]
        )
    else:
        observed_c = 6 * n * d
    if not np.all(np.isfinite(observed_c) & (observed_c > 0)):
        raise ValueError("Audited compute must be finite and positive")
    unique_n = np.unique(n)
    cost_curve = np.array([np.mean((observed_c / d)[n == size]) for size in unique_n])

    return audited, observed_c, np.log(unique_n), np.log(cost_curve)


def _fit(points: list[dict], fixed_E: float | None, coupled: bool) -> dict[str, Any]:
    n, d, y = _data(points)
    count = 4 + int(fixed_E is None) + int(coupled)
    if len(y) < count:
        raise ValueError(f"At least {count} observations are required")
    if fixed_E is not None and not (math.isfinite(fixed_E) and 0 <= fixed_E < y.min()):
        raise ValueError("fixed_E must be finite, nonnegative, and below every loss")
    if np.ptp(np.log(n)) == 0 or np.ptp(np.log(d)) == 0:
        raise ValueError("Both N and D must vary to identify their exponents")
    ln0, ld0 = float(np.mean(np.log(n))), float(np.mean(np.log(d)))
    x, z = np.log(n) - ln0, np.log(d) - ld0
    free = fixed_E is None
    scale = float(np.mean(y))

    def evaluate(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b, alpha, beta = np.exp(t[:4])
        u = a * np.exp(np.clip(-alpha * x, -100, 100))
        v = b * np.exp(np.clip(-beta * z, -100, 100))
        w = np.exp(np.clip(t[4] - alpha * x - beta * z, -100, 100)) if coupled else np.zeros_like(x)
        e = t[-1] if free else fixed_E
        jac = [u, v, -alpha * x * (u + w), -beta * z * (v + w)]
        if coupled:
            jac.append(w)
        if free:
            jac.append(np.ones_like(x))
        return e + u + v + w, np.stack(jac, axis=1)

    def bound(t: np.ndarray) -> np.ndarray:
        t = t.copy()
        t[:2] = np.clip(t[:2], -40, 40)
        t[2:4] = np.clip(t[2:4], math.log(0.001), math.log(3.0))
        if coupled:
            t[4] = np.clip(t[4], -40, 40)
        if free:
            t[-1] = np.clip(t[-1], 0, float(y.min()) * (1 - 1e-10))
        return t

    best = None
    for exponent, e_fraction in ((0.3, 0.5), (0.1, 0.1), (0.6, 0.8)):
        e0 = float(y.min()) * e_fraction if fixed_E is None else float(fixed_E)
        amplitude = max((scale - e0) / (3 if coupled else 2), 1e-8)
        t = np.array(
            [math.log(amplitude), math.log(amplitude), math.log(exponent), math.log(exponent)]
            + ([math.log(amplitude)] if coupled else [])
            + ([e0] if free else [])
        )
        damping = 1e-3
        iterations = 0
        for step_idx in range(160):
            iterations = step_idx
            pred, jac = evaluate(t)
            residual = (pred - y) / scale
            j = jac / scale
            cost = float(residual @ residual)
            h = j.T @ j
            try:
                delta = np.linalg.solve(h + damping * np.diag(np.maximum(np.diag(h), 1e-10)), -j.T @ residual)
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            candidate = bound(t + delta)
            rnew = (evaluate(candidate)[0] - y) / scale
            newcost = float(rnew @ rnew)
            if newcost < cost:
                t = candidate
                damping = max(damping / 3, 1e-12)
                if cost - newcost < 1e-16 or np.linalg.norm(delta) < 1e-9:
                    break
            else:
                damping = min(damping * 10, 1e12)
        pred, jac = evaluate(t)
        cost = float(np.sum((pred - y) ** 2))
        if best is None or cost < best[0]:
            best = (cost, t, pred, jac, iterations + 1)
    assert best is not None
    sse, t, pred, jac, iterations = best
    a, b, alpha, beta = map(float, np.exp(t[:4]))
    e = float(t[-1]) if fixed_E is None else float(fixed_E)
    log_a, log_b = math.log(a) + alpha * ln0, math.log(b) + beta * ld0
    params = {"E": e, "A": math.exp(log_a), "B": math.exp(log_b), "alpha": alpha, "beta": beta}
    log_g: float | None = None
    if coupled:
        log_g = float(t[4] + alpha * ln0 + beta * ld0)
        params["G"] = math.exp(log_g)

    audited, observed_c, log_sizes, log_costs = _cost_curve(points, n, d)

    def optimal(compute: float) -> dict[str, float]:
        if not math.isfinite(compute) or compute < 6:
            raise ValueError("Compute budget must be finite and >= 6 FLOPs")
        if audited:
            # T0 data cannot support extrapolation to single-parameter models.
            # Interpolate the audited per-token cost across observed model sizes.
            def allocation(log_n):
                log_cost = float(np.interp(log_n, log_sizes, log_costs))
                return math.log(compute) - log_cost

            def audited_loss(log_n):
                log_d = allocation(log_n)
                return (
                    e
                    + math.exp(log_a - alpha * log_n)
                    + math.exp(log_b - beta * log_d)
                    + (math.exp(log_g - alpha * log_n - beta * log_d) if log_g is not None else 0.0)
                )

            grid = np.linspace(float(np.log(n.min())), float(np.log(n.max())), 513)
            index = min(range(len(grid)), key=lambda i: audited_loss(float(grid[i])))
            log_n = float(grid[index])
            return {"C": compute, "N": math.exp(log_n), "D": math.exp(allocation(log_n)), "loss": audited_loss(log_n)}
        log_product = math.log(compute / 6)

        def loss_at(log_n: float) -> float:
            log_d = log_product - log_n
            return (
                e
                + math.exp(log_a - alpha * log_n)
                + math.exp(log_b - beta * log_d)
                + (math.exp(log_g - alpha * log_n - beta * log_d) if log_g is not None else 0.0)
            )

        if coupled:
            lo, hi = 0.0, log_product
            ratio = (math.sqrt(5) - 1) / 2
            left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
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
            log_n = (lo + hi) / 2
        else:
            log_n = (log_a + math.log(alpha) - log_b - math.log(beta) + beta * log_product) / (alpha + beta)
            log_n = min(max(log_n, 0.0), log_product)
        return {"C": compute, "N": math.exp(log_n), "D": math.exp(log_product - log_n), "loss": loss_at(log_n)}

    rank = int(np.linalg.matrix_rank(jac))
    warnings = []
    if len(y) <= count:
        warnings.append("No residual degrees of freedom; the fit does not establish predictive validity.")
    if rank < count:
        warnings.append("Rank-deficient fit: parameters are not identifiable from these observations.")
    if audited:
        warnings.append(
            "Allocation is bounded to observed model sizes using interpolated audited FLOPs/token; no extrapolation claim."
        )
    if free:
        warnings.append("Free E can be weakly identified; fix E or validate on held-out scaling rungs.")
    if coupled:
        warnings.append("Interaction is phenomenological; compare held-out errors before selecting it.")
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = (1 - sse / sst) if sst > 0 else (1.0 if sse < 1e-20 else 0.0)
    budgets = np.geomspace(max(6.0, float(observed_c.min())), max(6.0, float(observed_c.max())), 20)
    return {
        "params": params,
        **params,
        "r2": r2,
        "R2": r2,
        "mape": float(np.mean(np.abs((pred - y) / y)) * 100),
        "mape_units": "percent",
        "predicted_losses": pred.tolist(),
        "residuals": (pred - y).tolist(),
        "frontier": [optimal(float(c)) for c in budgets],
        "optimal_allocation": optimal,
        "rank": rank,
        "n_points": len(y),
        "n_fit_parameters": count,
        "iterations": iterations,
        "warnings": warnings,
        "compute_convention": (
            "C = interpolated audited FLOPs/token * D; observed N support"
            if audited
            else "C = 6 N D; N and D are absolute counts"
        ),
        "law": "E + A*N**(-alpha) + B*D**(-beta)" + (" + G*N**(-alpha)*D**(-beta)" if coupled else ""),
    }


def fit_chinchilla_power_law(points: list[dict], fixed_E: float | None = None) -> dict[str, Any]:
    """Fit positive coefficients/exponents by deterministic damped Gauss–Newton.

    MAPE is a percentage. ``optimal_allocation(C)`` evaluates arbitrary budgets;
    ``frontier`` is a ready-to-plot list spanning observed training compute.
    Fits are descriptive; rank and warnings expose weak experimental designs.
    """
    return _fit(points, fixed_E, False)


def fit_coupled_nd_law(points: list[dict], fixed_E: float | None = None) -> dict[str, Any]:
    """Fit the positive shared-exponent interaction G*N^-alpha*D^-beta."""
    return _fit(points, fixed_E, True)


def _rung_step_order(rung: dict) -> np.ndarray | None:
    if "steps" in rung and rung["steps"] is not None:
        steps_arr = np.asarray(rung["steps"], dtype=np.float64)
        if steps_arr.ndim != 1 or steps_arr.size == 0:
            raise ValueError("Rung steps must be a nonempty 1D sequence")
        if not np.all(np.isfinite(steps_arr)):
            raise ValueError("Rung steps must be finite")
        return np.argsort(steps_arr)
    return None


def _rung_terminal_value(point: dict, keys: tuple[str, ...], order: np.ndarray | None = None) -> float:
    for key in keys:
        if key in point and point[key] is not None:
            val = point[key]
            if isinstance(val, (list, tuple, np.ndarray)):
                arr = np.asarray(val, dtype=np.float64)
                if arr.ndim != 1 or arr.size == 0:
                    raise ValueError(f"Rung {key} sequence must be nonempty 1D")
                if order is not None and arr.size == order.size:
                    arr = arr[order]
                return float(arr[-1])
            return float(val)
    raise ValueError(f"Point is missing {keys[0]} (accepted aliases: {keys})")


def verify_scaling_ladder(
    rungs: list[dict],
    *,
    max_collapse_rmse: float = 0.08,
) -> dict[str, Any]:
    """Check >=3 rungs, >=2x compute spacing, strictly decreasing loss, and optional collapse.

    Rungs accept C/compute/flops, or N and D to derive C=6ND. Sorting is by
    compute; spacing is compute spacing, not a claim about individual N or D.
    When at least 2 rungs provide trajectory ``losses``, also runs
    ``fit_universal_collapse`` and checks ``trajectory_collapse_ok`` and
    ``scale_regime_valid``.
    """
    if isinstance(max_collapse_rmse, bool) or not math.isfinite(max_collapse_rmse) or max_collapse_rmse <= 0:
        raise ValueError("max_collapse_rmse must be finite and positive")
    all_schedules = {str(r["schedule"]) for r in rungs if r.get("schedule") is not None}
    if len(all_schedules) > 1:
        raise ValueError(f"Mixed schedules across scaling ladder rungs: {sorted(all_schedules)}")

    rows = []
    for rung in rungs:
        order = _rung_step_order(rung)
        if any(k in rung for k in ("C", "compute", "flops")):
            c = _rung_terminal_value(rung, ("C", "compute", "flops"), order)
        elif "flops_per_token" in rung:
            d = _rung_terminal_value(rung, ("D", "d", "tokens", "n_tokens"), order)
            c = float(rung["flops_per_token"]) * d
        else:
            n = _rung_terminal_value(rung, ("N", "n", "params", "n_params"), order)
            d = _rung_terminal_value(rung, ("D", "d", "tokens", "n_tokens"), order)
            if not (math.isfinite(n) and math.isfinite(d) and n > 0 and d > 0):
                raise ValueError("Rung N and D must be finite and positive")
            c = 6 * n * d
        if any(k in rung for k in ("loss", "L", "l")):
            loss = _rung_terminal_value(rung, ("loss", "L", "l"), order)
        elif rung.get("losses") is not None:
            losses_arr = np.asarray(rung["losses"], dtype=np.float64)
            if losses_arr.ndim != 1 or losses_arr.size == 0:
                raise ValueError("Rung losses must be a nonempty 1D sequence")
            if order is not None and losses_arr.size == order.size:
                losses_arr = losses_arr[order]
            loss = float(losses_arr[-1])
        else:
            loss = _rung_terminal_value(rung, ("loss", "L", "l"), order)
        if not (math.isfinite(c) and c > 0 and math.isfinite(loss) and loss > 0):
            raise ValueError("Rung compute and loss must be finite and positive")
        rows.append({"compute": c, "loss": loss})
    rows.sort(key=lambda r: r["compute"])
    ratios = [b["compute"] / a["compute"] for a, b in zip(rows, rows[1:])]
    gains = [a["loss"] - b["loss"] for a, b in zip(rows, rows[1:])]
    checks = {
        "at_least_three_rungs": len(rows) >= 3,
        "at_least_2x_spacing": all(r >= 2 - 1e-12 for r in ratios),
        "monotonic_gain": all(g > 0 for g in gains),
    }

    trajectory_rungs = [r for r in rungs if "losses" in r and r["losses"] is not None]
    collapse: dict[str, Any] | None = None
    guard_warnings: list[str] = []
    if len(trajectory_rungs) >= 2:
        from .universal import fit_universal_collapse

        schedules = {str(r["schedule"]) for r in trajectory_rungs if r.get("schedule") is not None}
        if len(schedules) > 1:
            raise ValueError(f"Mixed schedules across scaling ladder rungs: {sorted(schedules)}")
        collapse_kw: dict[str, Any] = {}
        if len(schedules) == 1:
            collapse_kw["schedule"] = next(iter(schedules))
        collapse = fit_universal_collapse(trajectory_rungs, **collapse_kw)
        checks["trajectory_collapse_ok"] = bool(collapse["collapse_rmse"] <= max_collapse_rmse)
        guard = collapse.get("scale_regime_guard") or {}
        guard_valid = bool(guard.get("extrapolation_valid", True))
        checks["scale_regime_valid"] = guard_valid
        if not guard_valid:
            guard_warnings.extend(guard.get("warnings", []))

    warnings = [name for name, valid in checks.items() if not valid] + guard_warnings
    out: dict[str, Any] = {
        "valid": all(checks.values()),
        "passed": all(checks.values()),
        "checks": checks,
        "warnings": warnings,
        "rungs": rows,
        "spacing_ratios": ratios,
        "loss_gains": gains,
    }
    if collapse is not None:
        out["universal_collapse"] = collapse
    return out


def effective_repeated_tokens(D: float, U_D: float, R_D_star: float = 15.0) -> float:
    """Effective unique-data tokens under epoch repetition (Muennighoff et al., 2023).

    Returns ``D`` when ``D <= U_D`` (no repetition), and
    ``U_D + U_D * R_D_star * (1 - exp(-(D / U_D - 1) / R_D_star))`` for ``D > U_D``.
    """
    for name, val in (("D", D), ("U_D", U_D), ("R_D_star", R_D_star)):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if D <= U_D:
        return float(D)
    repeats = D / U_D - 1.0
    return float(U_D * (1.0 + R_D_star * (-math.expm1(-repeats / R_D_star))))


def fit_data_constrained_law(
    points: list[dict],
    fixed_E: float | None = None,
    *,
    fixed_R_D_star: float | None = None,
) -> dict[str, Any]:
    """Fit Muennighoff et al. (2023) data-constrained scaling law by Gauss-Newton.

    Law: ``L(N, D, U_D) = E + A * N^-alpha + B * D'(D, U_D, R_D_star)^-beta``,
    where ``D' = effective_repeated_tokens(D, U_D, R_D_star)``.
    """
    n, d, y = _data(points)
    u_d_list = []
    for p in points:
        if any(k in p for k in ("U_D", "U", "u_d", "unique_tokens")):
            u_val = _value(p, ("U_D", "U", "u_d", "unique_tokens"))
        else:
            u_val = _value(p, ("D", "d", "tokens", "n_tokens"))
        u_d_list.append(u_val)
    u_d = np.array(u_d_list, dtype=np.float64)
    if not np.all(np.isfinite(u_d) & (u_d > 0)):
        raise ValueError("U_D (unique_tokens) must be finite and positive")
    repeats = np.maximum(0.0, d / u_d - 1.0)
    has_repeats = bool(np.any(repeats > 0))
    if fixed_R_D_star is None and not has_repeats:
        raise ValueError("Repeated-epoch points (D > U_D) are required to identify R_D_star")
    if fixed_R_D_star is not None and (not math.isfinite(fixed_R_D_star) or fixed_R_D_star <= 0):
        raise ValueError("fixed_R_D_star must be finite and positive")
    if fixed_E is not None and not (math.isfinite(fixed_E) and 0 <= fixed_E < y.min()):
        raise ValueError("fixed_E must be finite, nonnegative, and below every loss")
    if np.ptp(np.log(n)) == 0 or np.ptp(np.log(d)) == 0:
        raise ValueError("Both N and D must vary to identify their exponents")

    free_e = fixed_E is None
    free_r = fixed_R_D_star is None
    count = 4 + int(free_r) + int(free_e)
    if len(y) < count:
        raise ValueError(f"At least {count} observations are required")

    ln0, ld0 = float(np.mean(np.log(n))), float(np.mean(np.log(d)))
    x = np.log(n) - ln0
    scale = float(np.mean(y))

    def unpack(t: np.ndarray) -> tuple[float, float, float, float, float, float]:
        a, b, alpha, beta = map(float, np.exp(t[:4]))
        idx = 4
        r_star = float(np.exp(t[idx])) if fixed_R_D_star is None else float(fixed_R_D_star)
        if free_r:
            idx += 1
        e = float(t[idx]) if fixed_E is None else float(fixed_E)
        return a, b, alpha, beta, r_star, e

    def evaluate(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b, alpha, beta, r_star, e = unpack(t)
        u_mat = a * np.exp(np.clip(-alpha * x, -100, 100))
        ratio = repeats / r_star
        exp_neg = np.exp(-np.clip(ratio, 0.0, 100.0))
        d_eff = np.where(repeats > 0, u_d * (1.0 + r_star * (1.0 - exp_neg)), d)
        z_eff = np.log(d_eff) - ld0
        v_mat = b * np.exp(np.clip(-beta * z_eff, -100, 100))
        jac = [u_mat, v_mat, -alpha * x * u_mat, -beta * z_eff * v_mat]
        if free_r:
            dd_dr = np.where(repeats > 0, u_d * (1.0 - exp_neg - ratio * exp_neg), 0.0)
            dv_dlogr = -beta * v_mat * (r_star / np.maximum(d_eff, 1e-30)) * dd_dr
            jac.append(dv_dlogr)
        if free_e:
            jac.append(np.ones_like(x))
        return e + u_mat + v_mat, np.stack(jac, axis=1)

    def bound(t: np.ndarray) -> np.ndarray:
        t = t.copy()
        t[:2] = np.clip(t[:2], -40, 40)
        t[2:4] = np.clip(t[2:4], math.log(0.001), math.log(3.0))
        idx = 4
        if free_r:
            t[idx] = np.clip(t[idx], math.log(0.1), math.log(1000.0))
            idx += 1
        if free_e:
            t[idx] = np.clip(t[idx], 0.0, float(y.min()) * (1.0 - 1e-10))
        return t

    best = None
    r_inits = (5.0, 15.0, 40.0) if fixed_R_D_star is None else (float(fixed_R_D_star),)
    for exponent, e_fraction in ((0.3, 0.5), (0.1, 0.1), (0.6, 0.8)):
        for r_init in r_inits:
            e0 = float(y.min()) * e_fraction if fixed_E is None else float(fixed_E)
            amplitude = max((scale - e0) / 2.0, 1e-8)
            init_vals = [math.log(amplitude), math.log(amplitude), math.log(exponent), math.log(exponent)]
            if free_r:
                init_vals.append(math.log(r_init))
            if free_e:
                init_vals.append(e0)
            t = np.array(init_vals, dtype=np.float64)
            damping = 1e-3
            iterations = 0
            for step_idx in range(180):
                iterations = step_idx
                pred, jac = evaluate(t)
                residual = (pred - y) / scale
                j = jac / scale
                cost = float(residual @ residual)
                h = j.T @ j
                try:
                    delta = np.linalg.solve(
                        h + damping * np.diag(np.maximum(np.diag(h), 1e-10)),
                        -j.T @ residual,
                    )
                except np.linalg.LinAlgError:
                    damping *= 10.0
                    continue
                candidate = bound(t + delta)
                rnew = (evaluate(candidate)[0] - y) / scale
                newcost = float(rnew @ rnew)
                if newcost < cost:
                    t = candidate
                    damping = max(damping / 3.0, 1e-12)
                    if cost - newcost < 1e-16 or np.linalg.norm(delta) < 1e-9:
                        break
                else:
                    damping = min(damping * 10.0, 1e12)
            pred, jac = evaluate(t)
            cost = float(np.sum((pred - y) ** 2))
            if best is None or cost < best[0]:
                best = (cost, t, pred, jac, iterations + 1)

    assert best is not None
    sse, t, pred, jac, iterations = best
    a, b, alpha, beta, r_star, e = unpack(t)
    log_a = math.log(a) + alpha * ln0
    log_b = math.log(b) + beta * ld0
    A_val, B_val = math.exp(log_a), math.exp(log_b)
    params = {"E": e, "A": A_val, "B": B_val, "alpha": float(alpha), "beta": float(beta), "R_D_star": float(r_star)}

    audited, _, log_sizes, log_costs = _cost_curve(points, n, d)

    def optimal(compute: float, unique_tokens: float = math.inf) -> dict[str, float]:
        if not math.isfinite(compute) or compute < 6:
            raise ValueError("Compute budget must be finite and >= 6 FLOPs")
        if unique_tokens != math.inf and (not math.isfinite(unique_tokens) or unique_tokens <= 0):
            raise ValueError("unique_tokens must be positive or inf")
        log_product = math.log(compute / 6.0)

        def tokens_at(log_n: float) -> float:
            if audited:
                return compute / math.exp(float(np.interp(log_n, log_sizes, log_costs)))
            return math.exp(log_product - log_n)

        def loss_at(log_n: float) -> float:
            d_val = tokens_at(log_n)
            d_eff_val = d_val if unique_tokens == math.inf else effective_repeated_tokens(d_val, unique_tokens, r_star)
            return float(e + math.exp(log_a - alpha * log_n) + B_val * (d_eff_val ** (-beta)))

        if audited:
            grid = np.linspace(log_sizes[0], log_sizes[-1], 513)
            log_n = min(grid, key=loss_at)
        else:
            lo, hi = 0.0, log_product
            ratio = (math.sqrt(5.0) - 1.0) / 2.0
            left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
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
            log_n = 0.5 * (lo + hi)
        opt_n = math.exp(log_n)
        opt_d = tokens_at(log_n)
        eff_d = opt_d if unique_tokens == math.inf else effective_repeated_tokens(opt_d, unique_tokens, r_star)
        return {
            "C": float(compute),
            "N": opt_n,
            "D": opt_d,
            "effective_D": eff_d,
            "unique_tokens": float(unique_tokens),
            "loss": loss_at(log_n),
        }

    rank = int(np.linalg.matrix_rank(jac))
    warnings = []
    if len(y) <= count:
        warnings.append("No residual degrees of freedom; the fit does not establish predictive validity.")
    if rank < count:
        warnings.append("Rank-deficient fit: parameters are not identifiable from these observations.")
    if free_e:
        warnings.append("Free E can be weakly identified; fix E or validate on held-out scaling rungs.")
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = (1.0 - sse / sst) if sst > 0 else (1.0 if sse < 1e-20 else 0.0)
    return {
        "params": params,
        **params,
        "r2": r2,
        "R2": r2,
        "mape": float(np.mean(np.abs((pred - y) / y)) * 100.0),
        "mape_units": "percent",
        "predicted_losses": pred.tolist(),
        "residuals": (pred - y).tolist(),
        "compute_convention": (
            "C = interpolated audited FLOPs/token * D; observed N support"
            if audited
            else "C = 6 N D; N and D are absolute counts"
        ),
        "optimal_allocation": optimal,
        "rank": rank,
        "n_points": len(y),
        "n_fit_parameters": count,
        "iterations": iterations,
        "warnings": warnings,
        "law": "E + A*N**(-alpha) + B*D_eff**(-beta)",
    }


def inference_optimal_allocation(
    fit_result: dict[str, Any],
    total_compute: float,
    inference_tokens: float = 0.0,
    *,
    training_flops_per_param_token: float = 6.0,
    inference_flops_per_param_token: float = 2.0,
) -> dict[str, Any]:
    """Compute inference-aware optimal (N, D) under lifetime FLOP budget (Sardana et al., 2024).

    Minimizes ``L(N, D)`` subject to
    ``training_flops_per_param_token * N * D + inference_flops_per_param_token * N * D_inf = total_compute``.
    """
    src = fit_result.get("params", fit_result)
    e = float(src["E"])
    a = float(src["A"])
    b = float(src["B"])
    alpha = float(src["alpha"])
    beta = float(src["beta"])
    g = float(src.get("G", 0.0))
    for name, val in (
        ("total_compute", total_compute),
        ("training_flops_per_param_token", training_flops_per_param_token),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, val in (
        ("inference_tokens", inference_tokens),
        ("inference_flops_per_param_token", inference_flops_per_param_token),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    inf_cost_per_param = inference_flops_per_param_token * inference_tokens
    min_budget = training_flops_per_param_token + inf_cost_per_param
    if total_compute < min_budget:
        raise ValueError("total_compute too small for >= 1 param and >= 1 training token plus inference demand")

    def solve_for_inf(inf_cost: float) -> tuple[float, float, float]:
        max_n = total_compute / (training_flops_per_param_token + inf_cost)
        lo, hi = 0.0, math.log(max(1.0 + 1e-12, max_n))
        ratio = (math.sqrt(5.0) - 1.0) / 2.0

        def loss_at(log_n: float) -> float:
            n_val = math.exp(log_n)
            d_val = max(1.0, (total_compute - inf_cost * n_val) / (training_flops_per_param_token * n_val))
            return float(
                e + a * (n_val ** (-alpha)) + b * (d_val ** (-beta)) + g * (n_val ** (-alpha)) * (d_val ** (-beta))
            )

        left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        fl, fr = loss_at(left), loss_at(right)
        for _ in range(84):
            if fl < fr:
                hi, right, fr = right, left, fl
                left = hi - ratio * (hi - lo)
                fl = loss_at(left)
            else:
                lo, left, fl = left, right, fr
                right = lo + ratio * (hi - lo)
                fr = loss_at(right)
        log_n = 0.5 * (lo + hi)
        n_opt = math.exp(log_n)
        d_opt = (total_compute - inf_cost * n_opt) / (training_flops_per_param_token * n_opt)
        return n_opt, d_opt, loss_at(log_n)

    opt_n, opt_d, opt_loss = solve_for_inf(inf_cost_per_param)
    chin_n, chin_d, chin_loss = solve_for_inf(0.0)
    return {
        "N": opt_n,
        "D": opt_d,
        "loss": opt_loss,
        "total_compute": float(total_compute),
        "train_compute": training_flops_per_param_token * opt_n * opt_d,
        "inference_compute": inf_cost_per_param * opt_n,
        "inference_tokens": float(inference_tokens),
        "tokens_per_param": opt_d / opt_n,
        "chinchilla_N": chin_n,
        "chinchilla_D": chin_d,
        "chinchilla_loss": chin_loss,
        "chinchilla_tokens_per_param": chin_d / chin_n,
        "overtraining_ratio": (opt_d / opt_n) / (chin_d / chin_n),
    }
