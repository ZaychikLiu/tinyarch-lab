"""CPU research fits for loss surfaces, downstream trajectories, and allocation.

Experimental extension to core ``tinyarch_lab.scaling`` modules (``isoflop``, ``mup``,
``batch_lr``, ``measurement_noise``, ``megatron_bridge``), sharing input
helpers from ``isoflop`` without altering core scaling-law contracts.
All inputs are observations supplied by the caller. Fits are descriptive and
the allocation methods use the stated analytical cost model. Identifiability
diagnostics concern the observed design and the local fitted Jacobian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .isoflop import _value

_JACOBIAN_RTOL = 1e-7


def _array(value, name, *, positive=False):
    array = np.asarray(value, dtype=np.float64)
    if not array.size or not np.all(np.isfinite(array)) or (positive and np.any(array <= 0)):
        raise ValueError(f"{name} must contain finite {'positive ' if positive else ''}values")
    return array


def _vectors(*inputs, minimum=1):
    arrays = [_array(value, name, positive=positive) for value, name, positive in inputs]
    if arrays[0].size < minimum or any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError(f"Expected aligned vectors with at least {minimum} observations")
    return arrays


def _columns(points, *aliases):
    points = list(points)
    return [np.asarray([_value(point, keys) for point in points], dtype=np.float64) for keys in aliases]


def _scalar_output(value):
    return float(value) if np.ndim(value) == 0 else value


def _rmse(residual):
    return float(np.sqrt(np.mean(np.square(residual))))


def _linear(design, target):
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Predictors are confounded on the observed design")
    return coefficients


def _least_squares(residual, seeds, lower, upper, *, iterations=130):
    """Small deterministic bounded least-squares fits without optional dependencies."""
    lower, upper = np.asarray(lower), np.asarray(upper)

    def jacobian(theta):
        steps = 1e-5 * np.maximum(1.0, np.abs(theta))
        perturbations = np.diag(steps)
        return np.column_stack(
            [(residual(theta + delta) - residual(theta - delta)) / (2 * h) for delta, h in zip(perturbations, steps)]
        )

    best: tuple[float, np.ndarray] | None = None
    for seed in seeds:
        theta = np.clip(seed, lower, upper)
        diff = residual(theta)
        cost = float(diff @ diff)
        damping = 1e-3
        for _ in range(iterations):
            jac = jacobian(theta)
            gradient = jac.T @ diff
            free = ~(((theta == lower) & (gradient > 0)) | ((theta == upper) & (gradient < 0)))
            if cost < 1e-25 or not np.any(free):
                break
            active_jac = jac[:, free]
            hessian = active_jac.T @ active_jac
            metric = np.diag(np.maximum(np.diag(hessian), 1e-12))
            delta = np.linalg.solve(hessian + damping * metric, -gradient[free])
            trial = theta.copy()
            trial[free] = np.clip(theta[free] + delta, lower[free], upper[free])
            trial_diff = residual(trial)
            trial_cost = float(trial_diff @ trial_diff)
            if trial_cost < cost:
                theta, diff = trial, trial_diff
                improvement, cost = cost - trial_cost, trial_cost
                damping = max(damping / 3.0, 1e-10)
                if improvement < 1e-16 * max(cost, 1.0):
                    break
            else:
                damping *= 10.0
                if damping > 1e10:
                    break
        if best is None or cost < best[0]:
            best = (cost, theta)
    assert best is not None
    _, theta = best
    jac = jacobian(theta)
    norms = np.linalg.norm(jac, axis=0)
    singular = np.linalg.svd(jac / np.maximum(norms, 1e-30), compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * _JACOBIAN_RTOL))
    return theta, rank


def _log_basis(log_n, exponent):
    # Centering and dividing by the exponent gives a continuous log-law limit.
    if abs(exponent) < 1e-8:
        return log_n
    return np.expm1(np.clip(exponent * log_n, -700, 700)) / exponent


def _stretch(log_n, theta):
    slope, intercept, exponent = theta
    return np.clip(intercept + slope * _log_basis(log_n, exponent), -60.0, 60.0)


def _stretch_seed(log_n, values):
    def solve(exponent):
        design = np.column_stack((_log_basis(log_n, exponent), np.ones_like(log_n)))
        slope, intercept = _linear(design, values)
        return _rmse(design @ [slope, intercept] - values), (slope, intercept, exponent)

    exponent = _bounded_minimum(lambda power: solve(power)[0], -1.5, 1.5)
    return solve(exponent)[1]


def _difference_log(log_b, a, log_d, log_ratio):
    return log_b - a * log_d + np.log(-np.expm1(-a * log_ratio))


def _bounded_minimum(function, low, high):
    """Locate all grid-resolved local minima and compare them with the endpoints."""
    if low >= high:
        return low
    grid = np.linspace(low, high, 129)
    scores = np.array([function(x) for x in grid])
    candidates = [(scores[0], low), (scores[-1], high)]
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for index in np.flatnonzero((scores[1:-1] < scores[:-2]) & (scores[1:-1] <= scores[2:])) + 1:
        left, right = grid[index - 1], grid[index + 1]
        for _ in range(56):
            mid_left = right - ratio * (right - left)
            mid_right = left + ratio * (right - left)
            if function(mid_left) < function(mid_right):
                right = mid_right
            else:
                left = mid_left
        best = (left + right) / 2.0
        candidates.append((function(best), best))
    return float(min(candidates)[1])


@dataclass
class _FarseerSurface:
    parameters: dict
    log_sizes: np.ndarray
    residuals: np.ndarray
    token_bounds: tuple[float, float]

    def __getitem__(self, key):
        return self.parameters[key]

    def data_parameters(self, N):
        n = _array(N, "N", positive=True)
        x = np.log(n) - self.parameters["log_N_ref"]
        return tuple(_scalar_output(np.exp(_stretch(x, self.parameters[key]))) for key in ("A", "B"))

    def predict(self, N, D):
        n = _array(N, "N", positive=True)
        d = _array(D, "D", positive=True)
        a, b = self.data_parameters(n)
        log_n = np.log(n)
        g = self.parameters["G"]
        baseline = (
            np.interp(log_n, self.log_sizes, self.residuals)
            if g is None
            else np.exp(_stretch(log_n - self.parameters["log_N_ref"], g))
        )
        return _scalar_output(baseline + b * np.exp(-a * np.log(d)))

    def optimal_allocation(self, compute, *, flops_per_param_token=6.0, n_bounds=None, d_bounds=None):
        """Minimize the fitted loss at C=kND within positive N and D bounds."""
        compute = float(_array(compute, "compute", positive=True))
        factor = float(_array(flops_per_param_token, "flops_per_param_token", positive=True))
        n_range = _array(np.exp(self.log_sizes[[0, -1]]) if n_bounds is None else n_bounds, "n_bounds", positive=True)
        d_range = _array(self.token_bounds if d_bounds is None else d_bounds, "d_bounds", positive=True)
        if n_range.shape != (2,) or d_range.shape != (2,) or n_range[0] > n_range[1] or d_range[0] > d_range[1]:
            raise ValueError("Expected ordered lower and upper bounds for N and D")
        log_product = math.log(compute) - math.log(factor)
        lo = max(math.log(n_range[0]), log_product - math.log(d_range[1]))
        hi = min(math.log(n_range[1]), log_product - math.log(d_range[0]))
        if lo > hi + 1e-12:
            raise ValueError("No feasible N and D at the requested compute budget")
        x = _bounded_minimum(lambda x: self.predict(math.exp(x), math.exp(log_product - x)), lo, hi)
        n, d = math.exp(x), math.exp(log_product - x)
        return {"C": compute, "N": n, "D": d, "tpp": d / n, "loss": self.predict(n, d)}


def fit_farseer_difference_surface(points, *, ratio=None, ratio_rtol=1e-5):
    """Fit Farseer §3 (2506.10972) to records (N, D, loss).

    Matched D and ratio*D pairs seed the within-N regression. Where those
    pairs lack coverage, use the exact difference formula at adjacent D.
    A and B depend exclusively on same-N contrasts. The G fit uses levels.
    """
    if ratio is None:
        ratio = math.sqrt(2.0)
    n, d, y = _columns(points, ("N", "params", "n"), ("D", "tokens", "d"), ("loss", "L"))
    n, d, y = _vectors((n, "N", True), (d, "D", True), (y, "loss", False), minimum=9)
    if not (math.isfinite(ratio) and ratio > 1.0 and math.isfinite(ratio_rtol) and ratio_rtol >= 0):
        raise ValueError("Require ratio > 1 and nonnegative finite ratio_rtol")
    sizes = np.unique(n)
    if sizes.size < 3:
        raise ValueError("Farseer needs at least three model sizes for stretched exponentials")
    logs = np.log(sizes)
    log_ref = float(np.mean(logs))
    pair_rows: list[tuple[Any, ...]] = []
    initial: list[np.ndarray] = []
    pair_kinds: list[str] = []
    for size in sizes:
        tokens = np.unique(d[n == size])
        losses = np.array([np.mean(y[(n == size) & (d == t)]) for t in tokens])
        left, right = np.where(np.isclose(tokens[None, :] / tokens[:, None], ratio, rtol=ratio_rtol, atol=0.0))
        valid = (right > left) & (losses[left] > losses[right])
        left, right = left[valid], right[valid]
        matched = np.unique(left).size >= 2
        if not matched:
            left = np.flatnonzero(np.diff(losses) < 0)
            right = left + 1
        if np.unique(left).size < 2:
            raise ValueError(f"Farseer needs two positive loss contrasts at N={size:g}")
        l_d = np.log(tokens[left])
        l_ratio = np.log(tokens[right]) - l_d
        l_diff = np.log(losses[left] - losses[right])
        slope, intercept = _linear(np.column_stack((-l_d, np.ones_like(l_d))), l_diff)
        a = float(np.clip(slope, 0.005, 2.0))
        b = intercept - math.log(-math.expm1(-a * math.log(ratio)))
        local, _ = _least_squares(
            lambda p, ld=l_d, lr=l_ratio, ldf=l_diff: _difference_log(p[1], math.exp(p[0]), ld, lr) - ldf,
            [(math.log(a), b), (math.log(0.2), float(np.mean(l_diff)) + 4.0)],
            [-12.0, -60.0],
            [2.0, 60.0],
        )
        initial.append(local)
        pair_kinds.append("matched" if matched else "adjacent")
        pair_rows.extend(zip(np.full(l_d.size, math.log(size) - log_ref), l_d, l_ratio, l_diff))
    x, l_d, l_ratio, l_diff = np.asarray(pair_rows).T
    initial_arr = np.asarray(initial)
    seed = np.r_[_stretch_seed(logs - log_ref, initial_arr[:, 0]), _stretch_seed(logs - log_ref, initial_arr[:, 1])]

    def diff(theta):
        a = np.exp(_stretch(x, theta[:3]))
        return _difference_log(_stretch(x, theta[3:]), a, l_d, l_ratio) - l_diff

    theta, rank = _least_squares(diff, [seed], [-50.0, -60.0, -2.0] * 2, [50.0, 60.0, 2.0] * 2)
    a = np.exp(_stretch(np.log(n) - log_ref, theta[:3]))
    b = np.exp(_stretch(np.log(n) - log_ref, theta[3:]))
    residual = y - b * np.exp(-a * np.log(d))
    g_levels = np.array([np.mean(residual[n == size]) for size in sizes])
    g = _stretch_seed(logs - log_ref, np.log(g_levels)) if np.all(g_levels > 0.0) else None
    params = {
        "A": theta[:3].tolist(),
        "B": theta[3:].tolist(),
        "G": g,
        "log_N_ref": log_ref,
        "difference_rmse": _rmse(diff(theta)),
        "difference_jacobian_rank": rank,
        "G_by_N": dict(zip(sizes.tolist(), g_levels.tolist())),
        "pair_modes": pair_kinds,
        "per_N_fits": [
            {"N": float(s), "A_N": float(np.exp(p[0])), "B_N": float(np.exp(p[1]))} for s, p in zip(sizes, initial)
        ],
    }
    fit = _FarseerSurface(params, logs, g_levels, (float(d.min()), float(d.max())))
    params["rmse"] = _rmse(fit.predict(n, d) - y)
    return fit


@dataclass
class _BrokenLaw:
    floor: float
    amplitude: float
    exponent: float
    log_reference: float
    breaks: tuple
    jacobian_rank: int
    identifiable: bool

    def predict(self, x):
        l_x = np.log(_array(x, "scale", positive=True))
        curve = -self.exponent * (l_x - self.log_reference)
        for center, change, width in self.breaks:
            curve -= change * width * np.logaddexp(0.0, (l_x - center) / width)
        return _scalar_output(self.floor + self.amplitude * np.exp(np.clip(curve, -100.0, 100.0)))

    def report(self):
        return {
            "E": self.floor,
            "a": self.amplitude,
            "b0": self.exponent,
            "log_x_ref": self.log_reference,
            "breaks": [{"d": math.exp(center), "b": change, "f": width} for center, change, width in self.breaks],
            "jacobian_rank": self.jacobian_rank,
            "identifiable": self.identifiable,
        }


def _fit_broken(x, y, breaks):
    l_x = np.log(x)
    scales = np.unique(l_x)
    count = 3 + 3 * breaks
    if scales.size < count or np.ptp(y) <= 0.0:
        raise ValueError(f"Broken law requires {count} distinct scales and varying targets")
    low, high = scales[[0, -1]]
    ref = float((low + high) / 2.0)
    span = high - low
    y_ref, y_scale = float(np.mean(y)), float(np.ptp(y))
    signal = (y - y_ref) / y_scale
    sign = -1.0 if np.dot(l_x - np.mean(l_x), signal) > 0.0 else 1.0

    def unpack(theta):
        if breaks == 0:
            return ()
        # Positive gaps on the log-scale remove transition label switching.
        # The final gap has fixed log-weight zero to remove softmax redundancy.
        weights = np.exp(np.r_[theta[3 : 3 + breaks], 0.0])
        gap = span / (20.0 * (breaks + 1))
        widths = gap + (span - (breaks + 1) * gap) * weights / weights.sum()
        centers = low + np.cumsum(widths)[:-1]
        return tuple(zip(centers, theta[3 + breaks : 3 + 2 * breaks], span * np.exp(theta[-breaks:])))

    def residual(theta):
        exponent = -theta[2] * (l_x - ref)
        for center, change, width in unpack(theta):
            exponent -= change * width * np.logaddexp(0.0, (l_x - center) / width)
        return theta[0] + sign * np.exp(np.clip(theta[1] + exponent, -80.0, 80.0)) - signal

    start = [float(-sign * 0.6), math.log(0.5), 0.3]
    seeds = []
    for b0, change, width in ((0.3, 0.25, 0.07), (0.0, 0.6, 0.04), (0.9, -0.4, 0.15), (0.15, 0.05, 0.12)):
        seeds.append(start[:2] + [b0] + [0.0] * breaks + [change] * breaks + [math.log(width)] * breaks)
    lower = [-50.0, -30.0, -5.0] + [-6.0] * breaks + [-6.0] * breaks + [-6.0] * breaks
    upper = [50.0, 10.0, 6.0] + [6.0] * breaks + [6.0] * breaks + [-0.69] * breaks
    if breaks == 0:
        lower[2] = 0.0
    theta, rank = _least_squares(residual, seeds, lower, upper)
    transitions = unpack(theta)
    segments = np.searchsorted([item[0] for item in transitions], scales)
    support = np.bincount(segments, minlength=breaks + 1)
    identifiable = (
        rank == count and bool(np.all(support >= 2)) and all(abs(change) * span >= 1e-3 for _, change, _ in transitions)
    )
    return _BrokenLaw(
        y_ref + y_scale * float(theta[0]),
        y_scale * sign * math.exp(theta[1]),
        float(theta[2]),
        ref,
        transitions,
        rank,
        identifiable,
    )


class BNSL_DownstreamExtrapolator:
    """Compare direct BNSL (2210.14891, 2512.08894) with a two-stage fit."""

    def __init__(self, *, n_breaks=1):
        if type(n_breaks) is not int or not 0 <= n_breaks <= 3:
            raise ValueError("n_breaks must be an integer from 0 through 3")
        self.n_breaks = n_breaks
        self.fit_result_ = None

    def fit(self, compute, scores, losses=None):
        arrays = [(compute, "compute", True), (scores, "scores", False)]
        if losses is not None:
            arrays.append((losses, "losses", True))
        c, y, *auxiliary = _vectors(*arrays, minimum=3 + 3 * self.n_breaks)
        direct = _fit_broken(c, y, self.n_breaks)
        loss_fit, score_coefs = None, None
        if auxiliary:
            loss = auxiliary[0]
            loss_fit = _fit_broken(c, loss, 0)
            score_coefs = _linear(np.column_stack((np.ones_like(loss), loss)), y)
        self._direct, self._loss, self._score_coefs = direct, loss_fit, score_coefs
        self._training = (c.copy(), y.copy(), auxiliary[0].copy() if auxiliary else None)
        self.fit_result_ = {
            "direct": direct.report(),
            "compute_to_loss": loss_fit.report() if loss_fit is not None else None,
            "loss_to_benchmark": score_coefs.tolist() if score_coefs is not None else None,
        }
        return self

    def predict(self, compute, *, path="direct"):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict")
        if path == "direct":
            return self._direct.predict(compute)
        if path == "via_loss" and self._loss is not None and self._score_coefs is not None:
            intercept, slope = self._score_coefs
            return _scalar_output(intercept + slope * self._loss.predict(compute))
        raise ValueError("path must be 'direct' or 'via_loss' with fitted losses")

    def rolling_holdout(self, compute=None, scores=None, losses=None, *, n_holdouts=3):
        """Train on strictly smaller compute levels, holding out whole levels."""
        if compute is None and scores is None and losses is None and self.fit_result_ is not None:
            compute, scores, losses = self._training
        arrays = [(compute, "compute", True), (scores, "scores", False)]
        if losses is not None:
            arrays.append((losses, "losses", True))
        c, y, *auxiliary = _vectors(*arrays)
        levels = np.unique(c)
        if type(n_holdouts) is not int or n_holdouts < 1 or levels.size - n_holdouts < 3 + 3 * self.n_breaks:
            raise ValueError("Not enough lower compute levels for the requested rolling holdouts")
        folds, direct_errors, indirect_errors = [], [], []
        for level in levels[-n_holdouts:]:
            train, test = c < level, c == level
            model = type(self)(n_breaks=self.n_breaks).fit(
                c[train], y[train], auxiliary[0][train] if auxiliary else None
            )
            prediction = model.predict(level)
            direct_errors.extend(prediction - y[test])
            fold = {
                "compute": float(level),
                "train_max_compute": float(c[train].max()),
                "actual": y[test].tolist(),
                "direct": prediction,
                "direct_identifiable": model._direct.identifiable,
            }
            if auxiliary:
                prediction = model.predict(level, path="via_loss")
                indirect_errors.extend(prediction - y[test])
                fold["via_loss"] = prediction
            folds.append(fold)
        return {
            "folds": folds,
            "direct_rmse": _rmse(direct_errors),
            "via_loss_rmse": _rmse(indirect_errors) if auxiliary else None,
        }

    def bootstrap_ci(
        self, compute, *, path="direct", blocks=None, block_size=2, n_bootstrap=100, confidence=0.95, seed=0
    ):
        """Percentile intervals for the fitted forecast using paired block resampling."""
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before bootstrap_ci")
        center = self.predict(compute, path=path)
        if type(n_bootstrap) is not int or n_bootstrap < 2 or not 0.0 < confidence < 1.0:
            raise ValueError("Require at least two resamples and confidence in (0,1)")
        c, y, loss = self._training
        rng = np.random.default_rng(seed)
        if blocks is None:
            levels = np.unique(c)
            if type(block_size) is not int or not 1 <= block_size < levels.size:
                raise ValueError("block_size must be smaller than the number of compute levels")
            groups = [
                np.flatnonzero(np.isin(c, levels[i : i + block_size])) for i in range(levels.size - block_size + 1)
            ]
            draw_count = math.ceil(levels.size / block_size)
        else:
            labels = np.asarray(blocks)
            if labels.shape != c.shape:
                raise ValueError("blocks must give one run or cluster label per observation")
            groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
            draw_count = len(groups)
            if draw_count < 2 or any(group.size == 0 for group in groups):
                raise ValueError("Bootstrap requires at least two nonempty clusters")
        samples = []
        for _ in range(n_bootstrap):
            sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=draw_count)])
            if np.unique(c[sample]).size < 3 + 3 * self.n_breaks or np.ptp(y[sample]) <= 0.0:
                continue
            sample_loss = loss[sample] if loss is not None else None
            if sample_loss is not None and np.ptp(sample_loss) <= 0.0:
                continue
            if path == "via_loss":
                assert sample_loss is not None
                # A rank-two score regression can still amplify roundoff when
                # the resampled losses barely vary relative to their level.
                design = np.column_stack((np.ones_like(sample_loss), sample_loss / sample_loss.max()))
                if np.linalg.cond(design) >= 1.0 / _JACOBIAN_RTOL:
                    continue
            try:
                model = type(self)(n_breaks=self.n_breaks).fit(c[sample], y[sample], sample_loss)
            except (ValueError, np.linalg.LinAlgError):
                continue
            fit = model._direct if path == "direct" else model._loss
            if fit.identifiable:
                prediction = model.predict(compute, path=path)
                if np.all(np.isfinite(prediction)):
                    samples.append(prediction)
        if len(samples) < 2:
            raise ValueError("Too few identifiable bootstrap designs")
        lo, hi = np.quantile(samples, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0], axis=0)
        return {
            "prediction": center,
            "lower": _scalar_output(lo),
            "upper": _scalar_output(hi),
            "n_successful": len(samples),
            "n_attempted": n_bootstrap,
        }


class LossToLoss_And_FLP:
    """Fit the shifted power (2502.12120) and optional FLP path (2410.08527)."""

    def __init__(self):
        self.fit_result_ = None

    def fit(
        self,
        source_loss,
        target_loss,
        *,
        compute=None,
        scores=None,
        chance_floor=None,
        source_floor=None,
        target_floor=None,
        terminal_mask=None,
    ):
        """Fit the shifted power in §3 and FLP using terminal compute-loss pairs."""
        x, y = _vectors(
            (source_loss, "source_loss", True),
            (target_loss, "target_loss", True),
            minimum=4 - int(source_floor is not None) - int(target_floor is not None),
        )
        if np.unique(x).size < 4 - int(source_floor is not None) - int(target_floor is not None) or np.ptp(y) <= 0.0:
            raise ValueError("Insufficient variation to identify the shifted power law")
        if any(
            floor is not None and not (math.isfinite(floor) and 0.0 <= floor < data.min())
            for floor, data in ((source_floor, x), (target_floor, y))
        ):
            raise ValueError("Fixed loss floors must be nonnegative and below all respective losses")
        x_scale, y_scale = float(np.max(x)), float(np.max(y))

        def unpack(theta):
            remaining = iter(theta[2:])
            fx = next(remaining) if source_floor is None else source_floor / x_scale
            fy = next(remaining) if target_floor is None else target_floor / y_scale
            return math.exp(theta[0]), math.exp(theta[1]), fx, fy

        def diff(theta):
            k, power, fx, fy = unpack(theta)
            return fy + k * np.maximum(x / x_scale - fx, 1e-15) ** power - y / y_scale

        maxima = [
            float(a.min()) * (1.0 - 1e-8) / scale
            for a, scale, floor in ((x, x_scale, source_floor), (y, y_scale, target_floor))
            if floor is None
        ]
        theta, rank = _least_squares(
            diff,
            [[0.0, math.log(p), *[f * m for m in maxima]] for f, p in ((0.2, 0.5), (0.5, 1.0), (0.7, 1.5), (0.9, 2.0))],
            [-30.0, -5.0, *[0.0] * len(maxima)],
            [30.0, 3.0, *maxima],
        )
        k, power, fx, fy = unpack(theta)
        shift = {
            "K": k * y_scale / x_scale**power,
            "kappa": power,
            "E_x": fx * x_scale,
            "E_y": fy * y_scale,
            "jacobian_rank": rank,
            "identifiable": rank == theta.size,
        }
        compute_fit, score_fit = None, None
        if compute is not None:
            c, _ = _vectors((compute, "compute", True), (x, "source_loss", True))
            mask = np.ones(x.size, dtype=bool) if terminal_mask is None else np.asarray(terminal_mask)
            if mask.dtype != np.bool_ or mask.shape != x.shape:
                raise ValueError("terminal_mask must be boolean with one entry per observation")
            compute_fit = _fit_broken(c[mask], x[mask], 0)
        elif terminal_mask is not None:
            raise ValueError("terminal_mask requires compute observations")
        if scores is not None:
            s, _ = _vectors((scores, "scores", False), (x, "source_loss", True))
            if chance_floor is not None and not math.isfinite(chance_floor):
                raise ValueError("chance_floor must be finite")
            valid = np.ones(x.size, dtype=bool) if chance_floor is None else s > chance_floor
            if np.unique(x[valid]).size < 2:
                raise ValueError("Need two distinct source losses above the chance floor")
            score_fit = _linear(np.column_stack((np.ones(valid.sum()), x[valid])), s[valid])
        elif chance_floor is not None:
            raise ValueError("chance_floor requires score observations")
        self._compute_fit, self._score_fit = compute_fit, score_fit
        self.fit_result_ = {
            "loss_to_loss": shift,
            "compute_to_loss": compute_fit.report() if compute_fit else None,
            "loss_to_score": score_fit.tolist() if score_fit is not None else None,
        }
        return self

    def predict_loss(self, source_loss):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict_loss")
        x = _array(source_loss, "source_loss", positive=True)
        params = self.fit_result_["loss_to_loss"]
        if np.any(x < params["E_x"]):
            raise ValueError("source_loss cannot fall below the fitted source floor")
        return _scalar_output(params["E_y"] + params["K"] * (x - params["E_x"]) ** params["kappa"])

    def predict_score(self, source_loss):
        if self.fit_result_ is None or self._score_fit is None:
            raise RuntimeError("Fit using scores before predict_score")
        intercept, slope = self._score_fit
        return _scalar_output(intercept + slope * _array(source_loss, "source_loss", positive=True))

    def predict(self, compute):
        if self.fit_result_ is None or self._compute_fit is None:
            raise RuntimeError("Fit using compute before predict")
        return self.predict_score(self._compute_fit.predict(compute))


class NeuNeu_TokenProbForecast:
    """CPU conditional quantile MLP inspired by NeuNeu (arXiv:2601.19831).

    Use an aligned probability vector and observed score prefix for each run.
    Callers supply held-out runs for evaluation. This uses a compact full-batch
    model in place of the paper's large token projection and recurrent encoder.
    """

    def __init__(
        self, *, quantiles=(0.1, 0.25, 0.5, 0.75, 0.9), hidden_size=24, epochs=240, learning_rate=0.025, seed=0
    ):
        self.quantiles = _array(quantiles, "quantiles")
        if (
            self.quantiles.ndim != 1
            or np.any(self.quantiles <= 0.0)
            or np.any(self.quantiles >= 1.0)
            or np.any(np.diff(self.quantiles) <= 0.0)
        ):
            raise ValueError("quantiles must be strictly increasing in (0,1)")
        if (
            type(hidden_size) is not int
            or hidden_size < 1
            or type(epochs) is not int
            or epochs < 1
            or not math.isfinite(learning_rate)
            or learning_rate <= 0.0
        ):
            raise ValueError("Require positive hidden_size, epochs, and learning_rate")
        self.hidden_size, self.epochs, self.learning_rate = hidden_size, epochs, learning_rate
        self.seed = seed
        self.fit_result_ = None

    @staticmethod
    def _features(token_nll, observed_prefix):
        nll = _array(token_nll, "token_nll")
        if nll.ndim != 2 or np.any(nll < 0.0):
            raise ValueError("token_nll must be [runs, aligned tokens] with nonnegative NLL")
        prefix = np.asarray(observed_prefix, dtype=np.float64)
        if prefix.ndim == 1:
            prefix = prefix[:, None]
        if (
            prefix.ndim != 2
            or prefix.shape[0] != nll.shape[0]
            or np.any(~np.isfinite(prefix))
            or np.any((prefix < 0.0) | (prefix > 1.0))
        ):
            raise ValueError("observed_prefix must be [runs, checkpoints] with scores in [0,1]")
        probabilities = np.exp(-nll)
        return np.column_stack((probabilities, probabilities.mean(axis=1), probabilities.std(axis=1), prefix))

    def fit(self, token_nll, observed_prefix, targets):
        import torch

        features = self._features(token_nll, observed_prefix)
        y = _array(targets, "targets")
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape[0] != features.shape[0] or y.shape[0] < 2 or np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("targets must be [runs, future checkpoints] with scores in [0,1]")
        center = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 0.05)
        x = torch.from_numpy((features - center) / scale)
        y_tensor = torch.from_numpy(y)
        tau = torch.from_numpy(self.quantiles)
        rng = np.random.default_rng(self.seed)
        shapes = [
            (x.shape[1], self.hidden_size),
            (self.hidden_size,),
            (self.hidden_size, y.shape[1] * tau.numel()),
            (y.shape[1] * tau.numel(),),
        ]
        params = [
            torch.tensor(
                rng.normal(0.0, 1.0 / math.sqrt(shape[0]), shape) if len(shape) == 2 else np.zeros(shape),
                requires_grad=True,
            )
            for shape in shapes
        ]
        optimizer = torch.optim.Adam(params, lr=self.learning_rate)
        for _ in range(self.epochs):
            hidden = torch.tanh(x @ params[0] + params[1])
            logits = (hidden @ params[2] + params[3]).reshape(y.shape[0], y.shape[1], -1)
            prediction = torch.sort(torch.sigmoid(logits), dim=-1).values
            error = y_tensor[..., None] - prediction
            objective = torch.maximum(tau * error, (tau - 1.0) * error).mean()
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        self._weights = tuple(p.detach().clone() for p in params)
        self._center, self._scale, self._horizons = center, scale, y.shape[1]
        self._token_count = np.shape(token_nll)[1]
        self.fit_result_ = {"quantiles": self.quantiles.tolist(), "horizons": self._horizons}
        error = y[..., None] - self._predict(features)
        self.fit_result_["pinball"] = float(np.maximum(self.quantiles * error, (self.quantiles - 1.0) * error).mean())
        return self

    def _predict(self, features):
        import torch

        w, b, v, c = self._weights
        with torch.no_grad():
            x = torch.from_numpy((features - self._center) / self._scale)
            hidden = torch.tanh(x @ w + b)
            logits = (hidden @ v + c).reshape(features.shape[0], self._horizons, -1)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("NeuNeu forecast produced nonfinite logits")
            return torch.sort(torch.sigmoid(logits), dim=-1).values.numpy()

    def predict(self, token_nll, observed_prefix):
        """Return [runs, horizons, quantiles], dropping a single horizon axis."""
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict")
        features = self._features(token_nll, observed_prefix)
        if features.shape[1] != self._center.size or np.shape(token_nll)[1] != self._token_count:
            raise ValueError("Token and observed prefix lengths must match the fitted lengths")
        predictions = self._predict(features)
        return predictions[:, 0] if self._horizons == 1 else predictions


@dataclass
class _RoleNormScaling:
    curves: dict
    runs: list[dict]

    def __getitem__(self, key):
        return {"curves": self.curves, "runs": self.runs}[key]

    def predict(self, role, progress, initial, final, *, tpp=None, modality=None):
        x = _array(progress, "progress")
        if np.any((x < 0.0) | (x > 1.0)):
            raise ValueError("progress must lie in [0,1]")
        initial, final = float(initial), float(final)
        if not all(math.isfinite(v) and v >= 0.0 for v in (initial, final)):
            raise ValueError("initial and final norms must be finite and nonnegative")
        key = (role, tpp, modality)
        curve = self.curves.get(key)
        if curve is None:
            raise ValueError(f"No fitted role, TPP, and modality group for {key!r}")
        if curve["n_nonzero"] == 0 and initial != final:
            raise ValueError("A zero-span-only group cannot predict a nonzero endpoint span")
        result = initial + (final - initial) * np.interp(x, curve["progress"], curve["phi"])
        return _scalar_output(result)


def fit_universal_role_norm_scaling(runs, *, n_grid=101, span_atol=0.0):
    """Fit (norm - initial)/(final - initial) by role, TPP, and modality.

    Normalization follows Eq. 5.2 of arXiv:2611.35517.
    Each record supplies role, steps starting at zero, norms, optional tpp and
    optional modality. Zero span gives a constant endpoint reconstruction,
    and reconstruction error still captures any interior movement.
    """
    if type(n_grid) is not int or n_grid < 3 or not math.isfinite(span_atol) or span_atol < 0.0:
        raise ValueError("Require n_grid >= 3 and finite nonnegative span_atol")
    runs = list(runs)
    if not runs:
        raise ValueError("At least one role-norm trajectory is required")
    grid = np.linspace(0.0, 1.0, n_grid)
    grouped: dict[tuple[str, float | None, str | None], list[np.ndarray]] = {}
    records: list[dict[str, Any]] = []
    for run in runs:
        role, tpp, modality = run["role"], run.get("tpp"), run.get("modality")
        if not isinstance(role, str) or not role or (tpp is not None and not (math.isfinite(tpp) and tpp > 0.0)):
            raise ValueError("Require a nonempty role and positive finite TPP when supplied")
        if modality is not None and (not isinstance(modality, str) or not modality):
            raise ValueError("modality must be a nonempty string when supplied")
        steps, norms = _vectors((run["steps"], "steps", False), (run["norms"], "norms", False), minimum=2)
        if steps[0] != 0.0 or np.any(np.diff(steps) <= 0.0) or np.any(norms < 0.0):
            raise ValueError("Steps must increase from zero and norms must be nonnegative")
        begin, end = float(norms[0]), float(norms[-1])
        span = end - begin
        group = grouped.setdefault((role, tpp, modality), [])
        progress = steps / steps[-1]
        normalized = None if abs(span) <= span_atol else (norms - begin) / span
        if normalized is not None:
            group.append(np.interp(grid, progress, normalized))
        records.append(
            {
                **run,
                "role": role,
                "tpp": tpp,
                "modality": modality,
                "initial": begin,
                "final": end,
                "span": span,
                "progress": progress.tolist(),
                "observed": norms.tolist(),
                "normalized": None if normalized is None else normalized.tolist(),
            }
        )
    curves: dict[tuple[str, float | None, str | None], dict[str, Any]] = {
        key: {
            "progress": grid.tolist(),
            "phi": np.mean(profiles, axis=0).tolist() if profiles else grid.tolist(),
            "n_nonzero": len(profiles),
        }
        for key, profiles in grouped.items()
    }
    fit = _RoleNormScaling(curves, records)
    for record in records:
        if record["normalized"] is None:
            reconstructed = record["initial"] + record["span"] * np.asarray(record["progress"])
        else:
            reconstructed = fit.predict(
                record["role"],
                record["progress"],
                record["initial"],
                record["final"],
                tpp=record["tpp"],
                modality=record["modality"],
            )
        record["reconstructed"] = reconstructed.tolist()
        record["rmse"] = _rmse(reconstructed - record["observed"])
    return fit


def gaussian_measurement_noise_info(var_y, var_u, var_meas, *, y=None, observed=None):
    """Scalar Gaussian channel I(Y; Y+U+measurement noise), in nats (2503.02726).

    Variances can broadcast over noise conditions. Optional paired samples
    provide the Gaussian plug-in MI from Pearson correlation for one condition.
    """
    y_var, u_var, meas_var = [
        _array(v, name) for v, name in ((var_y, "var_y"), (var_u, "var_u"), (var_meas, "var_meas"))
    ]
    if np.any(y_var < 0.0) or np.any(u_var < 0.0) or np.any(meas_var < 0.0):
        raise ValueError("Variances must be nonnegative")
    signal, nuisance, measurement = np.broadcast_arrays(y_var, u_var, meas_var)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_noise = np.logaddexp(np.log(nuisance), np.log(measurement))
        log_snr = np.log(signal) - log_noise
        theory = np.where(signal == 0.0, 0.0, 0.5 * np.logaddexp(0.0, log_snr))
    empirical = None
    if y is not None or observed is not None:
        a, b = _vectors((y, "y", False), (observed, "observed", False), minimum=3)
        if np.all(a == a[0]) or np.all(b == b[0]):
            empirical = 0.0
        else:
            # Pearson correlation is scale invariant. Normalize before centering
            # to keep the covariance products within FP64's representable range.
            a = a / np.max(np.abs(a))
            b = b / np.max(np.abs(b))
            rho_sq = min(float(np.corrcoef(a, b)[0, 1]) ** 2, 1.0)
            empirical = -0.5 * math.log1p(-rho_sq) if rho_sq < 1.0 else math.inf
    return {"theoretical_mi": _scalar_output(theory), "empirical_mi": empirical}


class SelectiveRepetitionDoseLaw:
    """Log-Gaussian harm curve at fixed budget and repeated fraction (2606.24998).

    Fit each training mixture or allocation separately. Domain validation can
    select a beneficial dose in 2608.14071, a different outcome from peak harm.
    """

    def __init__(self):
        self.fit_result_ = None

    def fit(self, repeats, losses=None, *, fresh_tokens=None, fresh_losses=None):
        if losses is None:
            repeats, losses = _columns(repeats, ("R", "repeats", "repeat_count"), ("loss", "L"))
        r, y = _vectors((repeats, "repeats", True), (losses, "losses", False), minimum=4)
        x = np.log(r)
        if np.any(r < 1.0) or np.unique(x).size < 4 or np.ptp(y) <= 0.0:
            raise ValueError("Need four distinct repeat counts >= 1 and varying validation losses")
        lo, hi = float(x.min()), float(x.max())
        ref, span = float(y.min()), float(np.ptp(y))
        target = (y - ref) / span

        def gaussian(theta):
            baseline, amplitude, center, log_width = theta
            return baseline + amplitude * np.exp(-0.5 * ((x - center) * math.exp(-log_width)) ** 2)

        theta, rank = _least_squares(
            lambda p: gaussian(p) - target,
            [
                [0.0, 1.0, center, math.log((hi - lo) / 4.0)]
                for center in (x[np.argmax(y)], lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo))
            ],
            [-10.0, 0.0, lo, math.log((hi - lo) / 100.0)],
            [1.0, 30.0, hi, math.log(hi - lo) + 2.0],
        )
        base, amp, center, log_width = theta
        fresh = None
        if fresh_tokens is not None or fresh_losses is not None:
            tokens, losses = _vectors(
                (fresh_tokens, "fresh_tokens", True), (fresh_losses, "fresh_losses", True), minimum=3
            )
            fresh = _fit_broken(tokens, losses, 0)
            if fresh.amplitude <= 0.0 or fresh.exponent <= 0.0:
                raise ValueError("Fresh-token reference must describe decreasing loss with more tokens")
        peak = math.exp(center)
        counts = np.unique(r)
        interior = (
            rank == 4 and amp > 1e-5 and counts[0] < peak < counts[-1] and np.any(counts[1:-1] == r[np.argmax(y)])
        )
        self._fresh = fresh
        self.fit_result_ = {
            "baseline": float(ref + span * base),
            "amplitude": float(span * amp),
            "peak_repeats": peak,
            "log_width": float(math.exp(log_width)),
            "interior_harm_peak": bool(interior),
            "jacobian_rank": rank,
            "rmse": _rmse((gaussian(theta) - target) * span),
        }
        return self

    def predict(self, repeats):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict")
        r = _array(repeats, "repeats", positive=True)
        if np.any(r < 1.0):
            raise ValueError("repeats must be >= 1")
        p = self.fit_result_
        return _scalar_output(
            p["baseline"] + p["amplitude"] * np.exp(-0.5 * (np.log(r / p["peak_repeats"]) / p["log_width"]) ** 2)
        )

    def fresh_token_exchange(self, repeats, total_tokens):
        """Invert a fitted no-repetition reference in token units, at fixed model size."""
        if self.fit_result_ is None or self._fresh is None:
            raise RuntimeError("Fit using fresh-token reference observations first")
        total = _array(total_tokens, "total_tokens", positive=True)
        excess = np.asarray(self.predict(repeats)) - self._fresh.floor
        if np.any(excess <= 0.0):
            raise ValueError("Predicted repeated loss is below the fitted fresh-token reference floor")
        equivalent = np.exp(
            self._fresh.log_reference + (math.log(self._fresh.amplitude) - np.log(excess)) / self._fresh.exponent
        )
        return {
            "fresh_equivalent_tokens": _scalar_output(equivalent),
            "equivalent_fraction": _scalar_output(equivalent / total),
            "fresh_tokens_lost": _scalar_output(total - equivalent),
        }


def _sum_fit(y, n_terms, n_exponents, terms, *, floor_sign):
    """Fit an offset plus positively weighted decay terms in scaled loss units."""
    scale = float(np.ptp(y))
    if scale <= 0.0:
        raise ValueError("Loss must vary to fit a scaling surface")
    reference = float(y.min())
    target = (y - reference) / scale

    def prediction(theta):
        amplitudes = np.exp(theta[1 : 1 + n_terms])
        features = terms(np.exp(theta[1 + n_terms :]))
        return theta[0] + np.sum(np.asarray(features).T * amplitudes, axis=-1)

    floor_limit = -reference / scale
    lower_floor = floor_limit if floor_sign == 1 else -np.inf
    upper_floor = floor_limit if floor_sign == -1 else np.inf
    seeds = [
        [min(float(np.mean(target)), upper_floor) - 0.2, *[math.log(0.3)] * n_terms, *[math.log(e)] * n_exponents]
        for e in (0.12, 0.35, 0.75, 1.5)
    ]
    theta, rank = _least_squares(
        lambda t: prediction(t) - target,
        seeds,
        [lower_floor, *[-35.0] * n_terms, *[-6.0] * n_exponents],
        [upper_floor, *[15.0] * n_terms, *[3.0] * n_exponents],
    )
    values = np.r_[reference + theta[0] * scale, scale * np.exp(theta[1 : 1 + n_terms]), np.exp(theta[1 + n_terms :])]
    return values, rank, _rmse((prediction(theta) - target) * scale)


class SMELT_MoEScaling:
    """Equation 2 of arXiv:2609.01343, fitted independently per architecture."""

    def __init__(self):
        self.fit_result_ = None

    def fit(self, F, S=None, D=None, losses=None):
        if S is None and D is None and losses is None:
            F, S, D, losses = _columns(F, ("F", "flops_per_token"), ("S", "sparsity"), ("D", "tokens"), ("loss", "L"))
        f, s, d, y = _vectors((F, "F", True), (S, "S", False), (D, "D", True), (losses, "losses", True), minimum=6)
        if np.any((s < 0.0) | (s >= 1.0)):
            raise ValueError("Compute-equivalent sparsity must lie in [0,1)")
        x, active, z = np.log(f), np.log1p(-s), np.log(d)
        references = np.array([x.mean(), active.mean(), z.mean()])
        x, active, z = np.array([x, active, z]) - references[:, None]
        _linear(np.column_stack((np.ones(y.size), x, active, z)), y)

        def terms(exponents):
            a, b, c = exponents
            return np.exp(np.clip([b * active - a * x, -c * z], -100.0, 100.0))

        values, rank, rmse = _sum_fit(y, 2, 3, terms, floor_sign=1)
        floor, capacity, data, a, b, c = values
        a_raw = capacity * math.exp(a * references[0] - b * references[1])
        k_raw = data * math.exp(c * references[2])
        self._references, self._scaled = references, values
        self.fit_result_ = {
            "E": floor,
            "A": a_raw,
            "K": k_raw,
            "a": a,
            "b": b,
            "c": c,
            "rmse": rmse,
            "jacobian_rank": rank,
            "identifiable": rank == 6,
        }
        return self

    def predict(self, F, S, D):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict")
        f, s, d = _array(F, "F", positive=True), _array(S, "S"), _array(D, "D", positive=True)
        if np.any((s < 0.0) | (s >= 1.0)):
            raise ValueError("Compute-equivalent sparsity must lie in [0,1)")
        lf, ls, ld = self._references
        floor, capacity, data, a, b, c = self._scaled
        return _scalar_output(
            floor
            + capacity * np.exp(b * (np.log1p(-s) - ls) - a * (np.log(f) - lf))
            + data * np.exp(-c * (np.log(d) - ld))
        )

    def optimal_allocation(self, compute, sparsity):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before optimal_allocation")
        compute, sparsity = float(compute), float(sparsity)
        if not (math.isfinite(compute) and compute > 0.0 and 0.0 <= sparsity < 1.0):
            raise ValueError("Require compute > 0 and sparsity in [0,1)")
        lf, ls, ld = self._references
        _, capacity, data, a, b, c = self._scaled
        log_compute = math.log(compute)
        log_f = (
            math.log(a * capacity / (c * data)) + b * (math.log1p(-sparsity) - ls) + a * lf + c * (log_compute - ld)
        ) / (a + c)
        f, d = math.exp(log_f), math.exp(log_compute - log_f)
        return {"C": compute, "F": f, "D": d, "S": sparsity, "loss": self.predict(f, sparsity, d)}


class StepLaw_LRSurface:
    """Fit Step Law Eq. 7 (2503.04715) and summarize measured sweep plateaus."""

    def __init__(self):
        self.fit_result_ = None

    def fit(self, N, D=None, optimal_lr=None, *, losses=None, regret_tolerance=0.01):
        if D is None and optimal_lr is None:
            points = list(N)
            N, D, optimal_lr = _columns(points, ("N", "params"), ("D", "tokens"), ("optimal_lr", "lr", "eta"))
            if points and any("loss" in p or "L" in p for p in points):
                (losses,) = _columns(points, ("loss", "L"))
        n, d, lr = _vectors((N, "N", True), (D, "D", True), (optimal_lr, "lr", True), minimum=3)
        if not math.isfinite(regret_tolerance) or regret_tolerance < 0.0:
            raise ValueError("regret_tolerance must be finite and nonnegative")
        sweeps = []
        if losses is not None:
            y, _ = _vectors((losses, "losses", False), (lr, "lr", True))
            data = []
            for n_i, d_i in np.unique(np.column_stack((n, d)), axis=0):
                group = (n == n_i) & (d == d_i)
                rates = np.unique(lr[group])
                if rates.size < 3:
                    raise ValueError("Each learning-rate sweep needs at least three distinct rates")
                values = np.array([y[group & (lr == lr_i)].mean() for lr_i in rates])
                best = int(np.argmin(values))
                # Select the measured minimum and its contiguous low-regret neighborhood.
                low, high = best, best
                while low and values[low - 1] <= values[best] + regret_tolerance:
                    low -= 1
                while high + 1 < rates.size and values[high + 1] <= values[best] + regret_tolerance:
                    high += 1
                data.append((n_i, d_i, rates[best]))
                sweeps.append((float(n_i), float(d_i), rates, values, low, high, best))
            n, d, lr = np.asarray(data).T
        x = np.column_stack((np.ones(n.size), np.log(n), np.log(d)))
        beta = _linear(x, np.log(lr))
        self._coef, self._sweeps = beta, sweeps
        self.fit_result_ = {
            "a": float(beta[0]),
            "b": float(beta[1]),
            "c": float(beta[2]),
            "log_lr_rmse": _rmse(x @ beta - np.log(lr)),
            "regret_tolerance": regret_tolerance,
        }
        self.fit_result_["sweep_regret"] = [self.plateau_regret(a, b) for a, b, *_ in sweeps]
        return self

    def predict(self, N, D):
        if self.fit_result_ is None:
            raise RuntimeError("Call fit before predict")
        a, b, c = self._coef
        return _scalar_output(
            np.exp(a + b * np.log(_array(N, "N", positive=True)) + c * np.log(_array(D, "D", positive=True)))
        )

    def plateau_regret(self, N, D, learning_rate=None):
        """Interpolate observed regret only within the measured LR range."""
        if self.fit_result_ is None:
            raise RuntimeError("Fit using LR sweeps before plateau_regret")
        match = next((sweep for sweep in self._sweeps if sweep[0] == N and sweep[1] == D), None)
        if match is None:
            raise ValueError("Plateau regret requires a measured sweep at the requested N and D")
        _, _, rates, losses, lo, hi, best = match
        lr = self.predict(N, D) if learning_rate is None else float(learning_rate)
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        tolerance = 16.0 * np.finfo(np.float64).eps
        inside = rates[0] * (1.0 - tolerance) <= lr <= rates[-1] * (1.0 + tolerance)
        in_plateau = rates[lo] * (1.0 - tolerance) <= lr <= rates[hi] * (1.0 + tolerance)
        regret = float(np.interp(math.log(lr), np.log(rates), losses) - losses[best]) if inside else None
        return {
            "N": N,
            "D": D,
            "lr": lr,
            "plateau": [float(rates[lo]), float(rates[hi])],
            "in_plateau": bool(in_plateau),
            "regret": regret,
            "minimum_at_boundary": bool(best == 0 or best == rates.size - 1),
        }


@dataclass
class _VocabularyLaw:
    parameters: dict
    compression: tuple
    vocab_bounds: tuple | None

    def __getitem__(self, key):
        return self.parameters[key]

    def tokens_per_character(self, vocabulary):
        v = _array(vocabulary, "vocabulary", positive=True)
        a, b, c = self.compression
        log_v = np.log(v)
        if a > 0.0:
            log_v = np.minimum(log_v, min(math.log(200_000), -b / (2 * a)))
        ratio = (a * log_v + b) * log_v + c
        if np.any(ratio <= 0.0) or np.any(ratio > 1.0):
            raise ValueError("Tokenizer compression law is outside its physical range")
        return _scalar_output(ratio)

    def predict(self, non_vocab_params, vocab_params, tokens):
        n = _array(non_vocab_params, "non_vocab_params", positive=True)
        v = _array(vocab_params, "vocab_params", positive=True)
        d = _array(tokens, "tokens", positive=True)
        p = self.parameters
        return _scalar_output(
            -p["E"] + p["A1"] * n ** (-p["alpha1"]) + p["A2"] * v ** (-p["alpha2"]) + p["B"] * d ** (-p["beta"])
        )

    def optimal_vocabulary(self, compute, non_vocab_params, embedding_dim, *, vocab_bounds=None):
        """Allocate integral vocabulary size at fixed C, N_nonvocab, and embedding size."""
        c, n, width = (
            float(_array(a, name, positive=True))
            for a, name in (
                (compute, "compute"),
                (non_vocab_params, "non_vocab_params"),
                (embedding_dim, "embedding_dim"),
            )
        )
        limits = self.vocab_bounds if vocab_bounds is None else vocab_bounds
        if limits is None:
            raise ValueError("Provide vocab_bounds when vocabulary sizes were absent from the fit")
        low, high = _array(limits, "vocab_bounds", positive=True)
        lo, hi = math.ceil(low), math.floor(high)
        if lo > hi:
            raise ValueError("vocab_bounds must include an integer vocabulary size")

        def tokens(vocab):
            return c / (6.0 * (n + vocab * width))

        def loss(vocab):
            return self.predict(n, vocab * width, tokens(vocab))

        p = self.parameters
        alpha, beta = p["alpha2"], p["beta"]
        data_factor = math.log(beta) + math.log(p["B"]) + beta * (math.log(6.0) - math.log(c))
        vocab_factor = math.log(alpha) + math.log(p["A2"])
        # The ratio of the positive data-cost slope to the absolute
        # vocabulary-benefit slope grows strictly with vocabulary size.
        # Bracket their crossing and compare the two neighboring integers.
        while hi - lo > 1:
            mid = (lo + hi) // 2
            v_params = mid * width
            data_slope = data_factor + (beta - 1.0) * math.log(n + v_params)
            vocab_slope = vocab_factor - (alpha + 1.0) * math.log(v_params)
            if data_slope < vocab_slope:
                lo = mid
            else:
                hi = mid
        vocab = min((lo, hi), key=loss)
        d = tokens(vocab)
        return {"V": vocab, "D": d, "H": d / self.tokens_per_character(vocab), "loss": loss(vocab)}


def fit_vocabulary_capacity_law(points, *, shared_exponent=True, compression=(0.0064, -0.1581, 1.2047)):
    """Fit vocabulary Approach 3 (2407.13623) to unigram-normalized loss.

    Required fields are N_nv and loss, plus either N_v or V and embedding_dim,
    and either D or H together with V. Compression can be corpus-calibrated.
    """
    points = list(points)
    coeff = tuple(_array(compression, "compression"))
    if len(coeff) != 3:
        raise ValueError("compression must provide three log-quadratic coefficients")
    law = _VocabularyLaw({}, coeff, None)
    n, y = _columns(points, ("N_nv", "non_vocab_params"), ("loss", "normalized_loss", "L"))
    vocab, vocab_params, data = [], [], []
    for point in points:
        size = next((point[k] for k in ("V", "vocab_size") if k in point), None)
        if size is not None:
            size = float(_array(size, "vocabulary", positive=True))
            vocab.append(size)
        if "N_v" in point or "vocab_params" in point:
            vocab_params.append(_value(point, ("N_v", "vocab_params")))
        else:
            if size is None:
                raise ValueError("Each record requires N_v or V and embedding_dim")
            vocab_params.append(size * _value(point, ("embedding_dim", "width")))
        if "D" in point or "tokens" in point:
            data.append(_value(point, ("D", "tokens")))
        else:
            if size is None:
                raise ValueError("Character counts require a vocabulary size")
            data.append(_value(point, ("H", "characters")) * law.tokens_per_character(size))
    count = 6 + int(not shared_exponent)
    n, v, d, y = _vectors(
        (n, "N_nv", True), (vocab_params, "N_v", True), (data, "D", True), (y, "loss", False), minimum=count
    )
    coords = np.log(np.stack((n, v, d)))
    refs = coords.mean(axis=1)
    x = coords - refs[:, None]
    _linear(np.column_stack((np.ones(y.size), x.T)), y)

    def terms(exponents):
        rates = exponents[[0, 1, 0]] if shared_exponent else exponents
        return np.exp(np.clip(-rates[:, None] * x, -100.0, 100.0))

    values, rank, rmse = _sum_fit(y, 3, count - 4, terms, floor_sign=-1)
    floor, a1, a2, b, alpha1, alpha2 = values[:6]
    beta = float(alpha1 if shared_exponent else values[-1])
    raw = [amp * math.exp(rate * ref) for amp, rate, ref in zip((a1, a2, b), (alpha1, alpha2, beta), refs)]
    law.parameters = {
        "E": -float(floor),
        "A1": raw[0],
        "A2": raw[1],
        "B": raw[2],
        "alpha1": float(alpha1),
        "alpha2": float(alpha2),
        "beta": beta,
        "jacobian_rank": rank,
        "identifiable": rank == count,
        "rmse": rmse,
    }
    law.vocab_bounds = (min(vocab), max(vocab)) if vocab else None
    return law


@dataclass
class _ParcaeLifetimeLaw:
    parameters: dict
    train_bounds: tuple
    inference_bounds: tuple

    def __getitem__(self, key):
        return self.parameters[key]

    def predict(self, effective_params, tokens, train_recurrence, inference_recurrence):
        n = _array(effective_params, "effective_params", positive=True)
        d = _array(tokens, "tokens", positive=True)
        mu = _array(train_recurrence, "train_recurrence", positive=True)
        t = _array(inference_recurrence, "inference_recurrence", positive=True)
        p = self.parameters
        return _scalar_output(
            p["E"] + p["X"] * n ** (-p["x"]) + p["Y"] * d ** (-p["y"]) + p["Z"] * np.exp(-p["z"] * t / mu)
        )

    def optimal_allocation(
        self,
        compute,
        inference_tokens,
        *,
        loop_params,
        fixed_params,
        train_bounds=None,
        inference_bounds=None,
        min_train_tokens=1.0,
        train_flops_factor=6.0,
        inference_flops_factor=2.0,
    ):
        """Choose train recurrence, data, and integral inference loops at a lifetime budget."""
        c, volume, loop, fixed, floor, train_k, inference_k = (
            float(_array(v, key))
            for v, key in (
                (compute, "compute"),
                (inference_tokens, "inference_tokens"),
                (loop_params, "loop_params"),
                (fixed_params, "fixed_params"),
                (min_train_tokens, "min_train_tokens"),
                (train_flops_factor, "train_flops_factor"),
                (inference_flops_factor, "inference_flops_factor"),
            )
        )
        if not (min(c, loop, floor, train_k, inference_k) > 0.0 and min(volume, fixed) >= 0.0):
            raise ValueError("Require positive budget, loop parameters, token floor and FLOP factors")
        mu_lo, mu_hi = _array(
            self.train_bounds if train_bounds is None else train_bounds, "train_bounds", positive=True
        )
        t_lo, t_hi = _array(
            self.inference_bounds if inference_bounds is None else inference_bounds, "inference_bounds", positive=True
        )
        if mu_lo > mu_hi or math.ceil(t_lo) > math.floor(t_hi):
            raise ValueError("Expected ordered train bounds and a nonempty integral inference range")
        if volume > 0.0:
            t_hi = min(t_hi, ((c - train_k * (fixed + loop * mu_lo) * floor) / (volume * inference_k) - fixed) / loop)
        if math.ceil(t_lo) > math.floor(t_hi + 1e-12):
            raise ValueError("Lifetime budget is infeasible under the recurrence and data bounds")
        decisions = []
        for t in range(math.ceil(t_lo), math.floor(t_hi + 1e-12) + 1):
            infer = inference_k * (fixed + loop * t) * volume
            hi = min(mu_hi, ((c - infer) / (train_k * floor) - fixed) / loop)
            if hi + 1e-12 < mu_lo:
                continue

            def evaluate(mu, infer_cost=infer, inf_t=t):
                n = fixed + loop * mu
                d = (c - infer_cost) / (train_k * n)
                return self.predict(n, d, mu, inf_t)

            mu = _bounded_minimum(evaluate, mu_lo, hi)
            tokens = (c - infer) / (train_k * (fixed + loop * mu))
            decisions.append(
                {
                    "loss": evaluate(mu),
                    "train_recurrence": mu,
                    "inference_recurrence": t,
                    "D": tokens,
                    "train_compute": c - infer,
                    "inference_compute": infer,
                }
            )
        if not decisions:
            raise ValueError("Lifetime budget is infeasible under the recurrence and data bounds")
        return min(decisions, key=lambda result: result["loss"])


def fit_parcae_lifetime_compute(points):
    """Fit Parcae Eq. 4 (2604.12946) and allocate lifetime compute.

    Supply mu, D, T, loss, and effective_params per observation. Effective
    parameters count the unrolled train model for each recurrence.
    """
    n, d, mu, t, y = _columns(
        points,
        ("effective_params", "N_eff", "N"),
        ("D", "tokens"),
        ("mu", "train_recurrence"),
        ("T", "inference_recurrence"),
        ("loss", "L"),
    )
    n, d, mu, t, y = _vectors(
        (n, "effective_params", True), (d, "D", True), (mu, "mu", True), (t, "T", True), (y, "loss", True), minimum=7
    )
    ln, ld, ratio = np.log(n), np.log(d), t / mu
    nr, dr = float(ln.mean()), float(ld.mean())
    _linear(np.column_stack((np.ones(y.size), ln, ld, ratio)), y)

    def terms(exponents):
        x, y, z = exponents
        return np.exp(np.clip([-x * (ln - nr), -y * (ld - dr), -z * ratio], -100.0, 100.0))

    values, rank, rmse = _sum_fit(y, 3, 3, terms, floor_sign=1)
    e, x_amp, y_amp, z_amp, x, y_rate, z = map(float, values)
    params = {
        "E": e,
        "X": x_amp * math.exp(x * nr),
        "Y": y_amp * math.exp(y_rate * dr),
        "Z": z_amp,
        "x": x,
        "y": y_rate,
        "z": z,
        "jacobian_rank": rank,
        "identifiable": rank == 7,
        "rmse": rmse,
    }
    return _ParcaeLifetimeLaw(params, (float(mu.min()), float(mu.max())), (float(t.min()), float(t.max())))
