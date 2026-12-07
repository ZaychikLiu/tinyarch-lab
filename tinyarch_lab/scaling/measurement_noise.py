"""Measurement-noise scaling law L(N, D, sigma^2) = E_inf + A N^(-alpha) + B D^(-beta) + eta(sigma^2).

Pure CPU + NumPy + math implementation with deterministic damped Gauss-Newton fitting.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

_VALID_NOISE_MODES = ("linear", "power", "saturating")


def _extract_field(point: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in point and point[key] is not None:
            val = point[key]
            if isinstance(val, bool):
                raise ValueError(f"{key} must be numeric, not bool")
            return float(val)
    raise ValueError(f"Point is missing {keys[0]} (accepted aliases: {keys})")


def _extract_sigma2(point: dict[str, Any]) -> float:
    for key in ("sigma2", "sigma_sq", "noise_var", "measurement_noise"):
        if key in point and point[key] is not None:
            val = point[key]
            if isinstance(val, bool):
                raise ValueError(f"{key} must be numeric, not bool")
            return float(val)
    if "sigma" in point and point["sigma"] is not None:
        val = point["sigma"]
        if isinstance(val, bool):
            raise ValueError("sigma must be numeric, not bool")
        s = float(val)
        if not math.isfinite(s) or s < 0.0:
            raise ValueError("sigma must be finite and nonnegative")
        return s * s
    raise ValueError(
        "Point is missing sigma2 (accepted aliases: sigma2, sigma_sq, noise_var, measurement_noise, sigma)"
    )


class MeasurementNoiseScalingLaw:
    """Fit and predict scaling laws with data-quality / measurement noise floor:

        L(N, D, sigma^2) = E_inf + A * N^(-alpha) + B * D^(-beta) + eta(sigma^2)

    where ``eta(sigma^2)`` models the data-quality noise floor:
    - ``linear``:     ``eta(sigma^2) = C_sigma * sigma^2``
    - ``power``:      ``eta(sigma^2) = C_sigma * (sigma^2)^gamma``
    - ``saturating``: ``eta(sigma^2) = C_sigma * log1p(sigma^2 / sigma0^2)``
    """

    def __init__(self, *, noise_mode: str = "linear", fixed_E: float | None = None) -> None:
        if noise_mode not in _VALID_NOISE_MODES:
            raise ValueError(f"noise_mode must be one of {_VALID_NOISE_MODES}, got {noise_mode!r}")
        if fixed_E is not None and (isinstance(fixed_E, bool) or not math.isfinite(fixed_E) or fixed_E < 0.0):
            raise ValueError("fixed_E must be finite and nonnegative")
        self.noise_mode = str(noise_mode)
        self.fixed_E = None if fixed_E is None else float(fixed_E)
        self.fit_result_: dict[str, Any] | None = None

    def _eval_eta(self, sigma2: np.ndarray, c_sigma: float, aux: float) -> np.ndarray:
        s2 = np.maximum(sigma2, 0.0)
        if self.noise_mode == "linear":
            return c_sigma * s2
        if self.noise_mode == "power":
            out = np.zeros_like(s2, dtype=np.float64)
            pos = s2 > 0.0
            out[pos] = c_sigma * np.power(s2[pos], aux)
            return out
        # saturating: c_sigma * log(1 + s2 / aux)
        return c_sigma * np.log1p(s2 / max(aux, 1e-12))

    def fit(self, points: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Fit ``L(N, D, sigma^2)`` across observations with varying N, D, and sigma^2."""
        if not points:
            raise ValueError("points must be nonempty")

        n_arr = np.array([_extract_field(p, ("N", "n", "params", "n_params")) for p in points], dtype=np.float64)
        d_arr = np.array([_extract_field(p, ("D", "d", "tokens", "n_tokens")) for p in points], dtype=np.float64)
        s2_arr = np.array([_extract_sigma2(p) for p in points], dtype=np.float64)
        y_arr = np.array([_extract_field(p, ("loss", "L", "l")) for p in points], dtype=np.float64)

        if not (
            np.all(np.isfinite(n_arr) & (n_arr > 0.0))
            and np.all(np.isfinite(d_arr) & (d_arr > 0.0))
            and np.all(np.isfinite(s2_arr) & (s2_arr >= 0.0))
            and np.all(np.isfinite(y_arr) & (y_arr > 0.0))
        ):
            raise ValueError("N, D, loss must be finite and positive; sigma2 must be finite and nonnegative")

        fixed_e = self.fixed_E
        free_e = fixed_e is None
        has_aux = self.noise_mode in ("power", "saturating")
        sigma_varies = bool(np.ptp(s2_arr) > 0)
        fit_coefficient = sigma_varies or (not free_e and s2_arr[0] > 0)
        noise_levels = np.unique(s2_arr)
        fit_aux = has_aux and np.count_nonzero(noise_levels) >= 2 and (not free_e or noise_levels.size >= 3)
        n_params_fit = 4 + int(free_e) + int(fit_coefficient) + int(fit_aux)
        if y_arr.size < n_params_fit:
            raise ValueError(f"At least {n_params_fit} observations are required for noise_mode={self.noise_mode!r}")
        if np.ptp(np.log(n_arr)) <= 0.0 or np.ptp(np.log(d_arr)) <= 0.0:
            raise ValueError("Both N and D must vary to identify alpha and beta")
        if self.fixed_E is not None and self.fixed_E >= float(np.min(y_arr)):
            raise ValueError("fixed_E must lie strictly below every observed loss")

        warnings: list[str] = []
        if not fit_coefficient:
            warnings.append("sigma2 is constant across observations; noise floor coefficient is not identifiable.")

        if has_aux and not fit_aux:
            warnings.append("Insufficient noise levels to identify noise shape; using a fixed reference shape.")

        ln0 = float(np.mean(np.log(n_arr)))
        ld0 = float(np.mean(np.log(d_arr)))
        x = np.log(n_arr) - ln0
        z = np.log(d_arr) - ld0
        y_min = float(np.min(y_arr))
        y_scale = float(np.mean(y_arr))
        s2_scale = max(float(np.mean(s2_arr[s2_arr > 0])) if np.any(s2_arr > 0) else 1.0, 1e-8)

        # Parameter vector theta:
        # [log a, log b, log alpha, log beta, c_sigma_param, (aux_log if power/saturating), (E_inf if free_e)]
        def unpack(theta: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
            a_v, b_v, alpha_v, beta_v = np.exp(np.clip(theta[:4], -35.0, 35.0))
            c_sig = float(np.clip(theta[4], 0.0, 1e6)) if fit_coefficient else 0.0
            idx = 4 + int(fit_coefficient)
            if fit_aux:
                if self.noise_mode == "power":
                    aux = float(math.exp(np.clip(theta[idx], math.log(0.1), math.log(4.0))))
                else:
                    aux = float(math.exp(np.clip(theta[idx], math.log(1e-6 * s2_scale), math.log(100.0 * s2_scale))))
                idx += 1
            else:
                aux = s2_scale if self.noise_mode == "saturating" else 1.0
            e_v = float(np.clip(theta[idx], 0.0, y_min * (1.0 - 1e-10))) if fixed_e is None else float(fixed_e)
            return float(a_v), float(b_v), float(alpha_v), float(beta_v), c_sig, aux, e_v

        def bound(theta: np.ndarray) -> np.ndarray:
            out = theta.copy()
            out[:2] = np.clip(out[:2], -35.0, 35.0)
            out[2:4] = np.clip(out[2:4], math.log(1e-3), math.log(3.0))
            if fit_coefficient:
                out[4] = np.clip(out[4], 0.0, 1e6)
            idx = 4 + int(fit_coefficient)
            if fit_aux:
                if self.noise_mode == "power":
                    out[idx] = np.clip(out[idx], math.log(0.1), math.log(4.0))
                else:
                    out[idx] = np.clip(out[idx], math.log(1e-6 * s2_scale), math.log(100.0 * s2_scale))
                idx += 1
            if free_e:
                out[idx] = np.clip(out[idx], 0.0, y_min * (1.0 - 1e-10))
            return out

        def predict_theta(theta: np.ndarray) -> np.ndarray:
            a_v, b_v, alpha_v, beta_v, c_sig, aux, e_v = unpack(theta)
            u = a_v * np.exp(np.clip(-alpha_v * x, -80.0, 80.0))
            v = b_v * np.exp(np.clip(-beta_v * z, -80.0, 80.0))
            eta = self._eval_eta(s2_arr, c_sig, aux)
            return e_v + u + v + eta

        # Estimate initial c_sigma via correlation if sigma varies
        if sigma_varies:
            cov_sy = float(np.cov(s2_arr, y_arr, bias=True)[0, 1])
            var_s = max(float(np.var(s2_arr)), 1e-12)
            c0_init = max(1e-4, cov_sy / var_s)
        else:
            c0_init = 0.0

        seeds: list[np.ndarray] = []
        for exp_init, e_frac in ((0.3, 0.5), (0.15, 0.75), (0.55, 0.2)):
            e0 = y_min * e_frac if fixed_e is None else float(fixed_e)
            amp0 = max((y_scale - e0) / 3.0, 1e-6)
            vec = [math.log(amp0), math.log(amp0), math.log(exp_init), math.log(exp_init)]
            if fit_coefficient:
                vec.append(c0_init)
            if fit_aux:
                vec.append(math.log(1.0) if self.noise_mode == "power" else math.log(s2_scale))
            if free_e:
                vec.append(e0)
            seeds.append(bound(np.asarray(vec, dtype=np.float64)))

        best: tuple[float, np.ndarray, np.ndarray, int] | None = None
        dim = seeds[0].size
        for theta0 in seeds:
            theta = theta0.copy()
            damping = 1e-3
            iters = 0
            for step_idx in range(180):
                iters = step_idx
                pred = predict_theta(theta)
                res = (pred - y_arr) / y_scale
                cost = float(res @ res)
                jac = np.empty((y_arr.size, dim), dtype=np.float64)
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
                c_res = (predict_theta(cand) - y_arr) / y_scale
                new_cost = float(c_res @ c_res)
                if new_cost < cost:
                    theta = cand
                    damping = max(damping / 3.0, 1e-12)
                    if cost - new_cost < 1e-16 or float(np.linalg.norm(delta)) < 1e-9:
                        break
                else:
                    damping = min(damping * 10.0, 1e12)
            pred = predict_theta(theta)
            sse = float(np.sum((pred - y_arr) ** 2))
            if best is None or sse < best[0]:
                best = (sse, theta, pred, iters + 1)

        assert best is not None
        sse, best_theta, best_pred, iterations = best
        a_rel, b_rel, alpha, beta, c_sigma, aux, e_inf = unpack(best_theta)
        big_a = math.exp(math.log(a_rel) + alpha * ln0)
        big_b = math.exp(math.log(b_rel) + beta * ld0)
        rmse = float(math.sqrt(sse / y_arr.size))
        sst = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
        r2 = (1.0 - sse / sst) if sst > 1e-15 else (1.0 if sse < 1e-20 else 0.0)
        mape = float(np.mean(np.abs((best_pred - y_arr) / y_arr)) * 100.0)
        eta_vals = self._eval_eta(s2_arr, c_sigma, aux)

        result: dict[str, Any] = {
            "E_inf": float(e_inf),
            "E": float(e_inf),
            "A": float(big_a),
            "alpha": float(alpha),
            "B": float(big_b),
            "beta": float(beta),
            "C_sigma": float(c_sigma),
            "noise_mode": self.noise_mode,
            "noise_exponent": float(aux)
            if self.noise_mode == "power"
            else (1.0 if self.noise_mode == "linear" else None),
            "noise_scale_sigma0_sq": float(aux) if self.noise_mode == "saturating" else None,
            "clean_irreducible_loss": float(e_inf),
            "mean_noise_floor_overhead": float(np.mean(eta_vals)),
            "max_noise_floor_overhead": float(np.max(eta_vals)),
            "r2": float(r2),
            "rmse": rmse,
            "mape": mape,
            "predicted_losses": best_pred.tolist(),
            "residuals": (best_pred - y_arr).tolist(),
            "iterations": iterations,
            "warnings": warnings,
        }
        self.fit_result_ = result
        return result

    def _eval_from_raw(
        self,
        n: np.ndarray,
        d: np.ndarray,
        sigma2: np.ndarray,
        e_inf: float,
        big_a: float,
        alpha: float,
        big_b: float,
        beta: float,
        c_sigma: float,
        aux: float,
    ) -> np.ndarray:
        return e_inf + big_a * np.power(n, -alpha) + big_b * np.power(d, -beta) + self._eval_eta(sigma2, c_sigma, aux)

    def _get_aux(self) -> float:
        assert self.fit_result_ is not None
        if self.noise_mode == "power":
            return float(self.fit_result_["noise_exponent"])
        if self.noise_mode == "saturating":
            return float(self.fit_result_["noise_scale_sigma0_sq"])
        return 1.0

    def predict(
        self,
        n_params: float | Sequence[float] | np.ndarray,
        d_tokens: float | Sequence[float] | np.ndarray,
        sigma2: float | Sequence[float] | np.ndarray = 0.0,
    ) -> float | np.ndarray:
        """Predict loss ``L(N, D, sigma^2)`` using fitted parameters."""
        if self.fit_result_ is None:
            raise RuntimeError("Call fit() before predict()")
        is_scalar = np.ndim(n_params) == 0 and np.ndim(d_tokens) == 0 and np.ndim(sigma2) == 0
        n_a = np.asarray(n_params, dtype=np.float64)
        d_a = np.asarray(d_tokens, dtype=np.float64)
        s_a = np.asarray(sigma2, dtype=np.float64)
        if (
            np.any(n_a <= 0.0)
            or np.any(d_a <= 0.0)
            or np.any(s_a < 0.0)
            or not (np.all(np.isfinite(n_a)) and np.all(np.isfinite(d_a)) and np.all(np.isfinite(s_a)))
        ):
            raise ValueError("N and D must be positive finite; sigma2 must be nonnegative finite")
        r = self.fit_result_
        out = self._eval_from_raw(
            n_a, d_a, s_a, r["E_inf"], r["A"], r["alpha"], r["B"], r["beta"], r["C_sigma"], self._get_aux()
        )
        return float(out.item()) if is_scalar else out

    def estimate_noise_floor(self, sigma2: float | Sequence[float] | np.ndarray) -> dict[str, Any]:
        """Estimate data-quality noise floor ``eta(sigma^2)`` and total asymptotic floor ``E_inf + eta(sigma^2)``."""
        if self.fit_result_ is None:
            raise RuntimeError("Call fit() before estimate_noise_floor()")
        is_scalar = np.ndim(sigma2) == 0
        s_a = np.asarray(sigma2, dtype=np.float64)
        if not np.all(np.isfinite(s_a)) or np.any(s_a < 0.0):
            raise ValueError("sigma2 must be finite and nonnegative")
        r = self.fit_result_
        eta = self._eval_eta(s_a, r["C_sigma"], self._get_aux())
        total_floor = r["E_inf"] + eta
        frac = eta / np.maximum(total_floor, 1e-12)
        return {
            "sigma2": float(s_a.item()) if is_scalar else s_a.tolist(),
            "clean_E_inf": float(r["E_inf"]),
            "eta_noise": float(eta.item()) if is_scalar else eta.tolist(),
            "total_floor": float(total_floor.item()) if is_scalar else total_floor.tolist(),
            "noise_fraction_of_floor": float(frac.item()) if is_scalar else frac.tolist(),
        }

    def decompose_loss(self, n_params: float, d_tokens: float, sigma2: float) -> dict[str, float]:
        """Decompose predicted loss into E_inf, parameter term, data term, and noise term."""
        if self.fit_result_ is None:
            raise RuntimeError("Call fit() before decompose_loss()")
        if (
            not math.isfinite(n_params)
            or n_params <= 0.0
            or not math.isfinite(d_tokens)
            or d_tokens <= 0.0
            or not math.isfinite(sigma2)
            or sigma2 < 0.0
        ):
            raise ValueError("Require finite N > 0, D > 0, sigma2 >= 0")
        r = self.fit_result_
        param_term = float(r["A"] * (n_params ** (-r["alpha"])))
        data_term = float(r["B"] * (d_tokens ** (-r["beta"])))
        noise_term = float(self._eval_eta(np.array([sigma2], dtype=np.float64), r["C_sigma"], self._get_aux())[0])
        total = float(r["E_inf"]) + param_term + data_term + noise_term
        return {
            "E_inf": float(r["E_inf"]),
            "param_term": param_term,
            "data_term": data_term,
            "noise_term": noise_term,
            "total_loss": total,
        }


def fit_measurement_noise_law(
    points: Sequence[dict[str, Any]],
    *,
    noise_mode: str = "linear",
    fixed_E: float | None = None,
) -> dict[str, Any]:
    """Convenience wrapper fitting ``MeasurementNoiseScalingLaw`` and returning fit summary + callables."""
    law = MeasurementNoiseScalingLaw(noise_mode=noise_mode, fixed_E=fixed_E)
    result = law.fit(points)
    return {
        **result,
        "law": law,
        "predict": law.predict,
        "estimate_noise_floor": law.estimate_noise_floor,
    }
