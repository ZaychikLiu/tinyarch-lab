"""Cost-only width calibration and fail-closed protocol admission."""

from __future__ import annotations

import math
from typing import Any, Literal

from tinyarch_lab.models.config import LMConfig

from .compute import OPTIMIZER_COST_KEYS, audit_model_cost
from .spec import Protocol


def calibrate_to_anchor(
    config: LMConfig,
    anchor_flops_per_token: float,
    tolerance: float = 0.01,
    step: int | None = None,
    min_mult: float | None = None,
    max_mult: float | None = None,
    optimizer_step_tokens: int | None = None,
    optimizer: str = "muon_hybrid",
    cost_mode: Literal["executed", "algorithmic"] = "executed",
) -> tuple[LMConfig, dict[str, Any]]:
    """Calibrate only FFN/MoE width so FLOPs/token match the anchor within tolerance."""
    if not math.isfinite(anchor_flops_per_token) or anchor_flops_per_token <= 0:
        raise ValueError("anchor_flops_per_token must be finite and positive")
    if not 0 <= tolerance < 1:
        raise ValueError("invalid tolerance")

    if cost_mode not in {"executed", "algorithmic"}:
        raise ValueError("Unknown cost mode")
    cost_key = (
        "algorithmic_flops_per_token_by_optimizer" if cost_mode == "algorithmic" else "flops_per_token_by_optimizer"
    )
    is_moe = config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil"
    field = "moe_expert_dim" if is_moe else "d_ff"
    eff_min = (0.25 if is_moe else 0.5) if min_mult is None else min_mult
    eff_max = (4.0 if is_moe else 6.0) if max_mult is None else max_mult
    if not 0 < eff_min <= eff_max:
        raise ValueError("invalid width search bounds")

    if optimizer not in OPTIMIZER_COST_KEYS:
        raise ValueError("Optimizer has no verified analytical cost rule")
    opt_key = OPTIMIZER_COST_KEYS[optimizer]
    eval_cache: dict[int, tuple[LMConfig, dict[str, Any]]] = {}

    def _search(grid_step: int) -> tuple[LMConfig, dict[str, Any], float]:
        lo = max(1, math.ceil(config.d_model * eff_min / grid_step))
        hi = max(lo, math.floor(config.d_model * eff_max / grid_step))

        def evaluate(index: int) -> float:
            width = index * grid_step
            if width not in eval_cache:
                candidate = config.with_updates(**{field: width})
                audit = audit_model_cost(candidate, optimizer_step_tokens=optimizer_step_tokens)
                if audit.get("unknown_ops"):
                    raise ValueError(f"Cost trace has unknown operations: {sorted(audit['unknown_ops'])}")
                cost = audit[cost_key].get(opt_key, audit["flops_per_token"])
                if not math.isfinite(cost) or cost <= 0:
                    raise ValueError("invalid audited cost")
                eval_cache[width] = (candidate, audit)
            _, aud = eval_cache[width]
            return float(aud[cost_key].get(opt_key, aud["flops_per_token"]))

        f_lo = evaluate(lo)
        f_hi = evaluate(hi)
        # Only ordered boundary costs certify an out-of-range budget.
        if f_lo <= f_hi and (anchor_flops_per_token <= f_lo or lo == hi):
            cand, aud = eval_cache[lo * grid_step]
            return cand, aud, abs(f_lo / anchor_flops_per_token - 1)
        if f_lo <= f_hi and f_hi <= anchor_flops_per_token:
            cand, aud = eval_cache[hi * grid_step]
            return cand, aud, abs(f_hi / anchor_flops_per_token - 1)

        lower, upper = lo, hi
        lower_cost, upper_cost = f_lo, f_hi
        # Each proposal uses the latest adjacent audited pair. The bracket,
        # not the secant estimate, certifies the nearest grid costs.
        secant_left, secant_right = lo, hi
        secant_left_cost, secant_right_cost = f_lo, f_hi
        stalls = 0
        monotone = f_lo <= f_hi
        while upper - lower > 1:
            span = upper - lower
            slope = secant_right_cost - secant_left_cost
            use_midpoint = not monotone or stalls >= 2 or slope <= 0
            if use_midpoint:
                estimate = (lower + upper) // 2
                stalls = 0
            else:
                fraction = (anchor_flops_per_token - secant_left_cost) / slope
                proposal = secant_left + fraction * (secant_right - secant_left)
                estimate = (
                    max(lower + 1, min(upper - 1, round(proposal))) if math.isfinite(proposal) else (lower + upper) // 2
                )
            estimate_cost = evaluate(estimate)
            neighbor = min(upper, estimate + 1) if estimate_cost < anchor_flops_per_token else max(lower, estimate - 1)
            neighbor_cost = evaluate(neighbor)
            left, right = sorted((estimate, neighbor))
            left_cost, right_cost = (
                (estimate_cost, neighbor_cost) if estimate == left else (neighbor_cost, estimate_cost)
            )
            sampled_monotone = lower_cost <= left_cost <= right_cost <= upper_cost
            if not sampled_monotone:
                # A sampled violation invalidates interpolation; retain the
                # deterministic midpoint fallback used by binary search.
                monotone = False
            secant_left, secant_right = left, right
            secant_left_cost, secant_right_cost = left_cost, right_cost
            samples = ((left, left_cost), (right, right_cost)) if sampled_monotone else ((estimate, estimate_cost),)
            for index, cost in samples:
                if cost < anchor_flops_per_token and index > lower:
                    lower, lower_cost = index, cost
                elif cost >= anchor_flops_per_token and index < upper:
                    upper, upper_cost = index, cost
            stalls = stalls + 1 if upper - lower > span * 0.75 else 0
        best_width = min(
            (
                width
                for width in sorted(eval_cache)
                if lo * grid_step <= width <= hi * grid_step and width % grid_step == 0
            ),
            key=lambda w: abs(
                eval_cache[w][1][cost_key].get(opt_key, eval_cache[w][1]["flops_per_token"]) / anchor_flops_per_token
                - 1
            ),
        )
        cand, aud = eval_cache[best_width]
        err = abs(aud[cost_key].get(opt_key, aud["flops_per_token"]) / anchor_flops_per_token - 1)
        return cand, aud, err

    primary_step = (8 if is_moe else 16) if step is None else step
    if primary_step < 1:
        raise ValueError("step must be positive")
    candidate, audit, error = _search(primary_step)
    # Fine fallback to step=8 if caller used default coarse step and hit boundary quantization.
    if error > tolerance and step is None and primary_step > 8:
        fine_cand, fine_aud, fine_err = _search(8)
        if fine_err < error:
            candidate, audit, error = fine_cand, fine_aud, fine_err

    audit_copy = dict(audit)
    audit_copy["optimizer"] = optimizer
    if "optimizer_flops_by_name" in audit:
        audit_copy["optimizer_flops"] = audit["optimizer_flops_by_name"][opt_key]
        audit_copy["theory_flops"] = audit["forward_flops"] + audit["backward_flops"] + audit_copy["optimizer_flops"]
    audit_copy["flops_per_token"] = audit["flops_per_token_by_optimizer"][opt_key]
    audit_copy["executed_reference_flops_per_token"] = audit_copy["flops_per_token"]
    if "algorithmic_flops_per_token_by_optimizer" in audit:
        audit_copy["algorithmic_flops_per_token"] = audit["algorithmic_flops_per_token_by_optimizer"][opt_key]
    audit_copy["cost_basis"] = cost_mode
    audit_copy["calibration_flops_per_token"] = audit[cost_key][opt_key]
    lo_px = math.ceil(config.d_model * eff_min / primary_step) * primary_step
    hi_px = math.floor(config.d_model * eff_max / primary_step) * primary_step
    return candidate, dict(
        cost_basis=cost_mode,
        params_dense_equiv=audit_copy.get("params_dense_equiv"),
        effective_depth=audit_copy.get("effective_depth"),
        dense_equiv_param_ratio=(
            audit_copy["params_dense_equiv"] / max(1, audit_copy["params_active"])
            if audit_copy.get("params_dense_equiv") is not None and audit_copy.get("params_active") is not None
            else None
        ),
        matched=error <= tolerance,
        rel_error=error,
        tolerance=tolerance,
        anchor_flops_per_token=anchor_flops_per_token,
        adjusted_field=field,
        original_width=getattr(config, field),
        calibrated_width=getattr(candidate, field),
        evaluations=len(eval_cache),
        search_bounds=[lo_px, hi_px],
        audit=audit_copy,
        plugin_stages=audit_copy.get("plugin_stages"),
        reasons=[] if error <= tolerance else ["No grid width within tolerance in the requested range"],
    )


def admit_config(
    config: LMConfig,
    anchor_flops_per_token: float,
    protocol: Protocol,
    optimizer_step_tokens: int | None = None,
) -> dict[str, Any]:
    """Check whether `config` satisfies `protocol` constraints and anchor FLOPs tolerance."""
    reasons: list[str] = []
    audit: dict[str, Any] = {}
    error = float("inf")
    if config.seq_len != protocol.seq_len:
        reasons.append("Configuration sequence length does not match protocol")
    if config.vocab_size != protocol.vocab_size:
        reasons.append("Configuration vocabulary does not match protocol")
    if config.precision_sim != protocol.precision:
        reasons.append("Configuration precision does not match protocol")
    if not math.isfinite(anchor_flops_per_token) or anchor_flops_per_token <= 0:
        reasons.append("Anchor FLOPs must be finite and positive")
    else:
        try:
            step_tokens = protocol.global_batch_tokens if optimizer_step_tokens is None else optimizer_step_tokens
            audit = audit_model_cost(
                config,
                seq_len=protocol.seq_len,
                optimizer_step_tokens=step_tokens,
            )
            optimizer = protocol.optimizer
            optimizer_key = OPTIMIZER_COST_KEYS.get(optimizer, optimizer)
            if optimizer_key not in audit["optimizer_flops_by_name"]:
                reasons.append("Protocol optimizer has no verified analytical cost rule")
            else:
                if protocol.global_batch_tokens <= 0:
                    raise ValueError("global_batch_tokens must be positive")
                audit = dict(audit)
                audit["optimizer"] = optimizer
                audit["flops_per_token"] = audit["flops_per_token_by_optimizer"][optimizer_key]
                is_moe = config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil"
                cost_basis = "algorithmic" if is_moe else "executed"
                cost_key = "algorithmic_flops_per_token_by_optimizer" if is_moe else "flops_per_token_by_optimizer"
                audit["executed_reference_flops_per_token"] = audit["flops_per_token"]
                audit["cost_basis"] = cost_basis
                audit["calibration_flops_per_token"] = audit[cost_key][optimizer_key]
                if is_moe:
                    audit["algorithmic_flops_per_token"] = audit[cost_key][optimizer_key]
                error = abs(audit["calibration_flops_per_token"] / anchor_flops_per_token - 1)
            if audit.get("unknown_ops"):
                reasons.append("Unaccounted operations in cost trace: " + ", ".join(sorted(audit["unknown_ops"])))
            if not math.isfinite(error) or error > protocol.preflight_flops_tol:
                reasons.append("Preflight FLOPs deviation exceeds protocol tolerance")
        except Exception as exc:
            reasons.append("Cost audit failed: " + type(exc).__name__)
    return {"admitted": not reasons, "rel_error": error, "reasons": reasons, "audit": audit}


def calibrate_triple_aligned(
    config: LMConfig,
    anchor_audit: dict[str, Any],
    tolerance: float = 0.02,
    optimizer_step_tokens: int | None = None,
    *,
    step: int | None = None,
    min_mult: float | None = None,
    max_mult: float | None = None,
    optimizer: str = "muon_hybrid",
    cost_mode: Literal["executed", "algorithmic"] = "executed",
) -> tuple[LMConfig, dict[str, Any]]:
    """Calibrate compute to anchor and report SMELT triple-alignment gaps (FLOPs, Params, Cache)."""
    calibrated, cal_info = calibrate_to_anchor(
        config,
        anchor_audit["algorithmic_flops_per_token" if cost_mode == "algorithmic" else "flops_per_token"],
        tolerance=tolerance,
        optimizer_step_tokens=optimizer_step_tokens or anchor_audit.get("optimizer_step_tokens"),
        step=step,
        min_mult=min_mult,
        max_mult=max_mult,
        optimizer=optimizer,
        **({"cost_mode": cost_mode} if cost_mode != "executed" else {}),
    )
    cand_audit = cal_info["audit"]
    anchor_active = max(1, int(anchor_audit.get("params_active", anchor_audit.get("params_total", 1))))
    cand_active = int(cand_audit.get("params_active", cand_audit.get("params_total", 0)))
    anchor_cache = int(anchor_audit.get("kv_or_state_bytes_per_token", 0)) * int(
        anchor_audit.get("seq_len", config.seq_len)
    ) + int(anchor_audit.get("fixed_state_bytes", 0))
    cand_cache = int(cand_audit.get("kv_or_state_bytes_per_token", 0)) * int(
        cand_audit.get("seq_len", calibrated.seq_len)
    ) + int(cand_audit.get("fixed_state_bytes", 0))
    param_ratio = cand_active / anchor_active
    cache_ratio = cand_cache / max(1, anchor_cache)
    alignment = {
        "flops_rel_err": cal_info["rel_error"],
        "active_param_ratio": param_ratio,
        "cache_bytes_ratio": cache_ratio,
        "triple_aligned": cal_info["matched"] and abs(param_ratio - 1.0) <= 0.15 and cache_ratio <= 1.25,
    }
    # Older calibration providers expose only the original alignment metrics.
    # Include extended metadata when the provider declares its cost basis.
    if "cost_basis" in cal_info:
        candidate_dense = cand_audit.get("params_dense_equiv")
        anchor_dense = anchor_audit.get("params_dense_equiv")
        alignment.update(
            cost_basis=cal_info["cost_basis"],
            params_dense_equiv=candidate_dense,
            effective_depth=cand_audit.get("effective_depth"),
            dense_equiv_param_ratio=(
                candidate_dense / max(1, anchor_dense)
                if candidate_dense is not None and anchor_dense is not None
                else None
            ),
        )
    return calibrated, {**cal_info, "triple_alignment": alignment}
