"""Read-only diagnosis of a single trainer rank from its JSON artifacts."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .history import read_artifact, read_rank_steps, resolve_directory, to_health_history
from .rules import evaluate_health, measurements

_FAMILIES = {
    "training": ("loss", "lr", "grad_norm", "pre_clip_grad_norm"),
    "attention": (
        "max_attn_logit",
        "attn_entropy",
        "attn_tie_max_frac",
        "attn_q_rms",
        "attn_k_rms",
        "qk_norm_rms",
        "attn_lse_max",
        "attn_sink_mass",
        "selected_fraction",
        "attn_logit_mean",
        "attn_logit_centered_max",
        "attn_norm_entropy",
    ),
    "activation": (
        "pre_norm_absmax_to_rms",
        "swiglu_absmax_to_rms",
        "absmax_to_rms",
        "hidden_rms_max",
        "norm_gamma_absmax",
    ),
    "linear": (
        "linear_state_norm",
        "linear_beta_max",
        "linear_decay_near_one_frac",
        "kda_safe_gate_overflow_risk",
        "state_fro_overflow",
        "state_norm",
        "beta_max",
        "decay_near_one_frac",
        "linear_state_rms",
        "linear_beta_mean",
        "linear_decay_mean",
        "linear_state_absmax",
        "linear_decay_near_zero_frac",
        "a_log_max",
        "a_log_min",
        "a_log_horizon_max",
        "effective_beta_k_sq_max",
        "beta_near_limit_frac",
        "kda_preclamp_min_log_decay",
        "dt_bias_horizon_max",
        "linear_state_effective_rank",
    ),
    "ffn": ("ffn_dead_channel_frac", "swiglu_absmax_to_rms"),
    "residual": (
        "input_rms",
        "output_rms",
        "branch_to_residual_rms",
        "branch_to_residual_rms_min",
        "mhc_doubly_stochastic_err",
        "mhc_negative_entry_frac",
        "attnres_depth_entropy",
        "attnres_mass_v0_sink",
        "attnres_mass_same_pass_earlier",
        "attnres_mass_prev_pass_earlier_phys",
        "attnres_mass_prev_pass_future_phys",
        "attnres_sliding_window_mass",
        "attnres_v0_deadzone_frac",
        "attnres_kv_norm_ratio",
        "attnres_msg_to_input_rms",
        "attnres_untied_query_cos_drift",
        "mola_loop_entropy",
        "mola_recency_mass",
        "loopres_window_entropy",
        "alf_depth_entropy",
        "final_loop_branch_entropy",
        "final_loop_max_branch_weight",
        "hc_stream_effective_rank",
        "hc_stream_max_cos",
    ),
    "loop": (
        "loop_delta_rel",
        "cross_loop_jaccard",
        "routing_entropy",
        "loop_lazy_token_frac",
        "loop_contraction_ratio",
        "loop_right_to_wrong_frac",
        "loop_argmax_flip_rate",
        "loop_kv_fixed_point_drift",
        "attn_sink_escalation_ratio",
    ),
    "optimizer": (
        "effective_learning_rate",
        "update_to_weight_rms",
        "exact_zero_grad_frac",
        "lm_head_grad_norm",
        "post_clip_grad_norm",
        "weight_frobenius_total",
        "effective_rank",
        "sv_entropy_gap",
    ),
    "loss_tail": ("nll_p99",),
    "precision": (
        "bf16_rounding_created_tie_rate",
        "bf16_tie_argmax_rate",
        "stuck_update_fraction",
        "quant_exceedance_frac",
        "quant_endpoint_frac",
        "quant_underflow_to_zero_frac",
        "logit_mean",
        "softcap_saturation_frac",
        "softmax_zero_grad_ratio",
        "softmax_cancellation_residual",
        "softmax_cancellation_risk",
    ),
    "moe": (
        "moe_dead_frac",
        "moe_persistent_dead_frac",
        "moe_load_cv",
        "moe_max_vio",
        "moe_load_gini",
        "moe_microbatch_idle_frac",
        "moe_normalized_entropy",
        "moe_router_bias_absmax",
        "moe_tie_ratio",
        "moe_margin_p01",
        "moe_margin_p10",
        "moe_router_logit_absmax",
        "moe_router_z_loss_proxy",
        "moe_bias_velocity",
        "moe_bias_flip_frac",
        "moe_expert_weight_cos_mean",
        "moe_expert_weight_cos_max",
        "moe_routed_to_shared_rms_ratio",
        "moe_zero_expert_skip_frac",
        "moe_cross_loop_logit_drift",
    ),
    "rlvr": (
        "rlvr_ess_ratio",
        "importance_ess_ratio",
        "rlvr_router_replay_agreement",
        "router_replay_agreement",
        "rlvr_avg_staleness",
        "rlvr_max_staleness",
        "rlvr_entropy_drift",
        "rlvr_all_pass_group_frac",
        "rlvr_all_fail_group_frac",
    ),
}


def _scalars(fields, prefix=""):
    for key, value in fields.items():
        if key in ("step", "telemetry", "spike_forensics"):
            continue
        name = prefix + key
        if type(value) in (int, float):
            yield name, value
        elif isinstance(value, dict):
            yield from _scalars(value, name + ".")


def _summarize(history, events):
    series = defaultdict(list)
    for row, event in zip(history, events):
        fields = dict(event)
        fields.update(measurements(row))
        for key, value in _scalars(fields):
            series[key].append((row["step"], value))
    summary = {}
    for key, points in series.items():
        values = [v for _, v in points]
        extreme = min if key == "attn_entropy" else max
        summary[key] = {
            "min": min(values),
            "max": max(values),
            "mean": mean(values),
            "last": values[-1],
            "samples": len(points),
            "worst_step": extreme(points, key=lambda p: p[1])[0],
        }
    availability = {family: {key: len(series.get(key, ())) for key in keys} for family, keys in _FAMILIES.items()}
    for key in series:
        if key.startswith("linear_"):
            availability["linear"][key] = len(series[key])
    for key in ("kda_safe_gate_overflow_risk", "state_fro_overflow"):
        availability["linear"][key] += sum(type(measurements(row).get(key)) is bool for row in history)
    availability["precision"]["softmax_cancellation_risk"] += sum(
        type(measurements(row).get("softmax_cancellation_risk")) is bool for row in history
    )
    return summary, availability


def _finite_or_none(value):
    if isinstance(value, dict):
        return {key: _finite_or_none(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _role_norm_report(history):
    observations = [row["telemetry"] for row in history if row["telemetry"].get("weight_frobenius_by_role")]
    if len(observations) < 3:
        return None
    from tinyarch_lab.optim.telemetry import detect_role_norm_anomalies, normalized_weight_norm_trajectories

    result = detect_role_norm_anomalies(observations)
    result["normalized_trajectories"] = normalized_weight_norm_trajectories(observations)
    return _finite_or_none(result)


def diagnose_run(
    run_dir: str | Path, *, rank: int | None = None, policy: str = "default", verify_audit: bool = False
) -> dict[str, Any]:
    """Report measurement coverage and health without modifying training evidence."""
    report: dict[str, Any] = {
        "schema": "tinyarch-lab-run-diagnostics-v1",
        "status": "invalid",
        "policy": policy,
        "coverage": {},
        "summary": {},
        "alerts": [],
        "health_history": [],
        "role_norm_anomalies": None,
        "errors": [],
    }
    if verify_audit:
        report["audit"] = {"passed": False, "errors": ["no_selected_rank"]}
    try:
        directory, ranks = resolve_directory(run_dir, rank)
        report["coverage"]["ranks_found"] = ranks
        if verify_audit:
            from tinyarch_lab.audit_run import audit_run

            report["audit"] = audit_run(directory)
        root = Path(run_dir)
        status = read_artifact(root, directory, "run_status.json")
        events, coverage = read_rank_steps(directory, ranks, status)
        report["coverage"] = coverage
        for name in ("provenance.json", "budget.json", "bpb_final.json"):
            read_artifact(root, directory, name)
        history = to_health_history(events)
        summary, availability = _summarize(history, events)
        coverage["metric_availability"] = availability
        alerts = evaluate_health(history, policy=policy)
        if status.get("nonfinite") is True and not any(a["code"] == "nonfinite_metric_or_loss" for a in alerts):
            step = status.get("step")
            alerts.append(
                {
                    "code": "nonfinite_metric_or_loss",
                    "severity": "error",
                    "metric": "run_status.nonfinite",
                    "observed": True,
                    "threshold": False,
                    "first_step": step,
                    "last_step": step,
                    "samples": 1,
                    "scope": "run",
                    "policy": policy,
                }
            )
        report.update(
            summary=summary, alerts=alerts, health_history=history, role_norm_anomalies=_role_norm_report(history)
        )
        if status.get("status") == "failed":
            report["status"] = "failed"
            report["errors"].append("training_failed")
        if verify_audit and not report["audit"]["passed"]:
            report["errors"].append("audit_failed")
        if report["errors"]:
            return report
        if (
            alerts
            or any(row["alerts"] or row["spike_detected"] for row in history)
            or (report["role_norm_anomalies"] or {}).get("anomalous_roles")
        ):
            report["status"] = "alerts"
        elif any(count for family, keys in availability.items() if family != "training" for count in keys.values()):
            report["status"] = "healthy"
        else:
            report["status"] = "insufficient_data"
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        # Raw input text and filesystem details do not belong in portable reports.
        if isinstance(exc, ValueError) and exc.args == ("Non-finite JSON number",):
            report["errors"].append("nonfinite_json")
        else:
            report["errors"].append("invalid_or_missing_artifacts")
    return report
