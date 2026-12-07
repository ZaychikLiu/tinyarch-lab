"""Evidence-based alerts for measurements recorded by the trainer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from statistics import median
from typing import Any

# code, measurement, op, limit, minimum observations exceeding the limit
_RULES = (
    ("attention_logit_explosion", "max_attn_logit", ">", 100, 1),
    ("activation_outlier_cascade", "swiglu_absmax_to_rms", ">", 100, 1),
    ("activation_outlier_cascade", "pre_norm_absmax_to_rms", ">", 100, 1),
    ("linear_state_explosion", "state_norm", ">", 1e6, 1),
    ("delta_rule_beta_near_two", "beta_max", ">=", 1.95, 1),
    ("effective_delta_beta_k_sq_overflow", "effective_beta_k_sq_max", ">=", 1.95, 1),
    ("linear_decay_near_one_saturation", "decay_near_one_frac", ">", 0.4, 5),
    ("bf16_logit_tie_collision", "bf16_rounding_created_tie_rate", ">", 0.01, 1),
    ("bf16_weight_sticking_high", "stuck_update_fraction", ">", 0.5, 3),
    ("moe_persistent_dead_experts", "moe_persistent_dead_frac", ">", 0.2, 1),
    ("moe_router_margin_collapse", "moe_margin_p01", "<", 1e-3, 1),
    ("moe_bias_oscillation", "moe_bias_flip_frac", ">", 0.5, 3),
    ("moe_expert_representation_collapse", "moe_expert_weight_cos_max", ">", 0.98, 1),
    ("loop_lazy_sink_collapse", "loop_lazy_token_frac", ">", 0.9, 3),
    ("loop_latent_overthinking", "loop_right_to_wrong_frac", ">", 0.25, 1),
    ("loop_kv_drift_high", "loop_kv_fixed_point_drift", ">", 0.5, 1),
    ("loop_sink_rms_escalation", "attn_sink_escalation_ratio", ">", 10.0, 1),
    ("attnres_v0_sink_collapse", "attnres_mass_v0_sink", ">", 0.5, 1),
    ("hc_stream_rank_collapse", "hc_stream_effective_rank", "<", 1.7, 1),
    ("branch_brain_dead_layer", "branch_to_residual_rms_min", "<", 1e-3, 1),
    ("norm_gamma_explosion", "norm_gamma_absmax", ">", 30.0, 1),
    ("rlvr_ess_collapse", "importance_ess_ratio", "<", 0.1, 1),
    ("rlvr_staleness_high", "rlvr_max_staleness", ">", 8, 1),
    ("rlvr_router_replay_drift", "router_replay_agreement", "<", 0.85, 1),
)


def measurements(row: Mapping[str, Any]) -> dict[str, Any]:
    """Combine normalized step scalars with telemetry and legacy forensic scalars."""
    telemetry = row.get("telemetry", {})
    fields = dict(telemetry.get("spike_forensics", {}))
    fields.update(telemetry)
    fields.update({k: v for k, v in row.items() if v is not None and k != "telemetry"})
    aliases = {
        "state_norm": "linear_state_norm",
        "beta_max": "linear_beta_max",
        "decay_near_one_frac": "linear_decay_near_one_frac",
        "stuck_update_fraction": "bf16_weight_sticking",
        "importance_ess_ratio": "rlvr_ess_ratio",
        "router_replay_agreement": "rlvr_router_replay_agreement",
    }
    for key, alias in aliases.items():
        if fields.get(key) is None and fields.get(alias) is not None:
            fields[key] = fields[alias]
    return fields


def _nonfinite(value):
    if isinstance(value, dict):
        return any(_nonfinite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_nonfinite(v) for v in value)
    return isinstance(value, float) and not math.isfinite(value)


def _finding(code, metric, observations, threshold, policy, severity="warning", scope="run", op=">"):
    agg = min if op == "<" else max
    return {
        "code": code,
        "severity": severity,
        "metric": metric,
        "observed": agg(v for _, v in observations),
        "threshold": threshold,
        "first_step": observations[0][0],
        "last_step": observations[-1][0],
        "samples": len(observations),
        "scope": scope,
        "policy": policy,
    }


def evaluate_health(
    history: list[dict[str, Any]],
    *,
    policy: str = "default",
    capabilities: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate sampled evidence, with explicit exposure gating for expert health."""
    if policy != "default":
        raise ValueError("Unknown diagnostics policy")
    observed = defaultdict(list)
    corrupt = []
    gradients = []
    for row in history:
        fields = measurements(row)
        step = fields["step"]
        reported_nonfinite = any(
            type(v) in (int, float) and v > 0 for k, v in fields.items() if k.endswith("_nonfinite_count")
        )
        if (
            _nonfinite(fields)
            or reported_nonfinite
            or fields.get("root_cause") == "nonfinite_corruption"
            or "nonfinite_weights_gradients_or_telemetry" in (fields.get("alerts") or [])
        ):
            corrupt.append((step, True))
        for _, key, op, threshold, _ in _RULES:
            value = fields.get(key)
            if type(value) not in (float, int) or not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            if key == "moe_persistent_dead_frac":
                sufficient = fields.get("moe_exposure_sufficient", (capabilities or {}).get("moe_exposure_sufficient"))
                if sufficient is not True:
                    continue
            elif key == "hc_stream_effective_rank":
                hc_streams = fields.get("hc_streams", (capabilities or {}).get("hc_streams"))
                if type(hc_streams) not in (int, float) or not isinstance(hc_streams, (int, float)) or hc_streams < 4:
                    continue
            elif key == "router_replay_agreement":
                applicable = fields.get(
                    "router_replay_applicable", (capabilities or {}).get("router_replay_applicable")
                )
                if applicable is not True:
                    continue
            hit = (value >= threshold) if op == ">=" else ((value < threshold) if op == "<" else (value > threshold))
            if hit:
                observed[key].append((step, value))
        for flag in ("kda_safe_gate_overflow_risk", "state_fro_overflow", "softmax_cancellation_risk"):
            if fields.get(flag) is True:
                observed[flag].append((step, True))
        grad = fields.get("pre_clip_grad_norm")
        if grad is None:
            grad = fields.get("grad_norm")
        if type(grad) not in (int, float) or not isinstance(grad, (int, float)) or not math.isfinite(grad):
            grad = None
        if grad is not None:
            gradients.append((step, grad, fields.get("benign")))

    findings = []
    if corrupt:
        findings.append(_finding("nonfinite_metric_or_loss", "nonfinite", corrupt, False, policy, "error"))
    for flag in ("kda_safe_gate_overflow_risk", "state_fro_overflow", "softmax_cancellation_risk"):
        if observed[flag]:
            findings.append(_finding(flag, flag, observed[flag], False, policy))
    if len(gradients) >= 12:
        mid = len(gradients) // 2
        baseline = [g[1] for g in gradients[:mid]]
        center = median(baseline)
        mad = median(abs(v - center) for v in baseline)
        limit = max(1e-8, 1.8 * center, center + 6 * mad)
        flags = [not benign and grad > limit for _, grad, benign in gradients]
        early = sum(flags[:mid]) / mid
        late = sum(flags[mid:]) / len(flags[mid:])
        if late >= 0.2 and late > 2 * early:
            finding = _finding(
                "grad_norm_spike_frequency_rising",
                "grad_norm",
                [(gradients[mid][0], late), (gradients[-1][0], late)],
                max(0.2, 2 * early),
                policy,
            )
            finding.update(samples=len(gradients), early_frequency=early, late_frequency=late)
            findings.append(finding)
    for code, key, op, threshold, minimum in _RULES:
        hits = observed[key]
        if len(hits) >= minimum:
            findings.append(_finding(code, key, hits, threshold, policy, op=op))
    return findings
