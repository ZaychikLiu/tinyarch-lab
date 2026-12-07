"""FairnessLedger: unified compute, health, statistical, HPO, and eval-mode admission."""

from __future__ import annotations

import copy
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from tinyarch_lab.data.eval import compare_against_noise_floor, paired_clustered_bootstrap

FAIRNESS_SCHEMA = "tinyarch-lab-fairness-ledger-v1"
EVAL_MODES = ("unweighted_bpb_probe", "oracle", "loss_only")
_IGNORED_CONFIG_METADATA_KEYS = frozenset({"name", "family", "description"})


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "to_dict") and callable(cfg.to_dict):
        return dict(cfg.to_dict())
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError("Config must be an LMConfig or Mapping")


def detect_config_confounders(
    anchor_cfg: Any,
    cand_cfg: Any,
    declared_axes: set[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Detect undeclared configuration differences (confounders) between anchor and candidate."""
    a_dict = _cfg_to_dict(anchor_cfg)
    c_dict = _cfg_to_dict(cand_cfg)
    declared = set(declared_axes)
    declared_changes: dict[str, dict[str, Any]] = {}
    undeclared_changes: dict[str, dict[str, Any]] = {}
    for key in sorted((set(a_dict) | set(c_dict)) - _IGNORED_CONFIG_METADATA_KEYS):
        a_val = a_dict.get(key)
        c_val = c_dict.get(key)
        if a_val != c_val:
            entry = {"anchor": a_val, "candidate": c_val}
            if key in declared:
                declared_changes[key] = entry
            else:
                undeclared_changes[key] = entry
    return {
        "confounder_free": len(undeclared_changes) == 0,
        "has_confounders": len(undeclared_changes) > 0,
        "declared_axes": sorted(declared),
        "declared_changes": declared_changes,
        "undeclared_changes": undeclared_changes,
        "undeclared_fields": sorted(undeclared_changes),
        "changed_fields": sorted(set(declared_changes) | set(undeclared_changes)),
        "num_undeclared": len(undeclared_changes),
    }


def strict_fairness_kwargs() -> dict[str, Any]:
    """Return strict fairness enforcement keyword arguments for evaluate_fairness_ledger."""
    return {
        "strict_triple_alignment": True,
        "max_rel_params_err": 0.15,
        "require_per_arm_hpo": True,
        "enforce_confounder_free": True,
    }


def _normalize_cost_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    low = str(mode).strip().lower()
    if "algorithmic" in low:
        return "algorithmic"
    if "executed" in low:
        return "executed"
    return low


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


@dataclass(frozen=True)
class FairnessLedger:
    """Immutable admission verdict combining compute, health, stats, HPO, and eval hygiene."""

    triple_aligned: bool
    rel_flops_err: float | None
    cumulative_flops_err: float | None
    rel_tokens_err: float | None
    rel_params_err: float | None
    health_passed: bool
    max_grad_norm: float | None
    statistically_significant: bool
    above_noise_floor: bool
    hpo_budget_matched: bool
    eval_mode: Literal["unweighted_bpb_probe", "oracle", "loss_only"]
    admitted: bool
    disqualification_reasons: list[str] = field(default_factory=list)
    verdict_reasons: list[str] = field(default_factory=list)
    badge: str = "DISQUALIFIED"
    protocol_valid: bool = False
    vs_anchor: Literal["anchor", "superior", "equivalent", "inferior", "unpaired"] = "unpaired"
    is_anchor: bool = False
    schema: str = FAIRNESS_SCHEMA
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "admitted": self.admitted,
            "protocol_valid": self.protocol_valid,
            "vs_anchor": self.vs_anchor,
            "is_anchor": self.is_anchor,
            "badge": self.badge,
            "eval_mode": self.eval_mode,
            "triple_aligned": self.triple_aligned,
            "rel_flops_err": self.rel_flops_err,
            "cumulative_flops_err": self.cumulative_flops_err,
            "rel_tokens_err": self.rel_tokens_err,
            "rel_params_err": self.rel_params_err,
            "health_passed": self.health_passed,
            "max_grad_norm": self.max_grad_norm,
            "statistically_significant": self.statistically_significant,
            "above_noise_floor": self.above_noise_floor,
            "hpo_budget_matched": self.hpo_budget_matched,
            "disqualification_reasons": list(self.disqualification_reasons),
            "verdict_reasons": list(self.verdict_reasons),
            "details": dict(self.details),
        }


def _finite_nonneg(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _audit_flops(audit: Mapping[str, Any]) -> float | None:
    if (
        _normalize_cost_mode(audit.get("cost_basis")) == "algorithmic"
        and audit.get("algorithmic_flops_per_token") is not None
    ):
        return _finite_nonneg(audit.get("algorithmic_flops_per_token"))
    for key in ("calibration_flops_per_token", "flops_per_token", "executed_reference_flops_per_token"):
        if audit.get(key) is not None:
            return _finite_nonneg(audit.get(key))
    return None


def _audit_active_params(audit: Mapping[str, Any]) -> float | None:
    for key in ("params_active", "params_total"):
        if audit.get(key) is not None:
            return _finite_nonneg(audit.get(key))
    return None


def evaluate_fairness_ledger(
    *,
    rel_flops_err: float | None = None,
    cumulative_flops_err: float | None = None,
    rel_tokens_err: float | None = None,
    rel_params_err: float | None = None,
    candidate_audit: Mapping[str, Any] | None = None,
    anchor_audit: Mapping[str, Any] | None = None,
    candidate_tokens: int | None = None,
    anchor_tokens: int | None = None,
    cumulative_flops: float | None = None,
    expected_cumulative_flops: float | None = None,
    cache_bytes_ratio: float | None = None,
    anchor_protocol_valid: bool = True,
    anchor_above_noise_floor: bool = True,
    max_rel_flops_err: float = 0.01,
    max_cumulative_flops_err: float = 0.02,
    max_rel_tokens_err: float = 0.01,
    max_rel_params_err: float | None = 0.15,
    losses: Sequence[float] | None = None,
    final_loss: float | None = None,
    max_grad_norm: float | None = None,
    grad_norm_threshold: float = 100.0,
    spike_detected: bool = False,
    health_report: Mapping[str, Any] | None = None,
    health_curve: Sequence[Mapping[str, Any]] | None = None,
    candidate_scores: Sequence[float] | None = None,
    baseline_scores: Sequence[float] | None = None,
    paired_bootstrap: Mapping[str, Any] | None = None,
    sesoi: float = 0.005,
    random_chance_scores: Sequence[float] | None = None,
    random_chance_floor: float | None = None,
    cluster_ids: Sequence[Any] | None = None,
    lower_is_better: bool = True,
    alpha: float = 0.05,
    z_threshold: float = 2.0,
    bootstrap_resamples: int = 500,
    seed: int = 42,
    lr_tuned: bool | None = None,
    anchor_lr_tuned: bool | None = None,
    candidate_hpo_trials: int | None = None,
    anchor_hpo_trials: int | None = None,
    candidate_hpo_flops: float | None = None,
    anchor_hpo_flops: float | None = None,
    wsd_sh_matched: bool | None = None,
    hpo_budget_matched: bool | None = None,
    hpo_schedule: str | None = None,
    eval_mode: Literal["unweighted_bpb_probe", "oracle", "loss_only"] = "unweighted_bpb_probe",
    probe_loss_weight_eval: float = 1.0,
    circular_probe_detected: bool = False,
    is_anchor: bool = False,
    strict_triple_alignment: bool = False,
    max_rel_total_params_ratio: float | None = None,
    require_per_arm_hpo: bool = False,
    wd_tuned: bool | None = None,
    update_rms_aligned: bool | None = None,
    enforce_confounder_free: bool = False,
    confounder_report: dict[str, Any] | None = None,
    candidate_bytes_seen: int | None = None,
    anchor_bytes_seen: int | None = None,
    max_rel_per_byte_flops_err: float | None = None,
    candidate_cost_mode: str | None = None,
    anchor_cost_mode: str | None = None,
    serving_telemetry: dict[str, Any] | None = None,
    protocol_name: str | None = None,
) -> FairnessLedger:
    """Audit a run/comparison against all TinyArch Lab fairness criteria and return a FairnessLedger."""
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {EVAL_MODES}, got {eval_mode!r}")
    if (
        isinstance(probe_loss_weight_eval, bool)
        or not isinstance(probe_loss_weight_eval, (int, float))
        or not math.isfinite(probe_loss_weight_eval)
    ):
        raise ValueError("probe_loss_weight_eval must be a finite number")
    if isinstance(sesoi, bool) or not isinstance(sesoi, (int, float)) or not math.isfinite(sesoi) or sesoi < 0.0:
        raise ValueError("sesoi must be a finite nonnegative number")

    reasons: list[str] = []
    verdict_reasons: list[str] = []

    # 1. Evaluation mode & anti-circular-probe-collapse
    if eval_mode == "loss_only":
        reasons.append("eval_mode_loss_only_circular_risk")
    if circular_probe_detected or not math.isclose(float(probe_loss_weight_eval), 1.0, rel_tol=0.0, abs_tol=1e-9):
        reasons.append("circular_probe_collapse")

    # 2. Triple-alignment & compute budget
    if rel_flops_err is None and candidate_audit is not None and anchor_audit is not None:
        cf, af = _audit_flops(candidate_audit), _audit_flops(anchor_audit)
        if cf is not None and af is not None and af > 0:
            rel_flops_err = abs(cf / af - 1.0)
    if rel_params_err is None and candidate_audit is not None and anchor_audit is not None:
        cp, ap = _audit_active_params(candidate_audit), _audit_active_params(anchor_audit)
        if cp is not None and ap is not None and ap > 0:
            rel_params_err = abs(cp / ap - 1.0)
    if rel_tokens_err is None and candidate_tokens is not None and anchor_tokens is not None:
        if (
            not isinstance(candidate_tokens, bool)
            and not isinstance(anchor_tokens, bool)
            and anchor_tokens > 0
            and candidate_tokens >= 0
        ):
            rel_tokens_err = abs(float(candidate_tokens) / float(anchor_tokens) - 1.0)
    if cumulative_flops_err is None and cumulative_flops is not None and expected_cumulative_flops is not None:
        cf_v = _finite_nonneg(cumulative_flops)
        ef_v = _finite_nonneg(expected_cumulative_flops)
        if cf_v is not None and ef_v is not None and ef_v > 0:
            cumulative_flops_err = abs(cf_v / ef_v - 1.0)

    r_flops = _finite_nonneg(rel_flops_err)
    r_cum = _finite_nonneg(cumulative_flops_err)
    r_tok = _finite_nonneg(rel_tokens_err)
    r_par = _finite_nonneg(rel_params_err)

    alignment_ok = True
    for name, val, limit in (
        ("rel_flops_err", r_flops, max_rel_flops_err),
        ("cumulative_flops_err", r_cum, max_cumulative_flops_err),
        ("rel_tokens_err", r_tok, max_rel_tokens_err),
        ("rel_params_err", r_par, max_rel_params_err),
    ):
        if val is None:
            alignment_ok = False
            reasons.append(f"missing_or_invalid_{name}")
        elif limit is not None and val > limit:
            alignment_ok = False
            reasons.append(f"{name}_exceeded")

    if candidate_cost_mode is None and candidate_audit is not None:
        candidate_cost_mode = candidate_audit.get("cost_basis")
    if anchor_cost_mode is None and anchor_audit is not None:
        anchor_cost_mode = anchor_audit.get("cost_basis")
    norm_cand_cost = _normalize_cost_mode(candidate_cost_mode)
    norm_anch_cost = _normalize_cost_mode(anchor_cost_mode)
    if norm_cand_cost is not None and norm_anch_cost is not None and norm_cand_cost != norm_anch_cost:
        alignment_ok = False
        reasons.append("cost_mode_mismatch")

    total_params_ratio: float | None = None
    if max_rel_total_params_ratio is not None:
        if (
            isinstance(max_rel_total_params_ratio, bool)
            or not math.isfinite(max_rel_total_params_ratio)
            or max_rel_total_params_ratio <= 0.0
        ):
            raise ValueError("max_rel_total_params_ratio must be finite and positive")
        c_tot = _finite_nonneg(candidate_audit.get("params_total")) if candidate_audit is not None else None
        a_tot = _finite_nonneg(anchor_audit.get("params_total")) if anchor_audit is not None else None
        if c_tot is None or a_tot is None or a_tot <= 0.0:
            alignment_ok = False
            reasons.append("missing_total_params_audit")
        else:
            total_params_ratio = c_tot / a_tot
            if total_params_ratio > float(max_rel_total_params_ratio):
                alignment_ok = False
                reasons.append("total_params_ratio_exceeded")

    per_byte_flops_err: float | None = None
    if max_rel_per_byte_flops_err is not None:
        if (
            isinstance(max_rel_per_byte_flops_err, bool)
            or not math.isfinite(max_rel_per_byte_flops_err)
            or max_rel_per_byte_flops_err < 0.0
        ):
            raise ValueError("max_rel_per_byte_flops_err must be finite and nonnegative")
        c_bytes = _finite_nonneg(candidate_bytes_seen)
        a_bytes = _finite_nonneg(anchor_bytes_seen)
        c_tot_flops = _finite_nonneg(cumulative_flops)
        a_tot_flops = _finite_nonneg(expected_cumulative_flops)
        if (c_tot_flops is None or a_tot_flops is None) and candidate_audit is not None and anchor_audit is not None:
            cf_pb, af_pb = _audit_flops(candidate_audit), _audit_flops(anchor_audit)
            c_tok_pb, a_tok_pb = _finite_nonneg(candidate_tokens), _finite_nonneg(anchor_tokens)
            if cf_pb is not None and af_pb is not None and c_tok_pb is not None and a_tok_pb is not None:
                c_tot_flops = cf_pb * c_tok_pb
                a_tot_flops = af_pb * a_tok_pb
        if (
            c_bytes is None
            or a_bytes is None
            or c_bytes <= 0.0
            or a_bytes <= 0.0
            or c_tot_flops is None
            or a_tot_flops is None
            or a_tot_flops <= 0.0
        ):
            alignment_ok = False
            reasons.append("missing_per_byte_flops_evidence")
        else:
            cand_fpb = c_tot_flops / c_bytes
            anch_fpb = a_tot_flops / a_bytes
            per_byte_flops_err = abs(cand_fpb / anch_fpb - 1.0)
            if per_byte_flops_err > float(max_rel_per_byte_flops_err):
                alignment_ok = False
                reasons.append("per_byte_flops_err_exceeded")

    # 3. Training health & spike forensics
    health_ok = True
    loss_vals: list[float] = []
    if final_loss is not None:
        if isinstance(final_loss, bool) or not isinstance(final_loss, (int, float)) or not math.isfinite(final_loss):
            health_ok = False
            reasons.append("nonfinite_loss")
        else:
            loss_vals.append(float(final_loss))
    if losses is not None:
        for lv in losses:
            if isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(lv):
                health_ok = False
                if "nonfinite_loss" not in reasons:
                    reasons.append("nonfinite_loss")
            else:
                loss_vals.append(float(lv))

    health_entries: list[Mapping[str, Any]] = []
    if health_report is not None:
        health_entries.append(health_report)
    if health_curve is not None:
        health_entries.extend(health_curve)

    observed_grad_norms: list[float] = []
    if max_grad_norm is not None:
        if (
            isinstance(max_grad_norm, bool)
            or not isinstance(max_grad_norm, (int, float))
            or not math.isfinite(max_grad_norm)
            or max_grad_norm < 0
        ):
            health_ok = False
            reasons.append("nonfinite_grad_norm")
        else:
            observed_grad_norms.append(float(max_grad_norm))

    alerts_seen: set[str] = set()
    health_warnings: set[str] = set()
    dead_fracs: list[float] = []
    spike_flag = bool(spike_detected)
    for entry in health_entries:
        for gk in ("max_grad_norm", "grad_norm", "pre_clip_grad_norm"):
            gv = entry.get(gk)
            if gv is not None:
                if isinstance(gv, bool) or not isinstance(gv, (int, float)) or not math.isfinite(gv) or gv < 0:
                    health_ok = False
                    if "nonfinite_grad_norm" not in reasons:
                        reasons.append("nonfinite_grad_norm")
                else:
                    observed_grad_norms.append(float(gv))
        df_val = entry.get("moe_dead_frac")
        if (
            df_val is not None
            and not isinstance(df_val, bool)
            and isinstance(df_val, (int, float))
            and math.isfinite(df_val)
        ):
            dead_fracs.append(float(df_val))
        loss_val: Any = entry.get("loss")
        if loss_val is not None:
            if isinstance(loss_val, bool) or not isinstance(loss_val, (int, float)) or not math.isfinite(loss_val):
                health_ok = False
                if "nonfinite_loss" not in reasons:
                    reasons.append("nonfinite_loss")
            else:
                loss_vals.append(float(loss_val))
        if entry.get("spike_detected"):
            spike_flag = True
        for a in entry.get("alerts") or ():
            alerts_seen.add(str(a))

    max_moe_dead_frac = max(dead_fracs) if dead_fracs else None
    if max_moe_dead_frac is not None and max_moe_dead_frac > 0.25:
        health_warnings.add("high_dead_expert_fraction")

    eff_grad = max(observed_grad_norms) if observed_grad_norms else None
    if eff_grad is None and not loss_vals:
        health_ok = False
        reasons.append("missing_health_telemetry")
    if eff_grad is not None and eff_grad > grad_norm_threshold:
        health_ok = False
        reasons.append("max_grad_norm_exceeded")
    if len(loss_vals) >= 4:
        med_loss = statistics.median(loss_vals)
        if max(loss_vals) > max(5.0 * abs(med_loss), med_loss + 10.0):
            spike_flag = True
    critical_alerts = sorted(a for a in alerts_seen if a in _CRITICAL_ALERTS)
    if spike_flag or critical_alerts:
        health_ok = False
        reasons.append("runaway_spike_detected")

    # 4. Statistical significance & random-chance floor
    paired_stats: dict[str, Any] | None = None
    noise_stats: dict[str, Any] | None = None
    chance_boot: dict[str, Any] | None = None
    stat_sig = False
    above_floor = False
    vs_anchor: Literal["anchor", "superior", "equivalent", "inferior", "unpaired"] = (
        "anchor" if is_anchor else "unpaired"
    )

    if candidate_scores is None:
        reasons.append("missing_candidate_scores")
    else:
        cand_list = list(candidate_scores)
        if not cand_list:
            reasons.append("missing_candidate_scores")
        else:
            cand_cluster_arg = cluster_ids if cluster_ids is not None and len(cluster_ids) == len(cand_list) else None
            if paired_bootstrap is not None or baseline_scores is not None:
                if paired_bootstrap is not None:
                    paired_stats = dict(paired_bootstrap)
                else:
                    paired_stats = paired_clustered_bootstrap(
                        cand_list,
                        baseline_scores,
                        cluster_ids=cluster_ids,
                        n_resamples=bootstrap_resamples,
                        alpha=alpha,
                        seed=seed,
                    )
                favorable = (paired_stats["ci_high"] < 0.0) if lower_is_better else (paired_stats["ci_low"] > 0.0)
                unfavorable = (paired_stats["ci_low"] > 0.0) if lower_is_better else (paired_stats["ci_high"] < 0.0)
                practically_meaningful = abs(float(paired_stats.get("mean_diff", 0.0))) >= float(sesoi)
                if is_anchor:
                    vs_anchor = "anchor"
                    stat_sig = False
                elif paired_stats.get("significant") and favorable and practically_meaningful:
                    vs_anchor = "superior"
                    stat_sig = True
                elif paired_stats.get("significant") and unfavorable and practically_meaningful:
                    vs_anchor = "inferior"
                    stat_sig = True
                    verdict_reasons.append("statistically_inferior_to_anchor")
                elif paired_stats.get("significant") and (favorable or unfavorable):
                    vs_anchor = "equivalent"
                    stat_sig = False
                    verdict_reasons.append("below_sesoi_practical_equivalence")
                else:
                    vs_anchor = "equivalent"
                    stat_sig = False
                    verdict_reasons.append("not_statistically_significant")
            elif is_anchor:
                vs_anchor = "anchor"
            else:
                reasons.append("missing_paired_baseline_scores")

            chance_ref: Sequence[float] | None = None
            if random_chance_scores is not None:
                chance_ref = list(random_chance_scores)
            elif random_chance_floor is not None:
                if (
                    isinstance(random_chance_floor, bool)
                    or not isinstance(random_chance_floor, (int, float))
                    or not math.isfinite(random_chance_floor)
                ):
                    raise ValueError("random_chance_floor must be finite")
                chance_ref = [float(random_chance_floor)] * len(cand_list)

            if chance_ref is not None:
                noise_stats = compare_against_noise_floor(
                    cand_list,
                    chance_ref,
                    cluster_ids=cand_cluster_arg,
                    lower_is_better=lower_is_better,
                    z_threshold=z_threshold,
                )
                chance_boot = paired_clustered_bootstrap(
                    cand_list,
                    chance_ref,
                    cluster_ids=cluster_ids if len(chance_ref) == len(cand_list) else None,
                    n_resamples=bootstrap_resamples,
                    alpha=alpha,
                    seed=seed + 1,
                )
                chance_favorable = (chance_boot["ci_high"] < 0.0) if lower_is_better else (chance_boot["ci_low"] > 0.0)
                above_floor = bool(
                    noise_stats["clears_noise_floor"] and chance_boot["significant"] and chance_favorable
                )
                if not above_floor:
                    reasons.append("within_random_chance_noise_floor")
            else:
                reasons.append("missing_random_chance_baseline")

    # 5. HPO budget parity (lr_tuned / WSD-SH)
    hpo_reasons: list[str] = []
    hpo_evidence_present = False
    if lr_tuned is not None:
        hpo_evidence_present = True
        if anchor_lr_tuned is not None and bool(lr_tuned) != bool(anchor_lr_tuned):
            hpo_reasons.append("hpo_lr_tuning_mismatch")
    if candidate_hpo_trials is not None or anchor_hpo_trials is not None:
        hpo_evidence_present = True
        if candidate_hpo_trials is None or anchor_hpo_trials is None:
            hpo_reasons.append("hpo_trial_budget_unpaired")
        elif (
            isinstance(candidate_hpo_trials, bool)
            or isinstance(anchor_hpo_trials, bool)
            or candidate_hpo_trials < 1
            or anchor_hpo_trials < 1
            or candidate_hpo_trials > anchor_hpo_trials
        ):
            hpo_reasons.append("hpo_trial_budget_exceeded")
    if candidate_hpo_flops is not None or anchor_hpo_flops is not None:
        hpo_evidence_present = True
        if candidate_hpo_flops is None or anchor_hpo_flops is None:
            hpo_reasons.append("hpo_flops_budget_unpaired")
        else:
            cf_h = _finite_nonneg(candidate_hpo_flops)
            af_h = _finite_nonneg(anchor_hpo_flops)
            if cf_h is None or af_h is None or af_h <= 0.0 or cf_h > af_h * 1.02:
                hpo_reasons.append("hpo_flops_budget_exceeded")
    if wsd_sh_matched is not None:
        hpo_evidence_present = True
        if not wsd_sh_matched:
            hpo_reasons.append("wsd_sh_budget_mismatch")
    if hpo_budget_matched is not None:
        hpo_evidence_present = True
        if not hpo_budget_matched:
            hpo_reasons.append("hpo_budget_not_matched")
    if not hpo_evidence_present:
        hpo_reasons.append("hpo_budget_unverified")
    if require_per_arm_hpo:
        hpo_evidence_present = True
        if (
            lr_tuned is not True
            or (not is_anchor and anchor_lr_tuned is not True)
            or (anchor_lr_tuned is not None and anchor_lr_tuned is not True)
        ):
            hpo_reasons.append("per_arm_hpo_required")
    if wd_tuned is False:
        hpo_reasons.append("wd_not_tuned")
    if update_rms_aligned is False:
        hpo_reasons.append("update_rms_misaligned")

    hpo_ok = len(hpo_reasons) == 0
    reasons.extend(hpo_reasons)

    r_cache = _finite_nonneg(cache_bytes_ratio)
    triple_aligned = bool(
        alignment_ok and (r_par is not None and r_par <= 0.15) and (r_cache is None or r_cache <= 1.25)
    )
    if strict_triple_alignment and not triple_aligned:
        reasons.append("triple_alignment_failed")

    confounder_ok = True
    if enforce_confounder_free:
        if confounder_report is None:
            confounder_ok = False
            reasons.append("missing_confounder_report")
        elif (
            not confounder_report.get("confounder_free", False)
            or confounder_report.get("has_confounders", False)
            or bool(confounder_report.get("undeclared_changes"))
        ):
            confounder_ok = False
            reasons.append("undeclared_confounders_detected")

    circular_risk = "eval_mode_loss_only_circular_risk" in reasons or "circular_probe_collapse" in reasons
    eval_evidence_ok = not any(
        r in reasons
        for r in (
            "missing_candidate_scores",
            "missing_paired_baseline_scores",
            "missing_random_chance_baseline",
        )
    )
    if not is_anchor and not anchor_protocol_valid:
        reasons.append("anchor_disqualified")
    if not is_anchor and not anchor_above_noise_floor:
        reasons.append("anchor_below_noise_floor")
    protocol_valid = bool(
        alignment_ok
        and health_ok
        and hpo_ok
        and confounder_ok
        and eval_evidence_ok
        and (not strict_triple_alignment or triple_aligned)
        and eval_mode in ("unweighted_bpb_probe", "oracle")
        and not circular_risk
        and (is_anchor or (anchor_protocol_valid and anchor_above_noise_floor))
    )
    if is_anchor:
        admitted = bool(protocol_valid and above_floor)
    else:
        admitted = bool(protocol_valid and stat_sig and vs_anchor == "superior" and above_floor and not reasons)

    if is_anchor and protocol_valid and above_floor:
        badge = "ANCHOR"
    elif admitted:
        badge = "ORACLE_VERIFIED" if eval_mode == "oracle" else "ADMITTED"
    elif circular_risk:
        badge = "CIRCULAR_RISK"
    elif protocol_valid and vs_anchor == "inferior":
        badge = "INFERIOR"
    elif protocol_valid and (vs_anchor == "equivalent" or not (stat_sig and above_floor)):
        badge = "WITHIN_NOISE"
    else:
        badge = "DISQUALIFIED"

    details: dict[str, Any] = {
        "thresholds": {
            "max_rel_flops_err": max_rel_flops_err,
            "max_cumulative_flops_err": max_cumulative_flops_err,
            "max_rel_tokens_err": max_rel_tokens_err,
            "max_rel_params_err": max_rel_params_err,
            "grad_norm_threshold": grad_norm_threshold,
            "moe_dead_frac_threshold": 0.25,
            "alpha": alpha,
            "z_threshold": z_threshold,
            "sesoi": float(sesoi),
        },
        "health": {
            "alerts": sorted(alerts_seen),
            "critical_alerts": critical_alerts,
            "warnings": sorted(health_warnings),
            "max_moe_dead_frac": max_moe_dead_frac,
            "spike_detected": spike_flag,
        },
        "statistics": {
            "paired_bootstrap": paired_stats,
            "noise_floor": noise_stats,
            "chance_bootstrap": chance_boot,
        },
        "hpo": {
            "lr_tuned": lr_tuned,
            "anchor_lr_tuned": anchor_lr_tuned,
            "candidate_hpo_trials": candidate_hpo_trials,
            "anchor_hpo_trials": anchor_hpo_trials,
            "candidate_hpo_flops": candidate_hpo_flops,
            "anchor_hpo_flops": anchor_hpo_flops,
            "wsd_sh_matched": wsd_sh_matched,
            "hpo_schedule": hpo_schedule,
            "require_per_arm_hpo": bool(require_per_arm_hpo),
            "wd_tuned": wd_tuned,
            "update_rms_aligned": update_rms_aligned,
        },
        "eval_policy": {
            "eval_mode": eval_mode,
            "probe_loss_weight_eval": float(probe_loss_weight_eval),
            "circular_probe_detected": bool(circular_probe_detected),
        },
        "protocol_name": protocol_name,
        "cost_mode": norm_cand_cost or norm_anch_cost,
        "candidate_cost_mode": candidate_cost_mode,
        "anchor_cost_mode": anchor_cost_mode,
        "cache_bytes_ratio": r_cache,
        "params": {
            "total_params_ratio": total_params_ratio,
            "max_rel_total_params_ratio": max_rel_total_params_ratio,
        },
        "per_byte": {
            "candidate_bytes_seen": candidate_bytes_seen,
            "anchor_bytes_seen": anchor_bytes_seen,
            "per_byte_flops_err": per_byte_flops_err,
            "max_rel_per_byte_flops_err": max_rel_per_byte_flops_err,
        },
        "confounder_report": dict(confounder_report) if confounder_report is not None else None,
        "serving_telemetry": dict(serving_telemetry) if serving_telemetry is not None else None,
    }

    return FairnessLedger(
        triple_aligned=triple_aligned,
        rel_flops_err=r_flops,
        cumulative_flops_err=r_cum,
        rel_tokens_err=r_tok,
        rel_params_err=r_par,
        health_passed=health_ok,
        max_grad_norm=eff_grad,
        statistically_significant=stat_sig,
        above_noise_floor=above_floor,
        hpo_budget_matched=hpo_ok,
        eval_mode=eval_mode,
        admitted=admitted,
        protocol_valid=protocol_valid,
        vs_anchor=vs_anchor,
        is_anchor=bool(is_anchor),
        disqualification_reasons=reasons,
        verdict_reasons=verdict_reasons,
        badge=badge,
        details=details,
    )


def _ledger_regime_key(
    item: FairnessLedger | Mapping[str, Any], details: Mapping[str, Any]
) -> tuple[str | None, str | None, str | None]:
    eval_mode_str: str | None = None
    if isinstance(item, FairnessLedger):
        eval_mode_str = item.eval_mode
        proto_name = details.get("protocol_name")
        cost_mode = _normalize_cost_mode(details.get("cost_mode") or details.get("candidate_cost_mode"))
    elif isinstance(item, Mapping):
        raw_eval_mode = item.get("eval_mode") or (details.get("eval_policy") or {}).get("eval_mode")
        eval_mode_str = str(raw_eval_mode) if raw_eval_mode is not None else None
        proto_obj = item.get("protocol")
        proto_name = (
            details.get("protocol_name")
            or item.get("protocol_name")
            or (proto_obj.get("name") if isinstance(proto_obj, Mapping) else None)
        )
        cost_mode = _normalize_cost_mode(
            details.get("cost_mode")
            or details.get("candidate_cost_mode")
            or item.get("cost_mode")
            or item.get("cost_basis")
        )
    else:
        return (None, None, None)
    return (
        str(proto_name) if proto_name is not None else None,
        eval_mode_str,
        cost_mode,
    )


def apply_holm_bonferroni_to_ledgers(
    ledgers: Sequence[FairnessLedger | dict[str, Any]],
    alpha: float = 0.05,
    *,
    partition_by_regime: bool = True,
) -> list[FairnessLedger | dict[str, Any]]:
    """Apply Holm-Bonferroni FWER correction across non-anchor multi-arm ledgers.

    When ``partition_by_regime=True``, stratifies tests by
    ``(protocol_name, eval_mode, cost_mode)`` when regime metadata is present.
    Mutates dict ledgers in place and returns new ``FairnessLedger`` instances
    without mutating frozen inputs, with ``p_value_adjusted`` and
    ``fwer_method="holm_bonferroni"`` recorded in ``details["statistics"]``.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not 0.0 < alpha < 1.0
    ):
        raise ValueError("alpha must lie strictly in (0, 1)")

    items = list(ledgers)
    if not items:
        return []

    raw_p_by_idx: dict[int, float] = {}
    regime_by_idx: dict[int, tuple[str | None, str | None, str | None]] = {}
    for idx, item in enumerate(items):
        if isinstance(item, FairnessLedger):
            is_anchor_item = bool(item.is_anchor or item.vs_anchor == "anchor")
            details = item.details
        elif isinstance(item, dict):
            is_anchor_item = bool(item.get("is_anchor") or item.get("vs_anchor") == "anchor")
            raw_details = item.get("details")
            details = raw_details if isinstance(raw_details, dict) else {}
        else:
            continue
        regime = _ledger_regime_key(item, details) if partition_by_regime else (None, None, None)
        regime_by_idx[idx] = regime
        if is_anchor_item:
            continue
        stats = details.get("statistics") if isinstance(details, dict) else None
        pb = stats.get("paired_bootstrap") if isinstance(stats, dict) else None
        if isinstance(pb, Mapping):
            pval = pb.get("p_value")
            if (
                pval is not None
                and not isinstance(pval, bool)
                and isinstance(pval, (int, float))
                and math.isfinite(pval)
            ):
                raw_p_by_idx[idx] = max(0.0, min(1.0, float(pval)))

    strata: dict[tuple[str | None, str | None, str | None], list[int]] = {}
    for idx in raw_p_by_idx:
        strata.setdefault(regime_by_idx.get(idx, (None, None, None)), []).append(idx)

    adj_by_idx: dict[int, float] = {}
    m_by_idx: dict[int, int] = {}
    for _regime_key, group_indices in strata.items():
        m_group = len(group_indices)
        sorted_indices = sorted(group_indices, key=lambda i: (raw_p_by_idx[i], i))
        running_max = 0.0
        for rank, idx in enumerate(sorted_indices):
            adj = min(1.0, (m_group - rank) * raw_p_by_idx[idx])
            running_max = max(running_max, adj)
            adj_by_idx[idx] = running_max
            m_by_idx[idx] = m_group

    default_m = len(raw_p_by_idx)
    updated: list[FairnessLedger | dict[str, Any]] = []
    for idx, item in enumerate(items):
        regime = regime_by_idx.get(idx, (None, None, None))
        m_for_item = m_by_idx.get(
            idx,
            len(strata.get(regime, ())) if partition_by_regime else default_m,
        )
        if isinstance(item, FairnessLedger):
            details = copy.deepcopy(item.details) if isinstance(item.details, dict) else {}
            stats = details.get("statistics")
            stats = dict(stats) if isinstance(stats, dict) else {}
            stats["fwer_method"] = "holm_bonferroni"
            stats["fwer_alpha"] = float(alpha)
            stats["fwer_num_tests"] = m_for_item
            if partition_by_regime:
                stats["fwer_regime"] = list(regime)
            stat_sig = item.statistically_significant
            vs_anchor = item.vs_anchor
            admitted = item.admitted
            badge = item.badge
            verdict_reasons = list(item.verdict_reasons)
            if idx in adj_by_idx:
                p_raw = raw_p_by_idx[idx]
                p_adj = adj_by_idx[idx]
                stats["p_value_raw"] = p_raw
                stats["p_value_adjusted"] = p_adj
                pb = stats.get("paired_bootstrap")
                if isinstance(pb, Mapping):
                    stats["paired_bootstrap"] = {
                        **pb,
                        "p_value_adjusted": p_adj,
                        "fwer_method": "holm_bonferroni",
                    }
                if p_adj >= float(alpha) and stat_sig:
                    stat_sig = False
                    vs_anchor = "equivalent"
                    admitted = False
                    if item.protocol_valid and badge != "CIRCULAR_RISK":
                        badge = "WITHIN_NOISE"
                    if "not_statistically_significant_after_holm_bonferroni" not in verdict_reasons:
                        verdict_reasons.append("not_statistically_significant_after_holm_bonferroni")
            details["statistics"] = stats
            updated.append(
                replace(
                    item,
                    statistically_significant=stat_sig,
                    vs_anchor=vs_anchor,
                    admitted=admitted,
                    badge=badge,
                    verdict_reasons=verdict_reasons,
                    details=details,
                )
            )
        elif isinstance(item, dict):
            details = item.setdefault("details", {})
            if not isinstance(details, dict):
                details = {}
                item["details"] = details
            stats = details.setdefault("statistics", {})
            if not isinstance(stats, dict):
                stats = {}
                details["statistics"] = stats
            stats["fwer_method"] = "holm_bonferroni"
            stats["fwer_alpha"] = float(alpha)
            stats["fwer_num_tests"] = m_for_item
            if partition_by_regime:
                stats["fwer_regime"] = list(regime)
            if idx in adj_by_idx:
                p_raw = raw_p_by_idx[idx]
                p_adj = adj_by_idx[idx]
                stats["p_value_raw"] = p_raw
                stats["p_value_adjusted"] = p_adj
                pb = stats.get("paired_bootstrap")
                if isinstance(pb, dict):
                    pb["p_value_adjusted"] = p_adj
                    pb["fwer_method"] = "holm_bonferroni"
                if p_adj >= float(alpha) and item.get("statistically_significant"):
                    item["statistically_significant"] = False
                    item["vs_anchor"] = "equivalent"
                    item["admitted"] = False
                    if item.get("protocol_valid") and item.get("badge") != "CIRCULAR_RISK":
                        item["badge"] = "WITHIN_NOISE"
                    vr = list(item.get("verdict_reasons") or [])
                    if "not_statistically_significant_after_holm_bonferroni" not in vr:
                        vr.append("not_statistically_significant_after_holm_bonferroni")
                    item["verdict_reasons"] = vr
            updated.append(item)
        else:
            updated.append(item)
    return updated
