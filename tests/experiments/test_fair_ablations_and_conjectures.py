"""Cost admission and falsifiable experiment-result contracts.

Experiment modules are imported inside tests so other test files remain runnable
while independently developed experiment implementations are being installed.
"""

import json
import math

import pytest


def _assert_portable_finite(value):
    serialized = json.dumps(value, allow_nan=False)
    assert ("/" + "home/") not in serialized
    if isinstance(value, dict):
        for child in value.values():
            _assert_portable_finite(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _assert_portable_finite(child)
    elif isinstance(value, float):
        assert math.isfinite(value)


@pytest.mark.slow
def test_canonical_isoflop_shootout_admission_and_required_measurements():
    from tinyarch_lab.experiments.runner import DEFAULT_PRESETS, run_isoflop_shootout

    result = run_isoflop_shootout(steps=4, batch_size=4, seq_len=32)
    assert result["anchor"] == "dense_gqa"
    rows = {row["preset"]: row for row in result["results"]}
    assert set(rows) == set(DEFAULT_PRESETS)
    assert len(rows) == len(DEFAULT_PRESETS)
    assert rows["dense_mha"]["config"]["n_kv_heads"] == rows["dense_mha"]["config"]["n_heads"]
    assert "dense_gqa" in rows
    for name, row in rows.items():
        assert row["compute_eligible"], name
        if len(row.get("crn_seeds", ())) >= 2:
            assert row["admitted"], name
        else:
            assert row["admitted"] is False and str(row["comparison_status"]).startswith("descriptive_only"), name
        assert row["comparison_basis"] == "iso_flops"
        selected = (
            "algorithmic_flops_per_token"
            if row["cost_basis"] == "algorithmic_top_k"
            else "executed_reference_flops_per_token"
        )
        assert row["flops_per_token"] == row[selected]
        assert row["params_dense_equiv"] > 0 and row["effective_depth"] > 0
        if row["config"]["loop_mode"] != "none":
            assert row["loop_repeats"] == 2
        assert row["rel_flops_err"] <= 0.01, name
        assert row["cumulative_flops_err"] <= 0.02, name
        assert row["tokens_seen"] == 4 * 4 * 32
        assert 0 < row["params_active"] <= row["params_total"]
        assert row["params_effective"] == pytest.approx(math.sqrt(row["params_active"] * row["params_total"]))
        for metric in ("flops_per_token", "tokens_per_sec", "val_bpb"):
            assert math.isfinite(row[metric]) and row[metric] > 0, (name, metric)
        assert row["kv_or_state_bytes_per_token"] >= 0
        for metric in ("mqar_acc", "induction_acc"):
            assert 0 <= row[metric] <= 1
        assert row["health"]
    _assert_portable_finite(result)


def test_all_twenty_ablation_suites_have_distinct_arms_and_declared_anchors():
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES

    expected = {
        "short_conv_placement",
        "hybrid_ratio",
        "attention_modifiers",
        "residual_highways",
        "attnres_2x2x2_factorial",
        "moe_balancing",
        "loop_depth_triple_aligned",
        "optimizer_comparison",
        "linear_families_isoflop",
        "sparse_and_kv_families",
        "loop_moe_2x2_factorial",
        "looped_moe_design_space",
        "residual_highways_x_looped_moe",
        "cross_axis_hybrid_and_memory_loop_moe",
        "moe_residual_240tpp",
        "canon_shortconv_ablation",
        "pe_longctx_ablation",
        "norm_ffn_ablation",
        "precision_kv_quant_ablation",
        "optimizer_pion_horizon_ablation",
        "looped_r4_and_looptitan_ablation",
        "molt_alf_and_loop_branching_ablation",
        "loom_olmicro_and_sparse_frontier_ablation",
        "air_muonc_and_relu2_geometry_ablation",
    }
    assert set(ABLATION_SUITES) == expected
    for spec in ABLATION_SUITES.values():
        assert len(spec["arms"]) >= 2
        assert spec["anchor_arm"] in spec["arms"]
        assert spec["axis"] and spec["description"] and spec["source_provenance"]


def test_public_mechanism_ablation_arms_and_bilingual_rules():
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES
    from tinyarch_lab.experiments.export_data import ENGINEERING_RULES

    assert ABLATION_SUITES["linear_families_isoflop"]["arms"]["Stable GDN-2"] == dict(mixer="stable_gdn2")
    assert ABLATION_SUITES["residual_highways"]["arms"]["Model Carving"] == dict(carving_gates=True)
    assert ABLATION_SUITES["loop_depth_triple_aligned"]["arms"]["URM (ConvSwiGLU+TBPTL)"] == dict(
        ffn="conv_swiglu", loop_mode="fixed_recursive", loop_repeats=4, loop_truncate_bptt=2
    )
    assert [rule["rank"] for rule in ENGINEERING_RULES] == list(range(1, len(ENGINEERING_RULES) + 1))
    for rule in ENGINEERING_RULES[-3:]:
        for field in ("domain", "pitfall", "rule", "zh_domain", "zh_pitfall", "zh_rule"):
            assert rule[field]
    assert "O(sqrt(T))" in ENGINEERING_RULES[28]["rule"]
    assert "E[max_i tau_i]" in ENGINEERING_RULES[29]["rule"]
    assert "int64" in ENGINEERING_RULES[30]["rule"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    [
        "short_conv_placement",
        "hybrid_ratio",
        "attention_modifiers",
        "residual_highways",
        "attnres_2x2x2_factorial",
        "moe_balancing",
        "loop_depth_triple_aligned",
        "optimizer_comparison",
        "linear_families_isoflop",
        "sparse_and_kv_families",
    ],
)
def test_fast_ablation_admission_and_independently_recomputed_deltas(name):
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES, run_ablation_suite

    report = run_ablation_suite(name, fast=True)
    rows = {row["arm"]: row for row in report["results"]}
    assert set(rows) == set(ABLATION_SUITES[name]["arms"])
    anchor = rows[report["anchor_arm"]]
    assert report["preflight_tolerance"] == 0.015
    assert report["cumulative_tolerance"] == 0.02
    required_arm = {"short_conv_placement": "Dynamic-Conv", "hybrid_ratio": "7:1", "sparse_and_kv_families": "MLA"}.get(
        name
    )
    if required_arm is not None:
        assert required_arm in rows
    for arm, row in rows.items():
        assert row["compute_eligible"], (name, arm, row["rel_flops_err"], row["cumulative_flops_err"])
        assert str(row["comparison_status"]).startswith("descriptive_only") and row["admitted"] is False, (name, arm)
        assert row["calibration"]["matched"], (name, arm)
        assert row["rel_flops_err"] <= report["preflight_tolerance"]
        assert row["cumulative_flops_err"] <= report["cumulative_tolerance"]
        assert row["comparison_basis"] == "iso_flops"
        assert row["rel_flops_err"] == pytest.approx(abs(row["flops_per_token"] / anchor["flops_per_token"] - 1))
        assert row["delta_val_bpb"] == pytest.approx(row["val_bpb"] - anchor["val_bpb"])
        assert row["delta_mqar_acc"] == pytest.approx(row["mqar_acc"] - anchor["mqar_acc"])
        assert row["seed"] == anchor["seed"]
        assert row["tokens_seen"] == anchor["tokens_seen"]
    assert anchor["calibration"]["evaluations"] == 0
    assert anchor["rel_flops_err"] == 0
    if name == "optimizer_comparison":
        from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS

        assert len(rows) == 41
        assert {row["factor_settings"]["optimizer"] for row in rows.values()} == set(SUPPORTED_OPTIMIZERS)
        assert all(row["calibration"]["evaluations"] > 0 for arm, row in rows.items() if arm != report["anchor_arm"])
    if name == "attnres_2x2x2_factorial":
        assert len(rows) == 8
        assert len(report["single_factor_contrasts"]) == 12
        for contrast in report["single_factor_contrasts"]:
            left, right = rows[contrast["reference_arm"]], rows[contrast["arm"]]
            changed = {
                key for key in left["factor_settings"] if left["factor_settings"][key] != right["factor_settings"][key]
            }
            assert changed == {contrast["factor"]}
            assert contrast["delta_val_bpb"] == pytest.approx(right["val_bpb"] - left["val_bpb"])
    _assert_portable_finite(report)


EXPECTED_CONJECTURE_LABS = (
    "beta_householder_bf16_ceiling",
    "v_quant_mxfp8_causality_leak",
    "expert_choice_future_leakage_vs_dlm",
    "attention_key_shift_invariance",
    "rope_slash_pattern_and_drope",
    "shortconv_kv_alignment_and_dynamic",
    "ttt_mlp_layer1_fight",
    "lact_dot_vs_squared_loss",
    "dlm_multiepoch_and_order_mixture",
    "rlvr_mismatch_tis_gspo_rzero",
    "sparse_rl_lora_bf16_vanishing_sr",
    "hyperball_angular_lr_control",
    "muon_momentum_warmup_and_contra_soft",
    "rht_protected_moe_combine",
    "neumann_flashbias_stochastic_spec_oracles",
    "engram_wd_phonebook_and_nc1_tracking",
    "fp4_tail_exposure_cdf_odo_and_cancellation",
    "swa_expert_collapse_sink_rescue",
    "hybrid_competing_learning",
    "asymmetric_householder_2n_blowup",
    "stable_gdn2_sqrt_t_bound",
    "model_carving_vs_batch_early_exit",
    "platos_key_procrustes_transfer",
    "convextok_lp_bound_and_i32_audit",
    "loop_moe_router_specialization_vs_collapse",
    "loop_kv_augmentation_idempotence_and_cache_oracle",
    "loop_residual_conditioning_and_depth_stability",
    "mor_moe_joint_routing_and_fragmentation",
    "sparse_moe_algorithmic_vs_executed_flops_audit",
    "mla_qknorm_absorption_and_loop_count_params_oracle",
    "derf_vs_dyt_and_norm_jacobian_bounds",
    "dr_grpo_and_gmpo_variance_stability",
    "gdn2_spectral_clamp_vs_jproj",
    "stiefel_analytic_msign_vs_lbfgs",
    "situ_glu_vs_swiglu_alignment",
    "moegate_renorm_and_scoring_rules",
    "precond_gdn_atk_eigenstability",
    "momentum_deltanet_and_gka_parity",
    "stickbreaking_parallax_and_cla_kv",
    "polar_express_vs_ns_and_psgd_shampoo",
    "doc_packing_and_kv_quant_fidelity",
    "completep_and_posttrain_invariants",
    "universal_scaling_collapse_and_extrapolation",
    "pion_isospectral_preservation_and_descent",
    "per_role_frobenius_norm_and_router_drift",
)


def test_all_forty_five_conjecture_labs_registered_and_aggregated(monkeypatch):
    import tinyarch_lab.experiments.conjectures as conjectures

    expected = set(EXPECTED_CONJECTURE_LABS)
    assert len(expected) == 45
    assert set(conjectures.CONJECTURE_LABS) == expected
    monkeypatch.setattr(
        conjectures,
        "run_conjecture",
        lambda lab_id, *, fast=False, seed=42: {
            "id": lab_id,
            "verdict": "verified",
            "metrics": {"ok": 1.0},
            "hypothesis": "h",
            "controls": "c",
            "caveat": "v",
            "source_provenance": "p",
        },
    )
    report = conjectures.run_all_conjectures(fast=True)
    assert report["lab_count"] == 45
    assert len(report["labs"]) == 45
    assert {lab["id"] for lab in report["labs"]} == expected
    _assert_portable_finite(report)


@pytest.mark.parametrize("lab_id", sorted(EXPECTED_CONJECTURE_LABS))
def test_conjecture_lab_returns_finite_portable_evidence(lab_id):
    from tinyarch_lab.experiments.conjectures import run_conjecture

    lab = run_conjecture(lab_id, fast=True)
    assert lab["id"] == lab_id
    assert isinstance(lab["metrics"], dict) and lab["metrics"], lab_id
    assert lab["verdict"] in {"verified", "falsified", "mixed", "mechanism_demonstrated"}
    for key in ("hypothesis", "controls", "caveat", "source_provenance"):
        assert lab[key], (lab_id, key)
    _assert_portable_finite(lab)


def test_conjecture_reproducibility_and_caller_rng_restoration():
    import torch

    from tinyarch_lab.experiments.conjectures import run_conjecture

    before = torch.random.get_rng_state().clone()
    threads = torch.get_num_threads()
    first = run_conjecture("v_quant_mxfp8_causality_leak", fast=True, seed=7)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert torch.get_num_threads() == threads
    second = run_conjecture("v_quant_mxfp8_causality_leak", fast=True, seed=7)
    assert first["metrics"] == second["metrics"]
    assert first["verdict"] == second["verdict"]
    with pytest.raises(ValueError, match="Unknown conjecture"):
        run_conjecture("not_a_lab", fast=True)


@pytest.mark.parametrize("cost_kind", ["affine", "quadratic", "gram_transition"])
@pytest.mark.parametrize("target_kind", ["below", "above", "exact", "between", "tie"])
def test_calibration_secant_preserves_exact_grid_minimum(monkeypatch, cost_kind, target_kind):
    import tinyarch_lab.protocol.calibrate as module
    from tinyarch_lab.models.config import LMConfig

    config = LMConfig(d_model=32, n_heads=2, n_kv_heads=1, head_dim=16, d_ff=64)
    costs = {
        "affine": lambda width: 128 + 16 * width,
        "quadratic": lambda width: 128 + width * width,
        "gram_transition": lambda width: 128 + 16 * width + min(width, 32) ** 2 * width,
    }
    cost = costs[cost_kind]
    targets = {
        "below": cost(4) - 1,
        "above": cost(384) + 1,
        "exact": cost(93),
        "between": cost(93) + (cost(94) - cost(93)) / 3,
        "tie": (cost(93) + cost(94)) / 2,
    }
    target = targets[target_kind]
    calls = []
    optimizer_key = module.OPTIMIZER_COST_KEYS["muon_hybrid"]

    def audit(candidate, *, optimizer_step_tokens):
        assert optimizer_step_tokens == 64
        calls.append(candidate.d_ff)
        value = cost(candidate.d_ff)
        return {"unknown_ops": {}, "flops_per_token": value, "flops_per_token_by_optimizer": {optimizer_key: value}}

    monkeypatch.setattr(module, "audit_model_cost", audit)
    calibrated, info = module.calibrate_to_anchor(
        config, target, tolerance=0.015, step=1, min_mult=0.125, max_mult=12, optimizer_step_tokens=64
    )
    expected = min(range(4, 385), key=lambda width: abs(cost(width) / target - 1))
    assert calibrated.d_ff == expected
    assert info["rel_error"] == abs(cost(expected) / target - 1)
    assert info["matched"] == (info["rel_error"] <= 0.015)
    assert info["evaluations"] == len(calls) == len(set(calls))
    if cost_kind == "affine" and target_kind in {"exact", "between", "tie"}:
        assert len(calls) <= 4


def test_triple_calibration_forwards_precision_bounds_and_optimizer(monkeypatch):
    import tinyarch_lab.protocol.calibrate as module
    from tinyarch_lab.models.config import LMConfig

    config = LMConfig()
    anchor = {
        "flops_per_token": 100,
        "params_active": 10,
        "kv_or_state_bytes_per_token": 2,
        "seq_len": 8,
        "fixed_state_bytes": 4,
        "optimizer_step_tokens": 64,
    }
    observed = {}

    def calibrate(candidate, target, **kwargs):
        assert candidate is config and target == 100
        observed.update(kwargs)
        return candidate, {"matched": True, "rel_error": 0, "audit": dict(anchor)}

    monkeypatch.setattr(module, "calibrate_to_anchor", calibrate)
    calibrated, info = module.calibrate_triple_aligned(
        config,
        anchor,
        tolerance=0.015,
        step=1,
        min_mult=0.125,
        max_mult=12,
        optimizer="adamw",
        optimizer_step_tokens=128,
    )
    assert calibrated is config
    assert observed == {
        "tolerance": 0.015,
        "step": 1,
        "min_mult": 0.125,
        "max_mult": 12,
        "optimizer": "adamw",
        "optimizer_step_tokens": 128,
    }
    assert info["triple_alignment"] == {
        "flops_rel_err": 0,
        "active_param_ratio": 1,
        "cache_bytes_ratio": 1,
        "triple_aligned": True,
    }


def test_export_redacts_host_identity_and_paths_without_losing_web_urls(monkeypatch):
    from pathlib import Path as LocalPath

    import tinyarch_lab.experiments.export_data as module

    monkeypatch.setattr(module.socket, "gethostname", lambda: "private-person-host." + "local")
    monkeypatch.setattr(module.getpass, "getuser", lambda: "private-person")
    value = {
        "hostname": "private-person-host." + "local",
        "nested": {
            "host": "other-private-host",
            "message": "private-person on PRIVATE-PERSON-HOST." + "local " + "/" + "home/private-person/run",
            "short_host": "private-person-host",
            "file": LocalPath("/tmp/private-run"),
            "windows": "C:\\private\\run",
            "url": "https://example.org/papers/123",
        },
    }
    clean = module._sanitize(value)
    encoded = json.dumps(clean, allow_nan=False)
    for secret in ("/" + "home/", "/tmp/", "private-person", "private-host", "C:\\"):
        assert secret not in encoded.lower()
    assert "hostname" not in clean and "host" not in clean["nested"]
    assert clean["nested"]["url"] == value["nested"]["url"]
    assert clean["nested"]["short_host"] == "[redacted-identity]"
    assert clean["nested"]["message"] == "[redacted-identity] on [redacted-identity] [redacted-path]"
    for nonfinite in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            module._sanitize({"nested": [nonfinite]})


def test_observatory_export_wiring_atlas_counts_and_strict_json(monkeypatch, tmp_path):
    import tinyarch_lab.experiments.ablations as ablations
    import tinyarch_lab.experiments.conjectures as conjectures
    import tinyarch_lab.experiments.export_data as module
    import tinyarch_lab.experiments.runner as runner

    monkeypatch.delenv("TINYARCH_LAB_METHOD_PATHS", raising=False)
    # Exercise export composition and every canonical metadata entry without
    # repeating the model-cost audits covered by the protocol/model tests.
    audited = []

    def audit(config, *, optimizer_step_tokens):
        assert optimizer_step_tokens == 4096
        audited.append(config.fingerprint)
        return {**dict.fromkeys(module._COST_FIELDS, 100), "unknown_ops": {}, "elapsed_seconds": 0.1}

    monkeypatch.setattr(module, "audit_model_cost", audit)
    sections = ("isoflop", "scaling", "mup", "parity", "optimizers", "systems")
    benchmark = {name: {"measured": name} for name in sections}
    monkeypatch.setattr(runner, "run_full_benchmark", lambda *, fast, **kwargs: dict(benchmark))
    monkeypatch.setattr(
        ablations,
        "run_all_ablation_suites",
        lambda *, fast, **kwargs: {"suites": {name: {"suite": name} for name in ablations.ABLATION_SUITES}},
    )
    monkeypatch.setattr(
        conjectures,
        "run_all_conjectures",
        lambda *, fast, **kwargs: {"labs": [{"id": name} for name in conjectures.CONJECTURE_LABS], "lab_count": 45},
    )
    vertical = {name: {"completed": True} for name in ("dlm_multiepoch", "rlvr_compare", "gym_demo")}
    monkeypatch.setattr(module, "run_vertical_tracks", lambda *, fast: vertical)
    paths = module.export_observatory_data(tmp_path, fast=True)
    assert [path.name for path in paths] == ["benchmark_data.json", "research_atlas.json"]
    exported, atlas = [json.loads(path.read_text()) for path in paths]
    expected_keys = {*sections, "ablations", "conjectures", "vertical_tracks", "universal_scaling_reference"}
    assert set(exported) == expected_keys
    assert (tmp_path / "fixed_tpp_ladder.json").is_file()
    for name in sections:
        expected_sec = (
            {**benchmark[name], "tier": "T0", "tier_label": "T0 Micro-CPU Reference"}
            if name in ("isoflop", "scaling", "mup")
            else benchmark[name]
        )
        assert exported[name] == expected_sec
    assert set(exported["ablations"]["suites"]) == set(ablations.ABLATION_SUITES)
    assert len(exported["ablations"]["suites"]) == 24
    assert {lab["id"] for lab in exported["conjectures"]["labs"]} == set(conjectures.CONJECTURE_LABS)
    assert exported["conjectures"]["lab_count"] == len(exported["conjectures"]["labs"]) == 45
    assert exported["vertical_tracks"] == vertical
    assert atlas["preset_count"] == len(atlas["presets"]) == len(audited) == 298
    assert atlas["plugin_count"] == len(atlas["plugins"]) >= 16
    assert len(atlas["engineering_rules"]) == 31
    assert atlas["schema"] == "tinyarch-lab-research-atlas-v1"
    assert len(atlas["design_timeline"]) == 7
    assert atlas["landscape"]["preset_count"] == 298
    assert atlas["landscape"]["plugin_count"] == atlas["plugin_count"] >= 16
    assert atlas["landscape"]["domain_count"] == len(atlas["landscape"]["domains"]) == 12
    assert atlas["landscape"]["rule_count"] == 31
    for path in paths:
        _assert_portable_finite(json.loads(path.read_text()))
    assert all("config" not in row and "config_summary" in row for row in atlas["presets"])
    assert all(row["cost_audit_complete"] for row in atlas["presets"])
    for row in atlas["presets"]:
        for field in (
            "params_effective",
            "params_dense_equiv",
            "effective_depth",
            "algorithmic_flops_per_token",
            "executed_reference_flops_per_token",
            "cost_basis",
            "comparison_basis",
        ):
            assert field in row and field in row["cost_audit"]
        for field in (
            "loop_repeats",
            "loop_share_global_kv",
            "moe_expert_dim",
            "moe_latent_dim",
            "moe_loop_router_mode",
        ):
            assert field in row and field in row["config_summary"]
    assert all("path" not in plugin for plugin in atlas["plugins"].values())
    for value in (exported, atlas):
        _assert_portable_finite(value)
    before = [path.read_bytes() for path in paths]
    monkeypatch.setattr(module, "run_vertical_tracks", lambda *, fast: {"invalid": float("nan")})
    with pytest.raises(ValueError, match="Non-finite"):
        module.export_observatory_data(tmp_path, fast=True)
    assert [path.read_bytes() for path in paths] == before


def test_compact_export_preserves_measurements_and_top_level_protocol():
    from tinyarch_lab.experiments.export_data import _compact_benchmark

    measurements = {
        "triple_alignment": {"triple_aligned": False},
        "delta_val_bpb": 0.1,
        "delta_mqar_acc": -0.2,
        "factor_settings": {"output_gate": True},
        "comparison_basis": "iso_architecture_fixed_tokens",
        "learning_curve": [3.2, 3.1],
        "health": {"nll_p99": 4.5},
    }
    row = {
        **measurements,
        "health_curve": [{"nll_p99": 4.5}],
        "uncalibrated_config": {"d_ff": 256},
        "protocol": {"name": "row"},
        "config": {"d_model": 32, "d_ff": 192, "verbose_extra": "unused"},
        "effective_rank_by_parameter": {"layer.weight": 2.5},
        "cost_audit": {
            "params_total": 100,
            "params_active": 80,
            "params_effective": 89.4,
            "flops_per_token": 200,
            "fixed_state_bytes": 16,
            "kv_or_state_bytes_per_token": 32,
            "op_breakdown": {"matmul": 200},
        },
        "calibration": {
            "matched": False,
            "rel_error": 0.02,
            "adjusted_field": "d_ff",
            "calibrated_width": 192,
            "evaluations": 7,
            "audit": {"large": []},
        },
    }
    source = {"protocol": {"name": "frozen"}, "ablations": {"results": [row]}}
    compact = _compact_benchmark(source)
    assert compact["protocol"] == source["protocol"]
    result = compact["ablations"]["results"][0]
    assert all(result[key] == value for key, value in measurements.items())
    assert not {"protocol", "health_curve", "uncalibrated_config"} & result.keys()
    assert result["config_summary"] == {"d_model": 32, "d_ff": 192}
    assert "config" not in result and "effective_rank_by_parameter" not in result
    assert result["cost_audit"] == {key: value for key, value in row["cost_audit"].items() if key != "op_breakdown"}
    assert result["calibration"] == {key: value for key, value in row["calibration"].items() if key != "audit"}
    assert "health_curve" in row and "audit" in row["calibration"]


@pytest.mark.parametrize(
    "lab_id",
    [
        "stable_gdn2_sqrt_t_bound",
        "model_carving_vs_batch_early_exit",
        "platos_key_procrustes_transfer",
        "convextok_lp_bound_and_i32_audit",
    ],
)
def test_public_mechanism_labs_repeatable_metrics_and_contracts(lab_id):
    from tinyarch_lab.experiments.conjectures import run_conjecture

    first = run_conjecture(lab_id, fast=True, seed=42)
    second = run_conjecture(lab_id, fast=True, seed=42)
    assert {k: v for k, v in first.items() if k != "elapsed_seconds"} == {
        k: v for k, v in second.items() if k != "elapsed_seconds"
    }
    _assert_portable_finite(first)
    assert first["verdict"] in {"verified", "mechanism_demonstrated"}
    metrics = first["metrics"]
    if lab_id == "stable_gdn2_sqrt_t_bound":
        assert set(metrics["comparisons"]) == {"gdn2", "stable_gdn2"}
        stable = metrics["comparisons"]["stable_gdn2"]
        assert stable["max_abs_diff"] < 1e-4
        assert stable["state_max_abs_diff"] < 1e-4
        assert 0 < stable["bound_ratio"] <= 1
        assert stable["growth"][-1]["steps"] == metrics["steps"] >= 256
        assert stable["growth"][-1]["state_norm"] <= stable["sqrt_t_bound"]
        for row in stable["growth"]:
            assert row["norm_over_sqrt_t"] == pytest.approx(row["state_norm"] / math.sqrt(row["steps"]))
            assert 0 < row["bound_ratio"] <= 1
    elif lab_id == "model_carving_vs_batch_early_exit":
        rows = metrics["batch_sweep"]
        assert rows[0]["early_exit_utilization"] == pytest.approx(1)
        assert rows[-1]["expected_max_depth"] == pytest.approx(metrics["dense_depth"], abs=1e-5)
        for before, after in zip(rows, rows[1:]):
            assert after["expected_max_depth"] > before["expected_max_depth"]
            assert after["early_exit_utilization"] < before["early_exit_utilization"]
        for row in rows:
            assert row["static_carving_savings_fraction"] == 0.5
            assert row["static_carving_flops"] == row["batch_size"] * metrics["retained_static_sublayers"]
            assert row["early_exit_utilization"] == pytest.approx(
                row["ideal_compacted_flops"] / row["padded_batch_flops"]
            )
    elif lab_id == "platos_key_procrustes_transfer":
        assert metrics["gradient_steps"] == 0
        assert metrics["paired_fit_samples"] > 8
        assert metrics["held_out_samples"] > 8
        assert metrics["orthogonality_error"] < 1e-10
        assert metrics["held_out_relative_residual"] < 1e-10
        assert metrics["alpha"] == pytest.approx(1 / 1.7)
        assert metrics["transfer_retention"] == pytest.approx(1)
        assert metrics["aligned_transfer_accuracy"] > metrics["unaligned_transfer_accuracy"]
    else:
        raw, normalized = metrics["raw_pretokenization"], metrics["normalized_pretokenization"]
        # Unit-flow LP permits all substrings of length <= 4: each chunk
        # needs ceil(length/4) tokens, attainable by a feasible path.
        assert raw["lp_lower_bound"] == 4 * (1 + 1 + 1 + 1 + 2 + 1)
        assert normalized["lp_lower_bound"] == 4 * (1 + 1 + 1 + 1 + 1 + 2 + 1)
        for row in (raw, normalized):
            assert row["greedy_token_count"] >= row["lp_lower_bound"]
            assert row["greedy_minus_bound"] == row["greedy_token_count"] - row["lp_lower_bound"]
        assert raw["greedy_token_count"] > normalized["greedy_token_count"]
        assert raw["character_count"] != normalized["character_count"]
        assert metrics["int64_accumulation"] == sum(metrics["pair_counts"]) > metrics["int32_max"]
        assert metrics["int32_accumulation"] == metrics["int64_accumulation"] - 2**32 < 0
        assert metrics["overflow_verified"] is True


def test_isoflop_optional_param_parity_gate_preserves_protocol_valid_and_strict_triple_flag():
    from tinyarch_lab.protocol.fairness import evaluate_fairness_ledger

    iso_ledger = evaluate_fairness_ledger(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.25,
        max_rel_flops_err=0.015,
        max_rel_params_err=None,
        losses=[3.5, 3.2],
        final_loss=3.2,
        max_grad_norm=1.2,
        candidate_scores=[2.8, 2.81, 2.79],
        baseline_scores=[3.0, 3.01, 2.99],
        random_chance_floor=5.0,
        cluster_ids=[0, 1, 2],
        hpo_budget_matched=True,
        eval_mode="unweighted_bpb_probe",
    )
    assert iso_ledger.protocol_valid is True
    assert iso_ledger.triple_aligned is False
    assert iso_ledger.rel_params_err == pytest.approx(0.25)
    assert "rel_params_err_exceeded" not in iso_ledger.disqualification_reasons

    strict_ledger = evaluate_fairness_ledger(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.25,
        max_rel_flops_err=0.015,
        max_rel_params_err=0.15,
        losses=[3.5, 3.2],
        final_loss=3.2,
        max_grad_norm=1.2,
        candidate_scores=[2.8, 2.81, 2.79],
        baseline_scores=[3.0, 3.01, 2.99],
        random_chance_floor=5.0,
        cluster_ids=[0, 1, 2],
        hpo_budget_matched=True,
        eval_mode="unweighted_bpb_probe",
    )
    assert strict_ledger.protocol_valid is False
    assert strict_ledger.triple_aligned is False
    assert "rel_params_err_exceeded" in strict_ledger.disqualification_reasons


def test_is_run_healthy_checks_real_telemetry_alerts_grad_spike_and_val_loss():
    from tinyarch_lab.experiments.fair_sweep import _is_run_healthy

    assert (
        _is_run_healthy(
            {"val_loss": 3.2, "val_bpb": 3.1, "health": {"alerts": []}, "health_curve": [{"grad_norm": 4.2}]}
        )
        is True
    )
    assert _is_run_healthy({"val_loss": 3.2, "health": {"alerts": ["gradient_explosion"]}}) is False
    assert _is_run_healthy({"val_loss": 3.2, "health": {"alerts": ["loss_tail_spike"]}}) is False
    assert _is_run_healthy({"val_loss": float("nan"), "health": {"alerts": []}}) is False
    assert (
        _is_run_healthy({"val_loss": 3.2, "health": {"alerts": []}, "health_curve": [{"pre_clip_grad_norm": 182.0}]})
        is False
    )
    assert (
        _is_run_healthy(
            {
                "val_loss": 3.2,
                "health": {"alerts": []},
                "learning_curve": [{"train_loss": 3.1}, {"train_loss": 3.0}, {"train_loss": 3.0}, {"train_loss": 25.0}],
            }
        )
        is False
    )
