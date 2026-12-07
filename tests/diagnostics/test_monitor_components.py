"""Regression tests for specialist diagnostic monitors, probes, hooks, and rules."""

from __future__ import annotations

import json
import math
import shutil

import pytest
import torch

from tinyarch_lab.checks.public import check_public_repo
from tinyarch_lab.diagnostics import (
    MONITOR_REGISTRY,
    DiagnosticsHookSession,
    MonitorSuite,
    PerLoopTranscoderProbe,
    PrecisionAndRLVRMonitor,
    compute_halting_calibration,
    compute_latent_overthinking_metrics,
    compute_layer_cka_matrix,
    diagnose_run,
    evaluate_health,
    probe_coda_lens,
    probe_loop_kv_tim,
    run_real_depthbench,
)
from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint


def strict_json(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def _hook_inventory(model):
    return [(tuple(m._forward_hooks), tuple(m._forward_pre_hooks)) for m in model.modules()]


def _micro_model(preset: str, **overrides):
    torch.manual_seed(7)
    base = dict(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=3,
    )
    base.update(overrides)
    cfg = get_preset(preset, **base)
    return cfg, build_model(cfg).eval()


def test_monitor_suite_registry_cleanup_and_batched_moe_fast_path(monkeypatch):
    assert set(MONITOR_REGISTRY) == {"moe", "loop", "depth_residual", "mixers", "precision_rlvr"}
    with pytest.raises(ValueError, match="Unknown monitor component"):
        MonitorSuite(torch.nn.Linear(4, 4), components=["nonexistent"])

    cfg, model = _micro_model("t3_looped_r4_moe", moe_num_experts=2)
    fp_before = method_source_fingerprint(cfg)
    weights_before = [p.detach().clone() for p in model.parameters()]
    inv_before = _hook_inventory(model)
    tokens = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    expected = model(tokens)["logits"]

    def fail_expert(*args, **kwargs):
        pytest.fail("Batched MoE dispatch fell back to per-expert forward")

    for router in (m for m in model.modules() if isinstance(m, MoEFFN)):
        for expert in router.experts:
            monkeypatch.setattr(expert, "forward", fail_expert)

    with MonitorSuite(model) as suite:
        assert _hook_inventory(model) != inv_before
        out = model(tokens)["logits"]
        summary = strict_json(suite.summarize())
        alerts = strict_json(suite.evaluate())

    assert _hook_inventory(model) == inv_before
    assert method_source_fingerprint(cfg) == fp_before
    for p, w0 in zip(model.parameters(), weights_before):
        assert torch.equal(p, w0)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert isinstance(alerts, list)
    assert summary["moe_cross_loop_jaccard_matrix"]
    assert len(summary["moe_cross_loop_jaccard_matrix"]) == cfg.loop_repeats


def test_moe_monitor_quantiles_bias_velocity_specialization_and_cross_loop():
    cfg, model = _micro_model(
        "t3_looped_r4_moe",
        moe_num_experts=4,
        moe_top_k=2,
        moe_num_shared=1,
        moe_balance="aux_free",
    )
    tokens = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    routers = [m for m in model.modules() if isinstance(m, MoEFFN)]
    assert routers

    with MonitorSuite(model, components=["moe"]) as suite:
        model(tokens)
        with torch.no_grad():
            for r in routers:
                r.bias.add_(torch.tensor([0.2, -0.2, 0.1, -0.1]))
        model(tokens)
        with torch.no_grad():
            for r in routers:
                r.bias.add_(torch.tensor([-0.3, 0.3, -0.2, 0.2]))
        model(tokens)
        summary = strict_json(suite.summarize())

    for key in (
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
        "routing_entropy_by_step",
        "moe_load_gini_by_step",
        "moe_cross_loop_jaccard_matrix",
        "moe_cross_loop_logit_drift",
    ):
        assert key in summary, f"missing {key}"

    assert summary["moe_margin_p01"] <= summary["moe_margin_p10"]
    assert summary["moe_bias_velocity"] == pytest.approx(0.3, abs=1e-5)
    assert summary["moe_bias_flip_frac"] == pytest.approx(1.0)
    assert summary["moe_routed_to_shared_rms_ratio"] >= 0.0
    jmat = summary["moe_cross_loop_jaccard_matrix"]
    assert len(jmat) == cfg.loop_repeats
    for i in range(cfg.loop_repeats):
        assert jmat[i][i] == pytest.approx(1.0)
    assert set(summary["routing_entropy_by_step"]) == {str(i) for i in range(cfg.loop_repeats)}
    assert set(summary["moe_load_gini_by_step"]) == {str(i) for i in range(cfg.loop_repeats)}


def test_moe_zero_expert_skip_frac():
    _, model = _micro_model("moe_zero_top_p", n_layers=2, moe_num_experts=4, moe_num_zero_experts=2)
    tokens = torch.tensor([[1, 2, 3, 4]])
    with MonitorSuite(model, components=["moe"]) as suite:
        model(tokens)
        summary = strict_json(suite.summarize())
    assert 0.0 <= summary["moe_zero_expert_skip_frac"] <= 1.0


def test_loop_monitor_and_probes():
    cfg, prc_model = _micro_model("loop_prc", n_layers=3, loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
    tokens = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    targets = torch.tensor([[2, 3, 4, 5], [5, 6, 7, 8]])

    with MonitorSuite(prc_model, components=["loop"]) as suite:
        prc_model(tokens)
        summary = strict_json(suite.summarize())

    assert {"prelude", "core", "coda"} <= set(summary["stage_hidden_rms"])
    assert {"prelude", "core", "coda"} <= set(summary["stage_effective_rank"])
    assert set(summary["stage_delta_rel_by_pass"]) == {"1", "2"}
    assert 0.0 <= summary["loop_lazy_token_frac"] <= 1.0
    assert summary["loop_contraction_ratio"] >= 0.0
    assert set(summary["attn_sink_rms_by_pass"]) == {"0", "1", "2"}
    assert summary["attn_sink_escalation_ratio"] >= 1.0 - 1e-6
    assert summary["loop_kv_fixed_point_drift"] >= 0.0

    overthink = strict_json(compute_latent_overthinking_metrics(prc_model, tokens, targets))
    assert overthink["num_passes"] == 3
    assert len(overthink["infiloop_gamma_trajectory"]) == 2
    assert 0.0 <= overthink["loop_argmax_flip_rate"] <= 1.0
    assert 0.0 <= overthink["loop_right_to_wrong_frac"] <= 1.0

    tim = strict_json(probe_loop_kv_tim(prc_model, tokens))
    assert tim["schema"] == "tinyarch-lab-loop-kv-tim-v1"
    assert set(tim["per_pass_drift"]) == {"0->1", "1->2"}
    assert tim["loop_kv_fixed_point_drift"] >= 0.0

    transcoder = PerLoopTranscoderProbe(cfg.d_model, n_features=32, top_k=4)
    tc_report = strict_json(transcoder.probe(prc_model, tokens, fit_steps=4))
    assert tc_report["num_passes"] == 3
    assert 0.0 <= tc_report["feature_reuse_jaccard"] <= 1.0
    assert 0.0 <= tc_report["feature_bifurcation_frac"] <= 1.0

    cka = strict_json(compute_layer_cka_matrix(prc_model, tokens, include_random_baseline=True))
    n_slots = cka["num_slots"]
    assert n_slots == 5
    for i in range(n_slots):
        assert cka["cka_matrix"][i][i] == pytest.approx(1.0)
    assert "random_baseline_cka_mean" in cka

    # Halting calibration on Ouro model.
    _, ouro_model = _micro_model("loop_ouro", n_layers=2, loop_repeats=3)
    with torch.no_grad():
        stack_out = ouro_model._encode(tokens)[1]
    calib = strict_json(compute_halting_calibration(stack_out["exits"], stack_out["halts"], targets, ouro_model))
    assert 1.0 <= calib["expected_ponder_depth"] <= 3.0
    assert calib["ponder_entropy"] >= 0.0
    assert -1.0 <= calib["halting_ce_gain_corr"] <= 1.0
    assert calib["oracle_exit_ce_gap"] >= -1e-6


def test_depth_residual_monitor_quadrants_aggregators_hc_and_depthbench():
    # 1. Looped AttnRes with untied queries -> all 4 quadrants + untied query cos drift.
    _, looped_ar = _micro_model(
        "loop_attnres_moe",
        n_layers=4,
        loop_repeats=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        moe_num_experts=2,
        loop_untie_attnres_queries=True,
    )
    tokens = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    with MonitorSuite(looped_ar, components=["depth_residual"]) as suite:
        looped_ar(tokens)
        ar_summary = strict_json(suite.summarize())

    quad_sum = (
        ar_summary["attnres_mass_v0_sink"]
        + ar_summary["attnres_mass_same_pass_earlier"]
        + ar_summary["attnres_mass_prev_pass_earlier_phys"]
        + ar_summary["attnres_mass_prev_pass_future_phys"]
    )
    assert quad_sum == pytest.approx(1.0, abs=1e-4)
    assert ar_summary["attnres_mass_prev_pass_future_phys"] > 0.0
    assert 0.0 <= ar_summary["attnres_sliding_window_mass"] <= 1.0
    assert 0.0 <= ar_summary["attnres_v0_deadzone_frac"] <= 1.0
    assert ar_summary["attnres_kv_norm_ratio"] >= 1.0 - 1e-5
    assert ar_summary["attnres_msg_to_input_rms"] > 0.0
    assert ar_summary["attnres_untied_query_cos_drift"] >= 0.0

    # 2. Looped aggregators: MoLA, LoopRes, ALF, FinalLoopMixtureGate.
    for preset, key in (
        ("molt_r", "mola_loop_entropy"),
        ("loopres_gqa", "loopres_window_entropy"),
        ("alf_gqa", "alf_depth_entropy"),
        ("final_loop_mixture", "final_loop_branch_entropy"),
    ):
        _, mod = _micro_model(preset, n_layers=3, loop_repeats=3)
        with MonitorSuite(mod, components=["depth_residual"]) as suite:
            mod(tokens)
            res = strict_json(suite.summarize())
        assert key in res and res[key] >= 0.0

    # 3. All DepthResidualAggregator modes.
    for mode in ("mhar", "lr_attnres", "moda", "msar", "whitematter", "ldm", "denseformer", "mudd"):
        _, mod = _micro_model("dense_gqa", residual=mode, n_layers=2)
        with MonitorSuite(mod, components=["depth_residual"]) as suite:
            mod(tokens)
            res = strict_json(suite.summarize())
        assert res["attnres_depth_entropy"] >= 0.0

    # 4. All HyperConnectionRouter modes.
    for hc_mode in ("hc", "ihc", "simple_hc", "xhc", "loom_hc", "mhc", "mhc_lite", "go_mhc"):
        extra = {"loom_streams": 4} if hc_mode == "loom_hc" else {}
        _, mod = _micro_model("dense_gqa", residual=hc_mode, hc_streams=4, n_layers=2, **extra)
        with MonitorSuite(mod, components=["depth_residual"]) as suite:
            mod(tokens)
            res = strict_json(suite.summarize())
        assert res["hc_streams"] == 4
        assert res["hc_stream_effective_rank"] >= 1.0 - 1e-4
        assert 0.0 <= res["hc_stream_max_cos"] <= 1.0 + 1e-5
        assert "mhc_doubly_stochastic_err" in res
        assert "branch_to_residual_rms_min" in res

    # 5. DepthBench on dense and looped models.
    _, dense_mod = _micro_model("dense_gqa", n_layers=4)
    db_dense = strict_json(run_real_depthbench(dense_mod, tokens))
    assert db_dense["schema"] == "tinyarch-lab-depthbench-v1"
    assert len(db_dense["adjacent_angular_distances"]) == 3
    assert db_dense["layer_skip_sensitivity"]
    assert db_dense["permutation_sensitivity"]

    db_loop = strict_json(run_real_depthbench(looped_ar, tokens))
    assert len(db_loop["arloop_pass_ablation"]) == 3


def test_mixers_monitor_and_kda_preclamp_overflow():
    _, model = _micro_model("hybrid_kda_mla_3_1", n_layers=4, qk_norm=False)
    kda_mixer = next(m for m in model.modules() if isinstance(m, LinearAttentionMixer))
    with torch.no_grad():
        kda_mixer.A_log.fill_(3.0)
        kda_mixer.decay_proj.weight.zero_()
        kda_mixer.decay_proj.bias.fill_(2.0)  # -exp(3) * softplus(2) ~ -42.7 -> *16 < -80 before clamp!
        kda_mixer.beta_proj.weight.zero_()
        kda_mixer.beta_proj.bias.fill_(10.0)
    tokens = torch.tensor([[1, 2, 3, 4]])

    with MonitorSuite(model, components=["mixers"]) as suite:
        model(tokens)
        summary = strict_json(suite.summarize())

    assert summary["kda_preclamp_min_log_decay"] < -5.0
    assert summary["kda_safe_gate_overflow_risk"] is True
    assert summary["effective_beta_k_sq_max"] >= 1.94
    assert summary["beta_near_limit_frac"] >= 0.0
    assert summary["dt_bias_horizon_max"] > 0.0
    assert summary["linear_state_effective_rank"] >= 0.0
    assert "attn_logit_mean" in summary
    assert "attn_logit_centered_max" in summary
    assert "attn_norm_entropy" in summary
    assert summary["norm_gamma_absmax"] >= 1.0

    # Also verify DiagnosticsHookSession computes preclamp risk & effective_beta_k_sq_max.
    with DiagnosticsHookSession(model) as session:
        model(tokens)
        hs = strict_json(session.summarize())
    assert hs["kda_safe_gate_overflow_risk"] is True
    assert min(hs["kda_preclamp_min_log_decay"]) < -5.0
    assert max(hs["effective_beta_k_sq_max"]) >= 1.94


def test_precision_rlvr_monitor_and_extended_hooks():
    _, model = _micro_model("dense_gqa", n_layers=2, precision_sim="fp8_tensor", logit_softcap=15.0)
    tokens = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    targets = torch.tensor([[2, 3, 4, 5], [3, 4, 5, 6]])

    with MonitorSuite(model, components=["precision_rlvr"]) as suite:
        model(tokens, targets=targets)
        pr_mon = suite.get("precision_rlvr")
        assert isinstance(pr_mon, PrecisionAndRLVRMonitor)
        pr_mon.observe_tensor(torch.tensor([500.0, 0.0, 1e-40]), mode="fp8_tensor")
        pr_mon.observe_tensor(torch.tensor([70000.0, 0.0, 1e-40]), mode="fp16")
        snap = pr_mon.ingest_rlvr_snapshot(
            logp_train=torch.tensor([[-1.0, -2.0], [-1.0, -2.0]]),
            logp_rollout=torch.tensor([[-1.0, -2.0], [-1.0, -2.0]]),
            rewards=torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
            router_match_mask=torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
            router_replay_applicable=True,
            staleness=[2.0, 10.0],
            policy_entropy=0.5,
            ref_entropy=0.8,
        )
        assert snap["rlvr_all_pass_group_frac"] == pytest.approx(0.5)
        assert snap["rlvr_all_fail_group_frac"] == pytest.approx(0.5)
        summary = strict_json(suite.summarize())
        alerts = strict_json(suite.evaluate())

    assert summary["quant_exceedance_frac"] > 0.0
    assert summary["quant_endpoint_frac"] > 0.0
    assert "quant_underflow_to_zero_frac" in summary
    assert "logit_mean" in summary
    assert 0.0 <= summary["softcap_saturation_frac"] <= 1.0
    assert summary["softmax_zero_grad_ratio"] >= 0.0
    assert summary["rlvr_ess_ratio"] == pytest.approx(1.0)
    assert summary["rlvr_router_replay_agreement"] == pytest.approx(0.75)
    assert summary["rlvr_avg_staleness"] == pytest.approx(6.0)
    assert summary["rlvr_max_staleness"] == pytest.approx(10.0)
    assert summary["rlvr_entropy_drift"] == pytest.approx(-0.3)

    alert_codes = {a["code"] for a in alerts}
    assert {"rlvr_staleness_high", "rlvr_router_replay_drift"} <= alert_codes

    # Verify DiagnosticsHookSession with include_extended_monitors=True and routing_entropy_step_k.
    _, looped_moe = _micro_model("t3_looped_r4_moe", moe_num_experts=2)
    with DiagnosticsHookSession(looped_moe, include_extended_monitors=True) as session:
        looped_moe(tokens)
        raw_metrics = session.summarize()
        raw_metrics.pop("expert_counts", None)
        raw_metrics.pop("expert_counts_by_router", None)
        metrics = strict_json(raw_metrics)
    assert "routing_entropy_step_0" in metrics
    assert "routing_entropy_step_1" in metrics
    assert "extended_monitors" in metrics
    assert "moe_margin_p01" in metrics["extended_monitors"]


def test_rules_only_fire_when_present_and_respect_gates():
    # Healthy baseline without specialist metrics triggers zero new alerts.
    clean = evaluate_health(
        [
            {
                "step": 1,
                "input_rms": 1.0,
                "hc_stream_effective_rank": 1.0,
                "hc_streams": 2,
                "router_replay_agreement": 0.5,
                "router_replay_applicable": False,
            }
        ]
    )
    assert clean == []

    rows = [
        {
            "step": i,
            "effective_beta_k_sq_max": 1.96,
            "moe_margin_p01": 1e-4,
            "moe_bias_flip_frac": 0.75,
            "moe_expert_weight_cos_max": 0.99,
            "loop_lazy_token_frac": 0.95,
            "loop_right_to_wrong_frac": 0.3,
            "loop_kv_fixed_point_drift": 0.6,
            "attn_sink_escalation_ratio": 12.0,
            "attnres_mass_v0_sink": 0.7,
            "hc_stream_effective_rank": 1.2,
            "hc_streams": 4,
            "branch_to_residual_rms_min": 1e-4,
            "norm_gamma_absmax": 35.0,
            "softmax_cancellation_risk": True,
            "importance_ess_ratio": 0.05,
            "rlvr_max_staleness": 9,
            "router_replay_agreement": 0.8,
            "router_replay_applicable": True,
        }
        for i in (1, 2, 3)
    ]
    alerts = strict_json(evaluate_health(rows))
    codes = {a["code"] for a in alerts}
    expected = {
        "effective_delta_beta_k_sq_overflow",
        "moe_router_margin_collapse",
        "moe_bias_oscillation",
        "moe_expert_representation_collapse",
        "loop_lazy_sink_collapse",
        "loop_latent_overthinking",
        "loop_kv_drift_high",
        "loop_sink_rms_escalation",
        "attnres_v0_sink_collapse",
        "hc_stream_rank_collapse",
        "branch_brain_dead_layer",
        "norm_gamma_explosion",
        "softmax_cancellation_risk",
        "rlvr_ess_collapse",
        "rlvr_staleness_high",
        "rlvr_router_replay_drift",
    }
    assert expected <= codes


def test_diagnose_run_tracks_new_families(tmp_path):
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps(
            {
                "step": 1,
                "moe_margin_p01": 0.1,
                "attnres_mass_v0_sink": 0.2,
                "rlvr_ess_ratio": 0.9,
                "quant_exceedance_frac": 0.0,
            }
        )
        + "\n"
    )
    report = strict_json(diagnose_run(tmp_path))
    assert report["status"] == "healthy"
    avail = report["coverage"]["metric_availability"]
    assert avail["moe"]["moe_margin_p01"] == 1
    assert avail["residual"]["attnres_mass_v0_sink"] == 1
    assert avail["rlvr"]["rlvr_ess_ratio"] == 1
    assert avail["precision"]["quant_exceedance_frac"] == 1


def test_new_monitor_files_are_public_clean(tmp_path):
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    diag_dir = repo_root / "tinyarch_lab" / "diagnostics"
    dst = tmp_path / "scan"
    (dst / "tinyarch_lab" / "diagnostics" / "monitors").mkdir(parents=True)
    (dst / "tests").mkdir(parents=True)
    for py in (diag_dir / "monitors").glob("*.py"):
        shutil.copyfile(py, dst / "tinyarch_lab" / "diagnostics" / "monitors" / py.name)
    for name in ("__init__.py", "hooks.py", "rules.py", "run.py"):
        shutil.copyfile(diag_dir / name, dst / "tinyarch_lab" / "diagnostics" / name)
    shutil.copyfile(__file__, dst / "tests" / Path(__file__).name)
    report = check_public_repo(dst)
    assert report["passed"], report["findings"]


def test_coda_right_to_wrong_uses_coda_logits_on_loop_prc():
    _, prc_model = _micro_model("loop_prc", n_layers=3, loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
    tokens = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    # Boost coda block output so coda predictions diverge across passes from raw pre-coda states.
    with torch.no_grad():
        for p in prc_model.blocks[-1].parameters():
            p.mul_(3.0)
    coda = probe_coda_lens(prc_model, tokens, return_pass_logits=True)
    pass_logits = coda["pass_logits"]
    preds = [lg.argmax(dim=-1) for lg in pass_logits]
    targets = preds[0].clone()
    overthink = strict_json(compute_latent_overthinking_metrics(prc_model, tokens, targets))
    assert overthink["used_coda_lens"] is True
    expected_rtw = float((preds[-1] != targets).float().mean().item())
    assert overthink["loop_right_to_wrong_frac"] == pytest.approx(expected_rtw)


def test_hook_reentrancy_no_double_count_and_no_duplicate_linear_callbacks():
    _, kda_model = _micro_model("hybrid_kda_mla_3_1", n_layers=4, qk_norm=False)
    _, moe_model = _micro_model("t3_looped_r4_moe", moe_num_experts=2, moe_num_shared=1)
    tokens = torch.tensor([[1, 2, 3, 4]])

    with DiagnosticsHookSession(kda_model, include_extended_monitors=False) as core_s:
        kda_model(tokens)
        core_sum = core_s.summarize()
    with DiagnosticsHookSession(kda_model, include_extended_monitors=True) as ext_s:
        for mod in kda_model.modules():
            if isinstance(mod, LinearAttentionMixer):
                if mod.beta_proj is not None:
                    assert len(ext_s._module_callbacks.get(mod.beta_proj, ())) == 1
                if mod.decay_proj is not None:
                    assert len(ext_s._module_callbacks.get(mod.decay_proj, ())) == 1
        kda_model(tokens)
        ext_sum = ext_s.summarize()

    assert ext_sum["effective_beta_k_sq_max"] == pytest.approx(max(core_sum["effective_beta_k_sq_max"]))

    with DiagnosticsHookSession(moe_model, include_extended_monitors=False) as moe_core:
        moe_model(tokens)
        mc_sum = moe_core.summarize()
    with DiagnosticsHookSession(moe_model, include_extended_monitors=True) as moe_ext:
        moe_model(tokens)
        me_sum = moe_ext.summarize()
    assert len(me_sum["attn_q_rms"]) == len(mc_sum["attn_q_rms"])
    assert len(me_sum["attn_k_rms"]) == len(mc_sum["attn_k_rms"])
    assert len(me_sum["swiglu_absmax_to_rms"]) == len(mc_sum["swiglu_absmax_to_rms"])


def test_precision_monitor_3d_shape_and_nvfp4_scaled_non_false_positive():
    mon = PrecisionAndRLVRMonitor()
    torch.manual_seed(0)
    # 3D [B, T, D] with non-finite entry should preserve D into RHT and mask non-finite out.
    x = torch.randn(2, 3, 32)
    x[0, 1, 5] = float("nan")
    mon.observe_tensor(x, mode="mxfp4_rht")
    s_rht = mon.summarize()
    assert math.isfinite(s_rht["quant_exceedance_frac"])
    assert s_rht["quant_exceedance_frac"] == pytest.approx(0.0)

    # N(0, 3^2) in scaled NVFP4 must NOT trigger false-positive unscaled > 6.0 exceedance.
    mon2 = PrecisionAndRLVRMonitor()
    torch.manual_seed(1)
    x_norm3 = torch.randn(4, 16, 64) * 3.0
    assert float((x_norm3.abs() > 6.0).float().mean().item()) > 0.02
    mon2.observe_tensor(x_norm3, mode="nvfp4")
    s_nvfp4 = mon2.summarize()
    assert s_nvfp4["quant_exceedance_frac"] == pytest.approx(0.0)


def test_depthbench_attnres_and_denseformer_layer_skip():
    tokens = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    for preset, overrides in (
        ("attnres", {"n_layers": 4}),
        ("dense_gqa", {"residual": "denseformer", "n_layers": 4}),
    ):
        _, mod = _micro_model(preset, **overrides)
        db = strict_json(run_real_depthbench(mod, tokens))
        assert all(v is not None and math.isfinite(v) for v in db["layer_skip_sensitivity"].values())
        assert all(v is not None and math.isfinite(v) for v in db["back_three_quarter_skip_kl"].values())

    _, looped_ar = _micro_model(
        "loop_attnres_moe",
        n_layers=4,
        loop_repeats=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        moe_num_experts=2,
    )
    db_loop = strict_json(run_real_depthbench(looped_ar, tokens))
    assert len(db_loop["arloop_pass_ablation"]) == 3
    assert all(entry["kl_to_base"] is not None for entry in db_loop["arloop_pass_ablation"])
