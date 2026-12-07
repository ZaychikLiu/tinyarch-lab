"""Tests for Universal Scaling Law (arXiv:2611.35517), Theorem-1 horizon scaling, and Fixed-TPP ladder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tinyarch_lab.checks.public import scan_text
from tinyarch_lab.data.core_eval import (
    CORE_22_TASKS,
    compute_core_logit_trajectory,
)
from tinyarch_lab.models.registry import PRESETS
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.protocol.spec import PROTOCOL_METADATA, PROTOCOLS
from tinyarch_lab.scaling import (
    closed_form_phi,
    fit_closed_form_phi,
    fit_universal_collapse,
    fit_universal_scaling_law,
    inverse_logit_accuracy,
    log_perplexity,
    logit_accuracy,
    make_synthetic_scaling_family,
    predict_early_stop_trajectory,
    scale_lr_wd_for_batch_and_horizon,
    schedule_shape,
    transform_downstream_trajectory,
    verify_scaling_ladder,
)
from tinyarch_lab.train import learning_rate

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("sched", ("cosine", "wsd", "wsd_cosine", "wsd_linear", "wsd_1sqrt", "constant"))
def test_schedule_shape_matches_train_learning_rate(sched):
    steps = 1000
    warmup = 50
    decay = 200
    xs = np.linspace(0.0, 1.0, 21)
    vec = schedule_shape(xs, schedule=sched, warmup_frac=0.05, decay_frac=0.2)
    assert isinstance(vec, np.ndarray) and vec.shape == (21,)
    for x, val in zip(xs, vec):
        step = int(round(float(x) * steps))
        expected = learning_rate(
            step,
            steps,
            1.0,
            warmup=warmup,
            schedule=sched,
            decay_steps=decay,
        )
        assert float(val) == pytest.approx(expected, abs=1e-4)
        assert float(schedule_shape(float(x), schedule=sched, warmup_frac=0.05, decay_frac=0.2)) == pytest.approx(
            float(val)
        )


@pytest.mark.parametrize("sched", ("cosine", "wsd_linear", "wsd_1sqrt"))
def test_closed_form_phi_normalization_and_fit_recovery(sched):
    grid_x = np.linspace(0.1, 1.0, 80)
    phi = closed_form_phi(grid_x, A=1.0, Q=0.65, R=0.3, S0=0.04, schedule=sched)
    assert isinstance(phi, np.ndarray)
    assert float(phi[-1]) == pytest.approx(1.0, abs=1e-12)
    assert float(closed_form_phi(1.0, schedule=sched)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(phi) <= 1e-12)

    fit = fit_closed_form_phi(grid_x, phi, schedule=sched)
    assert fit["rmse"] < 1e-5
    assert fit["r2"] > 0.99999
    assert fit["Q"] == pytest.approx(0.65, rel=0.05)
    assert fit["R"] == pytest.approx(0.3, rel=0.08)
    assert fit["S0"] == pytest.approx(0.04, rel=0.1)


@pytest.mark.parametrize("sched", ("cosine", "wsd_linear", "wsd_1sqrt"))
def test_universal_collapse_and_scaling_law_recovery(sched):
    runs = make_synthetic_scaling_family(
        schedule=sched,
        params_list=(20e6, 60e6, 180e6, 540e6),
        tpp=20.0,
        L_star=1.75,
        alpha=15.0,
        beta=0.08,
    )
    assert len(runs) == 4
    assert all(r["synthetic_reference"] is True for r in runs)

    collapse = fit_universal_collapse(runs, schedule=sched)
    assert collapse["collapse_r2"] > 0.9999
    assert collapse["collapse_rmse"] < 2e-3
    assert collapse["mean_phi"][-1] == pytest.approx(1.0, abs=1e-12)
    assert collapse["parametric_phi"] is not None
    assert collapse["scale_regime_guard"]["extrapolation_valid"] is True
    assert collapse["scale_regime_guard"]["warnings"] == []

    law = fit_universal_scaling_law(runs, scale_key="compute", schedule=sched)
    assert law["L_star"] == pytest.approx(1.75, abs=0.03)
    assert law["beta"] == pytest.approx(0.08, abs=0.005)
    assert law["fit_rmse"] < 1e-3
    assert len(law["projected_endpoints"]) == 4
    for run, ep in zip(runs, law["projected_endpoints"]):
        assert ep == pytest.approx(run["losses"][-1], abs=1e-3)


def test_scale_regime_guard_warns_on_micro_scale_and_constant_schedule():
    micro_runs = make_synthetic_scaling_family(
        schedule="cosine",
        params_list=(500_000.0, 2_000_000.0, 5_000_000.0),
        tpp=20.0,
    )
    micro_res = fit_universal_collapse(micro_runs, schedule="cosine", fit_parametric=False)
    assert micro_res["parametric_phi"] is None
    guard = micro_res["scale_regime_guard"]
    assert guard["extrapolation_valid"] is False
    assert any("10000000" in w or "Micro-scale" in w for w in guard["warnings"])

    const_runs = make_synthetic_scaling_family(schedule="constant")
    const_res = fit_universal_collapse(const_runs, schedule="constant", fit_parametric=False)
    assert const_res["collapse_r2"] < 0.85
    const_guard = const_res["scale_regime_guard"]
    assert const_guard["extrapolation_valid"] is False
    assert any("Constant" in w or "constant" in w for w in const_guard["warnings"])

    low_tpp_runs = make_synthetic_scaling_family(schedule="cosine", tpp=4.0)
    low_tpp_res = fit_universal_collapse(low_tpp_runs, schedule="cosine", fit_parametric=False)
    assert low_tpp_res["scale_regime_guard"]["extrapolation_valid"] is False
    assert any("TPP" in w for w in low_tpp_res["scale_regime_guard"]["warnings"])

    # Cannot bypass scale_regime_guard by omitting params/tpp on one run
    bypass_runs = make_synthetic_scaling_family(schedule="cosine")
    bypass_runs[0].pop("params", None)
    bypass_runs[0].pop("compute", None)
    bypass_runs[0].pop("tpp", None)
    bypass_guard = fit_universal_collapse(bypass_runs, schedule="cosine", fit_parametric=False)["scale_regime_guard"]
    assert bypass_guard["extrapolation_valid"] is False

    # Mixed schedules fail extrapolation_valid
    mixed_runs = make_synthetic_scaling_family(schedule="cosine")
    mixed_runs[1]["schedule"] = "constant"
    mixed_guard = fit_universal_collapse(mixed_runs, schedule="cosine", fit_parametric=False)["scale_regime_guard"]
    assert mixed_guard["extrapolation_valid"] is False


def test_universal_collapse_edge_cases_ulp_shared_horizon_and_lstar_bounds():
    # 1. Large token horizon (2.5e11) must not drop x=1.0 due to 1e-12 ULP tolerance
    large_runs = make_synthetic_scaling_family(
        schedule="cosine",
        params_list=(125e6, 350e6, 1e9, 2.5e9),
        tpp=100.0,
        tokens_per_step=1.0,  # steps == tokens (~2.5e11)
        n_checkpoints=21,
    )
    large_collapse = fit_universal_collapse(large_runs, schedule="cosine", fit_parametric=False)
    assert large_collapse["valid_support_fraction"] == pytest.approx(1.0)
    assert large_collapse["collapse_r2"] > 0.9999

    # 2. Shared horizon fixes T_offset = 0.0 and emits warning
    grid_x = np.linspace(0.05, 1.0, 21)
    phi = np.asarray(closed_form_phi(grid_x, schedule="cosine"), dtype=np.float64)
    shared_runs = [
        {
            "params": n,
            "tokens": 20.0 * n,
            "tpp": 20.0,
            "schedule": "cosine",
            "steps": (grid_x * 1000.0).tolist(),
            "losses": (1.8 + 12.0 * ((6.0 * 20.0 * n * n) ** (-0.08)) * phi).tolist(),
        }
        for n in (20e6, 60e6, 180e6)
    ]
    shared_collapse = fit_universal_collapse(shared_runs, schedule="cosine", fit_parametric=False)
    assert shared_collapse["T_offset"] == 0.0
    assert "shared_horizon_t_offset_fixed_zero" in shared_collapse["warnings"]

    # 3. fit_closed_form_phi recovers R=0 cleanly without saddle trap
    phi_r0 = closed_form_phi(np.linspace(0.1, 1.0, 40), A=1.0, Q=0.5, R=0.0, S0=0.05, schedule="cosine")
    fit_r0 = fit_closed_form_phi(np.linspace(0.1, 1.0, 40), phi_r0, schedule="cosine")
    assert fit_r0["rmse"] < 1e-4
    assert fit_r0["R"] < 1e-3

    # 4. fit_universal_scaling_law enforces 0 <= L_star < min(y_all) - 1e-6
    steep_runs = make_synthetic_scaling_family(schedule="cosine", L_star=0.02, alpha=4.0, beta=0.35)
    steep_law = fit_universal_scaling_law(steep_runs, scale_key="compute", schedule="cosine")
    min_loss = min(min(r["losses"]) for r in steep_runs)
    assert 0.0 <= steep_law["L_star"] < min_loss - 1e-6

    # 5. Early-stop fallback when parametric_phi is None and observed steps precede grid_x[0]
    law_no_param = fit_universal_scaling_law(
        make_synthetic_scaling_family(schedule="cosine")[:-1],
        scale_key="compute",
        schedule="cosine",
        fit_parametric=False,
    )
    early_fallback = predict_early_stop_trajectory(
        law_no_param,
        1e20,
        observed_steps=[10.0, 20.0],
        observed_losses=[3.5, 3.4],
        total_steps=1000.0,
    )
    assert early_fallback["extrapolation_valid"] is True
    assert any("parametric_phi is unavailable" in w for w in early_fallback["warnings"])
    assert early_fallback["anchored_terminal_loss"] == pytest.approx(early_fallback["predicted_terminal_loss"])


def test_early_stop_prediction_and_anomaly_detection():
    runs = make_synthetic_scaling_family(schedule="cosine")
    law = fit_universal_scaling_law(runs[:-1], schedule="cosine")

    target_run = runs[-1]
    target_c = target_run["compute"]
    steps = np.asarray(target_run["steps"], dtype=np.float64)
    losses = np.asarray(target_run["losses"], dtype=np.float64)
    total_steps = float(steps[-1])

    # Unanchored full curve prediction
    unanchored = predict_early_stop_trajectory(law, target_c)
    assert unanchored["predicted_terminal_loss"] == pytest.approx(float(losses[-1]), abs=0.01)

    # First 20% checkpoints consistent with the law -> no anomaly
    prefix_mask = steps <= 0.25 * total_steps
    clean_pred = predict_early_stop_trajectory(
        law,
        target_c,
        observed_steps=steps[prefix_mask],
        observed_losses=losses[prefix_mask],
        total_steps=total_steps,
        anomaly_threshold=0.05,
    )
    assert clean_pred["anomaly_detected"] is False
    assert clean_pred["prefix_fraction"] <= 0.25
    assert clean_pred["anchored_terminal_loss"] == pytest.approx(float(losses[-1]), abs=0.02)

    # Inject a 25% spike/divergence in the observed prefix -> anomaly triggered
    spiked_losses = losses[prefix_mask] * 1.25
    spiked_pred = predict_early_stop_trajectory(
        law,
        target_c,
        observed_steps=steps[prefix_mask],
        observed_losses=spiked_losses,
        total_steps=total_steps,
        anomaly_threshold=0.05,
    )
    assert spiked_pred["anomaly_detected"] is True
    assert spiked_pred["relative_deviation"] > 0.05


def test_downstream_logit_accuracy_and_cross_scale_separation():
    accs = np.array([0.35, 0.55, 0.75, 0.90])
    logits = logit_accuracy(accs, random_chance_floor=0.25)
    recovered = inverse_logit_accuracy(logits, random_chance_floor=0.25)
    np.testing.assert_allclose(recovered, accs, atol=1e-12)
    assert log_perplexity(math.e) == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError):
        logit_accuracy(-0.05)
    with pytest.raises(ValueError):
        logit_accuracy(1.05)
    # Smooth clamp_eps=1e-3 avoids -13.8 cliff at random chance floor
    assert logit_accuracy(0.25, random_chance_floor=0.25) > -7.5

    steps = [100, 200, 400, 800, 1000]
    traj_small = compute_core_logit_trajectory("hellaswag", steps, [0.30, 0.38, 0.48, 0.58, 0.63])
    traj_large = compute_core_logit_trajectory("hellaswag", steps, [0.35, 0.48, 0.62, 0.76, 0.85])
    expected_floor = next(t["random_baseline"] for t in CORE_22_TASKS if t["id"] == "hellaswag")
    assert traj_small["random_baseline"] == expected_floor
    assert all(x > 0 for x in traj_small["losses"])
    assert all(x > 0 for x in traj_large["losses"])
    # Cross-scale terminal separation must be preserved (never pinned to 1.0)
    assert traj_small["losses"][-1] > traj_large["losses"][-1]
    assert traj_large["losses"][-1] != pytest.approx(1.0, abs=1e-3)

    ppl_traj = transform_downstream_trajectory(steps, [40.0, 25.0, 16.0, 11.0, 9.0], metric="ppl")
    assert np.allclose(ppl_traj["transformed"], np.log([40.0, 25.0, 16.0, 11.0, 9.0]))
    assert ppl_traj["offset"] == 0.0 and ppl_traj["shift"] == 0.0


def test_batch_lr_theorem1_symmetric_horizon_scaling_and_backwards_compat():
    # Backwards compatibility: default horizon_rule="wd_only"
    legacy = scale_lr_wd_for_batch_and_horizon(1e-3, 0.1, 1024, 4096, base_total_tokens=1e6, target_total_tokens=2e6)
    assert legacy["horizon_rule"] == "wd_only"
    assert legacy["horizon_lr_scale"] == pytest.approx(1.0)
    assert legacy["lr"] == pytest.approx(2e-3)
    assert legacy["cumulative_decay_exposure_ratio"] == pytest.approx(1.0)

    # Fixed batch, 4x longer horizon -> Theorem 1 symmetric 1/sqrt(4) = 0.5 scaling on both LR and WD
    thm1_decay = scale_lr_wd_for_batch_and_horizon(
        1e-3, 0.1, 4096, 4096, base_steps=1000, target_steps=4000, horizon_rule="sqrt_t", optimizer="muon_hybrid"
    )
    assert thm1_decay["horizon_ratio"] == pytest.approx(0.25)
    assert thm1_decay["horizon_lr_scale"] == pytest.approx(0.5)
    assert thm1_decay["lr"] == pytest.approx(5e-4)
    assert thm1_decay["weight_decay"] == pytest.approx(0.05)
    assert thm1_decay["cumulative_decay_exposure_ratio"] == pytest.approx(1.0)

    # Norm-preserving optimizers force weight_decay=0.0, wd_scale=0.0, emit note; pion has beta2=None
    thm1_muonh = scale_lr_wd_for_batch_and_horizon(
        1e-3, 0.1, 4096, 4096, base_steps=1000, target_steps=4000, horizon_rule="sqrt_t", optimizer="muonh"
    )
    assert thm1_muonh["lr"] == pytest.approx(5e-4)
    assert thm1_muonh["weight_decay"] == 0.0
    assert thm1_muonh["wd_scale"] == 0.0
    assert thm1_muonh["beta2"] is not None
    assert "note" in thm1_muonh and "weight_decay" in thm1_muonh["note"]

    # CompleteP 1/T^(1/3) horizon rule + pion optimizer support
    cp = scale_lr_wd_for_batch_and_horizon(
        1e-3, 0.1, 4096, 4096, base_steps=1000, target_steps=8000, horizon_rule="completep", optimizer="pion"
    )
    assert cp["horizon_lr_scale"] == pytest.approx(0.5)
    assert cp["lr"] == pytest.approx(5e-4)
    assert cp["weight_decay"] == 0.0
    assert cp["wd_scale"] == 0.0
    assert cp["beta2"] is None
    assert cp["cumulative_decay_exposure_ratio"] == pytest.approx(1.0)
    assert "note" in cp

    # Fixed total tokens with finite b_noise: increasing batch size monotonically increases LR (up to saturation)
    sat_small = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        4096,
        8192,
        base_total_tokens=4_096_000,
        target_total_tokens=4_096_000,
        b_noise=4096,
        horizon_rule="sqrt_t",
        optimizer="adamw",
    )
    sat_large = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        4096,
        65536,
        base_total_tokens=4_096_000,
        target_total_tokens=4_096_000,
        b_noise=4096,
        horizon_rule="sqrt_t",
        optimizer="adamw",
    )
    assert sat_large["lr"] > sat_small["lr"] > 1e-3
    assert sat_large["weight_decay"] > sat_small["weight_decay"] > 0.1

    # Fixed total_tokens with 4x batch size under sqrt_t must not double-count batch_ratio
    adam_4x = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        1024,
        4096,
        base_total_tokens=1_000_000,
        target_total_tokens=1_000_000,
        horizon_rule="sqrt_t",
        optimizer="adamw",
    )
    assert adam_4x["horizon_ratio"] == pytest.approx(1.0)
    assert adam_4x["lr_scale"] == pytest.approx(2.0)
    assert adam_4x["wd_scale"] == pytest.approx(2.0)

    sgd_4x = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        1024,
        4096,
        base_total_tokens=1_000_000,
        target_total_tokens=1_000_000,
        horizon_rule="sqrt_t",
        optimizer="sgd",
    )
    assert sgd_4x["lr_scale"] == pytest.approx(4.0)
    assert sgd_4x["beta2"] is None


def test_verify_scaling_ladder_with_and_without_trajectories():
    scalar_only = [
        {"N": 2e7, "D": 4e8, "loss": 2.8},
        {"N": 6e7, "D": 1.2e9, "loss": 2.4},
        {"N": 1.8e8, "D": 3.6e9, "loss": 2.1},
    ]
    res_scalar = verify_scaling_ladder(scalar_only)
    assert res_scalar["valid"] is True
    assert "universal_collapse" not in res_scalar

    runs = make_synthetic_scaling_family(schedule="cosine")[:3]
    traj_rungs = [
        {"N": r["params"], "D": r["tokens"], "steps": r["steps"], "losses": r["losses"], "schedule": "cosine"}
        for r in runs
    ]
    res_traj = verify_scaling_ladder(traj_rungs, max_collapse_rmse=0.05)
    assert res_traj["valid"] is True
    assert res_traj["checks"]["trajectory_collapse_ok"] is True
    assert res_traj["checks"]["scale_regime_valid"] is True
    assert res_traj["universal_collapse"]["collapse_r2"] > 0.999

    # Sequence tokens + unsorted steps must extract terminal D and terminal loss cleanly
    unsorted_rungs = [
        {
            "N": r["params"],
            "tokens": list(reversed([r["tokens"] * (s / r["steps"][-1]) for s in r["steps"]])),
            "steps": list(reversed(r["steps"])),
            "losses": list(reversed(r["losses"])),
            "schedule": "cosine",
        }
        for r in runs
    ]
    res_unsorted = verify_scaling_ladder(unsorted_rungs, max_collapse_rmse=0.05)
    assert res_unsorted["valid"] is True
    assert res_unsorted["rungs"][-1]["loss"] == pytest.approx(runs[-1]["losses"][-1])

    # Mixed schedules rejected
    bad_mixed = [dict(traj_rungs[0]), dict(traj_rungs[1], schedule="wsd_linear"), dict(traj_rungs[2])]
    with pytest.raises(ValueError, match="Mixed schedules"):
        verify_scaling_ladder(bad_mixed)

    # Micro-scale trajectory rungs fail scale_regime_valid
    micro = make_synthetic_scaling_family(schedule="cosine", params_list=(5e5, 2e6, 8e6))
    micro_rungs = [
        {"N": r["params"], "D": r["tokens"], "steps": r["steps"], "losses": r["losses"], "schedule": "cosine"}
        for r in micro
    ]
    res_micro = verify_scaling_ladder(micro_rungs)
    assert res_micro["checks"]["scale_regime_valid"] is False
    assert res_micro["valid"] is False


def test_protocols_and_fixed_tpp_ladder_config():
    expected_legacy = {
        "local-micro-v1",
        "lab-mps-v1",
        "formal-50b-v1",
        "longctx-32k-v1",
        "scaling-ladder-v1",
        "tinyarch-reference-50b-v1",
        "tinyarch-scale-2k-v1",
    }
    assert expected_legacy <= set(PROTOCOLS)
    for name in ("t3-isoflop-v1", "fixed-tpp-20-v1", "fixed-tpp-100-v1"):
        assert name in PROTOCOLS
        assert PROTOCOLS[name].lr_schedule in ("cosine", "wsd_linear")
        assert PROTOCOLS[name].lr_schedule != "constant"
    assert PROTOCOL_METADATA["fixed-tpp-20-v1"]["token_budget_scope"] == "per_rung"
    assert PROTOCOL_METADATA["fixed-tpp-20-v1"]["target_tpp_active"] == 20
    assert PROTOCOL_METADATA["fixed-tpp-100-v1"]["token_budget_scope"] == "per_rung"
    assert PROTOCOL_METADATA["fixed-tpp-100-v1"]["target_tpp_active"] == 100

    ladder = json.loads((ROOT / "configs" / "scaling" / "fixed_tpp_ladder.json").read_text(encoding="utf-8"))
    assert ladder["schema"] == "tinyarch-lab-fixed-tpp-ladder-v1"
    assert ladder["status"] == "open"
    assert ladder["aspect_ratio"] == 64
    assert ladder["head_dim"] == 128
    assert ladder["horizon_rule"] == "sqrt_t"
    assert ladder["tracks"]["tpp_20"]["lr_schedule"] == "cosine"
    assert ladder["tracks"]["tpp_100"]["lr_schedule"] == "wsd_linear"
    assert ladder["families"] == ["baseline", "linear", "hybrid", "looped", "residual", "moe"]
    assert len(ladder["scale_rungs"]) == 4
    for rung in ladder["scale_rungs"]:
        assert abs(rung["dense_active_params"] - rung["active_params"]) / rung["active_params"] <= 0.05

    cells = ladder["cells"]
    assert len(cells) == 80
    seen_presets = {c["preset"] for c in cells}
    seen_optimizers = {c["optimizer"] for c in cells}
    assert {
        "dense_gqa",
        "moe_aux_free",
        "gdn",
        "kda",
        "mamba3",
        "hybrid_kda_mla_3_1",
        "loop_prc",
        "loop_prc_moe",
        "attnres_canon_abcd",
    } <= seen_presets
    assert {"muonh", "pion"} <= seen_optimizers
    for cell in cells:
        assert cell["preset"] in PRESETS
        assert cell["optimizer"] in SUPPORTED_OPTIMIZERS
        assert cell["status"] == "open"
        assert cell["val_loss"] is None
        assert cell["core_score"] is None
        assert cell["width"] // cell["depth"] == 64
        assert cell["width"] % cell["head_dim"] == 0
        assert "d_ff" in cell and "vocab_size" in cell
        if cell["optimizer"] == "pion":
            assert cell["horizon_rule"] == "sqrt_t"
            assert cell["weight_decay"] == 0.0
            assert cell.get("optimizer_wd", 0.0) == 0.0


def test_owned_files_have_zero_forbidden_terms():
    owned = (
        "tinyarch_lab/scaling/universal.py",
        "tinyarch_lab/scaling/batch_lr.py",
        "tinyarch_lab/scaling/isoflop.py",
        "tinyarch_lab/scaling/__init__.py",
        "tinyarch_lab/data/core_eval.py",
        "tinyarch_lab/protocol/spec.py",
        "configs/scaling/fixed_tpp_ladder.json",
        "tests/experiments/test_universal_scaling.py",
    )
    for rel in owned:
        findings = scan_text((ROOT / rel).read_text(encoding="utf-8"))
        assert findings == [], f"{rel}: {findings}"
