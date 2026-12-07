"""Tests for v0.7 ablation suites (20 total), Pion optimizer arm (30 total), 3 new conjecture labs (45 total), and export_data upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tinyarch_lab.checks.public import SANITIZER_ALLOWLIST, scan_text
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS

ROOT = Path(__file__).resolve().parents[2]

NEW_V07_SUITES = (
    "pe_longctx_ablation",
    "norm_ffn_ablation",
    "precision_kv_quant_ablation",
    "optimizer_pion_horizon_ablation",
)

NEW_V07_LABS = (
    "universal_scaling_collapse_and_extrapolation",
    "pion_isospectral_preservation_and_descent",
    "per_role_frobenius_norm_and_router_drift",
)


def test_v07_ablation_and_lab_registrations():
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES
    from tinyarch_lab.experiments.conjectures import CONJECTURE_LABS

    assert len(ABLATION_SUITES) >= 24
    assert set(NEW_V07_SUITES) <= set(ABLATION_SUITES)
    opt_arms = ABLATION_SUITES["optimizer_comparison"]["arms"]
    assert len(opt_arms) == 41
    assert opt_arms["Pion"] == {"optimizer": "pion"}
    assert {opts["optimizer"] for opts in opt_arms.values()} == set(SUPPORTED_OPTIMIZERS)

    assert len(CONJECTURE_LABS) >= 45
    assert set(NEW_V07_LABS) <= set(CONJECTURE_LABS)


@pytest.mark.parametrize("suite_name", NEW_V07_SUITES)
def test_v07_four_new_ablation_suites_execute_and_admit_fast(suite_name):
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES, run_ablation_suite

    report = run_ablation_suite(suite_name, fast=True)
    rows = {row["arm"]: row for row in report["results"]}
    assert set(rows) == set(ABLATION_SUITES[suite_name]["arms"])
    for arm, row in rows.items():
        assert row["compute_eligible"], (suite_name, arm, row["rel_flops_err"])
        assert row["admitted"] is False and str(row["comparison_status"]).startswith("descriptive_only"), (
            suite_name,
            arm,
        )
        assert row["rel_flops_err"] <= 0.015, (suite_name, arm)
        assert math.isfinite(row["val_bpb"]) and row["val_bpb"] > 0
        assert 0.0 <= row["mqar_acc"] <= 1.0

    if suite_name == "optimizer_pion_horizon_ablation":
        assert rows["Pion (msign, cosine)"]["factor_settings"] == {"optimizer": "pion", "lr_schedule": "cosine"}
        assert rows["Pion (msign, WSD-linear)"]["lr_schedule_requested"] == "wsd_linear"
        assert rows["Pion (msign, WSD-linear)"]["lr_schedule"]["name"] == "wsd_linear"
        const_lrs = rows["Muon (constant)"]["lr_schedule"]["learning_rates"]
        assert rows["Muon (constant)"]["lr_schedule"]["name"] == "constant"
        assert all(lr == pytest.approx(const_lrs[0]) for lr in const_lrs)


@pytest.mark.parametrize("lab_id", NEW_V07_LABS)
@pytest.mark.parametrize("fast", (True, False))
def test_v07_three_new_conjecture_labs_verified(lab_id, fast):
    from tinyarch_lab.experiments.conjectures import run_conjecture

    res = run_conjecture(lab_id, fast=fast, seed=42)
    assert res["id"] == lab_id
    assert res["verdict"] == "verified", (lab_id, fast, res.get("checks"))
    assert all(res["checks"].values()), (lab_id, fast, res["checks"])
    metrics = res["metrics"]
    if lab_id == "universal_scaling_collapse_and_extrapolation":
        assert metrics["collapse_r2"] > 0.99
        assert metrics["early_stop_forecast"]["anchored_rel_error"] < 0.01
        assert metrics["early_stop_forecast"]["clean_anomaly_detected"] is False
        assert metrics["early_stop_forecast"]["corrupted_anomaly_detected"] is True
        assert metrics["micro_scale_guard"]["extrapolation_valid"] is False
        assert metrics["constant_schedule_guard"]["extrapolation_valid"] is False
    elif lab_id == "pion_isospectral_preservation_and_descent":
        assert metrics["orbit"]["exp"]["max_rel_sv_drift"] < 1e-4
        assert metrics["orbit"]["cayley"]["max_rel_sv_drift"] < 1e-4
        assert metrics["orbit"]["muon"]["max_rel_sv_drift"] > 1e-2
        assert metrics["modular_lm"]["exp"]["max_rel_sv_drift"] < 1e-4
        assert metrics["modular_lm"]["cayley"]["max_rel_sv_drift"] < 1e-4
    elif lab_id == "per_role_frobenius_norm_and_router_drift":
        assert {"total", "matrix_muon", "embedding", "lm_head", "router", "moe_router"} <= set(metrics["anchors"])
        assert "router" in metrics["anomaly_report"]["anomalous_roles"]
        assert "moe_router" in metrics["anomaly_report"]["anomalous_roles"]


def test_export_data_sanitize_handles_uidless_sandbox_and_monkeypatch(monkeypatch):
    import tinyarch_lab.experiments.export_data as module

    monkeypatch.setattr(module.socket, "gethostname", lambda: "sandbox-node.example.org")
    monkeypatch.setattr(module.getpass, "getuser", lambda: "sandbox-user")
    redacted = module._sanitize({"msg": "sandbox-user on sandbox-node.example.org /tmp/run https://example.org/docs"})
    assert "sandbox-user" not in redacted["msg"]
    assert "sandbox-node" not in redacted["msg"]
    assert "https://example.org/docs" in redacted["msg"]

    def _raise_keyerror():
        raise KeyError("uid not found")

    def _raise_oserror():
        raise OSError("hostname unavailable")

    monkeypatch.setattr(module.getpass, "getuser", _raise_keyerror)
    monkeypatch.setattr(module.socket, "gethostname", _raise_oserror)
    clean = module._sanitize({"msg": "https://example.org/ok", "path": Path("/tmp/secret")})
    assert clean == {"msg": "https://example.org/ok"}


def test_export_observatory_includes_fixed_tpp_and_universal_scaling(monkeypatch, tmp_path):
    import tinyarch_lab.experiments.ablations as ablations
    import tinyarch_lab.experiments.conjectures as conjectures
    import tinyarch_lab.experiments.export_data as module
    import tinyarch_lab.experiments.runner as runner

    monkeypatch.setattr(
        module,
        "audit_model_cost",
        lambda config, *, optimizer_step_tokens: {
            **dict.fromkeys(module._COST_FIELDS, 100),
            "unknown_ops": {},
            "elapsed_seconds": 0.1,
        },
    )
    sections = ("isoflop", "scaling", "mup", "parity", "optimizers", "systems")
    monkeypatch.setattr(runner, "run_full_benchmark", lambda *, fast, **kwargs: {k: {"measured": k} for k in sections})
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
    monkeypatch.setattr(module, "run_vertical_tracks", lambda *, fast: {"gym_demo": {"completed": True}})

    bench_path, _ = module.export_observatory_data(tmp_path, fast=True)
    exported = json.loads(bench_path.read_text(encoding="utf-8"))

    scaling_sys = json.loads((tmp_path / "scaling_systems_data.json").read_text(encoding="utf-8"))
    ref = exported["universal_scaling_reference"]
    assert ref == scaling_sys["universal_scaling_reference"]
    assert ref["synthetic_reference"] is True
    assert ref["t0_micro_extrapolation_prohibited"] is True
    for sched in ("cosine", "wsd_linear"):
        assert ref["schedules"][sched]["collapse_r2"] > 0.99
        assert ref["schedules"][sched]["early_stop_20pct"]["terminal_rel_error"] < 0.01
        assert len(ref["schedules"][sched]["held_out_trajectory"]["losses"]) == 21
    assert ref["schedules"]["constant_contrast"]["scale_regime_guard"]["extrapolation_valid"] is False
    assert set(ref["horizon_scaling_rules"]) == {"wd_only", "sqrt_t", "completep"}

    assert "fixed_tpp_ladder" not in exported
    assert (tmp_path / "fixed_tpp_ladder.json").is_file()
    ladder = json.loads((tmp_path / "fixed_tpp_ladder.json").read_text(encoding="utf-8"))
    assert ladder["status"] == "open"
    assert len(ladder["cells"]) == 80
    assert all(cell["status"] == "open" for cell in ladder["cells"])
    assert all(cell["protocol"].startswith("fixed-tpp-") for cell in ladder["cells"])
    assert (tmp_path / "t1_bridge.json").is_file()
    t1_bridge = json.loads((tmp_path / "t1_bridge.json").read_text(encoding="utf-8"))
    assert t1_bridge["status"] == "open"
    assert all(cell["status"] == "open" for cell in t1_bridge["cells"])
    for fname in (
        "core_results.json",
        "ablations_data.json",
        "labs_tracks_data.json",
        "scaling_systems_data.json",
        "search_index.json",
    ):
        assert (tmp_path / fname).is_file()


def test_v07_wave2_owned_files_have_zero_forbidden_terms():
    owned = (
        "tinyarch_lab/experiments/ablations.py",
        "tinyarch_lab/experiments/conjectures.py",
        "tests/protocol/test_rigor_and_audit.py",
        "tests/experiments/test_extended_ablations_and_labs.py",
    )
    for rel in owned:
        assert rel not in SANITIZER_ALLOWLIST
        findings = scan_text((ROOT / rel).read_text(encoding="utf-8"))
        assert findings == [], (rel, findings)


def test_single_thread_pool_env_guards_long_af_unix_tmpdir(tmp_path, monkeypatch):
    import os
    import tempfile

    from tinyarch_lab.experiments.runner import _single_thread_pool_env

    nested = tmp_path / ("a" * 30) / ("b" * 30) / ("c" * 30)
    nested.mkdir(parents=True)
    assert len(str(nested).encode("utf-8")) > 80

    monkeypatch.setenv("TMPDIR", str(nested))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert tempfile.gettempdir() == str(nested)

    with _single_thread_pool_env():
        if os.name == "posix":
            assert len(tempfile.gettempdir().encode("utf-8")) <= 64

    assert os.environ.get("TMPDIR") == str(nested)


def test_rigor_fix5_protocols_manifests_compaction_and_suite_metadata(tmp_path):
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES, _prepare_suite_plan, run_ablation_suite
    from tinyarch_lab.experiments.export_data import _compact_fairness
    from tinyarch_lab.protocol.spec import PROTOCOL_METADATA, PROTOCOLS
    from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon

    assert "t1-bridge-real-corpus-v1" in PROTOCOLS
    assert "t1-bridge-real-corpus-v1" in PROTOCOL_METADATA
    assert PROTOCOLS["t1-bridge-real-corpus-v1"].global_batch_tokens == 262_144

    ladder = json.loads((ROOT / "configs/scaling/fixed_tpp_ladder.json").read_text(encoding="utf-8"))
    assert all(c["status"] == "open" and c["val_loss"] is None and c["core_score"] is None for c in ladder["cells"])
    for cell in ladder["cells"]:
        assert cell["horizon_rule"] in {"wd_only", "sqrt_t", "completep"}
        scaled = scale_lr_wd_for_batch_and_horizon(
            1e-3,
            cell.get("weight_decay", 0.01),
            4096,
            4096,
            base_steps=100,
            target_steps=200,
            optimizer=cell["optimizer"],
            horizon_rule=cell["horizon_rule"],
        )
        assert math.isfinite(scaled["lr"])
        if cell["optimizer"] == "pion":
            assert cell["optimizer_wd"] == 0.0
            assert scaled["weight_decay"] == 0.0
        if cell["preset"] == "hybrid_kda_mla_3_1":
            assert cell["kv_lora_rank"] >= 128
            assert cell["q_lora_rank"] >= 256
            assert cell["rope_head_dim"] == 64

    # Compact fairness preserves details.health.warnings and FWER details
    compacted = _compact_fairness(
        {
            "admitted": False,
            "badge": "WITHIN_NOISE",
            "details": {
                "health": {"warnings": ["high_dead_expert_fraction"], "alerts": []},
                "statistics": {"fwer_method": "holm_bonferroni", "p_value_adjusted": 0.12},
                "thresholds": {"sesoi": 0.005},
            },
        }
    )
    assert compacted["details"]["health"]["warnings"] == ["high_dead_expert_fraction"]
    assert compacted["details"]["statistics"]["fwer_method"] == "holm_bonferroni"
    assert "thresholds" not in compacted["details"]

    # Suite disclosures & DRoPE dynamic drope_drop_step
    assert "tie_embeddings=False" in ABLATION_SUITES["optimizer_pion_horizon_ablation"]["description"]
    assert "relu2" in ABLATION_SUITES["canon_shortconv_ablation"]["description"]
    assert "PairedHead+KeyOffset" in ABLATION_SUITES["attention_modifiers"]["description"]

    short_plan = _prepare_suite_plan(
        "pe_longctx_ablation",
        fast=True,
        steps=4,
        batch_size=2,
        seq_len=32,
        width=32,
        seed=42,
        crn_seeds=None,
    )
    assert short_plan["configs"]["DRoPE"].drope_drop_step == 2

    horizon_report = run_ablation_suite("optimizer_pion_horizon_ablation", fast=True)
    by_arm = {row["arm"]: row for row in horizon_report["results"]}
    assert by_arm["AdamW (cosine)"]["comparison_basis"] == "iso_flops"
    assert by_arm["AdamW (WSD-linear, 2x, wd_only)"]["comparison_basis"] == "horizon_scaling"
    assert by_arm["AdamW (WSD-linear, 2x, sqrt_t)"]["comparison_basis"] == "horizon_scaling"
    assert by_arm["Muon (WSD-linear, 2x, sqrt_t)"]["comparison_basis"] == "horizon_scaling"
