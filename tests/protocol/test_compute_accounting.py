"""Phase 1A contracts: complete costs, plugin identity and portable T0 exports."""

import json
import sys

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.optim.registry import ALL_OPTIMIZERS
from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost


def tiny(**updates):
    return LMConfig(
        vocab_size=32, seq_len=4, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4, n_layers=2, d_ff=16
    ).with_updates(**updates)


def test_all_optimizer_costs_are_usable():
    config = tiny()
    audit = audit_model_cost(config)
    assert len(SUPPORTED_OPTIMIZERS) == len(set(SUPPORTED_OPTIMIZERS))
    assert set(OPTIMIZER_COST_KEYS) == set(ALL_OPTIMIZERS)
    assert set(SUPPORTED_OPTIMIZERS) <= set(OPTIMIZER_COST_KEYS)
    assert set(audit["optimizer_flops_by_name"]) == set(ALL_OPTIMIZERS)
    for optimizer in SUPPORTED_OPTIMIZERS:
        target = audit["flops_per_token_by_optimizer"][OPTIMIZER_COST_KEYS[optimizer]]
        _, report = calibrate_to_anchor(config, target, optimizer=optimizer, step=1, min_mult=2, max_mult=2)
        assert report["matched"], optimizer
        assert report["audit"]["optimizer"] == optimizer


def test_yoco_cost_counts_implemented_midpoint_cache():
    ordinary = audit_model_cost(tiny(mixer="gqa", n_layers=4))
    shared = audit_model_cost(tiny(mixer="yoco", n_layers=4))
    residual = audit_model_cost(tiny(mixer="yoco_pp", n_layers=4))
    assert shared["kv_or_state_bytes_per_token"] == ordinary["kv_or_state_bytes_per_token"] / 2
    assert residual["kv_or_state_bytes_per_token"] == ordinary["kv_or_state_bytes_per_token"]


def write_plugin(root, value):
    directory = root / "stage_fixture"
    directory.mkdir(parents=True)
    (directory / "method.json").write_text(json.dumps({"name": "stage_fixture", "family": "baseline"}))
    (directory / "__init__.py").write_text(
        f'config_overrides = {{}}\ndef stages(config):\n    return [{{"name": "train", "steps": {value}}}]\n'
    )


def test_plugin_cache_tracks_root_and_stages_reach_audit(tmp_path, monkeypatch):
    from tinyarch_lab.models.plugins import build_plugin_model, load_plugin
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    first, second = tmp_path / "one", tmp_path / "two"
    write_plugin(first, 2)
    write_plugin(second, 3)
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(first))
    one = load_plugin("stage_fixture")
    model = build_plugin_model("stage_fixture", tiny())
    assert model.plugin_stages == [{"name": "train", "steps": 2}]
    report = audit_model_cost(model.config)
    assert report["plugin_stages"] == model.plugin_stages
    old_trace = sys.gettrace()
    fingerprint_one = method_source_fingerprint(model.config)
    assert sys.gettrace() is old_trace
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(second))
    two = load_plugin("stage_fixture")
    assert one is not two
    assert two.stages(None)[0]["steps"] == 3
    assert method_source_fingerprint(model.config) != fingerprint_one


def test_compact_export_retains_calibration_disclaimer():
    from tinyarch_lab.experiments.export_data import _compact_benchmark, _research_landscape

    value = {"systems": {"prefill_crossover": {"cpu": [{"calibration": "analytical estimate"}]}}}
    assert _compact_benchmark(value) == value
    assert _research_landscape()["optimizer_count"] == len(SUPPORTED_OPTIMIZERS)


def test_monitor_computes_real_logit_outlier_ratio():
    from tinyarch_lab.optim.telemetry import InternalHealthMonitor

    model = torch.nn.Linear(2, 2)
    logits = torch.tensor([0.0, 0.0, 0.0, 4.0])
    health = InternalHealthMonitor().collect_step(model, {"logits": logits}, 1)
    assert health["absmax_to_rms"] == 2.0
    assert health["absmax_to_rms_source"] == "logits"


def test_cosine_trajectory_records_applied_learning_rates():
    from tinyarch_lab.experiments.runner import _config, _train, make_multitask_dataset

    data = make_multitask_dataset(vocab_size=32, seq_len=32, n_train=4, n_val=2)
    result = _train(
        _config("dense_gqa", seq_len=32, vocab_size=32),
        data,
        "adamw",
        3,
        2,
        42,
        lr_schedule="cosine",
        lr=0.003,
        min_lr=0.0003,
        collect_steps=(1, 2, 3),
    )
    rates = [point["lr"] for point in result["learning_curve"]]
    assert rates[0] == pytest.approx(0.003)
    assert rates[-1] == pytest.approx(0.0003)
    assert rates[0] > rates[1] > rates[2]
    assert result["protocol"]["lr_schedule"] == "cosine"
    assert result["cumulative_decay_exposure"] != pytest.approx(0.003 * 0.01 * 3)
