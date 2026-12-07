"""Tests for v0.7 per-role Frobenius norm telemetry, micro-throughput harness, and CLI routes."""

from __future__ import annotations

import json
import math
import tracemalloc

import pytest
import torch
import torch.nn as nn

from tinyarch_lab.cli import build_parser
from tinyarch_lab.cli import main as cli_main
from tinyarch_lab.models import LMConfig, build_model
from tinyarch_lab.optim.telemetry import (
    InternalHealthMonitor,
    detect_role_norm_anomalies,
    normalized_weight_norm_trajectories,
)
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.systems import benchmark_model_throughput


def _tiny_cfg(**kwargs) -> LMConfig:
    defaults = dict(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=32,
    )
    defaults.update(kwargs)
    return LMConfig(**defaults)


def test_role_frobenius_telemetry_and_subroles_no_double_count():
    cfg = _tiny_cfg(
        ffn="moe",
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        qk_norm=True,
        tie_embeddings=False,
    )
    model = build_model(cfg)
    monitor = InternalHealthMonitor()
    assert monitor._init_role_norms is None

    role_map = monitor._role_param_map(model)
    assert "total" in role_map
    assert "embedding" in role_map
    assert "matrix_muon" in role_map
    assert "lm_head" in role_map
    assert "norm_1d" in role_map
    assert "q_norm_k_norm" in role_map
    assert "moe_router" in role_map

    # Total must count every unique parameter exactly once (no double counting of sub-roles).
    expected_total_sq = sum(float(p.detach().float().square().sum()) for p in model.parameters())
    expected_total = math.sqrt(expected_total_sq)

    anchors = monitor.record_initial_anchors(model)
    assert anchors["total"] == pytest.approx(expected_total, rel=1e-6, abs=1e-6)
    assert monitor._init_role_norms is not None

    # Snapshot + step should preserve initial anchors and report exact deltas.
    monitor2 = InternalHealthMonitor()
    monitor2.snapshot_weights(model)
    assert monitor2._init_role_norms is not None
    init_total = monitor2._init_role_norms["total"]

    ids = torch.randint(0, cfg.vocab_size, (2, 4))
    out = model(ids, targets=ids, collect_telemetry=True)
    out["loss"].backward()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.1)

    report = monitor2.collect_step(model, out, step=1)
    assert report["weight_frobenius_total"] == pytest.approx(init_total * 1.1, rel=1e-5)
    assert report["weight_frobenius_by_role"]["total"] == pytest.approx(report["weight_frobenius_total"])
    assert report["weight_frobenius_init_by_role"]["total"] == pytest.approx(init_total)
    assert report["weight_frobenius_delta_by_role"]["total"] == pytest.approx(init_total * 0.1, rel=1e-5)
    assert report["weight_frobenius_by_role"]["q_norm_k_norm"] > 0
    assert report["weight_frobenius_by_role"]["moe_router"] > 0
    # Existing telemetry contract preserved
    assert report["step"] == 1
    assert report["grad_norm"] > 0
    assert report["update_to_weight_rms"] is not None


def test_role_param_map_plain_module_fallback():
    class PlainBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.q_norm = nn.LayerNorm(8)
            self.router = nn.Linear(8, 4, bias=False)
            self.proj = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

    mod = PlainBlock()
    monitor = InternalHealthMonitor()
    role_map = monitor._role_param_map(mod)
    assert {"total", "embedding", "norm_1d", "q_norm_k_norm", "router", "moe_router", "matrix_muon", "lm_head"} <= set(
        role_map
    )
    expected_total = math.sqrt(sum(float(p.detach().float().square().sum()) for p in mod.parameters()))
    report = monitor.collect_step(mod, {}, step=0)
    assert report["weight_frobenius_total"] == pytest.approx(expected_total, rel=1e-6)
    assert report["weight_frobenius_delta_by_role"]["total"] == pytest.approx(0.0, abs=1e-7)


def test_normalized_trajectories_and_anomaly_detection():
    assert normalized_weight_norm_trajectories([]) == {}

    # Uniform growth across roles -> near-zero deviation
    uniform_history = [
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0, "lm_head": 2.0, "norm_1d": 1.0},
            "weight_frobenius_by_role": {
                "total": 10.0 + t,
                "matrix_muon": 8.0 + 0.8 * t,
                "lm_head": 2.0 + 0.2 * t,
                "norm_1d": 1.0,  # constant -> 0.0 trajectory
            },
        }
        for t in (1.0, 2.0, 3.0, 4.0)
    ]
    trajs = normalized_weight_norm_trajectories(uniform_history)
    assert trajs["total"] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert trajs["matrix_muon"] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert trajs["norm_1d"] == [0.0, 0.0, 0.0, 0.0]

    healthy = detect_role_norm_anomalies(uniform_history, threshold=0.25)
    assert healthy["deviations"]["matrix_muon"] == pytest.approx(0.0, abs=1e-12)
    assert healthy["deviations"]["lm_head"] == pytest.approx(0.0, abs=1e-12)
    assert "norm_1d" in healthy["invariant_roles"]
    assert healthy["role_statuses"]["norm_1d"] == "invariant"
    assert "norm_1d" not in healthy["anomalous_roles"]

    # Divergent lm_head trajectory (spikes early then drops back near 1)
    anomalous_history = [
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0, "lm_head": 2.0},
            "weight_frobenius_by_role": {"total": 11.0, "matrix_muon": 8.8, "lm_head": 5.0},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0, "lm_head": 2.0},
            "weight_frobenius_by_role": {"total": 12.0, "matrix_muon": 9.6, "lm_head": 2.2},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0, "lm_head": 2.0},
            "weight_frobenius_by_role": {"total": 13.0, "matrix_muon": 10.4, "lm_head": 2.5},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0, "lm_head": 2.0},
            "weight_frobenius_by_role": {"total": 14.0, "matrix_muon": 11.2, "lm_head": 3.0},
        },
    ]
    flagged = detect_role_norm_anomalies(anomalous_history, threshold=0.25)
    assert "lm_head" in flagged["anomalous_roles"]
    assert "matrix_muon" not in flagged["anomalous_roles"]
    assert flagged["threshold"] == 0.25

    # All 3 failure modes caught even when normalized shape (M(T)-M(0)) would hide them:
    # 1. Mid-training reversion spike with M(T) == M(0)
    reversion_history = [
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "router": 1.0},
            "weight_frobenius_by_role": {"total": 11.0, "router": 3.0},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "router": 1.0},
            "weight_frobenius_by_role": {"total": 12.0, "router": 2.8},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "router": 1.0},
            "weight_frobenius_by_role": {"total": 13.0, "router": 1.0},
        },
    ]
    rev_res = detect_role_norm_anomalies(reversion_history, threshold=0.25)
    assert "router" in rev_res["anomalous_roles"]
    assert "mid_training_reversion_spike" in rev_res["failure_modes"]["router"]

    # 2. Relative magnitude explosion even if proportional to total
    explosion_history = [
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0},
            "weight_frobenius_by_role": {"total": 40.0, "matrix_muon": 32.0},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0},
            "weight_frobenius_by_role": {"total": 120.0, "matrix_muon": 96.0},
        },
    ]
    exp_res = detect_role_norm_anomalies(explosion_history, threshold=0.25)
    assert "matrix_muon" in exp_res["anomalous_roles"]
    assert "relative_magnitude_explosion" in exp_res["failure_modes"]["matrix_muon"]

    # 3. Monotone norm collapse
    collapse_history = [
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0},
            "weight_frobenius_by_role": {"total": 5.0, "matrix_muon": 4.0},
        },
        {
            "weight_frobenius_init_by_role": {"total": 10.0, "matrix_muon": 8.0},
            "weight_frobenius_by_role": {"total": 1.0, "matrix_muon": 0.8},
        },
    ]
    col_res = detect_role_norm_anomalies(collapse_history, threshold=0.25)
    assert "matrix_muon" in col_res["anomalous_roles"]
    assert "monotone_norm_collapse" in col_res["failure_modes"]["matrix_muon"]

    with pytest.raises(ValueError):
        detect_role_norm_anomalies(anomalous_history, threshold=-0.1)


def test_telemetry_tied_embeddings_frozen_params_state_dict_and_non_moe_gate(monkeypatch):
    # 1. Tied embeddings expose lm_head without double counting total
    cfg_tied = _tiny_cfg(tie_embeddings=True)
    m_tied = build_model(cfg_tied)
    mon = InternalHealthMonitor()
    roles_tied = mon._role_param_map(m_tied)
    assert "lm_head" in roles_tied
    assert mon._tied_lm_head is True
    expected_total = math.sqrt(sum(float(p.detach().float().square().sum()) for p in m_tied.parameters()))
    anchors = mon.record_initial_anchors(m_tied)
    assert anchors["total"] == pytest.approx(expected_total, rel=1e-6)
    assert anchors["lm_head"] > 0

    # state_dict / load_state_dict roundtrip + pre_clip_grad_norm & loss kwargs
    mon2 = InternalHealthMonitor()
    mon2.load_state_dict(mon.state_dict())
    assert mon2._init_role_norms == pytest.approx(anchors)
    rep = mon2.collect_step(m_tied, {}, step=3, pre_clip_grad_norm=1.25, loss=2.5)
    assert rep["pre_clip_grad_norm"] == pytest.approx(1.25)
    assert rep["loss"] == pytest.approx(2.5)
    assert rep["tied_lm_head"] is True

    # 2. Non-MoE .gate. is not misclassified as moe_router; frozen params skipped
    class NonMoeGateBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_gate = nn.Linear(8, 8)
            self.norm_gate.gate = nn.Linear(8, 8)
            self.frozen = nn.Parameter(torch.ones(8, 8), requires_grad=False)
            self.moe = nn.Module()
            self.moe.gate = nn.Linear(8, 4, bias=False)

    gate_mod = NonMoeGateBlock()
    gate_roles = InternalHealthMonitor()._role_param_map(gate_mod)
    moe_router_names = {n for n, _ in gate_roles.get("moe_router", [])}
    assert any("moe.gate" in n for n in moe_router_names)
    assert not any("norm_gate.gate" in n for n in moe_router_names)
    total_ids = {id(p) for _, p in gate_roles["total"]}
    assert id(gate_mod.frozen) not in total_ids

    # 3. Distributed DTensor all_reduce(SUM) in _frobenius_norm
    import tinyarch_lab.optim.telemetry as tel_mod

    class MockShardTensor:
        def __init__(self, t: torch.Tensor):
            self._t = t

        def detach(self):
            return self

        def to_local(self):
            return self._t

    reduced = []
    monkeypatch.setattr(tel_mod.torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(tel_mod.torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(tensor, op=None):
        reduced.append(float(tensor.item()))
        tensor.mul_(2.0)  # simulate 2 ranks with equal shards

    monkeypatch.setattr(tel_mod.torch.distributed, "all_reduce", fake_all_reduce)
    shard = MockShardTensor(torch.full((4,), 3.0))  # local sq = 36 -> global sq = 72
    norm_val = tel_mod._frobenius_norm([("w", shard)])
    assert reduced == [pytest.approx(36.0)]
    assert norm_val == pytest.approx(math.sqrt(72.0))


def test_benchmark_model_throughput_cpu_and_decode_handling():
    threads_before = torch.get_num_threads()
    was_tracing = tracemalloc.is_tracing()
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state()
    cfg = _tiny_cfg()
    report = benchmark_model_throughput(
        cfg,
        batch_size=2,
        seq_len=6,
        warmup_steps=1,
        measure_steps=2,
        include_backward=True,
        include_kv_decode=True,
        decode_steps=3,
    )
    assert torch.get_num_threads() == threads_before
    assert tracemalloc.is_tracing() == was_tracing
    assert torch.equal(torch.get_rng_state(), rng_before)

    assert report["schema"] == "tinyarch-lab-throughput-v1"
    assert "Local host micro-measurement" in report["scope_note"]
    assert report["memory_scope"] == "python_heap_only"
    assert report["python_heap_peak_mb"] == pytest.approx(report["peak_memory_mb"])
    assert report["audit_basis"] == "matched"
    assert report["seq_len"] == 6
    assert report["prefill_tok_s"] > 0
    assert report["forward_backward_tok_s"] > 0
    assert report["decode_supported"] is True
    assert report["decode_mode"] == "kv_cache"
    assert report["decode_tok_s"] is not None and report["decode_tok_s"] > 0
    assert report["decode_median_ms_per_tok"] is not None and report["decode_median_ms_per_tok"] > 0
    assert report["peak_memory_bytes"] >= 0

    # Non-KV-cache mixer (GDN) reports decode_supported=False cleanly.
    non_kv_report = benchmark_model_throughput(
        _tiny_cfg(mixer="gdn"),
        batch_size=1,
        seq_len=6,
        warmup_steps=0,
        measure_steps=1,
        include_backward=False,
        include_kv_decode=True,
        decode_steps=2,
    )
    assert non_kv_report["decode_supported"] is False
    assert non_kv_report["decode_mode"] is None
    assert non_kv_report["decode_tok_s"] is None
    assert non_kv_report["decode_median_ms_per_tok"] is None

    expected_cost = audit_model_cost(cfg.with_updates(seq_len=6), seq_len=6, batch_size=2, optimizer_step_tokens=12)
    assert report["audited_flops_per_token"] == pytest.approx(expected_cost["flops_per_token"])
    assert report["achieved_gflops_s"] == pytest.approx(
        report["prefill_tok_s"] * report["forward_flops_per_token"] / 1e9
    )

    # Without backward via preset name
    fwd_only = benchmark_model_throughput(
        "dense_gqa",
        batch_size=1,
        seq_len=8,
        warmup_steps=0,
        measure_steps=1,
        include_backward=False,
        include_kv_decode=False,
    )
    assert fwd_only["forward_backward_tok_s"] is None
    assert fwd_only["prefill_tok_s"] > 0

    # MTP heads excluded from prefill eval forward basis
    mtp_report = benchmark_model_throughput(
        _tiny_cfg(use_mtp_heads=1),
        batch_size=1,
        seq_len=6,
        warmup_steps=0,
        measure_steps=1,
        include_backward=True,
        include_kv_decode=False,
    )
    assert mtp_report["audit_basis"] == "eval_no_mtp_heads"
    assert mtp_report["forward_flops_per_token"] < mtp_report["train_forward_flops_per_token"]


def test_benchmark_model_throughput_with_mock_forward_step(monkeypatch):
    import tinyarch_lab.systems.throughput as tp_mod

    cfg = _tiny_cfg()
    base_model = build_model(cfg)

    class StepAwareWrapper(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, targets=None, **kwargs):
            return self.inner(input_ids, targets=targets, **kwargs)

        def forward_step(self, step_ids, state=None):
            out = self.inner(step_ids, collect_telemetry=False)
            step = 1 if state is None else state + 1
            return out["logits"], step

    monkeypatch.setattr(tp_mod, "build_model", lambda c: StepAwareWrapper(base_model))
    report = benchmark_model_throughput(
        cfg,
        batch_size=2,
        seq_len=4,
        warmup_steps=0,
        measure_steps=1,
        include_backward=False,
        include_kv_decode=True,
        decode_steps=3,
    )
    assert report["decode_supported"] is True
    assert report["decode_mode"] == "forward_step"
    assert report["decode_tok_s"] is not None and report["decode_tok_s"] > 0
    assert report["decode_median_ms_per_tok"] is not None and report["decode_median_ms_per_tok"] > 0

    # Raising NotImplementedError in forward_step degrades cleanly
    class UnimplementedStepWrapper(StepAwareWrapper):
        def forward_step(self, step_ids, state=None):
            raise NotImplementedError("no kv step")

    monkeypatch.setattr(tp_mod, "build_model", lambda c: UnimplementedStepWrapper(base_model))
    report2 = benchmark_model_throughput(
        cfg,
        batch_size=2,
        seq_len=4,
        warmup_steps=0,
        measure_steps=1,
        include_backward=False,
        include_kv_decode=True,
        decode_steps=2,
    )
    assert report2["decode_supported"] is False
    assert report2["decode_mode"] is None
    assert report2["decode_tok_s"] is None
    assert report2["decode_median_ms_per_tok"] is None


def test_cli_throughput_and_universal_fit_routes(capsys, tmp_path):
    from tinyarch_lab.scaling.universal import make_synthetic_scaling_family

    parser = build_parser()
    tp_args = parser.parse_args(
        ["throughput", "--preset", "dense_gqa", "--batch-size", "1", "--seq-len", "8", "--steps", "1", "--no-backward"]
    )
    assert tp_args.command == "throughput" and tp_args.no_backward is True

    uf_args = parser.parse_args(["universal-fit", "--demo", "--schedule", "cosine", "--horizon-rule", "sqrt_t"])
    assert uf_args.command == "universal-fit" and uf_args.demo is True and uf_args.horizon_rule == "sqrt_t"

    # Execute throughput CLI route with tiny preset seq_len
    rc = cli_main(
        ["throughput", "--preset", "dense_gqa", "--batch-size", "1", "--seq-len", "8", "--steps", "1", "--no-backward"]
    )
    assert rc == 0
    tp_out = json.loads(capsys.readouterr().out)
    assert tp_out["schema"] == "tinyarch-lab-throughput-v1"
    assert tp_out["prefill_tok_s"] > 0

    # Execute real universal-fit --demo route
    rc2 = cli_main(["universal-fit", "--demo", "--schedule", "cosine", "--horizon-rule", "completep"])
    assert rc2 == 0
    uf_out = json.loads(capsys.readouterr().out)
    assert uf_out["schema"] == "tinyarch-lab-universal-fit-v1"
    assert uf_out["demo"] is True
    assert uf_out["fit"]["collapse_r2"] > 0.9
    assert uf_out["lr_wd_horizon_example"]["horizon_rule"] == "completep"

    # Also test --input JSON with early_stop payload against real universal-fit
    runs = make_synthetic_scaling_family(schedule="cosine")
    target_run = runs[-1]
    in_file = tmp_path / "runs.json"
    in_file.write_text(
        json.dumps(
            {
                "runs": runs,
                "target_scale": target_run["compute"],
                "observed_steps": target_run["steps"][:5],
                "observed_losses": target_run["losses"][:5],
                "total_steps": target_run["steps"][-1],
            }
        ),
        encoding="utf-8",
    )
    rc3 = cli_main(["universal-fit", "--input", str(in_file), "--horizon-rule", "wd_only"])
    assert rc3 == 0
    uf_in_out = json.loads(capsys.readouterr().out)
    assert uf_in_out["demo"] is False
    assert uf_in_out["early_stop_prediction"]["target_scale"] == pytest.approx(target_run["compute"])
    assert uf_in_out["early_stop_prediction"]["predicted_terminal_loss"] > 0
