"""CPU regression tests for numerical probes, live observations and run reports."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tinyarch_lab.checks.doctor import diagnose_monitor_plan
from tinyarch_lab.checks.public import check_public_repo
from tinyarch_lab.diagnostics.hooks import DiagnosticsHookSession
from tinyarch_lab.diagnostics.run import diagnose_run
from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.models.macro.residual import HyperConnectionRouter
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.registry import build_model, get_preset, list_presets
from tinyarch_lab.optim.internal_medicine import (
    _estimate_a_log_horizon,
    compute_bf16_logit_tie_stats,
    compute_bf16_weight_sticking,
    compute_linear_recurrence_health,
    compute_moe_load_health,
    compute_rlvr_internal_medicine,
    compute_role_step_dynamics,
    compute_sv_entropy_diagnostics,
)
from tinyarch_lab.optim.parity import check_bf16_kernel_gold_parity, compute_logit_parity
from tinyarch_lab.optim.telemetry import InternalHealthMonitor, sv_entropy_gap
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint
from tinyarch_lab.rl.trainer import run_rlvr_variable_length_eval
from tinyarch_lab.scaling.batch_lr import estimate_gradient_noise_scale


def strict_json(report):
    return json.loads(json.dumps(report, allow_nan=False))


def test_bf16_logit_ties_use_last_axis_and_eligible_rows():
    logits = torch.tensor([[[1.0, 1.001, 0.0], [2.0, 2.0, 0.0]], [[5.0, 4.0, 3.0], [float("nan"), 0.0, 0.0]]])
    result = strict_json(compute_bf16_logit_tie_stats(logits, targets=torch.tensor([[1, 0], [-100, 2]])))
    assert result["valid_positions"] == 2
    assert result["ignored_positions"] == result["nonfinite_positions"] == 1
    assert result["fp32_tie_rate"] == result["bf16_rounding_created_tie_rate"] == 0.5
    assert result["bf16_tie_rate"] == 1
    unmasked = strict_json(compute_bf16_logit_tie_stats(logits))
    assert unmasked["fp32_tie_rate"] == 1 / 3
    assert unmasked["bf16_tie_rate"] == 2 / 3


@pytest.mark.parametrize("targets,mismatch", [([-100, 0], False), ([1], True)])
def test_bf16_logit_ties_without_observations(targets, mismatch):
    logits = torch.tensor([[1.0, 2.0], [float("inf"), 0.0]])
    result = strict_json(compute_bf16_logit_tie_stats(logits, targets=torch.tensor(targets)))
    assert result["target_shape_mismatch"] is mismatch
    assert result["valid_positions"] == 0
    for field in ("fp32_tie_rate", "bf16_tie_rate", "bf16_rounding_created_tie_rate"):
        assert result[field] is None


def test_weight_sticking_rounds_each_coordinate():
    before = {"w": torch.ones(3)}
    after = {"w": torch.tensor([1 + 1 / 256, 1 - 1 / 256, 1])}
    result = strict_json(compute_bf16_weight_sticking(before, after))
    assert result["zero_update_fraction"] == 1 / 3
    assert result["stuck_update_fraction"] == 0.5
    for i, expected in enumerate([1, 0]):
        probe = compute_bf16_weight_sticking({"w": before["w"][i]}, {"w": after["w"][i]})
        assert probe["stuck_elements"] == expected
    with pytest.raises(ValueError, match="working_dtype"):
        compute_bf16_weight_sticking(before, after, working_dtype=torch.int32)


def test_weight_sticking_skips_nonfinite_pairs():
    result = strict_json(
        compute_bf16_weight_sticking(
            {"w": torch.tensor([float("inf"), 1.0, 2.0])}, {"w": torch.tensor([1.0, float("nan"), 3.0])}
        )
    )
    assert result["nonfinite_elements"] == 2
    assert result["valid_elements"] == result["nonzero_update_elements"] == 1
    assert result["stuck_update_fraction"] == 0


@pytest.mark.parametrize(
    "reference,squared,shannon,renyi",
    [
        ("gaussian_square_mp", False, 0.21686, 0.32780),
        ("gaussian_square_mp", True, 0.5, math.log(2)),
        ("uniform_simplex", False, 0.4227843350984671, math.log(2)),
        ("uniform_simplex", True, 0.4227843350984671, math.log(2)),
    ],
)
def test_sv_reference_offsets(reference, squared, shannon, renyi):
    identity = torch.eye(4)
    result = strict_json(compute_sv_entropy_diagnostics(identity, reference=reference, use_squared=squared))
    assert result["reference_gap_shannon"] == pytest.approx(shannon)
    assert result["reference_gap_renyi2"] == pytest.approx(renyi)
    assert result["sv_entropy_gap"] == pytest.approx(-shannon)
    assert result["renyi2_entropy_gap"] == pytest.approx(-renyi)
    if reference == "uniform_simplex":
        assert sv_entropy_gap(identity, squared=squared) == pytest.approx(-shannon)

    spectrum = torch.diag(torch.tensor([1.0, 2.0]))
    p = 1 / (5 if squared else 3)
    entropy = -p * math.log(p) - (1 - p) * math.log(1 - p)
    expected_gap = math.log(2) - entropy - shannon
    result = strict_json(compute_sv_entropy_diagnostics(spectrum, reference=reference, use_squared=squared))
    assert result["sv_entropy_gap"] == pytest.approx(expected_gap)
    if reference == "uniform_simplex":
        assert sv_entropy_gap(spectrum, squared=squared) == pytest.approx(expected_gap)


def test_sv_extreme_scale_and_degenerate_inputs():
    huge = strict_json(compute_sv_entropy_diagnostics(torch.full((2, 2), 3e38)))
    assert huge["spectral_norm"] == pytest.approx(6e38)
    assert huge["stable_rank"] == pytest.approx(1)
    zero = strict_json(compute_sv_entropy_diagnostics(torch.zeros(2, 3)))
    assert zero["effective_rank"] == zero["stable_rank"] == 0
    assert zero["condition_number"] is None
    one = strict_json(compute_sv_entropy_diagnostics(torch.eye(1)))
    assert one["effective_rank"] == one["stable_rank"] == one["condition_number"] == 1
    for matrix, invalid in [(torch.ones(2, 0), 0), (torch.tensor([[float("inf")]]), 1)]:
        result = strict_json(compute_sv_entropy_diagnostics(matrix))
        assert result["nonfinite_elements"] == invalid
        assert result["effective_rank"] is result["sv_entropy_gap"] is None
    with pytest.raises(ValueError, match="reference"):
        compute_sv_entropy_diagnostics(torch.eye(2), reference="unknown")


def test_role_step_dynamics_on_adam_step_with_tied_head():
    shapes = {
        "matrix": (2, 3),
        "embed": (3, 4),
        "norm_1d": (2,),
        "q_norm_k_norm": (3,),
        "moe_router": (2, 4),
        "gate_1d": (1,),
    }
    params = {name: torch.nn.Parameter(torch.randn(shape)) for name, shape in shapes.items()}
    opt = torch.optim.Adam(params.values(), lr=0.01)
    params["lm_head"] = params["embed"]
    before = {name: p.detach().clone() for name, p in params.items()}
    for p in opt.param_groups[0]["params"]:
        p.grad = torch.randn_like(p)
    opt.step()
    result = strict_json(
        compute_role_step_dynamics(
            before,
            {name: p.detach().clone() for name, p in params.items()},
            lr=0.01,
            role_map={name: [(name, p)] for name, p in params.items()},
            optimizer=opt,
        )
    )
    assert result["matrix"]["numel"] == 6
    assert result["non_matrix"]["numel"] == 26
    assert result["total"]["numel"] == 32
    assert result["embed"] == result["lm_head"]
    for name, p in params.items():
        role = result[name]
        assert role["moment_elements"] == role["numel"] == p.numel()
        for field in (
            "weight_rms",
            "update_rms",
            "relative_step_u",
            "analytic_elr",
            "rotation_angle_rad",
            "m_rms",
            "sqrt_v_rms",
            "m_to_sqrt_v_ratio",
        ):
            assert math.isfinite(role[field])
        assert role["relative_step_u"] == pytest.approx(role["update_rms"] / role["weight_rms"])
        assert role["analytic_elr"] == pytest.approx(0.01 / before[name].double().square().sum().item())
        state = opt.state[p]
        assert role["m_rms"] == pytest.approx(state["exp_avg"].square().mean().sqrt().item())
        assert role["sqrt_v_rms"] == pytest.approx(state["exp_avg_sq"].mean().sqrt().item())


def test_moe_persistent_inactivity_survives_json_checkpoint():
    counts = [5, 0]
    model = torch.nn.Linear(2, 2)
    monitor = InternalHealthMonitor()
    first = strict_json(monitor.collect_step(model, {"expert_counts": counts}, step=1))
    direct = strict_json(compute_moe_load_health(counts))
    for report in (direct, first):
        assert report["moe_microbatch_idle_frac"] == 0.5
        assert report["moe_exposure_sufficient"] is False
        assert report["moe_persistent_dead_frac"] is None
    assert "persistent_dead_experts" not in first["alerts"]
    saved = strict_json(monitor.state_dict())
    assert saved["moe_cumulative_counts"] == counts
    restored = InternalHealthMonitor()
    restored.load_state_dict(saved)
    second = strict_json(restored.collect_step(model, {"expert_counts": counts}, step=2))
    assert restored.state_dict()["moe_cumulative_counts"] == [10, 0]
    assert second["moe_exposure_sufficient"] is True
    assert second["moe_persistent_dead_frac"] == second["moe_load_gini"] == 0.5
    assert second["moe_max_vio"] == second["moe_min_vio"] == 1
    assert second["moe_routing_entropy"] == 0
    assert "persistent_dead_experts" in second["alerts"]


@pytest.mark.parametrize("log_floor,risk", [(-5.0, False), (-5.01, True)])
def test_linear_recurrence_health_boundaries(log_floor, risk):
    stats = strict_json(
        compute_linear_recurrence_health(
            state=torch.full((4,), 1e280, dtype=torch.float64),
            decay=torch.tensor([0.999, 1.0, 1e-4, 0.0], dtype=torch.float64),
            beta=torch.tensor([1.94, 1.95]),
            a_log=torch.tensor([0.0, 1.0]),
            log_decay=torch.tensor([0.0, log_floor]),
            chunk_size=16,
        )
    )
    assert stats["state_rms"] == 1e280
    assert stats["decay_near_one_frac"] == stats["decay_near_zero_frac"] == 0.25
    assert stats["beta_near_limit_frac"] == 0.5
    assert stats["kda_safe_gate_overflow_risk"] is risk
    expected = 1 / (-math.expm1(-math.log1p(math.exp(-6.9))))
    assert _estimate_a_log_horizon(0.0) == pytest.approx(expected)
    assert stats["a_log_horizon_max"] == pytest.approx(expected)


def test_teacher_forcing_parity_catches_rank_21_jump():
    ref = torch.linspace(2, 0, 21)
    cand = ref.clone()
    cand[-1] = 4.0
    result = strict_json(compute_logit_parity(ref, cand))
    assert result["top20_kl"] == pytest.approx(0, abs=1e-7)
    assert result["top20_plus_other_kl"] > 0
    assert result["top1_flip_rate"] == 1
    assert 0 < result["ref_topk_mass"] < 1
    assert result["topk_overlap"] == pytest.approx(19 / 20)


@pytest.mark.parametrize("size,delta,passed", [(1000, 1, False), (999, 1, False), (3000, 2, False), (1001, 1, True)])
def test_kernel_gold_boundary_tolerances(size, delta, passed):
    ref = torch.full((size,), 10.0)
    cand = ref.clone()
    cand[0] += delta
    result = strict_json(check_bf16_kernel_gold_parity(ref, cand))
    assert result["rel_avg"] == pytest.approx(delta / (size * 10))
    assert result["rel_max"] == delta / 10
    assert result["passed"] is passed


def test_kernel_gold_nonfinite():
    result = strict_json(check_bf16_kernel_gold_parity(torch.ones(1), torch.tensor([float("nan")])))
    assert result["finite"] is result["passed"] is False
    assert result["rel_avg"] is result["rel_max"] is None


@pytest.mark.parametrize("gradients,valid", [([1.0, -1.0], False), ([1.0, 2.0], True)])
def test_gradient_noise_scale_signal_contract(gradients, valid):
    stats = strict_json(estimate_gradient_noise_scale(torch.tensor(gradients), small_batch_size=1, big_batch_size=2))
    assert stats["signal_to_noise_valid"] is valid
    if valid:
        assert stats["b_noise"] == stats["gradient_noise_scale"] == pytest.approx(0.25)
    else:
        assert stats["b_noise"] is stats["gradient_noise_scale"] is stats["efficiency_at_small"] is None


@pytest.mark.parametrize(
    "rewards,all_equal,pass_pow",
    [
        ([1, 1, 0, 1], 0, 0.5),
        ([0, 0, 0, 0], 1, 0),
    ],
)
def test_rlvr_masked_ratios_and_group_outcomes(rewards, all_equal, pass_pow):
    rollout = torch.full((4, 1), -3.0, dtype=torch.float64)
    ratios = torch.tensor([[1.0], [2.0], [4.0], [10.0]], dtype=torch.float64)
    stats = strict_json(
        compute_rlvr_internal_medicine(
            rollout + ratios.log(),
            rollout,
            torch.tensor(rewards),
            group_size=4,
            k_eval=2,
            completion_mask=torch.tensor([[1], [1], [1], [0]]),
            router_match_mask=torch.tensor([[1], [0], [1], [0]]),
        )
    )
    assert stats["pass_pow_k"] == pass_pow
    assert stats["zero_variance_group_fraction"] == all_equal
    assert stats["valid_completion_tokens"] == 3
    assert stats["importance_ess"] == pytest.approx(49 / 21)
    assert stats["importance_ratio_p95"] == pytest.approx(3.8)
    assert stats["importance_ratio_max"] == pytest.approx(4)
    assert stats["router_replay_agreement"] == pytest.approx(2 / 3)


def test_variable_length_eval_without_replacement_curve():
    curves = strict_json(
        run_rlvr_variable_length_eval(
            algorithm="dapo", steps=3, group_size=4, num_prompts=1, k_eval=2, max_completion_tokens=4, seed=10
        )
    )["curves"]
    counts = [round(4 * p) for p in curves["pass@1"]]
    assert len(counts) == 3 and any(0 < c < 4 for c in counts)
    assert curves["pass^k"] == [math.comb(c, 2) / math.comb(4, 2) for c in counts]
    assert curves["pass_pow_k_k"] == [2] * 3


def hook_inventory(model):
    return [(tuple(m._forward_hooks), tuple(m._forward_pre_hooks)) for m in model.modules()]


@torch.no_grad()
def test_mhc_nonnegative_matrix_with_imperfect_row_sums():
    router = HyperConnectionRouter(d_model=4, n_streams=2, mode="mhc", sinkhorn_iters=1)
    router.dynamic.weight.zero_()
    router.static[:4].copy_(torch.tensor([math.log(3), 0.0, 0.0, 0.0]))
    with DiagnosticsHookSession(router) as session:
        router.read(torch.ones(1, 2, 4))
    metrics = strict_json(session.summarize())
    # One iteration yields rows [3/5, 1/3] and [2/5, 2/3].
    assert metrics["mhc_doubly_stochastic_err"] == pytest.approx([1 / 15], abs=1e-6)
    assert metrics["mhc_negative_entry_frac"] == [0.0]


@pytest.mark.parametrize(
    "preset",
    [
        "dense_gqa",
        "olmicro_gdn_4_1",
        "t3_moe_relu2",
        "t3_looped_r4_moe",
        "mhc_lite",
        "qkv_split_attnres",
        "mla",
        "tpa",
        "go_mhc",
    ],
)
def test_model_hook_session(preset, monkeypatch):
    assert preset in list_presets()
    layers = {"t3_looped_r4_moe": 3, "qkv_split_attnres": 2, "t3_moe_relu2": 2}
    cfg = get_preset(
        preset,
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=layers.get(preset, 1),
        d_ff=32,
        vocab_size=16,
        seq_len=1,
        moe_num_experts=2,
    )
    fingerprint = method_source_fingerprint(cfg)
    model = build_model(cfg).eval()
    if preset == "olmicro_gdn_4_1":
        with torch.no_grad():
            mixer = next(m for m in model.modules() if isinstance(m, LinearAttentionMixer))
            mixer.A_log.copy_(torch.tensor([[-1.0], [2.0]]))
            mixer.decay_proj.weight.zero_()
            mixer.decay_proj.bias.copy_(torch.tensor([-12.0, 3.0]))
            mixer.beta_proj.weight.zero_()
            mixer.beta_proj.bias.fill_(1.0)
    tokens = torch.tensor([[1], [2]])
    expected = model(tokens)["logits"]
    original = hook_inventory(model)

    def unexpected_expert_call(*args, **kwargs):
        pytest.fail("Batched expert dispatch fell back to individual expert calls")

    for router in (m for m in model.modules() if isinstance(m, MoEFFN)):
        for expert in router.experts:
            monkeypatch.setattr(expert, "forward", unexpected_expert_call)
    with DiagnosticsHookSession(model) as session:
        assert hook_inventory(model) != original
        logits = model(tokens)["logits"]
        metrics = session.summarize()
    assert hook_inventory(model) == original
    assert method_source_fingerprint(cfg) == fingerprint
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    counts = metrics.pop("expert_counts", None)
    metrics.pop("expert_counts_by_router", None)
    strict_json(metrics)
    assert min(metrics["input_rms"]) > 0
    if preset == "dense_gqa":
        assert min(metrics["attn_q_rms"]) > 0
    elif preset == "olmicro_gdn_4_1":
        assert min(metrics["state_rms"]) > 0
        assert metrics["mean_decay_gate"] and all(0 < x <= 1 for x in metrics["mean_decay_gate"])
        assert metrics["beta_max"] == pytest.approx([cfg.beta_max / (1 + math.exp(-1))])
        assert metrics["decay_near_one_frac"] == [0.5]
        assert metrics["a_log_min"] == [-1.0]
        assert metrics["a_log_max"] == [2.0]
        assert min(metrics["beta_mean"]) > 0
        horizons = metrics["a_log_horizon_max"]
        expected_horizons = [_estimate_a_log_horizon(x) for x in metrics["a_log_min"]]
        assert horizons and min(horizons) > 0
        assert horizons == pytest.approx(expected_horizons)
    elif preset in ("t3_moe_relu2", "t3_looped_r4_moe"):
        assert counts is not None and counts.sum().item() > 0
        if preset == "t3_looped_r4_moe":
            assert metrics["loop_delta_rel"]
    elif preset in {"mla", "tpa"}:
        assert metrics["attn_entropy"]
    elif preset == "go_mhc":
        assert metrics["mhc_negative_entry_frac"]
    elif preset == "mhc_lite":
        assert max(metrics["mhc_doubly_stochastic_err"]) < 1e-5
        assert set(metrics["mhc_negative_entry_frac"]) == {0.0}
    else:
        assert max(metrics["attnres_depth_entropy"]) > 0


def test_multihead_router_counts_across_microbatches():
    cfg = get_preset(
        "t3_moe_relu2",
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=2,
        d_ff=32,
        vocab_size=16,
        seq_len=2,
        moe_num_experts=2,
        moe_multihead_latent_heads=2,
    )
    model = build_model(cfg).eval()
    router = next(m for m in model.modules() if isinstance(m, MoEFFN))
    with DiagnosticsHookSession(model) as session:
        expected = torch.zeros(2, 2)
        for tokens in ([[1, 2]], [[2, 3]]):
            outputs = model(torch.tensor(tokens), collect_telemetry=True)
            expected += router.last_dispatch[..., :2].ne(0).sum(0)
        merged = session.merge_outputs(outputs)
    assert torch.equal(merged["expert_counts"], expected.flatten())
    assert len(merged["moe_dead_frac"]) == 2
    assert all("moe_dead_frac" not in values for values in merged["telemetry"].values())


def write_events(directory, events):
    path = directory / "metrics.jsonl"
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in events))
    return path


def snapshot_files(directory):
    return {
        p.relative_to(directory): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
        for p in directory.rglob("*")
        if p.is_file()
    }


def test_diagnose_run_healthy_and_read_only(tmp_path):
    write_events(tmp_path, [{"step": 1, "loss": 1.0, "telemetry": {"input_rms": 0.9}}])
    (tmp_path / "run_status.json").write_text('{"status":"running"}')
    before = snapshot_files(tmp_path)
    report = strict_json(diagnose_run(tmp_path))
    assert report["status"] == "healthy"
    assert report["alerts"] == report["errors"] == []
    assert snapshot_files(tmp_path) == before
    # An open run has no final audit proof. The CLI still returns its structured diagnosis.
    cli = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "diagnose-run", str(tmp_path), "--verify-audit"],
        capture_output=True,
        text=True,
    )
    assert snapshot_files(tmp_path) == before
    result = strict_json(json.loads(cli.stdout))
    assert cli.returncode == 1
    assert result["errors"] == ["audit_failed"]
    assert result["audit"]["passed"] is False
    assert result["summary"] == report["summary"]


def test_diagnose_run_exposure_gated_alerts(tmp_path):
    rows = [
        {
            "step": i,
            "telemetry": {
                "beta_max": 1.95,
                "bf16_rounding_created_tie_rate": 0.2,
                "stuck_update_fraction": 0.75,
                "moe_persistent_dead_frac": 0.5,
                "moe_exposure_sufficient": i == 3,
            },
        }
        for i in (1, 2, 3)
    ]
    write_events(tmp_path, rows)
    result = strict_json(diagnose_run(tmp_path))
    assert result["status"] == "alerts"
    alerts = {a["code"]: a for a in result["alerts"]}
    assert {
        "delta_rule_beta_near_two",
        "bf16_logit_tie_collision",
        "bf16_weight_sticking_high",
        "moe_persistent_dead_experts",
    } <= alerts.keys()
    assert alerts["moe_persistent_dead_experts"]["first_step"] == 3
    assert alerts["moe_persistent_dead_experts"]["samples"] == 1
    assert alerts["bf16_weight_sticking_high"]["samples"] == 3


def test_diagnose_run_incomplete_tail(tmp_path):
    path = write_events(tmp_path, [{"step": 1, "telemetry": {"input_rms": 1.0}}])
    with path.open("ab") as stream:
        stream.write(b'{"step":2,"loss":')
    report = strict_json(diagnose_run(tmp_path))
    assert report["status"] == "healthy"
    assert report["coverage"]["incomplete_tail"] is True
    assert report["coverage"]["event_count"] == 1
    (tmp_path / "run_status.json").write_text('{"status":"complete"}')
    assert diagnose_run(tmp_path)["status"] == "invalid"


@pytest.mark.parametrize(
    "artifact", ["metrics.jsonl", "budget.json", "provenance.json", "bpb_final.json", "run_status.json"]
)
@pytest.mark.parametrize("token", ["NaN", "Infinity"])
def test_diagnose_run_rejects_nonfinite_json(tmp_path, artifact, token):
    write_events(tmp_path, [{"step": 1, "loss": 1.0}])
    (tmp_path / artifact).write_text('{"step":1,"nested":{"value":' + token + "}}\n")
    report = strict_json(diagnose_run(tmp_path))
    assert report["status"] == "invalid"
    assert report["errors"] == ["nonfinite_json"]


def test_diagnose_run_sparse_rank_history_and_legacy_fields(tmp_path):
    for rank in (0, 1):
        directory = tmp_path / f"rank-{rank}"
        directory.mkdir()
        write_events(
            directory,
            [
                {
                    "step": step,
                    "train_loss": rank + step / 10,
                    "telemetry": {"spike_forensics": {"spike_detected": step == 20, "root_cause": "gradient_jump"}},
                }
                for step in (10, 20, 30)
            ],
        )
    for rank in (None, 0, 1):
        report = strict_json(diagnose_run(tmp_path, rank=rank))
        assert report["status"] == "alerts"
        assert report["coverage"]["ranks_found"] == [0, 1]
        history = report["health_history"]
        assert [row["step"] for row in history] == [10, 20, 30]
        assert [row["loss"] for row in history] == [x + (rank or 0) for x in (1, 2, 3)]
        assert history[1]["spike_detected"] is True
        assert history[1]["root_cause"] == "gradient_jump"


def test_checkpoint_preservation_prefers_newer_local_step(tmp_path):
    from tinyarch_lab.runtime.checkpoint import resolve_checkpoint, save_checkpoint, verify_checkpoint

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    local = tmp_path / "local"
    save_checkpoint(
        local / "checkpoints" / "step-20",
        model,
        optimizer,
        {"step": 20},
        model_hash="model",
        protocol_hash="protocol",
        mode="research",
    )
    save_checkpoint(
        local / "checkpoints" / "step-40",
        model,
        optimizer,
        {"step": 40},
        model_hash="model",
        protocol_hash="protocol",
        mode="research",
    )
    (local / "provenance.json").write_text("{}")
    (local / "run_status.json").write_text(json.dumps({"step": 40, "status": "running"}))
    write_events(local, [{"step": 40, "loss": 1.0}])

    latest = Path(resolve_checkpoint(local))
    assert latest.name == "step-40"
    verify_checkpoint(latest)
    assert json.loads((local / "metrics.jsonl").read_bytes())["step"] == 40
    assert json.loads((local / "run_status.json").read_bytes())["step"] == 40


def test_recurrent_train_diagnostics(tmp_path):
    cfg = get_preset(
        "olmicro_gdn_4_1",
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        d_ff=32,
        vocab_size=16,
        seq_len=4,
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg.to_dict()))
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}))
    run_dir = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tinyarch_lab",
            "train",
            "--config",
            str(config),
            "--site-config",
            str(site),
            "--output",
            str(run_dir),
            "--backend",
            "cpu",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--telemetry-every",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = strict_json(diagnose_run(run_dir, verify_audit=True))
    assert report["audit"]["passed"]
    assert report["status"] in {"healthy", "alerts"}
    assert report["coverage"]["metric_availability"]["linear"]["linear_beta_max"] == 2
    (run_dir / "run_status.json").write_text('{"status":"failed","step":2}')
    failure = diagnose_run(run_dir)
    assert failure["status"] == "failed"
    assert "training_failed" in failure["errors"]


def test_failed_before_first_sample_and_selected_rank(tmp_path):
    failed = '{"status":"failed","step":0}'
    (tmp_path / "run_status.json").write_text(failed)
    assert diagnose_run(tmp_path)["status"] == "failed"
    for rank in (0, 1):
        (tmp_path / f"rank-{rank}").mkdir()
    write_events(tmp_path / "rank-0", [{"step": 1, "input_rms": 1}])
    (tmp_path / "rank-0/run_status.json").write_text('{"status":"running"}')
    (tmp_path / "rank-1/run_status.json").write_text(failed)
    assert diagnose_run(tmp_path)["status"] == "healthy"
    first = diagnose_run(tmp_path, rank=1)
    assert first["status"] == "failed"
    assert first["coverage"]["event_count"] == 0
    assert diagnose_run(tmp_path, rank=2)["status"] == "invalid"


def test_loop_deltas_compare_corresponding_streams():
    cfg = get_preset(
        "t3_looped_r4_moe",
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=3,
        d_ff=32,
        vocab_size=16,
        seq_len=1,
        moe_num_experts=2,
    )
    model = build_model(cfg)
    with DiagnosticsHookSession(model) as session:
        block = next(iter(session._loop_steps))
        for step in (0, 1):
            for kwargs, value in (({"alf_agg": None}, 2.0), ({"alf_agg": None}, 5.0), ({}, 100.0)):
                x = torch.tensor([value * (step + 1)])
                session._block(block, (x,), {"step": step, **kwargs}, (x,))
        assert session.summarize()["loop_delta_rel"] == pytest.approx([1.0, 1.0, 1.0])


def test_legacy_health_and_truncated_row(tmp_path):
    path = write_events(
        tmp_path,
        [
            {
                "step": 1,
                "spike_detected": False,
                "spike_forensics": {"spike_detected": True, "max_attn_logit": 120},
                "telemetry": {"max_attn_logit": True, "spike_forensics": {"max_attn_logit": 3}},
            }
        ],
    )
    report = diagnose_run(tmp_path)
    assert report["health_history"][0]["spike_detected"] is True
    assert report["summary"]["max_attn_logit"]["max"] == 120
    with path.open("ab") as stream:
        stream.write(b'{"step":2,\n')
    assert diagnose_run(tmp_path)["status"] == "invalid"


@pytest.mark.parametrize("flag", ["kda_safe_gate_overflow_risk", "state_fro_overflow"])
def test_linear_risk_and_legacy_availability(tmp_path, flag):
    write_events(tmp_path, [{"step": 1, "linear_state_norm": 2, flag: True}])
    report = strict_json(diagnose_run(tmp_path))
    assert report["status"] == "alerts"
    assert flag in {entry["code"] for entry in report["alerts"]}
    assert report["coverage"]["metric_availability"]["linear"][flag] == 1
    assert report["summary"]["linear_state_norm"]["max"] == 2


def test_health_requires_usable_measurements(tmp_path):
    write_events(tmp_path, [{"step": 1, "loss": 1, "telemetry": {"unknown": "sample"}}])
    assert diagnose_run(tmp_path)["status"] == "insufficient_data"


@pytest.mark.parametrize(
    "baseline,late,expected", [(1.0, 1.0, False), (1.0, 4.0, True), (0.0, 1e-9, False), (0.0, 1.0, True)]
)
def test_gradient_frequency_uses_gradient_evidence(tmp_path, baseline, late, expected):
    write_events(
        tmp_path,
        [
            {
                "step": i,
                "grad_norm": baseline if i < 6 else late,
                "spike_detected": i >= 6,
                "root_cause": "attention_logit_explosion",
            }
            for i in range(12)
        ],
    )
    codes = {alert["code"] for alert in diagnose_run(tmp_path)["alerts"]}
    assert ("grad_norm_spike_frequency_rising" in codes) == expected


def plan_codes(config, plan=None, capabilities=None):
    return {entry["code"] for entry in strict_json(diagnose_monitor_plan(config, plan, capabilities))}


def test_monitor_plan_tpu_cadence_and_observability():
    cfg = get_preset("dense_gqa")
    plan = {"backend": "tpu_xla", "compute_svd": True, "log_every": 10, "telemetry_every": 3}
    assert {
        "scores_unavailable_on_backend",
        "beta_probe_inapplicable",
        "global_svd_requires_full_weights",
        "telemetry_requires_host_sync_off_boundary",
        "sparse_log_incompatible_with_run_audit",
    } <= plan_codes(cfg, plan)
    plan["telemetry_every"] = 20
    assert "telemetry_requires_host_sync_off_boundary" not in plan_codes(cfg, plan)
    plan["log_every"] = 1
    assert "sparse_log_incompatible_with_run_audit" not in plan_codes(cfg, plan)
    assert "global_svd_requires_full_weights" not in plan_codes(cfg, plan, {"sharded": False})


@pytest.mark.parametrize(
    "placements", [{"placements": ["Partial"]}, {"multi_mesh": True}, {"placements": ["Shard(0)", "Replicate"]}]
)
def test_monitor_plan_dtensor_placement(placements):
    cfg = get_preset("dense_gqa")
    assert "unsupported_dtensor_placement" in plan_codes(cfg, capabilities=placements)
    assert "unsupported_dtensor_placement" not in plan_codes(cfg, capabilities={"placements": ["Shard(0)"]})


def test_monitor_plan_linear_precision_guard():
    cfg = get_preset("olmicro_gdn_4_1", precision_sim="bf16")
    risk = "kda_alog_precision_risk"
    assert risk in plan_codes(cfg)
    assert "beta_probe_inapplicable" not in plan_codes(cfg)
    assert risk not in plan_codes(cfg, capabilities={"fp32_state_guard": True})
    assert risk not in plan_codes(cfg.with_updates(precision_sim="fp32"))
    assert risk not in plan_codes(get_preset("dense_gqa", precision_sim="bf16"))


def test_diagnostics_test_source_is_public_clean(tmp_path):
    directory = tmp_path / "tests"
    directory.mkdir()
    shutil.copyfile(__file__, directory / Path(__file__).name)
    report = check_public_repo(tmp_path)
    assert report["scanned_files"] == 1
    assert report["passed"], report["findings"]
