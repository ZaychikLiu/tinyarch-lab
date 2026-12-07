"""Regression tests for Wave 1 Batch A: internal medicine, parity, precision, RLVR, and post-train safety."""

import argparse
import copy
import json
import math

import pytest
import torch
from torch import nn

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.optim.internal_medicine import compute_bf16_weight_sticking
from tinyarch_lab.optim.optimizers import AdEMAMix, Anvil, Muon, build_optimizer
from tinyarch_lab.optim.parity import (
    check_batch_invariance,
    check_ce_kernel_divergence,
    check_chunk_vs_recurrent_parity,
    check_merge_parity,
    check_varlen_batch_invariance,
)
from tinyarch_lab.optim.precision import (
    DelayedAmaxHistory,
    LayerIndexPrecisionPolicy,
    asymmetric_qdq_ste,
    compute_quant_block_stats,
    quantize_dequantize,
)
from tinyarch_lab.optim.telemetry import InternalHealthMonitor, _optimizer_moments
from tinyarch_lab.posttrain.peft_distill_merge import (
    LoRALinear,
    annealed_fkl_ikl_opd_loss,
    check_opd_overlap_preflight,
    context_distillation_loss,
    inject_lora,
    opd_loss,
    scheduled_kl_distill_loss,
    topk_sparse_kd_loss,
)
from tinyarch_lab.rl.frontier_rl import compute_token_entropy_covariance
from tinyarch_lab.rl.trainer import _rollout_metrics, compute_router_replay_agreement
from tinyarch_lab.train import _resolve_data_mix, add_train_arguments, train


def _make_train_args(tmp_path, name, extra=(), vocab_size=16):
    config = tmp_path / "model.json"
    config.write_text(
        json.dumps(
            LMConfig(
                vocab_size=vocab_size,
                seq_len=8,
                d_model=8,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=4,
                d_ff=16,
                dropout=0.0,
            ).to_dict()
        )
    )
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps(
            {
                "runtime_dir": str(tmp_path / "runtime"),
                "hf_cache_dir": str(tmp_path / "cache"),
            }
        )
    )
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    return parser.parse_args(
        [
            "--config",
            str(config),
            "--site-config",
            str(site),
            "--output",
            str(tmp_path / name),
            "--backend",
            "cpu",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--eval-every",
            "4",
            "--save-every",
            "4",
            "--warmup-steps",
            "1",
            "--weight-decay",
            "0.05",
            *extra,
        ]
    )


def test_train_lightweight_forensics_weight_decay_and_spike_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda cfg: "test-fp")
    seen_calls = []
    from tinyarch_lab.optim.telemetry import SpikeForensicsTracker

    orig_observe = SpikeForensicsTracker.observe_step

    def wrapped_observe(self, model, step, loss, **kwargs):
        seen_calls.append((step, kwargs.get("weight_decay"), kwargs.get("outputs")))
        return orig_observe(self, model, step, loss, **kwargs)

    monkeypatch.setattr(SpikeForensicsTracker, "observe_step", wrapped_observe)

    def forbid_hooks(*args, **kwargs):
        raise AssertionError("DiagnosticsHookSession must not activate when telemetry_every == 0")

    monkeypatch.setattr("tinyarch_lab.diagnostics.hooks.DiagnosticsHookSession.__enter__", forbid_hooks)

    args = _make_train_args(tmp_path, "run_light", ["--telemetry-every", "0", "--log-every", "2"])
    result = train(args)
    assert result["step"] == 4
    assert [(s, wd, out is None) for s, wd, out in seen_calls] == [
        (2, pytest.approx(0.05), True),
        (4, pytest.approx(0.05), True),
    ]
    events = [
        json.loads(line) for line in (tmp_path / "run_light" / "metrics.jsonl").read_text().splitlines() if line.strip()
    ]
    assert len(events) == 4
    for ev in events:
        assert 0.0 <= ev["grad_clip_fraction"] <= 1.0
        assert 0.0 <= ev["grad_spike_freq_128"] <= 1.0
        assert 0.0 <= ev["olmo_spike_score_1000"] <= 1.0
    assert "spike_forensics" in events[1] and "spike_forensics" in events[3]
    assert "spike_forensics" not in events[0]


def test_train_adam_lr_and_base_lr_scale_ratios(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda cfg: "test-fp")
    recorded_group_lrs = []
    orig_step = torch.optim.AdamW.step

    def spy_step(self, *args, **kwargs):
        recorded_group_lrs.append([(g.get("role"), g["lr"], g.get("base_lr_scale")) for g in self.param_groups])
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy_step)
    args = _make_train_args(
        tmp_path,
        "run_adam_lr",
        [
            "--optimizer",
            "adamw",
            "--lr",
            "0.002",
            "--adam-lr",
            "0.0005",
            "--steps",
            "2",
            "--eval-every",
            "2",
            "--save-every",
            "2",
        ],
    )
    train(args)
    assert len(recorded_group_lrs) == 2
    for step_groups in recorded_group_lrs:
        roles = {role: (lr, scale) for role, lr, scale in step_groups}
        assert roles["matrix_muon"][1] == pytest.approx(1.0)
        assert roles["embedding"][1] == pytest.approx(0.25)
        assert roles["embedding"][0] == pytest.approx(0.25 * roles["matrix_muon"][0])


def test_resolve_data_mix_varlen_preserve_doc_boundaries(tmp_path, monkeypatch):
    import tinyarch_lab.data.pipeline as pipeline_mod

    shard_dir = tmp_path / "dom_a"
    shard_dir.mkdir()
    (shard_dir / "a.txt").write_text("hello world\nsecond doc\n")
    mix_file = tmp_path / "mix.json"
    mix_file.write_text(json.dumps({"dom_a": 1.0}))

    captured = {}

    class DummyWeightedMixture:
        def __init__(self, domains, seq_len, seed=42, preserve_doc_boundaries=False):
            captured["preserve_doc_boundaries"] = preserve_doc_boundaries
            self.domains = domains

    monkeypatch.setattr(pipeline_mod, "WeightedMixtureDataset", DummyWeightedMixture)
    _resolve_data_mix(mix_file, None, seq_len=8, seed=0, rank=0, world_size=1, pack_mode="varlen")
    assert captured["preserve_doc_boundaries"] is True

    # Fallback safely when preserve_doc_boundaries is not in signature.
    class LegacyWeightedMixture:
        def __init__(self, domains, seq_len, seed=42):
            self.domains = domains

    monkeypatch.setattr(pipeline_mod, "WeightedMixtureDataset", LegacyWeightedMixture)
    ds = _resolve_data_mix(mix_file, None, seq_len=8, seed=0, rank=0, world_size=1, pack_mode="varlen")
    assert isinstance(ds, LegacyWeightedMixture)


def test_moe_load_metrics_distributed_sync(monkeypatch):
    model = nn.Linear(4, 4)
    monitor = InternalHealthMonitor()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(tensor, op=torch.distributed.ReduceOp.SUM):
        assert op == torch.distributed.ReduceOp.SUM
        # Simulate rank 1 contributing [0, 6] to rank 0's [6, 0].
        tensor.add_(torch.tensor([0.0, 6.0], dtype=tensor.dtype, device=tensor.device))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    synced = monitor._moe_load_metrics({"expert_counts": torch.tensor([6.0, 0.0])}, model, distributed_sync=True)
    assert synced["moe_max_vio"] == pytest.approx(0.0)
    assert synced["moe_min_vio"] == pytest.approx(0.0)
    assert synced["moe_exposure_sufficient"] is True
    assert synced["moe_persistent_dead_frac"] == pytest.approx(0.0)

    local_only = InternalHealthMonitor()._moe_load_metrics(
        {"expert_counts": torch.tensor([6.0, 0.0])}, model, distributed_sync=False
    )
    assert local_only["moe_max_vio"] == pytest.approx(1.0)


def test_collect_step_softmax_collapse_nll_quantiles_softcap_and_moe_margin():
    cfg = get_preset(
        "dense_gqa",
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        d_ff=32,
        vocab_size=8,
        seq_len=4,
        logit_softcap=15.0,
    )
    model = build_model(cfg)
    monitor = InternalHealthMonitor()
    monitor.snapshot_weights(model)

    logits = torch.tensor(
        [
            [[14.8, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]],
        ]
    )
    targets = torch.tensor([[0, 1]])
    teacher_logits = logits.clone() + 1e-6
    nll = torch.tensor([0.5, 1.0, 5.0, 25.0])
    router_logits = torch.tensor([[[5.0, 4.9, 1.0], [3.0, 1.0, 0.0]]])

    report = monitor.collect_step(
        model,
        {
            "logits": logits,
            "teacher_logits": teacher_logits,
            "nll": nll,
            "router_logits": router_logits,
        },
        step=1,
        targets=targets,
    )
    assert report["softmax_collapse_risk"] == pytest.approx(0.0)
    assert report["softmax_cancellation_residual"] is not None
    assert math.isfinite(report["softmax_cancellation_residual"])
    assert isinstance(report["softmax_cancellation_risk"], bool)
    assert report["logit_mean"] == pytest.approx(float(logits.mean()))
    assert report["softcap_saturation_frac"] == pytest.approx(1.0 / 16.0)
    assert report["nll_p50"] == pytest.approx(float(torch.quantile(nll, 0.50)))
    assert report["nll_p95"] == pytest.approx(float(torch.quantile(nll, 0.95)))
    assert report["nll_p99"] == pytest.approx(float(torch.quantile(nll, 0.99)))
    assert report["nll_p99_9"] == pytest.approx(float(torch.quantile(nll, 0.999)))
    assert report["ce_gt_20_frac"] == pytest.approx(0.25)
    assert report["moe_margin_p01"] == pytest.approx(float(torch.quantile(torch.tensor([0.1, 2.0]), 0.01)))


def test_collect_step_hybrid_grad_ratio_norm_gamma_and_optimizer_buffers():
    cfg = get_preset(
        "olmicro_gdn_4_1",
        d_model=16,
        head_dim=8,
        n_heads=2,
        n_kv_heads=2,
        n_layers=5,
        d_ff=32,
        vocab_size=16,
        seq_len=4,
    )
    model = build_model(cfg)
    monitor = InternalHealthMonitor()
    monitor.snapshot_weights(model)
    ids = torch.tensor([[1, 2, 3, 4]])
    out = model(ids, targets=ids)
    out["loss"].backward()

    # Check optimizer buffer inspection across Muon, Anvil, and AdEMAMix.
    p_muon = nn.Parameter(torch.randn(4, 4))
    p_muon.grad = torch.ones_like(p_muon)
    opt_muon = Muon([p_muon], lr=0.01)
    opt_muon.step()
    assert "momentum_buffer" in _optimizer_moments(opt_muon)[p_muon]

    p_anvil = nn.Parameter(torch.randn(4, 4))
    p_anvil.grad = torch.ones_like(p_anvil)
    opt_anvil = Anvil([p_anvil], lr=0.01)
    opt_anvil.step()
    anvil_state = _optimizer_moments(opt_anvil)[p_anvil]
    assert "fast" in anvil_state and "slow" in anvil_state

    p_adema = nn.Parameter(torch.randn(4, 4))
    p_adema.grad = torch.ones_like(p_adema)
    opt_adema = AdEMAMix([p_adema], lr=0.01)
    opt_adema.step()
    assert "exp_avg_slow" in _optimizer_moments(opt_adema)[p_adema]

    opt = build_optimizer(model, name="muon_hybrid", lr=1e-3)
    opt.step()
    report = monitor.collect_step(model, out, step=1, optimizer=opt, targets=ids)
    assert report["norm_gamma_absmax"] is not None and report["norm_gamma_absmax"] > 0
    assert report["hybrid_attn_vs_linear_grad_rms_ratio"] is not None
    assert report["hybrid_attn_vs_linear_grad_rms_ratio"] > 0
    assert report["momentum_buffer_rms"] > 0
    assert report["role_step_dynamics"]["matrix"]["m_rms"] == pytest.approx(
        report["role_step_dynamics"]["matrix"]["momentum_buffer_rms"]
    )


def test_collect_rlvr_step_alerts():
    monitor = InternalHealthMonitor()
    healthy = monitor.collect_rlvr_step(
        {
            "rollout_train_kl": 0.01,
            "importance_ratio_p95": 1.2,
            "importance_ess_ratio": 0.8,
            "zero_variance_group_fraction": 0.1,
            "router_replay_applicable": True,
            "router_replay_agreement": 0.95,
            "truncation_rate": 0.05,
            "repetition_rate": 0.02,
        },
        step=5,
    )
    assert healthy["step"] == 5 and healthy["alerts"] == []

    unhealthy = monitor.collect_rlvr_step(
        {
            "rollout_train_kl": 0.5,
            "importance_ratio_p95": 10.0,
            "importance_ess_ratio": 0.05,
            "zero_variance_group_fraction": 0.9,
            "router_replay_applicable": True,
            "router_replay_agreement": 0.4,
            "truncation_rate": 0.7,
            "repetition_rate": 0.4,
        },
        step=6,
    )
    assert {
        "rlvr_off_policy_drift",
        "rlvr_zero_variance_collapse",
        "rlvr_router_replay_mismatch",
        "rlvr_high_truncation",
        "rlvr_repetition_collapse",
    } <= set(unhealthy["alerts"])


def test_parity_preserve_precision_varlen_ce_divergence_and_merge():
    cfg = LMConfig(
        vocab_size=16,
        seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        mixer="gdn",
        family="linear",
        chunk_size=2,
        precision_sim="nvfp4",
    )
    model = build_model(cfg)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])

    fp32_model = build_model(cfg.with_updates(precision_sim="fp32"))
    fp32_model.load_state_dict(model.state_dict())
    # With preserve_precision=False, _fp32_context disables nvfp4 simulation so logits match fp32_model.
    assert check_merge_parity(fp32_model, model, ids, preserve_precision=False)["max_abs_diff"] == pytest.approx(0.0)
    # With preserve_precision=True, nvfp4 simulation actually runs and diverges from fp32_model.
    assert check_merge_parity(fp32_model, model, ids, preserve_precision=True)["max_abs_diff"] > 1e-3
    fp32_chunk = check_chunk_vs_recurrent_parity(model, ids, preserve_precision=False)
    sim_chunk = check_chunk_vs_recurrent_parity(model, ids, preserve_precision=True)
    assert fp32_chunk["finite"] and fp32_chunk["max_abs_diff"] < 1e-4
    assert sim_chunk["finite"] and sim_chunk["state_drift_available"]

    dense_cfg = LMConfig(
        vocab_size=16,
        seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
    )
    dense_model = build_model(dense_cfg)
    packed = torch.tensor([[1, 2, 3, 4, 5]])
    cu = torch.tensor([0, 2, 5])
    cu_res = check_batch_invariance(dense_model, packed, cu_seqlens=cu)
    assert cu_res["nontrivial"] and cu_res["max_abs_diff"] < 1e-5
    varlen_res = check_varlen_batch_invariance(dense_model, [torch.tensor([1, 2]), torch.tensor([3, 4, 5])])
    assert varlen_res["invariant"] and varlen_res["num_sequences"] == 2

    ce_logits = torch.tensor([[10.0, 9.9999, -5.0], [1.0, 2.0, 3.0]])
    ce_targets = torch.tensor([0, 2])
    ce_div = check_ce_kernel_divergence(ce_logits, ce_targets)
    assert ce_div["finite"] and ce_div["valid_positions"] == 2
    assert ce_div["lowp_vs_fp64_token_max_abs_diff"] >= ce_div["fp32_vs_fp64_token_max_abs_diff"]

    # Merge parity: LoRA adapted model vs merged plain Linear model.
    base_mod = nn.Sequential(nn.Linear(8, 8))
    adapted = copy.deepcopy(base_mod)
    inject_lora(adapted, target_substrings=("0",), rank=2, alpha=4.0)
    with torch.no_grad():
        for m in adapted.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.fill_(0.1)
    merged = copy.deepcopy(adapted)
    merged[0] = merged[0].merge_to_linear()
    x = torch.randn(2, 8)
    m_parity = check_merge_parity(adapted, merged, x)
    assert m_parity["parity_ok"] and m_parity["max_abs_diff"] < 1e-5


def test_precision_generator_delayed_amax_asymmetric_layer_policy_and_stats():
    x = torch.randn(4, 32)
    a = quantize_dequantize(x, "nvfp4", stochastic_rounding=True, generator=torch.Generator().manual_seed(7))
    b = quantize_dequantize(x, "nvfp4", stochastic_rounding=True, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)

    hist = DelayedAmaxHistory(history_len=4)
    hist.record(1.0)
    spike_x = torch.tensor([[10.0] + [0.1] * 15])
    stats_delayed = compute_quant_block_stats(spike_x, "fp8_tensor", delayed_amax_history=hist)
    assert stats_delayed["quant_exceedance_frac"] > 0.0
    stats_nvfp4 = compute_quant_block_stats(torch.tensor([[100.0] + [0.05] * 15]), "nvfp4")
    assert stats_nvfp4["quant_endpoint_frac"] > 0.0
    assert stats_nvfp4["quant_underflow_to_zero_frac"] > 0.5

    inp = torch.randn(2, 16, requires_grad=True)
    y = asymmetric_qdq_ste(inp, fwd_mode="nvfp4", bwd_mode="mxfp8")
    torch.testing.assert_close(y.detach(), quantize_dequantize(inp.detach(), "nvfp4", per_token=True))
    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    expected_grad = quantize_dequantize(grad_out, "mxfp8", per_token=True)
    torch.testing.assert_close(inp.grad, expected_grad)

    cfg = LMConfig(vocab_size=16, seq_len=4, d_model=16, n_layers=4, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)
    model = build_model(cfg)
    policy = LayerIndexPrecisionPolicy(early_mode="nvfp4", late_mode="mxfp8", late_layer_start=3)
    plan = policy.plan_model(model)
    assert plan["blocks.0.ffn.w_up"] == "nvfp4"
    assert plan["blocks.3.ffn.w_up"] == "mxfp8"
    assert plan["lm_head"] == "fp32"
    with policy.apply(model):
        out = model(torch.tensor([[1, 2, 3]]))
        assert torch.isfinite(out["logits"]).all()

    # BF16 weight sticking with actual BF16 weights + FP32 updates.
    w_bf16 = torch.ones(4, dtype=torch.bfloat16)
    upd = torch.tensor([1e-5, 1e-5, 0.1, 0.0])
    stick = compute_bf16_weight_sticking({"w": w_bf16}, updates={"w": upd})
    assert stick["observable"] is True
    assert stick["nonzero_update_elements"] == 3
    assert stick["stuck_elements"] == 2
    assert stick["stuck_update_fraction"] == pytest.approx(2.0 / 3.0)


def test_rlvr_rollout_metrics_extended_and_router_replay():
    old = torch.tensor([[[-0.5, -0.6], [-0.7, -0.8]], [[-0.4, -0.9], [-0.6, -0.5]]])
    infer = old - 0.1
    behav = infer - 0.05
    sampled = torch.tensor([[[0, 1], [1, 0]], [[0, 0], [1, 1]]])
    rewards = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    valid = torch.ones_like(old)
    active = valid
    truncated = torch.zeros_like(rewards)

    dense_metrics = _rollout_metrics(
        rewards,
        rewards,
        sampled,
        old,
        infer,
        valid,
        active,
        truncated,
        k=2,
        behavior_logp=behav,
        staleness=torch.tensor([0.0, 2.0, 1.0, 1.0]),
        stale_dropped=torch.tensor([False, True, False, False]),
        infra_errors=torch.tensor([0, 0, 1, 0]),
    )
    assert dense_metrics["all_pass_group_frac"] == pytest.approx(0.5)
    assert dense_metrics["all_fail_group_frac"] == pytest.approx(0.5)
    assert dense_metrics["importance_ess_ratio"] > 0.0
    assert dense_metrics["rollout_train_kl"] == pytest.approx(-0.1)
    assert dense_metrics["rollout_train_kl_k3"] > 0.0
    assert dense_metrics["max_prob_diff"] > 0.0
    assert dense_metrics["ppl_ratio"] == pytest.approx(math.exp(-0.1))
    assert "c_ratio_p95" in dense_metrics["separated_is"]
    assert dense_metrics["avg_staleness"] == pytest.approx(1.0)
    assert dense_metrics["max_staleness"] == pytest.approx(2.0)
    assert dense_metrics["stale_drop_rate"] == pytest.approx(0.25)
    assert dense_metrics["infra_error_rate"] == pytest.approx(0.25)
    assert dense_metrics["router_replay_applicable"] is False
    assert dense_metrics["router_replay_agreement"] == 0.0

    # Verify entropy_drift == -Cov(logp, A)
    from tinyarch_lab.rl.algorithms import group_advantages

    adv = group_advantages(rewards, mask=active.bool().any(-1))
    expected_drift = float(-compute_token_entropy_covariance(adv, old, valid.bool()).sum() / valid.sum())
    assert dense_metrics["entropy_drift"] == pytest.approx(expected_drift)

    # MoE live router replay agreement
    r_routes = {"layer0": [torch.tensor([[[0, 1], [1, 2]], [[2, 3], [0, 3]]])]}
    t_routes = {"layer0": [torch.tensor([[[0, 1], [1, 3]], [[2, 3], [0, 3]]])]}
    rr = compute_router_replay_agreement(r_routes, t_routes)
    assert rr["router_replay_applicable"] is True
    assert rr["router_replay_agreement"] == pytest.approx(0.75)

    moe_metrics = _rollout_metrics(
        rewards,
        rewards,
        sampled,
        old,
        infer,
        valid,
        active,
        truncated,
        k=2,
        rollout_routes=r_routes,
        train_routes=t_routes,
    )
    assert moe_metrics["router_replay_applicable"] is True
    assert moe_metrics["router_replay_agreement"] == pytest.approx(0.75)


def test_posttrain_stable_cancellation_preflight_and_annealed_loss():
    base = torch.full((2, 4, 8), 50.0)
    teacher = base.clone().requires_grad_(True)
    student_eq = base.clone().requires_grad_(True)
    mask = torch.ones(2, 4)

    loss_eq = opd_loss(student_eq, teacher, mask, stable_cancellation=True)
    loss_eq.backward()
    assert torch.equal(student_eq.grad, torch.zeros_like(student_eq))
    assert teacher.grad is None

    # Tiny perturbation should still produce non-zero, accurate gradients under stable_cancellation.
    student_eps = (base + 1e-6 * torch.randn_like(base)).detach().requires_grad_(True)
    loss_eps = context_distillation_loss(student_eps, teacher, mask, stable_cancellation=True)
    loss_eps.backward()
    assert student_eps.grad.abs().max() > 0.0

    # topk_sparse_kd_loss & scheduled_kl_distill_loss wire stable_cancellation cleanly.
    s = torch.randn(2, 3, 12, requires_grad=True)
    t = torch.randn(2, 3, 12)
    m = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    skd = topk_sparse_kd_loss(s, t, m, k=4, stable_cancellation=True)
    skd_ref = topk_sparse_kd_loss(s.detach(), t, m, k=4, stable_cancellation=False)
    torch.testing.assert_close(skd.detach(), skd_ref)
    skd.backward()
    assert torch.isfinite(s.grad).all() and s.grad[m == 0].eq(0).all()

    # Preflight check on aligned vs disjoint logits.
    aligned = check_opd_overlap_preflight(t, t, top_k=4)
    assert aligned["passed"] is True and aligned["topk_overlap"] == pytest.approx(1.0)
    disjoint_s = torch.tensor([[10.0, 10.0, 10.0, 10.0, -10.0, -10.0, -10.0, -10.0]])
    disjoint_t = torch.tensor([[-10.0, -10.0, -10.0, -10.0, 10.0, 10.0, 10.0, 10.0]])
    disjoint = check_opd_overlap_preflight(disjoint_s, disjoint_t, top_k=4)
    assert disjoint["passed"] is False and disjoint["topk_overlap"] == pytest.approx(0.0)

    # Annealed FKL -> IKL OPD loss.
    s2 = torch.randn(2, 3, 6, requires_grad=True)
    t2 = torch.randn(2, 3, 6)
    torch.testing.assert_close(
        annealed_fkl_ikl_opd_loss(s2, t2, 0.0),
        scheduled_kl_distill_loss(s2, t2, torch.ones(2, 3), lam=0.0),
    )
    torch.testing.assert_close(
        annealed_fkl_ikl_opd_loss(s2, t2, 1.0),
        opd_loss(s2, t2, torch.ones(2, 3)),
    )


def test_collect_step_retains_extended_monitors_core_scalars_and_bool_cancellation_risk():
    from tinyarch_lab.diagnostics import evaluate_health

    cfg = get_preset(
        "dense_gqa", d_model=16, head_dim=8, n_heads=2, n_kv_heads=2, n_layers=1, d_ff=32, vocab_size=8, seq_len=4
    )
    model = build_model(cfg)
    monitor = InternalHealthMonitor()
    monitor.snapshot_weights(model)

    logits = torch.tensor([[[100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0]]])
    targets = torch.tensor([[0]])
    outputs = {
        "logits": logits,
        "effective_beta_k_sq_max": [0.5, 1.98],
        "beta_near_limit_frac": [0.0, 0.2],
        "kda_preclamp_min_log_decay": [-1.0, -9.5],
        "kda_safe_gate_overflow_risk": True,
        "mola_loop_entropy": [0.4, 0.6],
        "mola_recency_mass": [0.7, 0.9],
        "loopres_window_entropy": [0.3, 0.5],
        "alf_depth_entropy": [0.2, 0.4],
        "final_loop_branch_entropy": [0.1, 0.3],
        "final_loop_max_branch_weight": [0.6, 0.85],
        "extended_monitors": {
            "norm_gamma_absmax": 999.0,  # should NOT overwrite collect_step's richer value
            "moe_margin_p01": 0.123,
            "routing_entropy_by_step": {"0": 0.5, "1": 0.4},
            "stage_hidden_rms": {"core": 1.2},
        },
    }
    report = monitor.collect_step(model, outputs, step=1, targets=targets)
    assert report["effective_beta_k_sq_max"] == pytest.approx(1.98)
    assert report["beta_near_limit_frac"] == pytest.approx(0.1)
    assert report["kda_preclamp_min_log_decay"] == pytest.approx(-9.5)
    assert report["kda_safe_gate_overflow_risk"] is True
    assert report["mola_loop_entropy"] == pytest.approx(0.5)
    assert report["mola_recency_mass"] == pytest.approx(0.8)
    assert report["loopres_window_entropy"] == pytest.approx(0.4)
    assert report["alf_depth_entropy"] == pytest.approx(0.3)
    assert report["final_loop_branch_entropy"] == pytest.approx(0.2)
    assert report["final_loop_max_branch_weight"] == pytest.approx(0.85)
    assert report["norm_gamma_absmax"] < 10.0  # preserved collect_step's computed value
    assert report["moe_margin_p01"] == pytest.approx(0.123)
    assert report["routing_entropy_by_step"] == {"0": 0.5, "1": 0.4}
    assert report["stage_hidden_rms"] == {"core": 1.2}
    assert report["softmax_cancellation_risk"] is True

    alerts = evaluate_health([{"step": 1, "telemetry": report}])
    codes = {a["code"] for a in alerts}
    assert {"softmax_cancellation_risk", "kda_safe_gate_overflow_risk", "effective_delta_beta_k_sq_overflow"} <= codes
