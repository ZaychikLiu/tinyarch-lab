"""Optimizer mathematics, precision simulation, and train/inference diagnostics."""

import math

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.optim.optimizers import (
    CautiousAdamW,
    HybridOptimizer,
    HyperballOptimizer,
    Muon,
    apply_qk_clip,
    build_optimizer,
    newton_schulz_5,
)
from tinyarch_lab.optim.parity import compute_logit_parity, run_parity_suite
from tinyarch_lab.optim.precision import (
    fast_hadamard_transform,
    measure_precision_distortion,
    quantize_dequantize,
    stochastic_round,
)
from tinyarch_lab.optim.telemetry import InternalHealthMonitor, compute_effective_rank


def tiny(**updates):
    return LMConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        engram_table_size=31,
        engram_dim=8,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
    ).with_updates(**updates)


@pytest.mark.parametrize("mode", ["quintic", "polar_express"])
def test_newton_schulz_approximate_polar(mode):
    # Five-step polynomials deliberately approximate the polar factor: quintic
    # oscillates around unit singular values, so it is not an exact QR solver.
    torch.manual_seed(21)
    orthogonal = torch.linalg.qr(torch.randn(8, 4)).Q.T
    source = orthogonal / orthogonal.norm()
    result = newton_schulz_5(source, mode=mode)
    gram = result @ result.T
    assert result.dtype == torch.float32 and torch.isfinite(result).all()
    assert (gram - torch.eye(4)).abs().max() < 0.4
    assert (gram - torch.eye(4)).norm() < (source @ source.T - torch.eye(4)).norm()
    torch.testing.assert_close(newton_schulz_5(source.T, mode=mode), result.T, atol=2e-5, rtol=2e-5)
    if mode == "polar_express":
        refined = newton_schulz_5(source, steps=8, mode=mode)
        torch.testing.assert_close(refined @ refined.T, torch.eye(4), atol=1e-5, rtol=1e-5)


def test_muon_moonlight_and_spectral_mup_scaling():
    gradient = torch.arange(1.0, 33.0).reshape(8, 4)
    updates = {}
    for mode in ("moonlight", "spectral_mup"):
        p = torch.nn.Parameter(torch.zeros_like(gradient))
        p.grad = gradient.clone()
        Muon([p], lr=0.01, momentum=0, weight_decay=0, scale_mode=mode).step()
        updates[mode] = p.detach()
    ratio = (0.2 * math.sqrt(8)) / math.sqrt(8 / 4)
    torch.testing.assert_close(updates["moonlight"], updates["spectral_mup"] * ratio)


def test_qk_clip_scales_both_projections_once():
    model = ModularLM(tiny())
    mixer = model.blocks[0].mixer
    q, k = mixer.q_proj.weight, mixer.k_proj.weight
    before_q, before_k = q.detach().clone(), k.detach().clone()
    assert apply_qk_clip(model, {0: 400}, tau=100) == 1
    torch.testing.assert_close(q, before_q * 0.5)
    torch.testing.assert_close(k, before_k * 0.5)
    assert apply_qk_clip(model, {0: 99}, tau=100) == 0
    with pytest.raises(ValueError):
        apply_qk_clip(model, {0: float("nan")})


def test_qk_clip_ordinary_tensor_step_keeps_scaling_on_device(monkeypatch):
    model = ModularLM(tiny(n_layers=2))
    mixers = [block.mixer for block in model.blocks]
    before = [(m.q_proj.weight.detach().clone(), m.k_proj.weight.detach().clone()) for m in mixers]
    peaks = {0: torch.tensor(400.0), 1: torch.tensor(99.0)}

    def host_sync(*args, **kwargs):
        pytest.fail("ordinary QK clipping materialized a device scalar on the host")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", host_sync)
        patch.setattr(torch.Tensor, "item", host_sync)
        assert apply_qk_clip(model, peaks, tau=100) is None
        assert apply_qk_clip(model, {0: torch.tensor(float("nan"))}, return_stats=False) is None

    for mixer, (q, k), factor in zip(mixers, before, (0.5, 1.0)):
        torch.testing.assert_close(mixer.q_proj.weight, q * factor)
        torch.testing.assert_close(mixer.k_proj.weight, k * factor)
    assert apply_qk_clip(model, peaks, tau=100, return_stats=True) == 1
    with pytest.raises(ValueError, match="Nonfinite attention logits"):
        apply_qk_clip(model, {0: torch.tensor(float("inf"))}, return_stats=True)


def test_qk_clip_distributed_host_peak_uses_the_device_reduction(monkeypatch):
    model = ModularLM(tiny(n_layers=2))
    q = model.blocks[1].mixer.q_proj.weight
    before = q.detach().clone()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def reduce(peaks, op):
        assert op == torch.distributed.ReduceOp.MAX
        # A different rank observed a large value in a layer missing locally.
        peaks[1] = 400.0

    def host_sync(*args, **kwargs):
        pytest.fail("distributed QK clipping materialized the device reduction")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", host_sync)
        patch.setattr(torch.Tensor, "item", host_sync)
        assert apply_qk_clip(model, {0: 50.0}, tau=100) is None
    torch.testing.assert_close(q, before * 0.5)


def test_hybrid_optimizer_exact_role_routing():
    model = ModularLM(tiny(ffn="moe", memory_aug="engram"))
    optimizer = build_optimizer(model, weight_decay=0.2)
    assert isinstance(optimizer, HybridOptimizer)
    owners = {}
    for opt in optimizer.optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                assert id(p) not in owners
                owners[id(p)] = (opt, group)
    assert set(owners) == {id(p) for p in model.parameters()}
    for role, params in model.parameter_groups_by_role().items():
        for p in params:
            opt, group = owners[id(p)]
            assert isinstance(opt, Muon if role == "matrix_muon" else torch.optim.AdamW)
            if role == "memory_no_wd":
                assert group["weight_decay"] == 0
    ids = torch.tensor([[1, 2, 3]])
    model(ids, targets=ids)["loss"].backward()
    optimizer.step()
    optimizer.load_state_dict(optimizer.state_dict())
    optimizer.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_cautious_adamw_masks_momentum_opposed_to_gradient():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = CautiousAdamW([p], lr=0.1, betas=(0.9, 0.9), weight_decay=0)
    p.grad = torch.tensor([1.0, 1.0])
    opt.step()
    before = p.detach().clone()
    p.grad = torch.tensor([-0.01, 1.0])
    opt.step()
    assert p[0] == before[0]  # Old positive momentum opposes the new gradient.
    assert p[1] < before[1]
    assert opt.state[p]["exp_avg"].dtype == torch.float32


def test_hyperball_preserves_frobenius_norm():
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(4, 8))
    radius = p.detach().norm()
    opt = HyperballOptimizer([p], lr=0.3)
    before = p.detach().clone()
    for _ in range(4):
        p.grad = torch.randn_like(p)
        opt.step()
        torch.testing.assert_close(p.norm(), radius, atol=1e-6, rtol=1e-6)
    assert not torch.equal(p, before)
    with pytest.raises(ValueError):
        HyperballOptimizer([p], weight_decay=0.1)


MODES = ["fp32", "bf16", "fp16", "fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("stochastic", [False, True])
def test_precision_formats_shape_finiteness_and_distortion(mode, stochastic):
    x = torch.linspace(-2, 2, 74).reshape(2, 37)
    torch.manual_seed(7)
    result = quantize_dequantize(x, mode, stochastic_rounding=stochastic)
    assert result.shape == x.shape and result.dtype == x.dtype
    assert torch.isfinite(result).all()
    assert (result - x).square().mean() < 0.2
    torch.testing.assert_close(quantize_dequantize(torch.zeros_like(x), mode), torch.zeros_like(x))
    if mode == "fp32":
        torch.testing.assert_close(result, x, atol=0, rtol=0)
    elif mode in ("bf16", "fp16"):
        dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        if not stochastic:
            torch.testing.assert_close(result, x.to(dtype).float(), atol=0, rtol=0)
        else:
            torch.testing.assert_close(result, result.to(dtype).float(), atol=0, rtol=0)
            assert not torch.equal(result, x)
    else:
        assert not torch.equal(result, x)


def test_stochastic_rounding_is_seeded_unbiased_and_on_lattice():
    x = torch.full((20000,), 0.3)
    a = stochastic_round(x, torch.tensor(1.0), generator=torch.Generator().manual_seed(32))
    b = stochastic_round(x, torch.tensor(1.0), generator=torch.Generator().manual_seed(32))
    assert torch.equal(a, b)
    assert ((a == 0) | (a == 1)).all()
    assert abs(a.mean().item() - 0.3) < 0.015
    with pytest.raises(ValueError):
        stochastic_round(x, torch.tensor(0.0))


def test_hadamard_preserves_norm_with_padding():
    x = torch.arange(21.0).reshape(3, 7)
    y = fast_hadamard_transform(x)
    assert y.shape == (3, 8)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))


def test_precision_distortion_preserves_weights_training_and_hooks():
    model = ModularLM(tiny())
    model.train()
    saved = {name: p.detach().clone() for name, p in model.named_parameters()}
    results = measure_precision_distortion(model, torch.tensor([[1, 2, 3]]), modes=MODES)
    assert set(results) == set(MODES)
    assert results["fp32"]["mse"] == 0
    assert results["bf16"]["mse"] > 0
    for metrics in results.values():
        assert all(math.isfinite(v) for v in metrics.values())
        assert 0 <= metrics["top1_flip_rate"] <= 1
    assert all(m.training and not m._forward_hooks for m in model.modules())
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, saved[name], atol=0, rtol=0)


def test_margin_bucketed_flip_rates():
    reference = torch.tensor([[0.05, 0.0], [0.25, 0.0], [1.0, 0.0], [3.0, 0.0]])
    candidate = reference.clone()
    candidate[[0, 2]] = candidate[[0, 2]].flip(-1)
    report = compute_logit_parity(reference, candidate)
    assert report["top1_flip_rate"] == 0.5
    assert report["margin_bucketed_top1_flip_rate"] == {"<0.1": 1.0, "0.1-0.5": 0.0, "0.5-2.0": 1.0, ">2.0": 0.0}
    assert all(bucket["count"] == 1 for bucket in report["margin_buckets"].values())


def test_parity_suite_batch_and_recurrent_state():
    model = ModularLM(tiny(mixer="gdn", family="linear", chunk_size=2))
    report = run_parity_suite(model, torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]))
    assert report["batch_invariance"]["nontrivial"]
    for key in ("batch_invariance", "chunk_vs_recurrent"):
        assert report[key]["finite"]
        assert report[key]["max_abs_diff"] < 1e-4
        assert "margin_buckets" in report[key]
    assert report["chunk_vs_recurrent"]["state_drift_available"]
    assert report["chunk_vs_recurrent"]["relative_final_state_drift"] < 1e-4
    assert model.training


def test_internal_health_measures_real_update_and_alerts():
    model = ModularLM(tiny(ffn="moe"))
    monitor = InternalHealthMonitor()
    monitor.snapshot_weights(model)
    ids = torch.tensor([[1, 2, 3]])
    output = model(ids, targets=ids, collect_telemetry=True)
    output["loss"].backward()
    before = [p.detach().clone() for p in model.parameters()]
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    expected = math.sqrt(
        sum(float((p.detach() - old).square().sum()) for p, old in zip(model.parameters(), before))
        / sum(float(old.square().sum()) for old in before)
    )
    output.update(
        nll=torch.tensor([1.0, 2.0, 100.0]), max_attn_logit=torch.tensor(101.0), attn_entropy=torch.tensor(0.0)
    )
    # Override every entropy observation to exercise the collapse diagnostic.
    for layer in output["telemetry"].values():
        layer["attn_entropy"] = torch.tensor(0.0)
    report = monitor.collect_step(model, output, step=3, compute_svd=True)
    assert report["step"] == 3 and report["grad_norm"] > 0
    assert report["update_to_weight_rms"] == pytest.approx(expected)
    assert report["effective_rank"] > 0 and report["moe_max_vio"] is not None
    assert report["nll_p99"] == pytest.approx(torch.quantile(output["nll"], 0.99).item())
    assert {"attention_logit_explosion", "attention_entropy_collapse", "loss_tail_spike"} <= set(report["alerts"])
    assert compute_effective_rank(torch.eye(4)) == pytest.approx(4.0)
    assert compute_effective_rank(torch.ones(4, 4)) == pytest.approx(1.0, abs=1e-5)
