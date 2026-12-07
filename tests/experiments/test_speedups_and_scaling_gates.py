"""Small CPU mechanism oracles; analytical costs are not measured speedups."""

import copy
import json
import os

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.protocol.compute import audit_model_cost


def tiny(**kw):
    return LMConfig(
        vocab_size=16, seq_len=6, d_model=8, n_heads=2, n_kv_heads=2, head_dim=4, n_layers=2, d_ff=12
    ).with_updates(**kw)


@pytest.fixture(autouse=True)
def cpu_rng():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        yield
    torch.set_num_threads(threads)


def test_deepcopy_and_upcycle_own_parameters():
    from tinyarch_lab.posttrain import upcycle_layers

    model = build_model(tiny())
    clone = copy.deepcopy(model)
    ids = torch.arange(6)[None]
    torch.testing.assert_close(model(ids)["logits"], clone(ids)["logits"])
    deeper = upcycle_layers(model, 2)
    assert deeper.config.n_layers == len(deeper.blocks) == 4
    for i, block in enumerate(deeper.blocks):
        for original, copied in zip(model.blocks[i // 2].parameters(), block.parameters()):
            torch.testing.assert_close(original, copied)
            assert original.data_ptr() != copied.data_ptr()
    assert next(deeper.blocks[0].parameters()).data_ptr() != next(deeper.blocks[1].parameters()).data_ptr()
    deeper(ids, targets=ids)["loss"].backward()
    assert model.token_embedding.weight.grad is None


@pytest.mark.parametrize("repeats,backprop", [(1, 2), (2, 2), (4, 2)])
def test_huginn_embedding_gradients_at_first_tracked_step(repeats, backprop):
    model = build_model(
        tiny(
            loop_mode="huginn",
            loop_repeats=repeats,
            huginn_backprop_loops=backprop,
            huginn_mean=4,
            huginn_sigma=0,
            memory_aug="engram",
        )
    )
    ids = torch.arange(6)[None]
    model(ids, targets=ids)["loss"].backward()
    memory_grads = [p.grad for p in model.memory.parameters()]
    if repeats <= backprop:
        assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in memory_grads)
    else:
        # The later TBPTT boundary intentionally detaches pre-loop memory.
        assert all(g is None or not g.any() for g in memory_grads)
    grad = model.token_embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["recurrent", "chunkwise"])
def test_stable_gdn2_extreme_decay_has_finite_backward(mode):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    mixer = LinearAttentionMixer(tiny(), 0, "stable_gdn2")
    with torch.no_grad():
        mixer.decay_proj.weight.zero_()
        mixer.decay_proj.bias.fill_(-110)
    x = torch.randn(2, 6, 8, requires_grad=True)
    output = mixer(x, exec_mode=mode)[0]
    output.square().sum().backward()
    assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    for p in mixer.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_ddl_gate_can_reflect_instead_of_only_project():
    from tinyarch_lab.models.macro.residual import ResidualUpdate

    layer = ResidualUpdate(tiny(residual="ddl"))
    with torch.no_grad():
        layer.key_proj.weight.copy_(torch.eye(8))
        layer.beta_proj.weight.zero_()
        layer.beta_proj.bias.fill_(2)
    x = torch.zeros(1, 1, 8)
    x[..., 0] = 1
    actual = layer(x, torch.zeros_like(x))
    beta = 2 * torch.sigmoid(torch.tensor(2.0))
    assert beta > 1
    torch.testing.assert_close(actual, (1 - beta) * x)


@pytest.mark.parametrize("kind", ["elu_linear", "elu_norm", "elu_qknorm"])
@pytest.mark.parametrize("length", [0, 6])
def test_vector_elu_matches_explicit_recurrence(kind, length):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    layer = LinearAttentionMixer(tiny(use_short_conv=False), 0, kind)
    x = torch.randn(2, length, 8)
    prepared = (
        layer._prepare(x)
        if length
        else (torch.empty(2, 2, 0, 4),) * 3 + (torch.empty(2, 2, 0, 1),) * 2 + (torch.empty(2, 2, 0, 4),)
    )
    q, k, v, log_a, beta, j = prepared
    actual, final = layer._special(x, "recurrent", *prepared)
    state = torch.zeros(2, 2, 4, 4)
    key_sum = torch.zeros(2, 2, 4)
    outputs = []
    for t in range(length):
        state = state + k[:, :, t, :, None] * v[:, :, t, None, :]
        key_sum = key_sum + k[:, :, t]
        y = (q[:, :, t, None, :] @ state).squeeze(-2)
        if kind == "elu_linear":
            y = y / ((q[:, :, t] * key_sum).sum(-1, keepdim=True) + layer.config.norm_eps)
        outputs.append(y)
    expected = torch.stack(outputs, 2) if outputs else torch.empty(2, 2, 0, 4)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final, state)


@pytest.mark.parametrize("name", ["ParamFreeRMSNorm", "SeedNorm", "AVNorm", "Derf"])
def test_norm_fake_backward_and_token_independence(name):
    from tinyarch_lab.models import norms

    cls = getattr(norms, name)
    layer = cls(8)
    x = torch.randn(2, 6, 8, requires_grad=True)
    y = layer(x)
    changed = x.detach().clone()
    changed[:, 3:] += 10
    torch.testing.assert_close(y[:, :3], layer(changed)[:, :3])
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    with FakeTensorMode():
        fake = cls(8)(torch.randn(2, 6, 8, requires_grad=True))
        fake.sum().backward()
        assert fake.shape == y.shape


@pytest.mark.parametrize(
    "updates",
    [
        {"mixer": "hymba"},
        {"mixer": "tpa"},
        {"residual": "denseformer"},
        {"residual": "laurel"},
        {"mixer": "mamba2"},
        {"ffn": "moe", "moe_balance": "relu_routing"},
        {"ffn": "moe", "moe_shared_gate": True, "moe_num_shared": 1},
        {"use_hnet_chunk": True, "n_layers": 3},
        {"ffn": "moe", "moe_n_groups": 2, "moe_topk_groups": 1},
    ],
)
def test_frontier_causality_gradients_and_complete_costs(updates):
    config = tiny(**updates)
    model = build_model(config).eval()
    ids = torch.arange(6)[None]
    changed = ids.clone()
    changed[:, 3:] = 12
    torch.testing.assert_close(model(ids)["logits"][:, :3], model(changed)["logits"][:, :3], atol=1e-5, rtol=0)
    model(ids, targets=ids)["loss"].backward()
    assert model.token_embedding.weight.grad.abs().sum() > 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    report = audit_model_cost(config)
    assert report["unknown_ops"] == {}
    assert report["zero_real_weight_allocation"]


def test_log_linear_scales_excluded_from_matrix_updates():
    model = build_model(tiny(mixer="log_linear"))
    groups = model.parameter_groups_by_role()
    protected = {id(p) for p in groups["gate_1d"]}
    for block in model.blocks:
        assert id(block.mixer.scale_logits) in protected
        assert all(block.mixer.scale_logits is not p for p in groups["matrix_muon"])


def test_muonr_step_counter_and_spectrum():
    from tinyarch_lab.optim.optimizers import MuonR

    p = torch.nn.Parameter(torch.randn(5, 3))
    singular = torch.linalg.svdvals(p.detach())
    opt = MuonR([p], lr=0.01)
    for step in range(1, 4):
        p.grad = torch.randn_like(p)
        opt.step()
        assert opt.state[p]["step"] == step
        torch.testing.assert_close(torch.linalg.svdvals(p.detach()), singular, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", SUPPORTED_OPTIMIZERS)
def test_all_optimizer_steps_match_audited_catalog(name):
    config = tiny()
    model = build_model(config)
    from tinyarch_lab.scaling.mup import apply_mup_scaling

    model, opt = apply_mup_scaling(model, base_width=8, optimizer_name=name)
    assert model.lm_head.weight is not model.token_embedding.weight
    ids = torch.arange(6)[None]
    before = model.token_embedding.weight.detach().clone()
    model(ids, targets=ids)["loss"].backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, model.token_embedding.weight)
    assert audit_model_cost(config)["optimizer_flops_by_name"][name] > 0


@pytest.mark.parametrize(
    "algorithm",
    [
        "grpo",
        "dapo",
        "reinforce_pp",
        "rloo",
        "maxrl",
        "gspo",
        "cispo",
        "sapo",
        "reinforce_zero",
        "vimco",
        "dr_grpo",
        "gmpo",
    ],
)
def test_rlvr_algorithms_restore_rng_and_honest_tis(algorithm):
    from tinyarch_lab.rl.trainer import run_rlvr_demo

    rng = torch.get_rng_state().clone()
    first = run_rlvr_demo(algorithm, steps=2, completion_tokens=2, use_tis=True)
    second = run_rlvr_demo(algorithm, steps=2, completion_tokens=2, use_tis=True)
    assert first == second
    assert torch.equal(torch.get_rng_state(), rng)
    assert first["use_tis"] == (algorithm not in ("reinforce_zero", "vimco"))
    assert all(torch.isfinite(torch.tensor(v)).all() for v in first["curves"].values())


def test_staircase_diffusion_loss_and_gradient_parity():
    from tinyarch_lab.dlm.diffusion import BlockDiffusionLM

    model = BlockDiffusionLM(tiny(), block_size=2)
    clone = copy.deepcopy(model)
    clean = torch.arange(1, 7)[None]
    a = model.loss(clean, t=0.7, generator=torch.Generator().manual_seed(5))
    b = clone.loss(clean, t=0.7, generator=torch.Generator().manual_seed(5), single_pass_staircase=True)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    a.backward()
    b.backward()
    for p, q in zip(model.parameters(), clone.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-5)
    assert all(block.mixer.staircase_length is None for block in clone.model.blocks)


@pytest.mark.parametrize("mode", ["prefix", "dual"])
def test_dual_cache_matches_same_kv_attention(mode):
    from tinyarch_lab.dlm.diffusion import FastDLLMDualCache

    k, v = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    q, active_k, active_v = (torch.randn(1, 2, 2, 4) for _ in range(3))
    cache = FastDLLMDualCache(mode).refresh(k, v)
    actual = cache.cached_step(q, active_k, active_v, start=2)
    k[:, :, 2:4] = active_k
    v[:, :, 2:4] = active_v
    stop = 4 if mode == "prefix" else 6
    expected = (q @ k[:, :, :stop].transpose(-1, -2) / 2).softmax(-1) @ v[:, :, :stop]
    torch.testing.assert_close(actual, expected)
    cache.clear()
    with pytest.raises(ValueError, match="refresh"):
        cache.cached_step(q, active_k, active_v, start=2)


def test_hardware_and_eagle3_analytical_contract():
    from tinyarch_lab.systems.hardware import HARDWARE_CATALOG
    from tinyarch_lab.systems.serving import simulate_speculative_decoding

    assert len(HARDWARE_CATALOG) >= 16
    for name in ("b200_sxm", "gb200_nvl72", "gb300_nvl144"):
        assert HARDWARE_CATALOG[name].l2_cache_mb == 126
    result = simulate_speculative_decoding(0.5, 3, 2, mode="eagle3", draft_tree_width=4)
    assert result["acceptance_rate"] == pytest.approx(1 - 0.5**4)
    assert result["proposed_tokens"] == 12
    assert result["tau"] == pytest.approx(sum((1 - 0.5**4) ** i for i in range(4)))
    assert "no measured calibration" in result["assumptions"]


def test_cost_cache_copies_clear_and_plugin_mtime(tmp_path, monkeypatch):
    import tinyarch_lab.protocol.compute as compute

    root = tmp_path / "plugins"
    root.mkdir()
    impl = root / "marker.py"
    impl.write_text("# fixture\n")
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(root))
    compute.clear_cost_audit_cache()
    original = compute._trace_model_cost
    calls = []

    def traced(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(compute, "_trace_model_cost", traced)
    first = compute.audit_model_cost(tiny())
    second = compute.audit_model_cost(tiny())
    assert len(calls) == 1 and first is not second

    # Timing is invocation metadata; the complete deterministic proof is byte-identical.
    def proof_bytes(report):
        return json.dumps(
            {k: v for k, v in report.items() if k != "elapsed_seconds"},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()

    assert proof_bytes(first) == proof_bytes(second)
    assert first["unknown_ops"] is not second["unknown_ops"]
    first["unknown_ops"]["bad"] = 1
    assert compute.audit_model_cost(tiny())["unknown_ops"] == {}
    stat = impl.stat()
    os.utime(impl, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
    compute.audit_model_cost(tiny())
    assert len(calls) == 2
    compute.clear_cost_audit_cache()
    compute.audit_model_cost(tiny())
    assert len(calls) == 3


def test_secant_calibration_matches_exhaustive_width_grid():
    from tinyarch_lab.protocol.calibrate import calibrate_to_anchor

    config = tiny()
    costs = {width: audit_model_cost(config.with_updates(d_ff=width))["flops_per_token"] for width in range(4, 25, 2)}
    target = (costs[14] + costs[16]) * 0.5
    calibrated, report = calibrate_to_anchor(config, target, step=2, min_mult=0.5, max_mult=3)
    best = min(abs(cost / target - 1) for cost in costs.values())
    assert abs(costs[calibrated.d_ff] / target - 1) == pytest.approx(best)


@pytest.mark.parametrize("pe", ["drope", "grape"])
def test_sparse_position_encoding_and_drope_step(pe):
    from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer

    cfg = tiny(pe=pe, drope_drop_step=2)
    layer = SparseAttentionMixer(cfg, 0, "qsa", pe)
    x = torch.randn(1, 6, 8, requires_grad=True)
    before = layer(x)[0]
    layer.set_step(2)
    after = layer(x)[0]
    if pe == "drope":
        assert not torch.allclose(before, after)
    after.square().sum().backward()
    assert torch.isfinite(x.grad).all()


def test_inkling_table_role_survives_copy():
    from tinyarch_lab.models.plugins import build_plugin_model

    model = build_plugin_model("inkling_rel", tiny())
    for candidate in (model, copy.deepcopy(model)):
        groups = candidate.parameter_groups_by_role()
        for block in candidate.blocks:
            table = block.mixer.inkling.table
            assert any(table is p for p in groups["embedding"])
            assert all(table is not p for p in groups["matrix_muon"])


@pytest.mark.parametrize("balance", ["aux_loss", "mqb"])
def test_router_replay_keeps_sparse_routes_and_restores_forward(balance):
    from tinyarch_lab.rl.trainer import RouterReplayBuffer

    model = build_model(tiny(ffn="moe", moe_balance=balance, moe_num_experts=4, moe_top_k=1))
    ids = torch.arange(6)[None]
    buffer = RouterReplayBuffer()
    with buffer.capture(model):
        model(ids)
    assert buffer.routes
    for routes in buffer.routes.values():
        for route in routes:
            assert route.dtype == torch.long and route.shape[-1] == 1
            assert (route >= 0).all() and (route < 4).all()
    with buffer.apply(model):
        model(ids, targets=ids)["loss"].backward()
    assert all("forward" not in module.__dict__ for module in model.modules() if module.__class__.__name__ == "MoEFFN")
    with pytest.raises(RuntimeError, match="fixture"):
        with buffer.capture(model):
            raise RuntimeError("fixture")
    assert all("forward" not in module.__dict__ for module in model.modules() if module.__class__.__name__ == "MoEFFN")


def test_dr_grpo_fixed_denominator_and_gmpo_gradient():
    from tinyarch_lab.rl.algorithms import dr_grpo_loss, gmpo_loss

    cur = torch.tensor([[[0.1, 0.2], [-0.1, 0.3]]], requires_grad=True)
    old = torch.zeros_like(cur)
    rewards = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[[1.0, 1.0], [1.0, 0.0]]])
    loss = dr_grpo_loss(cur, old, old, rewards, mask)
    advantage = rewards - rewards.mean(-1, keepdim=True)
    # All selected ratios lie within the clipping interval except positive .2.
    ratio = cur.exp()
    oracle = (
        -torch.minimum(ratio * advantage[..., None], ratio.clamp(0.8, 1.2) * advantage[..., None]).mul(mask).sum() / 4
    )
    torch.testing.assert_close(loss, oracle)
    geometric = gmpo_loss(cur, old, old, rewards, mask)
    geometric.backward()
    assert torch.isfinite(cur.grad).all() and cur.grad[0, 1, 1] == 0


def test_afd_transfer_and_ep_accounting():
    from tinyarch_lab.systems.parallelism import plan_3d_parallelism
    from tinyarch_lab.systems.serving import simulate_pd_disaggregation

    result = simulate_pd_disaggregation(16, 4, 0.5, 2, mode="afd")
    assert result["total_afd_activation_transfer_bytes"] == sum(
        r["afd_activation_transfer_bytes"] for r in result["turns"]
    )
    for row in result["turns"]:
        assert row["afd_activation_transfer_ms"] == pytest.approx(row["afd_activation_transfer_bytes"] / 400e9 * 1000)
    args = dict(
        params_total_b=8,
        params_active_b=2,
        n_layers=4,
        d_model=128,
        n_heads=8,
        n_kv_heads=2,
        seq_len=32,
        global_batch_tokens=256,
        n_gpus=8,
    )
    ep = plan_3d_parallelism(**args, ep=2)
    assert ep["dp"] == 4 and ep["ep_alltoall_ms"] > 0
    assert ep["local_step_tokens"] == 32


def test_ademamix_first_step_uses_uncorrected_slow_ema():
    from tinyarch_lab.optim.optimizers import AdEMAMix

    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    p.grad = torch.tensor([2.0, -4.0])
    opt = AdEMAMix([p], lr=0.1, betas=(0.9, 0.99, 0.8), alpha=3, T_alpha=2, weight_decay=0, eps=1e-8)
    expected = p.detach().clone() - 0.1 * (p.grad + 1.5 * 0.2 * p.grad) / (p.grad.abs() + 1e-8)
    opt.step()
    torch.testing.assert_close(p, expected)
    assert opt.state[p]["step"] == 1
    torch.testing.assert_close(opt.state[p]["exp_avg_slow"], 0.2 * p.grad)


def test_cautious_muon_masks_opposing_polar_entries(monkeypatch):
    import tinyarch_lab.optim.optimizers as optimizers

    polar = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    monkeypatch.setattr(optimizers, "newton_schulz_5", lambda *a: polar.clone())
    p = torch.nn.Parameter(torch.zeros(2, 2))
    p.grad = torch.ones_like(p)
    opt = optimizers.CautiousMuon([p], lr=0.1, weight_decay=0, scale_mode="spectral_mup")
    opt.step()
    torch.testing.assert_close(p, torch.tensor([[-0.2, 0.0], [0.0, -0.2]]))


def test_muonclip_step_clips_and_checkpoint_restores_threshold():
    from tinyarch_lab.optim.optimizers import build_optimizer

    model = build_model(tiny())
    opt = build_optimizer(model, "muon_clip", lr=0)
    q = model.blocks[0].mixer.q_proj.weight
    k = model.blocks[0].mixer.k_proj.weight
    old_q, old_k = q.detach().clone(), k.detach().clone()
    opt.step(max_logits_by_layer={0: 400.0})
    torch.testing.assert_close(q, old_q * 0.5)
    torch.testing.assert_close(k, old_k * 0.5)
    checkpoint = opt.state_dict()
    opt.tau = 3
    opt.load_state_dict(checkpoint)
    assert opt.tau == 100


def test_diffusion_cplm_sampling_deterministic_and_restores_train_mode(monkeypatch):
    from tinyarch_lab.dlm.diffusion import BlockDiffusionLM, MaskedDiffusionLM

    model = MaskedDiffusionLM(tiny(use_cplm_head=True), mask_token_id=0).train()
    prompt = torch.tensor([[1, 2, 0, 0, 0, 0]])
    rng = torch.get_rng_state().clone()
    a = model.sample(input_ids=prompt, steps=3, generator=torch.Generator().manual_seed(5))
    b = model.sample(input_ids=prompt, steps=3, generator=torch.Generator().manual_seed(5))
    assert torch.equal(a, b) and model.training and torch.equal(rng, torch.get_rng_state())
    assert torch.equal(a[:, :2], prompt[:, :2]) and (a != 0).all()
    block = BlockDiffusionLM(tiny(use_cplm_head=True), block_size=2)
    with pytest.raises(ValueError, match="use_cplm_head"):
        block.loss(torch.arange(1, 7)[None], single_pass_staircase=True)

    def fail(*args, **kwargs):
        raise RuntimeError("fixture")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="fixture"):
        model.sample(input_ids=prompt)
    assert model.training


@pytest.mark.parametrize("mixer", ["gqa", "tpa", "hymba"])
def test_systems_bridge_cache_agrees_with_explicit_profile(mixer):
    from tinyarch_lab.systems.kv_cache import ArchMemoryProfile, compute_cache_bytes
    from tinyarch_lab.systems.roofline import analyze_lm_config_systems

    cfg = tiny(mixer=mixer)
    result = analyze_lm_config_systems(cfg)
    profile = ArchMemoryProfile(
        arch_name=mixer,
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        kv_lora_rank=cfg.kv_lora_rank,
        rope_head_dim=cfg.rope_head_dim,
        window_size=cfg.window_size,
        tpa_rank=cfg.tpa_rank,
        loop_repeats=1,
    )
    explicit = compute_cache_bytes(profile, cfg.seq_len)
    assert result["cache"]["total_bytes"] == explicit["total_bytes"]
    assert result["cache"]["kv_bytes"] == explicit["kv_bytes"]


@pytest.mark.parametrize("enabled,warn_only", [(False, False), (True, False), (True, True)])
def test_train_restores_deterministic_algorithm_flags(tmp_path, enabled, warn_only):
    import argparse

    from tinyarch_lab.train import add_train_arguments, train

    config = tmp_path / "config.json"
    config.write_text(json.dumps(tiny(n_layers=1).to_dict()))
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(config),
            "--site-config",
            str(site),
            "--output",
            str(tmp_path / "run"),
            "--backend",
            "cpu",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        assert train(args)["status"] == "complete"
        assert torch.are_deterministic_algorithms_enabled() == enabled
        assert torch.is_deterministic_algorithms_warn_only_enabled() == warn_only
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


@pytest.mark.parametrize(
    "curve,target",
    [
        ("quadratic", 315.0),
        ("cubic", 3200.0),
        ("flat", 105.0),
        ("plateaus", 135.0),
        ("plateaus", 140.0),
    ],
)
def test_secant_synthetic_curves_match_exhaustive_grid(monkeypatch, curve, target):
    import tinyarch_lab.protocol.calibrate as calibration

    curves = {
        "quadratic": lambda width: 100.0 + width**2,
        "cubic": lambda width: 100.0 + width**3,
        "flat": lambda width: 100.0,
        "plateaus": lambda width: 100.0 + 10 * (width // 4),
    }
    costs = {width: curves[curve](width) for width in range(4, 25, 2)}
    visited = []

    def synthetic_audit(config, **kwargs):
        visited.append(config.d_ff)
        cost = costs[config.d_ff]
        return {"unknown_ops": {}, "flops_per_token": cost, "flops_per_token_by_optimizer": {"muon_hybrid": cost}}

    monkeypatch.setattr(calibration, "audit_model_cost", synthetic_audit)
    candidate, report = calibration.calibrate_to_anchor(tiny(), target, step=2, min_mult=0.5, max_mult=3)
    errors = {width: abs(cost / target - 1) for width, cost in costs.items()}
    # Tied widths may differ, but the exact globally minimal error may not.
    assert errors[candidate.d_ff] == min(errors.values())
    assert report["rel_error"] == min(errors.values())
    assert report["evaluations"] == len(set(visited)) == len(visited)


def test_denseformer_preserves_earlier_learned_depth_mixtures():
    model = build_model(tiny(residual="denseformer", n_layers=2, dropout=0.0, attnres_separate_sublayers=True)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.token_embedding.weight.fill_(1.0)
        # First block sublayer-1 aggregator adds 1x of initial embedding (1 -> 2).
        model.blocks[0].aggregators[1].depth_weights[0].fill_(1.0)
    ids = torch.zeros((1, 4), dtype=torch.long)
    out = model._stack(model.token_embedding(ids), ids, None, None, False)
    torch.testing.assert_close(out["hidden"], torch.full_like(out["hidden"], 2.0))


def test_muon_clip_caps_post_qknorm_logits_and_rejects_param_free():
    from tinyarch_lab.optim.optimizers import build_optimizer

    model = build_model(tiny(n_layers=1, norm="rmsnorm", qk_norm=True))
    with torch.no_grad():
        model.blocks[0].mixer.q_norm.weight.fill_(20.0)
        model.blocks[0].mixer.k_norm.weight.fill_(20.0)
    opt = build_optimizer(model, name="muon_clip", lr=0.0, weight_decay=0.0, tau=50.0)
    ids = torch.arange(4)[None]
    model.train()
    model(ids, targets=ids)["loss"].backward()
    before_peak = model.blocks[0].mixer.last_telemetry["max_attn_logit"]
    assert before_peak > 50.0
    opt.step()
    model(ids, targets=ids)
    after_peak = model.blocks[0].mixer.last_telemetry["max_attn_logit"]
    assert after_peak <= 50.0 + 1e-4

    param_free_model = build_model(tiny(n_layers=1, norm="rmsnorm", qk_norm=True))
    param_free_model.blocks[0].mixer.q_norm = torch.nn.LayerNorm(4, elementwise_affine=False)
    opt2 = build_optimizer(param_free_model, name="muon_clip", lr=0.0, weight_decay=0.0, tau=10.0)
    with pytest.raises(ValueError, match="parameter-free"):
        opt2.step(max_logits_by_layer={0: 25.0})


def test_group_limited_moe_routing_respects_balancing_bias():
    from tinyarch_lab.models.macro.moe import MoEFFN

    moe = MoEFFN(
        tiny(ffn="moe", moe_num_experts=4, moe_top_k=1, moe_n_groups=2, moe_topk_groups=1, moe_balance="aux_free"), 0
    ).eval()
    with torch.no_grad():
        moe.bias.copy_(torch.tensor([-100.0, -100.0, 100.0, 100.0]))
    x = torch.randn(1, 3, 8)
    moe(x)
    chosen = moe.last_dispatch.nonzero(as_tuple=False)[:, 1]
    assert bool((chosen >= 2).all())


def test_source_fingerprint_unaffected_by_warm_cost_audit_cache():
    from tinyarch_lab.protocol.compute import audit_model_cost, clear_cost_audit_cache
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    cfg = tiny(mixer="tpa", residual="denseformer")
    clear_cost_audit_cache()
    cold_fp = method_source_fingerprint(cfg)
    audit_model_cost(cfg)
    warm_fp = method_source_fingerprint(cfg)
    assert cold_fp == warm_fp


def test_optimizer_catalog_v06_exact_membership():
    assert len(SUPPORTED_OPTIMIZERS) >= 41
    assert len(set(SUPPORTED_OPTIMIZERS)) >= 41
    assert set(SUPPORTED_OPTIMIZERS) == {
        "adamw",
        "muon_hybrid",
        "normuon_hybrid",
        "anvil_hybrid",
        "streaming_muon",
        "cautious_adamw",
        "hyperball_hybrid",
        "soap_hybrid",
        "dion_hybrid",
        "mars_hybrid",
        "sso_hybrid",
        "galore_hybrid",
        "lion",
        "schedule_free",
        "contra_soft_muon",
        "transport_muon",
        "muonr_hybrid",
        "polar_adamw",
        "scion_hybrid",
        "echelon_hybrid",
        "adam_atan2",
        "muon_clip",
        "cautious_muon",
        "ademamix",
        "psgd_kron",
        "shampoo_hybrid",
        "polar_express_hybrid",
        "newton_muon",
        "muonh",
        "pion",
        "muonc",
        "muonc_hybrid",
        "stiefel_muon",
        "muont",
        "adamt",
        "muon_soda",
        "kl_psgd",
        "feature_newton_muon",
        "conic_lifting",
        "spectral_sphere_muon",
        "row_spectral_muon",
    }
