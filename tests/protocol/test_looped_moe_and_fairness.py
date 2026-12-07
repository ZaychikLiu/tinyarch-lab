"""Regression coverage for recurrent experts, gradient isolation, cache parity and fair costs."""

from dataclasses import replace

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.models.mixers.attention import MLAMixer, StandardAttentionMixer
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer
from tinyarch_lab.models.registry import PRESETS, build_model, get_preset
from tinyarch_lab.optim.optimizers import build_optimizer
from tinyarch_lab.optim.telemetry import InternalHealthMonitor
from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.systems.kv_cache import LOOP_ARCHITECTURES, ArchMemoryProfile, compute_cache_bytes
from tinyarch_lab.systems.roofline import analyze_roofline
from tinyarch_lab.train import _CheckpointState

NEW_PRESETS = (
    "loop_prc_moe",
    "loop_loom_moe",
    "loop_iter_adaln_moe",
    "loop_latent_moe",
    "loop_shared_pool_moe",
    "loop_hybrid_kda_mla_moe",
    "loop_attnres_moe",
    "loop_mhc_moe",
    "loop_engram_moe",
    "engram_moe",
    "loop_ouro_moe",
    "loop_mor_moe",
    "loop_urm_moe",
    "loop_yoco_u_moe",
)


def tiny(name="dense_gqa", **updates):
    options = dict(
        vocab_size=32,
        seq_len=6,
        d_model=16,
        n_layers=4,
        head_dim=4,
        d_ff=24,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=8,
        moe_latent_dim=8,
        engram_table_size=31,
        engram_dim=4,
        chunk_size=3,
    )
    options.update(updates)
    return get_preset(name, **options)


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_frontier_preset_export_and_backward(name):
    config = PRESETS[name]
    assert LMConfig.from_dict(config.to_dict()) == config
    torch.manual_seed(31)
    model = build_model(tiny(name))
    ids = torch.randint(0, 32, (2, 6))
    output = model(ids, ids.roll(-1, 1))
    output["loss"].backward()
    assert output["logits"].shape == (2, 6, 32)
    assert torch.isfinite(output["loss"])
    assert model.token_embedding.weight.grad.abs().sum() > 0
    experts = [p for n, p in model.named_parameters() if "experts" in n]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in experts)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_legacy_adamw_checkpoint_migrates_by_parameter_identity():
    torch.manual_seed(9)
    model = build_model(tiny("engram_moe"))
    old = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
    ids = torch.randint(0, 32, (2, 6))
    model(ids, ids)["loss"].backward()
    old.step()
    current = build_optimizer(model, "adamw", lr=0.002, weight_decay=0.1)
    _CheckpointState(model, current).load_state_dict(old.state_dict())
    for parameter, state in old.state.items():
        for key, value in state.items():
            torch.testing.assert_close(current.state[parameter][key], value)
    for group in current.param_groups:
        assert group["lr"] == 0.001
        if group["role"] in ("memory_no_wd", "norm_1d", "gate_1d"):
            assert group["weight_decay"] == 0
    current.step()


def test_health_excludes_intentionally_zero_residual_routers():
    from tinyarch_lab.models.macro.residual import HyperConnectionRouter

    model = HyperConnectionRouter(16, 4)
    report = InternalHealthMonitor().collect_step(model, {}, 0, compute_svd=True)
    assert report["effective_rank_by_parameter"]["dynamic.weight"] == 0
    assert "rank_collapse" not in report["alerts"]
    ordinary = torch.nn.Linear(16, 16, bias=False)
    torch.nn.init.zeros_(ordinary.weight)
    assert "rank_collapse" in InternalHealthMonitor().collect_step(ordinary, {}, 0, compute_svd=True)["alerts"]


def test_health_surfaces_recurrent_router_diagnostics():
    report = InternalHealthMonitor().collect_step(
        torch.nn.Linear(2, 2), {"layers": [{"cross_loop_jaccard": 0.5, "routing_entropy_by_step": [1.0, 2.0]}]}, 1
    )
    assert report["cross_loop_jaccard"] == 0.5
    assert report["routing_entropy_by_step"] == [1.0, 2.0]


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_frontier_cost_trace_is_complete(name):
    from tinyarch_lab.protocol.compute import audit_model_cost

    cost = audit_model_cost(tiny(name))
    assert cost["unknown_ops"] == {}
    assert cost["executed_reference_flops_per_token"] == cost["flops_per_token"]
    assert 0 < cost["algorithmic_flops_per_token"] < cost["flops_per_token"]
    assert cost["params_active_non_embedding"] > 0
    assert cost["effective_depth"] >= 4


def _engine_config(name="dense_gqa", **updates):
    return PRESETS[name].with_updates(
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        n_layers=4,
        vocab_size=32,
        seq_len=6,
        head_dim=8,
        d_ff=24,
        moe_expert_dim=16,
        moe_num_experts=4,
        moe_top_k=2,
        **updates,
    )


def _engine_run(model):
    ids = torch.arange(12).reshape(2, 6) % 32
    return model(ids, ids.roll(-1, 1))


def test_prelude_survives_truncated_core():
    model = ModularLM(_engine_config("loop_urm"))
    _engine_run(model)["loss"].backward()
    assert model.blocks[0].mixer.q_proj.weight.grad.abs().sum() > 0


def test_layer_major_truncation_preserves_all_layers():
    model = ModularLM(_engine_config(loop_mode="aabbcc", loop_repeats=3, loop_truncate_bptt=1))
    _engine_run(model)["loss"].backward()
    assert all(block.mixer.q_proj.weight.grad.abs().sum() > 0 for block in model.blocks)


def test_halting_router_learns_from_first_step():
    model = ModularLM(_engine_config(loop_mode="mor", loop_repeats=1))
    assert model.loop.halt.bias.item() == -1
    _engine_run(model)["loss"].backward()
    assert model.loop.halt.weight.grad.abs().sum() > 0
    assert model.loop.halt.bias.grad.abs().sum() > 0


@pytest.mark.parametrize("residual", ["block_attnres", "msar", "attnres", "mhar", "lr_attnres", "moda", "whitematter"])
def test_depth_sources_receive_step_conditioning(residual):
    model = ModularLM(_engine_config(residual=residual, loop_mode="abcabc", loop_repeats=2))
    first = _engine_run(model)
    first["loss"].backward()
    assert model.loop.step_embeddings.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.loop.step_embeddings.weight[1].add_(0.3)
    assert (_engine_run(model)["logits"] - first["logits"]).abs().max() > 1e-5


@pytest.mark.parametrize("residual", ["block_attnres", "msar"])
def test_depth_sources_receive_prelude_injection(residual):
    model = ModularLM(
        _engine_config(residual=residual, loop_mode="fixed_recursive", loop_repeats=3, loop_truncate_bptt=1)
    )
    _engine_run(model)["loss"].backward()
    assert model.blocks[0].mixer.q_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("residual", ["prenorm", "block_attnres", "value_residual"])
def test_truncation_detaches_early_outputs_and_shared_cache(residual):
    model = ModularLM(
        _engine_config(
            residual=residual,
            loop_mode="abcabc",
            loop_repeats=3,
            loop_truncate_bptt=1,
            loop_share_global_kv=True,
            loop_input_injection=False,
        )
    )
    outputs, keys = [], []

    def capture(module, args, result):
        if not outputs:
            outputs.append(result[0])
            result[0].retain_grad()
            key = result[2]["kv"][0]
            key.retain_grad()
            keys.append(key)

    handle = model.blocks[0].register_forward_hook(capture)
    _engine_run(model)["loss"].backward()
    handle.remove()
    assert outputs[0].grad is None or not outputs[0].grad.any()
    assert keys[0].grad is None or not keys[0].grad.any()


def test_huginn_detaches_depth_sources():
    model = ModularLM(
        _engine_config(
            residual="block_attnres",
            loop_mode="huginn",
            loop_repeats=3,
            huginn_backprop_loops=1,
            huginn_mean=3,
            huginn_sigma=0,
        )
    )
    outputs = []

    def capture(module, args, result):
        if not outputs:
            outputs.append(result[0])
            result[0].retain_grad()

    handle = model.blocks[0].register_forward_hook(capture)
    _engine_run(model)["loss"].backward()
    handle.remove()
    assert outputs[0].grad is None or not outputs[0].grad.any()


def test_untied_depth_queries_only_allocate_executed_steps():
    model = ModularLM(
        _engine_config(residual="block_attnres", loop_mode="prc", loop_repeats=3, loop_untie_attnres_queries=True)
    )
    assert [len(block.loop_aggregators) for block in model.blocks] == [1, 3, 3, 1]
    assert all(not hasattr(block, "aggregators") for block in model.blocks)
    _engine_run(model)["loss"].backward()


def test_universal_split_decoder_execution_and_cache():
    model = ModularLM(_engine_config("loop_yoco_u_moe", loop_repeats=3))
    assert model.loop.execution_plan() == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (3, 2)]
    cache_inputs = []
    handles = [
        block.register_forward_pre_hook(
            lambda module, args, kwargs: cache_inputs.append((module.layer_idx, kwargs["shared_kv"])), with_kwargs=True
        )
        for block in model.blocks
    ]
    _engine_run(model)["loss"].backward()
    for handle in handles:
        handle.remove()
    assert all(cache is None for layer, cache in cache_inputs if layer < 2)
    assert all(cache is not None for layer, cache in cache_inputs if layer >= 2)
    assert cache_inputs[-1][1] is cache_inputs[-2][1]


def test_ouro_projects_each_exit_once():
    model = ModularLM(_engine_config(loop_mode="ouro", loop_repeats=3, ouro_exit_mode="survival"))
    calls = []
    handle = model.lm_head.register_forward_hook(lambda *args: calls.append(1))
    _engine_run(model)["loss"].backward()
    handle.remove()
    assert len(calls) == 3
    assert model.loop.halt.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("name", ["loop_foil", "moe_shared_pool", "simplehc"])
def test_dense_equivalent_counts_each_block_execution(name):
    model = ModularLM(_engine_config(name))
    block_ids = {id(p) for b in model.blocks for p in b.parameters()}
    expected = sum(p.numel() for p in model.parameters() if id(p) not in block_ids)
    for layer, _ in model.loop.execution_plan():
        block = model.blocks[layer]
        active = sum(p.numel() for p in block.parameters())
        if isinstance(block.ffn, MoEFFN):
            expert = sum(p.numel() for p in block.ffn.experts[0].parameters())
            active -= expert * (model.config.moe_num_experts - model.config.moe_top_k)
        expected += active
    assert model.count_params()["dense_equiv"] == expected


def test_mtp_weight_controls_only_auxiliary_loss():
    torch.manual_seed(1)
    zero = ModularLM(_engine_config(use_mtp_heads=2, mtp_loss_weight=0))
    weighted = ModularLM(_engine_config(use_mtp_heads=2, mtp_loss_weight=0.3))
    weighted.load_state_dict(zero.state_dict())
    assert _engine_run(zero)["aux_loss"] == 0
    assert _engine_run(weighted)["aux_loss"] > 0
    assert torch.equal(_engine_run(zero)["ce_loss"], _engine_run(weighted)["ce_loss"])


@pytest.mark.parametrize("residual", ["block_attnres", "msar"])
@pytest.mark.parametrize("mode", ["abcabc", "loopformer"])
def test_iteration_adaptive_norm_reaches_depth_sources(residual, mode):
    model = ModularLM(_engine_config(residual=residual, loop_mode=mode, loop_repeats=2, loop_iter_adaln=True))
    _engine_run(model)["loss"].backward()
    assert (model.loop.iter_adaln.weight.grad.abs().sum(-1) > 0).all()


@pytest.mark.parametrize("residual", ["block_attnres", "msar", "attnres", "mhar", "lr_attnres", "moda", "whitematter"])
@pytest.mark.parametrize("memory", ["ple_stem", "none"])
def test_memory_and_prediction_stream_condition_depth_sources(residual, memory):
    model = ModularLM(_engine_config(residual=residual, memory_aug=memory, use_sps_stream=memory == "none"))
    output = _engine_run(model)
    output["loss"].backward()
    if memory == "none":
        assert model.sps_token.grad.abs().sum() > 0
    else:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.memory.parameters())


def _mixers_config(**kw):
    return LMConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        n_layers=3,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=4,
    ).with_updates(**kw)


@pytest.mark.parametrize("kind", ["gqa", "dsa"])
def test_augmented_cache_reuse_is_idempotent(kind):
    torch.manual_seed(9)
    cfg = _mixers_config(residual="value_residual", use_value_embed=kind == "gqa")
    cls = StandardAttentionMixer if kind == "gqa" else SparseAttentionMixer
    mixer = cls(cfg, 0, kind, "rope")
    x, v0, aug = (torch.randn(2, 6, 16) for _ in range(3))
    ids = torch.randint(0, 24, (2, 6))
    direct, _, extra = mixer(x, v0=v0, v_aug=aug, token_ids=ids)
    reused, _, _ = mixer(x, shared_kv=extra["kv"], v0=v0, v_aug=aug, token_ids=ids)
    assert extra["kv"][0].shape[1] == 1
    assert extra["kv"][1].shape[1] == 1
    torch.testing.assert_close(direct, reused, atol=1e-5, rtol=0)


def test_latent_cache_skips_projections_and_adapts_value_width():
    mixer = MLAMixer(_mixers_config(mla_v_head_dim=12), 0, "nope")
    x = torch.randn(2, 6, 16)
    out, _, extra = mixer(x, v_aug=x)
    assert mixer.rope_dim == 0 and extra["kv"][1] is None
    calls = []
    hook = mixer.kv_down.register_forward_hook(lambda *args: calls.append(1))
    cached, _, _ = mixer(x, shared_kv=extra["kv"], v_aug=x)
    hook.remove()
    assert calls == []
    torch.testing.assert_close(out, cached)


@pytest.mark.parametrize("mode", ["shared", "per_step", "step_conditioned"])
def test_router_steps_masks_and_loss(mode):
    cfg = _mixers_config(
        ffn="moe", loop_mode="abcabc", loop_repeats=3, moe_loop_router_mode=mode, moe_balance="aux_loss"
    )
    mixer = MoEFFN(cfg, 0)
    x = torch.randn(2, 6, 16)
    mask = torch.ones(2, 6, 1)
    mask[:, 3:] = 0
    _, aux = mixer(x, step=1, active_mask=mask)
    torch.testing.assert_close(mixer.last_dispatch.sum(), torch.tensor(6.0))
    _, halted_aux = mixer(x, step=1, active_mask=torch.zeros_like(mask))
    assert halted_aux == 0
    aux.backward()
    router = mixer.step_routers[0] if mode == "per_step" else mixer.router
    assert router.weight.grad.abs().sum() > 0
    assert "routing_entropy_by_step" in mixer.last_telemetry


def test_quantile_targets_accumulate_and_no_grad_does_not_update():
    module = MoEFFN(_mixers_config(ffn="moe", moe_balance="quantile"), 0)
    x = torch.randn(2, 6, 16)
    module(x)
    first = module.quantile_target.clone()
    module(x)
    torch.testing.assert_close(module.quantile_target, 2 * first)
    counts = module.load_counts.clone()
    with torch.no_grad():
        module(x)
    torch.testing.assert_close(module.load_counts, counts)
    module.update_load_balance_bias()
    assert module.quantile_calls.sum() == 0


def test_hash_step_offset_and_post_norm():
    module = MoEFFN(
        _mixers_config(ffn="moe", loop_mode="abcabc", loop_repeats=2, moe_balance="hash", moe_post_norm=True), 0
    )
    x = torch.randn(2, 6, 16)
    ids = torch.arange(12).reshape(2, 6)
    module(x, ids, step=0)
    first = module.last_dispatch > 0
    out, _ = module(x, ids, step=1)
    assert torch.equal(first.roll(1, -1), module.last_dispatch > 0)
    assert 0 <= module.last_telemetry["cross_loop_jaccard"] <= 1
    assert out.square().mean(-1).mean() > 0.9


def test_delta_product_matches_dense_transition_reference():
    torch.manual_seed(3)
    mixer = LinearAttentionMixer(_mixers_config(deltaproduct_householder=3), 0, "deltaproduct")
    x = torch.randn(2, 6, 16)
    q, k, v, log_a, beta, j = mixer._prepare(x)
    b, h, t, d = q.shape
    keys = torch.nn.functional.normalize(mixer.reflect_proj(x).reshape(b, t, h, 3, d).permute(0, 2, 1, 3, 4), dim=-1)
    rates = mixer.reflect_beta_proj(x).reshape(b, t, h, 3).transpose(1, 2).sigmoid() * mixer.config.beta_max
    state = torch.zeros(b, h, d, d)
    reference = []
    eye = torch.eye(d)
    for i in range(t):
        for r in range(3):
            u, rate = keys[:, :, i, r], rates[:, :, i, r, None, None]
            transition = eye - rate * u.unsqueeze(-1) * u.unsqueeze(-2)
            state = transition @ state + rate * u.unsqueeze(-1) * v[:, :, i].unsqueeze(-2)
        reference.append((q[:, :, i].unsqueeze(-2) @ state).squeeze(-2))
    actual, actual_state = mixer._special(x, "chunkwise", q, k, v, log_a, beta, j)
    torch.testing.assert_close(actual, torch.stack(reference, 2), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_state, state, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["elementwise", "headwise"])
def test_linear_output_gate_receives_gradient(mode):
    mixer = LinearAttentionMixer(_mixers_config(output_gate=mode), 0, "gdn")
    mixer(torch.randn(2, 6, 16))[0].square().sum().backward()
    assert sum(p.grad.abs().sum() for p in mixer.output_gate.parameters()) > 0


def test_delta_product_scan_does_not_multiply_dense_transitions():
    mixer = LinearAttentionMixer(_mixers_config(deltaproduct_householder=3), 0, "deltaproduct")
    with torch.profiler.profile(record_shapes=True) as profile:
        mixer(torch.randn(2, 6, 16))
    products = [event.input_shapes for event in profile.events() if event.name == "aten::bmm"]
    assert products
    assert not any(left[-2:] == [8, 8] and right[-2:] == [8, 8] for left, right in products)


def test_sparse_cached_forward_skips_key_and_value_projections():
    mixer = SparseAttentionMixer(_mixers_config(), 0, "dsa", "rope")
    x = torch.randn(2, 6, 16)
    _, _, extra = mixer(x)
    calls = []
    hooks = [layer.register_forward_hook(lambda *args: calls.append(1)) for layer in (mixer.k_proj, mixer.v_proj)]
    mixer(x, shared_kv=extra["kv"])
    for hook in hooks:
        hook.remove()
    assert calls == []


def test_loop_auxiliary_loss_normalization_and_masked_balance():
    cfg = _mixers_config(ffn="moe", moe_balance="aux_loss")
    single = MoEFFN(cfg, 0)
    looped = MoEFFN(cfg.with_updates(loop_mode="abcabc", loop_repeats=3), 0)
    looped.router.load_state_dict(single.router.state_dict())
    x = torch.randn(2, 6, 16)
    torch.testing.assert_close(single(x)[1], 3 * looped(x)[1])
    balanced = MoEFFN(cfg.with_updates(moe_balance="aux_free", loop_mode="abcabc", loop_repeats=3), 0)
    mask = torch.zeros(2, 6, 1)
    mask[:, :2] = 1
    balanced(x, step=2, active_mask=mask)
    assert balanced.load_counts.sum() == 0
    assert balanced.step_load_counts[0].sum() == 0
    assert balanced.step_load_counts[1].sum() == 8


def _accounting_config(**updates):
    return LMConfig(
        vocab_size=32,
        seq_len=4,
        d_model=8,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        n_layers=2,
        d_ff=16,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=8,
        use_short_conv=False,
    ).with_updates(**updates)


def test_sparse_discount_is_executed_expert_gemm_only():
    config = _accounting_config(ffn="moe")
    cost = audit_model_cost(config)
    # Two layers, four experts, three matrices per expert, forward plus backward.
    expected = 2 * 4 * 3 * 8 * 8 * 6 * (4 - 2) / 4
    assert cost["executed_reference_flops_per_token"] == cost["flops_per_token"]
    assert cost["flops_per_token"] - cost["algorithmic_flops_per_token"] == expected
    dense = audit_model_cost(_accounting_config())
    assert dense["algorithmic_flops_per_token"] == dense["flops_per_token"]
    assert dense["sparse_discount_ratio"] == 0
    _, report = calibrate_to_anchor(
        config, cost["algorithmic_flops_per_token"], cost_mode="algorithmic", step=1, min_mult=1, max_mult=1
    )
    assert report["matched"] and report["cost_basis"] == "algorithmic"


@pytest.mark.parametrize(
    "mixer,multiplier", [("gdn", 1), ("deltaformer", 1), ("mom", 4), ("ttt_mlp", 3), ("mesanet", 2)]
)
def test_actual_recurrent_state_multiplicity(mixer, multiplier):
    cost = audit_model_cost(_accounting_config(mixer=mixer, pe="nope"))
    assert cost["fixed_state_bytes"] == 4 * 2 * 4**2 * 2 * multiplier
    assert cost["kv_or_state_bytes_per_token"] == 0


@pytest.mark.parametrize("mixer,heads", [("mha", 2), ("mqa", 1), ("gqa", 1), ("fox", 1), ("dsa", 1)])
def test_actual_attention_head_storage(mixer, heads):
    cost = audit_model_cost(_accounting_config(mixer=mixer))
    assert cost["kv_or_state_bytes_per_token"] == 8 * heads * 4 * 2
    assert cost["fixed_state_bytes"] == 0


def test_loop_state_and_kv_follow_execution_and_sharing():
    config = _accounting_config(loop_mode="abcabc", loop_repeats=3)
    ordinary = audit_model_cost(config)
    shared = audit_model_cost(config.with_updates(loop_share_global_kv=True))
    assert ordinary["effective_depth"] == 6
    assert ordinary["kv_or_state_bytes_per_token"] == 3 * shared["kv_or_state_bytes_per_token"]
    linear = audit_model_cost(config.with_updates(mixer="gdn", pe="nope"))
    assert (
        linear["fixed_state_bytes"]
        == 3 * audit_model_cost(_accounting_config(mixer="gdn", pe="nope"))["fixed_state_bytes"]
    )


@pytest.mark.parametrize("arch", LOOP_ARCHITECTURES)
def test_loop_system_profiles_and_compute_over_unique(arch):
    profile = ArchMemoryProfile(arch_name=arch, n_layers=4, loop_repeats=3)
    assert compute_cache_bytes(profile, 64)["total_bytes"] > 0
    result = analyze_roofline(
        "h100_sxm", arch, 0.006, 0.002, 4, 2, 1, 4, 64, loop_repeats=3, params_unique_active_b=0.002
    )
    assert result["params_compute_active_b"] > result["params_unique_active_b"]
    assert result["loop_weight_regime"] == "L2"
    assert result["weight_read_bytes"] == result["unique_weight_read_bytes"]
    large = analyze_roofline("h100_sxm", arch, 6, 2, 4, 2, 1, 4, 64, loop_repeats=3, params_unique_active_b=2)
    assert large["loop_weight_regime"] == "HBM"
    assert large["weight_read_bytes"] == 3 * large["unique_weight_read_bytes"]


def test_batch_expert_union_grows_and_shared_cache_reduces_storage():
    args = dict(
        hw_id="h100_sxm",
        arch="Looped-MoE (Shared KV)",
        params_active_b=1,
        params_total_b=4,
        n_layers=4,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        seq_len=64,
        loop_repeats=3,
        num_experts=8,
        top_k=2,
        expert_fraction=0.8,
    )
    one = analyze_roofline(**args)
    many = analyze_roofline(**args, batch_size=8)
    assert 2 < one["expert_union"] < many["expert_union"] < 8
    p = ArchMemoryProfile(arch_name=args["arch"], loop_repeats=3)
    assert (
        compute_cache_bytes(replace(p, arch_name="Looped-MoE (Unshared KV)"), 64)["kv_bytes"]
        == 3 * compute_cache_bytes(p, 64)["kv_bytes"]
    )


@pytest.mark.parametrize("mixer", ["gsa", "gsa2"])
def test_slot_state_uses_slot_count(mixer):
    cost = audit_model_cost(_accounting_config(mixer=mixer, pe="nope", gsa_num_slots=3))
    assert cost["fixed_state_bytes"] == 4 * 2 * 2 * 3 * 4 * 2


def test_compressed_shared_and_convolution_storage():
    plain = audit_model_cost(_accounting_config())
    equal = audit_model_cost(_accounting_config(kv_equal=True))
    assert equal["kv_or_state_bytes_per_token"] * 2 == plain["kv_or_state_bytes_per_token"]
    mla = audit_model_cost(_accounting_config(mixer="mla", pe="nope", kv_lora_rank=3, rope_head_dim=2))
    assert mla["kv_or_state_bytes_per_token"] == 4 * 3 * 2
    conv = audit_model_cost(_accounting_config(mixer="lfm2_conv", conv_kernel_size=3))
    assert conv["kv_or_state_bytes_per_token"] == 0
    assert conv["fixed_state_bytes"] == 4 * 8 * 2 * 2


@pytest.mark.parametrize("residual", ["block_attnres", "msar"])
@pytest.mark.parametrize("mode", ["abcabc", "fixed_recursive"])
def test_prediction_stream_receives_loop_conditions(residual, mode):
    model = ModularLM(
        _engine_config(
            mixer="gdn",
            residual=residual,
            loop_mode=mode,
            loop_repeats=3,
            loop_truncate_bptt=1,
            use_sps_stream=True,
            loop_iter_adaln=True,
        )
    )
    _engine_run(model)["loss"].backward()
    assert model.loop.iter_adaln.weight.grad.abs().sum() > 0
    if mode == "abcabc":
        assert model.loop.step_embeddings.weight.grad.abs().sum() > 0
    else:
        assert model.blocks[0].mixer.q_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["mor", "huginn"])
def test_prediction_stream_excludes_halted_expert_tokens(mode):
    model = ModularLM(
        _engine_config(
            ffn="moe",
            residual="block_attnres",
            loop_mode=mode,
            loop_repeats=3,
            use_sps_stream=True,
            huginn_mean=1,
            huginn_sigma=0,
        )
    )
    if mode == "mor":
        with torch.no_grad():
            model.loop.halt.bias.fill_(10)
    masks = []
    handle = model.blocks[0].ffn.register_forward_pre_hook(
        lambda module, args, kwargs: masks.append((kwargs["step"], kwargs["active_mask"])), with_kwargs=True
    )
    _engine_run(model)["loss"].backward()
    handle.remove()
    assert len(masks) == 6
    assert all(mask is not None and not mask.any() for step, mask in masks if step > 0)


@pytest.mark.parametrize("sps", [False, True])
def test_huginn_and_explicit_truncation_each_detach_sources(sps):
    model = ModularLM(
        _engine_config(
            residual="block_attnres",
            loop_mode="huginn",
            loop_repeats=4,
            loop_truncate_bptt=3,
            huginn_backprop_loops=1,
            huginn_mean=4,
            huginn_sigma=0,
            use_sps_stream=sps,
        )
    )
    outputs = []

    def capture(module, args, kwargs, result):
        if kwargs["step"] == 2:
            result[0].retain_grad()
            outputs.append(result[0])

    handle = model.blocks[0].register_forward_hook(capture, with_kwargs=True)
    _engine_run(model)["loss"].backward()
    handle.remove()
    assert outputs
    assert all(output.grad is None or not output.grad.any() for output in outputs)


def router_config(**updates):
    return LMConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        n_layers=3,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
    ).with_updates(**updates)


@pytest.mark.parametrize("mode", ["per_step", "step_conditioned"])
def test_circle_router_capacity_tracks_effective_steps(mode):
    cfg = router_config(
        ffn="moe",
        loop_mode="circle",
        circle_max_steps=5,
        loop_repeats=2,
        moe_loop_router_mode=mode,
        moe_balance="aux_free",
    )
    module = MoEFFN(cfg, 0)
    assert module.router_steps == 5 and module.aux_repeats == 2
    x = torch.randn(2, 6, 16)
    out, _ = module(x, step=4)
    out.square().sum().backward()
    assert module.step_load_counts.shape == (4, 4)
    assert module.step_load_counts[:3].count_nonzero() == 0
    assert module.step_load_counts[3].sum() == 24
    if mode == "per_step":
        assert module.step_routers[3].weight.grad.abs().sum() > 0
        assert module.step_routers[0].weight.grad is None
    else:
        assert module.step_offsets.grad[:4].count_nonzero() == 0
        assert module.step_offsets.grad[4].abs().sum() > 0


@pytest.mark.parametrize("balance", ["aux_loss", "aux_free", "quantile"])
def test_all_inactive_routing_is_finite_and_has_no_load(balance):
    module = MoEFFN(router_config(ffn="moe", moe_balance=balance, loop_mode="abcabc", loop_repeats=3), 0)
    output, aux = module(torch.randn(2, 6, 16), step=1, active_mask=torch.zeros(2, 6, 1))
    module.update_load_balance_bias()
    assert aux == 0 and torch.isfinite(output).all()
    assert module.step_load_counts.count_nonzero() == 0
    assert module.step_bias.count_nonzero() == 0


def test_rank_one_scan_gradient_parity():
    torch.manual_seed(8)
    mixer = LinearAttentionMixer(router_config(deltaproduct_householder=3), 0, "deltaproduct")
    x = torch.randn(2, 6, 16, requires_grad=True)
    q, k, v, decay, beta, j = mixer._prepare(x)
    batch, heads, length, dim = q.shape
    keys = torch.nn.functional.normalize(
        mixer.reflect_proj(x).reshape(batch, length, heads, 3, dim).permute(0, 2, 1, 3, 4), dim=-1
    )
    rates = (
        mixer.reflect_beta_proj(x).reshape(batch, length, heads, 3).transpose(1, 2).sigmoid() * mixer.config.beta_max
    )
    state = torch.zeros(batch, heads, dim, dim)
    outputs = []
    for i in range(length):
        for rank in range(3):
            key, rate = keys[:, :, i, rank], rates[:, :, i, rank, None, None]
            transition = torch.eye(dim) - rate * key.unsqueeze(-1) * key.unsqueeze(-2)
            state = transition @ state + rate * key.unsqueeze(-1) * v[:, :, i].unsqueeze(-2)
        outputs.append((q[:, :, i].unsqueeze(-2) @ state).squeeze(-2))
    expected = torch.stack(outputs, 2)
    actual = mixer._special(x, "chunkwise", q, k, v, decay, beta, j)[0]
    parameters = (
        x,
        mixer.reflect_proj.weight,
        mixer.reflect_beta_proj.weight,
        mixer.q_proj.weight,
        mixer.v_proj.weight,
    )
    actual_grad = torch.autograd.grad(actual.square().sum(), parameters, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), parameters)
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "updates",
    [
        {"loop_mode": "prc", "loop_prelude_layers": 2, "loop_coda_layers": 2},
        {"loop_mode": "fixed_recursive", "loop_prelude_layers": 2, "loop_coda_layers": 2},
        {"loop_mode": "foil", "moe_dense_prefix_layers": 4},
    ],
)
def test_invalid_recursive_partition_fails_validation(updates):
    with pytest.raises(ValueError):
        LMConfig(n_layers=4).with_updates(**updates).validate()


def test_active_count_excludes_sparse_memory_tables():
    model = build_model(tiny("engram_moe"))
    tables = {id(model.token_embedding.weight): model.token_embedding.weight}
    tables.update({id(m.weight): m.weight for m in model.memory.modules() if isinstance(m, torch.nn.Embedding)})
    count = model.count_params()
    assert count["params_active_non_embedding"] == count["active"] - sum(p.numel() for p in tables.values())


@pytest.mark.parametrize("mixer", ["gqa", "dsa"])
def test_value_residual_parameters_exist_only_when_used(mixer):
    ordinary = build_model(tiny(mixer=mixer))
    residual = build_model(tiny(mixer=mixer, residual="value_residual"))

    def names(model):
        return {
            name for name, _ in model.named_parameters() if name.endswith(("value_mix_logit", "value_residual_logit"))
        }

    assert not names(ordinary)
    assert names(residual)


def test_rigor_fix5_runner_hpo_seed_circular_probe_and_status():
    from tinyarch_lab.experiments.runner import (
        _config,
        _isoflop_aggregate_row,
        _resolve_comparison_status,
        _select_disjoint_hpo_seed,
        run_optimizer_shootout,
    )
    from tinyarch_lab.protocol.compute import audit_model_cost

    # hpo_seed must be strictly disjoint from crn_seeds even when 7 is in crn_seeds
    assert _select_disjoint_hpo_seed([42, 137, 2026]) == 7
    assert _select_disjoint_hpo_seed([7, 42]) == 8

    opt_res = run_optimizer_shootout(optimizers=("adamw", "muon_hybrid"), steps=2, fast=True, crn_seeds=(7, 42))
    assert opt_res["hpo_seed"] not in opt_res["crn_seeds"]
    assert opt_res["hpo_seed"] == 8
    assert opt_res["results"][0]["fairness"]["details"]["statistics"]["fwer_method"] == "holm_bonferroni"

    # _isoflop_aggregate_row must record circular_probe_collapse cleanly when probe_loss_weight != 1
    cfg = _config("dense_gqa", seq_len=32, vocab_size=32)
    audit = audit_model_cost(cfg, optimizer_step_tokens=64)
    audit_full = {**audit, "cost_basis": "executed", "calibration_flops_per_token": audit["flops_per_token"]}
    cal = {
        "matched": True,
        "rel_error": 0.0,
        "anchor_flops_per_token": audit["flops_per_token"],
        "audit": audit_full,
    }
    fake_runs = [
        {
            "seed": 42,
            "val_bpb": 3.5,
            "val_loss": 2.4,
            "mqar_acc": 0.1,
            "induction_acc": 0.1,
            "health": {"alerts": [], "grad_norm": 1.0},
            "learning_curve": [{"train_loss": 2.5}],
            "val_bpb_samples": [3.4, 3.6],
        },
        {
            "seed": 137,
            "val_bpb": 3.5,
            "val_loss": 2.4,
            "mqar_acc": 0.1,
            "induction_acc": 0.1,
            "health": {"alerts": [], "grad_norm": 1.0},
            "learning_curve": [{"train_loss": 2.5}],
            "val_bpb_samples": [3.4, 3.6],
        },
    ]
    circ_row = _isoflop_aggregate_row(
        "dense_gqa", cfg, cal, fake_runs, fake_runs, audit, 32, 32, 4.0, [42, 137], is_anchor=False
    )
    assert circ_row["admitted"] is False
    assert circ_row["fairness"]["badge"] == "CIRCULAR_RISK"
    assert "circular_probe_collapse" in circ_row["comparison_status"]
    assert "cost tolerances not met" not in circ_row["comparison_status"]

    # Multi-seed WITHIN_NOISE and INFERIOR are never mislabeled 'admitted' in comparison_status
    assert (
        _resolve_comparison_status(True, True, {"protocol_valid": True, "badge": "WITHIN_NOISE"}, True)
        == "within_noise"
    )
    assert _resolve_comparison_status(True, True, {"protocol_valid": True, "badge": "INFERIOR"}, True) == "inferior"
    assert (
        _resolve_comparison_status(
            False, True, {"protocol_valid": False, "disqualification_reasons": ["runaway_spike_detected"]}, True
        )
        == "descriptive_only: runaway_spike_detected"
    )
