"""Causal mixer references, optional model mechanisms, and optimizer geometry."""

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.models.mixers.attention import flashbias_absorb
from tinyarch_lab.models.mixers.linear import neumann_triangular_inverse
from tinyarch_lab.models.pe import DroPE
from tinyarch_lab.optim.optimizers import MuonR, build_optimizer, stiefel_tangent_projection
from tinyarch_lab.optim.precision import check_v_quant_causality_leak, rht_protected_reduce
from tinyarch_lab.protocol.compute import audit_model_cost

MIXERS = (
    "fox fix wall_attn multimax lfm2_conv hysparse2 rwkv7 hgrn2 mamba3 "
    "deltaproduct path mesanet log_linear mom comba rodimus ham cyfa gsa2 kla "
    "cobs entmax_attn gau_relu2 row_l2_attn mova kv_mirror"
).split()
OPTIMIZERS = (
    "contra_soft_muon transport_muon muonr_hybrid polar_adamw scion_hybrid "
    "echelon_hybrid adam_atan2 sso_hybrid soap_hybrid dion_hybrid "
    "mars_hybrid lion schedule_free"
).split()


def tiny(**changes):
    return LMConfig(
        vocab_size=24,
        seq_len=7,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        n_layers=2,
        d_ff=24,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=4,
        window_size=3,
        sparse_block_size=2,
        sparse_topk=2,
        chunk_size=3,
        gsa_num_slots=4,
        engram_table_size=31,
        engram_dim=8,
        pkm_num_keys=4,
        cartridge_len=3,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        loop_repeats=2,
    ).with_updates(**changes)


def assert_causal(model, ids):
    model.eval()
    with torch.no_grad():
        reference = model(ids)["logits"]
        # Test every cut, including within convolution/sparse/chunk boundaries.
        for cut in range(1, ids.shape[1]):
            changed = ids.clone()
            changed[:, cut:] = (changed[:, cut:].flip(-1) + 7) % model.config.vocab_size
            torch.testing.assert_close(model(changed)["logits"][:, :cut], reference[:, :cut], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("mixer", MIXERS)
def test_mixer_causality_gradients_and_bf16(mixer):
    model = ModularLM(tiny(mixer=mixer))
    ids = torch.arange(14).reshape(2, 7)
    assert_causal(model, ids)
    for autocast in (False, True):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            result = model(ids, ids.roll(-1, -1))
        assert result["logits"].shape == (2, 7, 24)
        assert torch.isfinite(result["logits"]).all() and torch.isfinite(result["loss"])
        result["loss"].backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert model.token_embedding.weight.grad.abs().sum() > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.blocks[0].mixer.parameters())


@pytest.mark.parametrize("mixer", MIXERS)
def test_mixer_fake_tensor_cost_audit(mixer):
    report = audit_model_cost(tiny(mixer=mixer, n_layers=1))
    assert report["zero_real_weight_allocation"] is True
    assert report["unknown_ops"] == {}
    assert report["forward_flops"] > 0 and report["backward_flops"] > 0


FEATURES = [
    {"canon_abcd": True},
    {"use_cplm_head": True},
    {"use_mtp_heads": 2},
    {"use_smear": True},
    {"use_backout": True},
    {"use_sps_stream": True},
    {"weight_sparsity_2_4": True},
    {"ffn": "moe", "moe_shared_pool": True},
    {"ffn": "moe", "moe_balance": "mqb"},
    {"ffn": "moe", "moe_balance": "expert_choice", "moe_expert_choice_causal": True},
    {"loop_mode": "ut_act"},
    {"loop_mode": "discoloop"},
    *[{"memory_aug": mode} for mode in ("xgram", "pkm", "ple_stem", "cartridge")],
]


@pytest.mark.parametrize("feature", FEATURES, ids=lambda x: str(x))
def test_optional_feature_execution_is_causal_and_differentiable(feature):
    model = ModularLM(tiny(**feature))
    ids = torch.arange(14).reshape(2, 7)
    assert_causal(model, ids)
    result = model(ids, ids.roll(-1, -1))
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if feature.get("canon_abcd"):
        assert all(len(block.canon) == 4 for block in model.blocks)
        assert all(p.grad is not None for block in model.blocks for p in block.canon.parameters())
    for flag, attr in [
        ("use_cplm_head", "copy_head"),
        ("use_smear", "smear_gate"),
        ("use_backout", "backout"),
        ("use_sps_stream", "sps_token"),
    ]:
        if feature.get(flag):
            value = getattr(model, attr)
            params = value.parameters() if isinstance(value, torch.nn.Module) else [value]
            assert all(p.grad is not None for p in params)
    if feature.get("use_mtp_heads"):
        assert len(model.mtp_heads) == 2
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mtp_heads.parameters())
    if feature.get("moe_shared_pool"):
        assert model.blocks[0].ffn.experts is model.blocks[1].ffn.experts
        assert model.blocks[0].ffn.router is not model.blocks[1].ffn.router
    if feature.get("memory_aug"):
        assert model.memory is not None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.memory.parameters())
    if feature.get("weight_sparsity_2_4"):
        sparse = [m for m in model.modules() if hasattr(m, "parametrizations")]
        assert sparse
        for module in sparse:
            assert (module.weight.reshape(-1, 4).count_nonzero(-1) <= 2).all()
            assert module.parametrizations.weight.original.grad is not None


def test_mqb_is_prefix_and_batch_independent():
    moe = MoEFFN(tiny(ffn="moe", moe_balance="mqb"), 0).eval()
    x = torch.randn(2, 7, 16)
    whole = moe(x)[0]
    torch.testing.assert_close(moe(x[:1, :3])[0], whole[:1, :3])


@pytest.mark.parametrize("causal", [False, True])
def test_expert_choice_future_competition_is_explicit(causal):
    moe = MoEFFN(tiny(ffn="moe", moe_balance="expert_choice", moe_expert_choice_causal=causal, moe_top_k=1), 0).eval()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[:, 0] = 1
    x = torch.zeros(1, 7, 16)
    x[0, :, 0] = torch.arange(7.0)
    moe(x)
    original = moe.last_dispatch.clone()
    changed = x.clone()
    changed[:, 3:, 0] = -10
    moe(changed)
    if causal:
        torch.testing.assert_close(moe.last_dispatch[:3], original[:3], atol=0, rtol=0)
    else:
        assert not torch.equal(moe.last_dispatch[:3], original[:3])


def test_drope_model_set_step_switches_all_rotary_providers():
    model = ModularLM(tiny(pe="drope", drope_drop_step=3))
    providers = [m for m in model.modules() if isinstance(m, DroPE)]
    assert len(providers) == model.config.n_layers
    model.set_step(2)
    assert all(p.step == 2 and p(7)[1].abs().sum() > 0 for p in providers)
    model.set_step(3)
    for provider in providers:
        cos, sin = provider(7)
        torch.testing.assert_close(cos, torch.ones_like(cos))
        torch.testing.assert_close(sin, torch.zeros_like(sin))
    with pytest.raises(ValueError):
        model.set_step(-1)


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizer_protects_every_role_and_updates(name):
    model = ModularLM(tiny(ffn="moe", mixer="gdn", memory_aug="engram", tie_embeddings=False))
    roles = model.parameter_groups_by_role()
    protected = ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd")
    assert all(roles[role] for role in protected)
    optimizer = build_optimizer(model, name=name, weight_decay=0.2)
    owners = {}
    for opt in optimizer.optimizers:
        for group in opt.param_groups:
            for parameter in group["params"]:
                assert id(parameter) not in owners
                owners[id(parameter)] = opt, group
    assert set(owners) == {id(p) for p in model.parameters() if p.requires_grad}
    for role in protected:
        for parameter in roles[role]:
            opt, group = owners[id(parameter)]
            assert isinstance(opt, torch.optim.AdamW)
            assert group["weight_decay"] == (0 if role in ("norm_1d", "gate_1d", "memory_no_wd") else 0.2)
    before = model.token_embedding.weight.detach().clone()
    ids = torch.arange(14).reshape(2, 7)
    model(ids, ids.roll(-1, -1))["loss"].backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, model.token_embedding.weight)
    optimizer.load_state_dict(optimizer.state_dict())
    optimizer.zero_grad()
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("shape", [(7, 4), (4, 7)])
def test_muonr_preserves_every_singular_value(shape):
    parameter = torch.nn.Parameter(torch.randn(shape))
    before = parameter.detach().clone()
    spectrum = torch.linalg.svdvals(before)
    optimizer = MuonR([parameter], lr=0.1, momentum=0)
    for _ in range(4):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()
        torch.testing.assert_close(torch.linalg.svdvals(parameter), spectrum, atol=1e-5, rtol=1e-5)
    assert not torch.equal(parameter, before)
    with pytest.raises(ValueError):
        MuonR([parameter], weight_decay=0.01)


def test_stiefel_projection_has_skew_tangent_product():
    w = torch.linalg.qr(torch.randn(8, 3)).Q
    direction = stiefel_tangent_projection(w, torch.randn_like(w), max_iters=500)
    product = w.T @ direction
    torch.testing.assert_close(product + product.T, torch.zeros_like(product), atol=1e-4, rtol=0)
    assert torch.isfinite(direction).all() and direction.norm() > 0
    with pytest.raises(ValueError):
        stiefel_tangent_projection(2 * w, direction)


def test_rht_reduce_inverse_padding_and_seed_reproducibility():
    xs = [torch.randn(3, 7) for _ in range(3)]
    actual = rht_protected_reduce(xs, mode="fp32", seed=7)
    torch.testing.assert_close(actual, sum(xs), atol=1e-6, rtol=1e-5)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(rht_protected_reduce(xs, seed=19), rht_protected_reduce(xs, seed=19), atol=0, rtol=0)
    with pytest.raises(ValueError):
        rht_protected_reduce([])
    with pytest.raises(ValueError):
        rht_protected_reduce([xs[0], torch.ones(2, 7)])


def test_value_quantization_detects_future_scale_leak():
    report = check_v_quant_causality_leak(
        torch.randn(1, 7, 4), torch.randn(1, 7, 4), torch.randn(1, 7, 4), block_size=4
    )
    assert report["leak_detected"]
    assert report["naive_max_abs_diff"] > 0
    assert report["causal_max_abs_diff"] == 0


@pytest.mark.parametrize("size", [1, 3, 7, 16])
def test_neumann_inverse_matches_independent_triangular_solve(size):
    a = torch.randn(2, size, size, dtype=torch.float64).tril(-1) * 0.2
    identity = torch.eye(size, dtype=a.dtype).expand_as(a)
    expected = torch.linalg.solve_triangular(identity + a, identity, upper=False)
    torch.testing.assert_close(neumann_triangular_inverse(a), expected, atol=1e-12, rtol=1e-12)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert neumann_triangular_inverse(a.bfloat16()).dtype == torch.float32


def test_flashbias_absorption_preserves_scores_and_gradients():
    q, k, u, v = [
        torch.randn(2, n, d, dtype=torch.float64, requires_grad=True) for n, d in [(5, 4), (7, 4), (5, 2), (7, 2)]
    ]
    q_aug, k_aug = flashbias_absorb(q, k, u, v, scale=0.25)
    actual = q_aug @ k_aug.mT
    expected = 0.25 * (q @ k.mT) + u @ v.mT
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    left = torch.autograd.grad((actual * upstream).sum(), (q, k, u, v), retain_graph=True)
    right = torch.autograd.grad((expected * upstream).sum(), (q, k, u, v))
    for lhs, rhs in zip(left, right):
        torch.testing.assert_close(lhs, rhs)
    with pytest.raises(ValueError):
        flashbias_absorb(q, k, u, v, scale=-1)


@pytest.mark.parametrize(
    "feature",
    [
        {"mixer": "stable_gdn2", "pe": "nope"},
        {"ffn": "conv_swiglu"},
        {"carving_gates": True},
        {"carving_gates": True, "residual": "block_attnres"},
        {
            "ffn": "conv_swiglu",
            "loop_mode": "fixed_recursive",
            "loop_repeats": 4,
            "loop_truncate_bptt": 2,
            "loop_prelude_layers": 0,
            "loop_coda_layers": 0,
        },
    ],
)
def test_new_public_mechanisms_cost_causality_and_gradients(feature):
    torch.manual_seed(107)
    config = tiny(**feature)
    report = audit_model_cost(config)
    assert report["zero_real_weight_allocation"] is True
    assert report["unknown_ops"] == {}
    assert report["forward_flops"] > 0 and report["backward_flops"] > 0
    model = ModularLM(config)
    ids = torch.arange(14).reshape(2, 7)
    assert_causal(model, ids)
    model.train()
    result = model(ids, ids.roll(-1, -1))
    result["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.blocks[-1].ffn.w_down.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kernel", [1, 4, 9])
def test_conv_swiglu_matches_left_padded_depthwise_reference(kernel):
    from tinyarch_lab.models.macro.moe import DenseFFN

    torch.manual_seed(109)
    layer = DenseFFN(tiny(ffn="conv_swiglu", conv_kernel_size=kernel))
    x = torch.randn(2, 7, 16, requires_grad=True)
    h = torch.nn.functional.silu(layer.w_gate(x)) * layer.w_up(x)
    expected = torch.zeros_like(h)
    for offset in range(kernel):
        lag = kernel - 1 - offset
        if lag < h.shape[1]:
            expected[:, lag:] += h[:, : h.shape[1] - lag] * layer.conv.weight[:, 0, offset]
    output, aux = layer(x)
    torch.testing.assert_close(output, layer.w_down(expected), atol=2e-7, rtol=2e-5)
    assert aux.item() == 0
    assert layer.conv.groups == layer.conv.in_channels == layer.conv.out_channels == 24
    output.square().sum().backward()
    assert layer.conv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("residual", ["prenorm", "block_attnres"])
def test_model_carving_gate_and_l1_gradients(residual):
    torch.manual_seed(113)
    model = ModularLM(tiny(carving_gates=True, carving_l1_coef=0.03, residual=residual))
    ids = torch.arange(14).reshape(2, 7)
    for block in model.blocks:
        torch.testing.assert_close(block.carving_weights, torch.full((2,), 0.95))
        with torch.no_grad():
            block.carving_weights.copy_(torch.tensor([0.25, 0.75]))
    result = model(ids, ids.roll(-1, -1))
    torch.testing.assert_close(result["aux_loss"], torch.tensor(0.03))
    result["aux_loss"].backward(retain_graph=True)
    for block in model.blocks:
        torch.testing.assert_close(block.carving_weights.grad, torch.full((2,), 0.015))
    model.zero_grad(set_to_none=True)
    result["ce_loss"].backward()
    for block in model.blocks:
        assert (block.carving_weights.grad.abs() > 0).all()
        assert torch.isfinite(block.carving_weights.grad).all()


def test_model_carving_clamped_zero_gates_remove_both_branches():
    from tinyarch_lab.models.lm import ModularBlock

    block = ModularBlock(tiny(carving_gates=True), 0, "mha", "nope")
    x = torch.randn(2, 7, 16, requires_grad=True)
    with torch.no_grad():
        block.carving_weights.fill_(-1)
    output, aux, _ = block(x)
    torch.testing.assert_close(output, x, atol=0, rtol=0)
    assert aux.item() == 0
    (output.square().sum() + aux).backward()
    torch.testing.assert_close(block.carving_weights.grad, torch.zeros(2))
    assert block.ffn.w_down.weight.grad.count_nonzero() == 0


@pytest.mark.parametrize("residual", ["prenorm", "block_attnres"])
@pytest.mark.parametrize("truncate", [0, 1, 2, 4, 6])
def test_tbptl_keeps_only_final_loop_gradients(residual, truncate):
    torch.manual_seed(127)
    config = tiny(
        loop_mode="fixed_recursive",
        loop_repeats=4,
        loop_truncate_bptt=truncate,
        loop_prelude_layers=0,
        loop_coda_layers=0,
        residual=residual,
        tie_embeddings=False,
    )
    model = ModularLM(config)
    activations = []

    def capture(module, args, output):
        output[0].retain_grad()
        activations.append(output[0])

    handles = [block.ffn.register_forward_hook(capture) for block in model.blocks]
    ids = torch.arange(14).reshape(2, 7)
    result = model(ids, ids.roll(-1, -1))
    result["loss"].backward()
    for handle in handles:
        handle.remove()
    assert len(activations) == 8
    cutoff = (4 - truncate) * 2 if 0 < truncate < 4 else 0
    for index, activation in enumerate(activations):
        if index < cutoff:
            assert activation.grad is None
        else:
            assert activation.grad is not None and activation.grad.abs().sum() > 0
    with torch.no_grad():
        reference = ModularLM(config.with_updates(loop_truncate_bptt=0))
        reference.load_state_dict(model.state_dict())
        torch.testing.assert_close(result["logits"], reference(ids)["logits"], atol=0, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 3, 16])
@pytest.mark.parametrize("beta_max", [0.5, 1.95])
@pytest.mark.parametrize("qk_norm", [False, True])
def test_stable_gdn2_fp32_chunk_recurrent_parity(chunk_size, beta_max, qk_norm):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    torch.manual_seed(131)
    config = tiny(mixer="stable_gdn2", pe="nope", chunk_size=chunk_size, beta_max=beta_max, qk_norm=qk_norm)
    mixer = LinearAttentionMixer(config, 0, "stable_gdn2")
    assert "stable_gdn2" not in mixer._SPECIAL
    x = torch.randn(2, 37, 16, requires_grad=True)
    prepared = mixer._prepare(x)
    initial = torch.randn(2, 2, 8, 8)
    recurrent, recurrent_state = mixer._recurrent(*prepared, initial_state=initial)
    chunkwise, chunkwise_state = mixer._chunkwise(*prepared, initial_state=initial)
    assert recurrent.dtype == chunkwise.dtype == torch.float32
    assert (chunkwise - recurrent).abs().max().item() < 1e-4
    assert (chunkwise_state - recurrent_state).abs().max().item() < 1e-4
    chunk_grad = torch.autograd.grad(chunkwise.square().sum(), x, retain_graph=True)[0]
    recurrent_grad = torch.autograd.grad(recurrent.square().sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(chunk_grad, recurrent_grad, atol=2e-5, rtol=2e-4)
    output_chunk = mixer(x, exec_mode="chunkwise")[0]
    output_recurrent = mixer(x, exec_mode="recurrent")[0]
    assert (output_chunk - output_recurrent).abs().max().item() < 1e-4
    q, k, _, _, beta, _ = prepared
    assert beta.min() >= 0 and beta.max() <= beta_max
    torch.testing.assert_close(q.norm(dim=-1), torch.ones_like(q[..., 0]))
    torch.testing.assert_close(k.norm(dim=-1), torch.ones_like(k[..., 0]))


@pytest.mark.parametrize("residual", ["prenorm", "block_attnres"])
def test_tbptl_recursive_prelude_and_coda_follow_actual_plan(residual):
    torch.manual_seed(137)
    model = ModularLM(
        tiny(
            n_layers=4,
            ffn="conv_swiglu",
            loop_mode="fixed_recursive",
            loop_repeats=4,
            loop_truncate_bptt=2,
            residual=residual,
        )
    )
    plan = model.loop.execution_plan()
    assert plan == [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
    activations = []

    def capture(module, args, output):
        output[0].retain_grad()
        activations.append(output[0])

    handles = [block.ffn.register_forward_hook(capture) for block in model.blocks]
    ids = torch.arange(14).reshape(2, 7)
    model(ids, ids.roll(-1, -1))["loss"].backward()
    for handle in handles:
        handle.remove()
    assert len(activations) == len(plan)
    for (layer, step), activation in zip(plan, activations):
        if step < 2 and layer >= model.config.loop_prelude_layers:
            assert activation.grad is None
        else:
            assert activation.grad is not None and activation.grad.abs().sum() > 0


def test_stable_gdn2_symmetric_erase_and_coherent_write_bound():
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    torch.manual_seed(139)
    mixer = LinearAttentionMixer(tiny(mixer="stable_gdn2", beta_max=1.95), 0, "stable_gdn2")
    k = torch.nn.functional.normalize(torch.randn(2, 2, 32, 8), dim=-1)
    j = torch.nn.functional.normalize(torch.randn_like(k), dim=-1)
    k[:, :, 0] = 0
    k[:, :, 0, 0] = 1
    j[:, :, 0] = 0
    j[:, :, 0, 1] = 1
    state = torch.zeros(2, 2, 8, 8)
    state[..., 0, 0] = 1
    values = torch.zeros_like(k)
    beta = torch.full((2, 2, 32, 1), 1.95)
    log_a = torch.full_like(beta, -1e-7)
    # Every actual recurrent transition must contract, even with independent j.
    for step in range(32):
        previous_norm = state.norm(dim=(-2, -1))
        sl = slice(step, step + 1)
        _, state = mixer._recurrent(
            k[:, :, sl], k[:, :, sl], values[:, :, sl], log_a[:, :, sl], beta[:, :, sl], j[:, :, sl], state
        )
        assert (state.norm(dim=(-2, -1)) <= previous_norm + 1e-6).all()

    length = 1024
    k = torch.zeros(1, 1, length, 8)
    k[..., 0] = 1
    j = torch.zeros_like(k)
    j[..., 1] = 1
    values = k.clone()
    beta = torch.full((1, 1, length, 1), 1.95)
    prefix_bound = torch.arange(1, length + 1, dtype=torch.float32).sqrt()
    # All writes align with the same state direction, including the zero-decay
    # limit; q=j reads its entire norm without duplicating the recurrence.
    for decay in (-1e-4, -1e-8, 0.0):
        output, state = mixer._recurrent(j, k, values, torch.full_like(beta, decay), beta, j)
        norms = output.norm(dim=-1).flatten()
        assert (norms <= prefix_bound + 2e-5).all()
        torch.testing.assert_close(norms[-1], state.norm(), atol=1e-6, rtol=1e-6)
        if decay == 0:
            assert state.count_nonzero() == 0
        else:
            assert norms[-1] > norms[0] > 0
