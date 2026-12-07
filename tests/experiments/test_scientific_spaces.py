"""CPU mechanism oracles for v0.4; these are not training-quality claims."""

import copy
import json

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from tinyarch_lab.losses import apply_softcap, compute_lm_loss, entmax_probs
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import PRESETS, build_model
from tinyarch_lab.protocol.compute import audit_model_cost


def tiny(**updates):
    return LMConfig(
        vocab_size=16, seq_len=6, d_model=8, n_heads=2, n_kv_heads=2, head_dim=4, n_layers=2, d_ff=12
    ).with_updates(**updates)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize(
    "updates",
    [
        {"lm_loss_mode": "spherical", "lm_loss_alpha": 1.0},
        {"lm_loss_mode": "spherical", "lm_loss_alpha": float("nan")},
        {"lm_loss_mode": "tsallis_fy", "lm_loss_alpha": 1.0},
        {"lm_loss_mode": "tsallis_fy", "lm_loss_alpha": 2.1},
        {"lm_loss_mode": "renyi", "lm_loss_alpha": 0.0},
        {"lm_loss_mode": "renyi", "lm_loss_alpha": 1.0},
        {"lm_loss_mode": "unknown"},
        {"softcap_mode": "unknown"},
        {"stable_gdn2_mode": "unknown"},
        {"situ_beta1": 0.0},
        {"situ_beta2": -1.0},
        {"paired_heads": True, "n_heads": 1, "n_kv_heads": 1},
    ],
)
def test_v04_config_rejects_invalid_settings(updates):
    with pytest.raises(ValueError):
        tiny(**updates).validate()


SCORES = [("cross_entropy", 1.5), ("spherical", 2.0), ("renyi", 0.5), ("tsallis_fy", 1.5)]


@pytest.mark.parametrize("mode,alpha", SCORES)
def test_scoring_rules_gradcheck_properness_and_fake(mode, alpha):
    z = (torch.randn(3, 3, dtype=torch.double) * 0.15).requires_grad_()
    y = torch.arange(3)
    # Alternative objectives explicitly accumulate FP32; finite differences
    # must be larger than FP32 rounding while still resolving derivatives.
    assert torch.autograd.gradcheck(
        lambda x: compute_lm_loss(x, y, mode=mode, alpha=alpha), (z,), eps=1e-3, atol=3e-4, rtol=3e-3
    )
    p = torch.tensor([0.15, 0.25, 0.6])
    risks = []
    for q in (p, torch.tensor([0.3, 0.3, 0.4]), p.flip(0), torch.ones(3) / 3):
        logits = q.pow(alpha - 1) / (alpha - 1) if mode == "tsallis_fy" else q.log()
        risks.append((p * compute_lm_loss(logits.expand(3, -1), y, mode=mode, alpha=alpha, reduction="none")).sum())
    assert all(risk > risks[0] for risk in risks[1:])
    with FakeTensorMode():
        fake = torch.randn(3, 3, requires_grad=True)
        loss = compute_lm_loss(fake, torch.arange(3), mode=mode, alpha=alpha)
        loss.backward()
        assert loss.shape == () and fake.grad.shape == fake.shape
    assert audit_model_cost(tiny(lm_loss_mode=mode, lm_loss_alpha=alpha))["unknown_ops"] == {}


@pytest.mark.parametrize("mode,alpha", SCORES[1:])
def test_alternative_scores_ignore_indices(mode, alpha):
    logits = torch.randn(3, 4, requires_grad=True)
    targets = torch.tensor([1, -100, 2])
    loss = compute_lm_loss(logits, targets, mode=mode, alpha=alpha, reduction="none")
    assert loss[1] == 0
    loss.sum().backward()
    assert torch.equal(logits.grad[1], torch.zeros(4))
    zero = compute_lm_loss(logits, torch.full((3,), -100), mode=mode, alpha=alpha)
    assert zero == 0 and torch.isfinite(zero)


def test_tsallis_gradient_is_entmax_minus_target():
    logits = torch.randn(4, 5, requires_grad=True)
    targets = torch.tensor([0, 1, 3, 4])
    loss = compute_lm_loss(logits, targets, mode="tsallis_fy", reduction="sum")
    (grad,) = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(grad, entmax_probs(logits.detach()) - F.one_hot(targets, 5), atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["isru", "tanh"])
def test_softcap_is_odd_bounded_and_has_finite_gradients(mode):
    x = torch.tensor([-100.0, -3.0, 0.0, 3.0, 100.0], requires_grad=True)
    y = apply_softcap(x, 3.0, mode)
    assert y.abs().max() <= 3
    torch.testing.assert_close(y, -y.flip(0))
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad >= 0).all()


def test_half_truncated_rope_preserves_trailing_pairs_and_offsets():
    from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb

    rope = RotaryEmbedding(8, base=1024, half_truncated=True)
    cos, sin = rope(6, offset=7)
    assert torch.equal(cos[:, 4:], torch.ones(6, 4))
    assert torch.equal(sin[:, 4:], torch.zeros(6, 4))
    all_cos, all_sin = rope(13)
    torch.testing.assert_close(cos, all_cos[7:])
    torch.testing.assert_close(sin, all_sin[7:])
    x = torch.randn(1, 2, 6, 8)
    out = apply_rotary_emb(x, cos, sin)
    torch.testing.assert_close(out[..., 4:], x[..., 4:], atol=0, rtol=0)


def test_partial_key_offset_shifts_only_tail():
    model = build_model(tiny(key_offset=False, pe="nope"))
    layer = model.blocks[0].mixer
    shifted = copy.deepcopy(layer)
    shifted.config = layer.config.with_updates(key_offset=True)
    x = torch.randn(1, 6, 8)
    q, k, v = layer._project(x)
    sq, sk, sv = shifted._project(x)
    torch.testing.assert_close(q, sq)
    torch.testing.assert_close(v, sv)
    torch.testing.assert_close(k[..., :2], sk[..., :2])
    torch.testing.assert_close(k[..., :-1, 2:], sk[..., 1:, 2:])
    assert torch.equal(sk[..., 0, 2:], torch.zeros_like(sk[..., 0, 2:]))


@pytest.mark.parametrize(
    "layers,expected", [(4, [True, False, False, True]), (8, [True] * 3 + [False] * 2 + [True] * 3)]
)
def test_ends_value_embeddings_omit_middle_parameters(layers, expected):
    model = build_model(tiny(n_layers=layers, use_value_embed=True, value_embed_pattern="ends"))
    assert [block.mixer.value_embed is not None for block in model.blocks] == expected
    assert sum("value_embed.weight" in name for name, _ in model.named_parameters()) == sum(expected)


@pytest.mark.parametrize("mode", ["d_clamp", "j_proj"])
def test_stable_gdn2_step_contraction_and_recurrent_parity(mode):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    layer = LinearAttentionMixer(tiny(use_short_conv=False, stable_gdn2_mode=mode, chunk_size=2), 0, "stable_gdn2")
    x = torch.randn(2, 6, 8, requires_grad=True)
    prepared = layer._prepare(x)
    q, k, v, log_a, beta, j = prepared
    transition = log_a.exp().unsqueeze(-1) * (torch.eye(4) - beta.unsqueeze(-1) * j.unsqueeze(-1) * k.unsqueeze(-2))
    assert torch.linalg.matrix_norm(transition, ord=2).max() <= 1 + 1e-5
    recurrent, state = layer._recurrent(*prepared)
    chunk, chunk_state = layer._chunkwise(*prepared)
    torch.testing.assert_close(recurrent, chunk, atol=1e-4, rtol=0)
    torch.testing.assert_close(state, chunk_state, atol=1e-4, rtol=0)
    if mode == "j_proj":
        raw = F.normalize(layer.j_proj(x).reshape(2, 6, 2, 4).transpose(1, 2), dim=-1)
        original = (beta * raw * k).sum(-1)
        feasible = (1 - original).abs() <= log_a.exp().squeeze(-1).reciprocal()
        assert feasible.any()
        torch.testing.assert_close((beta * j * k).sum(-1)[feasible], original[feasible], atol=1e-5, rtol=0)
    chunk.square().sum().backward()
    assert torch.isfinite(x.grad).all()


def test_situ_hidden_bound_against_aligned_swiglu():
    from tinyarch_lab.models.macro.moe import DenseFFN

    outputs = {}
    for kind in ("situ_glu", "swiglu"):
        layer = DenseFFN(tiny(ffn=kind))
        with torch.no_grad():
            for p in layer.parameters():
                p.zero_()
            layer.w_gate.weight[0, 0] = layer.w_up.weight[0, 0] = layer.w_down.weight[0, 0] = 1
        x = torch.zeros(1, 6, 8)
        x[..., 0] = torch.tensor([-100.0, -16.0, -1.0, 1.0, 16.0, 100.0])
        x.requires_grad_()
        out, _ = layer(x)
        outputs[kind] = out.detach()
        out.sum().backward()
        assert torch.isfinite(x.grad).all()
    assert outputs["situ_glu"].abs().max() <= 100 + 1e-5
    assert outputs["swiglu"].abs().max() > 1000


def test_latent_moe_normalizes_combined_latent_before_up_projection():
    from tinyarch_lab.models.macro.moe import LatentMoE

    layer = LatentMoE(
        tiny(
            ffn="latent_moe",
            moe_latent_dim=4,
            moe_expert_dim=8,
            moe_num_experts=4,
            moe_top_k=2,
            moe_num_shared=0,
            moe_bottleneck_norm=True,
            moe_renorm=False,
            moe_balance="aux_loss",
        ),
        0,
    )
    x = torch.randn(1, 6, 8)
    seen = {}
    handles = [
        layer.bottleneck_norm.register_forward_pre_hook(lambda m, args: seen.update(combined=args[0].detach())),
        layer.out_proj.register_forward_pre_hook(lambda m, args: seen.update(up_input=args[0].detach())),
    ]
    out, aux = layer(x)
    for handle in handles:
        handle.remove()
    flat = x.reshape(-1, 8)
    latent = layer.in_proj(flat)
    scores = layer.router(flat).float().softmax(-1)
    selected, indices = scores.topk(2, dim=-1)
    expected_dispatch = torch.zeros_like(scores).scatter(-1, indices, selected)
    torch.testing.assert_close(layer.last_dispatch, expected_dispatch)
    assert (layer.last_dispatch.sum(-1) < 1).all()
    combined = sum(
        expert(latent.reshape(1, 6, 4))[0].reshape(-1, 4) * expected_dispatch[:, i : i + 1]
        for i, expert in enumerate(layer.experts)
    )
    torch.testing.assert_close(seen["combined"], combined)
    torch.testing.assert_close(seen["up_input"], layer.bottleneck_norm(combined))
    (out.square().sum() + aux).backward()
    assert torch.isfinite(layer.router.weight.grad).all() and layer.router.weight.grad.norm() > 0


def test_mudd_zero_initialization_is_latest_state_identity():
    from tinyarch_lab.models.macro.residual import DepthResidualAggregator

    layer = DepthResidualAggregator(tiny(residual="mudd"), max_sources=5)
    sources = [torch.randn(1, 6, 8, requires_grad=True) for _ in range(3)]
    out = layer(sources)
    torch.testing.assert_close(out, sources[-1], atol=0, rtol=0)
    out.square().sum().backward()
    for p in (layer.mudd_proj.weight, layer.mudd_bias):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_stiefel_square_dual_and_tall_qr_fast_path(monkeypatch):
    import tinyarch_lab.optim.optimizers as optim

    w = torch.linalg.qr(torch.randn(8, 8)).Q
    g = torch.randn_like(w)
    analytic = optim.stiefel_tangent_projection_analytic(w, g)
    dual = optim.stiefel_tangent_projection(w, g, tol=1e-6)
    torch.testing.assert_close(analytic, dual, atol=1e-4, rtol=0)
    w = torch.linalg.qr(torch.randn(40, 4)).Q
    g = torch.randn_like(w)
    original = optim.msign
    shapes = []

    def recording_sign(matrix, **kwargs):
        shapes.append(matrix.shape)
        return original(matrix, **kwargs)

    monkeypatch.setattr(optim, "msign", recording_sign)
    reduced = optim.stiefel_tangent_projection_analytic(w, g, use_qr=True)
    assert shapes == [torch.Size([8, 8])]
    full = optim.stiefel_tangent_projection_analytic(w, g, use_qr=False)
    torch.testing.assert_close(reduced, full, atol=1e-5, rtol=0)
    assert (w.T @ reduced + reduced.T @ w).abs().max() < 1e-5
    assert torch.linalg.matrix_norm(reduced, ord=2) <= 1 + 1e-5
    for lr in (0.0, 0.1, 1.0):
        retracted = optim.stiefel_retract(w, reduced, lr)
        torch.testing.assert_close(retracted.T @ retracted, torch.eye(4), atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", ["anvil_hybrid", "streaming_muon"])
def test_new_optimizers_take_mup_steps_and_have_compute_cost(name):
    from tinyarch_lab.scaling.mup import apply_mup_scaling

    cfg = tiny()
    model, optimizer = apply_mup_scaling(build_model(cfg), base_width=8, optimizer_name=name)
    ids = torch.arange(6)[None]
    before = model.blocks[0].mixer.q_proj.weight.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        model(ids, targets=ids)["loss"].backward()
        optimizer.step()
    assert not torch.equal(before, model.blocks[0].mixer.q_proj.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert audit_model_cost(cfg)["optimizer_flops_by_name"][name] > 0


NEW_PRESETS = [
    "k3",
    "stable_gdn2_dclamp",
    "stable_gdn2_jproj",
    "moe_no_renorm",
    "half_trunc_rope_gqa",
    "isru_softcap_gqa",
    "paired_head_gqa",
    "situ_glu_gqa",
    "tsallis_fy_gqa",
    "mudd_gqa",
    "nanogpt_speedrun",
]


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_all_new_presets_forward_backward_causality_and_cost(name):
    cfg = PRESETS[name].with_updates(
        vocab_size=16,
        seq_len=6,
        d_model=8,
        n_heads=2,
        n_kv_heads=2,
        head_dim=4,
        n_layers=2,
        d_ff=12,
        moe_latent_dim=4,
        moe_expert_dim=8,
        chunk_size=2,
    )
    model = build_model(cfg).eval()
    ids = torch.arange(6)[None]
    changed = ids.clone()
    changed[:, 3:] = 12
    out = model(ids, targets=ids)
    torch.testing.assert_close(out["logits"][:, :3], model(changed)["logits"][:, :3], atol=1e-5, rtol=0)
    out["loss"].backward()
    assert model.token_embedding.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    report = audit_model_cost(cfg)
    assert report["unknown_ops"] == {} and report["zero_real_weight_allocation"]


@pytest.mark.parametrize(
    "lab_id",
    [
        "gdn2_spectral_clamp_vs_jproj",
        "stiefel_analytic_msign_vs_lbfgs",
        "situ_glu_vs_swiglu_alignment",
        "moegate_renorm_and_scoring_rules",
    ],
)
def test_new_labs_are_verified_finite_and_repeatable(lab_id):
    from tinyarch_lab.experiments.conjectures import run_conjecture

    first = run_conjecture(lab_id, fast=True, seed=42)
    second = run_conjecture(lab_id, fast=True, seed=42)
    assert {k: v for k, v in first.items() if k != "elapsed_seconds"} == {
        k: v for k, v in second.items() if k != "elapsed_seconds"
    }
    json.dumps(first, allow_nan=False)
    assert first["verdict"] == "verified"
    assert first["metrics"]["checks"] and all(first["metrics"]["checks"].values())


@pytest.mark.parametrize(
    "updates",
    [
        {"lm_loss_mode": "cross_entropy", "lm_loss_alpha": 0.0},
        {"lm_loss_mode": "spherical", "lm_loss_alpha": 1.000001},
        {"lm_loss_mode": "spherical", "lm_loss_alpha": 3.0},
        {"lm_loss_mode": "tsallis_fy", "lm_loss_alpha": 1.000001},
        {"lm_loss_mode": "tsallis_fy", "lm_loss_alpha": 2.0},
        {"lm_loss_mode": "renyi", "lm_loss_alpha": 0.000001},
        {"lm_loss_mode": "renyi", "lm_loss_alpha": 0.999999},
        {"situ_beta1": 0.000001, "situ_beta2": 0.000001},
        {"paired_heads": True},
        {"softcap_mode": "isru"},
        {"stable_gdn2_mode": "d_clamp"},
        {"stable_gdn2_mode": "j_proj"},
        {"value_embed_pattern": "ends"},
    ],
)
def test_v04_config_accepts_valid_boundaries(updates):
    cfg = tiny(**updates)
    cfg.validate()
    restored = LMConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    restored.validate()
    assert restored.to_dict() == cfg.to_dict()


def test_v04_field_defaults_and_nondefault_json_roundtrip():
    defaults = dict(
        softcap_mode="tanh",
        lm_loss_mode="cross_entropy",
        lm_loss_alpha=1.5,
        stable_gdn2_mode="symmetric",
        key_offset=False,
        paired_heads=False,
        value_embed_pattern="all",
        situ_beta1=4.0,
        situ_beta2=25.0,
        moe_bottleneck_norm=False,
        moe_renorm=True,
    )
    cfg = tiny()
    assert {key: getattr(cfg, key) for key in defaults} == defaults
    changed = dict(
        softcap_mode="isru",
        lm_loss_mode="renyi",
        lm_loss_alpha=0.25,
        stable_gdn2_mode="j_proj",
        key_offset=True,
        paired_heads=True,
        value_embed_pattern="ends",
        situ_beta1=2.0,
        situ_beta2=12.0,
        moe_bottleneck_norm=True,
        moe_renorm=False,
    )
    cfg = cfg.with_updates(**changed)
    restored = LMConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    restored.validate()
    assert {key: getattr(restored, key) for key in changed} == changed
    assert restored.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("name", ["anvil_hybrid", "streaming_muon"])
@pytest.mark.parametrize("nesterov,scale_mode", [(True, "moonlight"), (False, "spectral_mup")])
def test_optimizer_wrapper_matches_direct_multistep_parameters_and_state(name, nesterov, scale_mode):
    from tinyarch_lab.optim.optimizers import Anvil, StreamingMuon, build_optimizer

    model = build_model(tiny())
    kwargs = dict(lr=0.007, weight_decay=0.03, momentum=0.7, nesterov=nesterov, scale_mode=scale_mode)
    if name == "anvil_hybrid":
        # Cross the slow-rail engagement boundary, with nondefault rail rates.
        kwargs.update(fast_beta=0.6, slow_beta=0.9, fast_weight=0.3, engage_step=2)
        cls = Anvil
    else:
        # A truncated cached subspace exercises persistence across updates.
        kwargs.update(subspace_rank=2)
        cls = StreamingMuon
    wrapper = build_optimizer(model, name, **kwargs)
    matrix_optimizer = next(opt for opt in wrapper.optimizers if isinstance(opt, cls))
    matrix = [p for group in matrix_optimizer.param_groups for p in group["params"]]
    assert matrix and any(p.shape[0] != p.shape[1] for p in matrix)
    copies = [torch.nn.Parameter(p.detach().clone()) for p in matrix]
    direct = cls(copies, **kwargs)
    for step in range(4):
        for index, (p, q) in enumerate(zip(matrix, copies)):
            # Missing gradients must leave both parameters and cached state alone.
            gradient = None if step == 2 and index == 0 else torch.randn_like(p)
            p.grad = gradient
            q.grad = None if gradient is None else gradient.clone()
        rng = torch.get_rng_state()
        wrapper.step()
        wrapper_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        direct.step()
        assert torch.equal(torch.get_rng_state(), wrapper_rng)
        for p, q in zip(matrix, copies):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            actual, expected = matrix_optimizer.state[p], direct.state[q]
            assert actual.keys() == expected.keys()
            for key in actual:
                if isinstance(actual[key], torch.Tensor):
                    torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
                else:
                    assert actual[key] == expected[key]
    if name == "anvil_hybrid":
        assert matrix_optimizer.state[matrix[0]]["step"] == 3
        assert matrix_optimizer.state[matrix[-1]]["step"] == 4
        assert set(matrix_optimizer.state[matrix[0]]) == {"step", "fast", "slow"}
    else:
        state = matrix_optimizer.state[matrix[0]]
        assert set(state) == {"momentum_buffer", "V"}
        assert state["V"].shape[-1] == 2


@pytest.mark.parametrize(
    "updates",
    [
        {"key_offset": True},
        {"paired_heads": True},
        {"key_offset": True, "paired_heads": True},
    ],
)
def test_attention_modifiers_preserve_causal_prefix(updates):
    model = build_model(tiny(**updates)).eval()
    tokens = torch.arange(6)[None]
    changed = tokens.clone()
    changed[:, 3:] = torch.tensor([12, 14, 9])
    original = model(tokens)["logits"]
    altered = model(changed)["logits"]
    torch.testing.assert_close(original[:, :3], altered[:, :3], atol=1e-5, rtol=0)
    assert not torch.allclose(original[:, 3:], altered[:, 3:])
