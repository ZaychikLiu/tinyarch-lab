"""Tests for Dec 2026 frontier architecture mechanisms across all axes."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import MoEFFN, compute_frequency_tid2eid
from tinyarch_lab.models.macro.residual import DEPTH_MODES, HC_MODES, HyperConnectionRouter
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer
from tinyarch_lab.models.mixers.linear import (
    LinearAttentionMixer,
    context_parallel_gdn_chunkwise,
    linearize_softmax_to_gdn,
)
from tinyarch_lab.models.mixers.sparse import SPARSE_MIXER_TYPES, SparseAttentionMixer


def _base_cfg(**kwargs) -> LMConfig:
    defaults = dict(
        vocab_size=32,
        seq_len=12,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=24,
        chunk_size=4,
        sparse_block_size=4,
        sparse_topk=2,
        window_size=4,
        dsa_indexer_heads=2,
        dsa_indexer_dim=4,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=8,
        moe_latent_dim=8,
    )
    defaults.update(kwargs)
    return LMConfig(**defaults)


def _check_model_roundtrip(cfg: LMConfig) -> dict:
    torch.manual_seed(11)
    model = ModularLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    targets = ids.roll(-1, dims=1)
    out = model(ids, targets, collect_telemetry=True)
    assert out["logits"].shape == (2, cfg.seq_len, cfg.vocab_size)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.token_embedding.weight.grad.abs().sum() > 0

    params = list(model.parameters())
    groups = model.parameter_groups_by_role()
    grouped = [p for grp in groups.values() for p in grp]
    assert Counter(map(id, grouped)) == Counter(map(id, params))
    return out


# ---------------------------------------------------------------------------
# 1. Residual & Depth Extensions
# ---------------------------------------------------------------------------


def test_loom_hc_router_and_model():
    assert "loom_hc" in HC_MODES
    router = HyperConnectionRouter(16, n_streams=4, mode="loom_hc", loom_streams=6)
    assert router.n_streams == 6
    streams = torch.randn(2, 8, 6, 16, requires_grad=True)
    val, ctx = router.read(streams)
    assert val.shape == (2, 8, 16)
    out = router.write(streams, torch.randn(2, 8, 16), ctx)
    assert out.shape == (2, 8, 6, 16)
    out.sum().backward()
    assert streams.grad is not None and torch.isfinite(streams.grad).all()

    _check_model_roundtrip(_base_cfg(residual="loom_hc", hc_streams=4, loom_streams=6))


@pytest.mark.parametrize("residual", ["ldm", "temporal_residual"])
def test_depth_modes_ldm_and_temporal_residual(residual):
    assert residual in DEPTH_MODES
    _check_model_roundtrip(_base_cfg(residual=residual))


def test_temporal_residual_is_strictly_causal():
    torch.manual_seed(3)
    model = ModularLM(_base_cfg(residual="temporal_residual"))
    model.eval()
    ids = torch.randint(0, 32, (1, 12))
    ids_perturbed = ids.clone()
    ids_perturbed[:, 6:] = (ids_perturbed[:, 6:] + 7) % 32
    y1 = model(ids)["logits"]
    y2 = model(ids_perturbed)["logits"]
    torch.testing.assert_close(y1[:, :6], y2[:, :6], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Attention Extensions
# ---------------------------------------------------------------------------


def test_standard_attention_qkv_split_and_loom_drop_proj():
    cfg = _base_cfg(loom_drop_qkv_proj=False)
    mixer = StandardAttentionMixer(cfg, 0, "gqa", "rope")
    x = torch.randn(2, 8, 16, requires_grad=True)
    k_in = torch.randn(2, 8, 16, requires_grad=True)
    v_in = torch.randn(2, 8, 16, requires_grad=True)
    out, aux, _ = mixer(x, k_in=k_in, v_in=v_in)
    assert out.shape == (2, 8, 16) and aux == 0
    out.square().mean().backward()
    assert x.grad.abs().sum() > 0
    assert k_in.grad.abs().sum() > 0
    assert v_in.grad.abs().sum() > 0

    cfg_drop = _base_cfg(loom_drop_qkv_proj=True)
    mixer_drop = StandardAttentionMixer(cfg_drop, 0, "gqa", "rope")
    assert mixer_drop.q_proj is None and mixer_drop.k_proj is None and mixer_drop.v_proj is None
    _check_model_roundtrip(cfg_drop)


def test_attention_dynamic_sink_continuous_softmax_beta_scale_and_flashbias():
    _check_model_roundtrip(_base_cfg(dynamic_sink=True))
    _check_model_roundtrip(_base_cfg(continuous_softmax=True))
    out_beta = _check_model_roundtrip(_base_cfg(attn_beta_max_scale=2.0))
    assert "attn_tie_max_frac" in out_beta["telemetry"]["layer_0/step_0"]

    # Continuous softmax must preserve strict causality.
    model = ModularLM(_base_cfg(continuous_softmax=True))
    model.eval()
    ids = torch.randint(0, 32, (1, 12))
    ids_p = ids.clone()
    ids_p[:, 5:] = (ids_p[:, 5:] + 3) % 32
    torch.testing.assert_close(model(ids)["logits"][:, :5], model(ids_p)["logits"][:, :5], rtol=1e-5, atol=1e-5)

    # FlashBias absorb inside StandardAttentionMixer.
    fb_mixer = StandardAttentionMixer(_base_cfg(), 0, "gqa", "rope", use_flashbias=True)
    x = torch.randn(2, 8, 16, requires_grad=True)
    out, _, _ = fb_mixer(x)
    out.sum().backward()
    assert fb_mixer.flashbias_u.weight.grad.abs().sum() > 0
    assert fb_mixer.flashbias_v.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 3. Positional Encodings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pe", ["rirope", "hca_anchor", "repo", "selective_rope"])
def test_frontier_pe_modes_forward_backward(pe):
    _check_model_roundtrip(_base_cfg(pe=pe))
    if pe == "hca_anchor":
        _check_model_roundtrip(_base_cfg(pe=pe, use_qkvo_rope=True))


def test_repo_is_strictly_causal():
    model = ModularLM(_base_cfg(pe="repo"))
    model.eval()
    ids = torch.randint(0, 32, (1, 12))
    ids_p = ids.clone()
    ids_p[:, 6:] = (ids_p[:, 6:] + 5) % 32
    torch.testing.assert_close(model(ids)["logits"][:, :6], model(ids_p)["logits"][:, :6], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Linear / SSM / TTT Extensions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,extra_kw",
    [
        ("efla", {}),
        ("stable_gdn2", {"stable_gdn2_mode": "ellipsoid"}),
        ("hla2", {}),
        ("m2rnn", {}),
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 4, 16])
def test_frontier_linear_chunkwise_recurrent_fp32_parity(kind, extra_kw, chunk_size):
    torch.manual_seed(31)
    cfg = _base_cfg(mixer=kind, pe="nope", n_layers=1, chunk_size=chunk_size, **extra_kw)
    mixer = LinearAttentionMixer(cfg, 0, kind)
    x = torch.randn(2, 11, 16)
    cy, _, ce = mixer.forward_chunkwise(x)
    ry, _, re = mixer.forward_recurrent(x)
    torch.testing.assert_close(cy, ry, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce["final_state"], re["final_state"], rtol=1e-4, atol=1e-4)

    # Verify continuation parity with returned final_states (including conv buffers).
    x2 = torch.randn(2, 5, 16)
    cy2, _, ce2 = mixer.forward_chunkwise(x2, initial_state=ce["final_states"])
    ry2, _, re2 = mixer.forward_recurrent(x2, initial_state=re["final_states"])
    torch.testing.assert_close(cy2, ry2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce2["final_state"], re2["final_state"], rtol=1e-4, atol=1e-4)

    # Also verify raw non-zero initial_state parity without short conv.
    cfg_nc = _base_cfg(mixer=kind, pe="nope", n_layers=1, chunk_size=chunk_size, use_short_conv=False, **extra_kw)
    mixer_nc = LinearAttentionMixer(cfg_nc, 0, kind)
    if kind == "hla2":
        init_st = (torch.randn(2, 2, 8, 8) * 0.1, torch.randn(2, 2, 8, 8) * 0.1)
    else:
        init_st = torch.randn(2, 2, 8, 8) * 0.1
    cy3, _, ce3 = mixer_nc.forward_chunkwise(x, initial_state=init_st)
    ry3, _, re3 = mixer_nc.forward_recurrent(x, initial_state=init_st)
    torch.testing.assert_close(cy3, ry3, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce3["final_state"], re3["final_state"], rtol=1e-4, atol=1e-4)


def test_stable_gdn2_ellipsoid_contraction_and_model():
    cfg = _base_cfg(mixer="stable_gdn2", stable_gdn2_mode="ellipsoid", pe="nope")
    _check_model_roundtrip(cfg)

    mixer = LinearAttentionMixer(cfg, 0, "stable_gdn2")
    with torch.no_grad():
        mixer.ellipsoid_theta.normal_(mean=0.5, std=0.5)
    x = torch.randn(2, 7, 16)
    q, k, v, log_a, beta, j = mixer._prepare(x)
    d_metric = torch.nn.functional.softplus(mixer.ellipsoid_theta.float()) + cfg.norm_eps
    d_sqrt = d_metric.sqrt()[None, :, None, :]
    # Verify ellipsoid key norm: k^T D k == 1
    ell_norm_sq = (k.square() * d_metric[None, :, None, :]).sum(-1)
    torch.testing.assert_close(ell_norm_sq, torch.ones_like(ell_norm_sq), rtol=1e-4, atol=1e-4)
    # Verify ||lambda * D^{-1/2} (I - beta j k^T) D^{1/2}||_2 <= 1
    eye = torch.eye(8).expand(2, 2, 7, 8, 8)
    m = eye - beta.unsqueeze(-1) * j.unsqueeze(-1) * k.unsqueeze(-2)
    sim = (d_sqrt.reciprocal().unsqueeze(-1) * m * d_sqrt.unsqueeze(-2)) * log_a.exp().unsqueeze(-1)
    sigma_max = torch.linalg.matrix_norm(sim, ord=2).max().item()
    assert sigma_max <= 1.0 + 1e-4


@pytest.mark.parametrize("mixer_name", ["efla", "m2rnn", "hla2"])
def test_frontier_linear_models_end_to_end(mixer_name):
    _check_model_roundtrip(_base_cfg(mixer=mixer_name, pe="nope"))


def test_context_parallel_gdn_chunkwise_exact_equivalence():
    torch.manual_seed(41)
    cfg = _base_cfg(mixer="gdn", pe="nope", n_layers=1, chunk_size=8)
    mixer = LinearAttentionMixer(cfg, 0, "gdn")
    x = torch.randn(2, 25, 16, requires_grad=True)
    q, k, v, log_a, beta, j = mixer._prepare(x)
    init_s = torch.randn(2, 2, 8, 8) * 0.1

    full_y, full_s = mixer._chunkwise(q, k, v, log_a, beta, j, initial_state=init_s)
    for cp_ranks in (2, 3):
        cp_y, cp_s = context_parallel_gdn_chunkwise(
            mixer, q, k, v, log_a, beta, j, cp_ranks=cp_ranks, initial_state=init_s
        )
        torch.testing.assert_close(cp_y, full_y, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(cp_s, full_s, rtol=1e-4, atol=1e-4)


def test_linearize_softmax_to_gdn_and_state_quant_and_inplace_ttt():
    cfg_attn = _base_cfg(mixer="gqa", n_heads=4, n_kv_heads=2, head_dim=4, d_model=16)
    cfg_gdn = _base_cfg(mixer="gdn", n_heads=4, n_kv_heads=4, head_dim=4, d_model=16)
    attn = StandardAttentionMixer(cfg_attn, 0, "gqa", "rope")
    gdn = LinearAttentionMixer(cfg_gdn, 0, "gdn")
    linearize_softmax_to_gdn(attn, gdn)
    torch.testing.assert_close(gdn.q_proj.weight, attn.q_proj.weight)
    torch.testing.assert_close(gdn.out_proj.weight, attn.out_proj.weight)
    x = torch.randn(2, 8, 16)
    y, _, _ = gdn(x)
    assert torch.isfinite(y).all()

    for qmode in ("int8", "int4"):
        _check_model_roundtrip(_base_cfg(mixer="gdn", pe="nope", recurrent_state_quant=qmode))
        _check_model_roundtrip(_base_cfg(mixer="kda", pe="nope", recurrent_state_quant=qmode))

    # In-place TTT reusing out_proj weights
    ttt_mixer = LinearAttentionMixer(_base_cfg(mixer="ttt_linear", pe="nope"), 0, "ttt_linear", inplace_ttt=True)
    xt = torch.randn(2, 8, 16, requires_grad=True)
    yt, _, _ = ttt_mixer(xt)
    yt.square().mean().backward()
    assert ttt_mixer.out_proj.weight.grad is not None and ttt_mixer.out_proj.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 5. Sparse Attention
# ---------------------------------------------------------------------------


def test_cumulant_sparse_and_dsa_indexer_activation():
    assert "cumulant_sparse" in SPARSE_MIXER_TYPES
    model = ModularLM(_base_cfg(mixer="cumulant_sparse"))
    assert isinstance(model.blocks[0].mixer, SparseAttentionMixer)
    _check_model_roundtrip(_base_cfg(mixer="cumulant_sparse"))

    # Existing csa2 stays on StandardAttentionMixer.
    model_csa2 = ModularLM(_base_cfg(mixer="csa2"))
    assert isinstance(model_csa2.blocks[0].mixer, StandardAttentionMixer)

    # DSA indexer activation ablation
    _check_model_roundtrip(_base_cfg(mixer="dsa", dsa_indexer_activation="relu"))
    _check_model_roundtrip(_base_cfg(mixer="dsa", dsa_indexer_activation="linear"))


# ---------------------------------------------------------------------------
# 6. MoE Extensions
# ---------------------------------------------------------------------------


def test_moe_extensions_and_frequency_tid2eid():
    # Causal histogram MQB
    cfg_mqb = _base_cfg(ffn="moe", moe_balance="mqb", moe_mqb_histogram_bins=16)
    _check_model_roundtrip(cfg_mqb)
    m_mqb = ModularLM(cfg_mqb)
    m_mqb.eval()
    ids = torch.randint(0, 32, (1, 12))
    ids_p = ids.clone()
    ids_p[:, 6:] = (ids_p[:, 6:] + 9) % 32
    torch.testing.assert_close(m_mqb(ids)["logits"][:, :6], m_mqb(ids_p)["logits"][:, :6], rtol=1e-5, atol=1e-5)

    # Dynamic quantile routing + EMA dual update
    cfg_dq = _base_cfg(ffn="moe", moe_balance="dynamic_quantile")
    _check_model_roundtrip(cfg_dq)
    m_dq = ModularLM(cfg_dq)
    before = float(m_dq.blocks[0].ffn.dyn_threshold.item())
    out_dq = m_dq(ids, ids.roll(-1, dims=1))
    out_dq["loss"].backward()
    m_dq.update_moe_biases()
    assert torch.isfinite(m_dq.blocks[0].ffn.dyn_threshold)
    assert isinstance(before, float)

    # Gate-up concat
    _check_model_roundtrip(_base_cfg(ffn="moe", moe_router_gate_up_concat=True))

    # Gate norm modes
    for mode in ("none", "pre_softmax", "post_topk", "sigmoid_norm"):
        _check_model_roundtrip(_base_cfg(ffn="moe", moe_gate_norm_mode=mode, moe_renorm=False))

    # Multi-head latent MoE
    out_mh = _check_model_roundtrip(_base_cfg(ffn="latent_moe", moe_multihead_latent_heads=2, moe_latent_dim=8))
    assert out_mh["logits"].shape == (2, 12, 32)
    m_mh = ModularLM(_base_cfg(ffn="latent_moe", moe_multihead_latent_heads=2, moe_latent_dim=8))
    counts = m_mh.count_params()
    assert counts["active"] < counts["total"]

    # Frequency-ordered tid2eid
    freqs = torch.tensor([100.0, 80.0, 60.0, 40.0, 20.0, 10.0, 5.0, 1.0])
    tid2eid = compute_frequency_tid2eid(freqs, num_experts=4, top_k=2, layer_idx=1)
    assert tid2eid.shape == (8, 2)
    assert torch.equal(tid2eid, compute_frequency_tid2eid(freqs, num_experts=4, top_k=2, layer_idx=1))
    # Every token gets distinct experts across top_k slots.
    assert (tid2eid[:, 0] != tid2eid[:, 1]).all()
    moe_mod = MoEFFN(_base_cfg(ffn="moe", moe_balance="hash", vocab_size=8, moe_num_experts=4, moe_top_k=2), 1)
    moe_mod.set_frequency_tid2eid(freqs)
    assert torch.equal(moe_mod.tid2eid, tid2eid)


# ---------------------------------------------------------------------------
# 7. Norms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["dyisru", "siamese_norm", "group_rmsnorm"])
def test_frontier_norms_end_to_end(norm):
    _check_model_roundtrip(_base_cfg(norm=norm, norm_group_size=8))
    _check_model_roundtrip(_base_cfg(norm=norm, norm_group_size=64))
