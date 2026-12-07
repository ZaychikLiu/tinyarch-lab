"""Batch D regression tests: MoE/MLA precision-sim, LM loops/H-Net, linear upgrades, compute accounting, and 7 frontier plugins."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from tinyarch_lab.diagnostics.hooks import DiagnosticsHookSession
from tinyarch_lab.diagnostics.lenses import probe_jacobian_lens, probe_logit_lens
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import MoEFFN, _is_plain_linear
from tinyarch_lab.models.mixers.attention import MLAMixer
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.plugins import build_plugin_model, discover_plugins, validate_plugin_contract
from tinyarch_lab.models.registry import PRESETS, build_model, get_preset
from tinyarch_lab.optim.precision import precision_sim_context
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

NEW_PLUGINS = (
    "ttt_e2e",
    "dlcm_concept_moe",
    "tidar_single_pass",
    "sla2_router",
    "tnt_atlas_memory",
    "zamba_shared_hybrid",
    "simplicial2_attn",
)


def _tiny_cfg(**updates) -> LMConfig:
    return LMConfig(
        vocab_size=32,
        seq_len=12,
        d_model=16,
        n_layers=4,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        chunk_size=4,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=4,
    ).with_updates(**updates)


def test_moe_is_plain_linear_and_mla_absorb_respect_precision_sim(monkeypatch):
    # 1. MoE: monkeypatching expert.forward keeps batched fast path, while
    #    wrapping w_up.forward (as precision_sim_context does) forces fallback.
    moe_cfg = _tiny_cfg(ffn="moe", n_layers=1)
    moe_model = build_model(moe_cfg).eval()
    router = next(m for m in moe_model.modules() if isinstance(m, MoEFFN))
    assert _is_plain_linear(router.experts[0].w_up)

    monkeypatch.setattr(router.experts[0], "forward", router.experts[0].forward)
    assert _is_plain_linear(router.experts[0].w_up)

    tokens = torch.randint(0, 32, (2, 4))
    with torch.no_grad():
        fp32_logits = moe_model(tokens)["logits"]
        with precision_sim_context(moe_model, "nvfp4"):
            assert not _is_plain_linear(router.experts[0].w_up)
            q_logits = moe_model(tokens)["logits"]
    assert not torch.allclose(fp32_logits, q_logits, atol=1e-6)

    # 2. MLA absorbed decode: precision_sim_context wraps k_up/v_up.forward and must not bypass them.
    mla_cfg = _tiny_cfg(
        mixer="mla",
        pe="nope",
        qk_norm=False,
        mla_qk_norm=False,
        mla_absorb_decode=True,
        rope_head_dim=0,
        n_layers=1,
    )
    mla_model = build_model(mla_cfg).eval()
    mla_mixer = next(m for m in mla_model.modules() if isinstance(m, MLAMixer))
    x1 = torch.randn(2, 1, 16)
    with torch.no_grad():
        out_fp32, _, _ = mla_mixer(x1)
        with precision_sim_context(mla_model, "nvfp4"):
            assert "forward" in mla_mixer.k_up.__dict__
            out_q, _, _ = mla_mixer(x1)
    assert not torch.allclose(out_fp32, out_q, atol=1e-6)


def test_olmicro_gdn_4_1_true_ratio_and_nope_and_presets_count():
    assert len(PRESETS) >= 298
    cfg5 = get_preset("olmicro_gdn_4_1", n_layers=5)
    assert cfg5.resolved_layer_mixers() == ("gdn", "gdn", "gdn", "gdn", "gqa")
    assert cfg5.resolved_layer_pes() == ("nope", "nope", "nope", "nope", "nope")
    cfg1 = get_preset("olmicro_gdn_4_1", n_layers=1)
    assert cfg1.resolved_layer_mixers() == ("gdn",)


@pytest.mark.parametrize("loop_mode", ["ouro", "mor", "ut_act", "circle", "benice", "huginn", "deq"])
def test_adaptive_loop_modes_expose_exits_halts_and_telemetry(loop_mode):
    cfg = _tiny_cfg(loop_mode=loop_mode, loop_repeats=3, n_layers=2, seq_len=6)
    model = ModularLM(cfg)
    ids = torch.randint(0, 32, (2, 6))
    out = model(ids, targets=ids.roll(-1, dims=1), collect_telemetry=True)
    assert "loop_exits" in out and len(out["loop_exits"]) >= 1
    assert "loop_halts" in out and len(out["loop_halts"]) == len(out["loop_exits"])
    for ex, hl in zip(out["loop_exits"], out["loop_halts"]):
        assert ex.shape == (2, 6, 16)
        assert hl.shape == (2, 6)
    tel = out["telemetry"]
    assert "loop_exit_count" in tel and isinstance(tel["loop_exit_count"], float)
    assert "loop_halt_prob_mean" in tel and 0.0 <= tel["loop_halt_prob_mean"] <= 1.0
    assert "loop_halt_prob_final" in tel and 0.0 <= tel["loop_halt_prob_final"] <= 1.0
    assert "loop_expected_steps" in tel and tel["loop_expected_steps"] >= 1.0
    out["loss"].backward()
    assert model.token_embedding.weight.grad is not None


def test_hnet_dynamic_boundary_routing_and_causality():
    cfg_default = _tiny_cfg(use_hnet_chunk=True, n_layers=4, seq_len=8)
    assert cfg_default.hnet_dynamic_boundary is False

    cfg_dyn = _tiny_cfg(use_hnet_chunk=True, hnet_dynamic_boundary=True, n_layers=4, seq_len=8)
    model = ModularLM(cfg_dyn).eval()
    ids = torch.randint(0, 32, (2, 8))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 5) % 32
    with torch.no_grad():
        out_a = model(ids)["logits"]
        out_b = model(changed)["logits"]
    torch.testing.assert_close(out_a[:, :4], out_b[:, :4], atol=1e-5, rtol=0)

    out = model(ids, targets=ids.roll(-1, dims=1))
    out["loss"].backward()
    assert model.hnet_gate.weight.grad is not None
    assert model.hnet_gate.weight.grad.abs().sum() > 0


def test_lmconfig_defaults_preserve_fingerprint():
    base = LMConfig()
    explicit_defaults = LMConfig(
        linear_qk_norm="default",
        linear_out_norm="default",
        linear_expand_v=1.0,
        titans_persistent_tokens=0,
        titans_variant="memory",
        rwkv7_full_gates=False,
        hnet_dynamic_boundary=False,
    )
    assert base.fingerprint == explicit_defaults.fingerprint
    assert base.to_dict() == explicit_defaults.to_dict()


@pytest.mark.parametrize("qk_norm", ["default", "l2", "rmsnorm", "none"])
@pytest.mark.parametrize("out_norm", ["default", "head_rmsnorm", "group_rmsnorm", "none"])
def test_linear_norm_and_expand_v_options(qk_norm, out_norm):
    cfg = _tiny_cfg(
        mixer="gdn",
        pe="nope",
        n_layers=1,
        seq_len=8,
        linear_qk_norm=qk_norm,
        linear_out_norm=out_norm,
        linear_expand_v=2.0,
    )
    model = ModularLM(cfg)
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, dims=1))
    assert torch.isfinite(out["logits"]).all()
    out["loss"].backward()
    assert model.blocks[0].mixer.v_proj.out_features == cfg.n_heads * int(cfg.head_dim * 2.0)


def test_titans_chunkwise_parity_initial_state_and_persistent_tokens():
    torch.manual_seed(17)
    cfg = _tiny_cfg(mixer="titans", pe="nope", n_layers=1, chunk_size=4, use_short_conv=False)
    mixer = LinearAttentionMixer(cfg, 0, "titans").eval()
    x = torch.randn(2, 10, 16)
    cy, _, ce = mixer.forward_chunkwise(x)
    ry, _, re = mixer.forward_recurrent(x)
    torch.testing.assert_close(cy, ry, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce["final_state"], re["final_state"], rtol=1e-4, atol=1e-4)

    # Continuation with (state, momentum) tuple
    x2 = torch.randn(2, 6, 16)
    cy2, _, ce2 = mixer.forward_chunkwise(x2, initial_state=ce["final_states"])
    ry2, _, re2 = mixer.forward_recurrent(x2, initial_state=re["final_states"])
    torch.testing.assert_close(cy2, ry2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce2["final_state"], re2["final_state"], rtol=1e-4, atol=1e-4)

    # Continuation with plain state tensor
    s_only = torch.randn(2, 2, 8, 8) * 0.1
    cy3, _, _ = mixer.forward_chunkwise(x2, initial_state=s_only)
    ry3, _, _ = mixer.forward_recurrent(x2, initial_state=s_only)
    torch.testing.assert_close(cy3, ry3, rtol=1e-4, atol=1e-4)

    # Persistent tokens + mag variant
    cfg_p = _tiny_cfg(
        mixer="titans",
        pe="nope",
        n_layers=2,
        titans_persistent_tokens=3,
        titans_variant="mag",
        seq_len=8,
    )
    model = ModularLM(cfg_p)
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, dims=1))
    assert out["logits"].shape == (2, 8, 32)
    out["loss"].backward()
    assert model.blocks[0].mixer.titans_persistent.grad is not None
    assert model.blocks[0].mixer.titans_persistent.grad.abs().sum() > 0


def test_rwkv7_full_gates_with_v_first_and_decode_parity():
    cfg = _tiny_cfg(
        mixer="rwkv7",
        pe="nope",
        n_layers=2,
        seq_len=8,
        residual="value_residual",
        rwkv7_full_gates=True,
    )
    model = ModularLM(cfg)
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, dims=1))
    assert torch.isfinite(out["logits"]).all()
    out["loss"].backward()
    m1 = model.blocks[1].mixer
    assert m1.rwkv7_mu.grad is not None and m1.rwkv7_mu.grad.abs().sum() > 0
    assert m1.rwkv7_v1.weight.grad is not None and m1.rwkv7_v1.weight.grad.abs().sum() > 0
    assert isinstance(m1.out_norm, torch.nn.GroupNorm)

    # Decode continuation parity
    m0 = model.blocks[0].mixer.eval()
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        full_y, _, _ = m0(x)
        _, _, pre_ext = m0(x[:, :-1])
        step_y, _, _ = m0(x[:, -1:], initial_state=pre_ext["final_states"])
    torch.testing.assert_close(step_y, full_y[:, -1:], rtol=1e-4, atol=1e-4)


def test_compute_sparse_attention_discount_and_state_quant():
    cfg_sparse = _tiny_cfg(
        mixer="dsa",
        n_layers=2,
        seq_len=16,
        sparse_block_size=2,
        sparse_topk=4,
        dsa_indexer_heads=2,
        dsa_indexer_dim=4,
    )
    audit_k4 = audit_model_cost(cfg_sparse)
    cfg_sparser = cfg_sparse.with_updates(sparse_topk=2)
    audit_k2 = audit_model_cost(cfg_sparser)

    assert audit_k4["sparse_discount_ratio"] > 0
    assert audit_k4["algorithmic_flops_per_token"] < audit_k4["executed_reference_flops_per_token"]
    assert audit_k4["sparse_attention_algorithmic_flops"] > audit_k2["sparse_attention_algorithmic_flops"] > 0
    assert audit_k4["sparse_kv_read_bytes_per_token"] == 2 * audit_k2["sparse_kv_read_bytes_per_token"]

    # Recurrent state quantization scaling
    cfg_lin = _tiny_cfg(mixer="gdn", pe="nope", n_layers=2, use_short_conv=False)
    s_none = audit_model_cost(cfg_lin.with_updates(recurrent_state_quant="none"))["fixed_state_bytes"]
    s_int8 = audit_model_cost(cfg_lin.with_updates(recurrent_state_quant="int8"))["fixed_state_bytes"]
    s_int4 = audit_model_cost(cfg_lin.with_updates(recurrent_state_quant="int4"))["fixed_state_bytes"]
    assert s_int8 == pytest.approx(s_none * 0.25)
    assert s_int4 == pytest.approx(s_none * 0.125)


@pytest.mark.parametrize("name", NEW_PLUGINS)
def test_new_frontier_plugins_contract_cost_and_fingerprint(name):
    discovered = discover_plugins()
    assert name in discovered
    verdict = validate_plugin_contract(name)
    assert verdict["shell"] and verdict["gradients"] and verdict["fake_tensor"] and verdict["causal"]
    cfg = get_preset(
        name,
        vocab_size=32,
        seq_len=8,
        d_model=32,
        n_heads=2,
        n_kv_heads=2,
        head_dim=16,
        d_ff=64,
        n_layers=4,
    )
    audit = audit_model_cost(cfg)
    assert audit["unknown_ops"] == {}
    assert audit["zero_real_weight_allocation"] is True
    assert audit["forward_flops_per_token"] > 0
    assert audit["backward_flops_per_token"] > 0
    fp = method_source_fingerprint(cfg)
    assert isinstance(fp, str) and len(fp) > 0


def test_new_plugins_specific_mechanisms():
    # TiDAR: draft logits, diff loss, and speculative acceptance
    tidar = build_plugin_model(
        "tidar_single_pass",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=2,
    )
    ids = torch.randint(0, 32, (2, 8))
    out = tidar(ids, targets=ids.roll(-1, dims=1))
    assert "draft_logits" in out and out["draft_logits"].shape == (2, 8, 32)
    assert "diff_loss" in out and torch.isfinite(out["diff_loss"])
    draft_toks = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    p_eq = torch.full((2, 4, 32), 1.0 / 32)
    p_tgt = torch.full((2, 5, 32), 1.0 / 32)
    n_acc, next_tok = tidar.speculative_accept(draft_toks, p_eq, p_tgt, uniform=torch.zeros(2, 4))
    assert torch.equal(n_acc, torch.tensor([4, 4]))
    assert next_tok.shape == (2,)

    # Zamba shared hybrid: shared_attn weights tied across invocations, LoRAs distinct
    zamba = build_plugin_model(
        "zamba_shared_hybrid",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=4,
    )
    assert len(zamba.lora_adapters) == 2
    assert zamba.lora_adapters[0] is not zamba.lora_adapters[1]
    z_out = zamba(ids, targets=ids.roll(-1, dims=1))
    z_out["loss"].backward()
    assert zamba.shared_attn.concat_proj.weight.grad is not None
    assert zamba.lora_adapters[0].q.a.weight.grad is not None
    assert zamba.lora_adapters[1].q.a.weight.grad is not None

    # DLCM ConceptMoE: middle layers are MoEFFN
    dlcm = build_plugin_model(
        "dlcm_concept_moe",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=4,
    )
    assert isinstance(dlcm.blocks[1].ffn, MoEFFN)
    assert isinstance(dlcm.blocks[2].ffn, MoEFFN)


def _backward_prefix_grad_max(model: torch.nn.Module, ids: torch.Tensor, k: int = 4) -> float:
    captured: list[torch.Tensor] = []

    def _hook(_mod, _args, output):
        emb = output.detach().requires_grad_(True)
        captured.append(emb)
        return emb

    handle = model.token_embedding.register_forward_hook(_hook)
    try:
        logits = model(ids)["logits"]
    finally:
        handle.remove()
    model.zero_grad(set_to_none=True)
    probe = logits[:, :k]
    torch.manual_seed(123)
    (probe * torch.randn_like(probe)).sum().backward()
    assert captured and captured[0].grad is not None
    return float(captured[0].grad[:, k:].abs().max().item())


def test_dlcm_and_hnet_dynamic_boundary_backward_causality_and_slot_masking():
    ids = torch.randint(0, 32, (2, 8))
    # 1. DLCM ConceptMoE backward causality + MoE slot masking.
    dlcm = build_plugin_model(
        "dlcm_concept_moe",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=4,
    ).eval()
    assert _backward_prefix_grad_max(dlcm, ids, k=4) <= 1e-6

    dlcm.train()
    dlcm.zero_grad(set_to_none=True)
    # Force at most 2 concepts (slots >= 2 must be masked out of MoEFFN dispatch).
    with torch.no_grad():
        dlcm.boundary_gate.weight.zero_()
        dlcm.boundary_gate.bias.fill_(-10.0)
    out = dlcm(ids, targets=ids.roll(-1, dims=1))
    out["loss"].backward()
    assert dlcm.boundary_gate.weight.grad is not None and dlcm.boundary_gate.weight.grad.abs().sum() > 0
    moe_block = dlcm.blocks[1].ffn
    assert isinstance(moe_block, MoEFFN)
    dispatch = moe_block.last_dispatch.reshape(2, 8, -1)
    assert torch.equal(dispatch[:, 1:], torch.zeros_like(dispatch[:, 1:]))

    # 2. H-Net dynamic boundary backward causality + gate gradient.
    cfg_dyn = _tiny_cfg(use_hnet_chunk=True, hnet_dynamic_boundary=True, n_layers=4, seq_len=8)
    hnet = ModularLM(cfg_dyn).eval()
    assert _backward_prefix_grad_max(hnet, ids, k=4) <= 1e-6
    hnet.zero_grad(set_to_none=True)
    hnet(ids, targets=ids.roll(-1, dims=1))["loss"].backward()
    assert hnet.hnet_gate.weight.grad is not None and hnet.hnet_gate.weight.grad.abs().sum() > 0


def test_ttt_e2e_batch_independence_and_adapt_layers_validation():
    model = build_plugin_model(
        "ttt_e2e",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=2,
    ).eval()
    torch.manual_seed(9)
    ids8 = torch.randint(0, 32, (8, 8))
    ids1 = ids8[:1]
    with torch.no_grad():
        logits1 = model(ids1)["logits"]
        logits8 = model(ids8)["logits"]
    torch.testing.assert_close(logits8[:1], logits1, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="adapt_layers"):
        get_preset("ttt_e2e", adapt_layers=2)


def test_tnt_atlas_zero_residual_produces_finite_gradients():
    model = build_plugin_model(
        "tnt_atlas_memory",
        vocab_size=32,
        seq_len=6,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=2,
    )
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "v_proj") and isinstance(m.v_proj, torch.nn.Linear):
                m.v_proj.weight.zero_()
    ids = torch.randint(0, 32, (2, 6))
    out = model(ids, targets=ids.roll(-1, dims=1))
    out["loss"].backward()
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_tidar_probes_monitors_and_no_retained_draft_graph():
    tidar = build_plugin_model(
        "tidar_single_pass",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=2,
    ).eval()
    ids = torch.randint(0, 32, (2, 8))
    out = tidar(ids, targets=ids.roll(-1, dims=1))
    assert tidar._last_draft_hidden is None
    assert tidar._draft_capture_box is None
    assert "draft_logits" in out

    llens = probe_logit_lens(tidar, ids, top_k=3)
    assert llens["num_slots"] == 2
    assert math.isfinite(llens["final_slot_kl_to_final"])

    jlens = probe_jacobian_lens(tidar, ids, position=-1, top_k=2, verify_finite_diff=True)
    assert jlens["num_slots"] == 2
    assert jlens["max_finite_diff_abs_err"] is not None and jlens["max_finite_diff_abs_err"] < 1e-2

    with DiagnosticsHookSession(tidar, include_extended_monitors=True) as sess:
        tidar(ids)
        summary = sess.summarize()
    assert "input_rms" in summary and "output_rms" in summary


def test_sla2_router_positive_scale_invariant():
    sla2 = build_plugin_model(
        "sla2_router",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        n_layers=1,
    )
    mixer = sla2.blocks[0].mixer
    torch.testing.assert_close(
        F.softplus(mixer.linear_scale),
        torch.ones_like(mixer.linear_scale),
        atol=1e-6,
        rtol=1e-6,
    )
    with torch.no_grad():
        mixer.linear_scale.fill_(-20.0)
    ids = torch.randint(0, 32, (2, 8))
    out = sla2(ids, targets=ids.roll(-1, dims=1))
    assert torch.isfinite(out["logits"]).all()
    out["loss"].backward()
    assert torch.isfinite(mixer.linear_scale.grad).all()


def test_moe_dynamic_quantile_succeeds_under_meta_device():
    cfg = _tiny_cfg(ffn="moe", moe_balance="dynamic_quantile", n_layers=1)
    with torch.device("meta"):
        model = ModularLM(cfg)
    assert model.blocks[0].ffn.dyn_threshold.device.type == "meta"
