"""Comprehensive v0.6.0 rigor, audit-fix regressions, KV-cache decode parity, and resume determinism tests."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tinyarch_lab.backends.kernels import dispatch_attention
from tinyarch_lab.backends.tpu_xla import build_tpu_plan, shard_tensor
from tinyarch_lab.checks.public import check_public_repo, scan_text
from tinyarch_lab.data.diagnostics import MDS6_AXES, run_mds6_diagnostics
from tinyarch_lab.data.pipeline import WeightedMixtureDataset
from tinyarch_lab.data.tokenizer import audit_tokenizer
from tinyarch_lab.dlm.diffusion import MaskedDiffusionLM
from tinyarch_lab.gym.packaging import package_candidate
from tinyarch_lab.gym.sandbox import ExecutionSandbox
from tinyarch_lab.gym.server import GymController
from tinyarch_lab.inference.decoding import BoundedPrefixCacheSimulator
from tinyarch_lab.models import PRESETS, build_model, get_preset
from tinyarch_lab.models.mixers.attention import (
    HySparse2Mixer,
    MLAMixer,
    StandardAttentionMixer,
    TPAMixer,
    _heads,
    apply_rotary_emb,
)
from tinyarch_lab.models.mixers.hybrid import HymbaMixer
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer
from tinyarch_lab.models.plugins import build_plugin_model, discover_plugins
from tinyarch_lab.optim.optimizers import (
    SUPPORTED_OPTIMIZERS,
    HyperballOptimizer,
    MuonH,
    ScheduleFreeAdamW,
    build_optimizer,
)
from tinyarch_lab.optim.precision import quantize_kv_cache
from tinyarch_lab.optim.telemetry import SpikeForensicsTracker
from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.protocol.fairness import FAIRNESS_SCHEMA, evaluate_fairness_ledger
from tinyarch_lab.protocol.spec import PROTOCOLS
from tinyarch_lab.runtime.checkpoint import load_checkpoint, save_checkpoint
from tinyarch_lab.scaling.mup import apply_mup_scaling
from tinyarch_lab.systems.roofline import analyze_lm_config_systems
from tinyarch_lab.systems.serving import simulate_chunked_goodput

ROOT = Path(__file__).resolve().parents[2]

NEW_V06_PRESETS = (
    "hydra",
    "canon_depth_lab",
    "ngram_canon_attnres",
    "sconv_out",
    "sconv_dynamic_out",
    "ihc",
    "gdn_hybrid_swa512",
    "gdn_hybrid_1_1",
    "pko_gqa",
    "grug_moe",
    "grug_moe_hc",
    "grug_moe_mhc",
    "grug_moe_simplehc",
    "grug_moe_ihc",
)

NEW_V06_PLUGINS = (
    "hydra",
    "canon_depth_lab",
    "ngram_canon_attnres",
    "sconv_out",
    "sconv_dynamic_out",
    "mla_qknorm",
    "mla_nope_qknorm",
    "ihc",
)

CAL_SHAPE = dict(
    vocab_size=32,
    seq_len=8,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ff=128,
    n_layers=4,
    kv_lora_rank=16,
    q_lora_rank=16,
    rope_head_dim=8,
    moe_num_experts=4,
    moe_top_k=2,
    moe_expert_dim=32,
    moe_latent_dim=32,
    chunk_size=4,
    window_size=4,
)


def _train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ids: torch.Tensor,
    targets: torch.Tensor,
    tracker: SpikeForensicsTracker | None = None,
    step: int = 0,
    lr: float = 1e-3,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    out = model(ids, targets=targets, collect_telemetry=True)
    loss = out["loss"]
    loss.backward()
    if tracker is not None:
        tracker.observe_step(model, step, loss, outputs=out, lr=lr)
    optimizer.step()
    return float(loss.detach())


# ---------------------------------------------------------------------------
# 1. 14 New v0.6 Architectures + 8 New Plugins + Optimizers (29 total, MuonH)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", NEW_V06_PRESETS)
def test_v06_14_new_architectures_fwd_bwd_finite_and_calibrate(name):
    assert len(PRESETS) >= 298
    assert name in PRESETS
    anchor_audit = audit_model_cost(get_preset("dense_gqa", **CAL_SHAPE), optimizer_step_tokens=64)
    cfg = get_preset(name, **CAL_SHAPE)
    cfg.validate()
    model = build_model(cfg)
    torch.manual_seed(7)
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, dims=1))
    assert out["logits"].shape == (2, 8, 32)
    assert torch.isfinite(out["logits"]).all()
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.token_embedding.weight.grad.abs().sum() > 0

    cal_cfg, cal_meta = calibrate_to_anchor(
        cfg,
        anchor_audit["flops_per_token"],
        tolerance=0.02,
        step=1,
        optimizer="muon_hybrid",
        optimizer_step_tokens=64,
    )
    assert cal_meta["rel_error"] <= 0.02, (name, cal_meta)
    cal_audit = audit_model_cost(cal_cfg, optimizer_step_tokens=64)
    assert cal_audit["unknown_ops"] == {}


def test_v06_16_plugins_catalog_and_8_new_plugins_execute():
    discovered = discover_plugins()
    assert len(discovered) >= 16
    assert set(NEW_V06_PLUGINS) <= set(discovered)
    for name in NEW_V06_PLUGINS:
        model = build_plugin_model(
            name,
            **{
                k: v
                for k, v in CAL_SHAPE.items()
                if k in ("vocab_size", "seq_len", "d_model", "n_heads", "n_kv_heads", "head_dim", "d_ff", "n_layers")
            },
        ).eval()
        ids = torch.randint(0, 32, (2, 8))
        out = model(ids, targets=ids.roll(-1, dims=1))
        assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["loss"])
        out["loss"].backward()
        assert model.token_embedding.weight.grad is not None


def test_v06_muonh_frobenius_invariance_and_29_optimizers():
    assert len(SUPPORTED_OPTIMIZERS) >= 41
    assert "muonh" in SUPPORTED_OPTIMIZERS

    torch.manual_seed(11)
    p2d = nn.Parameter(torch.randn(8, 8))
    p3d = nn.Parameter(torch.randn(4, 6, 6))
    p_head = nn.Parameter(torch.randn(16, 8))
    p1d = nn.Parameter(torch.ones(8))

    init_2d = p2d.detach().float().norm().clone()
    init_3d = p3d.detach().float().norm(dim=(-2, -1)).clone()
    init_head = p_head.detach().float().norm().clone()
    before_2d = p2d.detach().clone()

    opt = MuonH(
        [
            {"params": [p2d, p3d], "group_type": "muonh"},
            {"params": [p_head], "group_type": "adamh"},
            {"params": [p1d], "group_type": "adam"},
        ],
        lr=0.05,
    )

    for step in range(3):
        opt.zero_grad()
        loss = (p2d * (step + 1)).sin().sum() + p3d.square().sum() * 0.1 + p_head.cos().sum() + p1d.square().sum()
        loss.backward()
        opt.step()

    torch.testing.assert_close(p2d.float().norm(), init_2d, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p3d.float().norm(dim=(-2, -1)), init_3d, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p_head.float().norm(), init_head, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(p2d, before_2d)

    cfg = get_preset(
        "dense_gqa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    m = build_model(cfg)
    built = build_optimizer(m, "muonh", lr=1e-2)
    assert isinstance(built, MuonH)
    ids = torch.randint(0, 32, (2, 8))
    _train_step(m, built, ids, ids.roll(-1, -1))
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_v06_polar_variants_distinct_hyperball_bf16_and_schedule_free():
    cfg = get_preset(
        "dense_gqa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    torch.manual_seed(21)
    base = build_model(cfg)
    ids = torch.randint(0, 32, (2, 8))
    targets = ids.roll(-1, -1)

    m_muon = copy.deepcopy(base)
    m_polar = copy.deepcopy(base)
    m_clip = copy.deepcopy(base)
    opt_muon = build_optimizer(m_muon, "muon_hybrid", lr=2e-2)
    opt_polar = build_optimizer(m_polar, "polar_express_hybrid", lr=2e-2)
    opt_clip = build_optimizer(m_clip, "muon_clip", lr=2e-2, tau=0.05)

    for step in range(2):
        _train_step(m_muon, opt_muon, ids, targets, step=step)
        _train_step(m_polar, opt_polar, ids, targets, step=step)
        _train_step(m_clip, opt_clip, ids, targets, step=step)

    w_muon = m_muon.blocks[0].mixer.q_proj.weight
    w_polar = m_polar.blocks[0].mixer.q_proj.weight
    w_clip = m_clip.blocks[0].mixer.q_proj.weight
    assert (w_muon - w_polar).abs().max().item() > 1e-6
    assert (w_muon - w_clip).abs().max().item() > 1e-6

    # Hyperball BF16 weight keeps FP32 radius even if reloaded state has BF16 radius.
    p_bf16 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    hb = HyperballOptimizer([p_bf16], lr=1e-2)
    assert hb.state[p_bf16]["radius"].dtype == torch.float32
    hb.state[p_bf16]["radius"] = hb.state[p_bf16]["radius"].bfloat16()
    p_bf16.grad = torch.ones_like(p_bf16)
    hb.step()
    assert hb.state[p_bf16]["radius"].dtype == torch.float32
    assert torch.isfinite(p_bf16).all()

    # ScheduleFreeAdamW eval/train switching and state_dict roundtrip.
    p_sf = nn.Parameter(torch.randn(4, 4))
    sf = ScheduleFreeAdamW([p_sf], lr=1e-2)
    for _ in range(3):
        sf.zero_grad()
        (p_sf**2).sum().backward()
        sf.step()
    sf.eval()
    assert sf.param_groups[0]["train_mode"] is False
    eval_w = p_sf.detach().clone()
    with pytest.raises(RuntimeError, match="train"):
        sf.step()
    saved_state = copy.deepcopy(sf.state_dict())
    sf.train()
    assert sf.param_groups[0]["train_mode"] is True
    p_sf2 = nn.Parameter(eval_w.clone())
    sf2 = ScheduleFreeAdamW([p_sf2], lr=1e-2)
    sf2.load_state_dict(saved_state)
    assert sf2.param_groups[0]["train_mode"] is False
    sf2.train()
    assert sf2.param_groups[0]["train_mode"] is True


# ---------------------------------------------------------------------------
# 2. Rigor & Invariant Regressions Regressions, MDS-6 Diagnostics, and FairnessLedger
# ---------------------------------------------------------------------------


def test_rigor_dosa_non_zero_indexer_grads():
    cfg = get_preset(
        "dosa",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        n_layers=2,
        dsa_indexer_heads=2,
        dsa_indexer_dim=4,
        sparse_block_size=2,
        sparse_topk=1,
    )
    model = build_model(cfg)
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, -1))
    out["loss"].backward()
    mixer = model.blocks[0].mixer
    assert mixer.dosa_q.weight.grad is not None and mixer.dosa_q.weight.grad.abs().sum() > 0
    assert mixer.dosa_k.weight.grad is not None and mixer.dosa_k.weight.grad.abs().sum() > 0


def test_rigor_sdpa_causal_tq_gt_tk_no_nan():
    torch.manual_seed(5)
    q = torch.randn(2, 2, 6, 8)
    k = torch.randn(2, 2, 4, 8)
    v = torch.randn(2, 2, 4, 8)
    out = dispatch_attention(q, k, v, causal=True, backend="sdpa")
    ref = dispatch_attention(q, k, v, causal=True, backend="reference")
    assert torch.isfinite(out).all()
    assert torch.all(out[:, :, :2, :] == 0)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["kivi_int2", "k_smooth_fp8", "fp8_e4m3"])
def test_rigor_quantize_kv_cache_causal_non_leakage(mode):
    torch.manual_seed(9)
    k = torch.randn(2, 2, 16, 8)
    v = torch.randn(2, 2, 16, 8)
    k_perturbed = k.clone()
    k_perturbed[:, :, -1:, :] += 50.0
    kq1, _ = quantize_kv_cache(k, v, mode=mode, causal=True)
    kq2, _ = quantize_kv_cache(k_perturbed, v, mode=mode, causal=True)
    assert torch.equal(kq1[:, :, :-1, :], kq2[:, :, :-1, :])


def test_rigor_bounded_prefix_cache_no_orphan_nodes_or_negative_counts():
    sim = BoundedPrefixCacheSimulator(hbm_blocks=3, dram_blocks=3, ttl_s=5.0, block_tokens=4)
    for i in range(25):
        sim.access([i % 6, (i * 3) % 7, i % 4], now=float(i) * 0.8)
    sim.purge_expired(now=100.0)
    sim.access([1, 2, 3], now=101.0)
    stats = sim.stats()
    assert 0 <= stats["hbm_used"] <= 3
    assert 0 <= stats["dram_used"] <= 3
    nodes = sim._all_nodes()
    node_ids = {id(sim.root), *(id(n) for n in nodes)}
    for node in nodes:
        assert node.parent is not None and id(node.parent) in node_ids


def test_rigor_serving_swa_caps_kv_io_and_roofline_moe_loop_yoco_u():
    swa = simulate_chunked_goodput(
        arrival_rate_rps=2.0,
        prompt_len=16384,
        output_len=32,
        chunk_size=512,
        hw_id="h100_sxm",
        arch="swa",
        num_requests=4,
        n_layers=16,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
    )
    gqa = simulate_chunked_goodput(
        arrival_rate_rps=2.0,
        prompt_len=16384,
        output_len=32,
        chunk_size=512,
        hw_id="h100_sxm",
        arch="gqa",
        num_requests=4,
        n_layers=16,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
    )
    assert swa["ttft_p50_ms"] < gqa["ttft_p50_ms"]
    assert swa["tpot_p50_ms"] < gqa["tpot_p50_ms"]

    moe_cfg = get_preset(
        "moe_aux_free",
        vocab_size=256,
        seq_len=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        moe_num_experts=8,
        moe_top_k=2,
        moe_expert_dim=64,
    )
    moe_sys = analyze_lm_config_systems(moe_cfg, "h100_sxm")
    assert moe_sys["params_unique_active_b"] < moe_sys["params_total_b"]

    base_cfg = get_preset(
        "dense_gqa", vocab_size=256, seq_len=128, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    fixed_cfg = base_cfg.with_updates(loop_mode="fixed_recursive", loop_repeats=3)
    yoco_cfg = base_cfg.with_updates(loop_mode="yoco_u", loop_repeats=3)
    s_base = analyze_lm_config_systems(base_cfg, "h100_sxm")
    s_fixed = analyze_lm_config_systems(fixed_cfg, "h100_sxm")
    s_yoco = analyze_lm_config_systems(yoco_cfg, "h100_sxm")
    assert s_fixed["params_total_b"] == pytest.approx(s_base["params_total_b"])
    assert s_fixed["params_compute_active_b"] > s_yoco["params_compute_active_b"] > s_base["params_compute_active_b"]
    assert s_fixed["decode_flops"] > s_yoco["decode_flops"] > s_base["decode_flops"]


def test_rigor_mup_router_spectral_and_dlm_no_token_zero_collision():
    moe_cfg = get_preset(
        "moe_aux_free",
        vocab_size=32,
        seq_len=8,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=48,
        n_layers=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=24,
    )
    for opt_name in ("adamw", "muon_hybrid", "scion_hybrid"):
        m, opt = apply_mup_scaling(build_model(moe_cfg), base_width=16, base_lr=1e-2, optimizer_name=opt_name)
        children = getattr(opt, "optimizers", [opt])
        router_groups = [g for c in children for g in c.param_groups if g.get("role") == "router"]
        assert router_groups
        ids = torch.randint(0, 32, (2, 8))
        _train_step(m, opt, ids, ids.roll(-1, -1))
        assert all(torch.isfinite(p).all() for p in m.parameters())

    dlm = MaskedDiffusionLM(
        get_preset(
            "dense_gqa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
        )
    )
    assert dlm.mask_token_id == 32 and dlm.model.config.vocab_size == 33 and dlm.mask_token_id != 0
    ids = torch.randint(1, 31, (2, 8))
    loss = dlm.loss(ids)
    assert torch.isfinite(loss)


def test_rigor_gym_ast_close_fds_charged_flops_and_unisolated_rejection(monkeypatch):
    for bad_src in (
        "getattr(__builtins__, 'open')\n",
        "__import__('os').system('echo x')\n",
        "def f(x): return x.__class__.__subclasses__()\n",
        "class X:\n    def __reduce__(self): return (abs, (1,))\n",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            package_candidate(
                {
                    "plugin/bad_plug/method.json": json.dumps({"name": "bad_plug", "family": "others", "title": "Bad"}),
                    "plugin/bad_plug/__init__.py": bad_src,
                }
            )

    import os

    seen_kwargs: list[dict] = []

    class FakeProc:
        pid = 999999
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def fake_popen(cmd, **kwargs):
        seen_kwargs.append(kwargs)
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None)
    sb = ExecutionSandbox("subprocess_rlimit")
    res = sb.run_bounded([sys.executable, "-c", "pass"], timeout_s=5.0)
    assert res["ok"] and seen_kwargs and seen_kwargs[0].get("close_fds") is True


def test_rigor_gym_controller_ignores_client_flops_and_rejects_unisolated(monkeypatch):
    monkeypatch.delenv("TINYARCH_LAB_ALLOW_UNISOLATED", raising=False)
    small_cfg = {"d_model": 32, "n_heads": 2, "n_kv_heads": 1, "head_dim": 16, "n_layers": 1, "d_ff": 88}
    ctrl = GymController(
        total_flops=10**14, secret_key="v06-key", sandbox=ExecutionSandbox("subprocess_rlimit"), allow_unisolated=False
    )
    try:
        plugin_files = {
            "plugin/bad_plug/method.json": json.dumps({"name": "bad_plug", "family": "others", "title": "Plug"}),
            "plugin/bad_plug/__init__.py": 'def mixer(c, i):\n    from tinyarch_lab.models.mixers.attention import StandardAttentionMixer\n    return StandardAttentionMixer(c, i, "gqa", c.pe)\n',
        }
        with pytest.raises(RuntimeError, match="isolated_sandbox_required"):
            ctrl.call(
                "submit_candidate_run", {"config": small_cfg, "steps": 2, "files": plugin_files, "preset": "bad_plug"}
            )

        with pytest.raises(ValueError, match="invalid tool arguments"):
            ctrl.call("submit_candidate_run", {"config": small_cfg, "steps": 2, "charged_flops": 1})

        res = ctrl.call("submit_candidate_run", {"config": small_cfg, "steps": 2})
        assert res["status"] == "completed", res
        payload = res["evidence"]["payload"]
        from tinyarch_lab.gym.worker import GATES, validation_forward_count

        cost = payload["audit"]["cost_audit"]
        expected = (
            2 * (cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"])
            + validation_forward_count(list(GATES)) * cost["forward_flops"]
        )
        assert payload["charged_flops"] == expected and payload["charged_flops"] > 100
    finally:
        ctrl.close()


def test_rigor_tokenizer_weighted_mixture_exhaustion_and_tpu_inplace_shard(monkeypatch):
    class MockByteLevelTok:
        def encode(self, text: str) -> list[int]:
            return list(text.encode("utf-8"))

        def decode(self, ids: list[int]) -> str:
            return bytes(ids).decode("utf-8", errors="replace")

    report = audit_tokenizer(MockByteLevelTok(), {"en": ["Hello world!"], "code": ["def f(x): return x + 1"]})
    assert math.isfinite(report["bytes_per_token"]) and report["roundtrip_exact_rate"] == pytest.approx(1.0)
    assert report["domain_parity_vs_en"]["code"] > 0

    empty_ds = WeightedMixtureDataset({"empty": ([[]], 1.0)}, seq_len=4, seed=0)
    with pytest.raises(ValueError, match="yielded no tokens"):
        next(iter(empty_ds))

    calls: list[tuple] = []

    class FakeSharding:
        def mark_sharding(self, tensor, mesh, spec):
            calls.append((id(tensor), mesh, spec))

    plan = build_tpu_plan()
    p = nn.Parameter(torch.randn(4, 4))
    p_id = id(p)
    out = shard_tensor(
        p, {"plan": plan, "device": torch.device("cpu"), "mesh": "mesh", "sharding": FakeSharding(), "dry_run": False}
    )
    assert out is p and id(out) == p_id and isinstance(out, nn.Parameter) and calls


def test_v06_mds6_diagnostics_and_fairness_ledger():
    cfg = get_preset(
        "dense_gqa", vocab_size=32, seq_len=16, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    model = build_model(cfg)
    d1 = run_mds6_diagnostics(model, eval_seed=42, n_trials=4, n_bootstrap=20)
    d2 = run_mds6_diagnostics(model, eval_seed=42, n_trials=4, n_bootstrap=20)
    assert d1["schema"] == "tinyarch-lab-diag-v1"
    assert d1["all_finite"] is True
    assert set(d1["axes"]) == set(MDS6_AXES)
    assert d1["axis_scores"] == d2["axis_scores"]

    # Anti-circularity: loss_only -> CIRCULAR_RISK
    circ = evaluate_fairness_ledger(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.01,
        losses=[3.0, 2.9, 2.8, 2.7],
        max_grad_norm=1.2,
        candidate_scores=[2.1, 2.2, 2.15, 2.18],
        baseline_scores=[2.5, 2.55, 2.6, 2.52],
        hpo_budget_matched=True,
        eval_mode="loss_only",
        bootstrap_resamples=50,
    )
    assert circ.schema == FAIRNESS_SCHEMA and not circ.admitted and circ.badge == "CIRCULAR_RISK"

    # Clean, statistically significant, above noise floor -> ADMITTED
    ok = evaluate_fairness_ledger(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.02,
        losses=[3.0, 2.9, 2.8, 2.7],
        max_grad_norm=1.2,
        candidate_scores=[2.05, 2.08, 2.02, 2.06, 2.04, 2.07],
        baseline_scores=[2.65, 2.62, 2.68, 2.64, 2.66, 2.63],
        random_chance_floor=4.0,
        hpo_budget_matched=True,
        bootstrap_resamples=80,
    )
    assert ok.admitted is True and ok.badge == "ADMITTED" and ok.disqualification_reasons == []

    # Noise-floor fail -> WITHIN_NOISE
    noisy = evaluate_fairness_ledger(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.02,
        losses=[3.0, 2.9, 2.8, 2.7],
        max_grad_norm=1.2,
        candidate_scores=[2.50, 2.55, 2.48, 2.52],
        baseline_scores=[2.51, 2.54, 2.49, 2.52],
        random_chance_floor=2.55,
        hpo_budget_matched=True,
        bootstrap_resamples=80,
    )
    assert not noisy.admitted and noisy.badge == "WITHIN_NOISE"


# ---------------------------------------------------------------------------
# 3. Blind Spot #3: Prefill vs KV-Cache Decode Parity & Fail-Loud Exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mixer_type", ["gqa", "mha", "mqa", "swa"])
def test_blind_spot_3_attention_prefill_vs_kv_cache_decode_parity(mixer_type):
    cfg = get_preset(
        "dense_gqa",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=(2 if mixer_type == "mha" else 1),
        head_dim=8,
        d_ff=24,
        n_layers=2,
        mixer=mixer_type,
        window_size=4,
    )
    mixer = StandardAttentionMixer(cfg, 0, mixer_type, cfg.pe).eval()
    torch.manual_seed(31)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        full_out, _, _ = mixer(x)
        _, _, ext_pre = mixer(x[:, :-1])
        k_pre, v_pre = ext_pre["kv"]
        x_step = x[:, -1:]
        k_step = mixer.k_norm(_heads(mixer.k_conv(mixer.k_proj(x_step)), mixer.n_kv_heads))
        v_step = mixer.v_norm(_heads(mixer.v_conv(mixer.v_proj(x_step)), mixer.n_kv_heads))
        cos, sin = mixer.rotary(x.shape[1], device=x.device, dtype=x.dtype)
        k_step = apply_rotary_emb(k_step, cos[-1:], sin[-1:])
        k_cat = torch.cat((k_pre, k_step), dim=-2)
        v_cat = torch.cat((v_pre, v_step), dim=-2)
        step_out, _, _ = mixer(x_step, shared_kv=(k_cat, v_cat))
    torch.testing.assert_close(step_out, full_out[:, -1:], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("absorb", [True, False])
def test_blind_spot_3_mla_prefill_vs_kv_cache_decode_parity(absorb):
    cfg = get_preset(
        "mla",
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=4,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=4,
        d_ff=24,
        n_layers=2,
        mla_absorb_decode=absorb,
        mla_qk_norm=not absorb,
    )
    mixer = MLAMixer(cfg, 0, cfg.pe).eval()
    torch.manual_seed(32)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        full_out, _, _ = mixer(x)
        _, _, ext_pre = mixer(x[:, :-1])
        ckv_pre, kr_pre = ext_pre["kv"]
        x_step = x[:, -1:]
        ckv_step = mixer.kv_latent_norm(mixer.kv_down(x_step))
        ckv_cat = torch.cat((ckv_pre, ckv_step), dim=1)
        if mixer.rope_dim > 0:
            kr_step = mixer.k_rope(x_step).unsqueeze(1)
            cos, sin = mixer.rotary(x.shape[1], device=x.device, dtype=x.dtype)
            kr_step = apply_rotary_emb(kr_step, cos[-1:], sin[-1:])
            kr_cat = torch.cat((kr_pre, kr_step), dim=-2)
        else:
            kr_cat = None
        step_out, _, ext_step = mixer(x_step, shared_kv=(ckv_cat, kr_cat))
    torch.testing.assert_close(step_out, full_out[:, -1:], atol=1e-4, rtol=1e-4)
    assert ext_step["telemetry"]["absorbed_decode"] == absorb


def test_blind_spot_3_tpa_prefill_vs_kv_cache_decode_parity():
    cfg = get_preset(
        "tpa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    mixer = TPAMixer(cfg, 0, cfg.pe).eval()
    torch.manual_seed(33)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        full_out, _, _ = mixer(x)
        _, _, ext_pre = mixer(x[:, :-1])
        cache_pre = ext_pre["kv"]
        x_step = x[:, -1:]
        ka, kb = mixer._factors(x_step, "k")
        va, vb = mixer._factors(x_step, "v")
        cache_cat = {
            "kv_a": torch.cat((cache_pre["kv_a"], torch.stack((ka, va))), dim=2),
            "kv_b": torch.cat((cache_pre["kv_b"], torch.stack((kb, vb))), dim=2),
        }
        step_out, _, _ = mixer(x_step, shared_kv=cache_cat)
    torch.testing.assert_close(step_out, full_out[:, -1:], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "mixer_type", ["gdn", "kda", "deltanet", "gla", "mamba2", "rwkv7", "hgrn2", "retnet", "stable_gdn2"]
)
def test_blind_spot_3_linear_state_continuation_decode_parity(mixer_type):
    cfg = get_preset(
        mixer_type, vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=24, n_layers=2
    )
    mixer = LinearAttentionMixer(cfg, 0, mixer_type).eval()
    torch.manual_seed(34)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        full_out, _, _ = mixer(x)
        _, _, ext_pre = mixer(x[:, :-1])
        step_out, _, _ = mixer(x[:, -1:], initial_state=ext_pre["final_states"])
    torch.testing.assert_close(step_out, full_out[:, -1:], atol=1e-4, rtol=1e-4)


def test_blind_spot_3_uncached_stateful_mixers_raise_not_implemented():
    cfg = get_preset(
        "dense_gqa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    x_step = torch.randn(2, 1, 16)
    fake_kv = (torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8))

    for lin_type in ("titans", "mamba3", "lact", "ttt_mlp", "mesanet", "rwkv6"):
        lmixer = LinearAttentionMixer(cfg.with_updates(mixer=lin_type, n_kv_heads=2), 0, lin_type).eval()
        with pytest.raises(NotImplementedError):
            lmixer(x_step, initial_state=torch.zeros(2, 2, 8, 8))

    hymba = HymbaMixer(cfg.with_updates(mixer="hymba"), 0, "rope").eval()
    with pytest.raises(NotImplementedError):
        hymba(x_step, initial_state=torch.zeros(2, 2, 8, 8))

    for sp_type in ("dosa", "cobs", "seer"):
        sp = SparseAttentionMixer(cfg.with_updates(mixer=sp_type), 0, sp_type, "rope").eval()
        with pytest.raises(NotImplementedError):
            sp(x_step, shared_kv=fake_kv)

    lfm2 = StandardAttentionMixer(cfg.with_updates(mixer="lfm2_conv"), 0, "lfm2_conv", "nope").eval()
    with pytest.raises(NotImplementedError):
        lfm2(x_step, shared_kv=fake_kv)

    ve_attn = StandardAttentionMixer(cfg.with_updates(use_value_embed=True), 0, "gqa", "rope").eval()
    with pytest.raises(NotImplementedError):
        ve_attn(x_step, shared_kv=fake_kv)

    sc_attn = StandardAttentionMixer(cfg.with_updates(conv_on_attn_kv=True), 0, "gqa", "rope").eval()
    with pytest.raises(NotImplementedError):
        sc_attn(x_step, shared_kv=fake_kv)

    pko_attn = StandardAttentionMixer(cfg.with_updates(use_pko=True), 1, "gqa", "rope").eval()
    with pytest.raises(NotImplementedError):
        pko_attn(x_step, shared_kv=fake_kv)

    paired = StandardAttentionMixer(cfg.with_updates(paired_heads=True), 0, "gqa", "rope").eval()
    with pytest.raises(NotImplementedError):
        paired(x_step, shared_kv=fake_kv)

    hysparse = HySparse2Mixer(cfg.with_updates(mixer="hysparse2"), 0, "rope").eval()
    with pytest.raises(NotImplementedError):
        hysparse(x_step, shared_kv=fake_kv)


# ---------------------------------------------------------------------------
# 4. Blind Spot #4: Checkpoint Save -> Reload -> Resume Determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adamw", "muon_hybrid", "muonh", "schedule_free"])
def test_blind_spot_4_checkpoint_save_reload_resume_determinism(tmp_path, opt_name):
    cfg = get_preset(
        "dense_gqa", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=24, n_layers=2
    )
    protocol = PROTOCOLS["local-micro-v1"]
    torch.manual_seed(404)
    batches = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8))) for _ in range(10)]
    eval_x = torch.randint(0, 32, (2, 8))

    # Reference: continuous 10 steps
    torch.manual_seed(99)
    model_ref = build_model(cfg)
    opt_ref = build_optimizer(model_ref, opt_name, lr=5e-3, weight_decay=0.01)
    tracker_ref = SpikeForensicsTracker()
    for step in range(10):
        _train_step(model_ref, opt_ref, *batches[step], tracker=tracker_ref, step=step, lr=5e-3)

    # Resumed: 5 steps -> save -> brand-new model/optimizer/tracker -> load -> 5 steps
    torch.manual_seed(99)
    model_half = build_model(cfg)
    opt_half = build_optimizer(model_half, opt_name, lr=5e-3, weight_decay=0.01)
    tracker_half = SpikeForensicsTracker()
    for step in range(5):
        _train_step(model_half, opt_half, *batches[step], tracker=tracker_half, step=step, lr=5e-3)

    ckpt_dir = tmp_path / opt_name / "step-5"
    save_checkpoint(
        ckpt_dir,
        model_half,
        opt_half,
        {"step": 5, "spike_forensics": tracker_half.state_dict()},
        model_hash=cfg.fingerprint,
        protocol_hash=protocol.fingerprint,
        mode="research",
    )

    model_resumed = build_model(cfg)
    opt_resumed = build_optimizer(model_resumed, opt_name, lr=5e-3, weight_decay=0.01)
    loaded_state = load_checkpoint(
        ckpt_dir,
        model_resumed,
        opt_resumed,
        model_hash=cfg.fingerprint,
        protocol_hash=protocol.fingerprint,
        mode="research",
        restore_rng=True,
    )
    tracker_resumed = SpikeForensicsTracker()
    tracker_resumed.load_state_dict(loaded_state["spike_forensics"])
    for step in range(5, 10):
        _train_step(model_resumed, opt_resumed, *batches[step], tracker=tracker_resumed, step=step, lr=5e-3)

    for (name, p_ref), (_, p_res) in zip(model_ref.named_parameters(), model_resumed.named_parameters()):
        torch.testing.assert_close(
            p_res,
            p_ref,
            atol=1e-6,
            rtol=1e-6,
            msg=lambda m, _name=name: f"{opt_name}/{_name}: {m}",
        )

    with torch.no_grad():
        logits_ref = model_ref(eval_x)["logits"]
        logits_res = model_resumed(eval_x)["logits"]
    torch.testing.assert_close(logits_res, logits_ref, atol=1e-6, rtol=1e-6)
    assert tracker_resumed.state_dict() == tracker_ref.state_dict()


# ---------------------------------------------------------------------------
# 5. Dynamic Forbidden-String Repo Hygiene
# ---------------------------------------------------------------------------


def test_repo_is_free_of_dynamically_built_forbidden_terms(monkeypatch):
    generic_patterns = (
        "/" + "Users/alice/work",
        "/" + "home/dev",
        "192.168." + "1.50",
        "dev-node." + "ts.net",
        "ghp_" + "A" * 36,
    )
    for token in generic_patterns:
        assert scan_text(f"prefix {token} suffix"), token
    monkeypatch.setenv("TINYARCH_LAB_EXTRA_PRIVATE_TERMS", "custom_lab_" + "codename,internal_" + "alias")
    for token in ("custom_lab_" + "codename", "internal_" + "alias"):
        assert scan_text(f"prefix {token} suffix"), token
    monkeypatch.delenv("TINYARCH_LAB_EXTRA_PRIVATE_TERMS", raising=False)
    report = check_public_repo(ROOT)
    assert report["passed"] is True, report["findings"]


def test_probe_isolation_capabilities_checks_bwrap_execution(monkeypatch):
    import tinyarch_lab.gym.isolation as iso_mod

    monkeypatch.setattr(iso_mod.sys, "platform", "linux")
    monkeypatch.setattr(
        iso_mod.shutil,
        "which",
        lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
    )
    monkeypatch.setattr(iso_mod, "_BWRAP_PROBE_CACHE", {})

    monkeypatch.setattr(
        iso_mod.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(["/usr/bin/bwrap"], returncode=1),
    )
    caps_denied = iso_mod.probe_isolation_capabilities()
    assert caps_denied["bwrap_available"] is False
    assert caps_denied["recommended_mode"] == "subprocess_rlimit"
    assert GymController._select_default_sandbox().mode == "subprocess_rlimit"

    monkeypatch.setattr(iso_mod, "_BWRAP_PROBE_CACHE", {})
    monkeypatch.setattr(
        iso_mod.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(["/usr/bin/bwrap"], returncode=0),
    )
    caps_ok = iso_mod.probe_isolation_capabilities()
    assert caps_ok["bwrap_available"] is True
    assert caps_ok["recommended_mode"] == "bwrap"
    assert GymController._select_default_sandbox().mode == "bwrap"


def test_uidless_sandbox_host_identities_and_audit(tmp_path, monkeypatch):
    import getpass

    from tinyarch_lab.experiments.export_data import _sanitize
    from tinyarch_lab.gym.server import _host_identities
    from tinyarch_lab.gym.worker import main as worker_main
    from tinyarch_lab.protocol.audit import build_run_audit, safe_host_identities

    def _boom():
        raise KeyError("getpwuid(): uid not found: 1001")

    monkeypatch.setattr(getpass, "getuser", _boom)
    assert isinstance(safe_host_identities(), tuple)
    assert isinstance(_host_identities(), tuple)
    cfg = get_preset("dense_gqa", d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=16, d_ff=88)
    cost = audit_model_cost(cfg)
    audit = build_run_audit(cfg, PROTOCOLS["local-micro-v1"], cost, {"steps": 1})
    assert audit["schema"] == "tinyarch-lab-audit-v1"
    assert _sanitize({"path": "/tmp/secret", "ok": 1}) == {"ok": 1}

    import tinyarch_lab.gym.isolation as iso_mod
    import tinyarch_lab.gym.server as server_mod

    for target_mod in (iso_mod, server_mod):
        monkeypatch.setattr(
            target_mod,
            "probe_isolation_capabilities",
            lambda: (_ for _ in ()).throw(AssertionError("worker prepare must not probe sandboxes")),
        )
    (tmp_path / "request.json").write_text(
        json.dumps(
            {
                "arguments": {
                    "preset": "dense_gqa",
                    "config": {"d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "head_dim": 16, "d_ff": 88},
                    "steps": 2,
                },
                "protocol": PROTOCOLS["local-micro-v1"].__dict__,
            },
            default=list,
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    worker_main("prepare")
    assert (tmp_path / "prepared.json").is_file()


def test_rigor_fix5_stats_fairness_and_crn_rigor():
    from tinyarch_lab.data.eval import compare_against_noise_floor, paired_clustered_bootstrap
    from tinyarch_lab.experiments.fair_sweep import _finite_rank_value, aggregate_seed_health, run_multiseed_crn
    from tinyarch_lab.protocol.fairness import apply_holm_bonferroni_to_ledgers

    # 1. _finite_rank_value must rank NaN/Inf worst (+inf) regardless of lower_is_better
    for lib in (True, False):
        assert _finite_rank_value(float("nan"), lib) == float("inf")
        assert _finite_rank_value(float("inf"), lib) == float("inf")
        assert _finite_rank_value(float("-inf"), lib) == float("inf")
        assert _finite_rank_value(None, lib) == float("inf")
    assert _finite_rank_value(0.9, False) < _finite_rank_value(0.5, False) < _finite_rank_value(float("nan"), False)

    # 2. aggregate_seed_health preserves None when grad_norms are empty
    empty_health = aggregate_seed_health([{"health": {}, "health_curve": []}])
    assert empty_health["max_grad_norm"] is None
    missing_tel = evaluate_fairness_ledger(
        rel_flops_err=0.0,
        cumulative_flops_err=0.0,
        rel_tokens_err=0.0,
        rel_params_err=0.0,
        losses=[],
        max_grad_norm=empty_health["max_grad_norm"],
        candidate_scores=[2.0, 2.1, 2.05],
        baseline_scores=[2.5, 2.6, 2.55],
        random_chance_floor=5.0,
        hpo_budget_matched=True,
    )
    assert not missing_tel.health_passed
    assert "missing_health_telemetry" in missing_tel.disqualification_reasons

    # 3. run_multiseed_crn fails loudly on mismatched baseline seed IDs
    with pytest.raises(ValueError, match="seed IDs"):
        run_multiseed_crn(
            lambda s: {"seed": s, "val_bpb": 2.0},
            seeds=(42, 137, 2026),
            baseline_runs=[
                {"seed": 42, "val_bpb": 2.1},
                {"seed": 137, "val_bpb": 2.2},
                {"seed": 999, "val_bpb": 2.3},
            ],
        )

    # 4. compare_against_noise_floor: Student-t threshold, paired diffs, mismatched cluster lengths, zero-SE finiteness
    nf_zero = compare_against_noise_floor([2.0, 2.0], [2.5, 2.5])
    assert nf_zero["z_score"] == 0.0 and math.isfinite(nf_zero["z_score"])
    assert nf_zero["clears_noise_floor"] is False

    nf_t = compare_against_noise_floor([2.0, 2.1, 2.05], [2.2, 2.3, 2.25], cluster_ids=[0, 1, 2])
    assert nf_t["df"] == 2
    assert nf_t["z_threshold"] > 4.0
    assert nf_t["paired"] is True

    nf_diff_len = compare_against_noise_floor(
        [1.8, 1.82, 1.9, 1.92],
        [2.5, 2.52, 2.51, 2.6, 2.62, 2.61],
        cluster_ids=["a", "a", "b", "b"],
        baseline_cluster_ids=["a", "a", "a", "b", "b", "b"],
    )
    assert nf_diff_len["paired"] is True
    assert nf_diff_len["baseline_count"] == 2

    # 5. paired_clustered_bootstrap: coinciding cluster means with noisy within-cluster diffs
    boot_noisy_within = paired_clustered_bootstrap(
        [-0.1, 0.3, -0.1, 0.3],
        [0.0, 0.0, 0.0, 0.0],
        cluster_ids=[0, 0, 1, 1],
    )
    assert boot_noisy_within["std_error"] > 0.0
    assert boot_noisy_within["p_value"] > 0.05
    assert boot_noisy_within["significant"] is False

    # Unequal cluster sizes preserve mean_diff == mean_a - mean_b
    boot_unequal = paired_clustered_bootstrap(
        [2.0, 2.0, 2.0, 3.0],
        [1.0, 1.0, 1.0, 1.0],
        cluster_ids=[0, 0, 0, 1],
    )
    assert boot_unequal["mean_diff"] == pytest.approx(boot_unequal["mean_a"] - boot_unequal["mean_b"])

    # 6. FairnessLedger: no silent random_chance_floor fallback, partial HPO trial checks, Holm-Bonferroni
    no_floor = evaluate_fairness_ledger(
        rel_flops_err=0.0,
        cumulative_flops_err=0.0,
        rel_tokens_err=0.0,
        rel_params_err=0.0,
        losses=[3.0, 2.9],
        max_grad_norm=1.0,
        candidate_scores=[2.0, 2.1, 2.05, 2.02, 2.08],
        baseline_scores=[2.5, 2.6, 2.55, 2.52, 2.58],
        hpo_budget_matched=True,
    )
    assert "missing_random_chance_baseline" in no_floor.disqualification_reasons
    assert no_floor.above_noise_floor is False

    partial_hpo = evaluate_fairness_ledger(
        rel_flops_err=0.0,
        cumulative_flops_err=0.0,
        rel_tokens_err=0.0,
        rel_params_err=0.0,
        losses=[3.0, 2.9],
        max_grad_norm=1.0,
        candidate_scores=[2.0, 2.1, 2.05, 2.02, 2.08],
        baseline_scores=[2.5, 2.6, 2.55, 2.52, 2.58],
        random_chance_floor=5.0,
        candidate_hpo_trials=7,
    )
    assert not partial_hpo.hpo_budget_matched
    assert "hpo_trial_budget_unpaired" in partial_hpo.disqualification_reasons

    # Holm-Bonferroni turns borderline p=0.03 non-significant across 2 arms
    l1 = evaluate_fairness_ledger(
        rel_flops_err=0.0,
        cumulative_flops_err=0.0,
        rel_tokens_err=0.0,
        rel_params_err=0.0,
        losses=[3.0, 2.9],
        max_grad_norm=1.0,
        candidate_scores=[2.0, 2.1],
        paired_bootstrap={"mean_diff": -0.2, "ci_low": -0.3, "ci_high": -0.1, "p_value": 0.03, "significant": True},
        random_chance_floor=5.0,
        hpo_budget_matched=True,
    )
    l2 = evaluate_fairness_ledger(
        rel_flops_err=0.0,
        cumulative_flops_err=0.0,
        rel_tokens_err=0.0,
        rel_params_err=0.0,
        losses=[3.0, 2.9],
        max_grad_norm=1.0,
        candidate_scores=[2.0, 2.1],
        paired_bootstrap={"mean_diff": -0.2, "ci_low": -0.3, "ci_high": -0.1, "p_value": 0.04, "significant": True},
        random_chance_floor=5.0,
        hpo_budget_matched=True,
    )
    adjusted = apply_holm_bonferroni_to_ledgers([l1, l2], alpha=0.05)
    assert adjusted[0].details["statistics"]["fwer_method"] == "holm_bonferroni"
    assert adjusted[0].details["statistics"]["p_value_adjusted"] == pytest.approx(0.06)
    assert adjusted[0].statistically_significant is False
    assert adjusted[0].badge == "WITHIN_NOISE"


def test_trace_model_cost_provenance_and_fingerprint_trace_seq_len(monkeypatch):
    import tinyarch_lab.protocol.compute as compute_mod
    from tinyarch_lab.protocol.compute import clear_cost_audit_cache
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    cfg = get_preset("dense_gqa", **CAL_SHAPE)
    clear_cost_audit_cache()
    meta_audit = audit_model_cost(cfg)
    assert meta_audit["trace_mode"] == "meta"

    # Unsupported meta op falls back cleanly to FakeTensorMode with explicit trace_mode.
    orig_run = compute_mod._run_cost_trace

    def _fallback_on_meta(config, length, batch_size, *, use_meta):
        if use_meta:
            raise NotImplementedError("meta kernel unsupported")
        return orig_run(config, length, batch_size, use_meta=False)

    monkeypatch.setattr(compute_mod, "_run_cost_trace", _fallback_on_meta)
    clear_cost_audit_cache()
    fake_audit = audit_model_cost(cfg)
    assert fake_audit["trace_mode"] == "fake_tensor"

    # Real code errors during meta trace must NOT be masked as FakeTensor fallback.
    def _bug_on_meta(config, length, batch_size, *, use_meta):
        if use_meta:
            raise AttributeError("unexpected attribute bug")
        return orig_run(config, length, batch_size, use_meta=False)

    monkeypatch.setattr(compute_mod, "_run_cost_trace", _bug_on_meta)
    clear_cost_audit_cache()
    with pytest.raises(AttributeError, match="unexpected attribute bug"):
        audit_model_cost(cfg)

    fp_default = method_source_fingerprint(cfg)
    fp_explicit = method_source_fingerprint(cfg, trace_seq_len=4)
    assert fp_default == fp_explicit
    with pytest.raises(ValueError, match="positive integer"):
        method_source_fingerprint(cfg, trace_seq_len=0)
