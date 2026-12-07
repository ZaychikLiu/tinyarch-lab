"""Tests for Inference Decoding, RLVR Objectives, MoE/Spectral muP, and Scaling Laws."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tinyarch_lab.checks.public import scan_text
from tinyarch_lab.inference.decoding import (
    LoopCDDecoder,
    MarconiPrefixEvictionEstimator,
    SparseRepairerDecoder,
    TerminalLoopCacheController,
)
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.rl.algorithms import (
    DeltaBeliefRL,
    OptimalTokenBaseline,
    SamplerReplayRecord,
    ScoreCenteringSTE,
    cppo_non_uniform_mask,
    dapo_loss,
    delta_belief_intrinsic_reward,
    estimate_sampler_replay_overhead,
    full_grad_k3_kl,
    gppo_surrogate_loss,
    grpo_loss,
    optimal_token_baseline,
    sampler_replay_surrogate_loss,
    score_centering_logits,
)
from tinyarch_lab.scaling.measurement_noise import MeasurementNoiseScalingLaw, fit_measurement_noise_law
from tinyarch_lab.scaling.mup import (
    apply_completep_scaling,
    apply_moe_mup,
    apply_mup_scaling,
    check_spectral_condition_mup,
)
from tinyarch_lab.scaling.universal import (
    FarseerBNSLFitter,
    compute_multi_stage_effective_steps,
    plan_multi_stage_lrs,
)

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Inference Decoding
# ---------------------------------------------------------------------------


def test_sparse_repairer_decoder_entropy_triggered_refresh_and_savings():
    dec = SparseRepairerDecoder(entropy_threshold=1.0, sparse_attention_ratio=0.2, full_refresh_overhead=1.0)
    confident = torch.tensor([[10.0, 0.0, 0.0, 0.0]])  # H ~ 0.0006 << 1.0
    uncertain = torch.tensor([[0.0, 0.0, 0.0, 0.0]])  # H = log(4) ~ 1.386 > 1.0
    full_fix = torch.tensor([[0.0, 5.0, 0.0, 0.0]])

    callbacks = 0

    def on_refresh():
        nonlocal callbacks
        callbacks += 1
        return "refreshed"

    r1 = dec.step(confident, full_logits=full_fix, kv_drift_fn=on_refresh)
    r2 = dec.step(confident, full_logits=full_fix, kv_drift_fn=on_refresh)
    assert not r1["refreshed"] and not r2["refreshed"]
    assert callbacks == 0 and dec.refresh_count == 0
    assert dec.accumulated_drift_tokens == 2
    torch.testing.assert_close(r1["logits"], confident)
    assert r2["estimated_latency_savings"] == pytest.approx(0.8)

    r3 = dec.step(uncertain, full_logits=full_fix, kv_drift_fn=on_refresh)
    assert r3["refreshed"] is True
    assert r3["recomputed_drift_tokens"] == 3
    assert callbacks == 1 and dec.refresh_count == 1
    assert dec.accumulated_drift_tokens == 0
    assert dec.refresh_rate == pytest.approx(1.0 / 3.0)
    torch.testing.assert_close(r3["logits"], full_fix)
    # 3 steps * 0.2 + 1 refresh * 1.0 = 1.6 vs baseline 3.0 -> savings 1.4/3.0
    assert r3["estimated_latency_savings"] == pytest.approx(1.4 / 3.0)

    seq_sparse = torch.stack([confident[0], uncertain[0], confident[0]], dim=0)
    seq_full = torch.stack([full_fix[0], full_fix[0], full_fix[0]], dim=0)
    dec.reset()
    seq_res = dec.decode_sequence(seq_sparse, seq_full)
    assert seq_res["refreshed_flags"] == [False, True, False]
    assert seq_res["refresh_count"] == 1
    assert seq_res["total_drift_recomputed_tokens"] == 2


def test_loop_cd_decoder_contrastive_and_plausibility_mask():
    decoder = LoopCDDecoder(alpha=0.5, beta=0.1)
    # Token 2 has deep logit well below max(deep) + log(0.1) (~ 5 - 2.3026 = 2.6974),
    # even though shallow is much lower (-100), so APC MUST mask token 2 to -inf.
    deep = torch.tensor([[5.0, 4.0, 0.0]])
    shallow = torch.tensor([[4.0, 1.0, -100.0]])
    out = decoder.contrastive_logits(deep, shallow)
    assert math.isfinite(float(out[0, 0])) and math.isfinite(float(out[0, 1]))
    assert out[0, 2] == -torch.inf
    # Token 0: 1.5*5 - 0.5*4 = 5.5; Token 1: 1.5*4 - 0.5*1 = 5.5 -> let's check exact values
    torch.testing.assert_close(out[0, :2], torch.tensor([5.5, 5.5]))

    # Stacked loop logits [n_loops, B, V]
    stacked = torch.stack([shallow, deep], dim=0)
    torch.testing.assert_close(decoder.decode_from_loop_logits(stacked), out)
    tok = decoder.sample(deep, shallow, temperature=0.0)
    assert tok.shape == (1,) and int(tok.item()) in (0, 1)


def test_terminal_loop_cache_controller_compression_and_one_pass_decode():
    n_loops, n_layers, batch, seq_len, dim = 4, 3, 2, 5, 8
    kv_cache = torch.randn(n_loops, n_layers, 2, batch, seq_len, dim)
    conv_cache = torch.randn(n_loops, n_layers, batch, 3, dim)

    ctrl_share = TerminalLoopCacheController(loop_share_cache=True)
    comp = ctrl_share.compress_prefill_cache(kv_cache, conv_cache)
    assert comp["n_loops_original"] == 4
    assert comp["n_loops_retained"] == 1
    assert comp["dropped_slots"] == 3
    assert comp["decode_passes"] == 1
    assert comp["compression_factor"] == pytest.approx(4.0)
    torch.testing.assert_close(comp["pass0_kv"], kv_cache[-1])
    torch.testing.assert_close(comp["pass0_conv"], conv_cache[-1])

    calls = 0

    def step_fn(tok_ids, kv_slot, conv_slot):
        nonlocal calls
        calls += 1
        return {
            "logits": torch.ones(tok_ids.shape[0], 16),
            "kv_cache": kv_slot + 1.0,
            "conv_cache": conv_slot + 0.5,
        }

    step_out = ctrl_share.decode_step(step_fn, torch.tensor([[1], [2]]), comp)
    assert calls == 1 and step_out["passes_executed"] == 1
    torch.testing.assert_close(step_out["state"]["pass0_kv"], kv_cache[-1] + 1.0)

    ctrl_noshare = TerminalLoopCacheController(loop_share_cache=False)
    uncomp = ctrl_noshare.compress_prefill_cache(kv_cache, conv_cache)
    assert uncomp["n_loops_retained"] == 4
    assert uncomp["dropped_slots"] == 0
    assert uncomp["compression_factor"] == pytest.approx(1.0)
    calls = 0
    step_full = ctrl_noshare.decode_step(step_fn, torch.tensor([[1], [2]]), uncomp)
    assert calls == 4 and step_full["passes_executed"] == 4


def test_marconi_prefix_eviction_prefers_retaining_high_flop_ssm_prefixes():
    est = MarconiPrefixEvictionEstimator(flop_weight=2.0, recency_weight=1.0)
    entries = [
        # Older SSM-heavy long prefix: tiny fixed state (1 MB), huge FLOPs saved
        {
            "key": "ssm_long",
            "last_access": 1.0,
            "prefix_tokens": 4096,
            "kv_bytes": 0.0,
            "ssm_bytes": 1e6,
            "saved_flops": 1e12,
        },
        # Slightly newer short pure-KV prefix: large bytes (4 MB), small FLOPs saved
        {
            "key": "kv_short",
            "last_access": 2.0,
            "prefix_tokens": 256,
            "kv_bytes": 4e6,
            "ssm_bytes": 0.0,
            "saved_flops": 1e9,
        },
        # Recent huge entry
        {
            "key": "recent_big",
            "last_access": 10.0,
            "prefix_tokens": 1024,
            "kv_bytes": 2e6,
            "ssm_bytes": 1e6,
            "saved_flops": 5e11,
        },
    ]
    cmp_res = est.compare_against_lru(entries, bytes_to_free=1e6)
    assert cmp_res["lru_evicted_keys"] == ["ssm_long"]
    assert cmp_res["marconi_evicted_keys"] == ["kv_short"]
    assert cmp_res["flops_saved_vs_lru"] > 0.0


# ---------------------------------------------------------------------------
# 2. RLVR Objectives
# ---------------------------------------------------------------------------


def test_sampler_replay_surrogate_and_overhead_16398():
    b, g, t, d, v, e = 1, 2, 4, 8, 16, 4
    trainer_logits = torch.randn(b, g, t, v, requires_grad=True)
    trainer_hidden = torch.randn(b, g, t, d, requires_grad=True)
    trainer_route = torch.softmax(torch.randn(b, g, t, e), dim=-1).requires_grad_()

    record = SamplerReplayRecord(
        hidden_states=torch.randn(b, g, t, d, dtype=torch.bfloat16),
        sampler_logits=torch.randn(b, g, t, v, dtype=torch.bfloat16),
        action_ids=torch.randint(0, v, (b, g, t)),
        mask=torch.tensor([[[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]]),
        routing_masks=torch.softmax(torch.randn(b, g, t, e), dim=-1),
    )
    adv = torch.tensor([[[1.0, 0.5, -0.5, 99.0], [-1.0, 0.2, 99.0, 99.0]]])
    loss = sampler_replay_surrogate_loss(
        trainer_logits,
        record,
        adv,
        trainer_hidden_states=trainer_hidden,
        trainer_routing_masks=trainer_route,
        kl_coef=0.05,
        use_score_centering=True,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert trainer_logits.grad.abs().sum() > 0
    assert trainer_hidden.grad.abs().sum() > 0
    assert trainer_route.grad.abs().sum() > 0
    assert trainer_logits.grad[record.mask == 0].eq(0).all()

    # Exact #16398 memory/bandwidth accounting
    ovh = estimate_sampler_replay_overhead(
        batch_tokens=4096, d_model=4096, vocab_size=131072, n_layers=32, n_experts=64, top_k=8
    )
    assert ovh["logits_bytes"] == 4096 * 131072 * 2
    assert ovh["hidden_state_bytes"] == 4096 * 32 * 4096 * 2
    assert ovh["routing_mask_bytes"] == 4096 * 32 * 64 * 1
    assert ovh["total_replay_bytes"] == (
        ovh["hidden_state_bytes"] + ovh["logits_bytes"] + ovh["routing_mask_bytes"] + ovh["action_id_bytes"]
    )
    assert ovh["overhead_vs_logp_only_ratio"] > 1000.0

    ovh_rec = estimate_sampler_replay_overhead(record=record)
    assert ovh_rec["batch_tokens"] == record.action_ids.numel()
    assert ovh_rec["vocab_size"] == v


def test_gppo_preserves_bounded_nonzero_gradients_outside_clip_bounds():
    old = torch.zeros((1, 2, 2))
    ref = torch.zeros((1, 2, 2))
    # Row 0: positive advantage, ratio = exp(1.0) ~ 2.718 > 1 + 0.28 (outside upper bound)
    # Row 1: negative advantage, ratio = exp(-1.0) ~ 0.368 < 1 - 0.2 (outside lower bound)
    cur_vals = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    mask = torch.ones((1, 2, 2))
    rewards = torch.tensor([[1.0, 0.0]])  # advantages = [+1.0, -1.0]

    cur_dapo = cur_vals.clone().requires_grad_()
    loss_dapo = dapo_loss(cur_dapo, old, ref, rewards, mask, eps_low=0.2, eps_high=0.28, kl_coef=0.0)
    loss_dapo.backward()
    # Standard DAPO/PPO hard-zeros gradients outside clip bounds:
    assert cur_dapo.grad[0, 0, 0] == pytest.approx(0.0)
    assert cur_dapo.grad[0, 1, 0] == pytest.approx(0.0)

    cur_gppo = cur_vals.clone().requires_grad_()
    loss_gppo = gppo_surrogate_loss(
        cur_gppo, old, ref, rewards, mask, eps_low=0.2, eps_high=0.28, kl_coef=0.0, outside_grad_scale=0.5
    )
    loss_gppo.backward()
    # Forward objective value matches clipped PPO/DAPO identically!
    torch.testing.assert_close(loss_gppo.detach(), loss_dapo.detach())
    # Gradients outside bounds are bounded and strictly non-zero!
    # 4 valid tokens, grad_cur[0,0,0] = -0.5 * 1.28 * (+1) / 4 = -0.16
    assert cur_gppo.grad[0, 0, 0] == pytest.approx(-0.5 * 1.28 / 4.0)
    # grad_cur[0,1,0] = -0.5 * 0.8 * (-1) / 4 = +0.10
    assert cur_gppo.grad[0, 1, 0] == pytest.approx(+0.5 * 0.80 / 4.0)


def test_score_centering_ste_forward_and_gradient():
    zp = torch.randn(2, 5, requires_grad=True)
    zq = torch.randn(2, 5, requires_grad=True)
    ste = ScoreCenteringSTE()
    centered = ste(zp, zq)
    torch.testing.assert_close(centered, zq)
    torch.testing.assert_close(score_centering_logits(zp, zq), zq)

    upstream = torch.randn(2, 5)
    (centered * upstream).sum().backward()
    torch.testing.assert_close(zp.grad, upstream)
    assert zq.grad is None


def test_cppo_non_uniform_mask_position_and_prefix_budget():
    old = torch.zeros(2, 4)
    # Sequence 0: early token has drift 0.15, tail token has drift 0.15
    # With base_eps=0.2, position_decay=0.5 -> t=0 threshold=0.10 < 0.15 (masked), t=3 threshold=0.20 >= 0.15 (kept)
    cur0 = torch.tensor([[0.15, 0.0, 0.0, 0.15]])
    mask0 = torch.ones_like(cur0)
    out0 = cppo_non_uniform_mask(cur0, old[:1], mask0, base_eps=0.2, position_decay=0.5, prefix_budget=0.50)
    assert out0[0, 0] == 0.0 and out0[0, 3] == 1.0

    # Sequence 1: steady 0.08 drift per token -> cumulative = [0.08, 0.16, 0.24, 0.32]; with prefix_budget=0.20, t>=2 masked
    cur1 = torch.tensor([[0.08, 0.08, 0.08, 0.08]])
    mask1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    out1 = cppo_non_uniform_mask(cur1, old[:1], mask1, base_eps=0.2, position_decay=0.5, prefix_budget=0.20)
    assert out1[0, 0] == 1.0 and out1[0, 1] == 1.0 and out1[0, 2] == 0.0 and out1[0, 3] == 0.0


def test_optimal_token_baseline_minimizes_weighted_variance():
    torch.manual_seed(0)
    g, t, v = 6, 4, 8
    logits = torch.randn(1, g, t, v)
    actions = torch.randint(0, v, (1, g, t))
    rewards = torch.tensor([[0.0, 1.0, 0.2, 0.9, 0.1, 0.8]])
    mask = torch.ones(1, g, t)

    otb = OptimalTokenBaseline(per_token=True)
    b = otb.compute_baseline(rewards, mask, logits=logits, action_ids=actions)
    assert b.shape == (1, 1, t)

    probs = logits.softmax(-1)
    p_a = probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    w = 1.0 - 2.0 * p_a + probs.square().sum(-1)
    r_exp = rewards.unsqueeze(-1)
    mean_b = r_exp.mean(dim=1, keepdim=True)
    var_otb = (w * (r_exp - b).square()).sum(dim=1)
    var_mean = (w * (r_exp - mean_b).square()).sum(dim=1)
    assert (var_otb <= var_mean + 1e-6).all()
    assert (var_otb < var_mean).any()
    torch.testing.assert_close(b, optimal_token_baseline(rewards, mask, logits=logits, action_ids=actions))


def test_delta_belief_intrinsic_reward():
    logp = torch.tensor([[-3.0, -2.0, -2.5, -0.5]])
    init = torch.tensor([-4.0])
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    r_clipped = delta_belief_intrinsic_reward(logp, initial_log_probs=init, mask=mask, clip_negative=True)
    torch.testing.assert_close(r_clipped, torch.tensor([[1.0, 1.0, 0.0, 2.0]]))
    r_signed = DeltaBeliefRL(clip_negative=False).rewards(logp, initial_log_probs=init, mask=mask)
    torch.testing.assert_close(r_signed, torch.tensor([[1.0, 1.0, -0.5, 2.0]]))


def test_full_grad_k3_kl_and_legacy_backwards_compat():
    cur = torch.tensor([[-0.8, -1.5]], requires_grad=True)
    old = torch.tensor([[-1.0, -1.2]])
    ref = torch.tensor([[-1.2, -1.0]])
    mask = torch.ones_like(cur)

    kl_val = full_grad_k3_kl(cur, ref, old, mask, baseline=0.0)
    ratio = (cur.detach() - old).exp()
    delta = ref - cur.detach()
    expected_val = (ratio * (delta.expm1() - delta)).mean()
    torch.testing.assert_close(kl_val.detach(), expected_val)

    kl_val.backward()
    # Exact full gradient wrt cur (when baseline=0): ratio * (cur - ref) / N
    expected_grad = ratio * (cur.detach() - ref) / 2.0
    torch.testing.assert_close(cur.grad, expected_grad, atol=1e-6, rtol=1e-6)

    # Legacy GRPO default (k3_full_grad=False) unchanged; k3_full_grad=True changes gradient
    c1 = torch.full((1, 2, 2), -0.8, requires_grad=True)
    c2 = c1.detach().clone().requires_grad_()
    o = torch.full((1, 2, 2), -1.0)
    r = torch.full((1, 2, 2), -1.2)
    rew = torch.tensor([[0.0, 1.0]])
    m = torch.ones(1, 2, 2)
    l_legacy = grpo_loss(c1, o, r, rew, m, kl_coef=0.1)
    l_full = grpo_loss(c2, o, r, rew, m, kl_coef=0.1, k3_full_grad=True)
    l_legacy.backward()
    l_full.backward()
    assert not torch.allclose(c1.grad, c2.grad)


# ---------------------------------------------------------------------------
# 3. MoE muP, Spectral Condition muP, Multi-Stage LR, Farseer/BNSL, Measurement Noise
# ---------------------------------------------------------------------------


def test_moe_mup_lr_transfer_and_spectral_condition_diagnostic():
    base_cfg = get_preset(
        "moe_aux_free",
        vocab_size=64,
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=32,
    )
    wide_cfg = base_cfg.with_updates(
        d_model=64,
        head_dim=16,
        moe_num_experts=16,
        moe_top_k=2,
        moe_expert_dim=64,
    )

    m_wide, opt_wide = apply_moe_mup(
        build_model(wide_cfg),
        base_width=32,
        base_lr=1e-2,
        optimizer_name="adamw",
        base_depth=2,
        base_num_experts=4,
        base_top_k=2,
        base_expert_dim=32,
        alpha_depth=1.0,
        base_eps=1e-8,
    )
    lrs_by_role: dict[str, list[float]] = {}
    for g in opt_wide.param_groups:
        lrs_by_role.setdefault(g.get("moe_role", g.get("role", "other")), []).append(g["lr"])
    # Shared expert scales by 32/64 = 0.5 -> 5e-3; routed expert gets sqrt((16/2)/(4/2)) = 2x -> 1e-2
    assert lrs_by_role["shared_expert"][0] == pytest.approx(5e-3)
    assert lrs_by_role["routed_expert"][0] == pytest.approx(1e-2)
    # Router LR scales by (base_width/width) * sqrt(base_experts/num_experts) = 0.5 * 0.5 = 0.25 -> 2.5e-3
    assert lrs_by_role["router"][0] == pytest.approx(2.5e-3)

    # Also verify Muon hybrid works cleanly with apply_moe_mup
    m_muon, opt_muon = apply_moe_mup(
        build_model(wide_cfg),
        base_width=32,
        base_lr=1e-2,
        optimizer_name="muon_hybrid",
        base_depth=2,
        base_num_experts=4,
        base_top_k=2,
        base_expert_dim=32,
    )
    assert m_muon.config.mup_enabled is True
    assert opt_muon is not None

    # Spectral condition diagnostic on CompleteP model (non-mutating!)
    cp_cfg = LMConfig(
        vocab_size=64,
        seq_len=16,
        d_model=32,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=64,
        dropout=0.0,
    )
    cp_model, cp_opt = apply_completep_scaling(
        build_model(cp_cfg), base_width=16, base_depth=2, base_lr=1e-3, alpha_depth=1.0
    )
    before = cp_model.blocks[0].mixer.q_proj.weight.detach().clone()
    diag = check_spectral_condition_mup(
        cp_model, cp_opt, base_width=16, base_depth=2, alpha_depth=1.0, block_transforms=2
    )
    assert diag["passed"] is True
    assert diag["weight_condition_passed"] is True
    assert diag["update_condition_passed"] is True
    assert diag["residual_scale_ok"] is True
    assert diag["k_regime"] == "k>=2 (CompleteP)"
    # Original model must remain unmutated
    torch.testing.assert_close(cp_model.blocks[0].mixer.q_proj.weight, before)

    # Legacy apply_mup_scaling remains intact
    legacy_m, _ = apply_mup_scaling(build_model(cp_cfg), base_width=16)
    assert legacy_m.config.mup_enabled is True


def test_multi_stage_effective_steps_greedy_vs_minimax():
    # Single stage at optimal base_lr gives exact T_eff == T
    single = compute_multi_stage_effective_steps([1000.0], [3e-4], base_lr=3e-4)
    assert single["effective_steps"][0] == pytest.approx(1000.0, rel=1e-9)
    assert single["step_efficiencies"][0] == pytest.approx(1.0, rel=1e-9)

    stages = [1000.0, 3000.0]
    greedy = plan_multi_stage_lrs(stages, strategy="greedy", base_lr=3e-4)
    minimax = plan_multi_stage_lrs(stages, strategy="minimax", base_lr=3e-4)

    assert greedy["step_efficiencies"][0] == pytest.approx(1.0, rel=1e-6)
    assert all(0.0 < rho <= 1.0 + 1e-9 for rho in minimax["step_efficiencies"])
    # Minimax strictly improves worst-case efficiency over greedy and equalizes 2-stage efficiencies
    assert minimax["min_efficiency"] > greedy["min_efficiency"]
    assert minimax["max_regret"] < greedy["max_regret"]
    assert minimax["step_efficiencies"][0] == pytest.approx(minimax["step_efficiencies"][1], rel=1e-3)

    # 3-stage check
    m3 = plan_multi_stage_lrs([1000.0, 2000.0, 4000.0], strategy="minimax", base_lr=1e-3)
    g3 = plan_multi_stage_lrs([1000.0, 2000.0, 4000.0], strategy="greedy", base_lr=1e-3)
    assert m3["min_efficiency"] > g3["min_efficiency"]


def test_farseer_bnsl_fitter_trajectory_and_surface():
    # 1. 1-break BNSL trajectory
    xs = np.geomspace(10.0, 10000.0, 25)
    e_true, a_true, b0_true, d1_true, b1_true, f1_true = 1.5, 4.0, 0.25, 300.0, 0.35, 0.4
    ys = e_true + a_true * (xs ** (-b0_true)) * ((1.0 + (xs / d1_true) ** (1.0 / f1_true)) ** (-b1_true * f1_true))

    fitter = FarseerBNSLFitter(n_breaks=1, fixed_E=1.5)
    fit = fitter.fit_trajectory(xs, ys)
    assert fit["r2"] > 0.9999
    assert fit["rmse"] < 1e-3
    # Effective exponent transitions from ~b0=0.25 early to ~b0+b1=0.60 late
    assert fit["effective_exponents"][0] < 0.32
    assert fit["effective_exponents"][-1] > 0.52
    np.testing.assert_allclose(fitter.predict_trajectory(xs), ys, rtol=1e-2)

    # 2. Farseer N-dependent surface: larger N learns data faster (higher A(N)) -> rising optimal TPP
    points = []
    for n_val in (1e7, 5e7, 2.5e8):
        a_n = 0.18 + 0.03 * math.log(n_val / 1e7)
        b_n = 4.0
        u_n = 0.8 * ((n_val / 1e7) ** (-0.65))
        for d_val in (1e8, 5e8, 2.5e9, 1.25e10):
            points.append({"N": n_val, "D": d_val, "loss": 1.4 + u_n + b_n * ((d_val / 1e8) ** (-a_n))})

    surf_fitter = FarseerBNSLFitter(fixed_E=1.4)
    surf = surf_fitter.fit_farseer_surface(points)
    assert surf["r2"] > 0.999
    assert surf["A_log_slope"] > 0.0
    alloc_small = surf_fitter.optimal_allocation(6.0 * 1e7 * 1e9)
    alloc_large = surf_fitter.optimal_allocation(6.0 * 1e9 * 1e11)
    assert 6.0 * alloc_small["N"] * alloc_small["D"] == pytest.approx(6.0 * 1e7 * 1e9)
    assert alloc_large["tpp"] > alloc_small["tpp"]


def test_measurement_noise_scaling_law_recovery_and_noise_floor():
    truth = {"E_inf": 1.6, "A": 5.0, "alpha": 0.4, "B": 6.0, "beta": 0.35, "C_sigma": 0.8}
    points = []
    for n in (2.0, 8.0, 32.0):
        for d in (4.0, 16.0, 64.0):
            for s2 in (0.0, 0.05, 0.20):
                loss = (
                    truth["E_inf"]
                    + truth["A"] * (n ** (-truth["alpha"]))
                    + truth["B"] * (d ** (-truth["beta"]))
                    + truth["C_sigma"] * s2
                )
                points.append({"N": n, "D": d, "sigma2": s2, "loss": loss})

    law = MeasurementNoiseScalingLaw(noise_mode="linear")
    res = law.fit(points)
    assert res["r2"] > 0.99999
    assert res["rmse"] < 1e-4
    for k, v in truth.items():
        assert res[k] == pytest.approx(v, rel=1e-2)

    floor = law.estimate_noise_floor(0.25)
    assert floor["eta_noise"] == pytest.approx(0.2, rel=1e-2)
    assert floor["total_floor"] == pytest.approx(1.8, rel=1e-2)

    decomp = law.decompose_loss(10.0, 20.0, 0.1)
    assert decomp["total_loss"] == pytest.approx(law.predict(10.0, 20.0, 0.1))

    # Power noise mode convenience wrapper
    pow_pts = [
        {"N": n, "D": d, "sigma2": s2, "loss": 1.5 + 4.0 * n**-0.4 + 5.0 * d**-0.3 + 0.6 * (s2**0.7)}
        for n in (2.0, 8.0, 32.0)
        for d in (4.0, 16.0, 64.0)
        for s2 in (0.01, 0.1, 0.4)
    ]
    pow_res = fit_measurement_noise_law(pow_pts, noise_mode="power", fixed_E=1.5)
    assert pow_res["r2"] > 0.9999
    assert pow_res["noise_exponent"] == pytest.approx(0.7, abs=0.05)


def test_dec2026_owned_files_have_zero_forbidden_terms():
    owned = (
        "tinyarch_lab/inference/decoding.py",
        "tinyarch_lab/rl/algorithms.py",
        "tinyarch_lab/scaling/mup.py",
        "tinyarch_lab/scaling/universal.py",
        "tinyarch_lab/scaling/measurement_noise.py",
        "tests/optim/test_inference_rl_scaling.py",
    )
    for rel in owned:
        findings = scan_text((ROOT / rel).read_text(encoding="utf-8"))
        assert findings == [], f"{rel}: {findings}"
