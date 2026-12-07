"""Tests for Dec 2026 LR schedules, optimizers, losses, precision, and telemetry extensions."""

from __future__ import annotations

import argparse
import math

import pytest
import torch
from torch import nn

from tinyarch_lab.losses import compute_lm_loss, l1_mep, l2_mep
from tinyarch_lab.optim.optimizers import (
    KLPSGD,
    SUPPORTED_OPTIMIZERS,
    ConicLiftingOptimizer,
    FeatureNewtonMuon,
    Muon,
    MuonC,
    MuonR,
    MuonSODA,
    RowSpectralMuon,
    SpectralSphereMuon,
    StiefelMuon,
    Toner,
    apply_mclip,
    apply_row_norm_clip,
    attach_toner_activation_hooks,
    build_optimizer,
)
from tinyarch_lab.optim.precision import (
    MXFP4MoEHybridPolicy,
    iFairyQuantizer,
    quantize_ifairy,
    quantize_int_group,
    quantize_recurrent_state,
    rat_lowrank_ste,
    stq1_0_quant,
)
from tinyarch_lab.optim.telemetry import (
    InternalHealthMonitor,
    bf16_tie_argmax_rate,
    compute_effective_learning_rate,
    compute_singular_value_entropy,
    rcos_similarity,
    sv_entropy_gap,
)
from tinyarch_lab.train import add_train_arguments, learning_rate

NEW_SCHEDULES = ("air", "variational_wn", "reciprocal_wd", "adam_elr", "scheduleless")
NEW_OPTIMIZERS = (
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
)


class _TinyToyLM(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.attn_q = nn.Linear(dim, dim, bias=False)
        self.attn_o = nn.Linear(dim, dim, bias=False)
        self.moe_router = nn.Linear(dim, 2, bias=False)
        self.moe_experts_w1 = nn.Linear(dim, dim * 2, bias=False)
        self.moe_experts_w2 = nn.Linear(dim * 2, dim, bias=False)
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        h = self.attn_o(torch.relu(self.attn_q(x)))
        _ = self.moe_router(h)
        h = h + self.moe_experts_w2(torch.relu(self.moe_experts_w1(h)) ** 2)
        return self.lm_head(self.norm(h))


def test_new_lr_schedules_cli_and_curves():
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    for sched in NEW_SCHEDULES:
        args = parser.parse_args(["--lr-schedule", sched])
        assert args.lr_schedule == sched

    peak = 2e-3
    steps = 100
    warmup = 10
    for sched in ("air", "variational_wn", "reciprocal_wd", "adam_elr"):
        assert learning_rate(0, steps, peak, warmup=warmup, schedule=sched, min_lr_ratio=0.1) == 0.0
        assert learning_rate(warmup, steps, peak, warmup=warmup, schedule=sched, min_lr_ratio=0.1) == pytest.approx(
            peak
        )
        assert learning_rate(steps, steps, peak, warmup=warmup, schedule=sched, min_lr_ratio=0.1) == pytest.approx(
            peak * 0.1
        )
        vals = [
            learning_rate(s, steps, peak, warmup=warmup, schedule=sched, min_lr_ratio=0.2)
            for s in range(warmup, steps + 1)
        ]
        assert vals[0] == pytest.approx(peak)
        assert vals[-1] == pytest.approx(peak * 0.2)
        assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))

    # scheduleless is horizon-independent and O(1 / sqrt(t))
    lr_100 = learning_rate(50, 100, peak, warmup=5, schedule="scheduleless")
    lr_1000 = learning_rate(50, 1000, peak, warmup=5, schedule="scheduleless")
    assert lr_100 == pytest.approx(lr_1000)
    assert lr_100 == pytest.approx(peak / math.sqrt(1.0 + 45.0))
    assert learning_rate(200, 200, peak, warmup=0, schedule="scheduleless", min_lr_ratio=0.25) == pytest.approx(
        peak * 0.25
    )


def test_supported_optimizers_and_build_optimizer_all_new():
    assert set(NEW_OPTIMIZERS) <= set(SUPPORTED_OPTIMIZERS)
    for opt_name in NEW_OPTIMIZERS:
        model = _TinyToyLM()
        opt = build_optimizer(model, name=opt_name, lr=1e-2, weight_decay=0.05)
        ids = torch.randint(0, 16, (2, 4))
        logits = model(ids)
        loss = compute_lm_loss(logits.reshape(-1, 16), ids.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        for p in model.parameters():
            assert torch.isfinite(p).all()


def test_muonc_lr_ratio_decay_and_muon_annealed_mup():
    w_full = nn.Parameter(torch.ones(8, 8))
    w_decayed = nn.Parameter(torch.ones(8, 8))
    opt_full = MuonC([w_full], lr=0.1, weight_decay=0.5, lr_ratio=1.0)
    opt_decayed = MuonC([w_decayed], lr=0.1, weight_decay=0.5, lr_ratio=0.0)
    w_full.grad = torch.zeros_like(w_full)
    w_decayed.grad = torch.zeros_like(w_decayed)
    opt_full.step()
    opt_decayed.step()
    assert w_full.norm().item() < w_decayed.norm().item()
    assert torch.allclose(w_decayed, torch.ones_like(w_decayed))

    opt_decayed.set_lr_ratio(0.5)
    assert opt_decayed.param_groups[0]["lr_ratio"] == pytest.approx(0.5)

    # Default scale_mode stays 'moonlight'
    m_default = Muon([nn.Parameter(torch.randn(4, 16))])
    assert m_default.param_groups[0]["scale_mode"] == "moonlight"

    # annealed_mup decays scale for wide matrices (d_out < d_in) as steps progress
    w_early = nn.Parameter(torch.zeros(4, 16))
    w_late = nn.Parameter(torch.zeros(4, 16))
    g = torch.randn(4, 16)
    opt_early = Muon(
        [w_early], lr=0.01, momentum=0.0, scale_mode="annealed_mup", tau_init=1.0, tau_min=0.0, total_steps=10
    )
    opt_late = Muon(
        [w_late], lr=0.01, momentum=0.0, scale_mode="annealed_mup", tau_init=1.0, tau_min=0.0, total_steps=10, tau_t=0.0
    )
    w_early.grad = g.clone()
    w_late.grad = g.clone()
    opt_early.step()
    opt_late.step()
    # Early step uses tau=1.0 -> scale=1.0; late step uses tau=0.0 -> scale=sqrt(4/16)=0.5
    assert w_early.norm().item() == pytest.approx(2.0 * w_late.norm().item(), rel=1e-4)


def test_stiefel_muon_manifold_preservation_and_descent():
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(10, 4))
    target = torch.randn(10, 4)

    for retraction in ("polar", "cayley"):
        for double_rot in (True, False):
            w = nn.Parameter(q.clone())
            opt = StiefelMuon([w], lr=0.05, retraction=retraction, double_rotation=double_rot)
            losses = []
            for _ in range(15):
                opt.zero_grad()
                loss = -(w * target).sum()
                losses.append(float(loss))
                loss.backward()
                opt.step()
                err = (w.detach().T @ w.detach() - torch.eye(4)).norm().item()
                assert err < 1e-4
            assert losses[-1] < losses[0]


def test_toner_activation_hooks_and_fallback():
    torch.manual_seed(1)
    model_hooked = nn.Sequential(nn.Linear(8, 8, bias=False))
    model_plain = nn.Sequential(nn.Linear(8, 8, bias=False))
    model_plain.load_state_dict(model_hooked.state_dict())

    handles = attach_toner_activation_hooks(model_hooked, beta=0.0)
    assert len(handles) == 1
    opt_hooked = Toner(model_hooked.parameters(), lr=0.01, mode="muon", momentum=0.0)
    opt_plain = Toner(model_plain.parameters(), lr=0.01, mode="muon", momentum=0.0)

    # Strongly anisotropic input covariance
    x = torch.randn(16, 8) * torch.tensor([10.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    loss_h = model_hooked(x).square().sum()
    loss_p = model_plain(x).square().sum()
    loss_h.backward()
    loss_p.backward()
    opt_hooked.step()
    opt_plain.step()

    assert "act_cov" in opt_hooked.state[model_hooked[0].weight]
    assert "act_cov" not in opt_plain.state[model_plain[0].weight]
    assert not torch.allclose(model_hooked[0].weight, model_plain[0].weight)

    for h in handles:
        h.remove()


def test_muonsoda_klpsgd_feature_newton_conic_and_spectral_sphere(monkeypatch):
    # MuonSODA enforces zero WD and minimizes quadratic
    w_soda = nn.Parameter(torch.randn(6, 6))
    with pytest.raises(ValueError):
        MuonSODA([w_soda], weight_decay=0.01)
    opt_soda = MuonSODA([w_soda], lr=0.05)
    init_loss = float(w_soda.square().sum())
    for _ in range(15):
        opt_soda.zero_grad()
        w_soda.square().sum().backward()
        opt_soda.step()
    assert float(w_soda.square().sum()) < init_loss

    # KLPSGD must NOT call eig/eigh/inv/svd
    def _forbid(*args, **kwargs):
        raise AssertionError("KLPSGD must remain inverse-free and eig-free")

    monkeypatch.setattr(torch.linalg, "eigh", _forbid)
    monkeypatch.setattr(torch.linalg, "inv", _forbid)
    monkeypatch.setattr(torch.linalg, "svd", _forbid)
    w_kl = nn.Parameter(torch.randn(6, 6))
    opt_kl = KLPSGD([w_kl], lr=0.05)
    kl_init = float(w_kl.square().sum())
    for _ in range(10):
        opt_kl.zero_grad()
        (w_kl * torch.arange(1, 7).float().unsqueeze(1)).square().sum().backward()
        opt_kl.step()
    assert "Q_L" in opt_kl.state[w_kl] and "Q_R" in opt_kl.state[w_kl]
    assert float(w_kl.square().sum()) < kl_init

    # Restore linalg for subsequent tests
    monkeypatch.undo()

    # FeatureNewtonMuon
    w_fn = nn.Parameter(torch.randn(6, 6))
    opt_fn = FeatureNewtonMuon([w_fn], lr=0.05)
    fn_init = float(w_fn.square().sum())
    for _ in range(10):
        opt_fn.zero_grad()
        w_fn.square().sum().backward()
        opt_fn.step()
    assert float(w_fn.square().sum()) < fn_init

    # ConicLiftingOptimizer preserves lifted cone sphere ||W||_F^2 + s^2 == R^2
    w_cone = nn.Parameter(torch.randn(6, 6))
    opt_cone = ConicLiftingOptimizer([w_cone], lr=0.05, slack_init=2.0)
    r_expected = math.hypot(float(w_cone.detach().norm()), 2.0)
    for _ in range(8):
        opt_cone.zero_grad()
        (w_cone - 3.0).square().sum().backward()
        opt_cone.step()
        st = opt_cone.state[w_cone]
        lifted_r = math.hypot(float(w_cone.detach().norm()), float(st["cone_s"]))
        assert lifted_r == pytest.approx(r_expected, rel=1e-4)

    # SpectralSphereMuon keeps sigma_max(W) == R
    w_ss = nn.Parameter(torch.randn(6, 6))
    opt_ss = SpectralSphereMuon([w_ss], lr=0.05, R=1.5)
    for _ in range(6):
        opt_ss.zero_grad()
        w_ss.square().sum().backward()
        opt_ss.step()
        sigma_max = float(torch.linalg.svdvals(w_ss.detach())[0])
        assert sigma_max == pytest.approx(1.5, rel=1e-4)

    # Guardrail: MuonR still preserves exact singular values
    w_mr = nn.Parameter(torch.randn(5, 5))
    s_before = torch.linalg.svdvals(w_mr.detach())
    opt_mr = MuonR([w_mr], lr=0.05)
    w_mr.grad = torch.randn(5, 5)
    opt_mr.step()
    s_after = torch.linalg.svdvals(w_mr.detach())
    assert torch.allclose(s_before, s_after, atol=1e-4, rtol=1e-4)


def test_row_spectral_muon_and_mclip_variants():
    w = nn.Parameter(torch.randn(8, 8) * 3.0)
    opt = RowSpectralMuon([w], lr=0.05, max_row_norm=0.75, max_spectral_norm=1.25)
    w.grad = torch.randn(8, 8)
    opt.step()
    assert float(w.detach().norm(dim=-1).max()) <= 0.75 + 1e-4
    assert float(torch.linalg.svdvals(w.detach())[0]) <= 1.25 + 1e-2

    lin = nn.Linear(8, 6, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(6, 8) * 5.0)
    clipped_rows = apply_row_norm_clip(lin, max_row_norm=1.0)
    assert clipped_rows == 1
    assert float(lin.weight.norm(dim=-1).max()) <= 1.0 + 1e-5

    # rank1_spectral_hammer clips top singular value while preserving remaining singular values
    lin_h = nn.Linear(6, 6, bias=False)
    u, _ = torch.linalg.qr(torch.randn(6, 6))
    v, _ = torch.linalg.qr(torch.randn(6, 6))
    sing = torch.tensor([12.0, 3.0, 2.0, 1.5, 1.0, 0.5])
    with torch.no_grad():
        lin_h.weight.copy_((u * sing) @ v.T)
    assert apply_mclip(lin_h, tau=5.0, mode="rank1_spectral_hammer") == 1
    s_after = torch.linalg.svdvals(lin_h.weight.detach())
    assert float(s_after[0]) == pytest.approx(5.0, abs=1e-2)
    assert torch.allclose(s_after[1:], sing[1:], atol=1e-2)

    # mclip3 fast 3-iteration clip
    with torch.no_grad():
        lin_h.weight.copy_((u * sing) @ v.T)
    assert apply_mclip(lin_h, tau=5.0, mode="mclip3") == 1
    assert float(torch.linalg.svdvals(lin_h.weight.detach())[0]) <= 5.5


def test_losses_cancellation_brier_and_mep():
    # Stable cancellation prevents zero-grad collapse at moderate-large target margin
    logits_hard = torch.tensor([[24.0, 0.0, -1.0, -2.0]], requires_grad=True)
    targets = torch.tensor([0])
    loss_default = compute_lm_loss(logits_hard, targets, stable_cancellation=False)
    (g_default,) = torch.autograd.grad(loss_default, logits_hard)
    assert float(g_default[0, 0]) == 0.0  # native FP32 target-logit grad collapses here

    loss_stable = compute_lm_loss(logits_hard, targets, stable_cancellation=True)
    (g_stable,) = torch.autograd.grad(loss_stable, logits_hard)
    assert float(g_stable[0, 0]) < 0.0
    assert float(g_stable.sum()) == pytest.approx(0.0, abs=1e-9)

    # Matches standard CE on normal scale
    z_norm = torch.randn(4, 10, requires_grad=True)
    t_norm = torch.tensor([1, 3, -100, 7])
    assert compute_lm_loss(z_norm, t_norm, stable_cancellation=True).item() == pytest.approx(
        compute_lm_loss(z_norm, t_norm, stable_cancellation=False).item(), abs=1e-6
    )

    # Brier score
    z_b = torch.randn(3, 5, requires_grad=True)
    t_b = torch.tensor([0, 2, -100])
    brier = compute_lm_loss(z_b, t_b, mode="brier")
    p = torch.softmax(z_b[:2], dim=-1)
    expected_brier = ((p.square().sum(-1) - 2 * p[torch.arange(2), t_b[:2]] + 1.0).mean()).item()
    assert brier.item() == pytest.approx(expected_brier, rel=1e-5)

    # L1-MEP and L2-MEP enforce margin separation and are differentiable
    z_mep = torch.tensor([[0.1, 0.8, 0.3, -0.5], [3.0, 0.0, 0.1, 0.2]], requires_grad=True)
    t_mep = torch.tensor([0, 0])
    p_l2 = l2_mep(z_mep, t_mep, margin=1.0)
    p_l1 = l1_mep(z_mep, t_mep, margin=1.0)
    for proj in (p_l2, p_l1):
        margins = proj[:, :1] - proj[:, 1:]
        assert float(margins.min()) >= 1.0 - 1e-5
        assert torch.allclose(proj[1], z_mep[1])  # row 1 already satisfies margin >= 1.0
    p_l2.sum().backward()
    assert z_mep.grad is not None and torch.isfinite(z_mep.grad).all()


def test_precision_leapquant_ifairy_rat_stq_and_mxfp4_moe():
    # LeapQuant recurrent state STE
    state = torch.randn(2, 4, 8, 8, requires_grad=True)
    assert quantize_recurrent_state(state, "none") is state
    q8 = quantize_recurrent_state(state, "int8")
    q4 = quantize_recurrent_state(state, "int4")
    assert (q8 - state).abs().mean().item() < (q4 - state).abs().mean().item()
    q4.sum().backward()
    assert torch.allclose(state.grad, torch.ones_like(state))

    # iFairy {+-1, +-i}
    z_c = torch.complex(torch.randn(4, 4), torch.randn(4, 4)).requires_grad_(True)
    qc = quantize_ifairy(z_c)
    assert qc.is_complex() and qc.shape == z_c.shape
    mod = iFairyQuantizer()
    x_r = torch.randn(4, 8, requires_grad=True)
    qr = mod(x_r)
    assert qr.shape == x_r.shape
    qr.sum().backward()
    assert torch.allclose(x_r.grad, torch.ones_like(x_r))

    # RAT low-rank STE improves over plain 4-bit quantization
    w = torch.randn(16, 16, requires_grad=True)
    plain4 = quantize_int_group(w.detach(), bits=4, group_size=16, symmetric=True)
    rat4 = rat_lowrank_ste(w, rank=4, bits=4, group_size=16)
    assert (rat4 - w).square().mean().item() < (plain4 - w).square().mean().item()
    rat4.sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))

    # STQ 1.0 binary and ternary
    xt = torch.randn(32, requires_grad=True)
    qb = stq1_0_quant(xt, binary=True)
    qt = stq1_0_quant(xt, binary=False)
    assert qb.abs().unique().numel() <= 2
    assert qt.unique().numel() <= 3
    qt.sum().backward()
    assert torch.allclose(xt.grad, torch.ones_like(xt))

    # MXFP4MoEHybridPolicy routing and context
    model = _TinyToyLM()
    policy = MXFP4MoEHybridPolicy()
    plan = policy.plan_model(model)
    assert plan["attn_q"] == "bf16"
    assert plan["moe_experts_w1"] == "mxfp4_rht"
    assert plan["lm_head"] == "fp32"
    assert plan["moe_router"] == "fp32"

    nv_policy = MXFP4MoEHybridPolicy.nvfp4_experts()
    assert nv_policy.plan_model(model)["moe_experts_w1"] == "nvfp4"

    orig_forward = model.moe_experts_w1.forward
    with policy.apply(model):
        out = model(torch.randint(0, 16, (2, 4)))
        assert torch.isfinite(out).all()
    assert model.moe_experts_w1.forward == orig_forward
    assert "forward" not in model.moe_experts_w1.__dict__


def test_telemetry_elr_sv_entropy_bf16_ties_rcos_and_monitor():
    model = _TinyToyLM()
    elr = compute_effective_learning_rate(model, lr=1e-3)
    w_sq = sum(float(p.detach().float().square().sum()) for p in model.parameters())
    assert elr == pytest.approx(1e-3 / w_sq, rel=1e-5)

    # SV entropy & gap
    w_rank1 = torch.ones(8, 8)
    assert compute_singular_value_entropy(w_rank1) == pytest.approx(0.0, abs=1e-6)
    assert sv_entropy_gap(w_rank1) > 1.0

    w_orth = torch.eye(8)
    assert compute_singular_value_entropy(w_orth) == pytest.approx(math.log(8), rel=1e-5)

    # BF16 tie argmax detector
    distinct = torch.arange(16, dtype=torch.float32).unsqueeze(0)
    assert bf16_tie_argmax_rate(distinct) == 0.0
    collapsed = torch.full((4, 8), 1000.0) + torch.linspace(0.0, 1e-2, 8)
    assert bf16_tie_argmax_rate(collapsed) == pytest.approx(1.0)

    # RCOS rank-order scale-invariant similarity
    v = torch.tensor([1.0, 4.0, 2.0, 9.0, 3.0])
    assert rcos_similarity(v, 5.0 * v + 10.0) == pytest.approx(1.0, abs=1e-6)
    assert rcos_similarity(v, torch.exp(v)) == pytest.approx(1.0, abs=1e-6)
    assert rcos_similarity(v, -v) == pytest.approx(-1.0, abs=1e-6)

    # InternalHealthMonitor integration
    monitor = InternalHealthMonitor()
    monitor.snapshot_weights(model)
    rep = monitor.collect_step(model, {"lr": 1e-3}, step=1, compute_svd=True)
    assert rep["effective_learning_rate"] == pytest.approx(elr, rel=1e-5)
    assert rep["sv_entropy_gap"] is not None and math.isfinite(rep["sv_entropy_gap"])
    assert "sv_entropy_gap_by_parameter" in rep
