"""CPU oracles for frontier optimizer recurrences, low-bit and fixed-order ops."""

import math
from copy import deepcopy

import pytest
import torch

from tinyarch_lab.optim import (
    AMUSE,
    ARO,
    BAM,
    FRONTIER_OPTIMIZERS,
    KLSOAP,
    OKLS,
    PISA,
    SUPPORTED_OPTIMIZERS,
    AdaMuon,
    ALPPerturbedPolicy,
    Any4Codebook,
    AuON,
    Aurora,
    BatchInvariantAttentionRef,
    BitNet158IntRef,
    Conda,
    Dimuon,
    Dion3,
    FeatureNewtonMuonCov,
    IndependentWD,
    KLShampoo,
    LowBitMuonMomentum,
    Magma,
    MuLoCo,
    MultiMaxVocabHead,
    MunitScalingHelper,
    MXFP4MoEQuantizer,
    NexusSGD,
    NonEuclideanDualClipper,
    PolyComActivation,
    PreQuantScoreCentering,
    PTGCHiddenClamp,
    QAFQuantPolicy,
    RequestKeyedGumbelRNG,
    SageBwdAttentionRef,
    SpectralSwitchMuonR,
    StableAttentionSoftmaxRef,
    TPSizeInvariantLinearRef,
    UNorMuon,
    amuse_beta,
    build_frontier_optimizer,
    coupled_kronecker_update,
    dion3_update,
    gram_newton_schulz,
    krylov_spectral_bounds,
    krylov_spectral_probe,
    magma_block_update,
    mclip3_svd,
    muloco_pseudogradient,
)
from tinyarch_lab.optim.optimizers import polar_express_msign
from tinyarch_lab.optim.registry import ALL_OPTIMIZERS
from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS

FP64_ATOL = 2e-11


def _close(x, y, atol=FP64_ATOL):
    torch.testing.assert_close(x, y, rtol=0, atol=atol)


def _rand(shape, seed=11, dtype=torch.float64):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _weight(x):
    return torch.nn.Parameter(x.clone())


def _polar(x):
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    return (u * (s > 1e-12)) @ vh


def test_registry_preserves_core_seal():
    assert len(FRONTIER_OPTIMIZERS) >= 21
    assert len(SUPPORTED_OPTIMIZERS) >= 41
    assert set(OPTIMIZER_COST_KEYS) == set(ALL_OPTIMIZERS)
    assert set(SUPPORTED_OPTIMIZERS) <= set(OPTIMIZER_COST_KEYS)
    assert set(FRONTIER_OPTIMIZERS).isdisjoint(SUPPORTED_OPTIMIZERS)
    assert isinstance(build_frontier_optimizer("kl-shampoo", [_weight(torch.ones(2, 3))]), KLShampoo)
    with pytest.raises(ValueError, match="Unknown frontier optimizer"):
        build_frontier_optimizer("nonexistent", [])


@pytest.mark.parametrize("axis", [0, 1])
def test_dion3_selects_l1_rows_and_damps_only_those_rows(axis):
    rows = torch.tensor([[3.0, 3.0, 3.0], [8.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    g = rows.mT if axis else rows
    p = _weight(torch.ones_like(g))
    opt = Dion3([p], lr=0.2, weight_decay=0.1, momentum=0.6, fraction=0.26, axis=axis, ns_steps=8)
    p.grad = g.clone()
    opt.step()
    moment = opt.state[p]["momentum_buffer"]
    expect = rows.clone()
    expect[:2] *= 0.6
    _close(moment, expect.mT if axis else expect)
    updated = p.mT if axis else p
    _close(updated[2:], torch.full_like(rows[2:], 0.98))
    _close(updated[:2], 0.98 - 0.2 * _polar(rows[:2]), atol=2e-6)


def test_dion3_full_uses_full_momentum_orthogonalization():
    buffer, grad = _rand((5, 3)), _rand((5, 3), 52)
    actual, after = dion3_update(buffer, grad, fraction=1.0, axis=1, momentum=0.8, ns_steps=8)
    _close(after, 0.8 * (buffer + grad))
    _close(actual, _polar(buffer + grad), atol=2e-6)
    assert torch.equal(actual, gram_newton_schulz(buffer + grad, 8))


def test_dion3_partial_selection_accepts_fp16():
    grad = torch.tensor([[4.0, 3.0], [1.0, 2.0], [0.0, 2.0]], dtype=torch.float16)
    direction, buffer = dion3_update(torch.zeros_like(grad), grad, fraction=0.3, momentum=0.5)
    _close(direction[0], gram_newton_schulz(grad[:1].float())[0])
    assert torch.count_nonzero(direction[1:]) == 0
    assert torch.equal(buffer, torch.cat((grad[:1] * 0.5, grad[1:])))


@pytest.mark.parametrize("hybrid_ns", [False, True])
def test_auon_update_formula(hybrid_ns):
    g = _rand((3, 5))
    p = _weight(torch.zeros_like(g))
    optimizer = AuON([p], lr=0.3, hybrid_ns=hybrid_ns)
    p.grad = g.clone()
    optimizer.step()
    x = g / g.norm()
    expected = x / (x.cosh().square().mean().sqrt() + 1e-8)
    if hybrid_ns:
        expected = gram_newton_schulz(expected, 1)
    _close(p, -0.3 * expected)


def test_magma_bernoulli_mask_and_alignment_ema_are_blockwise():
    g = torch.tensor([1.0, 2.0, -3.0, -4.0, 1.0])
    m = torch.tensor([1.0, 2.0, 3.0, 4.0, 1.0])
    gen = torch.Generator().manual_seed(4)
    y, damping = magma_block_update(
        torch.ones_like(g),
        m,
        g,
        block_size=2,
        keep_prob=0.5,
        tau=0.5,
        damping_beta=0.75,
        previous=torch.full((3,), 0.25),
        generator=gen,
    )
    expected = 0.75 * 0.25 + 0.25 * torch.tensor([2.0, -2.0, 2.0]).sigmoid()
    _close(damping, expected, atol=1e-7)
    keep = torch.rand(3, generator=torch.Generator().manual_seed(4)) < 0.5
    assert keep.any() and (~keep).any()
    _close(y, (expected * keep).repeat_interleave(2)[:5], atol=1e-7)


@pytest.mark.parametrize("base", ["adamw", "muon"])
def test_magma_resumes_base_state_and_mask_stream(base):
    p = _weight(_rand((5, 7), dtype=torch.bfloat16))
    opt = Magma([p], base=base, block_size=3, keep_prob=0.6, seed=7)
    p.grad = _rand(p.shape, 3).to(p)
    opt.step()
    q = _weight(p)
    resumed = Magma([q], base=base, seed=99)
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    for seed in (4, 5, 6):
        p.grad = q.grad = _rand(p.shape, seed).to(p)
        opt.step()
        resumed.step()
        assert torch.equal(p, q)
    assert torch.equal(opt.state[p]["damping"], resumed.state[q]["damping"])
    assert resumed.state[q]["damping"].dtype == torch.float32


def _root(x, power, eps=1e-6):
    eigenvalues, basis = torch.linalg.eigh(x)
    return basis @ torch.diag(eigenvalues.clamp_min(eps) ** power) @ basis.mT


@pytest.mark.parametrize("optimizer_type", [KLShampoo, OKLS, KLSOAP])
def test_kl_coupled_two_step_fp64_oracle(optimizer_type):
    p = _weight(torch.zeros((3, 5), dtype=torch.float64))
    b1, b2 = 0.6, 0.7
    optimizer = optimizer_type([p], lr=0.1, betas=(b1, b2))
    a, b = torch.eye(3, dtype=p.dtype), torch.eye(5, dtype=p.dtype)
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    expected = torch.zeros_like(p)
    old_u = old_w = None
    for step in (1, 2, 3):
        g = _rand(p.shape, step)
        p.grad = g
        optimizer.step()
        a, b = (
            b2 * a + (1 - b2) * g @ torch.linalg.inv(b) @ g.mT / 5,
            b2 * b + (1 - b2) * g.mT @ torch.linalg.inv(a) @ g / 3,
        )
        _close(optimizer.state[p]["left_cov"], a)
        _close(optimizer.state[p]["right_cov"], b)
        m = b1 * m + (1 - b1) * g
        if optimizer_type is KLSOAP:
            u, w = torch.linalg.eigh(a).eigenvectors, torch.linalg.eigh(b).eigenvectors
            if old_u is not None:
                v = (u.mT @ old_u).square() @ v @ (old_w.mT @ w).square()
            v = b2 * v + (1 - b2) * (u.mT @ g @ w).square()
            normed = (u.mT @ (m / (1 - b1**step)) @ w) / ((v / (1 - b2**step)).sqrt() + 1e-6)
            update = u @ normed @ w.mT
            _close(optimizer.state[p]["basis_second_moment"], v)
            old_u, old_w = u, w
        else:
            direction = (1 - b1) * g + b1 * m if optimizer_type is OKLS else m
            update = _root(a, -0.5) @ direction @ _root(b, -0.5)
        expected = expected - 0.1 * update
        # The first right factor has a repeated null-space eigenvalue.
        # Near-zero projections divided by eps amplify eigensolver roundoff.
        _close(p, expected, atol=2e-9 if optimizer_type is KLSOAP else FP64_ATOL)


def test_coupled_covariance_depends_on_opposite_axis():
    g = _rand((3, 5))
    left, right = torch.eye(3, dtype=g.dtype), torch.eye(5, dtype=g.dtype)
    a, b = coupled_kronecker_update(g, left, right, beta=0.0)
    scaled_a, scaled_b = coupled_kronecker_update(g, left, 4 * right, beta=0.0)
    _close(scaled_a, a / 4)
    _close(scaled_b, b)


def test_independent_decay_survives_zero_lr_and_cosine_reaches_zero():
    p = _weight(torch.ones(3, dtype=torch.float64))
    q = _weight(torch.ones_like(p))
    optimizer = IndependentWD([dict(params=[p], lr=0.0), dict(params=[q], lr=0.5)], delta=0.2, total_steps=2)
    for _ in range(4):
        p.grad = q.grad = torch.zeros_like(p)
        optimizer.step()
    _close(p, torch.full_like(p, 0.8 * 0.9))
    assert torch.equal(q, p)


def test_amuse_evaluates_at_warmed_interpolation_and_exports_average():
    p = _weight(torch.tensor(2.0, dtype=torch.float64))
    optimizer = AMUSE([p], lr=0.2, warmup_steps=2, momentum=0.0, beta_init=0.25, rho=1.0)
    seen = []
    z = x = 2.0
    for step in range(1, 6):
        beta = 0.25 if step <= 2 else 1 - 0.75 * 2 / step
        evaluation_point = (1 - beta) * z + beta * x

        def closure():
            seen.append(p.item())
            optimizer.zero_grad()
            loss = p.square() / 2
            loss.backward()
            return loss

        optimizer.step(closure)
        assert seen[-1] == pytest.approx(evaluation_point, abs=FP64_ATOL)
        lr = 0.2 * min(1.0, step / 2)
        z -= lr * evaluation_point
        x += (z - x) / step
        assert optimizer.average_parameters()[0].item() == pytest.approx(x, abs=FP64_ATOL)
    assert amuse_beta(2, 2, 0.25, 1.0) == 0.25


@pytest.mark.parametrize("bits, code_bytes", [(4, 8), (8, 15)])
def test_lowbit_storage_error_bound_and_resume(bits, code_bytes):
    g = _rand((3, 5), dtype=torch.float32)
    packed = LowBitMuonMomentum.pack(g, bits, block_size=5)
    assert packed.nbytes == code_bytes + 3 * 4
    scales = packed.scales[:, None]
    assert ((LowBitMuonMomentum.unpack(packed) - g).abs() <= scales / 2 + 1e-7).all()
    p = _weight(torch.zeros_like(g))
    optimizer = LowBitMuonMomentum([p], lr=0.125, bits=bits, block_size=5, momentum=0.5)
    p.grad = g
    optimizer.step()
    _close(p, -0.125 * polar_express_msign(0.5 * g), atol=0)
    q = _weight(p)
    resumed = LowBitMuonMomentum([q], bits=bits)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    p.grad = q.grad = -g
    before = p.detach().clone()
    prior = LowBitMuonMomentum.unpack(LowBitMuonMomentum.pack(0.5 * g, bits, 5))
    expected_step = polar_express_msign(prior.lerp(-g, 0.5))
    optimizer.step()
    resumed.step()
    _close(p, before - 0.125 * expected_step, atol=1e-7)
    assert torch.equal(p, q)


@pytest.mark.parametrize("bits", [4, 8])
def test_lowbit_momentum_recovers_subnormal_peaks(bits):
    info = torch.finfo(torch.float32)
    x = torch.tensor([1, 190, -187], dtype=torch.float32) * (info.tiny * info.eps)
    packed = LowBitMuonMomentum.pack(x, bits, block_size=1)
    recovered = LowBitMuonMomentum.unpack(packed)
    assert (packed.scales > 0).all()
    assert (recovered != 0).all()
    assert ((recovered.double() - x.double()).abs() <= packed.scales.double() / 2).all()


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (3, 3)])
def test_aro_rotation_attains_procrustes_trace_maximum(shape):
    gradient = _rand(shape)
    parameter = _weight(torch.zeros_like(gradient))
    optimizer = ARO([parameter], momentum=0, sinkhorn_steps=1)
    parameter.grad = gradient
    optimizer.step()
    rotation = optimizer.state[parameter]["rotation"]
    matrix = gradient.mT if shape[0] > shape[1] else gradient
    balanced = matrix / (matrix.norm(dim=0) * matrix.norm(dim=1, keepdim=True))
    cross = matrix @ (balanced / balanced.norm()).mT
    _close(rotation.mT @ rotation, torch.eye(min(shape), dtype=rotation.dtype))
    _close((rotation * cross).sum(), torch.linalg.svdvals(cross).sum())


def test_muloco_worker_trajectories_and_outer_nesterov():
    p = _weight(torch.tensor([1.0, 2.0], dtype=torch.float64))
    optimizer = MuLoCo([p], lr=0.5, outer_momentum=0.2, inner_lr=0.1, inner_steps=2, momentum=0.0)
    callbacks = [lambda weights: [weights[0]], lambda weights: [3 * weights[0]]]
    start = p.detach().clone()
    local = [start * 0.9**2, start * 0.7**2]
    pseudo = muloco_pseudogradient(start, local)
    optimizer.simulate(callbacks)
    _close(p, start - 0.5 * 1.2 * pseudo)
    _close(optimizer.state[p]["worker_momentum_1"], start * 2.1)
    start = p.detach().clone()
    next_pseudo = start * (1 - (0.9**2 + 0.7**2) / 2)
    optimizer.simulate(callbacks)
    _close(p, start - 0.5 * (next_pseudo + 0.2 * (0.2 * pseudo + next_pseudo)))


@pytest.mark.parametrize("cls", [Aurora, UNorMuon, ARO, BAM, Conda, AdaMuon, Dimuon])
def test_secondary_matrix_optimizers_resume_and_preserve_geometry(cls):
    initial = torch.zeros((7, 4))
    p = _weight(initial)
    optimizer = cls([p], lr=0.03)
    p.grad = _rand(p.shape, 5, dtype=p.dtype)
    optimizer.step()
    direction = (initial - p.detach()) / 0.03
    if cls is Aurora:
        _close(direction.mT @ direction, 4 * torch.eye(4), atol=1e-5)
    if cls is UNorMuon:
        _close(direction.norm(dim=1), torch.full((7,), math.sqrt(4 / 7)), atol=2e-6)
    if cls in (ARO, AdaMuon):
        assert direction.square().mean().sqrt().item() == pytest.approx(0.2, abs=2e-6)
    if cls is BAM:
        _close(direction.norm(dim=1), torch.ones(7), atol=3e-6)
    if cls is Conda:
        assert optimizer.state[p]["basis"].shape == (4, 4)
    if cls is Dimuon:
        assert optimizer.state[p]["momentum_buffer"].dtype == torch.bfloat16
        expected = polar_express_msign(0.1 * p.grad)
        expected *= 2 * (4 / 32) ** 0.175 / expected.norm()
        _close(direction, expected, atol=4e-6)
    q = _weight(p)
    resumed = cls([q])
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    p.grad = q.grad = _rand(p.shape, 8, dtype=p.dtype)
    optimizer.step()
    resumed.step()
    assert torch.equal(p, q)


def test_dimuon_previous_momentum_conditioning_and_global_clip():
    p = _weight(torch.zeros((2, 5, 3)))
    q = _weight(torch.zeros((3, 7)))
    optimizer = Dimuon([p, q], lr=0.03, momentum=0.65, grad_clip_norm=1.5)
    previous = torch.zeros_like(p)
    for step in (1, 2):
        p.grad = _rand(p.shape, 3 * step, p.dtype)
        q.grad = _rand(q.shape, 7 * step, q.dtype)
        before = p.detach().clone()
        clip = 1.5 / torch.cat((p.grad.flatten(), q.grad.flatten())).norm()
        mixed = previous * 0.65 + 0.35 * p.grad * clip
        if step == 1:
            direction = polar_express_msign(mixed)
        else:
            rows = previous.square().sum(-1, keepdim=True)
            cols = previous.square().sum(-2, keepdim=True)
            left = (rows / rows.amax(-2, keepdim=True) + 1e-4).pow(-0.25)
            right = (cols / cols.amax(-1, keepdim=True) + 1e-4).pow(-0.25)
            direction = left * polar_express_msign(left * mixed * right) * right
        target = math.sqrt(3) * (3 / 32) ** 0.175
        scaled = target * direction / direction.norm(dim=(-2, -1), keepdim=True)
        optimizer.step()
        _close(p, before - 0.03 * scaled, atol=3e-7)
        stored = optimizer.state[p]["momentum_buffer"]
        assert stored.dtype == torch.bfloat16
        # The independent FP32 EMA can straddle an exact BF16 rounding midpoint.
        half_ulp = torch.exp2(mixed.abs().log2().floor() - 8)
        assert ((stored.float() - mixed).abs() <= half_ulp + 2e-8).all()
        previous = stored.float()


def test_pisa_primal_dual_recurrence_and_consensus():
    p = _weight(torch.tensor([2.0, 3.0], dtype=torch.float64))
    optimizer = PISA([p], lr=0.4, gamma=0.8, rho=0.7, beta=0.0, max_diagonal=2.0, weight_decay=0.1)
    dual = torch.zeros_like(p)
    for step, g in enumerate((torch.tensor([0.5, -3.0]), torch.tensor([1.0, -0.2])), 1):
        g = g.to(p)
        p.grad = g
        old = p.detach().clone()
        penalty = 2.5 / 0.8**step
        primal = old - (dual + g) / (penalty + 0.7 * g.abs().clamp_max(2.0))
        dual = dual + penalty * (primal - old)
        optimizer.step()
        _close(optimizer.state[p]["primal"], primal)
        _close(optimizer.state[p]["dual"], dual)
        _close(p, (penalty * primal + dual) / (penalty + 0.1))


def test_pisa_heterogeneous_weighted_partitions():
    p = _weight(torch.tensor([2.0, 3.0], dtype=torch.float64))
    opt = PISA([p], lr=0.5, gamma=1.0, rho=0.4, beta=0.0)
    curvature = torch.tensor([[1.0, 2.0], [2.0, 0.5]], dtype=p.dtype)
    duals = torch.zeros_like(curvature)
    expected = p.detach().clone()
    callbacks = [lambda weights, c=c: [weights[0] * c] for c in curvature]
    for _ in range(2):
        gradients = curvature * expected
        offsets = -(duals + gradients) / (2 + 0.4 * gradients.abs().clamp_max(1.0))
        primal = expected + offsets
        duals = duals + 2 * offsets
        expected = 0.25 * (primal[0] + duals[0] / 2) + 0.75 * (primal[1] + duals[1] / 2)
        opt.step(partitions=callbacks, partition_weights=[1.0, 3.0])
        _close(p, expected)
        _close(opt.state[p]["dual_1"], duals[1])


def test_nexus_callbacks_use_updated_inner_model():
    p = _weight(torch.tensor([1.0, 0.0], dtype=torch.float64))
    optimizer = NexusSGD([p], lr=0.5, inner_lr=0.2, outer="sgd")
    visited = []

    def first(weights):
        visited.append(weights[0].detach().clone())
        return (torch.tensor([1.0, 0.0], dtype=p.dtype),)

    def second(weights):
        visited.append(weights[0].detach().clone())
        return (torch.stack((weights[0][0], weights[0][0].new_tensor(1.0))),)

    optimizer.step(minibatches=[first, second])
    _close(visited[1], torch.tensor([0.8, 0.0], dtype=p.dtype))
    second_dir = torch.tensor([0.8, 1.0], dtype=p.dtype)
    expected = visited[0] - 0.1 * (torch.tensor([1.0, 0.0], dtype=p.dtype) + second_dir / second_dir.norm())
    _close(p, expected)


@pytest.mark.parametrize("mode", ["newton", "polar"])
def test_feature_newton_observed_covariance_fp64_oracle(mode):
    x = _rand((11, 4), 75)
    y = _rand((7, 4), 35)
    g = _rand((3, 4), 12)
    p = _weight(torch.zeros_like(g))
    optimizer = FeatureNewtonMuonCov([p], lr=0.025, beta=0.25, momentum=0.0, mode=mode)
    p.grad = g
    with pytest.raises(RuntimeError, match="Call observe"):
        optimizer.step()
    optimizer.observe(p, x)
    optimizer.observe(p, y)
    cov = 0.75 * (0.25 * x.mT @ x + y.mT @ y)
    optimizer.step()
    _close(optimizer.state[p]["activation_cov"], cov)
    root = _root(cov, -0.5)
    expected = torch.linalg.solve(cov, g.mT) if mode == "newton" else root @ _polar(root @ g.mT)
    _close(p, -0.025 * expected.mT)


def test_mclip_uses_individual_caps_and_krylov_catches_missed_direction():
    w = torch.diag(torch.tensor([10.0, 4.0, 1.0], dtype=torch.float64))
    assert torch.equal(mclip3_svd(w, 5.0), torch.diag(w.diag().clamp_max(5.0)))
    x = _rand((9, 5))
    known = torch.linalg.svdvals(x)[0]
    lower, upper = krylov_spectral_bounds(x, 2)
    assert lower <= known <= upper
    lower, upper = krylov_spectral_bounds(x, 5)
    assert lower <= known + FP64_ATOL <= upper + 2 * FP64_ATOL
    assert upper - lower <= FP64_ATOL


def test_krylov_probe_matches_simple_top_singular_value_derivative():
    w = _rand((4, 7)).requires_grad_()
    expected = torch.linalg.svdvals(w)[0]
    (gold,) = torch.autograd.grad(expected, w)
    probe = krylov_spectral_probe(w, steps=4)
    (grad,) = torch.autograd.grad(probe, w)
    _close(probe, expected)
    _close(grad, gold)


def test_spectral_switch_matches_scaled_rotation_and_preserves_every_singular_value():
    w, g = _rand((3, 5)), _rand((3, 5), 23)
    p = _weight(w)
    optimizer = SpectralSwitchMuonR([p], lr=0.05, momentum=0.0, switch_step=2)
    p.grad = g
    optimizer.step()
    w = w - 0.05 * _polar(g)
    _close(p, w)
    eta = -0.05 * math.sqrt(3) / (2 * w.norm())
    left, right = g @ w.mT, g.mT @ w
    rotated = torch.matrix_exp(eta * (left - left.mT)) @ w @ torch.matrix_exp(eta * (right.mT - right))
    optimizer.step()
    _close(p, rotated)
    _close(torch.linalg.svdvals(p), torch.linalg.svdvals(w))
    assert ((p - w) * g).sum() < 0


def test_dual_clip_distinguishes_spectral_nuclear_and_euclidean():
    g = torch.diag(torch.tensor([3.0, 4.0], dtype=torch.float64))
    _close(NonEuclideanDualClipper(2.0, "spectral")(g), g * (2 / 7))
    _close(NonEuclideanDualClipper(2.0, "nuclear")(g), g / 2)
    _close(NonEuclideanDualClipper(2.0, "euclidean")(g), g * 0.4)


@pytest.mark.parametrize("smooth", [False, True])
def test_sagebwd_int8_forward_and_backward_against_fp64(smooth):
    q = _rand((2, 2, 11, 13), 25, torch.float32).requires_grad_()
    k = _rand((2, 2, 15, 13), 29, torch.float32).requires_grad_()
    v = _rand((2, 2, 15, 7), 50, torch.float32).requires_grad_()
    upstream = _rand((2, 2, 11, 7), 18, torch.float32)
    valid = torch.ones((2, 1, 11, 15), dtype=torch.bool)
    valid[0, :, 7, :] = False
    valid[1, :, :, 10:] = False
    attention = SageBwdAttentionRef(4, 6, smooth_k=smooth, smooth_v=smooth)
    out, lse = attention(q, k, v, valid)
    gradients = attention.backward(q, k, v, upstream, out, lse, valid)

    q64, k64, v64 = [x.detach().double().requires_grad_() for x in (q, k, v)]
    scores = (q64 @ k64.mT / math.sqrt(13)).masked_fill(~valid, -torch.inf)
    rows = valid.expand(2, 2, 11, 15).any(-1)
    safe_scores = scores.masked_fill(~rows[..., None], 0.0)
    probability = safe_scores.softmax(-1).masked_fill(~valid, 0.0)
    gold = probability @ v64
    dq, dk, dv, ds = torch.autograd.grad(gold, (q64, k64, v64, scores), upstream.double())
    assert torch.isneginf(lse[~rows]).all()
    assert torch.count_nonzero(out[~rows]) == 0
    for got, expected, atol in (
        (out, gold, 0.026),
        (lse[rows], scores.logsumexp(-1)[rows], 0.016),
        (gradients.dS, ds, 0.036),
        (gradients.dQ, dq, 0.040),
        (gradients.dK, dk, 0.040),
        (gradients.dV, dv, 0.036),
    ):
        _close(got.double(), expected, atol=atol)
    out.backward(upstream)
    assert torch.equal(q.grad, gradients.dQ)
    assert torch.equal(k.grad, gradients.dK)
    assert torch.equal(v.grad, gradients.dV)


def test_sage_large_value_dot_product_has_finite_nonzero_gradient():
    q = torch.tensor([[0.0, 1.0]], requires_grad=True)
    k = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], requires_grad=True)
    v = torch.tensor([[512.0], [1024.0]], requires_grad=True)
    out, _ = SageBwdAttentionRef()(q, k, v)
    out.backward(torch.full_like(out, 256))
    _close(q.grad, torch.tensor([[-65536.0, 0.0]]) / math.sqrt(2), atol=1600)
    _close(k.grad, torch.tensor([[0.0, -32768.0], [0.0, 32768.0]]) / math.sqrt(2), atol=1600)
    _close(v.grad, torch.full_like(v, 128))


def test_sage_causal_smoothing_is_invariant_to_future_outliers():
    op = SageBwdAttentionRef(3, 4, causal=True, smooth_k=True, smooth_v=True)
    q, k, v = [_rand((5, 7), seed, torch.float32) for seed in (1, 2, 3)]
    direct, lse = op(q, k, v)
    k[3:] = 4000.0
    v[3:] = -4000.0
    padded, padded_lse = op(q, k, v)
    assert torch.equal(direct[:3], padded[:3])
    assert torch.equal(lse[:3], padded_lse[:3])
    gradients = op.backward(q, k, v, torch.ones_like(q), padded, padded_lse)
    assert torch.count_nonzero(gradients.dS.triu(1)) == 0


def test_mxfp4_exact_transpose_sharing_and_partial_blocks():
    x = _rand((2, 7, 9), 87, torch.float32)
    x[..., 4:, 4:] *= 10
    quantizer = MXFP4MoEQuantizer(block_size=4)
    blocks = quantizer.quantize(x, matrix_blocks=True)
    assert blocks.scales.shape == (2, 2, 3)
    assert blocks.codes.dtype == torch.uint8
    assert torch.equal(blocks.transpose().dequantize(), blocks.dequantize().mT)
    assert torch.equal(blocks.transpose().codes, quantizer.quantize(x.mT, matrix_blocks=True).codes)
    assert torch.equal(blocks.scales.log2(), blocks.scales.log2().round())
    assert quantizer.quantize(x).scales.shape == (2, 7, 3)


def test_mxfp4_rounding_hysteresis_and_qaf_phase_boundary():
    quantizer = MXFP4MoEQuantizer(block_size=2, stochastic=True)
    x = torch.tensor([6.0, 1.25]).expand(4096, 2)
    q = quantizer.quantize(x, generator=torch.Generator().manual_seed(1)).dequantize()
    assert set(q[:, 1].unique().tolist()) == {1.0, 1.5}
    assert q[:, 1].mean().item() == pytest.approx(1.25, abs=0.012)
    quantizer = MXFP4MoEQuantizer(block_size=2, hysteresis=0.1)
    previous = quantizer.quantize(torch.tensor([6.0, 1.23]))
    noisy = torch.tensor([6.0, 1.27])
    assert quantizer.quantize(noisy).dequantize()[1] == 1.5
    assert quantizer.quantize(noisy, previous=previous).dequantize()[1] == 1.0
    policy = QAFQuantPolicy(3, quantizer)
    assert torch.equal(policy(noisy, 3), policy(noisy, 2, backward=True))
    assert policy(noisy, 3, backward=True).dtype == torch.bfloat16
    assert torch.equal(policy(noisy, 3, backward=True), noisy.bfloat16())


def test_mxfp4_weight_gradient_uses_shared_token_axis_rotation():
    # Arbitrary non-power-of-two tokens exercise padding. Identical token
    # columns must stay identical across both rotated operands.
    activations = torch.zeros((5, 3))
    d_out = torch.zeros((5, 2))
    activations[0] = torch.tensor([1.0, -2.0, 1.0])
    d_out[0] = torch.tensor([2.0, -2.0])
    ref = MXFP4MoEQuantizer(block_size=4)
    expected = d_out.mT @ activations
    _close(ref.weight_gradient(d_out, activations), expected, atol=0.51)


def test_mxfp4_grouped_expert_forward_and_backward_match_separate_experts():
    quantizer = MXFP4MoEQuantizer(block_size=4)
    activations = _rand((3, 7, 5), 4, torch.float32)
    weights = _rand((3, 9, 5), 8, torch.float32)
    d_out = _rand((3, 7, 9), 6, torch.float32)
    packed = quantizer.quantize(weights, matrix_blocks=True)
    out = quantizer.linear(activations, packed)
    dx = quantizer.input_gradient(d_out, packed)
    dw = quantizer.weight_gradient(d_out, activations)
    for i in range(len(weights)):
        w = quantizer.quantize(weights[i], matrix_blocks=True)
        _close(out[i], quantizer.linear(activations[i], w), atol=1e-6)
        _close(dx[i], quantizer.input_gradient(d_out[i], w), atol=1e-6)
        _close(dw[i], quantizer.weight_gradient(d_out[i], activations[i]), atol=1e-6)


def test_munit_initialization_linear_and_residual_variance():
    gen = torch.Generator().manual_seed(47)
    w = torch.empty(128, 256)
    MunitScalingHelper.init_weight_(w, generator=gen)
    x = torch.randn((512, 256), generator=gen)
    residual = torch.randn((512, 128), generator=gen)
    out = MunitScalingHelper.linear(x, w)
    _close(out, torch.nn.functional.linear(x, w / 16), atol=0)
    assert w.var().item() == pytest.approx(1.0, abs=0.03)
    assert out.var().item() == pytest.approx(1.0, abs=0.04)
    mixed = MunitScalingHelper.residual(residual, out, alpha=0.3)
    assert mixed.var().item() == pytest.approx(1.0, abs=0.03)


def test_seglu_starts_at_exact_identity_and_stays_continuous():
    head = MultiMaxVocabHead(threshold=1000.0)
    logits = torch.tensor([1e-6, 999.0, 1000.0, 1001.0, 3000.0])
    assert torch.equal(head(logits), logits)
    with torch.no_grad():
        head.head_slope.fill_(2.0)
        head.tail_slope.fill_(0.5)
    expected = torch.tensor([999.999999 / 2 + 1e-6, 999.5, 1000.0, 1002.0, 5000.0])
    _close(head(logits), expected, atol=1e-6)


def test_seglu_preserves_vocabulary_masks_and_gradient():
    head = MultiMaxVocabHead()
    logits = torch.tensor([-torch.inf, -1.0, 2.0], requires_grad=True)
    output = head(logits)
    assert torch.equal(output, logits)
    output.log_softmax(-1)[-1].backward()
    assert logits.grad[0] == 0
    assert torch.isfinite(head.head_slope.grad)
    assert torch.isfinite(head.tail_slope.grad)


def test_prequant_centering_uses_valid_row_mean_before_downcast():
    x = torch.tensor([[1024.0, 1025.0, 1027.0, 1e9], [7.0, 8.0, 9.0, 10.0]])
    mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    output = PreQuantScoreCentering()(x, mask)
    expected = (x[0, :3] - x[0, :3].mean()).bfloat16()
    assert torch.equal(output[0, :3], expected)
    assert torch.isneginf(output[~mask]).all()
    assert torch.unique(x[0, :3].bfloat16()).numel() == 1
    seen = []
    ref = PreQuantScoreCentering(qdq=lambda centered: seen.append(centered) or centered.round())
    ref(x, mask)
    assert seen[0].dtype == torch.float32
    assert torch.count_nonzero(seen[0][~mask]) == 0


@pytest.mark.parametrize("log", [False, True])
def test_stable_softmax_forward_vjp_and_lse_match_fp64(log):
    scores = _rand((3, 7)).requires_grad_()
    mask = torch.tensor([[True, False, True, True, False, True, True], [True] * 7, [False] * 7])
    reference = StableAttentionSoftmaxRef()
    output, lse = reference(scores, mask, log=log, return_lse=True)
    torch_score = scores.masked_fill(~mask, -torch.inf)
    dense_input = torch_score[:2]
    expected = dense_input.log_softmax(-1) if log else dense_input.softmax(-1)
    _close(output[:2], expected)
    _close(lse[:2], dense_input.logsumexp(-1))
    assert torch.isneginf(lse[2])
    tangent = _rand((3, 7), 47)
    (expected_grad,) = torch.autograd.grad(expected, scores, tangent[:2].masked_fill(~mask[:2], 0.0), retain_graph=True)
    (actual,) = torch.autograd.grad(output, scores, tangent, retain_graph=True)
    _close(actual, expected_grad)
    _close(reference.vjp(scores, tangent, mask, log=log), expected_grad)
    (lse_grad,) = torch.autograd.grad(lse, scores, torch.ones_like(lse))
    _close(lse_grad, torch.cat((dense_input.softmax(-1), torch.zeros_like(scores[2:]))))


@pytest.mark.parametrize("log", [False, True])
def test_stable_softmax_accepts_empty_key_axis(log):
    reference = StableAttentionSoftmaxRef()
    scores = torch.empty(2, 3, 0, requires_grad=True)
    output, lse = reference(scores, return_lse=True, log=log)
    assert output.shape == scores.shape
    assert lse.shape == (2, 3) and torch.isneginf(lse).all()
    assert torch.autograd.grad(lse.sum(), scores)[0].shape == scores.shape
    assert reference.vjp(scores, output, log=log).shape == scores.shape


def test_stable_softmax_preserves_cancelled_winner_gradient():
    x = torch.tensor([[0.0, -24.0, -36.0]], requires_grad=True)
    ref = StableAttentionSoftmaxRef()
    log_probability = ref(x, log=True)
    loss = -log_probability[0, 0]
    loss.backward()
    mass = math.exp(-24.0) + math.exp(-36.0)
    assert loss.item() == pytest.approx(math.log1p(mass), rel=1e-6)
    assert x.grad[0, 0].item() == pytest.approx(-mass / (1 + mass), rel=1e-6)
    assert torch.softmax(x.detach(), -1)[0, 0] == 1.0


def test_ptgc_clips_only_valid_spiking_token_gradients():
    x = _rand((3, 4)).requires_grad_()
    g = torch.tensor([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0], [2.0, 0.0, 0.0, 0.0]], dtype=x.dtype)
    mask = torch.tensor([True, True, False])
    clamp = PTGCHiddenClamp(1.0, eps=1e-12)
    out = clamp(x, mask)
    assert torch.equal(out, x)
    (out * g).sum().backward()
    expected = g.clone()
    expected[0] /= 5
    _close(x.grad, expected)
    stats = clamp.clip_statistics(g, mask)
    assert stats["clipped"].tolist() == [True, False, False]
    assert stats["count"] == 1 and stats["rate"] == 0.5
    assert PTGCHiddenClamp(None)(x) is x


def test_polycom_powers():
    c = [1.0, -2.0, 0.5]
    preactivation = _rand((3, 5)).requires_grad_()
    poly = PolyComActivation(c)
    relu = preactivation.relu()
    _close(poly(preactivation), 1 - 2 * relu + 0.5 * relu.square())
    normed = PolyComActivation(c, mode="norm")
    expected = (
        1 / math.sqrt(5)
        - 2 * torch.nn.functional.normalize(preactivation)
        + 0.5 * torch.nn.functional.normalize(preactivation.square())
    )
    _close(normed(preactivation), expected)
    normed(preactivation).sum().backward()
    assert normed.coefficients.grad.abs().sum() > 0


def test_any4_lloyd_max_and_odd_packed_nibbles():
    clusters = torch.arange(16, dtype=torch.float64).square()
    fitted = Any4Codebook.fit(clusters.repeat_interleave(20))
    _close(fitted.levels, clusters)
    x = clusters[[3, 7, 15, 1, 5]]
    packed = fitted.pack(x)
    assert packed.tolist() == [0x73, 0x1F, 0x05]
    assert packed.nbytes == 3
    assert torch.equal(fitted.unpack(packed, x.shape), x)
    with pytest.raises(ValueError, match="byte count"):
        fitted.unpack(packed, (7,))


def test_bitnet_uses_ternary_integer_accumulation():
    x = torch.tensor([[127.0, 6.0, -8.0], [-254.0, 10.0, 2.0]])
    w = torch.tensor([[1.0, 0.0, -1.0], [0.0, -1.0, 1.0]])
    aq = torch.tensor([[127, 6, -8], [-127, 5, 1]])
    expected = torch.stack((aq[:, 0] - aq[:, 2], aq[:, 2] - aq[:, 1]), -1)
    expected = expected * torch.tensor([[1.0], [2.0]]) * (2 / 3)
    _close(BitNet158IntRef()(x, w), expected, atol=1e-6)


def test_batch_invariant_attention_is_bitwise_padded_reordered_and_chunked():
    op = BatchInvariantAttentionRef(feature_tile=5, key_tile=4, causal=True)
    q = _rand((5, 23), 28, torch.float32)
    k = _rand((11, 23), 18, torch.float32)
    v = _rand((11, 7), 9, torch.float32)
    qpos = torch.arange(6, 11)
    kpos = torch.arange(11)
    native, lse = op(q, k, v, query_positions=qpos, return_lse=True)
    pad = 14
    k2 = torch.cat((k, torch.full((pad, 23), torch.nan)))
    v2 = torch.cat((v, torch.full((pad, 7), torch.nan)))
    key_order = torch.randperm(11 + pad, generator=torch.Generator().manual_seed(2))
    keys = torch.stack((_rand(k2.shape, 31, k.dtype), k2[key_order]))
    values = torch.stack((_rand(v2.shape, 32, v.dtype), v2[key_order]))
    mask = torch.stack((torch.ones_like(key_order, dtype=torch.bool), key_order < 11))[:, None]
    order = torch.tensor([3, 2, 1, 4, 0])
    qs = torch.stack((_rand(q.shape, 33, q.dtype), q[order]))
    key_positions = torch.stack((torch.arange(11 + pad), key_order))
    query_positions = torch.stack((qpos, qpos[order]))
    batched, lse_batch = op(
        qs, keys, values, mask, key_positions=key_positions, query_positions=query_positions, return_lse=True
    )
    assert torch.equal(native, batched[1, order.argsort()])
    assert torch.equal(lse, lse_batch[1, order.argsort()])
    assert torch.equal(native[:2], op(q[:2], k[:8], v[:8], query_positions=qpos[:2]))
    scores = q.double() @ k.double().mT / math.sqrt(23)
    scores = scores.masked_fill(qpos[:, None] < kpos, -torch.inf)
    _close(native.double(), scores.softmax(-1) @ v.double(), atol=4e-7)
    _close(lse.double(), scores.logsumexp(-1), atol=4e-7)


def test_tp_linear_is_bitwise_across_shard_sizes_and_batch_order():
    op = TPSizeInvariantLinearRef(feature_tile=7)
    x = _rand((3, 5, 37), 43, torch.float32)
    w = _rand((11, 37), 55, torch.float32)
    b = _rand((11,), 42, torch.float32)
    dense = op(x, w, b)
    for tp_size in (1, 2, 3, 8, 37):
        assert torch.equal(op(x, w, b, tp_size=tp_size), dense)
    assert torch.equal(op(x[1], w, b), dense[1])
    assert torch.equal(op(x.flip(0), w, b), dense.flip(0))
    _close(dense.double(), x.double() @ w.double().mT + b.double(), atol=4e-6)


def test_batch_invariant_attention_gqa_matches_expanded_heads_and_empty_rows():
    op = BatchInvariantAttentionRef(feature_tile=3, key_tile=3)
    q = _rand((2, 6, 3, 9), 40, torch.float32)
    k = _rand((2, 2, 5, 9), 41, torch.float32)
    v = _rand((2, 2, 5, 7), 42, torch.float32)
    mask = torch.ones((2, 1, 3, 5), dtype=torch.bool)
    mask[1, :, -1] = False
    positions = torch.tensor([[11, 9, 10, 12, 8], [7, 6, 3, 2, 1]])
    gqa, lse = op(q, k, v, mask, key_positions=positions, return_lse=True)
    expanded = op(q, k.repeat_interleave(3, -3), v.repeat_interleave(3, -3), mask, key_positions=positions)
    assert torch.equal(gqa, expanded)
    assert torch.count_nonzero(gqa[1, :, -1]) == 0
    assert torch.isneginf(lse[1, :, -1]).all()


def test_request_keyed_gumbel_is_bitwise_across_request_and_vocab_tiles():
    rng = RequestKeyedGumbelRNG(1234)
    request_ids = ["a", 1, "1"]
    vocab = torch.arange(23)
    draws = rng(request_ids, 8, vocab)
    assert draws.dtype == torch.float64
    stitched = torch.cat([rng(request_ids[::-1], 8, part) for part in vocab.split(4)], dim=-1)
    assert torch.equal(draws, stitched.flip(0))
    assert torch.equal(draws[0, 7:15], rng(["a"], 8, vocab[7:15])[0])
    assert not torch.equal(draws[1], draws[2])
    assert not torch.equal(draws, rng(request_ids, 9, vocab))
    assert torch.isfinite(draws).all()


def test_alp_noise_and_learned_scale_gradient():
    policy = ALPPerturbedPolicy(4, sigma_init=0.2).double()
    x = _rand((2, 3))
    eps = torch.ones_like(x)
    perturbed = policy(x, 2, eps)
    _close(perturbed, x + 0.2, atol=1e-8)
    perturbed.sum().backward()
    grad = policy.raw_sigma.grad
    assert grad.nonzero().flatten().tolist() == [2]
    assert grad[2].item() == pytest.approx(6 * (1 - math.exp(-0.2)), abs=1e-7)
