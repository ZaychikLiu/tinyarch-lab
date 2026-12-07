"""Frontier plugins: LM contract, causal streaming and equation-level CPU oracles."""

import math

import pytest
import torch
from torch.nn import functional as F

from tinyarch_lab.methods import (
    cubit_kernel as cubit,
)
from tinyarch_lab.methods import (
    gdn2_diag_ellipsoid as gdn,
)
from tinyarch_lab.methods import (
    hla2_paper as hla2,
)
from tinyarch_lab.methods import (
    lla_local_linear as lla,
)
from tinyarch_lab.methods import (
    m2rnn_paper as m2,
)
from tinyarch_lab.methods import (
    memory_caching_rnn as memory,
)
from tinyarch_lab.methods import (
    transmamba,
)
from tinyarch_lab.models.macro.moe import DenseFFN
from tinyarch_lab.models.plugins import build_plugin_model

PLUGINS = (
    "gdn2_diag_ellipsoid",
    "lla_local_linear",
    "cubit_kernel",
    "memory_caching_rnn",
    "transmamba",
    "inplace_ttt_ffn",
    "hla2_paper",
    "m2rnn_paper",
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def assert_parity(label, actual, expected, tolerance=1e-4):
    error = (actual - expected).abs().max().item()
    print(f"{label} max_abs_error={error:.9g}")
    assert error < tolerance


def qkv(dtype=torch.float32):
    rng = torch.Generator().manual_seed(123)
    return tuple(torch.randn(2, 3, 9, width, generator=rng, dtype=dtype) for width in (4, 4, 3))


@pytest.mark.parametrize("name", PLUGINS)
def test_default_lm_gradient_and_causal_prefix(name):
    torch.manual_seed(7)
    model = build_plugin_model(name).eval()
    ids = torch.randint(0, model.config.vocab_size, (2, 9))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % model.config.vocab_size
    with torch.no_grad():
        logits = model(ids)["logits"]
        other = model(changed)["logits"]
    assert_parity(f"{name} logits prefix", logits[:, :4], other[:, :4], 1e-5)
    model.train()
    loss = model(ids, targets=ids)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    bad = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not bad


def test_gdn2_ellipsoid_explicit_inverse_svd_and_chunk():
    q, k, v = qkv(torch.float64)
    k = F.normalize(k, dim=-1)
    decay = torch.linspace(0.92, 0.997, 4, dtype=k.dtype).expand_as(k)
    direction = q - (q * k).sum(-1, keepdim=True) * k
    j = k + direction * torch.linspace(0.01, 3, 9, dtype=k.dtype).reshape(1, 1, -1, 1)
    coordinate = torch.tensor([0.3, -3, -2, -1, 0, 1, 2, 3, 4], dtype=k.dtype)
    j = j + coordinate.reshape(1, 1, -1, 1) * k
    eye = torch.eye(4, dtype=k.dtype)
    metric = torch.linalg.inv(torch.diag_embed(decay.reciprocal().square() - 1) + k.unsqueeze(-1) * k.unsqueeze(-2))

    def energy(offset):
        return (offset.unsqueeze(-2) @ metric @ offset.unsqueeze(-1))[..., 0, 0]

    rejected = energy(j - k) > 1
    assert rejected.any() and (~rejected).any()
    radius = energy(k).rsqrt()
    coordinate = (j * k).sum(-1) - 1
    perp = j - k - coordinate.unsqueeze(-1) * k
    vertex = (-coordinate * (k.unsqueeze(-2) @ metric @ perp.unsqueeze(-1))[..., 0, 0] / energy(perp)).clamp(0, 1)
    segment_mins = energy(coordinate.unsqueeze(-1) * k + vertex.unsqueeze(-1) * perp)
    can_use_segment = segment_mins <= 1
    anchor = 1 + torch.where(can_use_segment, coordinate, coordinate.clamp(-radius, radius))
    anchor_offset = (anchor - 1).unsqueeze(-1) * k
    step = j - k - anchor_offset
    low = torch.where(can_use_segment & (coordinate.abs() > radius), vertex, 0)
    high = torch.ones_like(radius)
    for _ in range(52):
        middle = (low + high) / 2
        keep = energy(anchor_offset + middle.unsqueeze(-1) * step) <= 1 + 4e-15
        low, high = torch.where(keep, middle, low), torch.where(keep, high, middle)
    expected_j = torch.where(rejected.unsqueeze(-1), k + anchor_offset + low.unsqueeze(-1) * step, j)
    guarded = gdn.project_write(k, j, decay)
    assert_parity("GDN2 FP64 Sherman–Morrison vs explicit inverse and bisection", guarded, expected_j, 2e-7)
    assert energy(guarded - k).max() <= 1 + 1e-11
    transition = (eye - k.unsqueeze(-1) * guarded.unsqueeze(-2)) @ torch.diag_embed(decay)
    norm = torch.linalg.svdvals(transition)[..., 0].max().item()
    print(f"GDN2 FP64 maximum transition singular value={norm:.12g}")
    assert norm <= 1 + 1e-11
    state = v.new_zeros(2, 3, 4, 3)
    expected = []
    for t in range(q.size(-2)):
        state = transition[..., t, :, :] @ state + k[..., t, :, None] * v[..., t, None, :]
        expected.append((q[..., t, None, :] @ state).squeeze(-2))
    # Stream in FP32 while keeping the explicit oracle in FP64.
    inputs = tuple(x.float() for x in (q, k, j, v, decay))
    first, carry = gdn.scan(*(x[..., :4, :] for x in inputs))
    second, carry = gdn.scan(*(x[..., 4:, :] for x in inputs), state=carry)
    assert_parity("GDN2 FP32 chunk vs FP64 state transition", torch.cat((first, second), -2), torch.stack(expected, -2))
    assert_parity("GDN2 FP32 final state", carry, state)


def test_gdn2_keeps_the_original_segment_if_both_endpoints_are_outside():
    k = F.normalize(torch.ones(2, dtype=torch.float64), dim=-1)
    perp = k * torch.tensor([1, -1])
    decay = torch.tensor([0.999, 0.9], dtype=k.dtype)
    j = 2.03 * k - 0.3 * perp
    guarded = gdn.project_write(k, j, decay)
    assert_parity("GDN2 preserved axial coordinate", guarded @ k, j @ k, 1e-12)
    metric = torch.linalg.inv(torch.diag(decay.reciprocal().square() - 1) + torch.outer(k, k))
    for endpoint in (j, (j @ k) * k):
        assert (endpoint - k) @ metric @ (endpoint - k) > 1
    assert_parity("GDN2 original segment boundary", (guarded - k) @ metric @ (guarded - k), k.new_tensor(1), 1e-12)


def test_lla_centered_weighted_fit_dense_sequential_and_chunk():
    q, k, v = qkv()
    expected = []
    for t in range(q.size(-2)):
        diff = k[..., : t + 1, :].double() - q[..., t : t + 1, :].double()
        weight = torch.softmax(-diff.square().sum(-1) / 2, -1).sqrt().unsqueeze(-1)
        design = F.pad(diff, (1, 0), value=1)
        ridge_rows = torch.eye(5, dtype=diff.dtype)[1:] * math.sqrt(0.1)
        system = torch.cat((weight * design, ridge_rows.expand(2, 3, 4, 5)), -2)
        target = F.pad(weight * v[..., : t + 1, :].double(), (0, 0, 0, 4))
        expected.append(torch.linalg.lstsq(system, target).solution[..., 0, :])
    expected = torch.stack(expected, -2)
    assert_parity("LLA dense vs FP64 weighted least squares", lla.dense(q, k, v), expected)
    sequential, _ = lla.scan(q, k, v)
    assert_parity("LLA sequential vs FP64 weighted least squares", sequential, expected)
    first, carry = lla.scan(q[..., :5, :], k[..., :5, :], v[..., :5, :], chunk_size=3)
    second, _ = lla.scan(q[..., 5:, :], k[..., 5:, :], v[..., 5:, :], carry, chunk_size=3)
    assert_parity("LLA chunk vs FP64 weighted least squares", torch.cat((first, second), -2), expected)
    affine = lla.dense(q.double(), k.double(), 2 + k[..., :1].double(), ridge=1e-8)
    assert_parity("LLA FP64 affine intercept with small ridge", affine[..., 5:, :], 2 + q[..., 5:, :1].double())


@pytest.mark.parametrize("kernel", ["rbf", "poly2", "linear"])
def test_cubit_damped_causal_kernel_solve_and_gradients(kernel):
    q, k, v = qkv()
    q, k, v, regression = (x.requires_grad_() for x in (q, k, v, q.flip(-2)))
    scale = torch.linspace(0.5, 1.5, v.size(-2)).reshape(1, 1, -1, 1)
    targets = v / scale
    out, _ = cubit.scan(q, k, targets, regression=regression, kernel=kernel)
    oracle = cubit.dense(
        q.double(), k.double(), v.double() / scale.double(), regression=regression.double(), kernel=kernel
    )
    assert_parity(f"Cubit {kernel} triangular vs FP64 direct solve", out, oracle)
    first, carry = cubit.scan(
        q[..., :4, :], k[..., :4, :], targets[..., :4, :], regression=regression[..., :4, :], kernel=kernel
    )
    second, _ = cubit.scan(
        q[..., 4:, :], k[..., 4:, :], targets[..., 4:, :], carry, regression=regression[..., 4:, :], kernel=kernel
    )
    assert_parity(f"Cubit {kernel} chunks", torch.cat((first, second), -2), oracle)
    for left, right in zip(
        torch.autograd.grad(out.square().mean(), (q, k, v, regression)),
        torch.autograd.grad(oracle.square().mean(), (q, k, v, regression)),
    ):
        assert_parity(f"Cubit {kernel} input gradient", left, right)


@pytest.mark.parametrize("name", ["cubit_kernel", "lla_local_linear"])
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("ridge", 1e-8),
        ("ridge", 0.0),
        ("bandwidth", 1e-23),
        ("bandwidth", -1.0),
        ("bandwidth", math.nan),
    ],
)
def test_kernel_plugin_rejects_unsafe_settings(name, option, value):
    with pytest.raises(ValueError, match=option):
        build_plugin_model(name, **{option: value})


def test_kernel_plugins_at_safe_minimum_with_identical_rows():
    q = k = torch.ones(1, 1, 2, 2)
    v = torch.tensor([[[[2.0], [3.0]]]])
    ridge, bandwidth = 1e-4, 1e-3
    out, _ = cubit.scan(q, k, v, bandwidth=bandwidth, ridge=ridge)
    system = torch.tensor([[1 + ridge, 0], [0.5, 0.5 + ridge]], dtype=torch.float64)
    solved = torch.linalg.solve(system, v.double())
    expected = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float64) @ solved
    assert_parity("Cubit duplicate regression rows", out, expected)
    out = lla.dense(q, k, v, bandwidth=bandwidth, ridge=ridge)
    assert_parity("LLA identical key rows give causal running means", out, torch.tensor([[[[2.0], [2.5]]]]))


@pytest.mark.parametrize("retrieval", ["gated", "sparse_topk", "off"])
def test_memory_snapshot_selection_and_bounded_stream(retrieval):
    q, k, v = qkv()
    k = F.normalize(k, dim=-1)
    decay, beta = q[..., :1].sigmoid(), k[..., :1].sigmoid()
    inputs = q, k, v, decay, beta
    options = dict(snapshot_stride=2, max_snapshots=2, retrieval=retrieval, top_k=1)
    full, full_state = memory.scan(*inputs, **options)
    first, state = memory.scan(*(x[..., :3, :] for x in inputs), **options)
    second, state = memory.scan(*(x[..., 3:7, :] for x in inputs), state=state, **options)
    last, state = memory.scan(*(x[..., 7:, :] for x in inputs), state=state, **options)
    assert_parity(f"Memory {retrieval} chunk", torch.cat((first, second, last), -2), full)
    assert_parity(f"Memory {retrieval} state", state[0], full_state[0])
    baseline, _ = memory.scan(*inputs, retrieval="off")
    assert_parity(f"Memory {retrieval} before snapshot", full[..., :2, :], baseline[..., :2, :])
    if retrieval == "off":
        assert state[2] == () and state[3] == 0
    else:
        assert len(state[2]) == 2 and state[3] == 1
        assert (full[..., 2:, :] - baseline[..., 2:, :]).abs().max() > 0.01
        for saved, stop in zip(state[2], (6, 8)):
            _, uncached = memory.scan(*(x[..., :stop, :] for x in inputs), retrieval="off")
            assert_parity(f"Memory {retrieval} snapshot ending at {stop}", saved[1], uncached[0])


@pytest.mark.parametrize("cut", [0, 4, 9])
def test_transmamba_prefix_conversion_and_endpoints(cut):
    q, k, v = qkv()
    step = (0.3 * q[..., :1] + k[..., :1]).sigmoid()
    decay = torch.tensor([0.3, 1.2, 2.1]).reshape(3, 1)
    mixed, _ = transmamba.scan(q, k, v, cut, step=step, decay=decay)
    parts = []
    if cut:
        attn = q[..., :cut, :] @ k[..., :cut, :].transpose(-1, -2) / 2
        mask = torch.ones((cut, cut), dtype=torch.bool).triu(1)
        parts.extend((attn.masked_fill(mask, -torch.inf).softmax(-1) @ v[..., :cut, :]).unbind(-2))
    state = v.new_zeros(*v.shape[:2], k.size(-1), v.size(-1))
    for i in range(q.size(-2)):
        key, value, query = k[..., i, :], v[..., i, :], q[..., i, :]
        dt = step[..., i, 0]
        state = state * (-(dt * decay[:, 0])).exp()[..., None, None] + torch.einsum("bh,bhi,bhj->bhij", dt, key, value)
        if i >= cut:
            parts.append(torch.einsum("bhi,bhij->bhj", query, state))
    assert_parity(f"TransMamba cut={cut} explicit endpoint or conversion", mixed, torch.stack(parts, -2))
    first, carry = transmamba.scan(q[..., :3, :], k[..., :3, :], v[..., :3, :], cut, step=step[..., :3, :], decay=decay)
    second, _ = transmamba.scan(
        q[..., 3:, :], k[..., 3:, :], v[..., 3:, :], cut, carry, step=step[..., 3:, :], decay=decay
    )
    assert_parity(f"TransMamba cut={cut} chunks", torch.cat((first, second), -2), mixed)


def test_transmamba_constructor_schedules():
    shape = dict(seq_len=12, n_layers=3, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)
    for options, expected in [
        (dict(transpoint_frac=1.0), [math.inf] * 3),
        (dict(transpoint_frac=0.0), [0] * 3),
        (dict(transpoint_idx=5), [5] * 3),
        (dict(layerwise=True, transpoint_frac=0.5), [math.inf, 0, 0]),
    ]:
        model = build_plugin_model("transmamba", **shape, **options)
        assert [b.mixer.transpoint for b in model.blocks] == expected


@pytest.mark.parametrize("name", ["m2rnn_paper", "transmamba"])
def test_convolved_mixer_streams_across_short_chunks(name):
    shape = dict(seq_len=9, n_layers=1, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)
    mixer = build_plugin_model(name, **shape).blocks[0].mixer
    x = torch.randn(2, 9, 16)
    full, _, _ = mixer(x)
    first, _, carry = mixer(x[:, :1])
    middle, _, carry = mixer(x[:, 1:3], initial_state=carry["final_states"])
    last, _, _ = mixer(x[:, 3:], initial_state=carry["final_states"])
    assert_parity(f"{name} streaming causal convolution", torch.cat((first, middle, last), 1), full)
    with torch.no_grad():
        mixer.qkv_conv.conv.weight.zero_()
        mixer.qkv_conv.conv.bias.zero_()
    assert torch.count_nonzero(mixer(x)[0]) == 0
    assert torch.count_nonzero(full) > 0


def test_inplace_ttt_zero_rate_and_delayed_next_token_delta():
    torch.manual_seed(95)
    settings = dict(n_layers=1, seq_len=8, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)
    base_model = build_plugin_model("inplace_ttt_ffn", inner_lr=0.0, **settings)
    base = DenseFFN(base_model.config)
    disabled = base_model.blocks[0].ffn
    disabled.load_state_dict(base.state_dict(), strict=True)
    x = torch.randn(2, 8, 16)
    assert torch.equal(disabled(x)[0], base(x)[0])
    print("In-place TTT zero-rate base FFN max_abs_error=0")
    model = build_plugin_model("inplace_ttt_ffn", inner_lr=0.5, **settings)
    ffn = model.blocks[0].ffn
    ffn.load_state_dict(base.state_dict(), strict=True)
    original = ffn.w_down.weight.detach().clone()
    ids = torch.arange(8).expand(2, -1)
    outputs, _ = ffn(x, ids)
    hidden = F.silu(ffn.w_gate(x)) * ffn.w_up(x)
    target = model.token_embedding(ids).detach()
    expected = base(x)[0]
    fast = x.new_zeros(2, 16, 32)
    for t in range(0, 8, 2):
        expected[:, t : t + 2] += torch.einsum("bcd,bod->bco", hidden[:, t : t + 2], fast)
        fast = fast + 0.5 * torch.einsum("bo,bd->bod", target[:, t + 1], hidden[:, t])
    assert_parity("In-place TTT delayed next-token updates", outputs, expected)
    assert_parity("In-place TTT first chunk base FFN", outputs[:, :2], base(x)[0][:, :2])
    assert (outputs[:, 2:] - base(x)[0][:, 2:]).abs().max() > 0.01
    changed = ids.clone()
    changed[:, 1] += 8
    changed_outputs, _ = ffn(x, changed)
    assert torch.equal(outputs[:, :2], changed_outputs[:, :2])
    assert (outputs[:, 2:] - changed_outputs[:, 2:]).abs().max() > 0.01
    assert torch.equal(ffn(x, ids)[0], outputs)
    outputs.sum().backward()
    assert torch.equal(original, ffn.w_down.weight) and ffn.w_down.weight.grad is None
    assert ffn.w_up.weight.grad is not None


@pytest.mark.parametrize("with_decay", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_hla2_tril_gram_and_streaming(with_decay, normalize):
    q, k, v = qkv()
    q, k = q.sigmoid(), k.sigmoid()
    forget = torch.linspace(0.72, 0.96, q.size(-2)).reshape(1, 1, -1, 1).expand_as(q[..., :1])
    forget = forget if with_decay else None
    oracle = hla2.dense(q, k, v, forget=forget, normalize=normalize)
    if not with_decay:
        a = torch.tril(q @ k.transpose(-1, -2))
        weights = torch.tril(a @ a.transpose(-1, -2))
        expected = weights @ v
        if normalize:
            expected = expected / (weights.sum(-1, keepdim=True) + 0.01)
        assert torch.equal(oracle, expected)
    full, _ = hla2.scan(q, k, v, forget=forget, normalize=normalize)
    assert_parity(f"HLA2 decay={with_decay} norm={normalize} recurrent vs dense", full, oracle)
    parts, carry = [], None
    for start, stop in ((0, 2), (2, 7), (7, 9)):
        part = slice(start, stop)
        f = forget[..., part, :] if forget is not None else None
        y, carry = hla2.scan(q[..., part, :], k[..., part, :], v[..., part, :], carry, forget=f, normalize=normalize)
        parts.append(y)
    assert_parity(f"HLA2 decay={with_decay} norm={normalize} chunks vs dense", torch.cat(parts, -2), oracle)


def test_m2rnn_chunk_and_saturated_write():
    q, k, v = qkv()
    forget = k[..., :1].sigmoid()
    weight = torch.eye(v.size(-1)).roll(1, dims=0) * 0.6
    whole, state = m2.scan(q, k, v, forget, weight)
    first, carry = m2.scan(q[..., :5, :], k[..., :5, :], v[..., :5, :], forget[..., :5, :], weight)
    second, carry = m2.scan(q[..., 5:, :], k[..., 5:, :], v[..., 5:, :], forget[..., 5:, :], weight, carry)
    assert_parity("M2RNN chunks", torch.cat((first, second), -2), whole)
    assert_parity("M2RNN chunk state", carry, state)
    model = build_plugin_model(
        "m2rnn_paper", seq_len=9, chunk_size=4, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32, n_layers=1
    )
    x = torch.randn(2, 9, 16)
    mix = model.blocks[0].mixer
    assert_parity("M2RNN mixer execution modes", mix(x, exec_mode="chunkwise")[0], mix(x, exec_mode="recurrent")[0])
    q, k, v = mix.qkv_conv(mix.qkv(x)).reshape(2, 9, 3, 2, 8).permute(2, 0, 3, 1, 4)
    forget = (-F.softplus(mix.forget(x).transpose(1, 2)) * mix.log_forget_power.exp()).exp()
    y, _ = m2.scan(q, k, v, forget.unsqueeze(-1), mix.weight, residual=mix.residual)
    gated = y * F.silu(mix.output_gate(x)).reshape(2, 9, 2, 8).transpose(1, 2)
    normed = gated * (gated.square().mean(-1, keepdim=True) + mix.out_norm.eps).rsqrt()
    expected = mix.out((normed * mix.out_norm.weight).transpose(1, 2).reshape_as(x))
    assert_parity("M2RNN applies per-head RMSNorm after the gate", mix(x)[0], expected)
    with torch.no_grad():
        mix.output_gate.weight.zero_()
    assert torch.count_nonzero(mix(x)[0]) == 0
    huge = torch.full((1, 1, 2, 1), 100.0)
    queries = torch.ones_like(huge)
    values = torch.ones_like(huge) * 0.5
    out, saturated = m2.scan(queries, huge, values, values, torch.ones(1, 1))
    assert_parity("M2RNN saturated reads plus residual", out, torch.tensor([[[[1.0], [1.25]]]]))
    assert saturated.item() == 0.75
    assert (torch.tanh(torch.tensor(0.5)) + 50.0) * 0.5 + 0.25 > 25
