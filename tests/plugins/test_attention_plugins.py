"""Frontier plugin shell contract and independent FP32 attention oracles."""

import math

import pytest
import torch
from torch.nn import functional as F

from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb
from tinyarch_lab.models.registry import build_model

METHODS = (
    "stem_sparse",
    "vattention_verified",
    "ssa_sas_sparse",
    "gta_latent",
    "iha_interleaved",
    "kha_knocking_heads",
    "carope_phase",
    "minimax_msa2",
)
SHAPE = {
    "vocab_size": 37,
    "seq_len": 17,
    "d_model": 32,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 8,
    "d_ff": 64,
    "n_layers": 2,
}


def _model(name, **options):
    return build_model(name, **(SHAPE | options))


def _split(projected, heads):
    return projected.unflatten(-1, (heads, -1)).transpose(1, 2)


def _causal_attention(q, k, v):
    q_pos = torch.arange(k.shape[-2] - q.shape[-2], k.shape[-2])
    mask = torch.arange(k.shape[-2]) <= q_pos[:, None]
    logits = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    return logits.masked_fill(~mask, -torch.inf).softmax(-1) @ v


@pytest.mark.parametrize("name", METHODS)
def test_plugin_shell_gradients_and_causal_prefix(name):
    model = _model(name)
    ids = torch.randint(0, SHAPE["vocab_size"], (2, 17))
    loss = model(ids, targets=ids)["loss"]
    assert loss.isfinite()
    loss.backward()
    gradients = {key: p.grad for key, p in model.named_parameters() if p.requires_grad}
    assert gradients
    assert not [key for key, grad in gradients.items() if grad is None or not grad.isfinite().all()]

    model.eval()
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % SHAPE["vocab_size"]
    with torch.no_grad():
        original = model(ids)["logits"]
        future = model(changed)["logits"]
    torch.testing.assert_close(original[:, :4], future[:, :4], rtol=0, atol=1e-5)


def test_carope_static_attention_and_translation():
    attn = _model("carope_phase").blocks[0].mixer
    x = torch.randn(2, 11, 32)
    q = _split(attn.q_proj(x), 4)
    k = _split(attn.k_proj(x), 2).repeat_interleave(2, dim=1)
    v = _split(attn.v_proj(x), 2).repeat_interleave(2, dim=1)
    cos, sin = RotaryEmbedding(8)(11)
    static = _causal_attention(apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin), v)
    torch.testing.assert_close(attn(x)[0], attn.out_proj(static.transpose(1, 2).flatten(-2)), rtol=0, atol=2e-6)

    with torch.no_grad():
        attn.frequency_proj.weight.normal_(std=0.15)
    raw = attn.frequency_proj(x).transpose(1, 2)
    base = 1 / (1 + F.softplus(raw))
    assert (base > 0).all() and (base < 1).all()
    assert (base[:, :, 1:] - base[:, :, :-1]).abs().max() > 1e-2
    expected = torch.stack(
        [torch.stack([base[:, :, : step + 1].pow(i).sum(-1) for i in range(4)], -1) for step in range(x.shape[1])],
        dim=2,
    )
    phase = attn.phases(x)
    torch.testing.assert_close(phase, expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(
        phase[:, :, 7] - phase[:, :, 3],
        torch.stack([base[:, :, 4:8].pow(i).sum(-1) for i in range(4)], -1),
        rtol=0,
        atol=2e-6,
    )

    # Prepending a token adds the same per-head phase to every existing Q/K.
    prefix = torch.randn(2, 1, 32)
    shifted = attn.phases(torch.cat((prefix, x), dim=1))[:, :, 1:]

    def scores(phase):
        angle = phase.repeat_interleave(2, dim=-1)
        return apply_rotary_emb(q, angle.cos(), angle.sin()) @ apply_rotary_emb(k, angle.cos(), angle.sin()).transpose(
            -1, -2
        )

    torch.testing.assert_close(scores(shifted), scores(phase), rtol=0, atol=3e-6)


def test_carope_dynamic_phases_are_prefix_invariant():
    attn = _model("carope_phase").blocks[0].mixer
    with torch.no_grad():
        attn.frequency_proj.weight.normal_(std=0.15)
    x = torch.randn(2, 13, 32)
    changed = torch.cat((x[:, :4], torch.randn_like(x[:, 4:])), dim=1)
    assert torch.equal(attn.phases(x)[:, :, :4], attn.phases(changed)[:, :, :4])
    torch.testing.assert_close(attn(x)[0][:, :4], attn(changed)[0][:, :4], atol=1e-5, rtol=0)


@pytest.mark.parametrize("top_blocks", [3, 5])
def test_msa2_gather_matches_causal_mqa_oracle(top_blocks):
    attn = _model("minimax_msa2", top_blocks=top_blocks).blocks[0].mixer
    x = torch.randn(2, 17, 32)
    logits, selected = attn.index_blocks(x)
    steps = torch.arange(17)
    block_ids = torch.arange(5)
    mandatory = (block_ids == 0) | (block_ids == (steps // 4)[:, None])
    ranked = logits.amax(1).masked_fill(mandatory, torch.inf)
    for batch in range(2):
        for step in range(17):
            valid_blocks = step // 4 + 1
            chosen = selected[batch, step]
            chosen = chosen[chosen < valid_blocks]
            expected = sorted(range(valid_blocks), key=lambda b: ranked[batch, step, b].item(), reverse=True)[
                :top_blocks
            ]
            assert set(chosen.tolist()) == set(expected)

    v = attn.kv_proj(x)
    assert v.shape == (2, 17, 8)
    cos, sin = RotaryEmbedding(8)(17)
    k = apply_rotary_emb(v, cos, sin)
    q = apply_rotary_emb(_split(attn.q_proj(x), 4), cos, sin)
    scores = q @ k.unsqueeze(1).transpose(-1, -2) / math.sqrt(8)
    causal = steps <= steps[:, None]
    selected_mask = (selected.unsqueeze(-1) == steps // 4).any(dim=-2)
    weights = scores.masked_fill(~(causal & selected_mask.unsqueeze(1)), -torch.inf).softmax(-1)
    expected = attn.out_proj((weights @ v.unsqueeze(1)).transpose(1, 2).flatten(-2))
    y, aux, _ = attn(x)
    torch.testing.assert_close(y, expected, rtol=0, atol=2e-6)
    if top_blocks == 5:
        torch.testing.assert_close(weights, scores.masked_fill(~causal, -torch.inf).softmax(-1), rtol=0, atol=0)
    else:
        assert selected_mask[0, -1].sum() < x.shape[1]
    index_gradients = torch.autograd.grad(aux, (attn.index_q.weight, attn.index_k.weight, attn.pool_query))
    assert all(grad.isfinite().all() and grad.abs().max() > 0 for grad in index_gradients)
    torch.testing.assert_close(y[:, :13], attn(x[:, :13])[0], rtol=0, atol=2e-6)


def test_msa2_indexer_pools_completed_windows_before_ranking():
    attn = _model("minimax_msa2").blocks[0].mixer
    with torch.no_grad():
        attn.pool_query.normal_()
    x = torch.randn(2, 17, 32)
    actual, _ = attn.index_blocks(x)
    cos, sin = RotaryEmbedding(8)(17)
    q = apply_rotary_emb(_split(attn.index_q(x), 2), cos, sin)
    k = apply_rotary_emb(attn.index_k(x), cos, sin)
    scale = math.sqrt(8)
    for step in (0, 5, 12, 16):
        for block in range(step // 4):
            representatives = []
            for start in (block * 4, block * 4 + 2):
                window = k[:, start : start + 2]
                weights = (window @ attn.pool_query / scale).softmax(-1)
                representatives.append((window * weights.unsqueeze(-1)).sum(-2))
            dots = q[:, :, step : step + 1] @ torch.stack(representatives, dim=-1).unsqueeze(1)
            expected = dots.squeeze(-2).amax(-1) / scale
            torch.testing.assert_close(actual[:, :, step, block], expected, rtol=0, atol=2e-6)
    assert torch.isneginf(actual[:, :, 12, 4]).all()


@pytest.mark.parametrize("beta, expected", [(0.2, [0, 1, 2, 6, 11, 12]), (0.8, [0, 1, 2, 3, 11, 12])])
def test_stem_priority_and_decayed_candidate_budget(beta, expected):
    attn = _model("stem_sparse", top_k=6, position_decay=0.5, sink_tokens=1, local_window=2, beta=beta).blocks[0].mixer
    assert attn.position_budget(torch.tensor([0, 8, 16])).tolist() == [5, 4, 3]
    values = torch.zeros(1, 1, 17, 2)
    scores = torch.zeros(1, 1, 1, 17)
    scores[..., 1] = 8
    values[..., 1, 0] = 1e-6
    values[..., 2, 0] = 4
    values[..., 3, 0] = 3
    values[..., 4, 0] = 2
    values[..., 5, 0] = 1
    scores[..., 6] = 0.5
    scores[..., 13:] = 100
    values[..., 13:, 0] = 100
    mask = attn.selection_mask(scores, values, query_positions=torch.tensor([12]))
    assert mask.flatten().nonzero().flatten().tolist() == expected


def test_stem_full_budget_matches_dense_gqa():
    from tinyarch_lab.models.mixers.attention import StandardAttentionMixer

    model = _model("stem_sparse", top_k=SHAPE["seq_len"])
    attn = model.blocks[0].mixer.eval()
    dense = StandardAttentionMixer(model.config, 0, "gqa", model.config.pe).eval()
    dense.load_state_dict(attn.state_dict())
    x = torch.randn(2, 17, 32)
    torch.testing.assert_close(attn(x)[0], dense(x)[0], rtol=0, atol=2e-6)


@pytest.mark.parametrize("pe", ["nope", "rope"])
def test_iha_interleaved_step_oracle(pe):
    attn = _model("iha_interleaved", pe=pe, qk_norm=False, pseudo_heads=3).blocks[0].mixer
    tokens, heads, pseudo = 5, 4, 3
    x = 2 * torch.randn(2, tokens, 32)
    raw_q = _split(attn.q_proj(x), heads)
    raw_k = _split(attn.k_proj(x), 2)
    raw_v = _split(attn.v_proj(x), 2)
    if pe == "rope":
        cos, sin = RotaryEmbedding(8, base=attn.rotary.base)(tokens * pseudo)

    def mix(raw, weights, head, step, *, rotate=False):
        token, subhead = divmod(step, pseudo)
        mixed = (raw[:, :, token] * weights[head, subhead, :, None]).sum(1)
        if rotate and pe == "rope":
            virtual_position = token * pseudo + subhead
            return apply_rotary_emb(mixed, cos[virtual_position], sin[virtual_position])
        return mixed

    def attended(causal_pseudo_steps):
        by_step = []
        for step in range(tokens * pseudo):
            end = step + 1 if causal_pseudo_steps else (step // pseudo + 1) * pseudo
            by_head = []
            for head in range(heads):
                query = mix(raw_q, attn.q_mix, head, step, rotate=True)
                keys = torch.stack([mix(raw_k, attn.k_mix, head, s, rotate=True) for s in range(end)], dim=1)
                vals = torch.stack([mix(raw_v, attn.v_mix, head, s) for s in range(end)], dim=1)
                probs = (keys * query.unsqueeze(1)).sum(-1).div(math.sqrt(8)).softmax(-1)
                by_head.append((probs.unsqueeze(-1) * vals).sum(1))
            by_step.append(torch.stack(by_head, dim=1))
        states = torch.stack(by_step, dim=1).reshape(2, tokens, pseudo, heads, 8)
        merged = torch.einsum("btphd,ohp->btod", states, attn.out_mix)
        return attn.out_proj(merged.flatten(-2))

    y = attn(x)[0]
    torch.testing.assert_close(y, attended(True), rtol=0, atol=2e-6)
    assert (y - attended(False)).abs().max() > 1e-3


def test_vattention_exact_expected_sums_and_tolerance_budget():
    attn = _model("vattention_verified", heavy_k=2, eps=0.6, delta=0.2).blocks[0].mixer.eval()
    strict = _model("vattention_verified", heavy_k=2, eps=0.01, delta=0.01).blocks[0].mixer.eval()
    scores = torch.tensor(
        [
            [
                [
                    [0.0, -0.2, -4.0, -4.2, -4.5, -5.0, 40.0, 40.0, 40.0],
                    [0.0, -0.2, -4.0, -4.2, -4.5, -5.0, -5.3, -5.5, -6.0],
                ]
            ]
        ]
    )
    values = torch.tensor(
        [
            [
                [
                    [2.0, -1.0],
                    [0.0, 1.0],
                    [1.0, 2.0],
                    [2.0, 4.0],
                    [8.0, -2.0],
                    [-4.0, 1.0],
                    [4.0, 5.0],
                    [-1.0, 1.0],
                    [10.0, 6.0],
                ]
            ]
        ]
    )
    causal = torch.arange(9) <= torch.tensor([[5], [8]])
    weight = scores.masked_fill(~causal, -torch.inf).exp()
    numerator, denominator = weight @ values, weight.sum(-1, keepdim=True)

    # Six evenly weighted midpoints cover strata of sizes two and three.
    estimates = [
        attn.estimate_sums(scores, values, causal, quantiles=torch.full((9,), (i + 0.5) / 6)) for i in range(6)
    ]
    dense = numerator / denominator
    for sampled_n, sampled_d, counts in estimates:
        assert counts.flatten().tolist() == [2, 3]
        assert ((sampled_n / sampled_d - dense).norm(dim=-1) <= attn.eps * dense.norm(dim=-1)).all()
    assert (estimates[0][0] - numerator).abs().max() > 1e-3
    torch.testing.assert_close(torch.stack([entry[0] for entry in estimates]).mean(0), numerator, rtol=0, atol=2e-6)
    torch.testing.assert_close(torch.stack([entry[1] for entry in estimates]).mean(0), denominator, rtol=0, atol=2e-6)
    n_exact, d_exact, full_counts = strict.estimate_sums(scores, values, causal)
    assert full_counts.flatten().tolist() == [4, 7]
    torch.testing.assert_close(n_exact / d_exact, dense, rtol=0, atol=2e-6)
    first = attn.estimate_sums(scores, values, causal)
    second = attn.estimate_sums(scores, values, causal)
    for actual, expected in zip(first, second):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("value_scale", [1.0, 1e-24])
def test_vattention_relative_l2_under_cancellation(value_scale):
    attn = _model("vattention_verified", heavy_k=2, eps=0.6, delta=0.2).blocks[0].mixer.eval()
    scores = torch.full((1, 1, 1, 18), -4.0)
    scores[..., :2] = 0
    values = torch.tensor([[1.0, 2.0], [-1.0, -2.0]]).repeat(9, 1)[None, None]
    values[..., -1, 0] += 1e-4
    values *= value_scale
    causal = torch.ones(1, 18, dtype=torch.bool)
    weights = scores.exp()
    dense = (weights @ values) / weights.sum(-1, keepdim=True)
    norm = dense.double().norm()
    assert 0 < norm < 1e-5 * value_scale
    for quantile in (0.03, 0.27, 0.51, 0.89):
        numerator, denominator, samples = attn.estimate_sums(
            scores,
            values,
            causal,
            quantiles=torch.full((18,), quantile),
        )
        assert (numerator / denominator - dense).double().norm() <= attn.eps * norm
        assert samples.item() == 16


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_kha_initial_identity_and_shared_feature_transforms(kv_heads):
    attn = (
        _model("kha_knocking_heads", pe="nope", qk_norm=False, n_kv_heads=kv_heads, epsilon=0.5).blocks[0].mixer.eval()
    )
    x = torch.randn(2, 9, 32)
    q = _split(F.linear(x, attn.q_proj.weight), 4)
    k = _split(F.linear(x, attn.k_proj.weight), kv_heads).repeat_interleave(4 // kv_heads, dim=1)
    v = _split(F.linear(x, attn.v_proj.weight), kv_heads).repeat_interleave(4 // kv_heads, dim=1)

    def out(states):
        return attn.out_proj(states.transpose(1, 2).flatten(-2))

    baseline = out(_causal_attention(q, k, v))
    torch.testing.assert_close(attn(x)[0], baseline, rtol=0, atol=2e-6)
    with torch.no_grad():
        attn.q_mix[0, 2] = 1.25
        attn.k_mix[2, 1] = -0.75
        attn.v_mix[3, 0] = 2.0
    mixed_q, mixed_k, mixed_v = (
        projected @ (torch.eye(8) + 0.5 * transform)
        for projected, transform in zip((q, k, v), (attn.q_mix, attn.k_mix, attn.v_mix))
    )
    actual, _, extras = attn(x)
    torch.testing.assert_close(actual, out(_causal_attention(mixed_q, mixed_k, mixed_v)), rtol=0, atol=2e-6)
    assert extras["kv"][0].shape[1] == kv_heads
    assert (actual - out(_causal_attention(mixed_q, mixed_k, v))).abs().max() > 1e-3


def test_ssa_sas_log_gate_alignment_and_dense_backward():
    attn = (
        _model("ssa_sas_sparse", top_k=2, selector_dim=5, alignment_weight=0.3, qk_norm=False, pe="nope")
        .blocks[0]
        .mixer.train()
    )
    x = torch.randn(2, 9, 32)
    q = _split(attn.q_proj(x), 4)
    k = _split(attn.k_proj(x), 2).repeat_interleave(2, dim=1)
    v = _split(attn.v_proj(x), 2).repeat_interleave(2, dim=1)
    raw_logits = q @ k.transpose(-1, -2) / math.sqrt(8)
    ranking = attn.selector_q(q) @ attn.selector_k(k).transpose(-1, -2) / math.sqrt(5)
    last_gate = ranking[..., -1, :-1].log_softmax(-1)
    last_selected = last_gate.topk(2, dim=-1).indices
    log_gate, selected, _ = attn.log_gate_and_selection(q, k)
    torch.testing.assert_close(log_gate[..., -1, :-1], last_gate, rtol=0, atol=1e-6)
    assert selected[..., -1, -1].all()
    assert selected[..., -1, :-1].sum(-1).eq(2).all()
    assert selected[..., -1, :-1].gather(-1, last_selected).all()
    assert not selected.triu(diagonal=1).any()

    sparse_weights = (raw_logits + log_gate).masked_fill(~selected, -torch.inf).softmax(-1)
    expected = sparse_weights @ v
    dense = _causal_attention(q, k, v)
    y, aux, _ = attn(x)
    torch.testing.assert_close(y, attn.out_proj(expected.transpose(1, 2).flatten(-2)), rtol=0, atol=2e-6)
    torch.testing.assert_close(aux, 0.3 * F.mse_loss(expected, dense), rtol=0, atol=2e-6)
    assert aux > 0
    states, _ = attn._attend_with_alignment(x, q, k, v)
    key_grad, gate_grad = torch.autograd.grad(states[..., -1, :].square().sum(), (k, attn.selector_k.weight))
    assert key_grad[~selected[..., -1, :]].norm(dim=-1).min() > 1e-6
    assert gate_grad.abs().max() > 1e-6


def test_ssa_sas_uniform_gate_is_dense_identity():
    from tinyarch_lab.models.mixers.attention import StandardAttentionMixer

    model = _model("ssa_sas_sparse", uniform_gate=True)
    attn = model.blocks[0].mixer
    dense = StandardAttentionMixer(model.config, 0, "gqa", model.config.pe)
    result = dense.load_state_dict(attn.state_dict(), strict=False)
    assert not result.missing_keys
    assert set(result.unexpected_keys) == {"selector_q.weight", "selector_k.weight"}
    x = torch.randn(2, 9, 32)
    y, aux, _ = attn(x)
    torch.testing.assert_close(y, dense(x)[0], rtol=0, atol=2e-6)
    assert aux.item() == 0
    assert not attn.selector_q.weight.requires_grad
    assert not attn.selector_k.weight.requires_grad


def test_gta_absorption_gradient_cache_and_head_oracle():
    attn = _model("gta_latent", latent_dim=12, latent_groups=1, qk_norm=False).blocks[0].mixer
    x = torch.randn(2, 13, 32, requires_grad=True)
    absorbed, _, extras = attn(x, absorbed=True)
    expanded, _, _ = attn(x, absorbed=False)
    torch.testing.assert_close(absorbed, expanded, rtol=0, atol=2e-6)
    probe = torch.randn_like(absorbed)
    names, params = zip(*attn.named_parameters())
    leaves = (x, *params)
    grad_absorbed = torch.autograd.grad((absorbed * probe).sum(), leaves)
    grad_expanded = torch.autograd.grad((expanded * probe).sum(), leaves)
    for actual, expected in zip(grad_absorbed, grad_expanded):
        torch.testing.assert_close(actual, expected, rtol=0, atol=5e-6)
    assert dict(zip(names, grad_absorbed[1:]))["gate_proj.weight"].abs().sum() > 0

    k, c = extras["kv"]
    cos, sin = RotaryEmbedding(8)(13)
    q = apply_rotary_emb(_split(attn.q_proj(x), 2), cos, sin)
    heads = []
    for head in range(4):
        group = head // 2
        value = c[:, 0] @ attn.value_up[head]
        heads.append(_causal_attention(q[:, group], k[:, group], value))
    gates = attn.gate_proj(x).sigmoid()
    oracle = attn.out_proj(torch.cat(heads, dim=-1) * gates)
    torch.testing.assert_close(absorbed, oracle, rtol=0, atol=2e-6)

    first, _, first_extras = attn(x[:, :9])
    last, _, last_extras = attn(x[:, 9:], cache=first_extras["kv"])
    torch.testing.assert_close(torch.cat((first, last), 1), absorbed, rtol=0, atol=2e-6)
    for combined, full in zip(last_extras["kv"], (k, c)):
        torch.testing.assert_close(combined, full, rtol=0, atol=2e-6)
    assert k.shape == (2, 2, 13, 8) and c.shape == (2, 1, 13, 12)
    assert attn.cache_bytes((k, c)) == 2912
    expanded_value_cache = torch.empty(2, 4, 13, 8, dtype=k.dtype)
    assert attn.cache_bytes((k, expanded_value_cache)) == 4992
