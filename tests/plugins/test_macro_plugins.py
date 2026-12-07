"""Contract and mechanism regressions for the frontier macro methods."""

import pytest
import torch
from torch.nn import functional as F

from tinyarch_lab.models.plugins import validate_plugin_contract
from tinyarch_lab.models.registry import build_model, get_preset

PLUGINS = (
    "qwen4_hybrid_moe",
    "minicpm5_prefetch_moe",
    "inkling_terminal_share",
    "benice_kv_share",
    "final_loop_prob_mix",
    "loomformer_v2",
    "molt_strict_prefix",
    "parcae_spectral",
)
MICRO = dict(vocab_size=32, seq_len=8, d_model=32, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64, n_layers=4)


@pytest.fixture(autouse=True)
def seeded_micro_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(41)
            yield
    finally:
        torch.set_num_threads(threads)


def _model(name, **options):
    return build_model(get_preset(name, **(MICRO | options)))


@pytest.fixture
def ids():
    return torch.randint(MICRO["vocab_size"], (2, MICRO["seq_len"]))


@pytest.mark.parametrize("name", PLUGINS)
def test_frontier_contract(name):
    result = validate_plugin_contract(name)
    assert result["shell"] and result["gradients"] and result["fake_tensor"]
    assert result["causal"] and result["causal_max_abs_diff"] <= 1e-5


def test_inkling_terminal_promotion_appends_kv_and_shortconv(monkeypatch, ids):
    model = _model("inkling_terminal_share", repeats=3, loop_prelude_layers=1, loop_coda_layers=1).eval()
    # Exercise the filters with actual history dependence.
    with torch.no_grad():
        for module in model.modules():
            if type(module).__name__ == "ResidualShortConv1d":
                module.weight.normal_(std=0.1)

    visits = []
    observed_caches = {}
    original_visit = model._visit

    def track(layer, *args):
        visits.append(layer)
        result = original_visit(layer, *args)
        observed_caches.setdefault(layer, []).append(result[-1])
        return result

    monkeypatch.setattr(model, "_visit", track)
    with torch.no_grad():
        prompt, suffix = ids[:, :4], ids[:, 4:7]
        initial = model.prefill(prompt)["terminal_kv_cache"]
        assert visits == [0, 1, 2, 1, 2, 1, 2, 3]
        for layer, visited in observed_caches.items():
            torch.testing.assert_close(initial[layer]["kv"], visited[-1]["kv"], atol=0, rtol=0)
        reference = model(suffix, terminal_kv_cache=initial)
        cache = initial
        logits = []
        observed = [cache[0]["kv"][0].shape[-2]]
        for token in suffix.split(1, dim=1):
            visits.clear()
            output = model.decode_step(token, cache)
            assert visits == [0, 1, 2, 3]
            previous, cache = cache, output["terminal_kv_cache"]
            logits.append(output["logits"])
            observed.append(cache[0]["kv"][0].shape[-2])
            for i in cache:
                assert cache[i]["kv"][0].shape[-2] == observed[-1]
                for old, new in zip(previous[i]["kv"], cache[i]["kv"]):
                    torch.testing.assert_close(old, new[..., :-1, :], atol=0, rtol=0)
                for stream, new in cache[i]["final_states"]["conv"].items():
                    old = previous[i]["final_states"]["conv"][stream]
                    torch.testing.assert_close(old[:, 1:], new[:, :-1], atol=0, rtol=0)

        assert observed == [4, 5, 6, 7]
        assert all(entry["kv"][0].shape[-2] == 4 for entry in initial.values())
        torch.testing.assert_close(torch.cat(logits, dim=1), reference["logits"], atol=1e-5, rtol=0)
        for i in cache:
            expected = reference["terminal_kv_cache"][i]
            for actual, target in zip(cache[i]["kv"], expected["kv"]):
                torch.testing.assert_close(actual, target, atol=1e-5, rtol=0)
            for stream, target in expected["final_states"]["conv"].items():
                torch.testing.assert_close(cache[i]["final_states"]["conv"][stream], target, atol=1e-5, rtol=0)

        changed = ids.clone()
        changed[1] = (changed[1] + 1) % MICRO["vocab_size"]
        other = model(changed[:, :4])["terminal_kv_cache"]
        other_logits = model(changed[:, 4:7], terminal_kv_cache=other)["logits"]
        torch.testing.assert_close(other_logits[0], reference["logits"][0], atol=1e-5, rtol=0)


def test_inkling_single_recurrence_matches_full_prefill(ids):
    model = _model("inkling_terminal_share", repeats=1, kernel_size=1).eval()
    with torch.no_grad():
        past = model(ids[:, :4])["terminal_kv_cache"]
        logits = model(ids[:, 4:], terminal_kv_cache=past)["logits"]
        torch.testing.assert_close(logits, model(ids)["logits"][:, 4:], atol=1e-5, rtol=0)
        assert model.decode_step(ids[:, 4:5], past)["terminal_kv_cache"][0]["final_states"]["conv"]["key"].shape[1] == 0


def test_parcae_sampled_sequences_match_their_fixed_depths(monkeypatch, ids):
    name = "parcae_spectral"
    model = _model(name, repeats=3, state_init_std=0.0)
    fixed = [_model(name, repeats=depth).eval() for depth in (1, 3)]
    for other in fixed:
        other.load_state_dict(model.state_dict())

    def sample(rate):
        assert rate.shape == (2, 1, 1)
        assert (rate == 3).all()
        return rate.new_tensor([1, 3]).view_as(rate)

    monkeypatch.setattr(torch, "poisson", sample)
    output = model(ids, targets=ids)
    expected = torch.cat([other(row[None])["logits"] for other, row in zip(fixed, ids)])
    torch.testing.assert_close(output["logits"], expected, atol=1e-5, rtol=0)
    output["loss"].backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert model.spectral_diag.grad.abs().max() > 0
    assert model.injection_delta.grad.abs().max() > 0
    torch.testing.assert_close(model.spectral_decay(), torch.full_like(model.spectral_diag, 0.5))
    with torch.no_grad():
        model.spectral_diag.copy_(torch.linspace(-4, 3, model.config.d_model))
        model.injection_delta.copy_(torch.linspace(-2, 2, model.config.d_model))
        decay = model.spectral_decay()
        expected = torch.exp(-F.softplus(model.injection_delta) * model.spectral_diag.exp())
        torch.testing.assert_close(decay, expected)
        assert ((decay > 0) & (decay < 1)).all()
        assert (decay[:-1] > decay[1:]).all()


def test_benice_dual_ce_and_auxiliary_gradients(ids):
    name = "benice_kv_share"
    baseline = _model(name, gamma=0.0).eval()
    shared = _model(name, gamma=0.3).eval()
    shared.load_state_dict(baseline.state_dict())

    base = baseline(ids, targets=ids)
    result = shared(ids, targets=ids, return_shared_logits=True)
    torch.testing.assert_close(base["loss"], F.cross_entropy(base["logits"].flatten(0, 1), ids.flatten()))
    torch.testing.assert_close(result["logits"], base["logits"], atol=0, rtol=0)
    expected = F.cross_entropy(result["shared_logits"].flatten(0, 1), ids.flatten())
    torch.testing.assert_close(result["shared_ce_loss"], expected)
    torch.testing.assert_close(result["loss"], base["loss"] + 0.3 * expected)
    assert (result["shared_logits"] - result["logits"]).abs().max() > 1e-5
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % MICRO["vocab_size"]
    torch.testing.assert_close(
        shared(changed, return_shared_logits=True)["shared_logits"][:, :4],
        result["shared_logits"][:, :4],
        atol=1e-5,
        rtol=0,
    )

    base["loss"].backward()
    result["loss"].backward()
    assert (shared.blocks[0].mixer.k_proj.weight.grad - baseline.blocks[0].mixer.k_proj.weight.grad).abs().max() > 0


def test_benice_seeded_depth_replays_per_sequence(ids):
    model = _model("benice_kv_share", repeats=6, stochastic_depth=True)
    tokens = ids.repeat(8, 1)
    first = model(tokens, targets=tokens, depth_seed=73)
    replay = model(tokens, depth_seed=73)
    assert len(set(first["recurrence_depths"])) > 1
    assert first["recurrence_depths"] == replay["recurrence_depths"]
    torch.testing.assert_close(first["logits"], replay["logits"], atol=0, rtol=0)
    first["loss"].backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert set(model.eval()(ids)["recurrence_depths"]) == {6}


def test_final_loop_mixes_readout_probabilities_and_preserves_branch_caches(ids):
    model = _model("final_loop_prob_mix", branches=3, offset_rms=0.5).eval()
    with torch.no_grad():
        result = model(ids, targets=ids)
        weights = result["gate_weights"]
        explicit = (weights.unsqueeze(-1) * result["branch_logits"].float().softmax(-1)).sum(-2)
        torch.testing.assert_close(result["logits"].exp(), explicit, atol=1e-6, rtol=0)
        torch.testing.assert_close(result["ce_loss"], F.nll_loss(result["logits"].flatten(0, 1), ids.flatten()))
        mixed_state = (weights.unsqueeze(-1) * result["branch_states"]).sum(-2)
        hidden_mix = model._logits(mixed_state, ids).softmax(-1)
        assert (explicit - hidden_mix).abs().max() > 1e-5

        cache = model(ids[:, :4], use_cache=True)["past_kv"]
        for pos in range(4, ids.shape[1]):
            decoded = model(ids[:, pos : pos + 1], use_cache=True, past_kv=cache)
            cache = decoded["past_kv"]
            torch.testing.assert_close(
                decoded["branch_logits"], result["branch_logits"][:, pos : pos + 1], atol=1e-5, rtol=0
            )
            torch.testing.assert_close(decoded["logits"], result["logits"][:, pos : pos + 1], atol=1e-5, rtol=0)


def test_final_loop_one_branch_matches_plain_recurrent_readout(ids):
    from tinyarch_lab.models.lm import ModularLM

    model = _model("final_loop_prob_mix", repeats=2, branches=1).eval()
    plain = ModularLM(model.config).eval()
    plain.load_state_dict(model.state_dict())
    with torch.no_grad():
        result = model(ids, targets=ids)
        reference = plain(ids, targets=ids)
    torch.testing.assert_close(result["branch_logits"].squeeze(2), reference["logits"], atol=1e-5, rtol=0)
    torch.testing.assert_close(result["logits"], reference["logits"].float().log_softmax(-1), atol=1e-5, rtol=0)
    torch.testing.assert_close(result["loss"], reference["loss"], atol=1e-5, rtol=0)


def test_qwen_schedule_ngram_residual_and_sparse_indexer(ids):
    from tinyarch_lab.methods.qwen4_hybrid_moe import QwenSparseAttention
    from tinyarch_lab.models.macro.moe import MoEFFN

    model = _model("qwen4_hybrid_moe", n_layers=8, seq_len=16, qsa_pool_size=2)
    assert [block.mixer_type for block in model.blocks] == ["gdn", "gdn", "gdn", "qsa"] * 2
    assert all(isinstance(block.ffn, MoEFFN) for block in model.blocks)
    assert [i for i, block in enumerate(model.blocks) if hasattr(block, "ngram_memory")] == [1]
    assert model.config.ngram_orders == (2, 3)
    assert model.config.hc_streams == 4
    assert all(len(block.routes) == 2 for block in model.blocks)
    qsa = model.blocks[3].mixer
    assert isinstance(qsa, QwenSparseAttention)
    assert qsa.index_q.out_features == 4 * qsa.index_k.out_features
    x = torch.randn(2, 16, MICRO["d_model"])
    _, _, mask = qsa._index_blocks(x)
    assert mask[0, -1, :-2].any() and not mask[0, -1, :-2].all()
    assert not mask.triu(1).any()
    tokens = ids.repeat(1, 2)
    model(tokens, targets=tokens)["loss"].backward()
    assert qsa.index_q.weight.grad.abs().max() > 0
    assert qsa.index_k.weight.grad.abs().max() > 0
    assert any(p.grad.abs().max() > 0 for p in model.blocks[1].ngram_memory.parameters())


def test_qwen_indexer_rotates_pooled_keys_at_block_start():
    model = _model("qwen4_hybrid_moe", qsa_pool_size=2)
    qsa = model.blocks[3].mixer
    x = torch.randn(2, 7, MICRO["d_model"])
    q = qsa.index_q_norm(qsa.index_q(x).unflatten(-1, (4, 16))).transpose(1, 2)
    k = torch.stack([block.mean(1) for block in qsa.index_k(x).split(2, dim=1)], dim=1)
    k = qsa.index_k_norm(k).unsqueeze(1)

    def rotate_half(x, positions):
        freq = model.config.rope_base ** (-torch.arange(0, 8, 2) / 8)
        angles = positions[:, None] * freq
        z = torch.view_as_complex(x[..., :8].contiguous().unflatten(-1, (4, 2)))
        rotated = torch.view_as_real(z * torch.polar(torch.ones_like(angles), angles)).flatten(-2)
        return torch.cat((rotated, x[..., 8:]), dim=-1)

    expected_q = rotate_half(q, torch.arange(7))
    expected_k = rotate_half(k, torch.arange(0, 7, 2))
    expected_logits = (expected_q @ expected_k.transpose(-1, -2)).relu().sum(1) / 4
    logits, _, _ = qsa._index_blocks(x)
    torch.testing.assert_close(logits, expected_logits)


def test_qwen_indexer_distills_max_pooled_token_probabilities():
    from tinyarch_lab.models.mixers.attention import _apply_position

    qsa = _model("qwen4_hybrid_moe", qsa_pool_size=2).blocks[3].mixer
    x = torch.randn(2, 7, MICRO["d_model"])
    _, aux, _ = qsa(x)
    with torch.no_grad():
        q = qsa.q_norm(qsa._heads(qsa.q_proj(x)))
        k = qsa.k_norm(qsa._heads(qsa.k_proj(x)))
        q, k = _apply_position(qsa.rope, q, k)
        scores = (q @ k.transpose(-1, -2)) / 4
        index_logits, _, _ = qsa._index_blocks(x)
        expected = 0.0
        for i in range(2, x.shape[1]):
            n_past = i // 2
            token_probs = scores[..., i, : i + 1].softmax(-1).mean(1)
            maxima = torch.stack([p.amax(-1) for p in token_probs[..., : 2 * n_past].split(2, -1)], dim=-1)
            teacher = maxima / maxima.sum(-1, keepdim=True)
            student_log = index_logits[:, i, :n_past].log_softmax(-1)
            expected = expected + F.kl_div(student_log, teacher, reduction="batchmean")
        expected = qsa.indexer_aux_loss_coef * expected / x.shape[1]
    torch.testing.assert_close(aux, expected)
    aux.backward()
    assert qsa.index_q.weight.grad.abs().max() > 0
    assert qsa.q_proj.weight.grad is None
    assert qsa.k_proj.weight.grad is None


def test_minicpm_prefetch_trains_without_changing_dispatch_or_logits(ids):
    from tinyarch_lab.models.macro.moe import DenseFFN, MoEFFN

    model = _model("minicpm5_prefetch_moe").eval()
    assert isinstance(model.blocks[0].ffn, DenseFFN)
    assert not hasattr(model.blocks[0], "prefetch_predictor")
    blocks = list(model.blocks[1:])
    assert all(isinstance(block.ffn, MoEFFN) and len(block.ffn.shared_experts) > 0 for block in blocks)
    baseline = model(ids, targets=ids)
    baseline["loss"].backward()
    assert all(
        p.grad is not None and p.grad.abs().max() > 0 for block in blocks for p in block.prefetch_predictor.parameters()
    )
    dispatch = [block.ffn.last_dispatch.clone() for block in blocks]
    with torch.no_grad():
        for block in blocks:
            block.prefetch_predictor[-1].bias.add_(8.0)
        changed = model(ids, targets=ids)
    assert (changed["aux_loss"] - baseline["aux_loss"]).abs() > 1e-3
    torch.testing.assert_close(changed["logits"], baseline["logits"], atol=0, rtol=0)
    for block, expected in zip(blocks, dispatch):
        torch.testing.assert_close(block.ffn.last_dispatch, expected, atol=0, rtol=0)


def test_loom_strict_attention_excludes_self_and_keeps_bypass_gradients(ids):
    from tinyarch_lab.methods.loomformer_v2 import strict_prefix_attention

    q = k = torch.ones(1, 1, 3, 1)
    v = torch.tensor([[[[2.0], [10.0], [100.0]]]])
    torch.testing.assert_close(strict_prefix_attention(q, k, v).flatten(), torch.tensor([0.0, 2.0, 6.0]))

    model = _model("loomformer_v2").eval()
    embed = model.token_embedding(ids[:, :1])
    block = model.blocks[0]
    memory = model.initial_memory(embed)
    branch = block.norm1(embed)
    _, _, _, bypass = block.mixer.read(branch, memory)
    attn, write = block.mixer(branch, memory)
    torch.testing.assert_close(attn, block.mixer.out_proj(bypass.transpose(1, 2).flatten(-2)))
    assert write.shape == memory.shape and write.abs().max() > 0
    output = model(ids[:, :1], targets=ids[:, :1])
    assert torch.isfinite(output["logits"]).all()
    output["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in block.mixer.bypass.parameters())
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in block.ffn_writer.parameters())


@pytest.mark.parametrize(("variant", "block_size"), [("r", 1), ("kv", 1), ("kv", 3)])
def test_molt_prefix_mask_and_suffix_isolation(ids, variant, block_size):
    from tinyarch_lab.methods.molt_strict_prefix import strict_prefix_mask

    mask = strict_prefix_mask(torch.tensor([0, 2, 3, 7]), torch.arange(8), block_size)
    visible = [0, 2, 3, 7] if block_size == 1 else [0, 0, 3, 6]
    expected = torch.arange(8) < torch.tensor(visible)[:, None]
    assert torch.equal(mask, expected)

    model = _model("molt_strict_prefix", variant=variant, block_size=block_size, loops=3)
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % MICRO["vocab_size"]
    output = model(ids, targets=ids)
    torch.testing.assert_close(output["logits"][:, :4], model(changed)["logits"][:, :4], atol=1e-5, rtol=0)
    output["loss"].backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("block_size", [1, 3])
def test_molt_kv_cached_decode_matches_fixed_point_prefix(monkeypatch, ids, block_size):
    # Each traversal propagates memory across another earlier position/block.
    model = _model("molt_strict_prefix", loops=ids.shape[1] + 1, block_size=block_size).eval()
    with torch.no_grad():
        reference = model(ids)["logits"]
        prompt, cache = model.prefill(ids[:, :4])
    torch.testing.assert_close(prompt, reference[:, :4], atol=1e-5, rtol=0)
    calls = []
    traverse = model._traverse

    def track(*args, **kwargs):
        calls.append(1)
        return traverse(*args, **kwargs)

    monkeypatch.setattr(model, "_traverse", track)
    for pos in range(4, ids.shape[1]):
        calls.clear()
        previous = cache
        logits, cache = model.decode_step(ids[:, pos : pos + 1], cache)
        assert len(calls) == 1
        assert previous.length == pos and cache.length == pos + 1
        torch.testing.assert_close(logits, reference[:, pos : pos + 1], atol=1e-5, rtol=0)
