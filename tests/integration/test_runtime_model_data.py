"""Cursor continuation, digest invalidation, fused parity and packed isolation."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from tinyarch_lab.data.pipeline import ShardDataset, SplitManager
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer


def tiny(**kwargs):
    return LMConfig(
        vocab_size=32, d_model=16, head_dim=4, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=32, seq_len=16
    ).with_updates(**kwargs)


def test_shard_cursor_exact_continuation_and_compatibility(tmp_path):
    path = tmp_path / "tokens.jsonl"
    path.write_text("\n".join('{"input_ids":[' + str(i) + "]}" for i in range(6)))
    data = ShardDataset([path])
    iterator = iter(data)
    assert next(iterator) == [0]
    assert next(iterator) == [1]
    saved = data.state_dict()
    restored = ShardDataset([path])
    restored.load_state_dict(saved)
    assert list(restored) == list(iterator) == [[i] for i in range(2, 6)]
    assert list(restored) == [[i] for i in range(6)]
    path.write_text('{"input_ids":[9]}')
    with pytest.raises(ValueError, match="Incompatible"):
        ShardDataset([path]).load_state_dict(saved)


def test_split_digest_cache_avoids_reads_but_detects_mutation(tmp_path):
    import os

    paths = [tmp_path / f"{i}.txt" for i in range(3)]
    for i, path in enumerate(paths):
        path.write_text(str(i))
    splits = SplitManager(dict(zip(SplitManager.names, [[p] for p in paths])))
    with patch("pathlib.Path.open", side_effect=AssertionError("unexpected content read")):
        splits.validate()
        assert splits["train"] == (paths[0],)
    prev_ns = paths[2].stat().st_mtime_ns
    paths[2].write_text("0")
    if paths[2].stat().st_mtime_ns == prev_ns:
        os.utime(paths[2], ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))
    with pytest.raises(ValueError, match="overlap"):
        splits.validate()


def test_sdpa_forward_gradient_parity_and_modifier_fallback():
    cfg = tiny()
    eager = StandardAttentionMixer(cfg, 0, "gqa", "rope")
    fused = StandardAttentionMixer(cfg.with_updates(backend="auto"), 0, "gqa", "rope")
    fused.load_state_dict(eager.state_dict())
    x = torch.randn(2, 9, 16, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    expected = eager(x)[0]
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as call:
        actual = fused(z)[0]
        assert call.call_count == 1
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.testing.assert_close(x.grad, z.grad, atol=1e-6, rtol=1e-5)
    for kwargs in (
        {"use_xsa": True},
        {"learnable_sink": True},
        {"logit_softcap": 3.0},
        {"output_gate": "headwise"},
        {"use_diff_attn_v2": True},
    ):
        modified = StandardAttentionMixer(cfg.with_updates(backend="auto", **kwargs), 0, "gqa", "rope")
        with patch.object(F, "scaled_dot_product_attention", side_effect=AssertionError("modifier bypassed")):
            modified(x.detach())


@pytest.mark.parametrize("mixer", ["gqa", "gdn", "lfm2_conv"])
def test_packed_matches_independent_documents_and_gradient(mixer):
    model = ModularLM(tiny(mixer=mixer, backend="auto")).eval()
    ids = torch.randint(0, 32, (2, 9))
    targets = torch.randint(0, 32, (2, 9))
    boundaries = torch.tensor([0, 3, 9], dtype=torch.int32)
    packed = model(ids, targets, cu_seqlens=boundaries, collect_telemetry=True)
    a, b = model(ids[:, :3], targets[:, :3]), model(ids[:, 3:], targets[:, 3:])
    torch.testing.assert_close(packed["logits"], torch.cat([a["logits"], b["logits"]], 1))
    torch.testing.assert_close(packed["loss"], (a["loss"] * 3 + b["loss"] * 6) / 9)
    changed = ids.clone()
    changed[:, :3] = (changed[:, :3] + 1) % 32
    torch.testing.assert_close(model(changed, cu_seqlens=boundaries)["logits"][:, 3:], packed["logits"][:, 3:])
    packed["loss"].backward()
    assert model.token_embedding.weight.grad is not None
    assert packed["hidden_absmax_to_rms"] >= 1
    flat = model(ids[0], cu_seqlens=boundaries)
    assert flat["logits"].shape == (9, 32)
    with pytest.raises(ValueError, match="strictly partition"):
        model(ids, cu_seqlens=torch.tensor([0, 3, 3, 9]))
