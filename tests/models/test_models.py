"""All registered compositions, configuration identity, and attention algebra."""

import hashlib
import json
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.mixers.modifiers import apply_learnable_sink
from tinyarch_lab.models.pe import RotaryEmbedding
from tinyarch_lab.models.registry import PRESETS, build_model, get_preset


def tiny_preset(name):
    # Keep four layers so the 3:1 hybrid and P-R-C structures are exercised.
    return get_preset(
        name,
        vocab_size=32,
        seq_len=7,
        d_model=16,
        n_layers=4,
        head_dim=4,
        d_ff=24,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=8,
        moe_latent_dim=8,
        engram_table_size=31,
        engram_dim=4,
        sparse_block_size=2,
        sparse_topk=2,
        window_size=3,
        dsa_indexer_heads=2,
        dsa_indexer_dim=4,
        chunk_size=3,
        loop_repeats=2,
    )


def test_registry_has_all_canonical_presets():
    assert len(PRESETS) >= 298
    from tinyarch_lab.experiments.runner import DEFAULT_PRESETS

    assert len(DEFAULT_PRESETS) == len(set(DEFAULT_PRESETS)) >= 110
    assert set(DEFAULT_PRESETS) <= PRESETS.keys()
    original = {
        "dense_gqa",
        "dense_mha",
        "gdn",
        "kda",
        "deltanet",
        "gla",
        "mamba2",
        "dsa",
        "nsa",
        "moba",
        "mla",
        "yoco",
        "yoco_pp",
        "hybrid_kda_mla_3_1",
        "hybrid_gdn_full_3_1",
        "hc",
        "mhc",
        "attnres",
        "block_attnres",
        "moe_aux_free",
        "latent_moe",
        "moe_hash",
        "loop_prc",
        "loop_ouro",
        "loop_mor",
        "loop_deeploop",
        "engram_gqa",
        "memory_attn_gqa",
    }
    assert len(original) == 28
    assert original <= PRESETS.keys()


@pytest.mark.parametrize(
    "name,family,domain,arxiv,options",
    [
        ("stable_gdn2", "linear", "1.1", "2611.34051", dict(mixer="stable_gdn2", pe="nope")),
        ("model_carving", "residual", "2.4", "2611.27962", dict(carving_gates=True)),
        ("model_carving_attnres", "residual", "2.4", "2611.27962", dict(residual="block_attnres", carving_gates=True)),
        (
            "loop_urm",
            "looped",
            "2.2",
            "2512.14693",
            dict(ffn="conv_swiglu", loop_mode="fixed_recursive", loop_repeats=4, loop_truncate_bptt=2),
        ),
    ],
)
def test_public_mechanism_preset_metadata_and_json(name, family, domain, arxiv, options):
    from tinyarch_lab.models.registry import PRESET_META

    config = get_preset(name)
    assert config.family == family
    assert PRESET_META[name]["domain_code"] == domain
    assert PRESET_META[name]["arxiv_id"] == arxiv
    for key, value in options.items():
        assert getattr(config, key) == value
    assert LMConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_forward_backward_counts_and_exact_role_partition(name):
    torch.manual_seed(140)
    model = build_model(tiny_preset(name))
    ids = torch.randint(0, 32, (2, 7))
    output = model(ids, ids.roll(-1, dims=1))
    assert output["logits"].shape == (2, 7, 32)
    assert torch.isfinite(output["logits"]).all()
    assert output["loss"].ndim == 0 and torch.isfinite(output["loss"])
    output["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    # Some mechanisms deliberately leave dormant projections (e.g. hash routers).
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.token_embedding.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.blocks.parameters() if p.ndim == 2)

    parameters = list(model.parameters())
    groups = model.parameter_groups_by_role()
    grouped = [p for group in groups.values() for p in group]
    assert Counter(map(id, grouped)) == Counter(map(id, parameters))
    assert len(grouped) == len(set(map(id, grouped)))
    counts = model.count_params()
    assert counts["total"] == sum(p.numel() for p in parameters)
    embeddings = {id(m.weight): m.weight for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    assert counts["non_embedding"] == counts["total"] - sum(p.numel() for p in embeddings.values())
    assert 0 < counts["active"] <= counts["total"]
    assert counts["dense_equiv"] >= counts["active"]
    if model.config.ffn in {"moe", "latent_moe"}:
        assert counts["active"] < counts["total"]
    else:
        assert counts["active"] == counts["total"]
    if model.config.loop_mode != "none" or model.config.moe_shared_pool or model.config.residual == "simple_hc":
        assert counts["dense_equiv"] > counts["active"]
    else:
        assert counts["dense_equiv"] == counts["active"]


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_config_canonical_sha256_identity(name):
    config = PRESETS[name]
    raw = config.to_dict()
    reconstructed = LMConfig.from_dict(dict(reversed(list(raw.items()))))
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    assert reconstructed == config
    assert config.canonical_json() == reconstructed.canonical_json() == canonical
    # Public fingerprints are explicitly the first 16 SHA-256 hex characters.
    assert config.fingerprint == hashlib.sha256(canonical.encode()).hexdigest()[:16]
    assert config.with_updates(init_std=config.init_std + 0.001).fingerprint != config.fingerprint
    with pytest.raises(FrozenInstanceError):
        config.d_model = 8


CONFIG_PATHS = sorted((Path(__file__).resolve().parents[2] / "configs" / "scaling").glob("*.json"))


def test_all_config_files_present():
    assert len(CONFIG_PATHS) >= 5


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_config_file_roundtrip(path):
    if (path.parent.name, path.name) == ("scaling", "t3.json"):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "tinyarch-lab-t3-scaling-v1"
        assert len(manifest["cells"]) == 16
        assert json.loads(json.dumps(manifest, allow_nan=False)) == manifest
        return
    if (path.parent.name, path.name) == ("scaling", "t2_50b.json"):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "tinyarch-lab-t2-50b-v1"
        assert len(manifest["cells"]) == 10
        assert json.loads(json.dumps(manifest, allow_nan=False)) == manifest
        return
    if (path.parent.name, path.name) == ("scaling", "fixed_tpp_ladder.json"):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "tinyarch-lab-fixed-tpp-ladder-v1"
        assert len(manifest["cells"]) == 80
        assert json.loads(json.dumps(manifest, allow_nan=False)) == manifest
        return
    if (path.parent.name, path.name) == ("scaling", "t1_bridge.json"):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "tinyarch-lab-t1-bridge-v1"
        assert len(manifest["cells"]) == 24
        assert all(c["status"] == "open" for c in manifest["cells"])
        assert json.loads(json.dumps(manifest, allow_nan=False)) == manifest
        return
    if (path.parent.name, path.name) == ("scaling", "t3_looped_r4_moe.json"):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "tinyarch-lab-t3-looped-r4-moe-v1"
        assert len(manifest["cells"]) == 7
        assert all(c["status"] == "open" for c in manifest["cells"])
        assert json.loads(json.dumps(manifest, allow_nan=False)) == manifest
        return
    config = LMConfig.from_dict(json.loads(path.read_text()))
    config.validate()
    restored = LMConfig.from_dict(json.loads(config.canonical_json()))
    assert restored == config
    assert restored.fingerprint == config.fingerprint
    assert isinstance(restored.layer_mixers, tuple)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rope_long_positions_keep_fp32_phases(dtype):
    rope = RotaryEmbedding(32).to(dtype=dtype)
    cos, sin = rope(8, offset=4096, dtype=dtype)
    position = torch.arange(4096, 4104, dtype=torch.float32)
    frequency = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(0, 32, 2) / 32)
    expected = position[:, None] * frequency
    torch.testing.assert_close(cos, expected.cos().repeat_interleave(2, -1).to(dtype))
    torch.testing.assert_close(sin, expected.sin().repeat_interleave(2, -1).to(dtype))
    phases = torch.cat([cos, sin], dim=-1)
    assert (phases[1:] != phases[:-1]).any(dim=-1).all()
    # BF16 position arithmetic would collapse 4096 and 4097 before sin/cos.
    assert torch.tensor(4096, dtype=torch.bfloat16) == torch.tensor(4097, dtype=torch.bfloat16)


@pytest.mark.parametrize("per_head", [False, True])
def test_learnable_sink_exact_zero_value_softmax_equivalence(per_head):
    torch.manual_seed(10)
    scores = torch.randn(2, 3, 5, 7, requires_grad=True)
    values = torch.randn(2, 3, 7, 4, requires_grad=True)
    bias = torch.randn(3 if per_head else (), requires_grad=True)
    regular = scores.softmax(-1) @ values
    actual = apply_learnable_sink(regular, scores.logsumexp(-1), bias)
    sink_score = bias.reshape(1, 3, 1, 1) if per_head else bias
    extended = torch.cat([scores, sink_score.expand(2, 3, 5, 1)], -1)
    expected = extended.softmax(-1)[..., :-1] @ values
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    upstream = torch.randn_like(actual)
    lhs = torch.autograd.grad((actual * upstream).sum(), (scores, values, bias), retain_graph=True)
    rhs = torch.autograd.grad((expected * upstream).sum(), (scores, values, bias))
    for a, b in zip(lhs, rhs):
        torch.testing.assert_close(a, b, atol=5e-7, rtol=1e-5)
