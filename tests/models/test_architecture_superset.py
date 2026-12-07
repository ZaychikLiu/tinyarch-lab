"""Concept coverage and executable contracts for the 258-preset architecture superset."""

import builtins
import importlib
import json
from pathlib import Path

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.plugins import build_plugin_model, discover_plugins
from tinyarch_lab.models.registry import PRESETS, get_preset
from tinyarch_lab.protocol.compute import audit_model_cost

ROOT = Path(__file__).resolve().parents[2]
# Canonical concept names mapped to TinyArch Lab's registered presets.
CONCEPTS = {
    "dense": "dense_sssl",
    "ut_act": "loop_ut_act",
    "fixed_recursive": "loop_fixed_recursive",
    "huginn": "loop_huginn",
    "ouro": "loop_ouro",
    "deeploop": "loop_deeploop",
    "circle": "loop_circle",
    "loopformer": "loop_loopformer",
    **{
        name: name
        for name in (
            "dense_full",
            "dense_gqa",
            "mla",
            "yoco",
            "dsa",
            "qsa",
            "nsa",
            "seer",
            "moba",
            "deltanet",
            "gla",
            "kda",
            "retnet",
            "elu_linear",
            "elu_norm",
            "elu_qknorm",
            "gdn",
            "kda_no_ve",
            "residual_standard",
            "hc",
            "mhc",
            "attnres",
            "gdn_hybrid",
            "gdn_hybrid_swa",
            "deltanet_hybrid",
            "kda_hybrid",
            "qsa_hybrid",
            "moba_hybrid",
            "mla_nope",
            "mha_no_ve",
            "attnres_canon_abcd",
            "attnres_full_canon_abcd",
            "gated_attention",
            "gated_attention_headwise",
            "inkling_rel",
            "msar",
            "simplehc",
            "xsa",
            "t3_moe_relu2",
            "t3_hybrid_kda_dsa_moe",
            "t3_looped_moe",
        )
    },
}
PLUGINS = (
    "attnres_canon_abcd",
    "attnres_full_canon_abcd",
    "gated_attention",
    "gated_attention_headwise",
    "inkling_rel",
    "msar",
    "simplehc",
    "xsa",
    "hydra",
    "canon_depth_lab",
    "ngram_canon_attnres",
    "sconv_out",
    "sconv_dynamic_out",
    "mla_qknorm",
    "mla_nope_qknorm",
    "ihc",
)
SHAPE = dict(vocab_size=32, seq_len=8, d_model=32, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=48, n_layers=4)


def test_superset_258_presets_and_49_concepts_valid():
    assert len(PRESETS) >= 298
    for name, cfg in PRESETS.items():
        cfg.validate()
        assert cfg.name == name
    assert len(CONCEPTS) >= 49
    for path in (ROOT / "configs" / "scaling").glob("*.json"):
        if path.name == "t3.json":
            assert json.loads(path.read_text())["schema"] == "tinyarch-lab-t3-scaling-v1"
            continue
        if path.name == "t2_50b.json":
            assert json.loads(path.read_text())["schema"] == "tinyarch-lab-t2-50b-v1"
            continue
        if path.name == "fixed_tpp_ladder.json":
            assert json.loads(path.read_text())["schema"] == "tinyarch-lab-fixed-tpp-ladder-v1"
            continue
        if path.name == "t1_bridge.json":
            assert json.loads(path.read_text())["schema"] == "tinyarch-lab-t1-bridge-v1"
            continue
        if path.name == "t3_looped_r4_moe.json":
            assert json.loads(path.read_text())["schema"] == "tinyarch-lab-t3-looped-r4-moe-v1"
            continue
        config = LMConfig.from_dict(json.loads(path.read_text()))
        config.validate()
    for concept, name in CONCEPTS.items():
        assert name in PRESETS, concept
    for name in ("t3_moe_relu2", "t3_hybrid_kda_dsa_moe", "t3_looped_moe"):
        assert (ROOT / "configs" / "scaling" / f"{name}.json").is_file()


def test_plugin_discovery_does_not_import_implementation(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert not name.startswith(("tinyarch_lab.methods", "tinyarch_lab_plugin_")), name
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    def forbidden(*args, **kwargs):
        pytest.fail("Manifest discovery attempted to import executable plugin code")

    monkeypatch.setattr(importlib, "import_module", forbidden)
    monkeypatch.setattr(importlib.util, "spec_from_file_location", forbidden)
    discovered = discover_plugins()
    assert len(PLUGINS) >= 16
    assert set(PLUGINS) <= discovered.keys()


@pytest.mark.parametrize("name", PLUGINS)
def test_plugin_build_gradients_causal_suffix_and_fake_audit(name):
    model = build_plugin_model(name, **SHAPE).eval()
    ids = torch.arange(16).reshape(2, 8)
    changed = ids.clone()
    changed[:, 4:] = changed[:, 4:].flip(-1)
    with torch.no_grad():
        before = model(ids)["logits"]
        after = model(changed)["logits"]
    assert before.shape == (2, 8, 32)
    assert torch.isfinite(before).all()
    torch.testing.assert_close(before[:, :4], after[:, :4], atol=1e-6, rtol=0)
    model(ids, targets=ids.roll(-1, -1))["loss"].backward()
    trainable = [(key, p) for key, p in model.named_parameters() if p.requires_grad]
    assert trainable
    for key, parameter in trainable:
        assert parameter.grad is not None, key
        assert torch.isfinite(parameter.grad).all(), key
    assert model.token_embedding.weight.grad.abs().sum() > 0
    audit = audit_model_cost(get_preset(name, **SHAPE))
    assert audit["zero_real_weight_allocation"] is True
    assert audit["unknown_ops"] == {}
    assert audit["forward_flops_per_token"] > 0
    assert audit["backward_flops_per_token"] > 0


def test_all_json_configs_are_free_of_local_user_paths_and_internal_terms():
    paths = list((ROOT / "configs").rglob("*.json"))
    assert paths
    forbidden = ("/" + "Users/", "/" + "home/", "Next" + "Transformer")
    for path in paths:
        content = path.read_text()
        for token in forbidden:
            assert token not in content, (path.relative_to(ROOT), token)
