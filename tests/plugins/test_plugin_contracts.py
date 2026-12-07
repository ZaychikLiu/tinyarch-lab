"""External plugin isolation, optimizer cost admission, and all RLVR objectives."""

import json
import math
import typing

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.plugins import PluginConfig, discover_plugins, load_plugin, validate_plugin_contract
from tinyarch_lab.models.registry import PRESETS, build_model, get_preset, list_presets
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.optim.registry import ALL_OPTIMIZERS
from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
from tinyarch_lab.rl import algorithms
from tinyarch_lab.rl.trainer import run_rlvr_demo


def _external_plugin(root, width):
    path = root / "external_probe"
    path.mkdir(parents=True)
    (path / "method.json").write_text(json.dumps({"name": "external_probe", "family": "baseline", "options": {}}))
    (path / "__init__.py").write_text(
        f'config_overrides = {{"d_ff": {width}}}\n'
        'frozen = ("blocks.*.mixer.value_mix_logit",)\n'
        f'def stages(config):\n    return [{{"name": "train", "width": {width}}}]\n'
    )
    return root


def test_external_plugin_contract_stages_and_path_cache_isolation(tmp_path, monkeypatch):
    first = _external_plugin(tmp_path / "first", 64)
    second = _external_plugin(tmp_path / "second", 96)
    shape = dict(vocab_size=32, seq_len=8, d_model=32, n_layers=4, head_dim=16, n_heads=2, n_kv_heads=2)
    for root, width in ((first, 64), (second, 96), (first, 64)):
        monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(root))
        assert "external_probe" in discover_plugins() and "external_probe" in list_presets()
        config = get_preset("external_probe", **shape)
        assert config.d_ff == width
        assert load_plugin("external_probe").spec["path"] == str(root / "external_probe")
        model = build_model(config)
        assert model.plugin_stages == [{"name": "train", "width": width}]
        audit = audit_model_cost(config)
        assert audit["plugin_stages"] == model.plugin_stages
        verdict = validate_plugin_contract("external_probe")
        assert all(verdict[key] for key in ("shell", "gradients", "fake_tensor", "causal"))
    monkeypatch.delenv("TINYARCH_LAB_METHOD_PATHS")
    assert "external_probe" not in discover_plugins()
    with pytest.raises(KeyError):
        load_plugin("external_probe")


def test_plugin_contract_rejects_noncallable_stage_hook(tmp_path, monkeypatch):
    root = _external_plugin(tmp_path / "invalid", 64)
    (root / "external_probe" / "__init__.py").write_text("config_overrides = {}\nstages = 3\n")
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(root))
    with pytest.raises(ValueError, match="stages must be callable"):
        validate_plugin_contract("external_probe")


@pytest.fixture(scope="module")
def optimizer_anchor():
    config = LMConfig(vocab_size=16, seq_len=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)
    return config, audit_model_cost(config, optimizer_step_tokens=16)


@pytest.mark.parametrize("optimizer", tuple(ALL_OPTIMIZERS))
def test_every_optimizer_has_reconciled_cost_and_calibration(optimizer_anchor, optimizer):
    config, audit = optimizer_anchor
    assert len(SUPPORTED_OPTIMIZERS) == len(set(SUPPORTED_OPTIMIZERS))
    assert set(SUPPORTED_OPTIMIZERS) <= set(OPTIMIZER_COST_KEYS)
    assert set(ALL_OPTIMIZERS) == set(OPTIMIZER_COST_KEYS)
    key = OPTIMIZER_COST_KEYS[optimizer]
    cost = audit["flops_per_token_by_optimizer"][key]
    assert math.isfinite(cost) and cost > 0
    assert audit["optimizer_flops_by_name"][key] > 0
    calibrated, proof = calibrate_to_anchor(
        config, cost, optimizer=optimizer, optimizer_step_tokens=16, min_mult=2, max_mult=2, step=16
    )
    assert calibrated.d_ff == 32 and proof["matched"]
    assert proof["rel_error"] == 0
    assert proof["audit"]["optimizer"] == optimizer
    assert proof["audit"]["flops_per_token"] == cost


ALGORITHMS = ("grpo", "dapo", "reinforce_pp", "rloo", "maxrl", "gspo", "cispo", "sapo", "reinforce_zero", "vimco")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_all_rlvr_algorithms_train_reproducibly(algorithm):
    result = run_rlvr_demo(algorithm=algorithm, steps=2, group_size=3, seed=17)
    assert result == run_rlvr_demo(algorithm=algorithm, steps=2, group_size=3, seed=17)
    assert all(len(curve) == 2 and all(math.isfinite(v) for v in curve) for curve in result["curves"].values())
    assert all(a >= b for a, b in zip(result["curves"]["pass@k"], result["curves"]["pass^k"]))


@pytest.mark.parametrize(
    "name",
    [
        "grpo_loss",
        "dapo_loss",
        "reinforce_pp_loss",
        "rloo_loss",
        "gspo_loss",
        "cispo_loss",
        "sapo_loss",
        "reinforce_zero_loss",
    ],
)
def test_rlvr_policy_gradients_favor_success_and_ignore_padding(name):
    current = torch.zeros((1, 2, 3), requires_grad=True)
    old, reference = torch.zeros_like(current, requires_grad=True), torch.zeros_like(current, requires_grad=True)
    mask = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]])
    rewards = torch.tensor([[1.0, 0.0]], requires_grad=True)
    loss = getattr(algorithms, name)(current, old, reference, rewards, mask)
    loss.backward()
    assert (current.grad[0, 0, :2] < 0).all()
    assert (current.grad[0, 1, :2] > 0).all()
    assert torch.equal(current.grad[..., -1], torch.zeros((1, 2)))
    assert old.grad is None and reference.grad is None and rewards.grad is None


def test_rlvr_baselines_lengths_and_maximum_reward_objective():
    rewards, lengths = torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0, 6.0]])
    assert torch.equal(algorithms.opo_length_weighted_baseline(rewards, lengths), torch.tensor([[0.25]]))
    assert torch.equal(
        algorithms.length_penalty_reward(rewards, lengths, penalty=0.25, target_length=2), torch.tensor([[1.0, -1.0]])
    )
    current = torch.zeros((1, 2, 2), requires_grad=True)
    algorithms.maxrl_pass_at_k_loss(current, rewards, torch.ones_like(current)).backward()
    assert torch.equal(current.grad, torch.tensor([[[-1.0, -1.0], [0.0, 0.0]]]))
    with pytest.raises(ValueError, match="at least two"):
        algorithms.rloo_loss(
            current[:, :1], current[:, :1], current[:, :1], rewards[:, :1], torch.ones_like(current[:, :1])
        )
    with pytest.raises(ValueError, match="match"):
        algorithms.opo_length_weighted_baseline(rewards, lengths[:, :1])


def test_plugin_config_type_hints_and_from_dict_guards():
    hints = typing.get_type_hints(PluginConfig.__init__)
    assert "plugin" in hints and "plugin_options" in hints
    for bad in ([], "not_a_dict", None, 42):
        with pytest.raises(ValueError, match="Expected a mapping"):
            LMConfig.from_dict(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Expected a mapping"):
            PluginConfig.from_dict(bad)  # type: ignore[arg-type]


def test_lmconfig_plugin_identity_and_friendly_get_preset_errors():
    # Non-plugin built-in keeps plugin="" even if renamed to a plugin name.
    base_cfg = get_preset("dense_gqa")
    assert base_cfg.plugin == ""
    assert "plugin" not in base_cfg.to_dict()
    assert base_cfg.fingerprint == PRESETS["dense_gqa"].fingerprint
    assert LMConfig.from_dict(base_cfg.to_dict()) == PRESETS["dense_gqa"]

    renamed_builtin = get_preset(
        "dense_gqa", name="ttt_e2e", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32
    )
    assert renamed_builtin.name == "ttt_e2e"
    assert renamed_builtin.plugin == ""
    built_builtin = build_model(renamed_builtin)
    assert type(built_builtin) is ModularLM

    # Legacy auto-lookup when plugin is None.
    legacy = LMConfig(
        name="ttt_e2e", vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32
    )
    assert legacy.plugin is None
    assert type(build_model(legacy)) is not ModularLM

    # Friendly difflib error instead of 329-name wall.
    with pytest.raises(KeyError) as exc_info:
        get_preset("dens_gqa")
    msg = str(exc_info.value)
    assert "Did you mean:" in msg and "dense_gqa" in msg and "Run 'tinyarch-lab list'" in msg
    assert len(msg) < 300


@pytest.mark.parametrize(
    "name,custom_opts",
    [
        ("tidar_single_pass", {"draft_len": 2}),
        ("dlcm_concept_moe", {"moe_experts": 6, "moe_top_k": 2}),
        ("benice_kv_share", {"gamma": 0.1}),
        ("sla2_router", {"sparse_block_size": 2}),
    ],
)
def test_plugin_roundtrip_with_rename_preserves_plugin_identity(name, custom_opts):
    shape = dict(vocab_size=32, seq_len=8, d_model=16, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32, n_layers=4)
    # Default-option plugin config omits plugin in to_dict() and restores it in from_dict().
    cfg_default = get_preset(name, **shape)
    assert cfg_default.plugin == name
    assert "plugin" not in cfg_default.to_dict()
    restored_default = LMConfig.from_dict(cfg_default.to_dict()).with_updates(name="renamed_default")
    assert restored_default.plugin == name and restored_default.name == "renamed_default"
    assert type(build_model(restored_default)) is load_plugin(name).model if load_plugin(name).model else ModularLM
    reloaded_default = LMConfig.from_dict(json.loads(restored_default.canonical_json()))
    assert reloaded_default.plugin == name and reloaded_default.fingerprint == restored_default.fingerprint

    # Custom-option PluginConfig roundtrip + rename.
    cfg_custom = get_preset(name, **shape, **custom_opts)
    assert isinstance(cfg_custom, PluginConfig)
    assert cfg_custom.plugin == name
    restored_custom = LMConfig.from_dict(cfg_custom.to_dict()).with_updates(name="renamed_custom")
    assert isinstance(restored_custom, PluginConfig)
    assert restored_custom.plugin == name and restored_custom.name == "renamed_custom"
    model = build_model(restored_custom)
    if load_plugin(name).model is not None:
        assert type(model) is load_plugin(name).model
