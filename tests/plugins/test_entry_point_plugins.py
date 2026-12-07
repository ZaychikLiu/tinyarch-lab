"""Tests for PEP 621 entry-point plugin discovery without eager imports."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from tinyarch_lab.models.plugins import (
    ENTRY_POINT_GROUP,
    PluginConfig,
    apply_plugin,
    build_plugin_model,
    clear_plugin_cache,
    discover_plugin_errors,
    discover_plugins,
    load_plugin,
    validate_plugin_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_ROOT = REPO_ROOT / "examples" / "external_plugin_template"


class _FakeDist:
    def __init__(self, root: Path, name: str = "tinyarch-lab-demo-plugin") -> None:
        self._root = root
        self.name = name
        self.files = [Path("tinyarch_demo_plugin/demo_rms_residual/method.json")]

    def locate_file(self, path: Any) -> Path:
        return self._root / Path(path)

    def read_text(self, filename: str) -> str | None:
        return None


class _FakeEntryPoint:
    def __init__(self, name: str, value: str, dist: _FakeDist) -> None:
        self.name = name
        self.value = value
        self.group = ENTRY_POINT_GROUP
        self.dist = dist

    def load(self) -> Any:
        raise AssertionError("discover_plugins must NOT call entry_point.load()!")


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch, items: Iterable[_FakeEntryPoint]) -> None:
    eps = list(items)

    def _fake_entry_points(*, group: str | None = None, **_: Any) -> list[_FakeEntryPoint]:
        return eps if group == ENTRY_POINT_GROUP else []

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)
    clear_plugin_cache()


def test_entry_point_discovery_lazy_no_import_and_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_pkg = "tinyarch_demo_plugin"
    for loaded_name in [k for k in list(sys.modules) if k == sentinel_pkg or k.startswith(sentinel_pkg + ".")]:
        sys.modules.pop(loaded_name, None)

    ep = _FakeEntryPoint(
        "demo_rms_residual",
        "tinyarch_demo_plugin.demo_rms_residual",
        _FakeDist(TEMPLATE_ROOT),
    )
    _patch_entry_points(monkeypatch, [ep])
    try:
        plugins = discover_plugins()
        assert "demo_rms_residual" in plugins
        assert plugins["demo_rms_residual"]["source"] == "entry_point"
        assert plugins["demo_rms_residual"]["distribution"] == "tinyarch-lab-demo-plugin"
        assert sentinel_pkg not in sys.modules

        model = build_plugin_model(
            "demo_rms_residual",
            residual_gain=0.5,
            vocab_size=32,
            seq_len=8,
            d_model=32,
            n_layers=2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=16,
            d_ff=64,
        )
        assert isinstance(model.config, PluginConfig)
        assert model.config.plugin == "demo_rms_residual"
        restored = PluginConfig.from_dict(model.config.to_dict())
        assert restored.fingerprint == model.config.fingerprint

        contract = validate_plugin_contract("demo_rms_residual")
        assert contract["causal"] is True and contract["backward_causal"] is True
    finally:
        clear_plugin_cache()


def test_entry_point_opt_out_and_duplicate_or_mismatch_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ep = _FakeEntryPoint(
        "demo_rms_residual",
        "tinyarch_demo_plugin.demo_rms_residual",
        _FakeDist(TEMPLATE_ROOT),
    )
    _patch_entry_points(monkeypatch, [ep])
    try:
        monkeypatch.setenv("TINYARCH_LAB_DISABLE_ENTRY_POINTS", "1")
        assert "demo_rms_residual" not in discover_plugins()

        monkeypatch.delenv("TINYARCH_LAB_DISABLE_ENTRY_POINTS", raising=False)
        assert "demo_rms_residual" in discover_plugins()

        # Mismatched manifest name rejected.
        bad_dir = tmp_path / "pkg" / "wrong_dir"
        bad_dir.mkdir(parents=True)
        (bad_dir / "method.json").write_text(
            json.dumps({"name": "wrong_dir", "family": "residual", "options": {}}), encoding="utf-8"
        )
        (bad_dir / "__init__.py").write_text("", encoding="utf-8")
        bad_ep = _FakeEntryPoint("expected_name", "pkg.wrong_dir", _FakeDist(tmp_path))
        _patch_entry_points(monkeypatch, [bad_ep])
        with pytest.raises(ValueError, match="does not match manifest name"):
            discover_plugins()

        # Duplicate against builtin raises ValueError.
        dup_dir = tmp_path / "dup" / "simplehc"
        dup_dir.mkdir(parents=True)
        (dup_dir / "method.json").write_text(
            json.dumps({"name": "simplehc", "family": "residual", "options": {}}), encoding="utf-8"
        )
        (dup_dir / "__init__.py").write_text("", encoding="utf-8")
        dup_ep = _FakeEntryPoint("simplehc", "dup.simplehc", _FakeDist(tmp_path))
        _patch_entry_points(monkeypatch, [dup_ep])
        with pytest.raises(ValueError, match="Duplicate plugin name"):
            discover_plugins()
    finally:
        clear_plugin_cache()


def test_entry_point_relative_imports_and_unresolved_error_reporting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pkg_root = tmp_path / "rel_pkg"
    plugin_dir = pkg_root / "methods" / "rel_demo"
    plugin_dir.mkdir(parents=True)
    (pkg_root / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "methods" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "methods" / "common.py").write_text("SHARED_SCALE = 0.75\n", encoding="utf-8")
    (plugin_dir / "method.json").write_text(
        json.dumps({"name": "rel_demo", "family": "residual", "options": {}}),
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(
        "from ..common import SHARED_SCALE\n"
        "config_overrides = {}\n"
        "def init(model):\n"
        "    model._rel_scale = SHARED_SCALE\n",
        encoding="utf-8",
    )

    class _RelDist(_FakeDist):
        def __init__(self, root: Path) -> None:
            super().__init__(root, name="rel-demo-pkg")
            self.files = [Path("rel_pkg/methods/rel_demo/method.json")]

    ep_rel = _FakeEntryPoint("rel_demo", "rel_pkg.methods.rel_demo", _RelDist(tmp_path))
    ep_missing = _FakeEntryPoint("ghost_plugin", "missing_pkg.ghost_plugin", _FakeDist(tmp_path / "nope", "ghost-pkg"))
    _patch_entry_points(monkeypatch, [ep_rel, ep_missing])
    try:
        with pytest.warns(UserWarning, match="ghost_plugin"):
            discovered = discover_plugins()
        assert "rel_demo" in discovered
        assert discovered["rel_demo"]["module_name"] == "rel_pkg.methods.rel_demo"

        errors = discover_plugin_errors()
        assert len(errors) == 1
        assert errors[0]["name"] == "ghost_plugin"
        assert errors[0]["distribution"] == "ghost-pkg"

        model = build_plugin_model(
            "rel_demo",
            vocab_size=32,
            seq_len=8,
            d_model=32,
            n_layers=2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=16,
            d_ff=64,
        )
        assert getattr(model, "_rel_scale", None) == 0.75
    finally:
        for mod_name in [k for k in list(sys.modules) if k == "rel_pkg" or k.startswith("rel_pkg.")]:
            sys.modules.pop(mod_name, None)
        clear_plugin_cache()


def test_extra_paths_forwarded_and_real_dist_info_direct_url_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tinyarch_lab.models.config import LMConfig

    # 1. extra_paths forwarding across load_plugin / apply_plugin / build_plugin_model / validate_plugin_contract.
    ext_root = tmp_path / "extra_plugins"
    ext_plugin = ext_root / "path_scale_plugin"
    ext_plugin.mkdir(parents=True)
    (ext_plugin / "method.json").write_text(
        json.dumps({"name": "path_scale_plugin", "family": "residual", "options": {"gain": 1.0}}),
        encoding="utf-8",
    )
    (ext_plugin / "__init__.py").write_text(
        "config_overrides = {}\ndef init(model):\n    model._path_ok = True\n",
        encoding="utf-8",
    )
    clear_plugin_cache()
    hooks = load_plugin("path_scale_plugin", extra_paths=[ext_root])
    assert hooks.spec["name"] == "path_scale_plugin"
    cfg = apply_plugin(
        LMConfig(vocab_size=32, seq_len=8, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64),
        "path_scale_plugin",
        extra_paths=[ext_root],
        gain=2.0,
    )
    assert cfg.plugin == "path_scale_plugin"
    model = build_plugin_model(
        "path_scale_plugin",
        extra_paths=[ext_root],
        vocab_size=32,
        seq_len=8,
        d_model=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=16,
        d_ff=64,
    )
    assert getattr(model, "_path_ok", False) is True
    contract = validate_plugin_contract("path_scale_plugin", extra_paths=[ext_root])
    assert contract["causal"] is True

    # Save & reload an extra_paths-loaded plugin via load_pretrained and ModularLM.from_pretrained.
    import torch

    from tinyarch_lab.models.lm import ModularLM
    from tinyarch_lab.models.serialization import load_pretrained

    plugin_ckpt = tmp_path / "extra_path_ckpt"
    model.eval()
    model.save_pretrained(plugin_ckpt, safe_serialization=True)
    reloaded = load_pretrained(plugin_ckpt, extra_paths=[ext_root])
    reloaded_cls = ModularLM.from_pretrained(plugin_ckpt, extra_paths=[ext_root])
    assert reloaded.config.plugin == "path_scale_plugin"
    assert getattr(reloaded, "_path_ok", False) is True
    assert getattr(reloaded_cls, "_path_ok", False) is True
    sample_ids = torch.randint(0, 32, (1, 6))
    with torch.no_grad():
        assert torch.equal(model(sample_ids)["logits"], reloaded(sample_ids)["logits"])
        assert torch.equal(model(sample_ids)["logits"], reloaded_cls(sample_ids)["logits"])

    # 2. Real .dist-info metadata + direct_url.json generated from examples/external_plugin_template.
    site_dir = tmp_path / "site_packages"
    dist_info = site_dir / "tinyarch_demo_plugin-0.1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tinyarch-lab-demo-plugin\nVersion: 0.1.0\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        "[tinyarch_lab.methods]\ndemo_rms_residual = tinyarch_demo_plugin.demo_rms_residual\n",
        encoding="utf-8",
    )
    (dist_info / "direct_url.json").write_text(
        json.dumps({"url": TEMPLATE_ROOT.resolve().as_uri(), "dir_info": {"editable": True}}),
        encoding="utf-8",
    )
    for loaded_name in [
        k for k in list(sys.modules) if k == "tinyarch_demo_plugin" or k.startswith("tinyarch_demo_plugin.")
    ]:
        sys.modules.pop(loaded_name, None)
    monkeypatch.syspath_prepend(str(site_dir))
    clear_plugin_cache()
    try:
        plugins = discover_plugins()
        assert "demo_rms_residual" in plugins
        assert plugins["demo_rms_residual"]["source"] == "entry_point"
        assert plugins["demo_rms_residual"]["distribution"] == "tinyarch-lab-demo-plugin"
        assert "tinyarch_demo_plugin" not in sys.modules
        built = build_plugin_model(
            "demo_rms_residual",
            vocab_size=32,
            seq_len=8,
            d_model=32,
            n_layers=2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=16,
            d_ff=64,
        )
        assert built.config.plugin == "demo_rms_residual"
    finally:
        for loaded_name in [
            k for k in list(sys.modules) if k == "tinyarch_demo_plugin" or k.startswith("tinyarch_demo_plugin.")
        ]:
            sys.modules.pop(loaded_name, None)
        clear_plugin_cache()
