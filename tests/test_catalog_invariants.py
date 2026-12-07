"""Centralized relational invariants across TinyArch Lab model, optimizer, lab, and ablation catalogs."""

from __future__ import annotations

from tinyarch_lab.experiments.ablations import ABLATION_SUITES, ALL_ABLATION_SUITES, EXTENDED_ABLATION_SUITES
from tinyarch_lab.experiments.conjectures import ALL_LABS, CONJECTURE_LABS
from tinyarch_lab.experiments.frontier_labs import FRONTIER_LABS
from tinyarch_lab.experiments.runner import DEFAULT_PRESETS
from tinyarch_lab.models.plugins import discover_plugins
from tinyarch_lab.models.registry import PRESET_META, PRESETS
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.optim.registry import ALL_OPTIMIZERS, FRONTIER_OPTIMIZER_NAMES
from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS
from tinyarch_lab.systems.hardware import HARDWARE_CATALOG


def test_preset_and_plugin_catalog_invariants():
    assert len(PRESETS) == len(PRESET_META) >= 298
    assert set(PRESETS) == set(PRESET_META)
    assert len(DEFAULT_PRESETS) == len(set(DEFAULT_PRESETS)) >= 110
    assert set(DEFAULT_PRESETS) <= set(PRESETS)

    flagship_stubs = [
        name
        for name, meta in PRESET_META.items()
        if meta.get("tier") == "flagship" and meta.get("fidelity_tier") == "proxy_stub"
    ]
    assert flagship_stubs == []

    plugins = discover_plugins()
    assert len(plugins) >= 40
    for name, spec in plugins.items():
        assert spec["name"] == name
        assert spec["family"]


def test_optimizer_lab_ablation_and_hardware_invariants():
    assert len(SUPPORTED_OPTIMIZERS) >= 41
    assert set(OPTIMIZER_COST_KEYS) == set(ALL_OPTIMIZERS)
    assert set(SUPPORTED_OPTIMIZERS) <= set(OPTIMIZER_COST_KEYS)
    assert set(SUPPORTED_OPTIMIZERS) <= set(ALL_OPTIMIZERS)
    assert set(FRONTIER_OPTIMIZER_NAMES) <= set(ALL_OPTIMIZERS)

    assert len(CONJECTURE_LABS) >= 45
    assert len(FRONTIER_LABS) >= 13
    assert set(CONJECTURE_LABS) <= set(ALL_LABS)
    assert set(FRONTIER_LABS) <= set(ALL_LABS)

    assert len(ABLATION_SUITES) >= 24
    assert len(EXTENDED_ABLATION_SUITES) >= 6
    assert set(ABLATION_SUITES) <= set(ALL_ABLATION_SUITES)
    assert set(EXTENDED_ABLATION_SUITES) <= set(ALL_ABLATION_SUITES)
    for spec in ALL_ABLATION_SUITES.values():
        assert len(spec["arms"]) >= 2
        assert spec["anchor_arm"] in spec["arms"]

    assert len(HARDWARE_CATALOG) >= 16
