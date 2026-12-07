"""Composable language models and the curated micro-scale model registry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .config import LMConfig
from .plugins import PluginConfig, build_plugin_model, discover_plugins, load_plugin, validate_plugin_contract
from .registry import PRESET_META, PRESETS, build_model, get_preset, list_presets

if TYPE_CHECKING:
    from .lm import ModularBlock, ModularLM
    from .serialization import load_pretrained, save_pretrained

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ModularLM": ("tinyarch_lab.models.lm", "ModularLM"),
    "ModularBlock": ("tinyarch_lab.models.lm", "ModularBlock"),
    "save_pretrained": ("tinyarch_lab.models.serialization", "save_pretrained"),
    "load_pretrained": ("tinyarch_lab.models.serialization", "load_pretrained"),
}

__all__ = [
    "LMConfig",
    "ModularBlock",
    "ModularLM",
    "PRESETS",
    "PRESET_META",
    "PluginConfig",
    "build_model",
    "build_plugin_model",
    "discover_plugins",
    "get_preset",
    "list_presets",
    "load_plugin",
    "load_pretrained",
    "save_pretrained",
    "validate_plugin_contract",
]


def __getattr__(name: str) -> Any:
    # Keep configuration/registry access usable without importing torch or mixers.
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
