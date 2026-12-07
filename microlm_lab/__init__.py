"""Independent, clean-room PyTorch workbench for small-scale LLM architecture composition and iso-FLOP ablations."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from microlm_lab.checks.doctor import check_determinism, diagnose_config
    from microlm_lab.diagnostics.lenses import (
        probe_coda_lens,
        probe_jacobian_lens,
        probe_logit_lens,
        probe_tuned_lens,
    )
    from microlm_lab.diagnostics.monitors import MonitorSuite
    from microlm_lab.interop import MicroLMEvalAdapter, to_hf_config_dict
    from microlm_lab.models.config import LMConfig
    from microlm_lab.models.lm import ModularLM
    from microlm_lab.models.plugins import build_plugin_model, discover_plugins, validate_plugin_contract
    from microlm_lab.models.registry import build_model, get_preset, list_presets
    from microlm_lab.models.serialization import load_pretrained, save_pretrained
    from microlm_lab.protocol.compute import audit_model_cost

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LMConfig": ("microlm_lab.models.config", "LMConfig"),
    "ModularLM": ("microlm_lab.models.lm", "ModularLM"),
    "get_preset": ("microlm_lab.models.registry", "get_preset"),
    "build_model": ("microlm_lab.models.registry", "build_model"),
    "list_presets": ("microlm_lab.models.registry", "list_presets"),
    "discover_plugins": ("microlm_lab.models.plugins", "discover_plugins"),
    "build_plugin_model": ("microlm_lab.models.plugins", "build_plugin_model"),
    "validate_plugin_contract": ("microlm_lab.models.plugins", "validate_plugin_contract"),
    "save_pretrained": ("microlm_lab.models.serialization", "save_pretrained"),
    "load_pretrained": ("microlm_lab.models.serialization", "load_pretrained"),
    "MicroLMEvalAdapter": ("microlm_lab.interop", "MicroLMEvalAdapter"),
    "to_hf_config_dict": ("microlm_lab.interop", "to_hf_config_dict"),
    "audit_model_cost": ("microlm_lab.protocol.compute", "audit_model_cost"),
    "MonitorSuite": ("microlm_lab.diagnostics.monitors", "MonitorSuite"),
    "probe_logit_lens": ("microlm_lab.diagnostics.lenses", "probe_logit_lens"),
    "probe_tuned_lens": ("microlm_lab.diagnostics.lenses", "probe_tuned_lens"),
    "probe_coda_lens": ("microlm_lab.diagnostics.lenses", "probe_coda_lens"),
    "probe_jacobian_lens": ("microlm_lab.diagnostics.lenses", "probe_jacobian_lens"),
    "diagnose_config": ("microlm_lab.checks.doctor", "diagnose_config"),
    "check_determinism": ("microlm_lab.checks.doctor", "check_determinism"),
}

__all__ = [
    "__version__",
    "LMConfig",
    "MicroLMEvalAdapter",
    "ModularLM",
    "MonitorSuite",
    "audit_model_cost",
    "build_model",
    "build_plugin_model",
    "check_determinism",
    "diagnose_config",
    "discover_plugins",
    "get_preset",
    "list_presets",
    "load_pretrained",
    "probe_coda_lens",
    "probe_jacobian_lens",
    "probe_logit_lens",
    "probe_tuned_lens",
    "save_pretrained",
    "to_hf_config_dict",
    "validate_plugin_contract",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
