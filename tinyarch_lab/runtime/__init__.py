"""Runtime configuration, restartable checkpoints and durable tracking."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .checkpoint import (
        load_checkpoint,
        load_weights_for_transfer,
        resolve_checkpoint,
        save_checkpoint,
        verify_checkpoint,
    )
    from .site import DEFAULTS, configure_environment, load_site_config
    from .tracking import ExperimentTracker, MetricsLogger, atomic_json, build_resolved_run_record

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULTS": ("tinyarch_lab.runtime.site", "DEFAULTS"),
    "load_site_config": ("tinyarch_lab.runtime.site", "load_site_config"),
    "configure_environment": ("tinyarch_lab.runtime.site", "configure_environment"),
    "atomic_json": ("tinyarch_lab.runtime.tracking", "atomic_json"),
    "MetricsLogger": ("tinyarch_lab.runtime.tracking", "MetricsLogger"),
    "ExperimentTracker": ("tinyarch_lab.runtime.tracking", "ExperimentTracker"),
    "build_resolved_run_record": ("tinyarch_lab.runtime.tracking", "build_resolved_run_record"),
    "save_checkpoint": ("tinyarch_lab.runtime.checkpoint", "save_checkpoint"),
    "load_checkpoint": ("tinyarch_lab.runtime.checkpoint", "load_checkpoint"),
    "verify_checkpoint": ("tinyarch_lab.runtime.checkpoint", "verify_checkpoint"),
    "resolve_checkpoint": ("tinyarch_lab.runtime.checkpoint", "resolve_checkpoint"),
    "load_weights_for_transfer": ("tinyarch_lab.runtime.checkpoint", "load_weights_for_transfer"),
}

__all__ = [
    "DEFAULTS",
    "ExperimentTracker",
    "MetricsLogger",
    "atomic_json",
    "build_resolved_run_record",
    "configure_environment",
    "load_checkpoint",
    "load_site_config",
    "load_weights_for_transfer",
    "resolve_checkpoint",
    "save_checkpoint",
    "verify_checkpoint",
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
