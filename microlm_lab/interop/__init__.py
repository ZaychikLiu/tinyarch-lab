"""Ecosystem interoperability adapters (EleutherAI lm-evaluation-harness and HF configs)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .lm_eval_adapter import MicroLMEvalAdapter, to_hf_config, to_hf_config_dict

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MicroLMEvalAdapter": ("microlm_lab.interop.lm_eval_adapter", "MicroLMEvalAdapter"),
    "to_hf_config": ("microlm_lab.interop.lm_eval_adapter", "to_hf_config"),
    "to_hf_config_dict": ("microlm_lab.interop.lm_eval_adapter", "to_hf_config_dict"),
}

__all__ = [
    "MicroLMEvalAdapter",
    "to_hf_config",
    "to_hf_config_dict",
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
