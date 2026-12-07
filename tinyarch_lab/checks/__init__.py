"""Portable public-release and deterministic regression checks."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .changes import classify_paths
from .public import check_public_repo

if TYPE_CHECKING:
    from .golden import check_golden, golden_snapshot

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "golden_snapshot": (".golden", "golden_snapshot"),
    "check_golden": (".golden", "check_golden"),
}

__all__ = ["check_public_repo", "classify_paths", "golden_snapshot", "check_golden"]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
