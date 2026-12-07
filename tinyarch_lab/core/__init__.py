"""Core shared utilities with zero upward dependencies on experiments or runtime."""

from __future__ import annotations

from .digest import digest
from .sanitize import _sanitize as _sanitize
from .sanitize import sanitize_for_json

__all__ = ["digest", "sanitize_for_json"]
