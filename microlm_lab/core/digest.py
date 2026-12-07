"""Pure stdlib deterministic SHA-256 JSON digest helper."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def digest(payload: Any) -> str:
    """Return the canonical SHA-256 hex digest of a JSON-serializable payload."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["digest"]
