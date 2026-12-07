"""Portable audit records: deliberately exclude host identity and local paths."""

from __future__ import annotations

import getpass
import math
import re
import socket
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from tinyarch_lab.models.config import LMConfig

from .fingerprint import project_fingerprint
from .spec import Protocol


def _clean(value: Any, identities: tuple[str, ...]) -> Any:
    if isinstance(value, dict):
        forbidden = {"username", "user", "hostname", "host", "machine", "machine_name", "home", "cwd", "absolute_path"}
        return {
            str(_clean(str(k), identities)): _clean(v, identities)
            for k, v in value.items()
            if str(k).lower() not in forbidden
        }
    if isinstance(value, (list, tuple)):
        return [_clean(v, identities) for v in value]
    if isinstance(value, Path):
        return "[redacted-path]" if value.is_absolute() else str(value)
    if isinstance(value, str):
        value = re.sub(r"(?:[A-Za-z]:[\\/]|/)[^\s\"'<>]*", "[redacted-path]", value)
        for identity in identities:
            if identity:
                value = re.sub(
                    r"(?<!\w)" + re.escape(identity) + r"(?!\w)", "[redacted-identity]", value, flags=re.IGNORECASE
                )
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (int, bool)):
        return value
    # Scalar tensors/NumPy numbers are useful; never serialize arbitrary reprs.
    if hasattr(value, "numel") and value.numel() != 1:
        return None
    if hasattr(value, "item"):
        try:
            return _clean(value.item(), identities)
        except (ValueError, RuntimeError, TypeError):
            return None
    return None


def safe_host_identities() -> tuple[str, ...]:
    """Collect host user/hostname strings defensively inside UID-less sandboxes."""
    items: list[str] = []
    try:
        user = getpass.getuser()
        if user:
            items.append(user)
    except (KeyError, OSError, ImportError):
        pass
    try:
        hostname = socket.gethostname()
        if hostname:
            items.append(hostname)
            short = hostname.split(".")[0]
            if short:
                items.append(short)
    except OSError:
        pass
    return tuple(sorted(set(items), key=len, reverse=True))


def build_run_audit(
    config: LMConfig, protocol: Protocol, cost_audit: dict, metrics: dict, parity: dict | None = None
) -> dict[str, Any]:
    identities = safe_host_identities()
    record = {
        "schema": "tinyarch-lab-audit-v1",
        "schema_version": "tinyarch-lab-audit-v1",
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint,
        "protocol": asdict(protocol),
        "protocol_fingerprint": protocol.fingerprint,
        "source_fingerprints": project_fingerprint(),
        "cost_audit": cost_audit,
        "metrics": metrics,
        "parity": parity,
    }
    return cast("dict[str, Any]", _clean(record, identities))
