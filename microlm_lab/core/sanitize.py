"""Portable JSON sanitization helpers without dependencies on experiments/."""

from __future__ import annotations

import getpass
import math
import re
import socket
import sys
from pathlib import Path
from typing import Any

from .digest import digest

_REDACTED_KEYS = frozenset(
    {
        "path",
        "local_path",
        "absolute_path",
        "hostname",
        "username",
        "host",
        "machine",
        "machine_name",
        "home",
        "cwd",
        "user",
    }
)
_WIN_PATH_RE = re.compile(r"(?<!\w)[A-Za-z]:[\\/][^\s\"<>]+")
_POSIX_PATH_RE = re.compile(r"(?:^|(?<=[\s\"'=]))/(?:Users|home|var|tmp|opt|private|etc|root|Volumes)(?:/[^\s\"<>]*)+")


def sanitize_for_json(value: Any, identities: tuple[str, ...] | None = None) -> Any:
    """Remove local paths and host identity while retaining ordinary web URLs."""
    if identities is None:
        try:
            user = getpass.getuser()
        except (KeyError, OSError, ImportError):
            user = ""
        try:
            hostname = socket.gethostname()
        except OSError:
            hostname = ""
        identities = tuple(
            sorted(
                {x for x in (user, hostname, hostname.split(".")[0] if hostname else "") if x},
                key=len,
                reverse=True,
            )
        )
    if isinstance(value, dict):
        clean = {
            sanitize_for_json(str(k), identities): sanitize_for_json(v, identities)
            for k, v in value.items()
            if str(k).lower() not in _REDACTED_KEYS
        }
        if "record_fingerprint" in value:
            if (
                clean != value
                or digest({k: v for k, v in value.items() if k != "record_fingerprint"}) != value["record_fingerprint"]
            ):
                raise ValueError("Invalid or non-portable sealed record in observatory export")
        return clean
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item, identities) for item in value]
    if isinstance(value, Path):
        return "[redacted-path]"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        return sanitize_for_json(value.detach().cpu().tolist(), identities)
    if isinstance(value, str):
        for identity in identities:
            if identity:
                value = re.sub(
                    r"(?<!\w)" + re.escape(identity) + r"(?!\w)",
                    "[redacted-identity]",
                    value,
                    flags=re.IGNORECASE,
                )
        value = _WIN_PATH_RE.sub("[redacted-path]", value)
        return _POSIX_PATH_RE.sub("[redacted-path]", value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite value in observatory data")
    return value


_sanitize = sanitize_for_json

__all__ = ["sanitize_for_json"]
