"""Shared low-level utilities for portable model execution."""

from __future__ import annotations

import contextlib

import torch


def safe_autocast_disabled(device_type: str):
    """Disable autocast only when supported and active on ``device_type``."""
    if device_type == "meta":
        return contextlib.nullcontext()
    try:
        if not torch.is_autocast_enabled(device_type):
            return contextlib.nullcontext()
    except TypeError:
        try:
            return torch.autocast(device_type=device_type, enabled=False)
        except RuntimeError:
            return contextlib.nullcontext()
    except RuntimeError:
        return contextlib.nullcontext()
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except RuntimeError:
        return contextlib.nullcontext()
