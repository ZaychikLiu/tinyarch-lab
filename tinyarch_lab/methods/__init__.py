"""Opt-in method packages discovered from declarative method.json manifests."""

from __future__ import annotations

from typing import Any

__all__ = ["freeze_unused_shell"]


def freeze_unused_shell(model: Any) -> None:
    """Exclude shell gates whose optional paths are absent from this method."""
    for name, parameter in model.named_parameters():
        if name.endswith("value_mix_logit") and model.config.residual != "value_residual":
            parameter.requires_grad_(False)
        if model.config.residual == "msar" and name.endswith("previous_bias"):
            parameter.requires_grad_(False)
