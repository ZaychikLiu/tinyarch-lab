"""Minimal external PEP 621 method plugin compatible with ``validate_plugin_contract``."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class _ScaledResidualBlock(nn.Module):
    """Wraps a core ModularBlock with a learnable causal residual gain."""

    def __init__(self, inner: nn.Module, gain: float) -> None:
        super().__init__()
        self.inner = inner
        self.gain = nn.Parameter(torch.tensor(float(gain)))

    @property
    def mixer(self) -> nn.Module:
        return self.inner.mixer

    @mixer.setter
    def mixer(self, value: nn.Module) -> None:
        self.inner.mixer = value

    @property
    def ffn(self) -> nn.Module:
        return self.inner.ffn

    @ffn.setter
    def ffn(self, value: nn.Module) -> None:
        self.inner.ffn = value

    @property
    def norm1(self) -> nn.Module:
        return self.inner.norm1

    @property
    def norm2(self) -> nn.Module:
        return self.inner.norm2

    @property
    def mixer_keywords(self) -> frozenset[str]:
        return getattr(self.inner, "mixer_keywords", frozenset())

    @mixer_keywords.setter
    def mixer_keywords(self, value: frozenset[str]) -> None:
        self.inner.mixer_keywords = value

    @property
    def mixer_var_kwargs(self) -> bool:
        return bool(getattr(self.inner, "mixer_var_kwargs", False))

    @mixer_var_kwargs.setter
    def mixer_var_kwargs(self, value: bool) -> None:
        self.inner.mixer_var_kwargs = value

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x: Tensor, *args, **kwargs):
        out, aux, extras = self.inner(x, *args, **kwargs)
        scaled = x + self.gain * (out - x)
        return scaled, aux, extras


def block(existing_block: nn.Module, view, _layer_idx: int) -> nn.Module:
    return _ScaledResidualBlock(existing_block, float(view.option("residual_gain")))
