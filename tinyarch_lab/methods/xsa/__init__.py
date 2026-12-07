"""Remove the per-head output component along the current token's value."""

import torch
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer, _expand_heads

__all__ = ["ExclusiveSelfAttention", "config_overrides", "exclusive_projection", "init", "mixer"]

config_overrides = {"use_xsa": True}


def exclusive_projection(y, v):
    """XSA Algorithm 1; half-precision projection arithmetic is FP32."""
    dtype = y.dtype
    with torch.autocast(device_type=y.device.type, enabled=False):
        if dtype in (torch.float16, torch.bfloat16):
            y, v = y.float(), v.float()
        direction = F.normalize(v, dim=-1, eps=1e-12)
        return (y - (y * direction).sum(-1, keepdim=True) * direction).to(dtype)


class ExclusiveSelfAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        # Apply the exact normalized-value projection once, after attention.
        super().__init__(config.with_updates(use_xsa=False), layer, "gqa", config.pe)

    def _attend(self, x, q, k, v, r=None):
        out = super()._attend(x, q, k, v, r=r)
        value = _expand_heads(v, self.n_heads)[..., -q.shape[-2] :, :]
        return exclusive_projection(out, value)


def mixer(config, layer):
    return ExclusiveSelfAttention(config, layer)
