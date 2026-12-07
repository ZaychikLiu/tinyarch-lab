"""Content-dependent causal distance logits, replacing rotary encoding."""

import math

import torch
from torch import nn

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer

__all__ = ["RelativeDistanceBias", "check", "config_overrides", "init", "mixer"]


def config_overrides(config):
    return {
        "pe": "nope",
        "mixer": "inkling_rel",
        "inkling_d_rel": config.option("d_rel"),
        "inkling_rel_extent": config.option("rel_extent"),
        "inkling_scale_by_sqrt_d": False,
    }


class RelativeDistanceBias(nn.Module):
    """Exact sum_a r(i,h,a) E(a,i-j), with no additional rank scaling."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_rel = config.option("d_rel")
        self.rel_extent = config.option("rel_extent")
        self.query = nn.Linear(config.d_model, self.n_heads * self.d_rel, bias=False)
        self.table = nn.Parameter(torch.empty(self.d_rel, self.rel_extent))
        self.table._tinyarch_role = "embedding"
        nn.init.normal_(self.query.weight, std=config.option("rel_init_std"))
        nn.init.normal_(self.table, std=config.option("rel_init_std"))

    def forward(self, x, key_length=None):
        b, t, _ = x.shape
        s = t if key_length is None else key_length
        if max(t, s) > self.rel_extent:
            raise ValueError("REL table does not cover the requested context")
        r = self.query(x).reshape(b, t, self.n_heads, self.d_rel).transpose(1, 2)
        distance = (
            torch.arange(t, device=x.device)[:, None] + s - t - torch.arange(s, device=x.device)[None, :]
        ).clamp_min(0)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.einsum("bhtd,dts->bhts", r.float(), self.table.float()[:, distance])


def mixer(config, layer):
    result = StandardAttentionMixer(config, layer, "inkling_rel", "nope")
    result.inkling = RelativeDistanceBias(config)
    return result


def check(config):
    if type(config.option("d_rel")) is not int or config.option("d_rel") < 1:
        raise ValueError("d_rel must be a positive integer")
    if type(config.option("rel_extent")) is not int or config.option("rel_extent") < config.seq_len:
        raise ValueError("rel_extent must cover seq_len")
    std = config.option("rel_init_std")
    if not math.isfinite(std) or std <= 0:
        raise ValueError("rel_init_std must be finite and positive")
