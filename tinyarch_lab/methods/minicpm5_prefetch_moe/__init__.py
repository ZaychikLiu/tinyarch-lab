"""MiniCPM5 text-decoder reference with supervised expert lookahead.

The predictor uses the previous layer's output, available before the target
layer's attention and routing. Its fixed-shape predictions are suitable for
prefetch experiments. The TinyArch Lab reference does not schedule weight transfers.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["MiniCPMPrefetchBlock", "block", "check", "config_overrides", "init"]


class MiniCPMPrefetchBlock(nn.Module):
    """Supervise a lightweight prefetch head with the target block's dispatch."""

    def __init__(self, block, config):
        super().__init__()
        self.inner = block
        self.aux_coef = config.option("prefetch_aux_loss_coef")
        rank = config.option("predictor_rank")
        self.prefetch_predictor = nn.Sequential(
            nn.Linear(config.d_model, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, block.ffn.num_experts),
        )
        for parameter in self.prefetch_predictor.parameters():
            parameter._tinyarch_role = "router"

    @property
    def mixer(self):
        return self.inner.mixer

    @property
    def mixer_type(self):
        return self.inner.mixer_type

    @property
    def ffn(self):
        return self.inner.ffn

    @property
    def norm1(self):
        return self.inner.norm1

    @property
    def norm2(self):
        return self.inner.norm2

    @property
    def attnres(self):
        return self.inner.attnres

    def predict_experts(self, x: Tensor) -> Tensor:
        """Return prefetch candidate indices [batch, time, top_k]."""
        return self._predict(x).topk(self.ffn.top_k, dim=-1).indices

    def _predict(self, x: Tensor) -> Tensor:
        x = x.detach()
        if self.inner.hc:
            x = x.mean(-2)
        return self.prefetch_predictor(x).float()

    def forward(self, x: Tensor, *, active_mask: Tensor | None = None, **kwargs):
        prediction = self._predict(x)
        output, aux, extras = self.inner(x, active_mask=active_mask, **kwargs)
        # MoEFFN publishes the detached dispatch used for its expert mixture.
        dispatch = self.ffn.last_dispatch[..., : self.ffn.num_experts]
        selected = dispatch.reshape_as(prediction) > 0
        per_token = F.softplus(torch.where(selected, -prediction, prediction)).mean(-1)
        if active_mask is None:
            loss = per_token.mean()
        else:
            active = active_mask.reshape_as(per_token).to(per_token.dtype)
            loss = (per_token * active).sum() / active.sum().clamp_min(1)
        return output, aux + self.aux_coef * loss, extras


def block(block, config, layer):
    return MiniCPMPrefetchBlock(block, config) if layer > 0 else block


def config_overrides(config):
    return {
        "mixer": "gqa",
        "layer_mixers": (),
        "hybrid_global_every": 0,
        "window_pattern": "L",
        "output_gate": "elementwise",
        "ffn": "moe",
        "moe_dense_prefix_layers": 1,
        "moe_expert_ffn": "swiglu",
    }


def check(config):
    rank = config.option("predictor_rank")
    if type(rank) is not int or rank < 1:
        raise ValueError("predictor_rank must be a positive integer")
    coef = config.option("prefetch_aux_loss_coef")
    if type(coef) not in (int, float) or not math.isfinite(coef) or coef <= 0:
        raise ValueError("prefetch_aux_loss_coef must be positive and finite")
    if (
        config.ffn != "moe"
        or config.moe_dense_prefix_layers != 1
        or config.moe_num_shared < 1
        or config.moe_multihead_latent_heads != 0
    ):
        raise ValueError(
            "MiniCPM5 PrefetchMoE requires one dense layer and single-router MoE layers with shared experts"
        )
