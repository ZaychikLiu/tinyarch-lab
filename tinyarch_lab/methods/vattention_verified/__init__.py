"""vAttention reference with exact heavy weights and stratified tail sampling.

A deterministic uniform pilot estimates the numerator and denominator
statistics used for a joint relative-error budget (vAttention §4). This
dense-tensor reference certifies each sampled row against the exact causal
output before dropout. The exact fallback protects small outputs when the
pilot fails to observe cancellation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models._utils import safe_autocast_disabled
from tinyarch_lab.models.mixers.attention import (
    StandardAttentionMixer,
    _apply_softcap,
    _expand_heads,
    _is_fake,
    build_alibi_bias,
)
from tinyarch_lab.models.mixers.modifiers import apply_xsa

config_overrides = {"mixer": "gqa", "layer_mixers": ()}


def check(config):
    heavy_k = config.option("heavy_k")
    eps, delta = config.option("eps"), config.option("delta")
    seed = config.option("sample_seed")
    if type(heavy_k) is not int or heavy_k < 1:
        raise ValueError("heavy_k must be a positive integer")
    if type(eps) not in (int, float) or not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    if type(delta) not in (int, float) or not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("sample_seed must be an integer in [0, 2**63)")
    if (
        config.use_diff_attn_v2
        or config.use_softdelta
        or config.paired_heads
        or config.talking_heads
        or config.learnable_sink
        or config.dynamic_sink
        or getattr(config, "use_flashbias", False)
        or config.kv_quant_mode != "none"
        or config.continuous_softmax
        or config.attn_beta_max_scale != 1
    ):
        raise ValueError("vAttention requires standard scaled dot-product attention scores")


class VAttentionVerified(StandardAttentionMixer):
    def __init__(self, config, layer):
        super().__init__(config, layer, "gqa", config.pe)
        self.heavy_k = config.option("heavy_k")
        self.eps = config.option("eps")
        self.delta = config.option("delta")
        self.sample_seed = config.option("sample_seed")

    def tail_budget(
        self, ranked: Tensor, order: Tensor, values: Tensor, tail_count: Tensor, pilot_draws: Tensor
    ) -> Tensor:
        """Estimate the joint relative L2 budget from a uniform causal-tail pilot."""
        # The paper uses a 2.5% pilot. Two draws allow a variance estimate on short rows.
        pilot_size = min(pilot_draws.numel(), max(2, (pilot_draws.numel() + 39) // 40))
        pilot_count = torch.minimum(tail_count, ((tail_count + 39) // 40).clamp_min(2))
        offsets = (tail_count * pilot_draws[:pilot_size]).long()
        offsets = torch.minimum(offsets, (tail_count - 1).clamp_min(0))
        heavy = torch.arange(self.heavy_k, device=ranked.device).expand_as(ranked[..., : self.heavy_k])
        sample = torch.cat((heavy, offsets + self.heavy_k), dim=-1)
        sample_weights = ranked.gather(-1, sample).unsqueeze(-1)
        key_indices = order.gather(-1, sample).unsqueeze(-1).expand(*sample.shape, values.size(-1))
        sample_values = values.unsqueeze(-3).expand(*ranked.shape, values.size(-1)).gather(-2, key_indices)
        terms = torch.cat((sample_weights * sample_values, sample_weights), dim=-1)
        exact = terms[..., : self.heavy_k, :].sum(-2)
        residual = terms[..., self.heavy_k :, :]
        valid = torch.arange(pilot_size, device=ranked.device) < pilot_count
        mean = (residual * valid.unsqueeze(-1)).sum(-2) / pilot_count.clamp_min(1)
        variance = ((residual - mean.unsqueeze(-2)).square() * valid.unsqueeze(-1)).sum(-2)
        variance = variance / (pilot_count - 1).clamp_min(1)
        sums = exact + tail_count * mean

        # Split delta between numerator and denominator. The Gaussian tail
        # bound gives a conservative critical value without an inverse CDF.
        variance = torch.stack((variance[..., :-1].sum(-1), variance[..., -1]), dim=-1)
        scales = torch.stack((sums[..., :-1].norm(dim=-1), sums[..., -1]), dim=-1)
        tolerance = (self.eps / (2 + self.eps)) * scales
        relative_spread = tail_count * variance.sqrt() / tolerance.clamp_min(torch.finfo(ranked.dtype).tiny)
        critical_squared = 2 * (math.log(4) - math.log(self.delta))
        required = (critical_squared * relative_spread.square()).amax(-1, keepdim=True).ceil().clamp_min(1)
        return torch.minimum(torch.maximum(required, pilot_count), tail_count).long()

    def estimate_sums(
        self,
        scores: Tensor,
        values: Tensor,
        causal: Tensor,
        *,
        quantiles: Tensor | None = None,
        dropout_p: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return max-shifted numerator, denominator and sampled tail count per causal row.

        Scores are [B,H,T,S] and values are [B,H,S,D]. Optional [S] quantiles
        in [0, 1) select a point in each final stratum for exact test enumeration.
        """
        keys = scores.shape[-1]
        if quantiles is not None and quantiles.shape != (keys,):
            raise ValueError("quantiles must have shape [key_length]")
        masked = scores.float().masked_fill(~causal, -torch.inf)
        weights = (masked - masked.detach().amax(-1, keepdim=True)).exp()
        tail_count = (causal.sum(-1, keepdim=True) - self.heavy_k).clamp_min(0).expand_as(weights[..., :1])
        if self.heavy_k >= keys:
            weighted = weights
            samples = tail_count
        else:
            order = masked.detach().argsort(dim=-1, descending=True, stable=True)
            ranked = weights.gather(-1, order)
            heavy, tail = ranked[..., : self.heavy_k], ranked[..., self.heavy_k :]
            if _is_fake(scores):
                draws = torch.full((keys, 2), 0.5, dtype=torch.float32, device=scores.device)
            else:
                # Two independent streams with stable prefixes leave the training RNG alone.
                seed = (self.sample_seed + self.layer_idx) % (2**63)
                generator = torch.Generator(device="cpu").manual_seed(seed)
                draws = torch.rand((keys, 2), dtype=torch.float32, generator=generator, device="cpu").to(scores.device)
            pilot_draws, sample_draws = draws.unbind(-1)
            if quantiles is not None:
                sample_draws = quantiles.to(device=scores.device, dtype=torch.float32)
            n_tail = keys - self.heavy_k
            samples = self.tail_budget(
                ranked.detach(), order, values.detach().float(), tail_count, pilot_draws[:n_tail]
            )
            strata = torch.arange(n_tail, device=scores.device)
            divisor = samples.clamp_min(1)
            start = strata * tail_count // divisor
            end = (strata + 1) * tail_count // divisor
            sizes = (end - start) * (strata < samples)
            offsets = (sizes * sample_draws[:n_tail]).floor().long()
            offsets = torch.minimum(offsets, (sizes - 1).clamp_min(0))
            indices = (start + offsets).clamp(0, n_tail - 1)
            sampled = tail.gather(-1, indices) * sizes
            weighted_tail = torch.zeros_like(tail).scatter_add(-1, indices, sampled)
            weighted = torch.zeros_like(weights).scatter(-1, order, torch.cat((heavy, weighted_tail), -1))

            # Pilot statistics can miss a near-zero dense output. Certify the
            # realized relative L2 error per row, then fall back on failed rows.
            with torch.no_grad():
                dense = (weights @ values.float()) / weights.sum(-1, keepdim=True)
                estimate = (weighted @ values.float()) / weighted.sum(-1, keepdim=True)
                # A common scale prevents the L2 norms from squaring tiny rows to zero.
                scale = torch.maximum(dense.abs().amax(-1, keepdim=True), estimate.abs().amax(-1, keepdim=True))
                scale = torch.where(scale > 0, scale, 1.0)
                dense, estimate = dense / scale, estimate / scale
                verified = (estimate - dense).norm(dim=-1, keepdim=True) <= self.eps * dense.norm(
                    dim=-1,
                    keepdim=True,
                )
            weighted = torch.where(verified, weighted, weights)
            samples = torch.where(verified, samples, tail_count)
        numerator = F.dropout(weighted, dropout_p, self.training) @ values.float()
        return numerator, weighted.sum(-1, keepdim=True), samples

    def _attend(self, x, q, k, v, r=None):
        queries, keys = q.shape[-2], k.shape[-2]
        if queries > keys:
            raise ValueError("Query length cannot exceed key/value length")
        with safe_autocast_disabled(x.device.type):
            k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, keys, x.device, torch.float32)[..., -queries:, :]
            scores = _apply_softcap(scores, self.config)
            causal = torch.arange(keys, device=x.device) <= torch.arange(keys - queries, keys, device=x.device)[:, None]
            numerator, denominator, _ = self.estimate_sums(scores, v, causal, dropout_p=self.config.dropout)
            out = numerator / denominator
            if self.config.use_xsa:
                out = apply_xsa(out, v[..., -queries:, :].float())
        return out.to(x.dtype)


def mixer(config, layer):
    return VAttentionVerified(config, layer)


HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
