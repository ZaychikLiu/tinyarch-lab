"""Focused unit tests for v0.2.0 features: scaled AttnRes, loop_untied_attn, and Splash head_dim=64."""

from __future__ import annotations

import math

import torch

from tinyarch_lab.backends.tpu_kernels import tpu_splash_attention
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.macro.residual import AttnResAggregator
from tinyarch_lab.models.registry import build_model, get_preset


def test_v020_config_default_omitted_fingerprint_invariance():
    base = get_preset("dense_gqa", d_model=32, n_layers=4)
    fp_base = base.fingerprint
    d = base.to_dict()
    for omitted_key in ("attnres_scale_sqrt_d", "loop_untie_norm1", "loop_untie_norm2", "loop_untie_target"):
        assert omitted_key not in d
    rebuilt = LMConfig.from_dict(d)
    assert rebuilt.fingerprint == fp_base
    scaled = LMConfig.from_dict({**d, "attnres_scale_sqrt_d": True})
    assert scaled.fingerprint != fp_base
    assert scaled.to_dict()["attnres_scale_sqrt_d"] is True


def test_scaled_attnres_exact_sqrt_d_behavior():
    torch.manual_seed(0)
    d_model = 16
    for heads, factor in ((1, math.sqrt(16)), (4, math.sqrt(4))):
        agg_unscaled = AttnResAggregator(d_model, max_sources=8, depth_heads=heads, scale_sqrt_d=False)
        agg_scaled = AttnResAggregator(d_model, max_sources=8, depth_heads=heads, scale_sqrt_d=True)
        with torch.no_grad():
            q = torch.randn_like(agg_unscaled.query)
            b = torch.randn_like(agg_unscaled.previous_bias)
            agg_unscaled.query.copy_(q * factor)
            agg_unscaled.previous_bias.copy_(b)
            agg_scaled.query.copy_(q * factor * factor)
            agg_scaled.previous_bias.copy_(b)
        sources = [torch.randn(2, 4, d_model) for _ in range(4)]
        out_unscaled = agg_unscaled(sources)
        out_scaled = agg_scaled(sources)
        assert torch.allclose(out_unscaled, out_scaled, atol=1e-5, rtol=1e-5)


def test_loop_untied_attn_targets_and_norm1():
    x = torch.randint(0, 64, (2, 8))
    counts: dict[str, int] = {}
    for target, untie_n1 in (("none", False), ("attn", True), ("ffn_down", True)):
        cfg = LMConfig.from_dict(
            {
                "name": "loop_untied_attn",
                "plugin": "loop_untied_attn",
                "vocab_size": 64,
                "seq_len": 16,
                "d_model": 32,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 8,
                "d_ff": 64,
                "n_layers": 4,
                "loop_mode": "prc",
                "loop_repeats": 3,
                "loop_prelude_layers": 1,
                "loop_coda_layers": 1,
                "loop_untie_target": target,
                "loop_untie_norm1": untie_n1,
                "loop_untie_norm2": False,
                "backend": "reference_cpu",
            }
        )
        m = build_model(cfg)
        out = m(x)
        assert out["logits"].shape == (2, 8, 64)
        counts[f"{target}_{untie_n1}"] = sum(p.numel() for p in m.parameters())
    assert counts["attn_True"] > counts["none_False"]
    assert counts["ffn_down_True"] > counts["none_False"]


def test_tpu_splash_attention_head_dim64_cpu_reference():
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 4, 16, 64)
    v = torch.randn(2, 4, 16, 64)
    out = tpu_splash_attention(q, k, v, causal=True)
    assert out.shape == (2, 4, 16, 64)


def test_scaled_battn_model_config_builds():
    cfg = get_preset("block_attnres", d_model=32, n_layers=4)
    scaled_cfg = LMConfig.from_dict({**cfg.to_dict(), "attnres_scale_sqrt_d": True})
    model = build_model(scaled_cfg)
    assert model(torch.randint(0, cfg.vocab_size, (2, 8)))["logits"].shape == (2, 8, cfg.vocab_size)
