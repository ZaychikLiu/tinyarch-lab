"""Tests for depth_attention Triton speedup, CPU/TPU fallback, and speedups wiring."""

from __future__ import annotations

import pytest
import torch

from tinyarch_lab.backends.depth_attention_triton import (
    _depth_attention_reference,
    can_use_fast_depth_attention,
    fast_depth_attention,
    triton_depth_attention_available,
)
from tinyarch_lab.backends.speedups import (
    apply_speedups,
    parse_speedup_mode,
    verify_speedups_parity,
)
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.macro.residual import AttnResAggregator
from tinyarch_lab.models.registry import build_model


def test_parse_speedup_mode_includes_depth_attention_fast():
    assert parse_speedup_mode("none")["depth_attention_fast"] is False
    assert parse_speedup_mode("exact")["depth_attention_fast"] is False
    assert parse_speedup_mode("fast")["depth_attention_fast"] is True


def test_can_use_fast_depth_attention_guards():
    assert isinstance(triton_depth_attention_available(), bool)
    v_cpu = torch.randn(2, 4, 3, 16, dtype=torch.bfloat16)
    q_cpu = torch.randn(16, dtype=torch.bfloat16)
    b_cpu = torch.zeros((), dtype=torch.bfloat16)
    assert can_use_fast_depth_attention(v_cpu, q_cpu, b_cpu) is False

    # Even if mocked/checked for alignment constraints on CPU, always False on CPU.
    v_odd = torch.randn(2, 4, 3, 14, dtype=torch.bfloat16)
    q_odd = torch.randn(14, dtype=torch.bfloat16)
    assert can_use_fast_depth_attention(v_odd, q_odd, b_cpu) is False


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fast_depth_attention_cpu_fallback_matches_reference_and_aggregator(dtype):
    torch.manual_seed(7)
    b, t, s, d = 2, 5, 4, 16
    values_ref = torch.randn(b, t, s, d, dtype=dtype, requires_grad=True)
    values_fast = values_ref.detach().clone().requires_grad_(True)

    agg = AttnResAggregator(d_model=d, max_sources=8, depth_heads=1)
    with torch.no_grad():
        agg.query.normal_(std=0.2)
        agg.previous_bias.fill_(0.5)

    sources = [values_ref[:, :, i] for i in range(s)]
    out_agg = agg(sources)

    out_ref = _depth_attention_reference(values_ref, agg.query, agg.previous_bias, eps=agg.eps)
    out_fast = fast_depth_attention(values_fast, agg.query, agg.previous_bias, eps=agg.eps)
    assert torch.equal(out_agg, out_ref)
    assert torch.equal(out_ref, out_fast)

    agg._use_fast_depth_attention = True
    out_agg_fast = agg([values_fast[:, :, i] for i in range(s)])
    assert torch.equal(out_agg_fast, out_ref)

    g = torch.randn_like(out_ref)
    g_v_ref, g_q_ref, g_b_ref = torch.autograd.grad(out_ref, (values_ref, agg.query, agg.previous_bias), g)
    g_v_fast, g_q_fast, g_b_fast = torch.autograd.grad(out_fast, (values_fast, agg.query, agg.previous_bias), g)
    assert torch.equal(g_v_ref, g_v_fast)
    assert torch.equal(g_q_ref, g_q_fast)
    assert torch.equal(g_b_ref, g_b_fast)


def test_apply_speedups_toggles_attnres_and_preserves_fingerprint():
    cfg = LMConfig(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        residual="attnres",
    )
    fp_before = cfg.fingerprint
    model = build_model(cfg)
    aggs = [m for m in model.modules() if isinstance(m, AttnResAggregator)]
    assert len(aggs) > 0
    assert all(not m._use_fast_depth_attention for m in aggs)

    model_none, rep_none = apply_speedups(model, "none", device=torch.device("cpu"))
    assert rep_none["depth_attention_fast"] is False
    assert rep_none["depth_attention_fast_modules"] == 0
    assert all(not m._use_fast_depth_attention for m in aggs)

    model_exact, rep_exact = apply_speedups(model_none, "exact", device=torch.device("cpu"))
    assert rep_exact["depth_attention_fast"] is False
    assert rep_exact["depth_attention_fast_modules"] == 0
    assert all(not m._use_fast_depth_attention for m in aggs)
    assert model_exact.config.fingerprint == fp_before

    model_fast, rep_fast = apply_speedups(model_exact, "fast", device=torch.device("cpu"))
    assert rep_fast["depth_attention_fast"] is True
    assert rep_fast["depth_attention_fast_modules"] == len(aggs)
    assert rep_fast["depth_attention_triton_available"] == triton_depth_attention_available()
    assert all(m._use_fast_depth_attention for m in aggs)
    assert model_fast.config.fingerprint == fp_before

    parity = verify_speedups_parity("attnres", mode="fast", steps=2, d_model=32, n_layers=2, seq_len=8)
    assert parity["passed"] is True


@pytest.mark.gpu
@pytest.mark.skipif(not triton_depth_attention_available(), reason="Triton CUDA BF16 not available")
def test_triton_depth_attention_cuda_bf16_parity():
    torch.manual_seed(19)
    values = torch.randn(2, 8, 5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(0.3, device="cuda", dtype=torch.float32, requires_grad=True)
    assert can_use_fast_depth_attention(values, query, bias)

    out_fast = fast_depth_attention(values, query, bias)
    v_ref = values.detach().clone().requires_grad_(True)
    q_ref = query.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    out_ref = _depth_attention_reference(v_ref, q_ref, b_ref)

    torch.testing.assert_close(out_fast, out_ref, rtol=1e-2, atol=1e-2)
    g = torch.randn_like(out_fast)
    gv_f, gq_f, gb_f = torch.autograd.grad(out_fast, (values, query, bias), g)
    gv_r, gq_r, gb_r = torch.autograd.grad(out_ref, (v_ref, q_ref, b_ref), g)
    torch.testing.assert_close(gv_f, gv_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gq_f, gq_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gb_f, gb_r, rtol=2e-2, atol=2e-2)
