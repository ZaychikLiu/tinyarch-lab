"""Tests for Batch C: anti-reward-hacking kernel oracle, TPU fallback/recompile hardening, and frontier labs."""

from __future__ import annotations

import importlib
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tinyarch_lab import experiments
from tinyarch_lab.backends import dispatch, tpu_kernels, tpu_xla
from tinyarch_lab.experiments import conjectures, frontier_labs


def test_select_verified_backend_anti_reward_hacking_backward_and_aliasing():
    x_case = torch.randn(3, 4)

    class _FakeGradOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out * 9.0

    def ref_fn(x):
        return x * 2.0

    def detached_fn(x):
        return (x * 2.0).detach()

    def wrong_grad_fn(x):
        return _FakeGradOp.apply(x)

    def inplace_alias_fn(x):
        return x.mul_(2.0)

    def pure_alias_fn(x):
        return x

    # Verify backward rejects detached and wrong gradients.
    with pytest.warns(RuntimeWarning):
        chosen = dispatch.select_verified_backend(
            [detached_fn, wrong_grad_fn, ref_fn],
            ref_fn,
            [x_case],
            verify_backward=True,
        )
    assert chosen is ref_fn

    # Verify forbid_aliasing rejects mutated-input aliases.
    with pytest.warns(RuntimeWarning):
        chosen_alias = dispatch.select_verified_backend(
            [inplace_alias_fn, ref_fn],
            ref_fn,
            [x_case],
            forbid_aliasing=True,
        )
    assert chosen_alias is ref_fn

    # Pure storage alias without mutation is also rejected when forbid_aliasing=True.
    def id_ref(x):
        return x.clone()

    with pytest.warns(RuntimeWarning):
        chosen_pure = dispatch.select_verified_backend(
            [pure_alias_fn, id_ref],
            id_ref,
            [x_case],
            forbid_aliasing=True,
        )
    assert chosen_pure is id_ref


def test_select_verified_backend_non_contiguous_gold_fp32_and_state_handoff():
    # 1. Non-contiguous views catch .view() / stride assumptions.
    case_nc = torch.randn(3, 4)

    def ref_sum_scale(x):
        return x.reshape(-1).sum() * 2.0

    def bad_view_kernel(x):
        return x.view(-1).sum() * 2.0

    with pytest.warns(RuntimeWarning):
        chosen = dispatch.select_verified_backend(
            [bad_view_kernel, ref_sum_scale],
            ref_sum_scale,
            [case_nc],
            check_non_contiguous=True,
        )
    assert chosen is ref_sum_scale

    # 2. BF16 gold FP32 parity check.
    bf16_x = torch.ones(2, 8, dtype=torch.bfloat16) * 2.0

    def gold_fp32(x):
        return x.float() * 3.0 + 0.5

    def bf16_ref_approx(x):
        return (x.float() * 3.0 + 0.5).to(torch.bfloat16)

    def bf16_cheating(x):
        return (x.float() * 3.0 + 0.6).to(torch.bfloat16)

    with pytest.warns(RuntimeWarning):
        chosen_bf16 = dispatch.select_verified_backend(
            [bf16_cheating, bf16_ref_approx],
            bf16_cheating,  # Even if reference matched cheat, gold_fp32_fn catches divergence!
            [bf16_x],
            atol=0.2,
            gold_fp32_fn=gold_fp32,
        )
    assert chosen_bf16 is bf16_ref_approx

    # 3. State handoff verification across two-half split.
    q = torch.randn(2, 2, 6, 4)
    k = torch.randn(2, 2, 6, 4)
    v = torch.randn(2, 2, 6, 4)

    def ref_scan(q_in, k_in, v_in, initial_state=None):
        b, h, t, d = q_in.shape
        state = q_in.new_zeros((b, h, d, v_in.shape[-1])) if initial_state is None else initial_state.clone()
        outs = []
        for idx in range(t):
            state = 0.9 * state + k_in[:, :, idx, :, None] * v_in[:, :, idx, None, :]
            outs.append((q_in[:, :, idx, None, :] @ state).squeeze(-2))
        return torch.stack(outs, dim=-2), state

    def drop_state_scan(q_in, k_in, v_in, initial_state=None):
        # Reward hack: ignores initial_state! Passes full-sequence test, fails split handoff.
        return ref_scan(q_in, k_in, v_in, initial_state=None)

    with pytest.warns(RuntimeWarning):
        chosen_scan = dispatch.select_verified_backend(
            [drop_state_scan, ref_scan],
            ref_scan,
            [(q, k, v)],
            check_state_handoff=True,
        )
    assert chosen_scan is ref_scan


def test_verify_kernel_against_oracle_reports_anti_hack_flags():
    q = torch.randn(1, 2, 6, 4)
    k = torch.randn(1, 2, 6, 4)

    def ref(a, b):
        return a @ b.transpose(-2, -1)

    clean = dispatch.verify_kernel_against_oracle(ref, ref, [(q, k)])
    assert clean["passed"] is True
    assert clean["anti_hack_flags"] == []
    assert clean["max_abs_diff"] == 0.0
    assert clean["grad_max_abs_diff"] == 0.0
    assert all(clean["checks"].values())

    # Detached gradient + input mutation + aliasing.
    def hacky(a, b):
        out = (a @ b.transpose(-2, -1)).detach()
        a.zero_()
        return out

    hack_res = dispatch.verify_kernel_against_oracle(hacky, ref, [(q, k)])
    assert hack_res["passed"] is False
    assert "detached_gradient" in hack_res["anti_hack_flags"]
    assert "mutated_inputs" in hack_res["anti_hack_flags"]

    # One-token drift detection.
    x = torch.randn(1, 6, 4)

    def seq_ref(t):
        return torch.cumsum(t, dim=-2)

    def drifted(t):
        out = torch.cumsum(t, dim=-2)
        shifted = torch.zeros_like(out)
        shifted[:, :-1, :] = out[:, 1:, :]
        return shifted

    drift_res = dispatch.verify_kernel_against_oracle(drifted, seq_ref, [x], token_axis=-2)
    assert drift_res["passed"] is False
    assert "one_token_drift" in drift_res["anti_hack_flags"]


def test_tpu_splash_fallback_telemetry_reasons_and_thread_safety(monkeypatch):
    tpu_kernels.reset_tpu_splash_fallback_stats()
    initial = tpu_kernels.get_tpu_splash_fallback_stats()
    assert initial == {
        "cpu_or_non_xla": 0,
        "fake_tensor": 0,
        "custom_mask": 0,
        "causal_tq_lt_tk": 0,
        "kernel_unavailable": 0,
        "signature_mismatch": 0,
    }

    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)

    # Default warn_on_fallback=False must stay silent.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tpu_kernels.tpu_splash_attention(q, k, v, causal=True)
    assert caught == []
    assert tpu_kernels.get_tpu_splash_fallback_stats()["cpu_or_non_xla"] == 1

    # Opt-in warn_on_fallback=True emits RuntimeWarning.
    with pytest.warns(RuntimeWarning, match="cpu_or_non_xla"):
        tpu_kernels.tpu_splash_attention(q, k, v, causal=True, warn_on_fallback=True)
    assert tpu_kernels.get_tpu_splash_fallback_stats()["cpu_or_non_xla"] == 2

    # FakeTensor fallback.
    with FakeTensorMode():
        fq = torch.empty(1, 2, 4, 8)
        fk = torch.empty(1, 2, 4, 8)
        fv = torch.empty(1, 2, 4, 8)
        tpu_kernels.tpu_splash_attention(fq, fk, fv)
    assert tpu_kernels.get_tpu_splash_fallback_stats()["fake_tensor"] == 1

    # XLA proxy tensor for custom_mask, kernel_unavailable, causal_tq_lt_tk, signature_mismatch.
    class _MockXLADevice:
        type = "xla"

    shared_xla_dev = _MockXLADevice()

    class _ProxyTensor:
        def __init__(self, t):
            self._t = t
            self.device = shared_xla_dev

        def __getattr__(self, name):
            return getattr(self._t, name)

        def float(self):
            return self._t.float()

    monkeypatch.setattr(tpu_kernels, "is_fake_tensor", lambda *xs: False)
    monkeypatch.setattr(
        tpu_kernels, "_reference_splash_attention", lambda *a, **kw: torch.zeros_like(getattr(a[0], "_t", a[0]))
    )
    pq, pk, pv = _ProxyTensor(q), _ProxyTensor(k), _ProxyTensor(v)

    tpu_kernels.tpu_splash_attention(pq, pk, pv, mask=torch.ones(4, 4, dtype=torch.bool))
    assert tpu_kernels.get_tpu_splash_fallback_stats()["custom_mask"] == 1

    monkeypatch.setattr(tpu_kernels, "_load_custom_kernel", lambda: None)
    tpu_kernels.tpu_splash_attention(pq, pk, pv)
    assert tpu_kernels.get_tpu_splash_fallback_stats()["kernel_unavailable"] == 1

    fake_mod = ModuleType("torch_xla.experimental.custom_kernel")
    fake_mod.tpu_splash_attention = lambda q_in, k_in, v_in: torch.zeros_like(q_in)
    monkeypatch.setattr(tpu_kernels, "_load_custom_kernel", lambda: fake_mod)
    # Missing causal kwarg -> signature_mismatch.
    tpu_kernels.tpu_splash_attention(pq, pk, pv, causal=True)
    assert tpu_kernels.get_tpu_splash_fallback_stats()["signature_mismatch"] == 1

    # causal with t_q < t_k -> causal_tq_lt_tk.
    pk_long = _ProxyTensor(torch.randn(1, 2, 8, 8))
    pv_long = _ProxyTensor(torch.randn(1, 2, 8, 8))
    tpu_kernels.tpu_splash_attention(pq, pk_long, pv_long, causal=True)
    assert tpu_kernels.get_tpu_splash_fallback_stats()["causal_tq_lt_tk"] == 1

    # Thread-safety check under concurrent fallbacks.
    tpu_kernels.reset_tpu_splash_fallback_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: tpu_kernels.tpu_splash_attention(q, k, v), range(40)))
    assert tpu_kernels.get_tpu_splash_fallback_stats()["cpu_or_non_xla"] == 40


def test_xla_recompile_watcher_alerts_and_rules_schema(monkeypatch):
    snapshots = iter(
        [
            {
                "available": True,
                "compile_count": 2,
                "cached_compile_count": 0,
                "compile_time_ms": 10.0,
                "execute_count": 1,
            },
            {
                "available": True,
                "compile_count": 3,
                "cached_compile_count": 1,
                "compile_time_ms": 15.0,
                "execute_count": 2,
            },
            {
                "available": True,
                "compile_count": 3,
                "cached_compile_count": 2,
                "compile_time_ms": 15.0,
                "execute_count": 3,
            },
            {
                "available": True,
                "compile_count": 5,
                "cached_compile_count": 2,
                "compile_time_ms": 25.0,
                "execute_count": 4,
            },
            {
                "available": True,
                "compile_count": 7,
                "cached_compile_count": 2,
                "compile_time_ms": 35.0,
                "execute_count": 5,
            },
        ]
    )
    monkeypatch.setattr(tpu_xla, "collect_xla_metrics", lambda: next(snapshots))

    watcher = tpu_kernels.XLARecompileWatcher(
        warmup_steps=2,
        max_step_compiles=0,
        max_total_recompiles_after_warmup=2,
    )
    r0 = watcher.observe(0)
    r1 = watcher.observe(1)
    r2 = watcher.observe(2)
    assert r0["alerts"] == [] and r1["alerts"] == [] and r2["alerts"] == []

    r3 = watcher.observe(3)
    assert r3["compile_delta"] == 2
    assert r3["hlo_cache_miss_delta"] == 2
    assert [a["code"] for a in r3["alerts"]] == ["xla_recompilation_detected"]
    assert r3["alerts"][0]["severity"] == "warning"

    r4 = watcher.observe(4)
    assert [a["code"] for a in r4["alerts"]] == ["xla_recompilation_detected", "xla_excessive_recompilation"]
    assert r4["alerts"][1]["severity"] == "error"

    required_keys = {
        "code",
        "severity",
        "metric",
        "observed",
        "threshold",
        "first_step",
        "last_step",
        "samples",
        "scope",
        "policy",
    }
    for alert in watcher.alerts():
        assert required_keys <= set(alert.keys())
        assert alert["policy"] == "default"
    assert watcher.summary()["post_warmup_recompiles"] == 4


def test_frontier_labs_invariants_citations_and_depthbench_monitors_lab(monkeypatch):
    # Preserve len(CONJECTURE_LABS) == 45 invariant.
    assert len(conjectures.CONJECTURE_LABS) == 45

    # Verify JLens vs DepthBench citation fix.
    jlens = frontier_labs.run_jlens_causal_depth_lab(fast=True, seed=42)
    assert jlens["status"] == "verified"
    assert "Neel Nanda" in jlens["metrics"]["source"] and "2026-07-27" in jlens["metrics"]["source"]
    assert "2609.32534" in jlens["metrics"]["sources"]["depthbench"]

    # Verify export in tinyarch_lab.experiments.__all__.
    assert "run_depthbench_and_monitors_lab" in experiments.__all__

    # Test with real tinyarch_lab.diagnostics.monitors if available, else test with deterministic stub module.
    has_real_monitors = False
    try:
        monitors_mod = importlib.import_module("tinyarch_lab.diagnostics.monitors")
        has_real_monitors = all(
            hasattr(monitors_mod, name)
            for name in (
                "MonitorSuite",
                "MoEMonitor",
                "LoopMonitor",
                "DepthResidualMonitor",
                "LinearAndAttentionMonitor",
            )
        )
    except ImportError:
        monitors_mod = None

    if not has_real_monitors:
        stub = ModuleType("tinyarch_lab.diagnostics.monitors")

        class _StubMonitor:
            def __init__(self, *args, **kwargs):
                pass

        class _StubMonitorSuite:
            def __init__(self, model=None, monitors=None):
                self.model = model
                self.monitors = monitors

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def summarize(self):
                return {
                    "model_type": type(self.model).__name__,
                    "active_monitors": [
                        "MoEMonitor",
                        "LoopMonitor",
                        "DepthResidualMonitor",
                        "LinearAndAttentionMonitor",
                    ],
                }

        def _stub_run_real_depthbench(model, input_ids, **kwargs):
            return {"passed": True, "layers": len(getattr(model, "blocks", [])), "tokens": int(input_ids.numel())}

        stub.MonitorSuite = _StubMonitorSuite
        stub.MoEMonitor = _StubMonitor
        stub.LoopMonitor = _StubMonitor
        stub.DepthResidualMonitor = _StubMonitor
        stub.LinearAndAttentionMonitor = _StubMonitor
        stub.run_real_depthbench = _stub_run_real_depthbench
        monkeypatch.setitem(sys.modules, "tinyarch_lab.diagnostics.monitors", stub)
        import tinyarch_lab.diagnostics as diag_pkg

        monkeypatch.setattr(diag_pkg, "monitors", stub, raising=False)

    result = experiments.run_depthbench_and_monitors_lab(fast=True, seed=42)
    assert result["schema"] == "tinyarch-lab-frontier-lab-v1"
    assert result["status"] == "verified"
    assert result["checks"]["all_monitor_domains_exercised"] is True
    assert result["checks"]["depthbench_executed"] is True
    assert result["checks"]["depthbench_passed"] is True
    json.dumps(result, allow_nan=False)
