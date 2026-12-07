"""Exercise TPU infra contracts and compare attention and retention against FP32 references."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.nn import functional as F

from tinyarch_lab.backends import tpu_kernels, tpu_xla
from tinyarch_lab.train import add_train_arguments


class _XlaTensorProxy:
    """Expose an XLA device for dispatch, with CPU storage for the stub kernel."""

    device = torch.device("xla")

    def __init__(self, tensor):
        self.tensor = tensor

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def __getitem__(self, key):
        return type(self)(self.tensor[key])

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is F.pad:
            tensor, *other_args = args
            return cls(func(tensor.tensor, *other_args, **(kwargs or {})))
        return NotImplemented


def _parameter_model():
    model = nn.Module()
    model.weight = nn.Parameter(torch.zeros(32, 36))
    model.tied_weight = model.weight
    model.uneven_weight = nn.Parameter(torch.zeros(33, 35, dtype=torch.bfloat16))
    model.bias = nn.Parameter(torch.zeros(36))
    return model


def test_sharding_audit_counts_unique_parameters_and_matrix_replication():
    model = _parameter_model()
    plan = tpu_xla.TPUPlan(num_devices=4, data_parallel=2, fsdp_parallel=2, global_batch_size=4)
    expected_sharded = 32 * 36 * 4
    expected_replicated = 33 * 35 * 2 + 36 * 4
    expected_total = expected_sharded + expected_replicated
    assert tpu_xla.audit_tpu_sharding_bytes(model, {"dry_run": True, "plan": plan}) == {
        "total_param_bytes": expected_total,
        "sharded_param_bytes": expected_sharded,
        "replicated_param_bytes": expected_replicated,
        "sharded_fraction": pytest.approx(expected_sharded / expected_total),
        "unsharded_matrix_names": ["uneven_weight"],
        "fsdp_verified": True,
    }

    replicated_plan = replace(plan, data_parallel=4, fsdp_parallel=1)
    report = tpu_xla.audit_tpu_sharding_bytes(model, tpu_xla.initialize_tpu(replicated_plan, dry_run=True))
    assert report["replicated_param_bytes"] == expected_total
    assert report["sharded_fraction"] == 0
    assert report["unsharded_matrix_names"] == []
    assert report["fsdp_verified"] is True

    replicated_model = nn.Module()
    replicated_model.register_parameter("weight", model.uneven_weight)
    report = tpu_xla.audit_tpu_sharding_bytes(replicated_model, {"dry_run": True, "plan": plan})
    assert report["fsdp_verified"] is False
    assert report["unsharded_matrix_names"] == ["weight"]


def test_sharding_audit_prefers_runtime_specs(monkeypatch):
    model = _parameter_model()
    named_parameters = {name: _XlaTensorProxy(param) for name, param in model.named_parameters()}
    reads = []

    def get_spec(param):
        reads.append(param)
        if param is named_parameters["uneven_weight"]:
            return "{devices=[2,1,2]0,1,2,3 last_tile_dim_replicate}"
        if param is named_parameters["bias"]:
            raise RuntimeError("sharding spec is unavailable")
        return "{replicated}"

    xla = ModuleType("torch_xla")
    xla._XLAC = SimpleNamespace(_get_xla_sharding_spec=get_spec)
    monkeypatch.setitem(sys.modules, "torch_xla", xla)
    proxy = SimpleNamespace(
        named_parameters=named_parameters.items,
        parameters=named_parameters.values,
    )
    plan = tpu_xla.TPUPlan(num_devices=4, data_parallel=2, fsdp_parallel=2, global_batch_size=4)
    report = tpu_xla.audit_tpu_sharding_bytes(proxy, {"dry_run": False, "device": torch.device("xla"), "plan": plan})
    assert reads == list(named_parameters.values())
    assert report["sharded_param_bytes"] == 33 * 35 * 2
    assert report["replicated_param_bytes"] == (32 * 36 + 36) * 4
    assert report["unsharded_matrix_names"] == ["weight"]
    assert report["fsdp_verified"] is True


@pytest.mark.parametrize(
    "chip_type,peak,hbm,ici",
    [("v6e-16", 918e12, 1600e9, 400e9), ("v5e", 197e12, 819e9, 400e9), ("v5p", 459e12, 2765e9, 900e9)],
)
def test_roofline_reports_chip_limits_and_measured_mfu(chip_type, peak, hbm, ici):
    plan = tpu_xla.TPUPlan(
        num_devices=8,
        data_parallel=2,
        fsdp_parallel=4,
        global_batch_size=16,
        seq_len=256,
        gradient_accumulation_steps=2,
    )
    config = SimpleNamespace(d_ff=1024)
    report = tpu_xla.compute_tpu_roofline_summary(config, plan, chip_type=chip_type)
    assert report["chip_type"] == chip_type.split("-")[0]
    assert report["per_chip_batch_tokens"] == 1024
    assert report["hbm_critical_batch"] == pytest.approx(peak / hbm)
    assert report["fsdp_critical_batch"] == pytest.approx(peak / (2 * ici))
    assert report["tp_ceiling"] == pytest.approx(2 * 1024 * ici / peak)
    assert report["x_opt_fsdp"] == pytest.approx(8)
    assert report["theory_matmul_sec"] is None
    assert report["achieved_mfu"] is None

    measured = tpu_xla.compute_tpu_roofline_summary(
        config,
        plan,
        chip_type=chip_type,
        step_time_sec=0.5,
        step_flops=peak * 2,
    )
    assert measured["theory_matmul_sec"] == pytest.approx(0.25)
    assert measured["achieved_mfu"] == pytest.approx(0.5)


def test_xla_metrics_reads_sample_counts_and_converts_nanoseconds(monkeypatch):
    metrics = ModuleType("torch_xla.debug.metrics")
    samples = {
        "CompileTime": (3, 7_500_000, []),
        "ExecuteTime": (15, 33_750_000, []),
        "TransferToDeviceTime": (4, 1_250_000, []),
    }
    counters = {"CachedCompile": 12}
    metrics.metric_names = lambda: list(samples)
    metrics.metric_data = samples.get
    metrics.counter_names = lambda: list(counters)
    metrics.counter_value = counters.get
    monkeypatch.setitem(sys.modules, metrics.__name__, metrics)

    assert tpu_xla.collect_xla_metrics() == {
        "available": True,
        "compile_count": 3,
        "compile_time_ms": 7.5,
        "execute_count": 15,
        "execute_time_ms": 33.75,
        "cached_compile_count": 12,
        "transfer_to_device_ms": 1.25,
    }
    monkeypatch.setitem(sys.modules, metrics.__name__, None)
    assert tpu_xla.collect_xla_metrics() == {
        "available": False,
        "compile_count": 0,
        "compile_time_ms": 0.0,
        "execute_count": 0,
        "execute_time_ms": 0.0,
        "cached_compile_count": 0,
        "transfer_to_device_ms": 0.0,
    }


def test_profiler_closes_trace_on_error_and_writes_report(monkeypatch, tmp_path):
    profiler = ModuleType("torch_xla.debug.profiler")
    metrics = ModuleType("torch_xla.debug.metrics")
    calls = []
    profiler.start_server = lambda port: calls.append(("server", port))
    profiler.start_trace = lambda path: calls.append(("start", path))
    profiler.stop_trace = lambda: calls.append(("stop",))
    metrics.metrics_report = lambda: "sample metrics\n"
    monkeypatch.setitem(sys.modules, profiler.__name__, profiler)
    monkeypatch.setitem(sys.modules, metrics.__name__, metrics)
    profile_dir = tmp_path / "trace" / "run"

    with pytest.raises(RuntimeError, match="training failed"):
        with tpu_xla.tpu_profiler_context(profile_dir, port=9876):
            assert profile_dir.is_dir()
            raise RuntimeError("training failed")
    assert calls == [("server", 9876), ("start", str(profile_dir)), ("stop",)]
    assert (profile_dir / "xla_metrics_report.txt").read_text().strip() == "sample metrics"

    monkeypatch.setitem(sys.modules, profiler.__name__, None)
    monkeypatch.setitem(sys.modules, metrics.__name__, None)
    with tpu_xla.tpu_profiler_context(tmp_path / "fallback"):
        pass
    report = json.loads((tmp_path / "fallback" / "xla_metrics_report.txt").read_text())
    assert report == tpu_xla.collect_xla_metrics()
    assert report["available"] is False


class _CheckpointBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(5, 5)
        self.calls = 0

    def forward(self, x, *, gain):
        self.calls += 1
        assert torch.is_grad_enabled()
        projected = self.projection(x)
        return {"output": projected.sin() * gain, "details": (projected, "block", projected.detach())}


class _CheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_CheckpointBlock(), _CheckpointBlock()])

    def forward(self, x):
        for block in self.blocks:
            output = block(x, gain=1.5)
            assert not output["details"][2].requires_grad
            x = output["output"] + output["details"][0]
        return x, output["details"][1]


@pytest.mark.parametrize("backend", ["torch", "xla"])
def test_activation_checkpoint_recomputes_without_changing_state_dict_or_gradients(monkeypatch, backend):
    torch.manual_seed(1)
    unwrapped = _CheckpointModel()
    wrapped = copy.deepcopy(unwrapped)
    originals = [block.forward for block in wrapped.blocks]
    keys = tuple(unwrapped.state_dict())
    x = torch.randn(2, 3, 5)
    x_ref = x.clone().requires_grad_()
    x_wrapped = x.clone().requires_grad_()
    expected, expected_metadata = unwrapped(x_ref)
    expected.square().sum().backward()

    with monkeypatch.context() as patch:
        if backend == "xla":
            from torch.utils.checkpoint import checkpoint

            xla_checkpoint = ModuleType("torch_xla.utils.checkpoint")
            xla_checkpoint.checkpoint = lambda fn, *args: checkpoint(fn, *args, use_reentrant=True)
            patch.setitem(sys.modules, xla_checkpoint.__name__, xla_checkpoint)
            patch.setattr(wrapped, "parameters", lambda: iter([_XlaTensorProxy(wrapped.blocks[0].projection.weight)]))
        status = tpu_xla.apply_tpu_activation_checkpointing(wrapped)
    assert status == {"enabled": True, "wrapped_blocks": 2, "backend": backend}
    assert tpu_xla.apply_tpu_activation_checkpointing(wrapped)["wrapped_blocks"] == 0
    assert tuple(wrapped.state_dict()) == keys
    wrapped.load_state_dict(unwrapped.state_dict(), strict=True)
    actual, metadata = wrapped(x_wrapped)
    assert metadata == expected_metadata == "block"
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    torch.testing.assert_close(x_wrapped.grad, x_ref.grad, rtol=0, atol=0)
    for expected_param, actual_param in zip(unwrapped.parameters(), wrapped.parameters(), strict=True):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=0, atol=0)
    assert [block.calls for block in unwrapped.blocks] == [1, 1]
    assert [block.calls for block in wrapped.blocks] == [2, 2]

    assert tpu_xla.unwrap_tpu_activation_checkpointing(wrapped) == 2
    assert tpu_xla.unwrap_tpu_activation_checkpointing(wrapped) == 0
    assert [block.forward for block in wrapped.blocks] == originals
    assert tuple(wrapped.state_dict()) == keys


@pytest.mark.parametrize(
    "length,causal,expected_kernel_length", [(256, True, 256), (129, True, 256), (129, False, None)]
)
def test_flash_dispatch_pads_causal_sequences_only(monkeypatch, length, causal, expected_kernel_length):
    name = "torch_xla.experimental.custom_kernel"
    custom_kernel = ModuleType(name)
    calls = []

    def flash(q, k, v, *, causal, sm_scale):
        q, k, v = (getattr(t, "tensor", t) for t in (q, k, v))
        calls.append((q.shape[-2], k.shape[-2], v.shape[-2], causal))
        for tensor in (q, k, v):
            assert torch.count_nonzero(tensor[..., length:, :]) == 0
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)

    custom_kernel.flash_attention = flash
    monkeypatch.setitem(sys.modules, name, custom_kernel)
    monkeypatch.setattr(
        tpu_kernels, "_has_module", lambda module: module in {"torch_xla", name, "jax.experimental.pallas"}
    )
    reference = tpu_kernels._reference_splash_attention
    monkeypatch.setattr(
        tpu_kernels,
        "_reference_splash_attention",
        lambda *tensors, **kw: reference(*(t.tensor for t in tensors), **kw),
    )

    generator = torch.Generator().manual_seed(9)
    q, k, v = (torch.randn(1, 2, length, 128, generator=generator) for _ in range(3))
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    actual = tpu_kernels.tpu_splash_attention(*map(_XlaTensorProxy, (q, k, v)), causal=causal)
    expected_calls = [] if expected_kernel_length is None else [(expected_kernel_length,) * 3 + (causal,)]
    assert calls == expected_calls
    assert actual.shape == q.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-6)
    assert tpu_kernels.tpu_kernel_dispatch_status() == {
        "has_torch_xla": True,
        "has_pallas": True,
        "has_custom_kernel": True,
        "has_flash_attention": True,
        "has_splash_attention": False,
        "attention_backend": "flash_attention",
    }


def test_splash_reference_handles_grouped_heads_sliding_window_and_mask():
    q = torch.zeros(1, 4, 5, 8)
    k = torch.zeros(1, 2, 5, 8)
    v = torch.tensor([[[[1.0], [3.0], [5.0], [7.0], [9.0]], [[2.0], [4.0], [6.0], [8.0], [10.0]]]])
    mask = torch.tensor([True, False, True, True, True])
    actual = tpu_kernels.tpu_splash_attention(q, k, v, causal=True, window_size=2, mask=mask)
    expected = torch.tensor([[[[1.0], [1.0], [5.0], [6.0], [8.0]], [[2.0], [2.0], [6.0], [7.0], [9.0]]]])
    torch.testing.assert_close(actual, expected.repeat_interleave(2, dim=1), rtol=0, atol=0)


def test_splash_attention_falls_back_without_extensions(monkeypatch):
    monkeypatch.setattr(tpu_kernels, "_has_module", lambda name: False)
    assert tpu_kernels.tpu_kernel_dispatch_status() == {
        "has_torch_xla": False,
        "has_pallas": False,
        "has_custom_kernel": False,
        "has_flash_attention": False,
        "has_splash_attention": False,
        "attention_backend": "reference",
    }
    with FakeTensorMode():
        q = torch.empty(2, 4, 129, 16)
        k = torch.empty(2, 2, 129, 16)
        v = torch.empty(2, 2, 129, 8)
        actual = tpu_kernels.tpu_splash_attention(q, k, v, window_size=32)
    assert isinstance(actual, FakeTensor)
    assert actual.shape == (2, 4, 129, 8)


def _sequential_retention(q, k, v, decay, beta):
    state = q.new_zeros(q.shape[:2] + (q.shape[-1], v.shape[-1]))
    output = []
    for index in range(q.shape[-2]):
        key = k[..., index, :, None]
        value = v[..., index, None, :]
        state = decay[..., index, None, None] * state
        if beta is None:
            state = state + key * value
        else:
            error = value - key.transpose(-1, -2) @ state
            state = state + beta[..., index, None, None] * key * error
        output.append((q[..., index, None, :] @ state).squeeze(-2))
    return torch.stack(output, dim=-2)


@pytest.mark.parametrize("delta", [False, True], ids=["linear", "delta"])
@pytest.mark.parametrize("length", [128, 131])
def test_chunkwise_scan_matches_sequential_fp32(length, delta):
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(2, 3, length, 8, generator=generator)
    k = F.normalize(torch.randn(q.shape, generator=generator), dim=-1)
    v = torch.randn(2, 3, length, 5, generator=generator)
    decay = 0.85 + 0.15 * torch.rand(q.shape[:-1], generator=generator)
    decay[0, 0, 29] = 0
    decay[0, 1, 63] = 0
    decay[1, 0, 64] = 0
    decay[1, 1, 30:] = 1
    beta = torch.rand(q.shape[:-1], generator=generator) if delta else None
    expected = _sequential_retention(q, k, v, decay, beta)
    actual = tpu_kernels.tpu_chunkwise_linear_scan(
        q,
        k,
        v,
        decay[..., None] if delta else decay,
        beta=beta[..., None] if delta else None,
        chunk_size=64,
    )
    assert actual.dtype is torch.float32
    assert actual.shape == expected.shape
    assert (actual - expected).abs().max() < 1e-4


def test_chunkwise_scan_clamps_nonfinite_and_out_of_range_decay():
    q = k = v = torch.ones(1, 1, 6, 1)
    decay = torch.tensor([[[float("nan"), 0.5, float("inf"), -0.5, -float("inf"), 1.5]]])
    expected = torch.tensor([1.0, 1.5, 2.5, 1.0, 1.0, 2.0]).reshape_as(q)
    actual = tpu_kernels.tpu_chunkwise_linear_scan(q, k, v, decay, chunk_size=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_chunkwise_delta_scan_with_collinear_keys_does_not_amplify_roundoff():
    generator = torch.Generator().manual_seed(21)
    q = k = torch.ones(2, 3, 131, 1)
    v = torch.randn(2, 3, 131, 5, generator=generator)
    decay = beta = torch.ones(q.shape[:-1])
    # With unit keys and gates, each delta update replaces the entire state.
    actual = tpu_kernels.tpu_chunkwise_linear_scan(q, k, v, decay, beta=beta)
    torch.testing.assert_close(actual, v, rtol=0, atol=1e-4)


@pytest.mark.parametrize("delta", [False, True], ids=["linear", "delta"])
def test_chunkwise_scan_accepts_fake_tensors(delta):
    with FakeTensorMode():
        q = torch.empty(2, 3, 65, 8)
        k = torch.empty_like(q)
        v = torch.empty(2, 3, 65, 5)
        decay = torch.empty(2, 3, 65, 1)
        beta = torch.empty(2, 3, 65) if delta else None
        output = tpu_kernels.tpu_chunkwise_linear_scan(q, k, v, decay, beta=beta)
    assert isinstance(output, FakeTensor)
    assert output.shape == (2, 3, 65, 5)
    assert output.dtype is torch.float32


def test_tpu_profile_cli_args(tmp_path):
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    defaults = parser.parse_args([])
    assert defaults.tpu_profile_dir is None
    assert defaults.tpu_profile_steps == ""
    assert defaults.tpu_chip_type == "v6e"
    profile_dir = tmp_path / "profile"
    args = parser.parse_args(
        [
            "--tpu-profile-dir",
            str(profile_dir),
            "--tpu-profile-steps",
            "2,4",
            "--tpu-chip-type",
            "v5p-8",
        ]
    )
    assert args.tpu_profile_dir == profile_dir
    assert args.tpu_profile_steps == "2,4"
    assert args.tpu_chip_type == "v5p-8"
