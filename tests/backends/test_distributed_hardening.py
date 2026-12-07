"""Distributed hardening tests: 2-rank Gloo DDP integration, FSDP2/TPU guards, speedups, tokenizer, and CLI."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import torch
from torch import nn

from tinyarch_lab.backends.gpu_distributed import FSDP2Plan, apply_fsdp2
from tinyarch_lab.backends.speedups import AsyncBatchPrefetcher, supports_fused_adamw
from tinyarch_lab.backends.tpu_kernels import (
    pad_varlen_batch_to_xla_bucket,
    prepare_tpu_varlen_batch,
    restore_tpu_checkpoint_state,
    tpu_splash_attention,
)
from tinyarch_lab.backends.tpu_xla import build_tpu_plan, shard_model
from tinyarch_lab.cli import main as cli_main
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model
from tinyarch_lab.optim.optimizers import build_optimizer
from tinyarch_lab.runtime.checkpoint import (
    _rng_state,
    load_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
)
from tinyarch_lab.train import (
    TrainingStream,
    _CheckpointState,
    _validate_fsdp2_optimizer,
    _validation_batches,
    add_train_arguments,
    train,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_train_args(
    tmp_path: Path,
    name: str,
    *,
    vocab_size: int = 32,
    extra: tuple[str, ...] = (),
    config_overrides: dict | None = None,
) -> argparse.Namespace:
    cfg_kwargs = dict(
        vocab_size=vocab_size,
        seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        dropout=0.0,
    )
    if config_overrides:
        cfg_kwargs.update(config_overrides)
    cfg_path = tmp_path / f"{name}_model.json"
    cfg_path.write_text(json.dumps(LMConfig(**cfg_kwargs).to_dict()), encoding="utf-8")
    site_path = tmp_path / f"{name}_site.json"
    site_path.write_text(
        json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}),
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    return parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--site-config",
            str(site_path),
            "--output",
            str(tmp_path / name),
            "--backend",
            "ddp",
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--eval-every",
            "1",
            "--save-every",
            "3",
            "--warmup-steps",
            "1",
            *extra,
        ]
    )


def _ddp_worker_entry(
    rank: int,
    world_size: int,
    port: int,
    args_dict: dict,
    result_queue,
    inject_rank0_nan: bool = False,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"

    import tinyarch_lab.protocol.fingerprint as fp_mod

    fp_mod.method_source_fingerprint = lambda _cfg: "test-ddp-source"

    if inject_rank0_nan and rank == 0:
        from tinyarch_lab.models.lm import ModularLM

        orig_forward = ModularLM.forward

        def _nan_forward(self, *f_args, **f_kwargs):
            out = orig_forward(self, *f_args, **f_kwargs)
            if self.training and out.get("loss") is not None:
                out["loss"] = out["loss"] * float("nan")
            return out

        ModularLM.forward = _nan_forward

    ns = argparse.Namespace(**args_dict)
    try:
        res = train(ns)
        result_queue.put((rank, "ok", res))
    except BaseException as exc:
        result_queue.put((rank, type(exc).__name__, str(exc)))


def _run_two_rank_ddp(args: argparse.Namespace, *, inject_rank0_nan: bool = False) -> dict[int, tuple[str, object]]:
    ctx = torch.multiprocessing.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    args_dict = vars(args).copy()
    procs = [
        ctx.Process(
            target=_ddp_worker_entry,
            args=(rank, 2, port, args_dict, q, inject_rank0_nan),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=45)
        assert not p.is_alive(), f"DDP worker pid={p.pid} hung and timed out"
    results = {}
    for _ in range(2):
        rank, kind, payload = q.get(timeout=5)
        results[rank] = (kind, payload)
    return results


@pytest.mark.slow
def test_ddp_two_rank_checkpoint_resume_continuity(tmp_path):
    full_args = _make_train_args(tmp_path, "ddp-full")
    res_full = _run_two_rank_ddp(full_args)
    assert res_full[0][0] == "ok" and res_full[1][0] == "ok"
    assert res_full[0][1]["status"] == "complete" and res_full[0][1]["step"] == 3

    paused_args = _make_train_args(tmp_path, "ddp-resumed", extra=("--max-wall-hours", "0.000000001"))
    res_paused = _run_two_rank_ddp(paused_args)
    assert res_paused[0][1] == {"status": "paused", "step": 1, "exit_code": 3}
    assert res_paused[1][1] == {"status": "paused", "step": 1, "exit_code": 3}

    resumed_args = _make_train_args(tmp_path, "ddp-resumed")
    res_resumed = _run_two_rank_ddp(resumed_args)
    assert res_resumed[0][0] == "ok" and res_resumed[1][0] == "ok"
    assert res_resumed[0][1]["step"] == res_full[0][1]["step"] == 3
    assert res_resumed[0][1]["cumulative_flops"] == res_full[0][1]["cumulative_flops"] > 0

    for rank in (0, 1):
        full_state = torch.load(
            resolve_checkpoint(tmp_path / "ddp-full" / f"rank-{rank}") / "model.pt", weights_only=True
        )
        resumed_state = torch.load(
            resolve_checkpoint(tmp_path / "ddp-resumed" / f"rank-{rank}") / "model.pt", weights_only=True
        )
        assert full_state.keys() == resumed_state.keys()
        assert all(torch.equal(full_state[k], resumed_state[k]) for k in full_state)
        full_logs = [
            json.loads(line)
            for line in (tmp_path / "ddp-full" / f"rank-{rank}" / "metrics.jsonl").read_text().splitlines()
        ]
        resumed_logs = [
            json.loads(line)
            for line in (tmp_path / "ddp-resumed" / f"rank-{rank}" / "metrics.jsonl").read_text().splitlines()
        ]
        assert full_logs == resumed_logs

    # Concat mode loss reduction ensures identical train_loss/aux_loss across both ranks.
    r0_logs = [
        json.loads(line) for line in (tmp_path / "ddp-full" / "rank-0" / "metrics.jsonl").read_text().splitlines()
    ]
    r1_logs = [
        json.loads(line) for line in (tmp_path / "ddp-full" / "rank-1" / "metrics.jsonl").read_text().splitlines()
    ]
    assert r0_logs == r1_logs


@pytest.mark.slow
def test_ddp_two_rank_moe_load_balance_bias_identical(tmp_path):
    args = _make_train_args(
        tmp_path,
        "ddp-moe",
        extra=("--steps", "3", "--save-every", "3"),
        config_overrides={
            "ffn": "moe",
            "moe_balance": "aux_free",
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_expert_dim": 16,
            "moe_bias_lr": 0.1,
        },
    )
    res = _run_two_rank_ddp(args)
    assert res[0][0] == "ok" and res[1][0] == "ok"

    s0 = torch.load(resolve_checkpoint(tmp_path / "ddp-moe" / "rank-0") / "model.pt", weights_only=True)
    s1 = torch.load(resolve_checkpoint(tmp_path / "ddp-moe" / "rank-1") / "model.pt", weights_only=True)
    bias_keys = [k for k in s0 if k.endswith(".ffn.bias") or k.endswith(".ffn.step_bias")]
    assert bias_keys
    assert any(s0[k].abs().sum().item() > 0 for k in bias_keys)
    for k in bias_keys:
        assert torch.equal(s0[k], s1[k]), f"MoE load balance bias diverged on {k}"


@pytest.mark.slow
def test_ddp_two_rank_single_rank_nonfinite_sync_no_hang(tmp_path):
    args = _make_train_args(tmp_path, "ddp-nan", extra=("--steps", "2", "--grad-accum", "2"))
    res = _run_two_rank_ddp(args, inject_rank0_nan=True)
    assert res[0][0] == "FloatingPointError"
    assert res[1][0] == "FloatingPointError"
    for rank in (0, 1):
        status = json.loads((tmp_path / "ddp-nan" / f"rank-{rank}" / "run_status.json").read_text(encoding="utf-8"))
        assert status["status"] == "failed"
        assert status["error_type"] == "FloatingPointError"
        assert status["nonfinite"] is True


def test_fsdp2_optimizer_guards_and_varlen_rejection(tmp_path):
    cfg = LMConfig(vocab_size=32, seq_len=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=24)
    model = build_model(cfg)

    normuon_opt = build_optimizer(model, name="normuon_hybrid", lr=1e-3)
    with pytest.raises(NotImplementedError, match="NorMuon"):
        _validate_fsdp2_optimizer(normuon_opt)

    transport_opt = build_optimizer(model, name="transport_muon", lr=1e-3)
    with pytest.raises(NotImplementedError, match="TransportMuon"):
        _validate_fsdp2_optimizer(transport_opt)

    muon_opt = build_optimizer(model, name="muon_hybrid", lr=1e-3)
    _validate_fsdp2_optimizer(muon_opt)

    # fsdp2 + varlen must fail fast before CUDA device / NCCL setup.
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "fsdp2-varlen"),
            "--backend",
            "fsdp2",
            "--pack-mode",
            "varlen",
            "--steps",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="varlen"):
        train(args)


def test_fsdp2_meta_init_validation_and_materialization(monkeypatch):
    cfg = LMConfig(vocab_size=32, seq_len=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=24)
    with torch.device("meta"):
        meta_model = build_model(cfg)
    assert any(p.is_meta for p in meta_model.parameters())

    with pytest.raises(ValueError, match="meta_init"):
        apply_fsdp2(meta_model, FSDP2Plan(meta_init=False), dry_run=True)

    dry = apply_fsdp2(meta_model, FSDP2Plan(meta_init=True), dry_run=True)
    assert dry["meta_init"] is True
    assert dry["has_meta_tensors"] is True
    assert dry["shard_order"] == ["blocks.0", "<root>"]

    # Simulate FSDP2 meta materialization without requiring physical CUDA hardware.
    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(8, 8)])
            self.reset_called = False

        def to_empty(self, *, device, recurse=True):
            for mod in self.modules():
                for k, p in list(mod._parameters.items()):
                    if p is not None and p.is_meta:
                        mod._parameters[k] = nn.Parameter(torch.empty_like(p, device="cpu"))
            return self

        def reset_parameters(self):
            self.reset_called = True
            for mod in self.modules():
                if mod is not self and hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()

    with torch.device("meta"):
        mini = _MiniModel()

    sharded_modules: list[nn.Module] = []
    fake_fsdp = types.ModuleType("torch.distributed.fsdp")
    fake_fsdp.fully_shard = lambda mod, **kwargs: sharded_modules.append(mod)
    fake_fsdp.MixedPrecisionPolicy = lambda **kwargs: kwargs
    fake_fsdp.CPUOffloadPolicy = lambda **kwargs: kwargs
    fake_mesh = types.ModuleType("torch.distributed.device_mesh")
    fake_mesh.init_device_mesh = lambda *args, **kwargs: "mesh"
    monkeypatch.setattr("tinyarch_lab.backends.gpu_distributed.resolve_backend", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "torch.distributed.fsdp", fake_fsdp)
    monkeypatch.setitem(sys.modules, "torch.distributed.device_mesh", fake_mesh)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _rank: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    out = apply_fsdp2(mini, FSDP2Plan(world_size=1, local_rank=0, meta_init=True))
    assert out is mini
    assert sharded_modules == [mini.blocks[0], mini]
    assert mini.reset_called is True
    assert not any(p.is_meta for p in mini.parameters())
    assert torch.isfinite(mini.blocks[0].weight).all()


def test_tpu_buffer_optimizer_sharding_varlen_and_splash_signature(monkeypatch):
    cfg = LMConfig(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        ffn="moe",
        moe_balance="aux_free",
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
    )
    model = build_model(cfg)
    optimizer = build_optimizer(model, name="adamw", lr=1e-3)
    model(torch.randint(32, (2, 8)), torch.randint(32, (2, 8)))["loss"].backward()
    optimizer.step()

    marked: list[tuple[int, tuple]] = []

    class _FakeSharding:
        def mark_sharding(self, tensor, mesh, spec):
            marked.append((id(tensor), tuple(spec)))

    class _FakeXM:
        def mark_step(self):
            pass

    plan = build_tpu_plan(num_devices=2, data_parallel=1, fsdp_parallel=2, global_batch_size=2, seq_len=8)
    runtime = {
        "plan": plan,
        "device": torch.device("cpu"),
        "mesh": "fake-mesh",
        "sharding": _FakeSharding(),
        "xla_model": _FakeXM(),
        "dry_run": False,
    }
    shard_model(model, runtime)
    marked_ids = {tid for tid, _ in marked}
    for param in model.parameters():
        if param.numel() > 0:
            assert id(param) in marked_ids
    for buf in model.buffers():
        if buf.numel() > 0:
            assert id(buf) in marked_ids

    marked.clear()
    restore_tpu_checkpoint_state(model, optimizer, runtime)
    restored_ids = {tid for tid, _ in marked}
    for entry in optimizer.state.values():
        for key, val in entry.items():
            if isinstance(val, torch.Tensor) and val.is_floating_point() and not (key == "step" and val.ndim == 0):
                assert id(val) in restored_ids

    # Varlen bucket padding must NOT append orig_len..target_len as a packed segment.
    x = torch.arange(10).unsqueeze(0)
    y = torch.arange(10).unsqueeze(0)
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    px, py, pcu, orig_len = pad_varlen_batch_to_xla_bucket(x, y, cu, buckets=(16, 32))
    assert orig_len == 10 and px.shape == (1, 16) and py.shape == (1, 16)
    assert pcu.tolist() == [0, 4, 10]
    tx, ty, tcu, t_orig = prepare_tpu_varlen_batch(x, y, cu, runtime, buckets=(16, 32))
    assert t_orig == 10 and tcu.tolist() == [0, 4, 10] and tx.shape == (1, 16)

    # Splash attention dispatch must respect custom_kernel signature without unexpected kwargs.
    calls = []

    def _fake_splash_kernel(q_in, k_in, v_in, *, causal=True):
        calls.append((q_in.shape, k_in.shape, v_in.shape, causal))
        return torch.zeros(q_in.shape, dtype=q_in.dtype)

    fake_custom_kernel = types.ModuleType("torch_xla.experimental.custom_kernel")
    fake_custom_kernel.tpu_splash_attention = _fake_splash_kernel
    monkeypatch.setitem(sys.modules, "torch_xla.experimental.custom_kernel", fake_custom_kernel)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: object() if name in ("jax.experimental.pallas", "torch_xla.experimental.custom_kernel") else None,
    )

    class _FakeXLATensor(torch.Tensor):
        pass

    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    # Bypass device.type == "xla" check cleanly by patching type(q.device) property on a tiny wrapper?
    # Better: verify CPU fallback works for window_size and signature inspection handles splash_fn directly.
    out_cpu = tpu_splash_attention(q, k, v, causal=True, window_size=2)
    assert out_cpu.shape == q.shape and torch.isfinite(out_cpu).all()

    # Also exercise the custom_kernel dispatch branch directly by patching q.device on a custom tensor proxy.
    class _MockXLADevice:
        type = "xla"

    fake_xla_dev = _MockXLADevice()

    class _ProxyTensor:
        def __init__(self, t):
            self._t = t
            self.device = fake_xla_dev

        def __getattr__(self, name):
            return getattr(self._t, name)

        def float(self):
            return self._t.float()

    monkeypatch.setattr("tinyarch_lab.backends.tpu_kernels.is_fake_tensor", lambda *xs: False)
    pq, pk, pv = _ProxyTensor(q), _ProxyTensor(k), _ProxyTensor(v)
    out_xla = tpu_splash_attention(pq, pk, pv, causal=True)
    assert calls == [((1, 2, 4, 8), (1, 2, 4, 8), (1, 2, 4, 8), True)]
    assert out_xla.shape == q.shape

    # Kernel without causal kwarg must fall back when causal=True instead of silently running non-causal.
    calls.clear()
    fake_custom_kernel.tpu_splash_attention = lambda q_in, k_in, v_in: (
        calls.append(("nocausal",)),
        torch.zeros_like(q_in),
    )[1]
    monkeypatch.setattr(
        "tinyarch_lab.backends.tpu_kernels._reference_splash_attention",
        lambda *a, **kw: torch.ones_like(q),
    )
    out_nocausal = tpu_splash_attention(pq, pk, pv, causal=True)
    assert calls == []
    assert torch.equal(out_nocausal, torch.ones_like(q))

    # Window size unsupported by _fake_splash_kernel falls back cleanly without TypeError.
    fake_custom_kernel.tpu_splash_attention = _fake_splash_kernel
    calls.clear()
    out_win = tpu_splash_attention(pq, pk, pv, causal=True, window_size=2)
    assert calls == []
    assert torch.equal(out_win, torch.ones_like(q))


def test_checkpoint_single_device_cuda_rng_and_fsdp2_state(monkeypatch, tmp_path):
    single_rng = torch.tensor([1, 2, 3], dtype=torch.uint8)
    restored_calls: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda dev=0: single_rng.clone())
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: (_ for _ in ()).throw(AssertionError("must not call get_rng_state_all")),
    )
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda st, dev=0: restored_calls.append((st.clone(), dev)))

    rng = _rng_state()
    assert torch.equal(rng["cuda"], single_rng)

    model = nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, opt, {"step": 1}, model_hash="m", protocol_hash="p", mode="research")
    load_checkpoint(ckpt_dir, model, opt, model_hash="m", protocol_hash="p", mode="research")
    assert len(restored_calls) == 1
    assert torch.equal(restored_calls[0][0], single_rng) and restored_calls[0][1] == 0

    cp = _CheckpointState(model, fsdp=True)
    assert cp.full_state_dict is False


def test_persistent_prefetcher_overlap_and_fused_adamw_wiring(monkeypatch, tmp_path):
    class _SlowStream:
        def __init__(self):
            self.idx = 0
            self.threads: list[int] = []

        def batch(self):
            self.threads.append(threading.get_ident())
            time.sleep(0.04)
            self.idx += 1
            return torch.tensor([[self.idx]]), torch.tensor([[self.idx + 1]])

        def state_dict(self):
            return {"idx": self.idx}

        def load_state_dict(self, state):
            self.idx = state["idx"]

    stream = _SlowStream()
    pf = AsyncBatchPrefetcher(stream, depth=2, pin_memory=False)
    try:
        worker_tid = pf._worker.ident
        # While main thread sleeps in step execution, worker prepares next items into maxsize=2 queue.
        t0 = time.monotonic()
        consumed = []
        for batch in pf.iter_batches(4):
            consumed.append(int(batch[0].item()))
            time.sleep(0.05)
        elapsed = time.monotonic() - t0
        assert consumed == [1, 2, 3, 4]
        assert set(stream.threads) == {worker_tid}
        # Sequential non-overlapping would take >= 4*(0.04+0.05) = 0.36s; overlapping runs noticeably faster.
        assert elapsed < 0.30
        assert pf.state_dict() == {"idx": 4}
        # Verify worker stays persistent across calls.
        assert pf.prefetch_step(2)[0][0].item() == 5
        assert set(stream.threads) == {worker_tid}
    finally:
        pf.close()

    # fused_adamw wiring: disabled on CPU, enabled when device.type == "cuda" and params are on CUDA.
    m = nn.Linear(4, 4)
    assert supports_fused_adamw(m, device=torch.device("cpu")) is False

    class _FakeCudaParam(torch.Tensor):
        pass

    monkeypatch.setattr(
        "tinyarch_lab.backends.speedups.supports_fused_adamw",
        lambda _model, *, device=None: True,
    )
    recorded_kwargs: list[dict] = []
    orig_build_opt = build_optimizer

    def _spy_build_optimizer(model, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        kwargs.pop("fused", None)
        return orig_build_opt(model, **kwargs)

    monkeypatch.setattr("tinyarch_lab.optim.optimizers.build_optimizer", _spy_build_optimizer)
    cfg = LMConfig(
        vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=0.0
    )
    cfg_path = tmp_path / "fused_cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "fused-run"),
            "--backend",
            "cpu",
            "--speedups",
            "exact",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    train(args)
    assert recorded_kwargs and recorded_kwargs[0].get("fused") is True


def test_tokenizer_utf8_bpb_suffix_case_and_activation_ckpt(tmp_path):
    tok_path = tmp_path / "tok.json"
    # Multi-byte UTF-8 token "中" (3 UTF-8 bytes) and "ab" (2 bytes) with vocab_size=8 (!= 259).
    tok_path.write_text(
        json.dumps(
            {
                "vocab": {"<eos>": 0, "a": 1, "b": 2, "中": 3, " ": 4, "\n": 5},
                "eos_token_id": 0,
                "special_tokens": ["<eos>"],
            }
        ),
        encoding="utf-8",
    )
    data_dir = tmp_path / "shards"
    for split, filename, content in (
        ("train", "TRAIN.TXT", "a b 中 a b\n"),
        ("dev", "DEV.TXT", "a中b\n"),
        ("heldout_val", "HELD.TXT", "ab\n"),
    ):
        (data_dir / split).mkdir(parents=True)
        (data_dir / split / filename).write_text(content, encoding="utf-8")

    cfg = LMConfig(
        vocab_size=8, seq_len=6, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=0.0
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "tok-run"),
            "--backend",
            "cpu",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--tokenizer",
            str(tok_path),
            "--activation-checkpointing",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    # Dev text "a中b\n" -> targets "中b\n" = 3 + 1 + 1 = 5 UTF-8 bytes (NOT 3 tokens!).
    val_batches = _validation_batches(cfg, args)
    assert len(val_batches) == 1
    assert val_batches[0]["num_bytes"] == 5

    res = train(args)
    assert res["status"] == "complete"
    metrics = json.loads((tmp_path / "tok-run" / "metrics.jsonl").read_text().splitlines()[-1])
    assert metrics["validation"]["num_bytes"] == 5

    # Verify byte adapter refuses silent % vocab_size corruption when bytes >= vocab_size.
    bad_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "bad-byte"),
            "--backend",
            "cpu",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--tokenizer",
            "byte",
            "--steps",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="vocab_size"):
        TrainingStream(cfg, bad_args).batch()


def test_cli_list_external_plugin_exit_codes_and_transfer_diag(tmp_path, monkeypatch, capsys):
    # 1. External plugin via TINYARCH_LAB_METHOD_PATHS must not raise KeyError in `tinyarch-lab list`.
    ext_dir = tmp_path / "ext_methods"
    plugin_dir = ext_dir / "ext_dummy_mixer"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "method.json").write_text(
        json.dumps(
            {
                "name": "ext_dummy_mixer",
                "family": "others",
                "title": "External Dummy",
                "options": {},
                "layer_multiple": 1,
            }
        ),
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text("pass\n", encoding="utf-8")
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(ext_dir))
    assert cli_main(["list"]) == 0
    assert "ext_dummy_mixer" in capsys.readouterr().out

    # 2. Exit codes: FloatingPointError -> 4, OSError -> 1 (not crushed to 2).
    cfg = LMConfig(vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16)
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    monkeypatch.setattr("tinyarch_lab.train.train", lambda _a: (_ for _ in ()).throw(FloatingPointError("nan")))
    assert cli_main(["train", "--config", str(cfg_path), "--output", str(tmp_path / "r1")]) == 4
    monkeypatch.setattr("tinyarch_lab.train.train", lambda _a: (_ for _ in ()).throw(OSError("transient io")))
    assert cli_main(["train", "--config", str(cfg_path), "--output", str(tmp_path / "r2")]) == 1

    # 3. `tinyarch-lab transfer-diag`: fail-closed on n < 5, fail on rank inversion, pass on monotonic n >= 5.
    small_json = tmp_path / "small.json"
    small_json.write_text(
        json.dumps([{"method": f"m{i}", "source": 1.0 + 0.1 * i, "target": 0.9 + 0.1 * i} for i in range(4)])
    )
    assert cli_main(["transfer-diag", "--input", str(small_json)]) == 1
    small_out = json.loads(capsys.readouterr().out)
    assert small_out["passed"] is False and small_out["fail_closed"] is True and small_out["n"] == 4

    inv_json = tmp_path / "inv.json"
    inv_json.write_text(
        json.dumps(
            [
                {"method": "a", "source": 1.0, "target": 1.5},
                {"method": "b", "source": 1.1, "target": 1.4},
                {"method": "c", "source": 1.2, "target": 1.3},
                {"method": "d", "source": 1.3, "target": 1.2},
                {"method": "e", "source": 1.4, "target": 1.1},
            ]
        )
    )
    assert cli_main(["transfer-diag", "--input", str(inv_json)]) == 1
    inv_out = json.loads(capsys.readouterr().out)
    assert inv_out["passed"] is False and inv_out["spearman_rho"] == pytest.approx(-1.0)

    ok_json = tmp_path / "ok.json"
    ok_json.write_text(
        json.dumps(
            [
                {"method": "a", "source": 1.0, "target": 0.90},
                {"method": "b", "source": 1.1, "target": 0.95},
                {"method": "c", "source": 1.2, "target": 1.02},
                {"method": "d", "source": 1.3, "target": 1.10},
                {"method": "e", "source": 1.4, "target": 1.18},
            ]
        )
    )
    assert cli_main(["transfer-diag", "--input", str(ok_json)]) == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["passed"] is True and ok_out["spearman_rho"] == pytest.approx(1.0)


def test_watchdog_syntax_and_multirank_nonfinite_detection(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    script = repo / "launch" / "watchdog.sh"
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # Verify _is_nonfinite_failure inspects rank-1/run_status.json (not only rank-0).
    run_dir = tmp_path / "run"
    (run_dir / "rank-0").mkdir(parents=True)
    (run_dir / "rank-1").mkdir(parents=True)
    (run_dir / "rank-0" / "run_status.json").write_text(json.dumps({"status": "running", "step": 1}), encoding="utf-8")
    (run_dir / "rank-1" / "run_status.json").write_text(
        json.dumps({"status": "failed", "step": 1, "error_type": "FloatingPointError", "nonfinite": True}),
        encoding="utf-8",
    )
    probe_cmd = (
        f"eval \"$(sed -n '/^_is_nonfinite_failure()/,/^}}/p' {str(script)!r})\"; "
        f"_is_nonfinite_failure {str(run_dir)!r} /dev/null"
    )
    probe = subprocess.run(["bash", "-c", probe_cmd], capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr


def test_activation_checkpointing_flag_and_sigusr1_preemption(tmp_path, monkeypatch):
    import signal

    cfg = LMConfig(
        vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=0.0
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    observed_flags: list[bool] = []
    from tinyarch_lab.models.registry import build_model as real_build_model

    def _spy_build_model(c):
        m = real_build_model(c)
        orig_set_step = m.set_step

        def _check_set_step(step):
            observed_flags.append(bool(getattr(m, "_activation_checkpointing", False)))
            if step == 1 and hasattr(signal, "SIGUSR1"):
                os.kill(os.getpid(), signal.SIGUSR1)
            return orig_set_step(step)

        m.set_step = _check_set_step
        return m

    monkeypatch.setattr("tinyarch_lab.models.registry.build_model", _spy_build_model)
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "preempt-run"),
            "--backend",
            "cpu",
            "--activation-checkpointing",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--eval-every",
            "1",
            "--save-every",
            "4",
        ]
    )
    res = train(args)
    assert observed_flags == [True]
    if hasattr(signal, "SIGUSR1"):
        assert res["status"] == "paused"
        assert res["step"] == 1
        assert res["reason"] == "preempted"
        assert res["exit_code"] == 3
        assert resolve_checkpoint(tmp_path / "preempt-run") is not None


def test_prefetcher_early_close_no_deadlock_and_locked_state():
    class _CounterStream:
        def __init__(self):
            self.idx = 0

        def batch(self):
            self.idx += 1
            return torch.tensor([[self.idx]]), torch.tensor([[self.idx + 1]])

        def state_dict(self):
            return {"idx": self.idx}

        def load_state_dict(self, st):
            self.idx = st["idx"]

    pf = AsyncBatchPrefetcher(_CounterStream(), depth=2, pin_memory=False)
    try:
        gen = pf.iter_batches(4)
        first = next(gen)
        assert int(first[0].item()) == 1
        # Simulate worker stop before draining remaining batches; generator close must not deadlock.
        pf._stop_event.set()
        gen.close()
        st = pf.state_dict()
        pf.load_state_dict(st)
    finally:
        pf.close()


def _dtensor_reset_worker(rank: int, world_size: int, port: int, q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed._composable.fsdp import fully_shard
        from torch.distributed.device_mesh import init_device_mesh

        from tinyarch_lab.backends.gpu_distributed import _reset_materialized_parameters

        torch.manual_seed(42)
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("fsdp",))
        cfg = LMConfig(
            vocab_size=16,
            seq_len=4,
            d_model=8,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=4,
            d_ff=16,
            talking_heads=True,
            canon_embed=True,
        )
        with torch.device("meta"):
            m = build_model(cfg)
        for blk in m.blocks:
            fully_shard(blk, mesh=mesh)
        fully_shard(m, mesh=mesh)
        m.to_empty(device="cpu")
        _reset_materialized_parameters(m)
        w_local = m.blocks[0].mixer.q_proj.weight.to_local().tolist()
        conv_w = m.canon_embed.weight.to_local().tolist()
        q.put((rank, "ok", w_local, conv_w))
    except BaseException as exc:
        q.put((rank, type(exc).__name__, str(exc), None))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_fsdp2_reset_materialized_parameters_dtensor_and_per_rank_seed():
    ctx = torch.multiprocessing.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_dtensor_reset_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive()
    res = {r: (status, w, cw) for r, status, w, cw in (q.get(timeout=5) for _ in range(2))}
    assert res[0][0] == "ok" and res[1][0] == "ok", res
    assert not torch.equal(torch.tensor(res[0][1]), torch.tensor(res[1][1]))
    assert torch.count_nonzero(torch.tensor(res[0][2])) == 0 and torch.count_nonzero(torch.tensor(res[1][2])) == 0


def test_fsdp2_svd_rejects_and_tpu_varlen_rejection(tmp_path):
    cfg = LMConfig(vocab_size=32, seq_len=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=24)
    model = build_model(cfg)
    for opt_name in ("dion_hybrid", "sso_hybrid", "echelon_hybrid", "polar_adamw", "contra_soft_muon"):
        opt = build_optimizer(model, name=opt_name, lr=1e-3)
        with pytest.raises(NotImplementedError):
            _validate_fsdp2_optimizer(opt)

    cfg_path = tmp_path / "cfg_tpu.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "tpu-varlen"),
            "--backend",
            "tpu_xla",
            "--pack-mode",
            "varlen",
            "--steps",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="varlen"):
        train(args)


def _fsdp2_dcp_resume_worker(rank: int, world_size: int, port: int, ckpt_root: str, q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        import torch.distributed.checkpoint as dcp
        from torch.distributed._composable.fsdp import fully_shard
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_optimizer_state_dict,
        )
        from torch.distributed.device_mesh import init_device_mesh

        from tinyarch_lab.runtime.checkpoint import save_fsdp2_rank_checkpoint
        from tinyarch_lab.train import _load_fsdp2_checkpoint, _prime_fsdp2_optimizer_state

        cfg = LMConfig(vocab_size=16, seq_len=4, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16)
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("fsdp",))

        def _make():
            m = build_model(cfg)
            for b in m.blocks:
                fully_shard(b, mesh=mesh)
            fully_shard(m, mesh=mesh)
            opt = build_optimizer(m, name="muonh", lr=1e-3)
            return m, opt

        m1, opt1 = _make()
        _prime_fsdp2_optimizer_state(opt1)
        for _p, st in opt1.state.items():
            for k, v in list(st.items()):
                if isinstance(v, torch.Tensor):
                    v.fill_(0.42)
                elif k == "step":
                    st[k] = 3
        sharded_opts = StateDictOptions(full_state_dict=False, cpu_offload=False)
        dcp_dir = Path(ckpt_root) / "checkpoints" / "step-3" / "dcp"
        dcp_dir.mkdir(parents=True, exist_ok=True)
        dcp.save(
            {
                "model": get_model_state_dict(m1, options=sharded_opts),
                "optimizer": get_optimizer_state_dict(m1, opt1, options=sharded_opts),
            },
            checkpoint_id=str(dcp_dir),
        )
        rank_ckpt = Path(ckpt_root) / f"rank-{rank}" / "checkpoints" / "step-3"
        compat = {"model_hash": cfg.fingerprint, "protocol_hash": "p", "mode": "research"}
        save_fsdp2_rank_checkpoint(
            rank_ckpt,
            {"step": 3, "cumulative_flops": 10.0, "tokens": 16},
            format_name="fsdp2_dcp",
            shared_dir=dcp_dir,
            **compat,
        )

        # Resume on a fresh model + optimizer (empty optimizer state before resume).
        m2, opt2 = _make()
        cp_opt = _CheckpointState(m2, opt2, fsdp=True)
        loaded_state = _load_fsdp2_checkpoint(
            rank_ckpt,
            m2,
            opt2,
            cp_opt,
            stream=None,
            compatibility=compat,
            rank=rank,
        )
        moms = [
            float(st["momentum_buffer"].to_local().mean().item())
            for st in opt2.state.values()
            if isinstance(st, dict) and "momentum_buffer" in st
        ]
        steps = [st["step"] for st in opt2.state.values() if isinstance(st, dict) and "step" in st]
        q.put((rank, "ok", loaded_state["step"], moms, steps))
    except BaseException as exc:
        q.put((rank, type(exc).__name__, str(exc), [], []))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_fsdp2_dcp_optimizer_resume_and_rank0_fallback(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_fsdp2_dcp_resume_worker, args=(r, 2, port, str(tmp_path), q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive()
    res = {r: (st, step, moms, steps) for r, st, step, moms, steps in (q.get(timeout=5) for _ in range(2))}
    assert res[0][0] == "ok" and res[1][0] == "ok", res
    assert res[0][1] == 3 and res[1][1] == 3
    assert res[0][2] and all(abs(v - 0.42) < 1e-4 for v in res[0][2])
    assert res[1][2] and all(abs(v - 0.42) < 1e-4 for v in res[1][2])
    assert res[0][3] and all(s == 3 for s in res[0][3])


def test_fsdp2_shared_generation_survives_crash_before_rank_commit(tmp_path, monkeypatch):
    from tinyarch_lab.runtime import checkpoint as checkpoint_io
    from tinyarch_lab.train import (
        _rewind_future_checkpoints,
        _save_fsdp2_checkpoint,
        _validate_shared_fsdp2_lineage,
    )

    monkeypatch.setattr("tinyarch_lab.train._has_dcp_io", lambda: False)
    model = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.zero_grad()
    model(torch.ones(2, 4)).square().mean().backward()
    optimizer.step()
    shared, rank_root = tmp_path / "shared", tmp_path / "rank-0"
    owner = {"model_hash": "model", "protocol_hash": "protocol", "mode": "research"}

    def save(step):
        _save_fsdp2_checkpoint(
            model,
            optimizer,
            shared_ckpt_dir=shared / "checkpoints" / f"step-{step}",
            rank_ckpt_dir=rank_root / "checkpoints" / f"step-{step}",
            ckpt_state={"step": step},
            stream=None,
            compatibility=owner,
            rank=0,
        )

    save(1)

    def _crash_before_rank_commit(*args, **kwargs):
        raise OSError("rank write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_io, "save_fsdp2_rank_checkpoint", _crash_before_rank_commit)
        with pytest.raises(OSError, match="rank write interrupted"):
            save(2)
    pending = shared / "checkpoints" / "step-2" / ".pending.json"
    assert json.loads(pending.read_text()) == {**owner, "step": 2}
    assert resolve_checkpoint(rank_root).name == "step-1"
    with pytest.raises(ValueError, match="destination lineage"):
        _validate_shared_fsdp2_lineage(shared, rank_root, {**owner, "model_hash": "other"}, 1, True)
    _validate_shared_fsdp2_lineage(shared, rank_root, owner, 1, True)
    _rewind_future_checkpoints(shared, 1, shared=True)
    assert resolve_checkpoint(rank_root).name == "step-1"
    save(2)
    assert resolve_checkpoint(rank_root).name == "step-2"


def test_checkpoint_transfer_merge_guards_and_cli_prepare_parallelism(tmp_path, monkeypatch):
    from tinyarch_lab.runtime.checkpoint import load_weights_for_transfer, save_fsdp2_rank_checkpoint

    # 1. load_weights_for_transfer & merge-checkpoints guard fsdp2_dcp and support fsdp2_rank0.
    cfg = LMConfig(vocab_size=16, seq_len=4, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16)
    m = build_model(cfg)
    dcp_shared = tmp_path / "shared_dcp"
    dcp_shared.mkdir()
    (dcp_shared / ".metadata").write_bytes(b"meta")
    dcp_rank = tmp_path / "rank0_dcp"
    save_fsdp2_rank_checkpoint(
        dcp_rank,
        {"step": 1, "tokens": 8, "config": cfg.to_dict()},
        model_hash=cfg.fingerprint,
        protocol_hash="p",
        mode="research",
        format_name="fsdp2_dcp",
        shared_dir=dcp_shared,
    )
    with pytest.raises(ValueError, match="fsdp2_dcp"):
        load_weights_for_transfer(dcp_rank)
    assert cli_main(["merge-checkpoints", "--checkpoints", str(dcp_rank), "--out", str(tmp_path / "out_dcp")]) == 2

    rank0_shared = tmp_path / "shared_rank0"
    rank0_shared.mkdir()
    from tinyarch_lab.runtime.checkpoint import _save_tensor, _signature

    _save_tensor(rank0_shared / "model.pt", m.state_dict())
    _save_tensor(rank0_shared / "optimizer.pt", {})
    rank0_ckpt = tmp_path / "rank0_full"
    save_fsdp2_rank_checkpoint(
        rank0_ckpt,
        {"step": 2, "tokens": 16, "config": cfg.to_dict()},
        model_hash=cfg.fingerprint,
        protocol_hash="p",
        mode="research",
        format_name="fsdp2_rank0",
        shared_dir=rank0_shared,
        shared_files={
            "model.pt": _signature(rank0_shared / "model.pt"),
            "optimizer.pt": _signature(rank0_shared / "optimizer.pt"),
        },
    )
    info = load_weights_for_transfer(rank0_ckpt, m)
    assert info["parent_step"] == 2
    assert (
        cli_main(["merge-checkpoints", "--checkpoints", str(rank0_ckpt), "--out", str(tmp_path / "merged_r0.pt")]) == 0
    )

    # 2. NotImplementedError exits with code 2, prepare exposes --binary-dtype/--layout/--max-tokens, parallelism passes vocab_size/top_k.
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    monkeypatch.setattr(
        "tinyarch_lab.train.train", lambda _a: (_ for _ in ()).throw(NotImplementedError("unsupported"))
    )
    assert cli_main(["train", "--config", str(cfg_path), "--output", str(tmp_path / "ni")]) == 2

    prep_out = tmp_path / "prep_u32"
    assert (
        cli_main(
            [
                "prepare",
                "--source",
                "synthetic",
                "--out-dir",
                str(prep_out),
                "--num-tokens",
                "64",
                "--vocab-size",
                "32",
                "--binary-dtype",
                "uint32",
                "--layout",
                "split",
                "--max-tokens",
                "32",
            ]
        )
        == 0
    )
    manifest = json.loads((prep_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dtype"] == "uint32" and manifest["layout"] == "split" and manifest["num_tokens"] == 32

    assert cli_main(["parallelism", "--preset", "t3_moe_relu2", "--n-gpus", "8", "--ep", "8"]) == 0


def test_pipeline_legacy_cursor_mtime_and_prepare_local_disambiguation(tmp_path):
    from tinyarch_lab.data.pipeline import ShardDataset
    from tinyarch_lab.data.prepare import prepare_dataset

    # 1. _legacy_skip_cursor preserves omit-seek behavior before first yield and ignores st_mtime_ns.
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps({"input_ids": [i]}) for i in range(5)) + "\n", encoding="utf-8")
    ds1 = ShardDataset([p])
    legacy_state = {"version": 1, "cursor": 3, **ds1._stream_identity()}
    ds2 = ShardDataset([p])
    ds2.load_state_dict(legacy_state)
    saved_before_iter = ds2.state_dict()
    assert "shard_idx" not in saved_before_iter and saved_before_iter["cursor"] == 3
    # Touch mtime; identity must remain compatible.
    os.utime(p, (p.stat().st_atime + 10, p.stat().st_mtime + 10))
    ds3 = ShardDataset([p])
    ds3.load_state_dict(saved_before_iter)
    assert list(ds3) == [[3], [4]]

    # 2. prepare_dataset local split disambiguates duplicate non-bin filenames across subdirs.
    local_in = tmp_path / "local_in"
    (local_in / "a").mkdir(parents=True)
    (local_in / "b").mkdir(parents=True)
    (local_in / "a" / "part.txt").write_text("alpha\n", encoding="utf-8")
    (local_in / "b" / "part.txt").write_text("beta\n", encoding="utf-8")
    (local_in / "c.txt").write_text("gamma\n", encoding="utf-8")
    (local_in / "d.txt").write_text("delta\n", encoding="utf-8")
    local_out = tmp_path / "local_out"
    res = prepare_dataset("local", local_out, data_dir=local_in, layout="split")
    assert len(res["splits"]["train"]) == 2
    assert len(set(res["splits"]["train"])) == 2


def test_train_transfer_provenance_step_complete_binary_dtype_and_watchdog_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda _c: "test-src")
    from tinyarch_lab.data.prepare import prepare_dataset

    # 1. Auto-read uint32 dtype from manifest.json + transfer provenance preservation + state['step']==args.steps resume.
    data_dir = tmp_path / "data_u32"
    prepare_dataset("synthetic", data_dir, num_tokens=200, vocab_size=32, binary_dtype="uint32", layout="split")
    cfg = LMConfig(
        vocab_size=32, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=0.0
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)

    stage1_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "s1"),
            "--backend",
            "cpu",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    train(stage1_args)
    s1_ckpt = resolve_checkpoint(tmp_path / "s1")

    s2_paused_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "s2"),
            "--backend",
            "cpu",
            "--init-from",
            str(s1_ckpt),
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
            "--max-wall-hours",
            "0.000000001",
        ]
    )
    assert train(s2_paused_args)["status"] == "paused"

    s2_resumed_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "s2"),
            "--backend",
            "cpu",
            "--init-from",
            str(s1_ckpt),
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    assert train(s2_resumed_args)["status"] == "complete"
    prov = json.loads((tmp_path / "s2" / "provenance.json").read_text(encoding="utf-8"))
    assert "transfer" in prov and prov["transfer"]["parent_step"] == 1

    # Resume at state['step'] == args.steps into a fresh output dir without metrics.jsonl.
    s2_ckpt = resolve_checkpoint(tmp_path / "s2")
    s2_done_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "s2_done"),
            "--backend",
            "cpu",
            "--init-from",
            str(s1_ckpt),
            "--resume",
            str(s2_ckpt),
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--eval-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    assert train(s2_done_args)["status"] == "complete"
    assert (tmp_path / "s2_done" / "bpb_final.json").is_file()

    # 2. TrainingStream rank verification.
    st0 = TrainingStream(cfg, stage1_args, rank=0, world_size=2).state_dict()
    with pytest.raises(ValueError, match="rank mismatch"):
        TrainingStream(cfg, stage1_args, rank=1, world_size=2).load_state_dict(st0)

    # 3. Watchdog preserves explicit --resume on attempt 0 and has no racy sleep 0.05.
    script = Path(__file__).resolve().parents[2] / "launch" / "watchdog.sh"
    script_text = script.read_text(encoding="utf-8")
    assert "sleep 0.05" not in script_text
    assert "has_resume=1" in script_text


def test_tpu_multihost_collective_checkpoint_telemetry_and_post_loop_eval(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda _c: "test-src")
    import tinyarch_lab.backends.tpu_kernels as tpu_kernels_mod
    import tinyarch_lab.backends.tpu_xla as tpu_xla_mod
    import tinyarch_lab.data.eval as eval_mod
    import tinyarch_lab.optim.optimizers as opt_mod
    from tinyarch_lab.data.prepare import prepare_dataset
    from tinyarch_lab.optim.telemetry import InternalHealthMonitor

    data_dir = tmp_path / "tpu_data"
    prepare_dataset("synthetic", data_dir, num_tokens=512, vocab_size=32, binary_dtype="uint16", layout="split")
    cfg = LMConfig(
        vocab_size=32, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=0.0
    )
    cfg_path = tmp_path / "cfg_tpu_mh.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    rank_holder = {"idx": 0}
    fake_tx = types.ModuleType("torch_xla")
    fake_tx.sync = lambda: None
    fake_xr = types.ModuleType("torch_xla.runtime")
    fake_xr.use_spmd = lambda: None
    fake_xr.global_runtime_device_count = lambda: 16
    fake_xr.process_count = lambda: 4
    fake_xr.process_index = lambda: rank_holder["idx"]
    fake_xm = types.SimpleNamespace(
        mark_step=lambda: None,
        set_rng_state=lambda seed, device=None: None,
        get_rng_state=lambda device=None: 9876,
    )
    monkeypatch.setitem(sys.modules, "torch_xla", fake_tx)
    monkeypatch.setitem(sys.modules, "torch_xla.runtime", fake_xr)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29517")
    monkeypatch.setenv("TINYARCH_LAB_TPU_EXPECTED_HOSTS", "4")
    group_calls, votes = [], []
    injected = {}

    def _init_host_group(backend, **kwargs):
        assert backend == "gloo"
        assert kwargs["world_size"] == 4 and kwargs["rank"] == rank_holder["idx"]
        assert kwargs["init_method"] == "tcp://127.0.0.1:29517"
        group_calls.append(kwargs["rank"])

    def _gather_host_votes(entries, local):
        idx, tag, value = local
        votes.append((idx, tag, value))
        entries[:] = [(host, tag, injected.get(tag, value) if host == 3 else value) for host in range(4)]

    monkeypatch.setattr(torch.distributed, "init_process_group", _init_host_group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _gather_host_votes)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(
        tpu_xla_mod,
        "initialize_tpu",
        lambda plan, *, dry_run=False: {
            "device": torch.device("cpu"),
            "xla_model": fake_xm,
            "xla_runtime": fake_xr,
            "plan": plan,
            "dry_run": False,
        },
    )
    monkeypatch.setattr(tpu_xla_mod, "shard_model", lambda model, runtime: model)
    monkeypatch.setattr(tpu_xla_mod, "shard_tensor", lambda tensor, runtime, *, is_batch=False: tensor)
    monkeypatch.setattr(tpu_xla_mod, "mark_step", lambda runtime: None)
    monkeypatch.setattr(tpu_xla_mod, "optimizer_step", lambda opt, runtime: opt.step())
    monkeypatch.setattr(tpu_xla_mod, "process_index", lambda runtime=None: rank_holder["idx"])
    monkeypatch.setattr(tpu_kernels_mod, "restore_tpu_checkpoint_state", lambda model, opt, runtime: None)
    orig_build_optimizer = opt_mod.build_optimizer

    def _cpu_safe_optimizer(model, **kwargs):
        opt = orig_build_optimizer(model, **kwargs)
        for pg in getattr(opt, "param_groups", ()):
            if "capturable" in pg:
                pg["capturable"] = False
        return opt

    monkeypatch.setattr(opt_mod, "build_optimizer", _cpu_safe_optimizer)

    parser = argparse.ArgumentParser()
    add_train_arguments(parser)

    # Host 0 produces real checkpoints (with xla_rng_state) via collective CPU materialization path.
    w0_out = tmp_path / "run_w0"
    w0_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(w0_out),
            "--backend",
            "tpu_xla",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--steps",
            "2",
            "--batch-size",
            "16",
            "--save-every",
            "1",
            "--eval-every",
            "1",
            "--telemetry-every",
            "1",
        ]
    )
    res_w0 = train(w0_args)
    assert res_w0["status"] == "complete"
    w0_ckpt = resolve_checkpoint(w0_out)
    assert (w0_ckpt / "complete.json").is_file()
    topology = json.loads((w0_ckpt / "trainer_state.json").read_text())["tpu_topology"]
    assert topology["controllers"] == 4 and topology["global_batch_size"] == 16
    assert json.loads((w0_out / "provenance.json").read_text())["tpu_topology"] == topology

    # Host 1 (non-primary) must still materialize state_dict + cpu() collectively, never write to disk,
    # and run telemetry NLL extraction cleanly on CPU.
    rank_holder["idx"] = 1
    opt_state_dict_calls = 0
    orig_opt_state_dict = _CheckpointState.state_dict

    def _spy_opt_state_dict(self):
        nonlocal opt_state_dict_calls
        opt_state_dict_calls += 1
        return orig_opt_state_dict(self)

    monkeypatch.setattr(_CheckpointState, "state_dict", _spy_opt_state_dict)

    tele_nll_devices = []
    orig_collect_step = InternalHealthMonitor.collect_step

    def _spy_collect_step(self, model, outputs, step, *args, **kwargs):
        if isinstance(outputs, dict) and "nll" in outputs:
            tele_nll_devices.append(outputs["nll"].device.type)
        return orig_collect_step(self, model, outputs, step, *args, **kwargs)

    monkeypatch.setattr(InternalHealthMonitor, "collect_step", _spy_collect_step)

    w1_out = tmp_path / "run_w1"
    w1_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(w1_out),
            "--backend",
            "tpu_xla",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--steps",
            "2",
            "--batch-size",
            "16",
            "--save-every",
            "1",
            "--eval-every",
            "1",
            "--telemetry-every",
            "1",
        ]
    )
    res_w1 = train(w1_args)
    assert res_w1["status"] == "complete"
    # Both checkpoint_model and checkpoint_optimizer are _CheckpointState instances (2 steps * 2 = 4).
    assert opt_state_dict_calls == 4
    assert tele_nll_devices == ["cpu", "cpu"]
    assert not any(p.is_file() for p in w1_out.rglob("*")) if w1_out.exists() else True

    # Resume at state['step'] == args.steps on non-primary TPU host must still execute collective post-loop eval.
    eval_calls = 0
    orig_eval = eval_mod.evaluate_bpb_and_cdf

    def _spy_eval(model, batches, *args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(model, batches, *args, **kwargs)

    monkeypatch.setattr(eval_mod, "evaluate_bpb_and_cdf", _spy_eval)
    w1_done_out = tmp_path / "run_w1_done"
    w1_done_args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(w1_done_out),
            "--backend",
            "tpu_xla",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--resume",
            str(w0_ckpt),
            "--steps",
            "2",
            "--batch-size",
            "16",
            "--eval-every",
            "1",
        ]
    )
    res_done = train(w1_done_args)
    assert res_done["status"] == "complete"
    assert eval_calls == 1
    assert not any(p.is_file() for p in w1_done_out.rglob("*")) if w1_done_out.exists() else True
    assert group_calls == [0, 1, 1]
    assert [(idx, tag, value) for idx, tag, value in votes if tag.startswith("step_control_")] == [
        (idx, f"step_control_{step}", 0) for idx in (0, 1) for step in (1, 2)
    ]

    from tinyarch_lab.runtime.checkpoint import _signature

    first = w0_out / "checkpoints" / "step-1"
    first_identity = (1, _signature(first / "complete.json")["sha256"])
    rank_holder["idx"] = 0
    injected["checkpoint_discovery"] = (first_identity, None)
    injected["checkpoint_history"] = [first_identity]
    assert train(w0_args)["step"] == 2
    restore_votes = [value for _, tag, value in votes if tag == "checkpoint_restore"]
    assert restore_votes[-1] == (1, None)
    assert list((w0_out / "checkpoints").glob(".rewound-step-2-*/complete.json"))
    injected.clear()
    rank_holder["idx"] = 1

    # A remote controller requests both stop reasons in one vote. Preemption wins.
    injected["step_control_1"] = 3
    assert train(w1_args) == {"status": "paused", "step": 1, "reason": "preempted", "exit_code": 3}
    # The primary's journal failure is seen before a secondary checkpoint write.
    from tinyarch_lab.runtime.tracking import MetricsLogger

    def _broken_journal(*args, **kwargs):
        raise OSError("journal unavailable")

    monkeypatch.setattr(MetricsLogger, "log", _broken_journal)
    injected.clear()
    before = len(votes)
    rank_holder["idx"] = 0
    w0_args.output = tmp_path / "write_failure"
    with pytest.raises(RuntimeError, match="journal, tracker or budget write") as failure:
        train(w0_args)
    assert str(failure.value.__cause__) == "journal unavailable"
    assert votes[-1] == (0, "step_control_1", 8)
    assert not any(tag == "checkpoint_write" for _, tag, _ in votes[before:])
    rank_holder["idx"] = 1
    injected["step_control_1"] = 8
    with pytest.raises(RuntimeError, match="journal, tracker or budget write"):
        train(w1_args)
    assert votes[-1] == (1, "step_control_1", 0)

    injected.clear()
    fake_xr.global_runtime_device_count = lambda: 8
    assert train(w1_done_args)["status"] == "complete"
    _, _, (new_topology, _, _) = next(vote for vote in reversed(votes) if vote[1] == "topology")
    assert new_topology["num_devices"] == 8 and new_topology["global_batch_size"] == 16

    monkeypatch.setenv("TINYARCH_LAB_TPU_ADMITTED_BATCH", "32")
    with pytest.raises(ValueError, match="batch size disagrees"):
        train(w1_args)
    monkeypatch.delenv("TINYARCH_LAB_TPU_ADMITTED_BATCH")
    monkeypatch.setenv("TINYARCH_LAB_TPU_EXPECTED_HOSTS", "16")
    with pytest.raises(ValueError, match="expected 16, found 4"):
        train(w1_args)


def test_skew_matrix_exp_xla_accuracy_and_orthogonality():
    from tinyarch_lab.optim.optimizers import _skew_matrix_exp_xla

    torch.manual_seed(0)
    a = torch.randn(32, 32, dtype=torch.float32)
    skew = 0.5 * (a - a.T)
    skew = skew / skew.norm().clamp_min(1.0)
    eye = torch.eye(32, dtype=torch.float32)
    for lr in (1e-4, 1e-2, 0.2, 1.0):
        q_xla = _skew_matrix_exp_xla(skew, lr)
        q_ref = torch.matrix_exp((-lr) * skew)
        assert float((q_xla - q_ref).abs().max().item()) < 1e-5
        assert float((q_xla.T @ q_xla - eye).abs().max().item()) < 1e-5


def test_training_stream_numpy_fast_path_and_resume_parity(tmp_path):
    from tinyarch_lab.data.pipeline import ShardDataset
    from tinyarch_lab.data.prepare import prepare_dataset

    data_dir = tmp_path / "np_shards"
    prepare_dataset("synthetic", data_dir, num_tokens=2048, vocab_size=64, binary_dtype="uint16", layout="split")
    cfg = LMConfig(vocab_size=64, seq_len=16, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32)

    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        ["--dataset", "shards", "--data-dir", str(data_dir), "--batch-size", "3", "--binary-dtype", "uint16"]
    )

    # Reference stream using legacy list chunking (`return_numpy=False`).
    stream_np = TrainingStream(cfg, args)
    ref_ds = ShardDataset(
        [p for p in (data_dir / "train").glob("*.bin")],
        tokenizer=stream_np.tokenizer,
        binary_dtype="uint16",
        return_numpy=False,
    )
    stream_ref = TrainingStream(cfg, args)
    stream_ref.dataset = ref_ds
    stream_ref.iterator = iter(ref_ds)

    for _ in range(4):
        x_np, y_np = stream_np.batch()
        x_ref, y_ref = stream_ref.batch()
        assert torch.equal(x_np, x_ref)
        assert torch.equal(y_np, y_ref)

    saved_np = stream_np.state_dict()
    assert saved_np["state_format"] == "tensor_v2"
    assert isinstance(saved_np["buffer_tensor"], torch.Tensor)
    assert torch.equal(saved_np["buffer_tensor"], stream_ref.state_dict()["buffer_tensor"])

    restored = TrainingStream(cfg, args)
    restored.load_state_dict(saved_np)
    for _ in range(3):
        x1, y1 = restored.batch()
        x2, y2 = stream_ref.batch()
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)


def test_tpu_auto_fsdp_xla_cache_and_log_every(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda _c: "test-src")
    import tinyarch_lab.backends.tpu_xla as tpu_xla_mod
    import tinyarch_lab.optim.optimizers as opt_mod
    from tinyarch_lab.data.prepare import prepare_dataset

    data_dir = tmp_path / "tpu_opt_data"
    prepare_dataset("synthetic", data_dir, num_tokens=512, vocab_size=32, binary_dtype="uint16", layout="split")
    # d_model=12 on 8 devices -> largest divisor of 8 dividing 12 is 4 -> data_parallel=2, fsdp_parallel=4.
    cfg = LMConfig(
        vocab_size=32, seq_len=8, d_model=12, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=6, d_ff=24, dropout=0.0
    )
    cfg_path = tmp_path / "cfg_tpu_fsdp.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    cache_calls = []
    seen_plans = []
    fake_tx = types.ModuleType("torch_xla")
    fake_tx.sync = lambda: None
    fake_xr = types.ModuleType("torch_xla.runtime")
    fake_xr.use_spmd = lambda: None
    fake_xr.global_runtime_device_count = lambda: 8
    fake_xr.process_index = lambda: 0
    fake_xr.initialize_cache = lambda path, readonly=False: cache_calls.append((path, readonly))
    fake_xm = types.SimpleNamespace(
        mark_step=lambda: None,
        set_rng_state=lambda seed, device=None: None,
        get_rng_state=lambda device=None: 4321,
    )
    monkeypatch.setitem(sys.modules, "torch_xla", fake_tx)
    monkeypatch.setitem(sys.modules, "torch_xla.runtime", fake_xr)

    def _fake_init(plan, *, dry_run=False):
        seen_plans.append(plan)
        return {
            "device": torch.device("cpu"),
            "xla_model": fake_xm,
            "xla_runtime": fake_xr,
            "plan": plan,
            "dry_run": False,
        }

    monkeypatch.setattr(tpu_xla_mod, "initialize_tpu", _fake_init)
    monkeypatch.setattr(tpu_xla_mod, "shard_model", lambda model, runtime: model)
    monkeypatch.setattr(tpu_xla_mod, "shard_tensor", lambda tensor, runtime, *, is_batch=False: tensor)
    monkeypatch.setattr(tpu_xla_mod, "mark_step", lambda runtime: None)
    monkeypatch.setattr(tpu_xla_mod, "optimizer_step", lambda opt, runtime: opt.step())
    monkeypatch.setattr(tpu_xla_mod, "process_index", lambda runtime=None: 0)
    orig_build_optimizer = opt_mod.build_optimizer

    def _cpu_safe_optimizer(model, **kwargs):
        opt = orig_build_optimizer(model, **kwargs)
        for pg in getattr(opt, "param_groups", ()):
            if "capturable" in pg:
                pg["capturable"] = False
        return opt

    monkeypatch.setattr(opt_mod, "build_optimizer", _cpu_safe_optimizer)

    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    cache_dir = tmp_path / "xla_cache"
    out_dir = tmp_path / "run_log_every"
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--backend",
            "tpu_xla",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--steps",
            "5",
            "--batch-size",
            "8",
            "--save-every",
            "5",
            "--eval-every",
            "5",
            "--log-every",
            "3",
            "--telemetry-every",
            "3",
            "--xla-cache-dir",
            str(cache_dir),
        ]
    )
    res = train(args)
    assert res["status"] == "complete"
    assert cache_calls == [(str(cache_dir), False)]
    assert len(seen_plans) == 1
    assert seen_plans[0].data_parallel == 2 and seen_plans[0].fsdp_parallel == 4

    logged_steps = [
        json.loads(line)["step"]
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert logged_steps == [3, 5]
    from tinyarch_lab.audit_run import audit_run

    report = audit_run(out_dir)
    assert report["passed"], report
    journal_path = out_dir / "metrics.jsonl"
    events = [json.loads(line) for line in journal_path.read_text().splitlines()]
    assert [[row["step"] for row in event["accounting"]] for event in events] == [[1, 2, 3], [4, 5]]
    events[0]["accounting"][1]["tokens"] += 1
    journal_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert not audit_run(out_dir)["checks"]["steps"]


def test_bf16_value_embed_and_diff_attn_v2_gqa_parity():
    from tinyarch_lab.models import registry
    from tinyarch_lab.models.mixers.modifiers import DiffAttnV2

    torch.manual_seed(0)
    # Verify DiffAttnV2 reshape parity against strided 0::2 / 1::2 slicing
    diff = DiffAttnV2(head_dim=16, mode="published", d_model=64, n_heads=2)
    q = torch.randn(2, 4, 12, 16)
    k = torch.randn(2, 2, 12, 16)
    x = torch.randn(2, 12, 64)
    mask = torch.tril(torch.ones(12, 12, dtype=torch.bool))
    w_new = diff.weights(q, k, mask, x=x)
    q_pairs_ref_1, q_pairs_ref_2 = q.float()[..., 0::2, :, :], q.float()[..., 1::2, :, :]
    q_pairs_new = q.float().reshape(*q.shape[:-3], k.shape[-3], 2, q.shape[-2], q.shape[-1])
    assert torch.equal(q_pairs_new[..., 0, :, :], q_pairs_ref_1)
    assert torch.equal(q_pairs_new[..., 1, :, :], q_pairs_ref_2)
    assert torch.isfinite(w_new).all()

    for preset_name in ("dense_full", "dense_sssl", "diff_attn_v2_gqa"):
        cfg = registry.get_preset(
            preset_name,
            vocab_size=64,
            seq_len=16,
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ff=128,
        )
        model = registry.build_model(cfg)
        ids = torch.randint(0, 64, (2, 16))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            loss = model(ids, ids)["loss"]
        loss.backward()
        assert torch.isfinite(loss)


def test_tpu_grad_accum_mark_step_and_parity_cap(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyarch_lab.protocol.fingerprint.method_source_fingerprint", lambda _c: "test-src")
    import tinyarch_lab.backends.tpu_xla as tpu_xla_mod
    import tinyarch_lab.optim.optimizers as opt_mod
    import tinyarch_lab.optim.parity as parity_mod
    from tinyarch_lab.data.prepare import prepare_dataset

    orig_build_optimizer = opt_mod.build_optimizer

    def _cpu_safe_optimizer(model, **kwargs):
        opt = orig_build_optimizer(model, **kwargs)
        for pg in getattr(opt, "param_groups", ()):
            if "capturable" in pg:
                pg["capturable"] = False
        return opt

    monkeypatch.setattr(opt_mod, "build_optimizer", _cpu_safe_optimizer)

    data_dir = tmp_path / "ga_shards"
    prepare_dataset("synthetic", data_dir, num_tokens=2048, vocab_size=32, binary_dtype="uint16", layout="split")
    cfg = LMConfig(
        mixer="gdn",
        vocab_size=32,
        seq_len=512,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        chunk_size=32,
        dropout=0.0,
    )
    cfg_path = tmp_path / "cfg_gdn_tpu.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    mark_calls = 0
    parity_lengths = []
    orig_parity = parity_mod.check_chunk_vs_recurrent_parity

    def _spy_parity(model, ids, *args, **kwargs):
        parity_lengths.append(int(ids.shape[1]))
        return orig_parity(model, ids, *args, **kwargs)

    monkeypatch.setattr(parity_mod, "check_chunk_vs_recurrent_parity", _spy_parity)

    fake_tx = types.ModuleType("torch_xla")
    fake_tx.sync = lambda: None
    fake_xr = types.ModuleType("torch_xla.runtime")
    fake_xr.use_spmd = lambda: None
    fake_xr.global_runtime_device_count = lambda: 1
    fake_xr.process_index = lambda: 0

    def _count_mark():
        nonlocal mark_calls
        mark_calls += 1

    fake_xm = types.SimpleNamespace(
        mark_step=_count_mark,
        set_rng_state=lambda seed, device=None: None,
        get_rng_state=lambda device=None: 1,
    )
    monkeypatch.setitem(sys.modules, "torch_xla", fake_tx)
    monkeypatch.setitem(sys.modules, "torch_xla.runtime", fake_xr)
    monkeypatch.setattr(
        tpu_xla_mod,
        "initialize_tpu",
        lambda plan, *, dry_run=False: {
            "device": torch.device("cpu"),
            "xla_model": fake_xm,
            "xla_runtime": fake_xr,
            "plan": plan,
            "dry_run": False,
        },
    )
    monkeypatch.setattr(tpu_xla_mod, "shard_model", lambda model, runtime: model)
    monkeypatch.setattr(tpu_xla_mod, "shard_tensor", lambda tensor, runtime, *, is_batch=False: tensor)
    monkeypatch.setattr(tpu_xla_mod, "mark_step", lambda runtime: _count_mark())
    monkeypatch.setattr(tpu_xla_mod, "optimizer_step", lambda opt, runtime: (opt.step(), _count_mark()))
    monkeypatch.setattr(tpu_xla_mod, "process_index", lambda runtime=None: 0)

    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(tmp_path / "run_ga"),
            "--backend",
            "tpu_xla",
            "--dataset",
            "shards",
            "--data-dir",
            str(data_dir),
            "--optimizer",
            "adamw",
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "3",
            "--save-every",
            "2",
            "--eval-every",
            "2",
        ]
    )
    res = train(args)
    assert res["status"] == "complete"
    # TPU parity preflight must cap seq_len=512 at min(512, max(2*32, 64)) == 64.
    assert parity_lengths == [64]
    # Initial shard + 2 steps * (2 mid-accum marks + 1 optimizer_step mark) + checkpoint = >= 7 marks.
    assert mark_calls >= 7


def test_xla_checkpoint_per_layer_binding_and_hybrid_gradients(monkeypatch):
    import sys
    import types

    import torch

    from tinyarch_lab.models import ModularLM, registry

    class _FakeXlaCheckpointFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fn, *args):
            ctx.fn = fn
            detached = [a.detach().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a for a in args]
            ctx.inputs = detached
            with torch.no_grad():
                outputs = fn(*detached)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            return outputs

        @staticmethod
        def backward(ctx, *grads):
            detached_inputs = [
                a.detach().requires_grad_(True) if isinstance(a, torch.Tensor) else a for a in ctx.inputs
            ]
            with torch.enable_grad():
                recomputed = ctx.fn(*detached_inputs)
            if not isinstance(recomputed, tuple):
                recomputed = (recomputed,)
            outputs_with_grad = []
            args_with_grad = []
            for o, g in zip(recomputed, grads):
                if isinstance(o, torch.Tensor) and o.requires_grad:
                    outputs_with_grad.append(o)
                    args_with_grad.append(g)
            torch.autograd.backward(outputs_with_grad, args_with_grad)
            return (None, *(a.grad if isinstance(a, torch.Tensor) else None for a in detached_inputs))

    fake_ckpt_mod = types.ModuleType("torch_xla.utils.checkpoint")
    fake_ckpt_mod.checkpoint = lambda fn, *args: _FakeXlaCheckpointFn.apply(fn, *args)
    monkeypatch.setitem(sys.modules, "torch_xla", types.ModuleType("torch_xla"))
    monkeypatch.setitem(sys.modules, "torch_xla.utils", types.ModuleType("torch_xla.utils"))
    monkeypatch.setitem(sys.modules, "torch_xla.utils.checkpoint", fake_ckpt_mod)

    # Verify _checkpoint_block_xla binds each layer's run_block independently and matches uncheckpointed grads.
    for preset in ("dense_gqa", "hybrid_kda_mla_3_1"):
        torch.manual_seed(17)
        cfg = registry.get_preset(
            preset,
            n_layers=4,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ff=64,
            vocab_size=64,
            seq_len=32,
            kv_lora_rank=8,
            q_lora_rank=16,
            rope_head_dim=4,
            dropout=0.0,
        )
        ref = ModularLM(cfg)
        ckpt_model = ModularLM(cfg)
        ckpt_model.load_state_dict(ref.state_dict())

        ids = torch.randint(0, 64, (2, 32))
        ref_loss = ref(ids, targets=ids)["loss"]
        ref_loss.backward()

        # Route ModularLM._stack's XLA branch directly via _checkpoint_block_xla on CPU.
        orig_ckpt_fn = ckpt_model._checkpoint_block_xla
        ckpt_calls = []

        class _FakeXlaBlock(torch.nn.Module):
            def __init__(self, inner, _ckpt_calls=ckpt_calls, _orig_ckpt_fn=orig_ckpt_fn):
                super().__init__()
                self.inner = inner
                self._ckpt_calls = _ckpt_calls
                self._orig_ckpt_fn = _orig_ckpt_fn

            def __getattr__(self, name):
                if name == "inner":
                    return super().__getattr__(name)
                return getattr(self.inner, name)

            def forward(self, inp, **kwargs):
                def _run(t):
                    return self.inner(t, **kwargs)

                self._ckpt_calls.append(id(self.inner))
                return self._orig_ckpt_fn(fake_ckpt_mod.checkpoint, _run, inp)

        ckpt_model.blocks = torch.nn.ModuleList([_FakeXlaBlock(b) for b in ckpt_model.blocks])
        ckpt_loss = ckpt_model(ids, targets=ids)["loss"]
        ckpt_loss.backward()

        assert len(ckpt_calls) == len(ckpt_model.blocks)
        for idx, (rb, cb) in enumerate(zip(ref.blocks, ckpt_model.blocks)):
            for (pname, rp), (_, cp) in zip(rb.named_parameters(), cb.inner.named_parameters()):
                assert rp.grad is not None and cp.grad is not None, f"{preset} L{idx}.{pname} missing grad"
                assert rp.grad.abs().max().item() > 0.0, f"{preset} L{idx}.{pname} zero grad"
                assert torch.allclose(rp.grad, cp.grad, atol=1e-5, rtol=1e-4), (
                    f"{preset} L{idx}.{pname} max diff {(rp.grad - cp.grad).abs().max().item()}"
                )


def test_xla_checkpoint_yoco_shared_kv_explicit_boundaries(monkeypatch):
    import sys
    import types

    import torch

    from tinyarch_lab.models import ModularLM, registry

    class _FakeXlaCheckpointFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fn, *args):
            ctx.fn = fn
            detached = [
                a.detach().requires_grad_(a.is_floating_point() and a.requires_grad)
                if isinstance(a, torch.Tensor)
                else a
                for a in args
            ]
            ctx.inputs = detached
            with torch.no_grad():
                outputs = fn(*detached)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            return outputs

        @staticmethod
        def backward(ctx, *grads):
            detached_inputs = [
                a.detach().requires_grad_(True) if isinstance(a, torch.Tensor) and a.is_floating_point() else a
                for a in ctx.inputs
            ]
            with torch.enable_grad():
                recomputed = ctx.fn(*detached_inputs)
            if not isinstance(recomputed, tuple):
                recomputed = (recomputed,)
            outputs_with_grad = []
            args_with_grad = []
            for o, g in zip(recomputed, grads):
                if isinstance(o, torch.Tensor) and o.requires_grad and g is not None:
                    outputs_with_grad.append(o)
                    args_with_grad.append(g)
            torch.autograd.backward(outputs_with_grad, args_with_grad)
            return (None, *(a.grad if isinstance(a, torch.Tensor) else None for a in detached_inputs))

    fake_ckpt_mod = types.ModuleType("torch_xla.utils.checkpoint")
    fake_ckpt_mod.checkpoint = lambda fn, *args: _FakeXlaCheckpointFn.apply(fn, *args)
    monkeypatch.setitem(sys.modules, "torch_xla", types.ModuleType("torch_xla"))
    monkeypatch.setitem(sys.modules, "torch_xla.utils", types.ModuleType("torch_xla.utils"))
    monkeypatch.setitem(sys.modules, "torch_xla.utils.checkpoint", fake_ckpt_mod)

    torch.manual_seed(31)
    cfg = registry.get_preset(
        "yoco",
        n_layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff=64,
        vocab_size=64,
        seq_len=32,
        window_size=8,
        dropout=0.0,
    )
    ref = ModularLM(cfg)
    ckpt_model = ModularLM(cfg)
    ckpt_model.load_state_dict(ref.state_dict())

    ids = torch.randint(0, 64, (2, 32))
    ref(ids, targets=ids)["loss"].backward()

    # Route ModularLM._stack's block calls through _checkpoint_block_xla with explicit tensor boundaries.
    boundary_arg_counts = []
    orig_ckpt_fn = ModularLM._checkpoint_block_xla

    def _counting_ckpt(fn, *args):
        boundary_arg_counts.append(len(args))
        return fake_ckpt_mod.checkpoint(fn, *args)

    class _FakeYocoXlaBlock(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __getattr__(self, name):
            if name == "inner":
                return super().__getattr__(name)
            return getattr(self.inner, name)

        def forward(self, inp, **kwargs):
            def _run(inp_a, cache_a, v0_a, vaug_a, emb_a, br_a, dsa_a, mir_a, src_a, esrc_a, act_a):
                return self.inner(
                    inp_a,
                    token_ids=kwargs.get("token_ids"),
                    shared_kv=cache_a,
                    v0=v0_a,
                    v_aug=vaug_a,
                    exec_mode=kwargs.get("exec_mode"),
                    step=kwargs.get("step", 0),
                    embedded=emb_a,
                    bridge=br_a,
                    shared_indexer_logits=dsa_a,
                    mirror_h=mir_a,
                    sources=src_a,
                    extra_sources=esrc_a,
                    residual_scale=kwargs.get("residual_scale", 1.0),
                    active_mask=act_a,
                    loop_repeats=kwargs.get("loop_repeats", 1),
                )

            tensor_inputs = (
                inp,
                kwargs.get("shared_kv"),
                kwargs.get("v0"),
                kwargs.get("v_aug"),
                kwargs.get("embedded"),
                kwargs.get("bridge"),
                kwargs.get("shared_indexer_logits"),
                kwargs.get("mirror_h"),
                kwargs.get("sources"),
                kwargs.get("extra_sources"),
                kwargs.get("active_mask"),
            )
            return orig_ckpt_fn(_counting_ckpt, _run, tensor_inputs)

    ckpt_model.blocks = torch.nn.ModuleList([_FakeYocoXlaBlock(b) for b in ckpt_model.blocks])
    ckpt_model(ids, targets=ids)["loss"].backward()

    # Decoder layers (2, 3) receive additional explicit boundary tensors for shared_kv (k, v) and bridge.
    assert len(boundary_arg_counts) == 4
    assert boundary_arg_counts[:2] == [3, 3]
    assert boundary_arg_counts[2:] == [6, 6]
    for idx, (rb, cb) in enumerate(zip(ref.blocks, ckpt_model.blocks)):
        has_nonzero_grad = False
        for (pname, rp), (_, cp) in zip(rb.named_parameters(), cb.inner.named_parameters()):
            assert (rp.grad is None) == (cp.grad is None), f"yoco L{idx}.{pname} grad presence mismatch"
            if rp.grad is None:
                continue
            if rp.grad.abs().max().item() > 0.0:
                has_nonzero_grad = True
            assert torch.allclose(rp.grad, cp.grad, atol=1e-5, rtol=1e-4), (
                f"yoco L{idx}.{pname} max diff {(rp.grad - cp.grad).abs().max().item()}"
            )
        assert has_nonzero_grad, f"yoco L{idx} had no nonzero gradients"
