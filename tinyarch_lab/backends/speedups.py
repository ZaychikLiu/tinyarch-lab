"""Opt-in verified execution speedups for shared training shells and data prefetching."""

from __future__ import annotations

import copy
import functools
import inspect
import math
import os
import queue
import threading
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

SPEEDUP_MODES = ("none", "exact", "fast")


def parse_speedup_mode(mode: str, *, formal: bool = False) -> dict[str, Any]:
    """Validate and expand a training ``--speedups`` policy without silent fallback."""
    if not isinstance(mode, str) or mode not in SPEEDUP_MODES:
        raise ValueError(f"Unknown --speedups mode {mode!r}; expected one of {SPEEDUP_MODES}")
    if formal and mode == "fast":
        raise ValueError("Formal runs accept only --speedups none or exact; fast is research-only")
    enabled = mode != "none"
    return {
        "mode": mode,
        "formal_allowed": mode != "fast",
        "prefetch_data": enabled,
        "pin_memory": enabled,
        "fused_adamw": enabled,
        "tf32_matmul": mode == "fast",
        "torch_compile": mode == "fast",
        "depth_attention_fast": mode == "fast",
    }


def _pin_batch(batch: tuple[Any, ...]) -> tuple[Any, ...]:
    pinned: list[Any] = []
    for item in batch:
        if isinstance(item, torch.Tensor) and item.device.type == "cpu":
            try:
                pinned.append(item.pin_memory())
                continue
            except RuntimeError:
                pass
        pinned.append(item)
    return tuple(pinned)


def supports_fused_adamw(model: nn.Module, *, device: torch.device | None = None) -> bool:
    """Return True when PyTorch fused AdamW kernels can execute on ``model``'s device/parameters."""
    if "fused" not in inspect.signature(torch.optim.AdamW).parameters:
        return False
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return False
    dev_type = device.type if device is not None else params[0].device.type
    if dev_type != "cuda":
        return False
    return all(p.is_floating_point() and p.device.type == "cuda" for p in params)


_DONE_SENTINEL = -2
_ERR_SENTINEL = -1
_NO_CURSOR = object()


class AsyncBatchPrefetcher:
    """Persistent bounded background batch prefetcher preserving stream state cursors.

    Uses a persistent daemon worker thread and bounded ``queue.Queue(maxsize=depth)``
    so batch preparation overlaps directly with microbatch/step execution while
    keeping the underlying stream cursor aligned at every step boundary.
    """

    def __init__(
        self,
        stream: Any,
        *,
        depth: int = 2,
        pin_memory: bool = False,
        device: torch.device | int | str | None = None,
    ):
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        self.stream = stream
        self.depth = depth
        self._cuda_device: int | None = None
        if device is not None:
            dev = torch.device(device)
            self.pin_memory = bool(pin_memory and dev.type == "cuda" and torch.cuda.is_available())
            if self.pin_memory:
                self._cuda_device = 0 if dev.index is None else int(dev.index)
        else:
            # Never initialize a spurious cuda:0 context when CUDA has not yet been bound.
            self.pin_memory = bool(pin_memory and torch.cuda.is_available() and torch.cuda.is_initialized())
            if self.pin_memory:
                self._cuda_device = int(torch.cuda.current_device())
        self._req_queue: queue.Queue[int | None] = queue.Queue()
        self._out_queue: queue.Queue[tuple[int, Any]] = queue.Queue(maxsize=self.depth)
        self._cancel_event = threading.Event()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._cursor_lock = threading.Lock()
        self._checkpointable = callable(getattr(stream, "state_dict", None)) and callable(
            getattr(stream, "load_state_dict", None)
        )
        self._delivered_state = _NO_CURSOR
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _put_item(self, entry: tuple[int, Any], *, cancelable: bool = True) -> bool:
        while not self._stop_event.is_set():
            if cancelable and self._cancel_event.is_set():
                return False
            try:
                self._out_queue.put(entry, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker_loop(self) -> None:
        if self.pin_memory and self._cuda_device is not None:
            try:
                torch.cuda.set_device(self._cuda_device)
            except Exception as exc:  # pragma: no cover - CUDA-only guard
                while not self._stop_event.is_set():
                    count = self._req_queue.get()
                    if count is None:
                        return
                    self._put_item((_ERR_SENTINEL, exc), cancelable=False)
                    self._put_item((_DONE_SENTINEL, None), cancelable=False)
                return
        while not self._stop_event.is_set():
            count = self._req_queue.get()
            if count is None:
                return
            try:
                for idx in range(count):
                    if self._stop_event.is_set() or self._cancel_event.is_set():
                        break
                    try:
                        item = self.batch()
                        state = copy.deepcopy(self.stream.state_dict()) if self._checkpointable else None
                    except BaseException as exc:  # pragma: no cover - propagated cleanly
                        self._put_item((_ERR_SENTINEL, exc), cancelable=False)
                        break
                    if not self._put_item((idx, (item, state)), cancelable=True):
                        break
            finally:
                self._put_item((_DONE_SENTINEL, None), cancelable=False)

    def batch(self) -> tuple[Any, ...]:
        batch = self.stream.batch()
        return _pin_batch(batch) if self.pin_memory else batch

    def iter_batches(self, count: int) -> Iterator[tuple[Any, ...]]:
        """Yield ``count`` batches sequentially from the persistent worker queue."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        if self._closed:
            raise RuntimeError("AsyncBatchPrefetcher is closed")
        with self._lock:
            if not self._checkpointable:
                # Without a restorable cursor, read only on demand so cancellation
                # never advances the underlying stream beyond a delivered item.
                for _ in range(count):
                    if self._closed:
                        break
                    yield self.batch()
                return
            with self._cursor_lock:
                if self._closed:
                    raise RuntimeError("AsyncBatchPrefetcher is closed")
                self._delivered_state = copy.deepcopy(self.stream.state_dict())
                self._cancel_event.clear()
                self._req_queue.put(count)
            done = False
            try:
                while True:
                    try:
                        idx, payload = self._out_queue.get(timeout=0.05)
                    except queue.Empty:
                        if self._stop_event.is_set():
                            break
                        continue
                    if idx == _DONE_SENTINEL:
                        done = True
                        break
                    if idx == _ERR_SENTINEL:
                        raise payload
                    item, state = payload
                    with self._cursor_lock:
                        if self._closed:
                            break
                        self._delivered_state = state
                    yield item
            finally:
                if not done:
                    self._cancel_event.set()
                    while True:
                        if self._stop_event.is_set() or not self._worker.is_alive():
                            break
                        try:
                            idx, _ = self._out_queue.get(timeout=0.05)
                        except queue.Empty:
                            if self._stop_event.is_set() or not self._worker.is_alive():
                                break
                            continue
                        if idx == _DONE_SENTINEL:
                            break
                    with self._cursor_lock:
                        if self._checkpointable and not self._closed:
                            self.stream.load_state_dict(self._delivered_state)
                            self._delivered_state = _NO_CURSOR
                    self._cancel_event.clear()
                else:
                    with self._cursor_lock:
                        self._delivered_state = _NO_CURSOR

    def prefetch_step(self, microbatches: int) -> list[tuple[Any, ...]]:
        """Prefetch exactly ``microbatches`` batches for one optimizer step in stream order."""
        if isinstance(microbatches, bool) or not isinstance(microbatches, int) or microbatches < 1:
            raise ValueError("microbatches must be a positive integer")
        return list(self.iter_batches(microbatches))

    def close(self) -> None:
        """Stop the persistent background worker thread cleanly."""
        if self._closed:
            return
        with self._cursor_lock:
            self._closed = True
        self._cancel_event.set()
        self._stop_event.set()
        self._req_queue.put(None)
        while self._worker.is_alive():
            while True:
                try:
                    self._out_queue.get_nowait()
                except queue.Empty:
                    break
            self._worker.join(timeout=0.05)
        with self._cursor_lock:
            if self._delivered_state is not _NO_CURSOR:
                self.stream.load_state_dict(self._delivered_state)

    def __del__(self) -> None:  # pragma: no cover - best-effort interpreter shutdown cleanup
        try:
            self.close()
        except Exception:
            pass

    def state_dict(self) -> Any:
        # The request lock spans each yield while the worker may already be ahead.
        with self._cursor_lock:
            if self._delivered_state is not _NO_CURSOR:
                return copy.deepcopy(self._delivered_state)
            return self.stream.state_dict()

    def load_state_dict(self, state: Any) -> None:
        with self._lock, self._cursor_lock:
            self.stream.load_state_dict(state)
            self._delivered_state = _NO_CURSOR


def apply_speedups(
    model: nn.Module,
    mode: str,
    *,
    device: torch.device | None = None,
    formal: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply shared-shell runtime optimizations without mutating ``model.config`` or its fingerprint."""
    from ..models.macro.residual import AttnResAggregator
    from .depth_attention_triton import triton_depth_attention_available

    spec = parse_speedup_mode(mode, formal=formal)
    dev_type = device.type if device is not None else next((p.device.type for p in model.parameters()), "cpu")
    raw_model = getattr(model, "_orig_mod", model)
    depth_attn_enabled = bool(spec["depth_attention_fast"])
    depth_attn_count = 0
    for mod in raw_model.modules():
        if isinstance(mod, AttnResAggregator):
            mod._use_fast_depth_attention = depth_attn_enabled
            if depth_attn_enabled:
                depth_attn_count += 1
    compiled = False
    if hasattr(raw_model, "_tinyarch_pre_tf32_forward"):
        raw_model.forward = raw_model._tinyarch_pre_tf32_forward
        del raw_model._tinyarch_pre_tf32_forward
    if spec["mode"] == "fast" and dev_type == "cuda":
        forward = raw_model.forward

        @functools.wraps(forward)
        def tf32_forward(*args, **kwargs):
            previous = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                return forward(*args, **kwargs)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous

        raw_model._tinyarch_pre_tf32_forward = forward
        raw_model.forward = tf32_forward
        if hasattr(torch, "compile") and os.environ.get("TINYARCH_LAB_DISABLE_COMPILE") != "1":
            if not hasattr(model, "_orig_mod"):
                model = torch.compile(model)
            compiled = True
    report = {
        "schema": "tinyarch-lab-speedups-report-v1",
        **spec,
        "device_type": dev_type,
        "tf32_active": dev_type == "cuda" and torch.backends.cuda.matmul.allow_tf32,
        "compiled": compiled,
        "depth_attention_fast_modules": depth_attn_count,
        "depth_attention_triton_available": triton_depth_attention_available(),
    }
    return model, report


def _run_reference_steps(
    preset: str,
    *,
    mode: str,
    steps: int,
    seed: int,
    d_model: int,
    n_layers: int,
    seq_len: int,
) -> tuple[list[float], dict[str, torch.Tensor]]:
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.optimizers import build_optimizer

    torch.manual_seed(seed)
    config = get_preset(
        preset,
        d_model=d_model,
        n_layers=n_layers,
        seq_len=seq_len,
        vocab_size=64,
        n_heads=4,
        n_kv_heads=min(2, 4),
        head_dim=d_model // 4,
        d_ff=d_model * 2,
    )
    model = build_model(config)
    model, speedup_report = apply_speedups(model, mode, device=torch.device("cpu"), formal=(mode != "fast"))
    raw = getattr(model, "_orig_mod", model)
    use_fused = bool(speedup_report["fused_adamw"] and supports_fused_adamw(raw, device=torch.device("cpu")))
    optimizer = build_optimizer(raw, name="adamw", lr=1e-3, weight_decay=0.01, **({"fused": True} if use_fused else {}))

    gen = torch.Generator().manual_seed(seed + 11)

    class _SynthStream:
        def batch(self):
            toks = torch.randint(config.vocab_size, (2, config.seq_len + 1), generator=gen)
            return toks[:, :-1], toks[:, 1:]

        def state_dict(self):
            return {"g": gen.get_state()}

        def load_state_dict(self, state):
            gen.set_state(state["g"])

    stream = _SynthStream()
    prefetcher = AsyncBatchPrefetcher(stream, depth=2, pin_memory=False) if mode != "none" else None

    losses: list[float] = []
    model.train()
    try:
        for step_idx in range(1, steps + 1):
            raw.set_step(step_idx)
            optimizer.zero_grad(set_to_none=True)
            batches = prefetcher.iter_batches(2) if prefetcher is not None else [stream.batch(), stream.batch()]
            step_loss = 0.0
            for x, y in batches:
                out = model(x, y)
                loss = out["loss"] / 2.0
                loss.backward()
                step_loss += float(loss.detach())
            optimizer.step()
            raw.update_moe_biases()
            losses.append(step_loss)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    params = {name: p.detach().cpu().clone() for name, p in raw.named_parameters()}
    return losses, params


def verify_speedups_parity(
    preset: str = "dense_gqa",
    *,
    mode: str = "exact",
    steps: int = 2,
    seed: int = 42,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 16,
) -> dict[str, Any]:
    """Compare baseline (``none``) vs ``--speedups <mode>`` losses and final weights."""
    if mode not in ("exact", "fast"):
        raise ValueError("parity verification mode must be 'exact' or 'fast'")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        base_losses, base_params = _run_reference_steps(
            preset, mode="none", steps=steps, seed=seed, d_model=d_model, n_layers=n_layers, seq_len=seq_len
        )
        opt_losses, opt_params = _run_reference_steps(
            preset, mode=mode, steps=steps, seed=seed, d_model=d_model, n_layers=n_layers, seq_len=seq_len
        )
    finally:
        if torch.backends.cuda.matmul.allow_tf32 != previous_tf32:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        torch.use_deterministic_algorithms(was_det, warn_only=was_warn)

    loss_diffs = [abs(a - b) for a, b in zip(base_losses, opt_losses)]
    param_diffs = [float((p - opt_params[name]).abs().max()) for name, p in base_params.items() if p.numel()]
    finite = all(math.isfinite(v) for v in (*base_losses, *opt_losses, *loss_diffs, *param_diffs))
    max_loss_diff = max(loss_diffs, default=0.0)
    max_param_diff = max(param_diffs, default=0.0)
    passed = bool(finite and (max_loss_diff <= 1e-5 and max_param_diff <= 1e-5 if mode == "exact" else True))
    return {
        "schema": "tinyarch-lab-speedups-parity-v1",
        "preset": preset,
        "mode": mode,
        "steps": steps,
        "seed": seed,
        "finite": finite,
        "max_loss_diff": float(max_loss_diff),
        "max_param_diff": float(max_param_diff),
        "passed": passed,
    }
