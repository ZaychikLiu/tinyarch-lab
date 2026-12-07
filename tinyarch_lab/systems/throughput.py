"""Local-host synthetic micro-throughput harness for TinyArch Lab models."""

from __future__ import annotations

import inspect
import math
import os
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.protocol.compute import audit_model_cost


def collect_environment(device_requested: str | torch.device | None = None) -> dict[str, Any]:
    """Collect portable runtime environment metadata without host-identifying paths."""
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    }
    if device_requested is not None:
        env["device_requested"] = str(device_requested)
    return env


def summarize_step_latencies_ms(step_ms: Sequence[float]) -> dict[str, float]:
    """Compute mean, median, p95, and std (ms) over a sequence of per-step latencies."""
    if not step_ms:
        raise ValueError("step_ms must be non-empty")
    samples = [float(x) for x in step_ms]
    ordered = sorted(samples)
    if len(ordered) == 1:
        p95 = ordered[0]
    else:
        idx = 0.95 * (len(ordered) - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        p95 = ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo])
    return {
        "mean_ms": float(statistics.fmean(samples)),
        "median_ms": float(statistics.median(samples)),
        "p95_ms": float(p95),
        "std_ms": float(statistics.stdev(samples)) if len(samples) > 1 else 0.0,
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
        "total_ms": float(sum(samples)),
    }


def measure_latency_ms(
    fn: Callable[[], Any],
    *,
    warmup_steps: int = 1,
    measure_steps: int = 3,
    device: str | torch.device = "cpu",
    before_measure: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run warmup iterations, synchronize device, and measure per-step latency distribution."""
    warmup = _validate_nonnegative_int("warmup_steps", warmup_steps)
    steps = _validate_positive_int("measure_steps", measure_steps)
    dev = torch.device(device)
    for _ in range(warmup):
        fn()
    _sync_device(dev)
    if before_measure is not None:
        before_measure()
    step_ms: list[float] = []
    for _ in range(steps):
        _sync_device(dev)
        t0 = time.perf_counter()
        fn()
        _sync_device(dev)
        step_ms.append(max((time.perf_counter() - t0) * 1000.0, 1e-9))
    summary = summarize_step_latencies_ms(step_ms)
    return {
        "step_ms": step_ms,
        "total_s": max(summary["total_ms"] / 1000.0, 1e-12),
        **summary,
    }


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _extract_step_state(result: Any) -> Any:
    if isinstance(result, tuple) and len(result) >= 2:
        return result[1]
    if isinstance(result, dict):
        for key in ("state", "cache", "past_key_values", "past_kv", "final_states"):
            if key in result:
                return result[key]
    return None


def _measure_kv_decode(
    model: torch.nn.Module,
    *,
    vocab_size: int,
    batch_size: int,
    decode_steps: int,
    device: torch.device,
    prompt_ids: torch.Tensor | None = None,
    warmup_steps: int = 1,
    measure_steps: int = 1,
) -> tuple[float | None, bool, float | None, str | None, float | None]:
    forward_step = getattr(model, "forward_step", None)
    if callable(forward_step):
        try:
            sig = inspect.signature(forward_step)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_state = len(params) >= 2 or any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            takes_state = False

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                step_tok = torch.randint(0, vocab_size, (batch_size, 1), device=device, dtype=torch.long)

                def _run_step_once(*, record_steps: bool) -> list[float]:
                    state: Any = None
                    step_tok_ms: list[float] = []
                    for _ in range(decode_steps):
                        if record_steps:
                            _sync_device(device)
                            t0 = time.perf_counter()
                        out = forward_step(step_tok, state) if takes_state else forward_step(step_tok)
                        if takes_state:
                            state = _extract_step_state(out)
                        if record_steps:
                            _sync_device(device)
                            dt_ms = max((time.perf_counter() - t0) * 1000.0, 1e-9)
                            step_tok_ms.append(dt_ms / batch_size)
                    return step_tok_ms

                for _ in range(warmup_steps):
                    _run_step_once(record_steps=False)
                _sync_device(device)

                per_tok_ms: list[float] = []
                for _ in range(measure_steps):
                    per_tok_ms.extend(_run_step_once(record_steps=True))

                elapsed_s = max(sum(ms * batch_size for ms in per_tok_ms) / 1000.0, 1e-12)
                decode_tok_s = (batch_size * decode_steps * measure_steps) / elapsed_s
                median_ms_per_tok = float(statistics.median(per_tok_ms))
                return float(decode_tok_s), True, float(elapsed_s), "forward_step", median_ms_per_tok
        except (NotImplementedError, ValueError, TypeError, AttributeError):
            return None, False, None, None, None
        finally:
            model.train(was_training)

    can_kv = getattr(model, "_can_use_kv_cache", None)
    kv_forward = getattr(model, "_kv_cache_forward", None)
    if callable(can_kv) and callable(kv_forward):
        was_training = model.training
        model.eval()
        try:
            if not can_kv():
                return None, False, None, None, None
            with torch.no_grad():
                prompt = (
                    prompt_ids
                    if prompt_ids is not None
                    else torch.randint(0, vocab_size, (batch_size, 1), device=device, dtype=torch.long)
                )

                def _run_kv_once(*, record_steps: bool) -> list[float]:
                    logits, past_kv = kv_forward(prompt)
                    next_tok = logits[:, -1:, :].argmax(dim=-1)
                    step_tok_ms: list[float] = []
                    for _ in range(decode_steps):
                        if record_steps:
                            _sync_device(device)
                            t0 = time.perf_counter()
                        step_logits, past_kv = kv_forward(next_tok, past_kv=past_kv)
                        next_tok = step_logits[:, -1:, :].argmax(dim=-1)
                        if record_steps:
                            _sync_device(device)
                            dt_ms = max((time.perf_counter() - t0) * 1000.0, 1e-9)
                            step_tok_ms.append(dt_ms / batch_size)
                    return step_tok_ms

                for _ in range(warmup_steps):
                    _run_kv_once(record_steps=False)
                _sync_device(device)

                kv_per_tok_ms: list[float] = []
                for _ in range(measure_steps):
                    kv_per_tok_ms.extend(_run_kv_once(record_steps=True))

                elapsed_s = max(sum(ms * batch_size for ms in kv_per_tok_ms) / 1000.0, 1e-12)
                decode_tok_s = (batch_size * decode_steps * measure_steps) / elapsed_s
                median_ms_per_tok = float(statistics.median(kv_per_tok_ms))
                return float(decode_tok_s), True, float(elapsed_s), "kv_cache", median_ms_per_tok
        except (NotImplementedError, ValueError, TypeError, AttributeError):
            return None, False, None, None, None
        finally:
            model.train(was_training)

    return None, False, None, None, None


def benchmark_model_throughput(
    config_or_preset: LMConfig | str,
    *,
    batch_size: int = 2,
    seq_len: int | None = None,
    warmup_steps: int = 1,
    measure_steps: int = 3,
    include_backward: bool = True,
    include_kv_decode: bool = True,
    decode_steps: int = 4,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Measure local-host synthetic prefill, backward, and optional step-decode throughput."""
    batch_size = _validate_positive_int("batch_size", batch_size)
    warmup_steps = _validate_nonnegative_int("warmup_steps", warmup_steps)
    measure_steps = _validate_positive_int("measure_steps", measure_steps)
    decode_steps = _validate_positive_int("decode_steps", decode_steps)

    preset_name: str | None = None
    if isinstance(config_or_preset, str):
        preset_name = config_or_preset
        overrides = {"seq_len": _validate_positive_int("seq_len", seq_len)} if seq_len is not None else {}
        config = get_preset(config_or_preset, **overrides)
    elif isinstance(config_or_preset, LMConfig):
        if seq_len is not None:
            config = config_or_preset.with_updates(seq_len=_validate_positive_int("seq_len", seq_len))
        else:
            config = config_or_preset
        preset_name = config.name
    else:
        raise TypeError("config_or_preset must be a preset name str or LMConfig")

    config.validate()
    length = int(config.seq_len)
    dev = torch.device(device)

    train_cost = audit_model_cost(
        config,
        seq_len=length,
        batch_size=batch_size,
        optimizer_step_tokens=batch_size * length,
    )
    has_mtp_heads = bool(getattr(config, "use_mtp_heads", 0))
    eval_cost = (
        audit_model_cost(
            config.with_updates(use_mtp_heads=0),
            seq_len=length,
            batch_size=batch_size,
            optimizer_step_tokens=batch_size * length,
        )
        if has_mtp_heads
        else train_cost
    )

    was_tracing = False
    peak_bytes = 0
    memory_scope = "cuda_device" if dev.type == "cuda" else "python_heap_only"
    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        model = build_model(config).to(dev)
        tokens = torch.randint(0, config.vocab_size, (batch_size, length), device=dev, dtype=torch.long)
        targets = tokens.roll(-1, dims=1)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

        try:

            def _reset_peak() -> None:
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                elif tracemalloc.is_tracing():
                    tracemalloc.reset_peak()

            model.eval()
            with torch.no_grad():
                prefill_stats = measure_latency_ms(
                    lambda: model(tokens, collect_telemetry=False),
                    warmup_steps=warmup_steps,
                    measure_steps=measure_steps,
                    device=dev,
                    before_measure=_reset_peak,
                )
            prefill_elapsed_s = float(prefill_stats["total_s"])
            prefill_tok_s = float((batch_size * length * measure_steps) / prefill_elapsed_s)
            forward_flops_per_token = float(eval_cost["forward_flops_per_token"])
            achieved_gflops_s = float(prefill_tok_s * forward_flops_per_token / 1e9)

            forward_backward_elapsed_s: float | None = None
            forward_backward_tok_s: float | None = None
            achieved_train_gflops_s: float | None = None
            fb_stats: dict[str, float] | None = None
            if include_backward:
                model.train()
                for _ in range(warmup_steps):
                    model.zero_grad(set_to_none=True)
                    out = model(tokens, targets=targets, collect_telemetry=False)
                    loss = out.get("loss")
                    if loss is None:
                        loss = F.cross_entropy(out["logits"].flatten(0, 1), targets.flatten())
                    loss.backward()
                fb_step_ms: list[float] = []
                for _ in range(measure_steps):
                    model.zero_grad(set_to_none=True)
                    _sync_device(dev)
                    t_step0 = time.perf_counter()
                    out = model(tokens, targets=targets, collect_telemetry=False)
                    loss = out.get("loss")
                    if loss is None:
                        loss = F.cross_entropy(out["logits"].flatten(0, 1), targets.flatten())
                    loss.backward()
                    _sync_device(dev)
                    fb_step_ms.append(max((time.perf_counter() - t_step0) * 1000.0, 1e-9))
                model.zero_grad(set_to_none=True)
                fb_stats = summarize_step_latencies_ms(fb_step_ms)
                forward_backward_elapsed_s = float(max(fb_stats["total_ms"] / 1000.0, 1e-12))
                forward_backward_tok_s = float((batch_size * length * measure_steps) / forward_backward_elapsed_s)
                fb_flops_per_token = float(train_cost["forward_flops_per_token"]) + float(
                    train_cost["backward_flops_per_token"]
                )
                achieved_train_gflops_s = float(forward_backward_tok_s * fb_flops_per_token / 1e9)

            decode_tok_s: float | None = None
            decode_supported = False
            decode_elapsed_s: float | None = None
            decode_mode: str | None = None
            decode_median_ms_per_tok: float | None = None
            if include_kv_decode:
                decode_tok_s, decode_supported, decode_elapsed_s, decode_mode, decode_median_ms_per_tok = (
                    _measure_kv_decode(
                        model,
                        vocab_size=config.vocab_size,
                        batch_size=batch_size,
                        decode_steps=decode_steps,
                        device=dev,
                        prompt_ids=tokens,
                        warmup_steps=warmup_steps,
                        measure_steps=measure_steps,
                    )
                )

            if dev.type == "cuda":
                peak_bytes = int(torch.cuda.max_memory_allocated(dev))
            else:
                _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if dev.type != "cuda" and not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

    peak_memory_mb = float(peak_bytes / (1024.0 * 1024.0))
    python_heap_peak_mb = None if dev.type == "cuda" else peak_memory_mb

    return {
        "schema": "tinyarch-lab-throughput-v1",
        "scope_note": "Local host micro-measurement on synthetic tokens; not cluster GPU/TPU wallclock.",
        "preset": preset_name,
        "config_fingerprint": config.fingerprint,
        "device": str(dev),
        "batch_size": int(batch_size),
        "seq_len": int(length),
        "tokens_per_step": int(batch_size * length),
        "warmup_steps": int(warmup_steps),
        "measure_steps": int(measure_steps),
        "include_backward": bool(include_backward),
        "include_kv_decode": bool(include_kv_decode),
        "params_total": int(train_cost["params_total"]),
        "params_active": int(train_cost["params_active"]),
        "audited_flops_per_token": float(train_cost["flops_per_token"]),
        "forward_flops_per_token": forward_flops_per_token,
        "train_forward_flops_per_token": float(train_cost["forward_flops_per_token"]),
        "backward_flops_per_token": float(train_cost["backward_flops_per_token"]),
        "audit_basis": "eval_no_mtp_heads" if has_mtp_heads else "matched",
        "prefill_elapsed_s": float(prefill_elapsed_s),
        "prefill_tok_s": prefill_tok_s,
        "median_ms": float(prefill_stats["median_ms"]),
        "p95_ms": float(prefill_stats["p95_ms"]),
        "std_ms": float(prefill_stats["std_ms"]),
        "prefill_median_ms": float(prefill_stats["median_ms"]),
        "prefill_p95_ms": float(prefill_stats["p95_ms"]),
        "prefill_std_ms": float(prefill_stats["std_ms"]),
        "achieved_gflops_s": achieved_gflops_s,
        "forward_backward_elapsed_s": forward_backward_elapsed_s,
        "forward_backward_tok_s": forward_backward_tok_s,
        "forward_backward_median_ms": float(fb_stats["median_ms"]) if fb_stats is not None else None,
        "forward_backward_p95_ms": float(fb_stats["p95_ms"]) if fb_stats is not None else None,
        "forward_backward_std_ms": float(fb_stats["std_ms"]) if fb_stats is not None else None,
        "achieved_train_gflops_s": achieved_train_gflops_s,
        "decode_supported": bool(decode_supported),
        "decode_mode": decode_mode,
        "decode_steps": int(decode_steps) if include_kv_decode else 0,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
        "decode_median_ms_per_tok": decode_median_ms_per_tok,
        "memory_scope": memory_scope,
        "peak_memory_bytes": int(peak_bytes),
        "peak_memory_mb": peak_memory_mb,
        "python_heap_peak_mb": python_heap_peak_mb,
    }
