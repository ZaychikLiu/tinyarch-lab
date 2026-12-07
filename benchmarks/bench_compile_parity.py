"""Verify eager vs ``torch.compile`` numerical parity and compile-path readiness."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab.models.registry import build_model, get_preset  # noqa: E402
from tinyarch_lab.systems.throughput import collect_environment, measure_latency_ms  # noqa: E402


def _is_compile_backend_unavailable(exc: BaseException) -> bool:
    """Return True only for genuine compile-backend or toolchain unavailability."""
    dynamo_exc = getattr(getattr(torch, "_dynamo", None), "exc", None)
    backend_failed = getattr(dynamo_exc, "BackendCompilerFailed", None)
    if backend_failed is not None and isinstance(exc, backend_failed):
        return True
    if isinstance(exc, ModuleNotFoundError):
        return True
    if isinstance(exc, (RuntimeError, OSError)):
        msg = str(exc).lower()
        markers = (
            "torch.compile is not supported",
            "dynamo is not supported",
            "not supported on this platform",
            "inductor",
            "c++ compiler",
            "compiler is not available",
            "no c++ compiler",
            "triton",
            "cl.exe",
            "g++",
            "gcc",
            "clang",
            "cuda is not available",
        )
        return any(marker in msg for marker in markers)
    return False


def _is_fullgraph_unsupported(exc: BaseException) -> bool:
    dynamo_exc = getattr(getattr(torch, "_dynamo", None), "exc", None)
    unsupported = getattr(dynamo_exc, "Unsupported", None)
    return unsupported is not None and isinstance(exc, unsupported)


def _resolve_micro_layers(preset: str) -> int:
    """Resolve a minimal valid layer count for micro compile-parity presets."""
    cfg = get_preset(preset)
    if getattr(cfg, "loop_mode", "none") != "none":
        prelude = int(getattr(cfg, "loop_prelude_layers", 1))
        coda = int(getattr(cfg, "loop_coda_layers", 1))
        return max(prelude + coda + 1, 2)
    return 2


def _backward_step(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    was_training = model.training
    model.train()
    try:
        model.zero_grad(set_to_none=True)
        out = model(tokens, targets=targets, collect_telemetry=False)
        loss = out["loss"]
        loss.backward()
        return out["logits"], loss
    finally:
        model.train(was_training)


def check_compile_parity(
    presets: tuple[str, ...] = ("dense_gqa", "mla", "gdn"),
    *,
    backend: str = "aot_eager",
    seq_len: int = 16,
    warmup: int = 1,
    steps: int = 3,
    fullgraph: bool = False,
    with_backward: bool = True,
    allow_compile_skip: bool = True,
    device: str = "cpu",
    seed: int = 2026,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare eager and compiled forward/backward outputs; never masks model bugs."""
    if warmup < 1:
        raise ValueError("warmup must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")

    dev = torch.device(device)
    disabled_flag = os.environ.get("TORCH_COMPILE_DISABLE", "").strip().lower() in {"1", "true", "yes"}
    compile_available = hasattr(torch, "compile") and not disabled_flag
    rows: list[dict[str, Any]] = []

    for preset in presets:
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        cfg = get_preset(
            preset,
            vocab_size=259,
            seq_len=seq_len,
            d_model=64,
            n_layers=_resolve_micro_layers(preset),
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ff=128,
        )
        model = build_model(cfg).to(dev).eval()
        model_for_compile = copy.deepcopy(model)
        tokens = torch.randint(0, cfg.vocab_size, (2, seq_len), device=dev)
        targets = tokens.roll(-1, dims=1)

        with torch.no_grad():

            def _eager_fwd(m: torch.nn.Module = model, t: torch.Tensor = tokens) -> torch.Tensor:
                out: dict[str, Any] = m(t, collect_telemetry=False)
                logits: torch.Tensor = out["logits"]
                return logits

            eager_stats = measure_latency_ms(
                _eager_fwd,
                warmup_steps=warmup,
                measure_steps=steps,
                device=dev,
            )
            eager_logits = _eager_fwd().detach().clone()

        if not compile_available:
            reason = "TORCH_COMPILE_DISABLE=1" if disabled_flag else "torch.compile unavailable"
            rows.append(
                {
                    "preset": preset,
                    "status": "skipped" if allow_compile_skip else "failed",
                    "reason": reason,
                    "backend": backend,
                    "fullgraph": bool(fullgraph),
                    "with_backward": bool(with_backward),
                    "warmup": int(warmup),
                    "steps": int(steps),
                    "eager_ms": float(eager_stats["mean_ms"]),
                    "eager_median_ms": float(eager_stats["median_ms"]),
                    "eager_p95_ms": float(eager_stats["p95_ms"]),
                    "eager_std_ms": float(eager_stats["std_ms"]),
                    "compiled_ms": None,
                    "compiled_median_ms": None,
                    "compiled_p95_ms": None,
                    "compiled_std_ms": None,
                    "graph_breaks": None,
                    "max_abs_diff": None,
                    "backward_eager_median_ms": None,
                    "backward_compiled_median_ms": None,
                    "loss_abs_diff": None,
                    "grad_max_abs_diff": None,
                    "grad_norm_abs_diff": None,
                }
            )
            continue

        graph_breaks: int | None = None
        try:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
                explain_model = copy.deepcopy(model)
                explanation = torch._dynamo.explain(lambda x, m=explain_model: m(x, collect_telemetry=False)["logits"])(
                    tokens
                )
                graph_breaks = int(explanation.graph_break_count)
                torch._dynamo.reset()

            compiled = torch.compile(model_for_compile, backend=backend, fullgraph=fullgraph)
            with torch.no_grad():

                def _compiled_fwd(m: Any = compiled, t: torch.Tensor = tokens) -> torch.Tensor:
                    out: dict[str, Any] = m(t, collect_telemetry=False)
                    logits: torch.Tensor = out["logits"]
                    return logits

                compiled_stats = measure_latency_ms(
                    _compiled_fwd,
                    warmup_steps=warmup,
                    measure_steps=steps,
                    device=dev,
                )
                compiled_logits = _compiled_fwd().detach().clone()

            max_abs_diff = float((eager_logits - compiled_logits).abs().max().item())
            fwd_finite = bool(torch.isfinite(eager_logits).all() and torch.isfinite(compiled_logits).all())

            backward_eager_median_ms: float | None = None
            backward_compiled_median_ms: float | None = None
            loss_abs_diff: float | None = None
            grad_max_abs_diff: float | None = None
            grad_norm_abs_diff: float | None = None
            bwd_ok = True

            if with_backward:
                model.train()
                model_for_compile.train()
                try:

                    def _eager_bwd(
                        m: torch.nn.Module = model,
                        t: torch.Tensor = tokens,
                        y: torch.Tensor = targets,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        return _backward_step(m, t, y)

                    def _compiled_bwd(
                        m: Any = compiled,
                        t: torch.Tensor = tokens,
                        y: torch.Tensor = targets,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        return _backward_step(m, t, y)

                    eager_bwd_stats = measure_latency_ms(
                        _eager_bwd,
                        warmup_steps=warmup,
                        measure_steps=steps,
                        device=dev,
                    )
                    compiled_bwd_stats = measure_latency_ms(
                        _compiled_bwd,
                        warmup_steps=warmup,
                        measure_steps=steps,
                        device=dev,
                    )
                    backward_eager_median_ms = float(eager_bwd_stats["median_ms"])
                    backward_compiled_median_ms = float(compiled_bwd_stats["median_ms"])
                    _, eager_loss = _backward_step(model, tokens, targets)
                    _, compiled_loss = _backward_step(compiled, tokens, targets)
                    loss_abs_diff = float((eager_loss.detach() - compiled_loss.detach()).abs().item())
                finally:
                    model.eval()
                    model_for_compile.eval()

                grad_diffs: list[float] = []
                eager_sq_sum = 0.0
                compiled_sq_sum = 0.0
                for (_, p_eager), (_, p_comp) in zip(model.named_parameters(), model_for_compile.named_parameters()):
                    if (p_eager.grad is None) != (p_comp.grad is None):
                        bwd_ok = False
                        break
                    if p_eager.grad is not None and p_comp.grad is not None:
                        if not (torch.isfinite(p_eager.grad).all() and torch.isfinite(p_comp.grad).all()):
                            bwd_ok = False
                        grad_diffs.append(float((p_eager.grad.detach() - p_comp.grad.detach()).abs().max().item()))
                        eager_sq_sum += float(p_eager.grad.detach().float().square().sum().item())
                        compiled_sq_sum += float(p_comp.grad.detach().float().square().sum().item())
                grad_max_abs_diff = max(grad_diffs) if grad_diffs else 0.0
                grad_norm_abs_diff = abs(math.sqrt(eager_sq_sum) - math.sqrt(compiled_sq_sum))
                bwd_ok = (
                    bwd_ok
                    and math.isfinite(loss_abs_diff)
                    and math.isfinite(grad_max_abs_diff)
                    and loss_abs_diff < atol
                    and grad_max_abs_diff < atol
                )

            ok = fwd_finite and math.isfinite(max_abs_diff) and max_abs_diff < atol and bwd_ok
            row: dict[str, Any] = {
                "preset": preset,
                "status": "passed" if ok else "failed",
                "backend": backend,
                "fullgraph": bool(fullgraph),
                "with_backward": bool(with_backward),
                "warmup": int(warmup),
                "steps": int(steps),
                "eager_ms": float(eager_stats["mean_ms"]),
                "eager_median_ms": float(eager_stats["median_ms"]),
                "eager_p95_ms": float(eager_stats["p95_ms"]),
                "eager_std_ms": float(eager_stats["std_ms"]),
                "compiled_ms": float(compiled_stats["mean_ms"]),
                "compiled_median_ms": float(compiled_stats["median_ms"]),
                "compiled_p95_ms": float(compiled_stats["p95_ms"]),
                "compiled_std_ms": float(compiled_stats["std_ms"]),
                "graph_breaks": graph_breaks,
                "max_abs_diff": max_abs_diff,
                "backward_eager_median_ms": backward_eager_median_ms,
                "backward_compiled_median_ms": backward_compiled_median_ms,
                "loss_abs_diff": loss_abs_diff,
                "grad_max_abs_diff": grad_max_abs_diff,
                "grad_norm_abs_diff": grad_norm_abs_diff,
            }
            if not ok:
                row["reason"] = "numerical_parity_exceeded_tolerance"
            rows.append(row)
        except Exception as exc:
            if fullgraph and _is_fullgraph_unsupported(exc):
                rows.append(
                    {
                        "preset": preset,
                        "status": "failed",
                        "reason": f"fullgraph_unsupported: {type(exc).__name__}: {exc}",
                        "backend": backend,
                        "fullgraph": True,
                        "with_backward": bool(with_backward),
                        "warmup": int(warmup),
                        "steps": int(steps),
                        "eager_ms": float(eager_stats["mean_ms"]),
                        "eager_median_ms": float(eager_stats["median_ms"]),
                        "eager_p95_ms": float(eager_stats["p95_ms"]),
                        "eager_std_ms": float(eager_stats["std_ms"]),
                        "compiled_ms": None,
                        "compiled_median_ms": None,
                        "compiled_p95_ms": None,
                        "compiled_std_ms": None,
                        "graph_breaks": graph_breaks,
                        "max_abs_diff": None,
                        "backward_eager_median_ms": None,
                        "backward_compiled_median_ms": None,
                        "loss_abs_diff": None,
                        "grad_max_abs_diff": None,
                        "grad_norm_abs_diff": None,
                    }
                )
                continue
            if _is_compile_backend_unavailable(exc):
                rows.append(
                    {
                        "preset": preset,
                        "status": "skipped" if allow_compile_skip else "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "backend": backend,
                        "fullgraph": bool(fullgraph),
                        "with_backward": bool(with_backward),
                        "warmup": int(warmup),
                        "steps": int(steps),
                        "eager_ms": float(eager_stats["mean_ms"]),
                        "eager_median_ms": float(eager_stats["median_ms"]),
                        "eager_p95_ms": float(eager_stats["p95_ms"]),
                        "eager_std_ms": float(eager_stats["std_ms"]),
                        "compiled_ms": None,
                        "compiled_median_ms": None,
                        "compiled_p95_ms": None,
                        "compiled_std_ms": None,
                        "graph_breaks": graph_breaks,
                        "max_abs_diff": None,
                        "backward_eager_median_ms": None,
                        "backward_compiled_median_ms": None,
                        "loss_abs_diff": None,
                        "grad_max_abs_diff": None,
                        "grad_norm_abs_diff": None,
                    }
                )
                continue
            raise

    passed = all(row["status"] == "passed" or (allow_compile_skip and row["status"] == "skipped") for row in rows)
    return {
        "schema": "tinyarch-lab-bench-compile-parity-v1",
        "passed": passed,
        "backend": backend,
        "fullgraph": bool(fullgraph),
        "with_backward": bool(with_backward),
        "allow_compile_skip": bool(allow_compile_skip),
        "warmup": int(warmup),
        "steps": int(steps),
        "device": str(dev),
        "environment": collect_environment(device),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", default=["dense_gqa", "mla", "gdn"])
    parser.add_argument("--backend", default="aot_eager")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fullgraph", action="store_true", help="Require fullgraph compilation without graph breaks")
    bwd_group = parser.add_mutually_exclusive_group()
    bwd_group.add_argument("--with-backward", dest="with_backward", action="store_true")
    bwd_group.add_argument("--no-backward", dest="with_backward", action="store_false")
    skip_group = parser.add_mutually_exclusive_group()
    skip_group.add_argument("--allow-compile-skip", dest="allow_compile_skip", action="store_true")
    skip_group.add_argument("--strict", dest="allow_compile_skip", action="store_false")
    parser.set_defaults(with_backward=True, allow_compile_skip=True)
    parser.add_argument("--fast", action="store_true", help="Single-preset parity smoke check")
    args = parser.parse_args()

    presets = ("dense_gqa",) if args.fast and args.presets == ["dense_gqa", "mla", "gdn"] else tuple(args.presets)
    report = check_compile_parity(
        presets,
        backend=args.backend,
        seq_len=args.seq_len,
        warmup=args.warmup,
        steps=args.steps,
        fullgraph=args.fullgraph,
        with_backward=args.with_backward,
        allow_compile_skip=args.allow_compile_skip,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
