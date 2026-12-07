"""Benchmark representative TinyArch Lab architecture families using ``benchmark_model_throughput``."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab.systems.throughput import benchmark_model_throughput, collect_environment  # noqa: E402

DEFAULT_PRESETS = ("dense_gqa", "mla", "gdn", "kda", "mamba2", "loop_prc", "moe_aux_free", "attnres")


def run_benchmark(
    presets: tuple[str, ...] = DEFAULT_PRESETS,
    *,
    batch_size: int = 2,
    seq_len: int = 32,
    warmup_steps: int = 1,
    measure_steps: int = 3,
    include_backward: bool = True,
    include_kv_decode: bool = False,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Measure prefill, forward+backward throughput, and FLOPs across presets."""
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    rows = [
        benchmark_model_throughput(
            preset,
            batch_size=batch_size,
            seq_len=seq_len,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            include_backward=include_backward,
            include_kv_decode=include_kv_decode,
            device=resolved_device,
            seed=seed,
        )
        for preset in presets
    ]
    return {
        "schema": "tinyarch-lab-bench-architectures-v1",
        "environment": collect_environment(device),
        "device": resolved_device,
        "seed": int(seed),
        "results": rows,
    }


def format_markdown(report: dict[str, Any]) -> str:
    """Render benchmark results as a compact Markdown table."""
    show_decode = any(row.get("include_kv_decode") for row in report["results"])
    if show_decode:
        lines = [
            "| Preset | Params Active | FLOPs/tok | Prefill tok/s | Median ms | Fwd+Bwd tok/s | Decode tok/s | Peak Mem (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| Preset | Params Active | FLOPs/tok | Prefill tok/s | Median ms | Fwd+Bwd tok/s | Peak Mem (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    for row in report["results"]:
        fb = f"{row['forward_backward_tok_s']:.1f}" if row["forward_backward_tok_s"] is not None else "n/a"
        med = f"{row['median_ms']:.2f}" if row.get("median_ms") is not None else "n/a"
        if show_decode:
            dec = f"{row['decode_tok_s']:.1f}" if row.get("decode_tok_s") is not None else "n/a"
            lines.append(
                f"| `{row['preset']}` | {row['params_active']:,} | {row['audited_flops_per_token']:.0f} | "
                f"{row['prefill_tok_s']:.1f} | {med} | {fb} | {dec} | {row['peak_memory_mb']:.2f} |"
            )
        else:
            lines.append(
                f"| `{row['preset']}` | {row['params_active']:,} | {row['audited_flops_per_token']:.0f} | "
                f"{row['prefill_tok_s']:.1f} | {med} | {fb} | {row['peak_memory_mb']:.2f} |"
            )
    return "\n".join(lines)


def format_csv(report: dict[str, Any]) -> str:
    """Render benchmark results as CSV text."""
    fieldnames = [
        "preset",
        "device",
        "batch_size",
        "seq_len",
        "params_total",
        "params_active",
        "audited_flops_per_token",
        "prefill_tok_s",
        "median_ms",
        "p95_ms",
        "std_ms",
        "forward_backward_tok_s",
        "forward_backward_median_ms",
        "decode_supported",
        "decode_tok_s",
        "peak_memory_mb",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in report["results"]:
        writer.writerow({k: row.get(k) for k in fieldnames})
    return buf.getvalue().rstrip("\r\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", default=list(DEFAULT_PRESETS))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--no-backward", action="store_true")
    parser.add_argument("--include-kv-decode", action="store_true", help="Also measure step-by-step decode")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Run compact 3-preset CPU smoke sweep")
    fmt_group = parser.add_mutually_exclusive_group()
    fmt_group.add_argument("--markdown", action="store_true", help="Print a Markdown summary table instead of JSON")
    fmt_group.add_argument("--csv", action="store_true", help="Print CSV output instead of JSON")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path")
    args = parser.parse_args()

    presets = (
        ("dense_gqa", "mla", "gdn") if args.fast and args.presets == list(DEFAULT_PRESETS) else tuple(args.presets)
    )
    seq_len = 16 if args.fast and args.seq_len == 32 else args.seq_len
    steps = 1 if args.fast and args.steps == 3 else args.steps
    report = run_benchmark(
        presets,
        batch_size=args.batch_size,
        seq_len=seq_len,
        warmup_steps=args.warmup,
        measure_steps=steps,
        include_backward=not args.no_backward,
        include_kv_decode=args.include_kv_decode,
        device=args.device,
        seed=args.seed,
    )
    if args.markdown:
        rendered = format_markdown(report)
    elif args.csv:
        rendered = format_csv(report)
    else:
        rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
