"""Sweep sequence lengths to contrast KV-cache growth against fixed-state linear/SSM mixers."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab.models.registry import build_model, get_preset  # noqa: E402
from tinyarch_lab.protocol.compute import audit_model_cost  # noqa: E402
from tinyarch_lab.systems.throughput import collect_environment, measure_latency_ms  # noqa: E402

DEFAULT_PRESETS = ("dense_gqa", "mla", "gdn", "kda")
DEFAULT_LENGTHS = (32, 64, 128, 256)


def run_context_scaling(
    presets: tuple[str, ...] = DEFAULT_PRESETS,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    *,
    batch_size: int = 1,
    d_model: int = 64,
    n_layers: int = 2,
    warmup: int = 1,
    steps: int = 3,
    device: str = "auto",
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure post-warmup prefill ms and audited FLOPs/KV/recurrent-state bytes across lengths."""
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(resolved_device)
    fork_devices = [dev] if dev.type == "cuda" else []
    rows: list[dict[str, Any]] = []

    with torch.random.fork_rng(devices=fork_devices):
        for preset in presets:
            for length in lengths:
                torch.manual_seed(int(seed))
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))
                cfg = get_preset(
                    preset,
                    vocab_size=259,
                    seq_len=length,
                    d_model=d_model,
                    n_layers=n_layers,
                    n_heads=4,
                    n_kv_heads=2,
                    head_dim=d_model // 4,
                    d_ff=d_model * 2,
                    kv_lora_rank=max(8, d_model // 4),
                    q_lora_rank=max(8, d_model // 4),
                    rope_head_dim=max(4, d_model // 8),
                    chunk_size=min(16, length),
                )
                audit = audit_model_cost(cfg, seq_len=length)
                model = build_model(cfg).to(dev).eval()
                tokens = torch.randint(0, cfg.vocab_size, (batch_size, length), device=dev)
                with torch.no_grad():
                    timing = measure_latency_ms(
                        lambda m=model, t=tokens: m(t, collect_telemetry=False),
                        warmup_steps=warmup,
                        measure_steps=steps,
                        device=dev,
                    )
                kv_bpt = float(audit["kv_or_state_bytes_per_token"])
                rec_bytes = float(audit["fixed_state_bytes"])
                if rec_bytes > 0.0 and kv_bpt == 0.0:
                    regime = "O(1)_state"
                elif rec_bytes > 0.0 and kv_bpt > 0.0:
                    regime = "hybrid_kv_and_state"
                else:
                    regime = "O(T)_kv_cache"
                rows.append(
                    {
                        "preset": preset,
                        "seq_len": int(length),
                        "prefill_ms": float(timing["mean_ms"]),
                        "median_ms": float(timing["median_ms"]),
                        "p95_ms": float(timing["p95_ms"]),
                        "std_ms": float(timing["std_ms"]),
                        "tok_per_s": float((batch_size * length) / max(timing["mean_ms"] / 1000.0, 1e-12)),
                        "flops_per_token": float(audit["flops_per_token"]),
                        "kv_bytes_per_token": kv_bpt,
                        "kv_or_state_bytes_per_token": kv_bpt,
                        "total_kv_bytes_at_seq_len": kv_bpt * int(length),
                        "recurrent_state_bytes": rec_bytes,
                        "scaling_regime": regime,
                    }
                )
    return {
        "schema": "tinyarch-lab-bench-context-scaling-v1",
        "environment": collect_environment(device),
        "device": str(dev),
        "seed": int(seed),
        "warmup": int(warmup),
        "steps": int(steps),
        "presets": list(presets),
        "lengths": [int(length) for length in lengths],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", default=list(DEFAULT_PRESETS))
    parser.add_argument("--lengths", nargs="+", type=int, default=list(DEFAULT_LENGTHS))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fast", action="store_true", help="Compact CPU smoke sweep")
    args = parser.parse_args()

    presets = (
        ("dense_gqa", "mla", "gdn") if args.fast and args.presets == list(DEFAULT_PRESETS) else tuple(args.presets)
    )
    lengths = (16, 32) if args.fast and args.lengths == list(DEFAULT_LENGTHS) else tuple(args.lengths)
    steps = 1 if args.fast and args.steps == 3 else args.steps
    print(
        json.dumps(
            run_context_scaling(
                presets,
                lengths,
                batch_size=args.batch_size,
                warmup=args.warmup,
                steps=steps,
                device=args.device,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
