"""Example 04: Run MonitorSuite specialist probes and LogitLens layer diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab import MonitorSuite, build_model, get_preset, probe_logit_lens  # noqa: E402


def run_example(*, preset: str = "attnres") -> dict[str, object]:
    """Collect MoE/loop/depth/mixer telemetry via MonitorSuite plus LogitLens trajectory."""
    torch.manual_seed(42)
    cfg = get_preset(
        preset, vocab_size=128, seq_len=16, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    model = build_model(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))

    with MonitorSuite(model, components=("depth_residual", "mixers", "loop")) as suite:
        with torch.no_grad():
            model(tokens, collect_telemetry=True)
        monitor_summary = suite.summarize()
        health_alerts = suite.evaluate(step=1)

    lens_report = probe_logit_lens(model, tokens[:1], top_k=3)
    return {
        "preset": preset,
        "monitor_metric_count": len(monitor_summary),
        "monitor_sample_keys": sorted(monitor_summary.keys())[:8],
        "health_alerts": health_alerts,
        "logit_lens_slots": lens_report["num_slots"],
        "final_slot_kl_to_final": float(lens_report["final_slot_kl_to_final"]),
        "final_slot_top1_matches_final": float(lens_report["final_slot_top1_matches_final"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="attnres")
    args = parser.parse_args()
    print(json.dumps(run_example(preset=args.preset), indent=2))


if __name__ == "__main__":
    main()
