"""Example 02: Calibrate candidate architectures to dense_gqa under matched FLOPs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab import audit_model_cost, get_preset  # noqa: E402
from tinyarch_lab.protocol.calibrate import admit_config, calibrate_to_anchor  # noqa: E402
from tinyarch_lab.protocol.spec import Protocol  # noqa: E402


def run_example(*, candidates: tuple[str, ...] = ("gdn", "mla", "loop_prc")) -> dict[str, object]:
    """Calibrate candidate FFN widths to match dense_gqa within +/-1% FLOPs/token."""
    protocol = Protocol(
        name="example-isoflop-v1",
        version="1",
        seq_len=16,
        vocab_size=259,
        global_batch_tokens=256,
        total_tokens=4096,
        precision="fp32",
        preflight_flops_tol=0.01,
    )
    anchor = get_preset(
        "dense_gqa",
        vocab_size=protocol.vocab_size,
        seq_len=protocol.seq_len,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=160,
    )
    anchor_audit = audit_model_cost(anchor, optimizer_step_tokens=protocol.global_batch_tokens)
    anchor_flops = float(anchor_audit["flops_per_token"])

    rows: list[dict[str, object]] = []
    for name in candidates:
        base_cfg = get_preset(
            name,
            vocab_size=protocol.vocab_size,
            seq_len=protocol.seq_len,
            d_model=64,
            n_layers=3,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
        )
        calibrated, cal_info = calibrate_to_anchor(
            base_cfg,
            anchor_flops,
            tolerance=protocol.preflight_flops_tol,
            step=8,
            min_mult=1.0,
            max_mult=2.0,
            optimizer_step_tokens=protocol.global_batch_tokens,
        )
        admitted = admit_config(calibrated, anchor_flops, protocol)
        rows.append(
            {
                "preset": name,
                "calibrated_d_ff": calibrated.d_ff,
                "calibrated_moe_expert_dim": calibrated.moe_expert_dim,
                "rel_flops_error": float(admitted["rel_error"]),
                "matched_calibration": bool(cal_info["matched"]),
                "admitted": bool(admitted["admitted"]),
                "fingerprint": calibrated.fingerprint,
            }
        )
    return {
        "anchor": anchor.name,
        "anchor_flops_per_token": anchor_flops,
        "candidates": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", default=["gdn", "mla", "loop_prc"])
    args = parser.parse_args()
    print(json.dumps(run_example(candidates=tuple(args.candidates)), indent=2))


if __name__ == "__main__":
    main()
