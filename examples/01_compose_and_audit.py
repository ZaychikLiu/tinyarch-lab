"""Example 01: Compose a 5-axis LMConfig, build ModularLM, and audit FLOPs/roles."""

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

from tinyarch_lab import LMConfig, ModularLM, audit_model_cost  # noqa: E402


def run_example(*, seq_len: int = 32, d_model: int = 64) -> dict[str, object]:
    """Compose a hybrid linear+residual config, build ModularLM, and run a cost audit."""
    cfg = LMConfig(
        name="custom_gdn_attnres",
        family="hybrid",
        vocab_size=259,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=d_model // 4,
        d_ff=d_model * 2,
        mixer="gdn",
        pe="nope",
        residual="block_attnres",
        norm="rmsnorm",
        ffn="swiglu",
        attnres_blocks=2,
        hybrid_global_every=4,
        hybrid_global_mixer="gqa",
        hybrid_global_pe="rope",
    )
    model = ModularLM(cfg).eval()
    audit = audit_model_cost(cfg, seq_len=seq_len)
    roles = {role: sum(p.numel() for p in params) for role, params in model.parameter_groups_by_role().items()}
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits = model(tokens)["logits"]
    return {
        "fingerprint": cfg.fingerprint,
        "params": model.count_params(),
        "flops_per_token": int(audit["flops_per_token"]),
        "kv_or_state_bytes_per_token": float(audit["kv_or_state_bytes_per_token"]),
        "unknown_ops": audit["unknown_ops"],
        "role_params": roles,
        "logits_shape": list(logits.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(run_example(seq_len=args.seq_len, d_model=args.d_model), indent=2))


if __name__ == "__main__":
    main()
