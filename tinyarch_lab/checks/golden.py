"""Exact CPU forward/backward regression hashes, scoped to the runtime version."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from tinyarch_lab.models.registry import PRESETS, build_model, get_preset


def _tensor_digest(tensors) -> str:
    digest = hashlib.sha256()
    for name, value in tensors:
        digest.update(name.encode())
        if value is None:
            digest.update(b"none")
            continue
        value = value.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def golden_snapshot(presets: Sequence[str] | None = None, *, seed: int = 2026) -> dict[str, Any]:
    """Hash all canonical presets by default while preserving caller RNG/threads."""
    names = sorted(PRESETS if presets is None else presets)
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    records = {}
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), torch.inference_mode(False):
            for name in names:
                torch.manual_seed(seed)
                config = get_preset(
                    name,
                    vocab_size=32,
                    seq_len=7,
                    d_model=16,
                    n_layers=4,
                    head_dim=4,
                    d_ff=24,
                    kv_lora_rank=8,
                    q_lora_rank=8,
                    rope_head_dim=2,
                    moe_num_experts=4,
                    moe_top_k=2,
                    moe_expert_dim=8,
                    moe_latent_dim=8,
                    engram_table_size=31,
                    engram_dim=4,
                    sparse_block_size=2,
                    sparse_topk=2,
                    window_size=3,
                    dsa_indexer_heads=2,
                    dsa_indexer_dim=4,
                    chunk_size=3,
                    loop_repeats=2,
                )
                model = build_model(config).train()
                ids = torch.randint(0, config.vocab_size, (2, config.seq_len))
                output = model(ids, targets=ids.roll(-1, dims=1))
                loss = output["loss"]
                if not torch.isfinite(loss) or not torch.isfinite(output["logits"]).all():
                    raise ValueError(f"Nonfinite golden forward for {name}")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError(f"Nonfinite golden gradient for {name}")
                records[name] = {
                    "config_fingerprint": config.fingerprint,
                    "weights_sha256": _tensor_digest(model.named_parameters()),
                    "gradients_sha256": _tensor_digest((key, p.grad) for key, p in model.named_parameters()),
                    "loss_sha256": _tensor_digest([("loss", loss)]),
                    "logits_sha256": _tensor_digest([("logits", output["logits"])]),
                }
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    return {
        "schema": "tinyarch-lab-golden-v1",
        "torch_version": str(torch.__version__),
        "seed": seed,
        "presets": records,
    }


def check_golden(expected: Mapping[str, Any], *, presets: Sequence[str] | None = None) -> dict[str, Any]:
    if expected.get("schema") != "tinyarch-lab-golden-v1" or not expected.get("presets"):
        raise ValueError("Expected a nonempty golden snapshot")
    actual = golden_snapshot(expected["presets"] if presets is None else presets, seed=expected["seed"])
    mismatches = sorted(
        name for name in actual["presets"] if actual["presets"].get(name) != expected["presets"].get(name)
    )
    runtime_match = actual["torch_version"] == expected.get("torch_version")
    return {
        "schema": "tinyarch-lab-golden-check-v1",
        "passed": not mismatches and runtime_match,
        "runtime_match": runtime_match,
        "mismatches": mismatches,
        "actual": actual,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", help="Optional preset names (space or comma separated)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--check", type=Path, help="Verify against an expected golden snapshot JSON")
    parser.add_argument("--output", type=Path, help="Optional path to write JSON output")
    args = parser.parse_args(argv)

    presets = None
    if args.presets:
        presets = [name.strip() for item in args.presets for name in item.split(",") if name.strip()]

    if args.check is not None:
        expected = json.loads(args.check.read_text(encoding="utf-8"))
        result = check_golden(expected, presets=presets)
        exit_code = 0 if result["passed"] else 1
    else:
        result = golden_snapshot(presets, seed=args.seed)
        exit_code = 0

    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
