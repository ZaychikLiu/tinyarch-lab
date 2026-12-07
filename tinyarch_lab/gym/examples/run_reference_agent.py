#!/usr/bin/env python3
"""Deterministic zero-API-key reference agent for verifying the TinyArch Lab Arena loop."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tinyarch_lab.gym.client import GymClient


def _load_client() -> tuple[GymClient, str]:
    cred_file = os.environ.get("TINYARCH_GYM_CREDENTIAL_FILE")
    if cred_file and Path(cred_file).is_file():
        cred = json.loads(Path(cred_file).read_text(encoding="utf-8"))
        return GymClient(cred["endpoint"], auth_token=cred["token"]), str(cred.get("profile", "micro_synthetic"))
    endpoint = os.environ["TINYARCH_GYM_ENDPOINT"]
    token = os.environ.get("TINYARCH_GYM_TOKEN")
    profile = os.environ.get("TINYARCH_GYM_PROFILE", "micro_synthetic")
    return GymClient(endpoint, auth_token=token), profile


def main() -> int:
    client, profile_name = _load_client()
    space = client.describe_space()
    _ = client.get_resources()
    _ = client.read_reference("instruction")
    prof = space["execution_profiles"][profile_name]
    seq_len = int(prof["seq_len"])
    vocab_size = int(prof["vocab_size"])
    prec = str(prof["precision"])
    steps = min(int(prof["default_steps"]), 2 if profile_name == "micro_synthetic" else int(prof["default_steps"]))

    base_overrides: dict[str, Any] = {
        "d_model": 64 if profile_name == "micro_synthetic" else 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16 if profile_name == "micro_synthetic" else 32,
        "n_layers": 4,
        "d_ff": 176 if profile_name == "micro_synthetic" else 352,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "precision_sim": prec,
    }

    candidates = [
        ("dense_gqa", 42, "Baseline anchor seed 42"),
        ("dense_gqa", 43, "Baseline anchor seed 43 for noise floor"),
        ("attnres_canon_abcd", 42, "Test grouped AttnRes + Canon ABCD filters at matched FLOPs"),
        ("gdn", 42, "Test Gated DeltaNet linear mixer at matched FLOPs"),
    ]

    anchor_ids: list[str] = []
    completed: list[dict[str, Any]] = []
    for idx, (preset, seed, hypothesis) in enumerate(candidates, 1):
        quote = client.quote_experiment(preset=preset, config=base_overrides, profile=profile_name, target_step=steps)
        if not quote["fits_budget"]:
            continue
        job = client.run_experiment(
            idempotency_key=f"ref-round-{idx}-{preset}-{seed}",
            preset=preset,
            config=base_overrides,
            profile=profile_name,
            target_step=steps,
            seed=seed,
            hypothesis=hypothesis,
        )
        if job["status"] == "completed":
            completed.append(job)
            if preset == "dense_gqa":
                anchor_ids.append(job["job_id"])

    if not completed:
        raise RuntimeError("Reference agent failed to complete any experiment")

    winner = min(completed, key=lambda j: float(j["metrics"]["dev_bpb"]))
    submission = client.finalize(
        winner_job_id=winner["job_id"],
        baseline_job_ids=anchor_ids,
        human_involvement="L1",
        llms=[],
        frameworks=["TinyArch Lab Reference Agent"],
        novelty_summary=f"Selected {winner['preset']} (dev_bpb={winner['metrics']['dev_bpb']:.4f}) over {len(completed)} calibrated runs.",
    )
    print(json.dumps({"submission_id": submission["submission_id"], "winner_job_id": winner["job_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
