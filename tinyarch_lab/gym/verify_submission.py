"""Offline strict verifier for Arena submissions, trajectories, and entry cards."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tinyarch_lab.audit_run import digest
from tinyarch_lab.checks.public import scan_text
from tinyarch_lab.export_run import _portable

from .arena import SUPPORTED_CARD_SCHEMA, SUPPORTED_SUBMISSION_SCHEMA, SUPPORTED_TRAJECTORY_SCHEMA
from .packaging import verify_evidence


def _verify_sealed_digest(doc: Mapping[str, Any], label: str) -> None:
    if "record_fingerprint" not in doc:
        raise ValueError(f"{label} missing record_fingerprint")
    payload = dict(doc)
    seal = payload.pop("record_fingerprint")
    if seal != digest(payload):
        raise ValueError(f"{label} record_fingerprint mismatch")


def _verify_trajectory(traj: Mapping[str, Any]) -> dict[str, Any]:
    if traj.get("schema") != SUPPORTED_TRAJECTORY_SCHEMA:
        raise ValueError(f"Unsupported trajectory schema: {traj.get('schema')!r}")
    _verify_sealed_digest(traj, "trajectory")
    _portable(dict(traj))
    rounds = traj.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Trajectory requires a nonempty rounds list")
    prev_cum = -1
    winner_found = False
    winner_id = traj.get("winner_job_id")
    for idx, rnd in enumerate(rounds, 1):
        if not isinstance(rnd, Mapping):
            raise ValueError(f"Round {idx} must be an object")
        if rnd.get("round") != idx:
            raise ValueError(f"Round index mismatch at position {idx}")
        cum = rnd.get("cumulative_flops")
        if isinstance(cum, bool) or not isinstance(cum, int) or cum < prev_cum:
            raise ValueError(f"Round {idx} cumulative_flops must be non-decreasing integer")
        prev_cum = cum
        bpb = rnd.get("dev_bpb")
        if bpb is not None and (
            isinstance(bpb, bool) or not isinstance(bpb, (int, float)) or not math.isfinite(bpb) or bpb <= 0
        ):
            raise ValueError(f"Round {idx} dev_bpb must be finite and > 0")
        if rnd.get("job_id") == winner_id:
            winner_found = True
    if not winner_found:
        raise ValueError("Trajectory winner_job_id not found in rounds")
    if traj.get("human_involvement") not in ("L0", "L1", "L2", "L3"):
        raise ValueError("Invalid human_involvement taxonomy level")
    return {
        "schema": traj["schema"],
        "id": traj["id"],
        "rounds": len(rounds),
        "winner_job_id": winner_id,
        "winner_preset": traj.get("winner_preset"),
        "winner_dev_bpb": traj.get("winner_dev_bpb"),
        "total_search_flops": prev_cum,
    }


def _verify_card(card: Mapping[str, Any]) -> dict[str, Any]:
    if card.get("schema") != SUPPORTED_CARD_SCHEMA:
        raise ValueError(f"Unsupported Arena card schema: {card.get('schema')!r}")
    _verify_sealed_digest(card, "card")
    _portable(dict(card))
    if card.get("humanInvolvement") not in ("L0", "L1", "L2", "L3"):
        raise ValueError("Invalid card humanInvolvement level")
    vm = card.get("verificationMetrics")
    if not isinstance(vm, Mapping):
        raise ValueError("Card missing verificationMetrics")
    dev_bpb = vm.get("dev_bpb")
    if isinstance(dev_bpb, bool) or not isinstance(dev_bpb, (int, float)) or not math.isfinite(dev_bpb) or dev_bpb <= 0:
        raise ValueError("Card verificationMetrics.dev_bpb must be positive finite")
    return {
        "schema": card["schema"],
        "id": card["id"],
        "methodId": card.get("methodId"),
        "tier": card.get("tier"),
        "humanInvolvement": card.get("humanInvolvement"),
        "dev_bpb": float(dev_bpb),
    }


def verify_submission_file(path: str | Path, *, secret_key: str | None = None) -> dict[str, Any]:
    """Verify an exported Arena submission bundle, trajectory, or card file."""
    target = Path(path)
    raw = target.read_text(encoding="utf-8")
    if scan_text(raw):
        raise ValueError(f"Public hygiene scan failed for {target.name}")
    doc = json.loads(raw)
    if not isinstance(doc, Mapping):
        raise ValueError("Submission artifact must be a JSON object")

    schema = doc.get("schema")
    if not schema and isinstance(doc.get("payload"), Mapping):
        schema = doc["payload"].get("schema")

    hmac_verified: bool | None = None
    if "payload" in doc and "signature" in doc:
        if secret_key is not None:
            hmac_verified = verify_evidence(dict(doc), secret_key, expected_schema=SUPPORTED_SUBMISSION_SCHEMA)
            if not hmac_verified:
                raise ValueError("Submission bundle HMAC verification failed")
        payload = doc["payload"]
    else:
        payload = doc

    schema = payload.get("schema")
    if schema == SUPPORTED_SUBMISSION_SCHEMA:
        card_summary = _verify_card(payload["card"])
        traj_summary = _verify_trajectory(payload["trajectory"])
        return {
            "passed": True,
            "kind": "submission_bundle",
            "schema": SUPPORTED_SUBMISSION_SCHEMA,
            "hmac_verified": hmac_verified,
            "card": card_summary,
            "trajectory": traj_summary,
        }
    if schema == SUPPORTED_TRAJECTORY_SCHEMA:
        return {
            "passed": True,
            "kind": "trajectory",
            "schema": SUPPORTED_TRAJECTORY_SCHEMA,
            "hmac_verified": hmac_verified,
            "trajectory": _verify_trajectory(payload),
        }
    if schema == SUPPORTED_CARD_SCHEMA:
        return {
            "passed": True,
            "kind": "card",
            "schema": SUPPORTED_CARD_SCHEMA,
            "hmac_verified": hmac_verified,
            "card": _verify_card(payload),
        }
    raise ValueError(f"Unknown Arena submission schema: {schema!r}")
