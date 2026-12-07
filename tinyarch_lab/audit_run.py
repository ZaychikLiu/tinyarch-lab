"""Read-only reconciliation of trainer artifacts against independently traced costs."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tinyarch_lab.core.digest import digest
from tinyarch_lab.diagnostics.history import parse_object

AUDIT_SCHEMAS = frozenset({"tinyarch-lab-run-audit-v1", "tinyarch-lab-audit-v1"})


def normalize_audit_record(record: dict) -> dict:
    """Normalize run-audit schema aliases ('tinyarch-lab-audit-v1' <-> 'tinyarch-lab-run-audit-v1')."""
    if not isinstance(record, dict):
        return record
    out = dict(record)
    schema = out.get("schema") or out.get("schema_version")
    if schema in AUDIT_SCHEMAS and "checks" in out and "artifact_fingerprint" in out:
        out["schema"] = "tinyarch-lab-run-audit-v1"
        out.pop("schema_version", None)
    return out


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    return parse_object(Path(path).read_bytes())


def stable_cost(cost: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in cost.items() if key != "elapsed_seconds"}


def _consistent_bpb(metrics):
    tokens, byte_count = metrics["num_tokens"], metrics["num_bytes"]
    loss, bpb = metrics["val_loss"], metrics["val_bpb"]
    return (
        type(tokens) is int
        and tokens > 0
        and all(type(value) in (int, float) for value in (byte_count, loss, bpb))
        and byte_count > 0
        and loss >= 0
        and bpb >= 0
        and math.isclose(bpb, loss * tokens / (math.log(2) * byte_count), rel_tol=1e-6)
    )


def sample_training_step(step: int, final_step: int, schedule: Mapping[str, int]) -> bool:
    return step == final_step or any(
        cadence and step % cadence == 0
        for cadence in (
            schedule["log_every"],
            schedule["eval_every"],
            schedule["save_every"],
            schedule["telemetry_every"],
        )
    )


def valid_training_journal(
    events: Sequence[Mapping[str, Any]],
    end_step: int,
    final_step: int,
    schedule: Mapping[str, int] | None,
    tokens_per_step: int,
    step_cost: float,
) -> bool:
    """Check sampled rows and the contiguous accounting carried by those rows."""
    legacy_through = end_step
    if schedule is not None:
        if (
            set(schedule) != {"version", "legacy_through", "log_every", "eval_every", "save_every", "telemetry_every"}
            or any(type(value) is not int or value < 0 for value in schedule.values())
            or schedule["version"] != 1
            or not schedule["log_every"]
            or not schedule["eval_every"]
            or schedule["legacy_through"] > end_step
        ):
            return False
        legacy_through = schedule["legacy_through"]
    expected = [
        step for step in range(1, end_step + 1) if schedule is None or sample_training_step(step, final_step, schedule)
    ]
    if [e["step"] for e in events] != expected or any(type(e["step"]) is not int for e in events):
        return False
    previous = 0
    for event in events:
        step = event["step"]
        if not math.isclose(event["cumulative_flops"], step * step_cost, rel_tol=0.02):
            return False
        if "tokens" in event and (type(event["tokens"]) is not int or event["tokens"] != step * tokens_per_step):
            return False
        if step > legacy_through:
            if type(event.get("tokens")) is not int:
                return False
            accounting = event["accounting"]
            if len(accounting) != step - previous:
                return False
            for accounted_step, accounted in enumerate(accounting, previous + 1):
                if (
                    type(accounted["step"]) is not int
                    or accounted["step"] != accounted_step
                    or type(accounted["tokens"]) is not int
                    or accounted["tokens"] != accounted_step * tokens_per_step
                    or not math.isclose(accounted["cumulative_flops"], accounted_step * step_cost, rel_tol=1e-9)
                ):
                    return False
            if accounting[-1]["cumulative_flops"] != event["cumulative_flops"]:
                return False
        previous = step
    return previous == end_step


def audit_run(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Return a portable report; failures use fixed codes, never input text or paths."""
    from tinyarch_lab.export_run import _cost_proof_matches
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    root = Path(run_dir)
    errors: list[str] = []
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {
        "schema": "tinyarch-lab-run-audit-v1",
        "passed": False,
        "errors": errors,
        "checks": checks,
    }

    def test(name: str, value: Any) -> None:
        checks[name] = bool(value)
        if not value:
            errors.append(name)

    try:
        p, status, budget, final = [
            read_json(root / name) for name in ("provenance.json", "run_status.json", "budget.json", "bpb_final.json")
        ]
        events = [
            parse_object(line)
            for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        config = LMConfig.from_dict(p["config"])
        protocol = p["protocol"]
        tokens_per_step = protocol["batch_size"] * protocol["grad_accum"] * protocol["world_size"] * config.seq_len
        proof = stable_cost(audit_model_cost(config, optimizer_step_tokens=tokens_per_step))
        opt_name = budget.get("optimizer", "adamw")
        if not isinstance(opt_name, str) or opt_name not in OPTIMIZER_COST_KEYS:
            raise ValueError("Unknown optimizer")
        cost_key = OPTIMIZER_COST_KEYS[opt_name]
        expected_step_cost = proof["flops_per_token_by_optimizer"][cost_key] * tokens_per_step
        step = budget["step"]
        test("complete", status["status"] == "complete" and step == protocol["steps"])
        valid_steps = (
            type(step) is int
            and step > 0
            and type(protocol["steps"]) is int
            and type(status["step"]) is int
            and valid_training_journal(
                events, step, protocol["steps"], p.get("journal_schedule"), tokens_per_step, expected_step_cost
            )
        )
        test("steps", valid_steps)
        test(
            "tokens",
            type(budget["tokens"]) is int
            and type(status.get("tokens")) is int
            and budget["tokens"] == step * tokens_per_step == status["tokens"]
            and all(
                "tokens" not in e or (type(e["tokens"]) is int and e["tokens"] == e["step"] * tokens_per_step)
                for e in events
            ),
        )
        test("config_fingerprint", p["model_hash"] == config.fingerprint == protocol["model_hash"])
        test(
            "protocol_fingerprint",
            p["protocol_hash"] == hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
        )
        source_hash = method_source_fingerprint(config)
        protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        test("source_fingerprint", p["source_fingerprint"] == source_hash)
        protocol_opt = protocol.get("optimizer", "adamw")
        opt_valid = (
            "optimizer" in budget
            and isinstance(budget["optimizer"], str)
            and budget["optimizer"] in OPTIMIZER_COST_KEYS
            and protocol_opt == opt_name
        )
        test("preflight_proof", _cost_proof_matches(stable_cost(p["cost_audit"]), proof) and opt_valid)
        test("per_step_cost", math.isclose(budget["audited_flops_per_step"], expected_step_cost, rel_tol=1e-12))
        test(
            "cumulative_flops",
            all(abs(e["cumulative_flops"] / (e["step"] * expected_step_cost) - 1) <= 0.02 for e in events)
            and abs(budget["cumulative_flops"] / (step * expected_step_cost) - 1) <= 0.02
            and status.get("cumulative_flops") == budget["cumulative_flops"]
            and status["step"] == step,
        )
        test(
            "final_metrics",
            bool(events)
            and final == events[-1].get("validation")
            and _consistent_bpb(final)
            and all(_consistent_bpb(e["validation"]) for e in events if "validation" in e),
        )
        report.update(
            config_fingerprint=config.fingerprint,
            protocol_fingerprint=protocol_hash,
            source_fingerprint=source_hash,
            artifact_fingerprint=digest([p, status, budget, final, events]),
            cost_proof_fingerprint=digest(proof),
            steps=step if type(step) is int else None,
            tokens=budget["tokens"] if type(budget["tokens"]) is int else None,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ZeroDivisionError,
        RuntimeError,
        AttributeError,
        IndexError,
        OverflowError,
    ):
        errors.append("invalid_or_missing_artifacts")
    report["passed"] = not errors
    return report
