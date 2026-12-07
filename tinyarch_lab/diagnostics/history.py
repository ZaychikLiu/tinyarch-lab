"""Read trainer observations in their original order, preserving sampling gaps."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _reject_constant(_):
    raise ValueError("Non-finite JSON number")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _unique_dict(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_object(data: str | bytes | bytearray) -> dict[str, Any]:
    value = json.loads(data, parse_constant=_reject_constant, parse_float=_finite_float, object_pairs_hook=_unique_dict)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def read_optional(directory: Path, name: str) -> dict[str, Any]:
    try:
        return parse_object((directory / name).read_bytes())
    except FileNotFoundError:
        return {}


def resolve_directory(run_dir: str | Path, rank: int | None = None) -> tuple[Path, list[int]]:
    directory = Path(run_dir)
    if not directory.is_dir():
        raise ValueError("Run directory is missing")
    if rank is not None and (type(rank) is not int or rank < 0):
        raise ValueError("Invalid rank")

    def evidence_exists(path):
        return (path / "metrics.jsonl").is_file() or (path / "run_status.json").is_file()

    rank_dirs = {int(p.name[5:]): p for p in directory.glob("rank-*") if p.name[5:].isdigit() and evidence_exists(p)}
    own_rank = int(directory.name[5:]) if directory.name.startswith("rank-") and directory.name[5:].isdigit() else 0
    # A root status can serve all rank subdirectories. Prefer a rank's local
    # metrics over that shared status on default selection.
    root_log = (directory / "metrics.jsonl").is_file()
    if root_log or (not rank_dirs and evidence_exists(directory)):
        rank_dirs.setdefault(own_rank, directory)
    ranks = sorted(rank_dirs)
    if rank is None and root_log:
        return directory, ranks
    selected = 0 if rank is None else rank
    if rank is None and directory.name.startswith("rank-") and own_rank in rank_dirs:
        selected = own_rank
    if selected in rank_dirs:
        return rank_dirs[selected], ranks
    raise ValueError("No metrics for selected rank")


def read_events(directory: Path, *, sealed: bool) -> tuple[list[dict[str, Any]], bool]:
    events = []
    previous = None
    incomplete_tail = False
    with (directory / "metrics.jsonl").open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = parse_object(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not sealed and not line.endswith(b"\n") and not stream.peek(1):
                    incomplete_tail = True
                    break
                raise ValueError(f"Malformed metrics row at line {line_no}") from exc
            step = event.get("step")
            if type(step) is not int or step < 0 or (previous is not None and step <= previous):
                raise ValueError(f"Expected strictly increasing integer step at line {line_no}")
            previous = step
            events.append(event)
    return events, incomplete_tail


def iter_run_steps(run_dir: str | Path, *, rank: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read one rank only. A final interrupted write is recoverable on an open run."""
    directory, ranks = resolve_directory(run_dir, rank)
    status = read_artifact(Path(run_dir), directory, "run_status.json")
    return read_rank_steps(directory, ranks, status)


def read_artifact(root: Path, directory: Path, name: str) -> dict[str, Any]:
    if directory != root and not (directory / name).exists():
        return read_optional(root, name)
    return read_optional(directory, name)


def read_rank_steps(
    directory: Path, ranks: list[int], status: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sealed = status.get("status") not in (None, "running", "paused", "incomplete")
    events: list[dict[str, Any]]
    if status.get("status") == "failed" and not (directory / "metrics.jsonl").exists():
        events, incomplete_tail = [], False
    else:
        events, incomplete_tail = read_events(directory, sealed=sealed)
    return events, {
        "ranks_found": ranks,
        "incomplete_tail": incomplete_tail,
        "first_step": events[0]["step"] if events else None,
        "last_step": events[-1]["step"] if events else None,
        "event_count": len(events),
        "telemetry_count": sum(isinstance(e.get("telemetry"), dict) and bool(e["telemetry"]) for e in events),
    }


def _labels(source, key):
    labels = source.get(key) or []
    if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
        raise ValueError("Invalid health alert labels")
    return labels


def to_health_history(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize legacy and nested trainer rows for MDS-6 and the fairness ledger."""
    from tinyarch_lab.protocol.fairness import _CRITICAL_ALERTS

    rows = []
    for event in events:
        telemetry = event.get("telemetry", {})
        if not isinstance(telemetry, dict):
            raise ValueError("Expected telemetry object")
        forensics = (event.get("spike_forensics", {}), telemetry.get("spike_forensics", {}))
        if not all(isinstance(f, dict) for f in forensics):
            raise ValueError("Expected spike_forensics object")
        sources = (event, telemetry, *forensics)

        def first(
            key: str,
            default: Any = None,
            *,
            _sources: tuple[Mapping[str, Any], ...] = sources,
        ) -> Any:
            return next((s[key] for s in _sources if s.get(key) is not None), default)

        alerts = {label for s in sources for label in _labels(s, "alerts")}
        critical = {label for s in sources for label in _labels(s, "critical_alerts")}
        critical.update(alerts.intersection(_CRITICAL_ALERTS))
        row = {k: v for source in reversed(sources) for k, v in source.items() if type(v) in (int, float, bool)}
        row.update(
            step=event["step"],
            loss=first("train_loss", first("loss")),
            lr=first("lr"),
            grad_norm=first("grad_norm"),
            pre_clip_grad_norm=first("pre_clip_grad_norm", first("grad_norm")),
            root_cause=first("root_cause"),
            alerts=sorted(alerts | critical),
            critical_alerts=sorted(critical),
            telemetry=telemetry,
        )
        for key in ("spike_detected", "benign"):
            values = [s[key] for s in sources if s.get(key) is not None]
            if any(type(v) is not bool for v in values):
                raise ValueError("Invalid forensic flag")
            row[key] = any(values) if values else None
        logits = [s["max_attn_logit"] for s in sources if type(s.get("max_attn_logit")) in (int, float)]
        row["max_attn_logit"] = max(logits, default=None)
        for key in ("loss", "grad_norm", "pre_clip_grad_norm", "lr"):
            if row[key] is not None and type(row[key]) not in (int, float):
                raise ValueError("Invalid health metric type")
        causes = [s["root_cause"] for s in sources if s.get("root_cause") is not None]
        if any(not isinstance(c, str) for c in causes):
            raise ValueError("Invalid forensic root cause")
        row["root_cause"] = next((c for c in causes if c != "healthy"), first("root_cause"))
        rows.append(row)
    return rows
