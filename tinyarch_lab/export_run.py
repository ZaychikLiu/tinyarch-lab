"""Immutable portable evidence records and cross-artifact verification."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeGuard

from tinyarch_lab.diagnostics.history import parse_object

from .audit_run import AUDIT_SCHEMAS, audit_run, digest, normalize_audit_record, read_json, stable_cost


def sealed(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {**payload, "record_fingerprint": digest(payload)}


def write_record(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(sealed(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def record(
    run_dir: str | os.PathLike[str],
    *,
    run_id: str,
    title: str,
    method_id: str,
    audit_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str] = "results/runs",
    tier: str | None = None,
) -> dict[str, Any]:
    """Freeze a verified run; T0 explicitly permits diagnostic/incomplete evidence."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", run_id):
        raise ValueError("Invalid run identifier")
    root = Path(run_dir)
    report = audit_run(root)
    supplied = read_json(audit_path)
    if normalize_audit_record(report) != normalize_audit_record(supplied):
        raise ValueError("Audit does not match current artifacts")
    provenance = read_json(root / "provenance.json")
    status = read_json(root / "run_status.json")
    if tier is not None and tier != provenance["tier"]:
        raise ValueError("Tier does not match provenance")
    if tier != "T0" and (not report["passed"] or status["status"] != "complete" or provenance["mode"] != "formal"):
        raise ValueError("Only explicit T0 records may contain diagnostic or incomplete runs")
    payload = dict(
        schema="tinyarch-lab-run-ledger-v1",
        id=run_id,
        title=title,
        method_id=method_id,
        tier=tier or provenance["tier"],
        status=status["status"],
        mode=provenance["mode"],
        config=provenance["config"],
        config_fingerprint=provenance["model_hash"],
        protocol=provenance["protocol"],
        protocol_kind="trainer",
        protocol_fingerprint=provenance["protocol_hash"],
        source_fingerprint=provenance["source_fingerprint"],
        audit=report,
        cost_proof=stable_cost(provenance["cost_audit"]),
    )
    for name, filename in (("budget", "budget.json"), ("metrics", "bpb_final.json")):
        if (root / filename).exists():
            payload[name] = read_json(root / filename)
    snapshot_files = ("provenance.json", "run_status.json", "budget.json", "bpb_final.json")
    if all((root / name).exists() for name in snapshot_files) and (root / "metrics.jsonl").exists():
        payload["artifact_snapshot"] = [read_json(root / name) for name in snapshot_files] + [
            [
                parse_object(line)
                for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        ]
    _portable(payload)
    write_record(Path(out_dir) / (run_id + ".json"), payload)
    return sealed(payload)


def _portable(value, raw_text=None):
    from tinyarch_lab.checks.public import scan_text

    encoded = raw_text if raw_text is not None else json.dumps(value, allow_nan=False, ensure_ascii=False)
    findings = scan_text(encoded)
    if findings:
        raise ValueError("Non-public content")

    # Identity fields are never part of public evidence contracts.
    def walk(item):
        if isinstance(item, dict):
            if set(item) & {"hostname", "username", "host", "machine", "cwd", "absolute_path"}:
                raise ValueError("Private identity field")
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(value)


_ERROR_CODE_BY_MESSAGE = {
    "Record changed": "record_changed",
    "Unknown or incomplete schema": "schema_invalid",
    "Empty methods": "schema_invalid",
    "Config mismatch": "config_mismatch",
    "Cost proof mismatch": "cost_proof_mismatch",
    "Anchor mismatch": "cost_proof_mismatch",
    "Source mismatch": "source_mismatch",
    "Protocol mismatch": "protocol_mismatch",
    "Benchmark mismatch": "benchmark_mismatch",
    "Metric mismatch": "benchmark_mismatch",
    "Unsafe reference": "audit_mismatch",
    "Audit link mismatch": "audit_mismatch",
    "Incomplete audit requires diagnostic disclosure": "audit_mismatch",
    "Embedded audit mismatch": "audit_mismatch",
    "Audit decision mismatch": "audit_mismatch",
    "Diagnostic admission mismatch": "audit_mismatch",
    "Snapshot mismatch": "audit_mismatch",
    "Snapshot provenance mismatch": "audit_mismatch",
    "Snapshot outcome mismatch": "audit_mismatch",
    "Run totals mismatch": "audit_mismatch",
    "Arena fingerprint mismatch": "arena_mismatch",
    "Arena disclosure mismatch": "arena_mismatch",
    "Scaling protocol mismatch": "scaling_mismatch",
    "Invalid throughput assumption": "scaling_mismatch",
    "Scaling budget mismatch": "scaling_mismatch",
    "Throughput ordering mismatch": "scaling_mismatch",
    "Cell budget mismatch": "scaling_mismatch",
    "Scaling cells mismatch": "scaling_mismatch",
    "Scaling contract mismatch": "scaling_mismatch",
}

_COST_PROOF_INVARIANT_KEYS = (
    "config_fingerprint",
    "seq_len",
    "batch_size",
    "optimizer_step_tokens",
    "params_total",
    "params_active",
    "params_dense_equiv",
    "weight_bytes",
    "kv_or_state_bytes_per_token",
    "fixed_state_bytes",
    "plugin_stages",
    "matrix_flops",
    "optimizer",
    "optimizer_flops",
    "zero_real_weight_allocation",
)


def _is_finite_real(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_MANDATORY_AUDIT_CHECKS = frozenset(
    {
        "complete",
        "steps",
        "tokens",
        "config_fingerprint",
        "protocol_fingerprint",
        "source_fingerprint",
        "preflight_proof",
        "per_step_cost",
        "cumulative_flops",
        "final_metrics",
    }
)


def _cost_proof_matches(proof: dict, actual: dict) -> bool:
    """Compare portable architectural and FLOPs invariants across PyTorch releases."""
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS

    if not isinstance(proof, dict) or not isinstance(actual, dict):
        return False
    if proof.get("zero_real_weight_allocation") is not True:
        return False
    if any(k not in proof or k not in actual or proof[k] != actual[k] for k in _COST_PROOF_INVARIANT_KEYS):
        return False
    opt_name = proof.get("optimizer")
    if not isinstance(opt_name, str):
        return False
    opt_cost_key = OPTIMIZER_COST_KEYS.get(opt_name, opt_name)
    p_opt_flops = proof.get("optimizer_flops_by_name")
    a_opt_flops = actual.get("optimizer_flops_by_name")
    if not isinstance(p_opt_flops, dict) or not isinstance(a_opt_flops, dict) or not p_opt_flops:
        return False
    if opt_cost_key not in p_opt_flops or opt_cost_key not in a_opt_flops:
        return False
    if p_opt_flops[opt_cost_key] != a_opt_flops[opt_cost_key] or p_opt_flops[opt_cost_key] != proof.get(
        "optimizer_flops"
    ):
        return False
    common_opt_keys = set(p_opt_flops) & set(a_opt_flops)
    if not common_opt_keys or any(p_opt_flops[name] != a_opt_flops[name] for name in common_opt_keys):
        return False
    for phase in ("forward", "backward"):
        p_sub, a_sub = proof.get(phase), actual.get(phase)
        if not isinstance(p_sub, dict) or not isinstance(a_sub, dict):
            return False
        if p_sub.get("matrix_flops") != a_sub.get("matrix_flops"):
            return False
    if proof.get("unknown_ops") != {} or actual.get("unknown_ops") != {}:
        return False
    for candidate in (proof, actual):
        act_bytes = candidate.get("activation_bytes")
        if not isinstance(act_bytes, int) or isinstance(act_bytes, bool) or act_bytes <= 0:
            return False
    for metric in ("theory_flops", "forward_flops", "backward_flops", "flops_per_token"):
        pv, av = proof.get(metric), actual.get(metric)
        if not (_is_finite_real(pv) and _is_finite_real(av) and math.isclose(pv, av, rel_tol=2e-2, abs_tol=0.0)):
            return False
    for metric in ("vector_flops", "algorithmic_flops_per_token", "sparse_discount_ratio"):
        if metric in proof or metric in actual:
            pv, av = proof.get(metric), actual.get(metric)
            if not (_is_finite_real(pv) and _is_finite_real(av) and math.isclose(pv, av, rel_tol=2e-2, abs_tol=0.0)):
                return False
    for map_key, scalar_key in (
        ("flops_per_token_by_optimizer", "flops_per_token"),
        ("algorithmic_flops_per_token_by_optimizer", "algorithmic_flops_per_token"),
    ):
        if map_key == "algorithmic_flops_per_token_by_optimizer" and map_key not in proof and map_key not in actual:
            continue
        p_by_opt, a_by_opt = proof.get(map_key), actual.get(map_key)
        if not isinstance(p_by_opt, dict) or not isinstance(a_by_opt, dict) or not p_by_opt:
            return False
        if opt_cost_key not in p_by_opt or opt_cost_key not in a_by_opt:
            return False
        if not (
            _is_finite_real(p_by_opt[opt_cost_key])
            and _is_finite_real(proof.get(scalar_key))
            and math.isclose(p_by_opt[opt_cost_key], proof[scalar_key], rel_tol=2e-2, abs_tol=0.0)
        ):
            return False
        common_keys = set(p_by_opt) & set(a_by_opt)
        if not common_keys or not all(
            _is_finite_real(p_by_opt[name])
            and _is_finite_real(a_by_opt[name])
            and math.isclose(p_by_opt[name], a_by_opt[name], rel_tol=2e-2, abs_tol=0.0)
            for name in common_keys
        ):
            return False
    return True


def _verify_method_entry_worker(task: tuple[dict, int, int, int, bool]):
    """Compute cost proof first, then source fingerprint, in an isolated worker."""
    import torch

    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.protocol.compute import audit_model_cost
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    torch.set_num_threads(1)
    cfg_dict, p_seq, p_batch, p_opt, need_source = task
    cfg = LMConfig.from_dict(cfg_dict)
    actual = stable_cost(audit_model_cost(cfg, seq_len=p_seq, batch_size=p_batch, optimizer_step_tokens=p_opt))
    src = method_source_fingerprint(cfg) if need_source else None
    return (
        (cfg.fingerprint, p_seq, p_batch, p_opt),
        actual,
        (cfg.fingerprint, min(cfg.seq_len, 2)),
        src,
    )


def check(root: str | os.PathLike[str] = ".", *, integrity_only: bool = False) -> dict[str, Any]:
    """Validate public ledgers; integrity_only skips live cost and source tracing."""
    import hashlib
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS
    from tinyarch_lab.protocol.spec import Protocol

    if not integrity_only:
        from tinyarch_lab.protocol.compute import audit_model_cost
        from tinyarch_lab.protocol.fingerprint import method_source_fingerprint
    root = Path(root)
    errors: list[str] = []
    checked: list[str] = []
    error_codes: dict[str, str] = {}
    shared_json: dict[Path, Any] = {}
    source_fingerprints: dict[Any, str] = {}
    cost_audits: dict[Any, Any] = {}
    shared_paths = {root / "website/src/data/benchmark_data.json", root / "results/methods/index.json"}

    def read_raw_json(path):
        raw = Path(path).read_text(encoding="utf-8")
        return parse_object(raw), raw

    def read_shared(path):
        if path not in shared_json:
            shared_json[path] = read_raw_json(path)
        return shared_json[path][0]

    paths = sorted(
        {
            path
            for pattern in (
                "results/runs/*.json",
                "results/methods/*.json",
                "results/arena/*.json",
                "evidence/audits/*.json",
                "evidence/costs/*.json",
                "configs/scaling/t3.json",
            )
            for path in root.glob(pattern)
        }
    )
    required = ("results/runs", "results/methods", "results/arena", "evidence/audits", "evidence/costs")
    if not (root / "configs/scaling/t3.json").is_file() or any(
        not list((root / directory).glob("*.json")) for directory in required
    ):
        errors.append("missing_public_artifacts")
    for path in paths:
        label = path.relative_to(root).as_posix()
        try:
            # Keep the cached index sealed for subsequent cross-artifact lookups.
            if path in shared_paths:
                read_shared(path)
                raw_item, raw_text = shared_json[path]
                item = dict(raw_item)
            else:
                item, raw_text = read_raw_json(path)
            _portable(item, raw_text=raw_text if ("\\u" not in raw_text and "\\/" not in raw_text) else None)
            seal = item.pop("record_fingerprint")
            if seal != digest(item):
                raise ValueError("Record changed")
            required_fields = {
                "tinyarch-lab-run-ledger-v1": (
                    "id",
                    "method_id",
                    "mode",
                    "tier",
                    "status",
                    "config",
                    "protocol",
                    "protocol_fingerprint",
                    "source_fingerprint",
                    "cost_proof",
                ),
                "tinyarch-lab-method-index-v1": ("methods",),
                "tinyarch-lab-arena-card-v1": ("id", "modelHash", "protocolHash", "humanInvolvement", "artifacts"),
                "tinyarch-lab-arena-card-v2": ("id", "modelHash", "protocolHash", "humanInvolvement", "artifacts"),
                "tinyarch-lab-benchmark-audit-v1": (
                    "id",
                    "passed",
                    "checks",
                    "config",
                    "metrics",
                    "protocol",
                    "tier",
                    "benchmark_section",
                    "benchmark_row_fingerprint",
                ),
                "tinyarch-lab-run-audit-v1": (
                    "passed",
                    "errors",
                    "checks",
                    "config_fingerprint",
                    "artifact_fingerprint",
                ),
                "tinyarch-lab-audit-v1": ("config", "config_fingerprint", "protocol", "protocol_fingerprint"),
                "tinyarch-lab-cost-proof-v1": (
                    "config",
                    "cost_proof",
                    "anchor_flops_per_token",
                    "benchmark_section",
                    "benchmark_row_fingerprint",
                    "metrics",
                    "tier",
                ),
                "tinyarch-lab-t3-scaling-v1": ("cells", "training_flops", "throughput_assumptions"),
            }
            schema_name = item.get("schema")
            if schema_name == "tinyarch-lab-audit-v1" and ("checks" in item or "artifact_fingerprint" in item):
                req_keys = required_fields["tinyarch-lab-run-audit-v1"]
            elif schema_name in required_fields:
                req_keys = required_fields[schema_name]
            else:
                raise ValueError("Unknown or incomplete schema")
            if (
                schema_name == "tinyarch-lab-audit-v1"
                and "checks" not in item
                and "cost_audit" not in item
                and "cost_proof" not in item
            ):
                raise ValueError("Unknown or incomplete schema")
            if any(k not in item for k in req_keys):
                raise ValueError("Unknown or incomplete schema")
            if schema_name == "tinyarch-lab-run-ledger-v1":
                if item.get("protocol_kind") == "trainer":
                    if "audit" not in item:
                        raise ValueError("Embedded audit mismatch")
                elif not all(
                    item.get(k)
                    for k in (
                        "audit_artifact",
                        "audit_fingerprint",
                        "benchmark_section",
                        "benchmark_row_fingerprint",
                        "metrics",
                    )
                ):
                    raise ValueError("Audit link mismatch")
            if schema_name == "tinyarch-lab-method-index-v1" and any(
                not {"id", "config", "cost_proof", "source_fingerprint", "protocol", "protocol_fingerprint"}
                <= set(entry)
                for entry in item["methods"]
            ):
                raise ValueError("Unknown or incomplete schema")
            entries = item.get("methods", [item])
            if not entries:
                raise ValueError("Empty methods")
            if not integrity_only and len(entries) >= 8:
                pending = {}
                for entry in entries:
                    if "config" not in entry:
                        continue
                    cfg_obj = LMConfig.from_dict(entry["config"])
                    if cfg_obj.fingerprint != entry.get("config_fingerprint"):
                        continue
                    proof = (
                        entry["cost_audit"]
                        if schema_name == "tinyarch-lab-audit-v1" and "cost_proof" not in entry
                        else entry.get("cost_proof")
                    )
                    if not isinstance(proof, dict):
                        continue
                    p_seq, p_batch, p_opt = (
                        proof.get("seq_len"),
                        proof.get("batch_size"),
                        proof.get("optimizer_step_tokens"),
                    )
                    if any(type(v) is not int or v < 1 for v in (p_seq, p_batch, p_opt)):
                        continue
                    cost_key = (cfg_obj.fingerprint, p_seq, p_batch, p_opt)
                    source_key = (cfg_obj.fingerprint, min(cfg_obj.seq_len, 2))
                    need_source = ("source_fingerprint" in entry) and (source_key not in source_fingerprints)
                    if (cost_key not in cost_audits or need_source) and cost_key not in pending:
                        op_counts = proof.get("op_counts")
                        weight = (
                            sum(v for v in op_counts.values() if isinstance(v, int))
                            if isinstance(op_counts, dict)
                            else 0
                        )
                        pending[cost_key] = (
                            weight,
                            (entry["config"], p_seq, p_batch, p_opt, "source_fingerprint" in entry),
                        )
                n_workers = min(8, os.cpu_count() or 1, len(pending))
                if not os.environ.get("PYTEST_XDIST_WORKER") and len(pending) >= 8 and n_workers > 1:
                    ordered_tasks = [
                        task for _, task in sorted(pending.values(), key=lambda item: item[0], reverse=True)
                    ]
                    with ProcessPoolExecutor(
                        max_workers=n_workers,
                        mp_context=multiprocessing.get_context("spawn"),
                    ) as pool:
                        for c_key, actual, s_key, src in pool.map(_verify_method_entry_worker, ordered_tasks):
                            cost_audits.setdefault(c_key, actual)
                            if src is not None:
                                source_fingerprints.setdefault(s_key, src)
            for entry in entries:
                if "config" in entry:
                    config = LMConfig.from_dict(entry["config"])
                    if config.fingerprint != entry["config_fingerprint"]:
                        raise ValueError("Config mismatch")
                    proof = (
                        entry["cost_audit"]
                        if schema_name == "tinyarch-lab-audit-v1" and "cost_proof" not in entry
                        else entry["cost_proof"]
                    )
                    if not isinstance(proof, dict):
                        raise ValueError("Cost proof mismatch")
                    p_seq = proof["seq_len"]
                    p_batch = proof["batch_size"]
                    p_opt = proof["optimizer_step_tokens"]
                    if any(type(v) is not int or v < 1 for v in (p_seq, p_batch, p_opt)) or p_seq != config.seq_len:
                        raise ValueError("Cost proof mismatch")
                    if integrity_only:
                        act_bytes = proof.get("activation_bytes")
                        m_flops = proof.get("matrix_flops")
                        f_flops = proof.get("forward_flops")
                        b_flops = proof.get("backward_flops")
                        o_flops = proof.get("optimizer_flops")
                        th_flops = proof.get("theory_flops")
                        fpt = proof.get("flops_per_token")
                        p_tot = proof.get("params_total")
                        p_act = proof.get("params_active")
                        if (
                            proof.get("zero_real_weight_allocation") is not True
                            or proof.get("unknown_ops") != {}
                            or not isinstance(act_bytes, int)
                            or isinstance(act_bytes, bool)
                            or act_bytes <= 0
                            or proof.get("config_fingerprint") != config.fingerprint
                            or not (_is_finite_real(m_flops) and m_flops > 0)
                            or not (_is_finite_real(f_flops) and f_flops > 0)
                            or not (_is_finite_real(b_flops) and b_flops >= 0)
                            or not (_is_finite_real(o_flops) and o_flops >= 0)
                            or not (_is_finite_real(fpt) and fpt > 0)
                            or not (
                                _is_finite_real(th_flops)
                                and math.isclose(
                                    th_flops,
                                    f_flops + b_flops + o_flops,
                                    rel_tol=1e-9,
                                    abs_tol=1e-9,
                                )
                            )
                            or type(p_tot) is not int
                            or type(p_act) is not int
                            or not (p_tot >= p_act > 0)
                        ):
                            raise ValueError("Cost proof mismatch")
                        if "source_fingerprint" in entry:
                            src_fp = entry.get("source_fingerprint")
                            if not isinstance(src_fp, str) or not re.fullmatch(
                                r"[0-9a-fA-F]{16}|[0-9a-fA-F]{64}", src_fp
                            ):
                                raise ValueError("Source mismatch")
                        elif schema_name != "tinyarch-lab-audit-v1":
                            raise ValueError("Source mismatch")
                    else:
                        cost_key = (config.fingerprint, p_seq, p_batch, p_opt)
                        if cost_key not in cost_audits:
                            cost_audits[cost_key] = stable_cost(
                                audit_model_cost(config, seq_len=p_seq, batch_size=p_batch, optimizer_step_tokens=p_opt)
                            )
                        actual = cost_audits[cost_key]
                        if not _cost_proof_matches(proof, actual):
                            raise ValueError("Cost proof mismatch")
                        # Trace costs first so lazy model imports cannot enter the source trace.
                        if "source_fingerprint" in entry:
                            source_key = (config.fingerprint, min(config.seq_len, 2))
                            if source_key not in source_fingerprints:
                                source_fingerprints[source_key] = method_source_fingerprint(config)
                            if entry["source_fingerprint"] != source_fingerprints[source_key]:
                                raise ValueError("Source mismatch")
                        elif schema_name != "tinyarch-lab-audit-v1":
                            raise ValueError("Source mismatch")
                if isinstance(entry.get("protocol"), dict):
                    proto_dict = entry["protocol"]
                    if entry.get("protocol_kind") == "trainer":
                        protocol_hash = hashlib.sha256(json.dumps(proto_dict, sort_keys=True).encode()).hexdigest()
                        if protocol_hash != entry["protocol_fingerprint"]:
                            raise ValueError("Protocol mismatch")
                        if "config" in entry:
                            bs = proto_dict.get("batch_size")
                            ga = proto_dict.get("grad_accum")
                            ws = proto_dict.get("world_size")
                            if any(type(v) is not int or v < 1 for v in (bs, ga, ws)):
                                raise ValueError("Protocol mismatch")
                            if (
                                bs * ga * ws * config.seq_len != p_opt
                                or proto_dict.get("model_hash") != config.fingerprint
                            ):
                                raise ValueError("Protocol mismatch")
                    else:
                        proto_obj = Protocol(**proto_dict)
                        if any(
                            type(getattr(proto_obj, f)) is not int or getattr(proto_obj, f) < 1
                            for f in ("seq_len", "vocab_size", "global_batch_tokens", "total_tokens")
                        ):
                            raise ValueError("Protocol mismatch")
                        if not (
                            _is_finite_real(proto_obj.lr)
                            and proto_obj.lr > 0
                            and _is_finite_real(proto_obj.weight_decay)
                            and proto_obj.weight_decay >= 0
                            and _is_finite_real(proto_obj.eps)
                            and proto_obj.eps > 0
                        ):
                            raise ValueError("Protocol mismatch")
                        if proto_obj.fingerprint != entry["protocol_fingerprint"]:
                            raise ValueError("Protocol mismatch")
                        if "config" in entry and (
                            proto_obj.seq_len != config.seq_len
                            or proto_obj.vocab_size != config.vocab_size
                            or proto_obj.precision != config.precision_sim
                        ):
                            raise ValueError("Protocol mismatch")
                if schema_name in ("tinyarch-lab-benchmark-audit-v1", "tinyarch-lab-cost-proof-v1"):
                    if not isinstance(entry.get("benchmark_section"), str) or not entry["benchmark_section"]:
                        raise ValueError("Benchmark mismatch")
                    if not isinstance(entry.get("metrics"), dict) or not entry["metrics"]:
                        raise ValueError("Metric mismatch")
                if entry.get("benchmark_section"):
                    if not isinstance(entry["benchmark_section"], str):
                        raise ValueError("Benchmark mismatch")
                    if not isinstance(entry.get("metrics"), dict) or not entry["metrics"]:
                        raise ValueError("Metric mismatch")
                    benchmark = read_shared(root / "website/src/data/benchmark_data.json")
                    if entry.get("tier") != benchmark[entry["benchmark_section"]]["tier"]:
                        raise ValueError("Benchmark mismatch")
                    row = next(
                        row
                        for row in benchmark[entry["benchmark_section"]]["results"]
                        if row["preset"] == entry["method_id"]
                    )
                    if entry["benchmark_row_fingerprint"] != digest(row):
                        raise ValueError("Benchmark mismatch")
                    if any(row[key] != value for key, value in entry["metrics"].items()):
                        raise ValueError("Metric mismatch")
            if "audit_artifact" in item:
                ref_raw = item["audit_artifact"]
                if not isinstance(ref_raw, str) or not ref_raw:
                    raise ValueError("Unsafe reference")
                reference = Path(ref_raw)
                if reference.is_absolute() or ".." in reference.parts:
                    raise ValueError("Unsafe reference")
                target = root / reference
                root_resolved = root.resolve()
                target_resolved = target.resolve()
                if target.is_symlink() or not target_resolved.is_relative_to(root_resolved):
                    raise ValueError("Unsafe reference")
                audit = read_json(target)
                if (
                    audit.pop("record_fingerprint") != digest(audit)
                    or audit.get("schema") != "tinyarch-lab-benchmark-audit-v1"
                    or audit.get("passed") is not True
                    or not all(
                        audit.get("checks", {}).get(k) is True
                        for k in ("cost", "protocol", "config", "benchmark_metrics")
                    )
                ):
                    raise ValueError("Audit link mismatch")
                if digest(audit) != item["audit_fingerprint"] or any(
                    audit[k] != item[k]
                    for k in (
                        "tier",
                        "id",
                        "method_id",
                        "benchmark_section",
                        "benchmark_row_fingerprint",
                        "config_fingerprint",
                        "protocol_fingerprint",
                        "source_fingerprint",
                        "cost_proof",
                        "metrics",
                    )
                ):
                    raise ValueError("Audit link mismatch")
            if "audit" in item:
                audit = item["audit"]
                if "artifact_fingerprint" not in audit:
                    if item["tier"] != "T0" or audit["passed"] or not audit["errors"]:
                        raise ValueError("Incomplete audit requires diagnostic disclosure")
                else:
                    if any(
                        audit[key] != item[key]
                        for key in ("config_fingerprint", "protocol_fingerprint", "source_fingerprint")
                    ) or audit["cost_proof_fingerprint"] != digest(item["cost_proof"]):
                        raise ValueError("Embedded audit mismatch")
                    checks = audit.get("checks")
                    if (
                        type(audit.get("passed")) is not bool
                        or not isinstance(checks, dict)
                        or not checks
                        or not _MANDATORY_AUDIT_CHECKS <= set(checks)
                        or any(type(v) is not bool for v in checks.values())
                        or audit["passed"] != (not audit["errors"])
                        or audit["passed"] != all(checks.values())
                    ):
                        raise ValueError("Audit decision mismatch")
                    if item["tier"] != "T0" and (
                        not audit["passed"] or item["status"] != "complete" or item["mode"] != "formal"
                    ):
                        raise ValueError("Diagnostic admission mismatch")
                    snapshot = item["artifact_snapshot"]
                    if digest(snapshot) != audit["artifact_fingerprint"]:
                        raise ValueError("Snapshot mismatch")
                    provenance, status, budget, metrics, events = snapshot
                    if (
                        provenance["tier"] != item["tier"]
                        or provenance["config"] != item["config"]
                        or provenance["protocol"] != item["protocol"]
                        or provenance["source_fingerprint"] != item["source_fingerprint"]
                        or stable_cost(provenance["cost_audit"]) != item["cost_proof"]
                    ):
                        raise ValueError("Snapshot provenance mismatch")
                    if (
                        status["status"] != item["status"]
                        or provenance["mode"] != item["mode"]
                        or budget != item["budget"]
                        or metrics != item["metrics"]
                    ):
                        raise ValueError("Snapshot outcome mismatch")
                    if audit["passed"]:
                        opt_name = budget.get("optimizer", "adamw")
                        if (
                            "optimizer" not in budget
                            or not isinstance(opt_name, str)
                            or opt_name not in OPTIMIZER_COST_KEYS
                        ):
                            raise ValueError("Run totals mismatch")
                        opt_cost_key = OPTIMIZER_COST_KEYS[opt_name]
                        expected_tokens = budget["step"] * item["cost_proof"]["optimizer_step_tokens"]
                        expected_flops = (
                            expected_tokens * item["cost_proof"]["flops_per_token_by_optimizer"][opt_cost_key]
                        )
                        if (
                            budget["tokens"] != expected_tokens
                            or abs(budget["cumulative_flops"] / expected_flops - 1) > 0.02
                            or metrics != events[-1]["validation"]
                        ):
                            raise ValueError("Run totals mismatch")
            if item["schema"] in (*AUDIT_SCHEMAS, "tinyarch-lab-benchmark-audit-v1") and "checks" in item:
                top_checks = item.get("checks")
                if not isinstance(top_checks, dict) or not top_checks:
                    raise ValueError("Audit decision mismatch")
                if schema_name == "tinyarch-lab-benchmark-audit-v1" and not {
                    "cost",
                    "protocol",
                    "config",
                    "benchmark_metrics",
                } <= set(top_checks):
                    raise ValueError("Audit decision mismatch")
                if (
                    type(item.get("passed")) is not bool
                    or any(type(v) is not bool for v in top_checks.values())
                    or item["passed"] != all(top_checks.values())
                    or ("errors" in item and item["passed"] != (not item["errors"]))
                    or (
                        item["schema"] in AUDIT_SCHEMAS
                        and "artifact_fingerprint" in item
                        and not _MANDATORY_AUDIT_CHECKS <= set(top_checks)
                    )
                ):
                    raise ValueError("Audit decision mismatch")
            if (
                item["schema"] == "tinyarch-lab-cost-proof-v1"
                and item["anchor_flops_per_token"] != item["cost_proof"]["flops_per_token"]
            ):
                raise ValueError("Anchor mismatch")
            if item["schema"] in ("tinyarch-lab-arena-card-v1", "tinyarch-lab-arena-card-v2"):
                method = next(
                    m
                    for m in read_shared(root / "results/methods/index.json")["methods"]
                    if m["id"] == item["methodId"]
                )
                if (
                    item["modelHash"] != method["config_fingerprint"]
                    or item["protocolHash"] != method["protocol_fingerprint"]
                ):
                    raise ValueError("Arena fingerprint mismatch")
                if item["schema"] == "tinyarch-lab-arena-card-v1":
                    expected_metrics = {
                        "flops_per_token": method["cost_proof"]["flops_per_token"],
                        "params_total": method["cost_proof"]["params_total"],
                        "dev_bpb": None,
                    }
                    if (
                        item["verification"] != "cost-only"
                        or item["verificationMetrics"] != expected_metrics
                        or item["runIds"]
                        or type(item["candidatesTrained"]) is not int
                        or item["candidatesTrained"] != 0
                        or type(item["formalAttempts"]) is not int
                        or item["formalAttempts"] != 0
                        or item["humanInvolvement"] not in ("L0", "L1", "L2", "L3")
                    ):
                        raise ValueError("Arena disclosure mismatch")
                else:
                    vm = item["verificationMetrics"]
                    run_ids = item.get("runIds")
                    if (
                        not isinstance(vm, dict)
                        or item.get("status") != "t0-verified"
                        or method.get("status") != "t0-verified"
                        or item["verification"] != "t0-measured"
                        or type(vm.get("flops_per_token")) is bool
                        or vm.get("flops_per_token") != method["cost_proof"]["flops_per_token"]
                        or type(vm.get("params_total")) is bool
                        or vm.get("params_total") != method["cost_proof"]["params_total"]
                        or not _is_finite_real(vm.get("dev_bpb"))
                        or vm["dev_bpb"] <= 0
                        or not isinstance(run_ids, list)
                        or not run_ids
                        or any(
                            not isinstance(r, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", r) for r in run_ids
                        )
                        or type(item.get("candidatesTrained")) is not int
                        or item["candidatesTrained"] < 1
                        or type(item.get("formalAttempts")) is not int
                        or item["formalAttempts"] < 1
                        or item.get("humanInvolvement") not in ("L0", "L1", "L2", "L3")
                    ):
                        raise ValueError("Arena disclosure mismatch")
                    for rid in run_ids:
                        run_file = root / "results/runs" / f"{rid}.json"
                        if run_file.is_file():
                            run_doc = read_json(run_file)
                            if run_doc.get("method_id") != method["id"]:
                                raise ValueError("Arena disclosure mismatch")
                        elif not (
                            rid == method["id"]
                            or rid.endswith("_" + method["id"])
                            or rid.startswith(method["id"] + "_")
                        ):
                            raise ValueError("Arena disclosure mismatch")
                    m_metrics = method.get("metrics")
                    if not isinstance(m_metrics, dict) or m_metrics.get("val_bpb") != vm["dev_bpb"]:
                        raise ValueError("Arena disclosure mismatch")
                    for opt_key in ("mqar_acc", "induction_acc"):
                        if opt_key in vm and m_metrics.get(opt_key) != vm[opt_key]:
                            raise ValueError("Arena disclosure mismatch")
                    benchmark = read_shared(root / "website/src/data/benchmark_data.json")
                    bm_row = next(
                        (
                            r
                            for sec in benchmark.values()
                            if isinstance(sec, dict) and isinstance(sec.get("results"), list)
                            for r in sec["results"]
                            if isinstance(r, dict) and r.get("preset") == method["id"]
                        ),
                        None,
                    )
                    if bm_row is None or bm_row.get("val_bpb") != vm["dev_bpb"]:
                        raise ValueError("Arena disclosure mismatch")
                    for opt_key in ("mqar_acc", "induction_acc"):
                        if opt_key in vm and bm_row.get(opt_key) != vm[opt_key]:
                            raise ValueError("Arena disclosure mismatch")
                    if "fairness_badge" in vm:
                        bm_badge = (
                            (bm_row.get("fairness") or {}).get("badge")
                            if isinstance(bm_row.get("fairness"), dict)
                            else None
                        )
                        if bm_badge != vm["fairness_badge"]:
                            raise ValueError("Arena disclosure mismatch")
            if item["schema"] == "tinyarch-lab-t3-scaling-v1":
                from tinyarch_lab.protocol.spec import PROTOCOLS

                if (
                    item["protocol"] != "tinyarch-scale-2k-v1"
                    or item["protocol_fingerprint"] != PROTOCOLS[item["protocol"]].fingerprint
                    or item["training_flops"] != 10**20
                ):
                    raise ValueError("Scaling protocol mismatch")
                for hardware in ("a100_80gb", "h200_sxm"):
                    for level in ("lower", "central", "higher"):
                        budget = item["throughput_assumptions"][hardware][level]
                        if any(not _is_finite_real(v) or v <= 0 for v in budget.values()):
                            raise ValueError("Invalid throughput assumption")
                        hours = 10**20 / (budget["effective_tflops_per_gpu"] * 1e12 * 3600)
                        if not math.isclose(hours, budget["gpu_hours"], rel_tol=1e-12) or not math.isclose(
                            hours / 192, budget["eight_gpu_days"], rel_tol=1e-12
                        ):
                            raise ValueError("Scaling budget mismatch")
                    rates = [
                        item["throughput_assumptions"][hardware][level]["effective_tflops_per_gpu"]
                        for level in ("lower", "central", "higher")
                    ]
                    if rates != sorted(rates):
                        raise ValueError("Throughput ordering mismatch")
                cells = item["cells"]
                if any(
                    c["planned_budgets"] != item["throughput_assumptions"] or c["training_flops"] != 10**20
                    for c in cells
                ):
                    raise ValueError("Cell budget mismatch")
                if len(cells) != 16 or {(c["family"], c["depth"]) for c in cells} != {
                    (f, d) for f in ("dense", "moe", "kda-dsa", "looped") for d in (16, 20, 28, 32)
                }:
                    raise ValueError("Scaling cells mismatch")
                if any(
                    c["status"] not in ("open", "claimed", "completed")
                    or (c["status"] == "open" and (c.get("val_loss") is not None or c.get("core_score") is not None))
                    or (
                        c["status"] == "completed"
                        and not (_is_finite_real(c.get("val_loss")) and _is_finite_real(c.get("core_score")))
                    )
                    or c["width"] != 64 * c["depth"]
                    or c["seq_len"] != 2048
                    or c["head_dim"] != 128
                    for c in cells
                ):
                    raise ValueError("Scaling contract mismatch")
            checked.append(label)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            StopIteration,
            RuntimeError,
            AttributeError,
            IndexError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            errors.append(label + ": invalid evidence")
            error_codes[label] = _ERROR_CODE_BY_MESSAGE.get(str(exc), "invalid_evidence")
    result: dict[str, Any] = {
        "schema": "tinyarch-lab-evidence-check-v1",
        "mode": "integrity_only" if integrity_only else "full",
        "passed": not errors,
        "checked": checked,
        "errors": errors,
    }
    if error_codes:
        result["error_codes"] = error_codes
    return result
