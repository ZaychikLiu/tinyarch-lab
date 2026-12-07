"""Closed-loop Agent Arena lifecycle: space discovery, quoting, execution, and signed finalization."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .isolation import probe_isolation_capabilities
from .packaging import package_candidate, sign_evidence
from .profiles import ExecutionProfile

if TYPE_CHECKING:
    from .server import GymController

SUPPORTED_TRAJECTORY_SCHEMA = "tinyarch-lab-arena-trajectory-v1"
SUPPORTED_SUBMISSION_SCHEMA = "tinyarch-lab-arena-submission-v1"
SUPPORTED_CARD_SCHEMA = "tinyarch-lab-arena-card-v2"


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_profile(controller: GymController, profile_name: str | None) -> ExecutionProfile:
    name = profile_name or controller.default_profile
    if name not in controller.execution_profiles:
        raise ValueError(f"Unknown execution profile {name!r}")
    return controller.execution_profiles[name]


def _build_profile_config(controller: GymController, arguments: Mapping[str, Any], profile: ExecutionProfile):
    from tinyarch_lab.models.registry import PRESETS, get_preset

    if profile.backend == "micro_synthetic":
        return controller._config(arguments)

    overrides = dict(arguments.get("config") or {})
    if any(k in overrides for k in ("name", "description", "plugin", "plugin_options")):
        raise ValueError("identity and plugin overrides are not supported")
    preset_name = str(arguments.get("preset") or "dense_gqa")
    if preset_name not in PRESETS:
        raise ValueError(f"Profile {profile.name!r} requires a built-in preset; got {preset_name!r}")
    overrides.setdefault("seq_len", profile.seq_len)
    overrides.setdefault("vocab_size", profile.vocab_size)
    overrides.setdefault("precision_sim", profile.precision)
    config = get_preset(preset_name, **overrides)
    if config.seq_len != profile.seq_len or config.vocab_size != profile.vocab_size:
        raise ValueError("configuration dimensions must match execution profile")
    if config.precision_sim != profile.precision:
        raise ValueError("configuration precision must match execution profile")
    if config.n_layers > profile.max_layers or config.d_model > profile.max_d_model or config.d_ff > profile.max_d_ff:
        raise ValueError("configuration exceeds execution profile limits")
    return config


def _calibrate_for_profile(
    controller: GymController,
    config,
    profile: ExecutionProfile,
    *,
    anchor_d_model: int | None = None,
    anchor_n_layers: int | None = None,
    anchor_n_heads: int | None = None,
    anchor_n_kv_heads: int | None = None,
    anchor_head_dim: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    if profile.backend == "micro_synthetic":
        cal_cfg, cal_rep = controller._calibrate(config)
        return cal_cfg, dict(cal_rep)

    from tinyarch_lab.models.registry import get_preset
    from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost

    d_model = anchor_d_model if anchor_d_model is not None else config.d_model
    n_layers = anchor_n_layers if anchor_n_layers is not None else config.n_layers
    n_heads = anchor_n_heads if anchor_n_heads is not None else config.n_heads
    n_kv_heads = anchor_n_kv_heads if anchor_n_kv_heads is not None else config.n_kv_heads
    head_dim = anchor_head_dim if anchor_head_dim is not None else config.head_dim

    anchor = get_preset(
        "dense_gqa",
        seq_len=profile.seq_len,
        vocab_size=profile.vocab_size,
        precision_sim=profile.precision,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_ff=max(16, int(d_model * 2.75)),
    )
    opt = profile.optimizer
    opt_key = OPTIMIZER_COST_KEYS[opt]
    anchor_audit = audit_model_cost(anchor, optimizer_step_tokens=profile.global_batch_tokens)
    mode: Literal["executed", "algorithmic"] = (
        "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
    )
    cost_key = "algorithmic_flops_per_token_by_optimizer" if mode == "algorithmic" else "flops_per_token_by_optimizer"
    target = float(anchor_audit[cost_key][opt_key])
    return calibrate_to_anchor(
        config,
        target,
        tolerance=0.01,
        optimizer_step_tokens=profile.global_batch_tokens,
        optimizer=opt,
        cost_mode=mode,
    )


def _compute_quote(
    controller: GymController,
    arguments: Mapping[str, Any],
) -> tuple[ExecutionProfile, Any, dict[str, Any], int, int]:
    profile = _resolve_profile(controller, arguments.get("profile"))
    raw_target = arguments.get("target_step")
    if raw_target is None:
        raw_target = arguments.get("steps", profile.default_steps)
    if isinstance(raw_target, bool) or not isinstance(raw_target, int) or not 1 <= raw_target <= profile.max_steps:
        raise ValueError(f"target_step must be an integer in [1, {profile.max_steps}] for profile {profile.name!r}")

    cfg = _build_profile_config(controller, arguments, profile)
    if profile.backend == "micro_synthetic":
        from .worker import GATES, validation_forward_count

        calibrated, report = controller._calibrate(cfg)
        cost = report["audit"]
        train_step_flops = int(
            cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"]
        )
        gates = arguments.get("validate_gates", list(GATES))
        val_forwards = validation_forward_count(gates)
        quoted_flops = raw_target * train_step_flops + val_forwards * int(cost["forward_flops"])
        return profile, calibrated, report, raw_target, int(quoted_flops)

    anchor_args = arguments.get("anchor_dims") or {}
    calibrated, report = _calibrate_for_profile(
        controller,
        cfg,
        profile,
        anchor_d_model=anchor_args.get("d_model"),
        anchor_n_layers=anchor_args.get("n_layers"),
        anchor_n_heads=anchor_args.get("n_heads"),
        anchor_n_kv_heads=anchor_args.get("n_kv_heads"),
        anchor_head_dim=anchor_args.get("head_dim"),
    )
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS

    cost = report["audit"]
    opt_key = OPTIMIZER_COST_KEYS[profile.optimizer]
    per_tok = float(cost["flops_per_token_by_optimizer"][opt_key])
    tokens_per_step = profile.global_batch_tokens
    eval_batches = int(arguments.get("eval_batches", 8))
    eval_flops = (
        eval_batches * profile.batch_size * profile.seq_len * float(cost["forward_flops"]) / max(1, cfg.seq_len)
    )
    quoted_flops = int(math.ceil(raw_target * tokens_per_step * per_tok + eval_flops))
    return profile, calibrated, report, raw_target, max(1, quoted_flops)


def describe_space(controller: GymController) -> dict[str, Any]:
    """Return full Arena contract, execution profiles, resource summary, and workflow order."""
    from dataclasses import asdict

    from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS

    return {
        "schema": "tinyarch-lab-arena-space-v1",
        "protocol": {
            "name": controller.protocol.name,
            "fingerprint": controller.protocol.fingerprint,
            **asdict(controller.protocol),
        },
        "default_profile": controller.default_profile,
        "execution_profiles": {name: prof.to_dict() for name, prof in controller.execution_profiles.items()},
        "resources": get_resources(controller),
        "supported_optimizers": sorted(SUPPORTED_OPTIMIZERS),
        "allowed_references": ["instruction", "task", "protocol", "presets", "preset:<name>"],
        "workflow": [
            "describe_space",
            "get_resources",
            "list_methods",
            "read_reference",
            "quote_experiment",
            "run_experiment",
            "get_job",
            "get_result",
            "compare_against_noise_floor",
            "finalize",
            "get_submission",
        ],
        "idempotency_required": True,
        "notes": [
            "Candidates must remain within <= 1% iso-FLOP preflight tolerance of dense_gqa.",
            "Compare candidate dev_bpb against at least 2 baseline anchor runs before finalizing when feasible.",
        ],
    }


def get_resources(controller: GymController) -> dict[str, Any]:
    """Return OS sandbox capabilities, execution slots, and GPU/TPU manifests."""
    caps = probe_isolation_capabilities()
    return {
        "schema": "tinyarch-lab-arena-resources-v1",
        "isolation": caps,
        "active_sandbox_mode": controller.sandbox.mode,
        "max_concurrent_jobs": controller.max_concurrent_jobs,
        "default_profile": controller.default_profile,
        "gpu_resources": controller.gpu_resources,
        "tpu_resources": controller.tpu_resources,
        "budget": controller.ledger.get_budget(),
    }


def read_reference(controller: GymController, topic: str) -> dict[str, Any]:
    """Read whitelisted protocol/task documentation or built-in preset spec."""
    from tinyarch_lab.models.registry import PRESET_META, PRESETS, get_preset

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a nonempty string")
    clean = topic.strip()
    gym_root = Path(__file__).resolve().parent
    if clean == "instruction":
        path = gym_root / "tasks" / "architecture-research" / "instruction.md"
        return {"topic": "instruction", "content_type": "text/markdown", "content": path.read_text(encoding="utf-8")}
    if clean == "task":
        path = gym_root / "tasks" / "architecture-research" / "task.toml"
        return {"topic": "task", "content_type": "application/toml", "content": path.read_text(encoding="utf-8")}
    if clean == "protocol":
        return {"topic": "protocol", "content_type": "application/json", "content": describe_space(controller)}
    if clean == "presets":
        return {"topic": "presets", "content_type": "application/json", "content": PRESET_META}
    if clean.startswith("preset:"):
        preset_name = clean.split(":", 1)[1]
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown built-in preset {preset_name!r}")
        return {
            "topic": clean,
            "content_type": "application/json",
            "content": {
                "meta": PRESET_META.get(preset_name, {}),
                "config": get_preset(preset_name).to_dict(),
            },
        }
    raise ValueError(f"Unsupported reference topic {topic!r}")


def quote_experiment(controller: GymController, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Calibrate and quote integer FLOPs without modifying BudgetLedger."""
    profile, calibrated, report, target_step, quoted_flops = _compute_quote(controller, arguments)
    budget = controller.ledger.get_budget()
    return {
        "schema": "tinyarch-lab-arena-quote-v1",
        "profile": profile.name,
        "backend": profile.backend,
        "preset": str(arguments.get("preset") or calibrated.name or "dense_gqa"),
        "target_step": target_step,
        "quoted_flops": quoted_flops,
        "fits_budget": quoted_flops <= int(budget["available_flops"]) and int(budget["remaining_runs"]) >= 1,
        "available_flops": int(budget["available_flops"]),
        "config": calibrated.to_dict(),
        "config_fingerprint": calibrated.fingerprint,
        "calibration": report,
    }


def _execute_arena_job(
    controller: GymController,
    job_id: str,
    ledger_run_id: int | None,
    profile: ExecutionProfile,
    calibrated_dict: dict[str, Any],
    report: dict[str, Any],
    arguments: Mapping[str, Any],
    target_step: int,
    quoted_flops: int,
    candidate_sha: str,
) -> dict[str, Any]:
    assert controller.store is not None
    controller.store.update_job(job_id, status="running")
    controller.store.record_event(
        job_id,
        "job_started",
        {"profile": profile.name, "preset": str(arguments.get("preset") or "dense_gqa"), "target_step": target_step},
    )
    executor = controller.executor_hooks.get(profile.name) or controller.executor_hooks.get(profile.backend)
    try:
        if profile.backend == "micro_synthetic" and executor is None:
            micro_args = {
                "preset": arguments.get("preset", "dense_gqa"),
                "config": arguments.get("config", {}),
                "steps": target_step,
                "validate_gates": arguments.get(
                    "validate_gates",
                    ["construction", "numerical", "causal", "checkpoint", "cost_coverage"],
                ),
            }
            if "files" in arguments:
                micro_args["files"] = arguments["files"]
            if "timeout_s" in arguments:
                micro_args["timeout_s"] = arguments["timeout_s"]
            submit_res = controller._submit(None, micro_args)
            if submit_res.get("status") != "completed":
                reason = submit_res.get("reason") or submit_res.get("status") or "micro_run_failed"
                controller.store.update_job(
                    job_id,
                    status="failed",
                    charged_flops=int(submit_res.get("evidence", {}).get("payload", {}).get("charged_flops", 0)),
                    error=str(reason),
                    evidence=submit_res.get("evidence"),
                )
                controller.store.record_event(job_id, "job_failed", {"reason": str(reason)})
                return controller.store.get_job(job_id)

            ev = submit_res["evidence"]
            payload = ev["payload"]
            metrics = dict(payload["metrics"])
            charged = int(payload["charged_flops"])
            controller.store.update_job(
                job_id,
                status="completed",
                completed_step=int(metrics["steps"]),
                charged_flops=charged,
                metrics=metrics,
                evidence=ev,
            )
            controller.store.record_event(
                job_id,
                "job_completed",
                {"dev_bpb": metrics.get("dev_bpb"), "charged_flops": charged, "steps": metrics.get("steps")},
            )
            return controller.store.get_job(job_id)

        if executor is None:
            raise ValueError(
                f"No execution backend configured for profile {profile.name!r}; "
                "provide executor_hooks or configure local_shards/hook runner"
            )

        workdir = controller.state_dir / "jobs" / job_id
        exec_req = {
            "job_id": job_id,
            "preset": str(arguments.get("preset") or "dense_gqa"),
            "config": calibrated_dict,
            "profile": profile.to_dict(),
            "target_step": target_step,
            "quoted_flops": quoted_flops,
            "optimizer": profile.optimizer,
            "seed": int(arguments.get("seed", controller.protocol.seed)),
            "resume": bool(arguments.get("parent_job_id")),
            "eval_batches": int(arguments.get("eval_batches", 8)),
            "timeout_s": arguments.get("timeout_s"),
        }
        exec_out = executor.execute(job_id, exec_req, workdir)
        status = str(exec_out.get("status", "completed"))
        if status == "cancelled":
            if ledger_run_id is not None:
                controller.ledger.settle(ledger_run_id, quoted_flops, "failed")
            controller.store.update_job(job_id, status="cancelled", charged_flops=quoted_flops, error="cancelled")
            controller.store.record_event(job_id, "job_cancelled", {"charged_flops": quoted_flops})
            return controller.store.get_job(job_id)

        metrics = dict(exec_out.get("metrics") or {})
        charged = int(exec_out.get("charged_flops", quoted_flops))
        if charged > quoted_flops:
            charged = quoted_flops
        completed_step = int(exec_out.get("steps_completed", target_step))
        ev_payload = {
            "schema": "tinyarch-lab-gym-evidence-v1",
            "run_id": ledger_run_id,
            "job_id": job_id,
            "status": "completed",
            "profile": profile.name,
            "hardware_label": profile.hardware_label,
            "candidate_sha256": candidate_sha,
            "charged_flops": charged,
            "audit": {
                "config_fingerprint": report["audit"]["config_fingerprint"],
                "protocol_fingerprint": controller.protocol.fingerprint,
                "cost_audit": {k: v for k, v in report["audit"].items() if k != "elapsed_seconds"},
                "calibration_rel_error": report.get("rel_error"),
            },
            "metrics": metrics,
            "check_status": "completed",
        }
        signed = sign_evidence(ev_payload, controller.secret_key)
        if ledger_run_id is not None:
            controller.ledger.settle(ledger_run_id, charged, "completed", signed)
        controller.store.update_job(
            job_id,
            status="completed",
            completed_step=completed_step,
            charged_flops=charged,
            metrics=metrics,
            evidence=signed,
        )
        controller.store.record_event(
            job_id,
            "job_completed",
            {
                "dev_bpb": metrics.get("dev_bpb"),
                "charged_flops": charged,
                "steps": completed_step,
                "tok_per_sec": metrics.get("tok_per_sec"),
            },
        )
        return controller.store.get_job(job_id)
    except Exception as exc:
        if ledger_run_id is not None:
            try:
                controller.ledger.settle(ledger_run_id, quoted_flops, "failed")
            except ValueError:
                pass
        controller.store.update_job(
            job_id, status="failed", charged_flops=quoted_flops, error=f"{type(exc).__name__}: {exc}"
        )
        controller.store.record_event(job_id, "job_failed", {"error": f"{type(exc).__name__}: {exc}"})
        return controller.store.get_job(job_id)


def run_experiment(controller: GymController, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Idempotently quote, reserve budget, and execute (sync or async) an Arena trial."""
    assert controller.store is not None
    idem_key = arguments.get("idempotency_key")
    if not isinstance(idem_key, str) or not 1 <= len(idem_key) <= 128:
        raise ValueError("idempotency_key must be a string with length 1..128")
    semantic_payload = {k: v for k, v in arguments.items() if k not in {"idempotency_key", "async_mode"}}
    req_sha = _canonical_sha256(semantic_payload)
    existing = controller.store.get_by_idempotency_key(idem_key)
    if existing is not None:
        if existing["request_sha256"] != req_sha:
            raise ValueError("idempotency_key reused with different payload")
        return {**existing, "idempotent_replay": True, "budget": controller.ledger.get_budget()}

    profile, calibrated, report, target_step, quoted_flops = _compute_quote(controller, arguments)
    calibrated_dict = calibrated.to_dict()
    if "files" in arguments and arguments["files"]:
        pkg = package_candidate(
            {"architecture.json": json.dumps(calibrated_dict, sort_keys=True), **arguments["files"]}
        )
    else:
        pkg = package_candidate({"architecture.json": json.dumps(calibrated_dict, sort_keys=True)})
    candidate_sha = str(pkg["sha256"])

    ledger_run_id: int | None = None
    if profile.backend != "micro_synthetic" or profile.name in controller.executor_hooks:
        reservation = controller.ledger.reserve(quoted_flops)
        ledger_run_id = reservation["run_id"]
        if reservation["status"] == "rejected":
            raise ValueError("budget_exhausted")

    job_id = f"job-{secrets.token_hex(6)}"
    hypothesis = arguments.get("hypothesis")
    parent_job_id = arguments.get("parent_job_id")
    preset_name = str(arguments.get("preset") or calibrated.name or "dense_gqa")
    try:
        controller.store.create_job(
            job_id=job_id,
            ledger_run_id=ledger_run_id,
            idempotency_key=idem_key,
            request_sha256=req_sha,
            profile=profile.name,
            preset=preset_name,
            hypothesis=str(hypothesis) if hypothesis is not None else None,
            parent_job_id=str(parent_job_id) if parent_job_id is not None else None,
            status="queued",
            target_step=target_step,
            quoted_flops=quoted_flops,
            config_fingerprint=calibrated.fingerprint,
        )
    except BaseException:
        if ledger_run_id is not None:
            controller.ledger.settle(ledger_run_id, quoted_flops, "failed")
        raise

    controller.store.record_event(
        job_id,
        "job_quoted",
        {
            "profile": profile.name,
            "preset": preset_name,
            "target_step": target_step,
            "quoted_flops": quoted_flops,
            "hypothesis": hypothesis,
        },
    )

    async_mode = bool(arguments.get("async_mode", False))

    def _run_with_slot() -> dict[str, Any]:
        with controller._slot_semaphore:
            return _execute_arena_job(
                controller,
                job_id,
                ledger_run_id,
                profile,
                calibrated_dict,
                report,
                arguments,
                target_step,
                quoted_flops,
                candidate_sha,
            )

    if async_mode:
        t = threading.Thread(target=_run_with_slot, daemon=True)
        with controller._worker_lock:
            controller._async_threads[job_id] = t
        t.start()
        return {
            **controller.store.get_job(job_id),
            "idempotent_replay": False,
            "budget": controller.ledger.get_budget(),
        }

    job_record = _run_with_slot()
    return {**job_record, "idempotent_replay": False, "budget": controller.ledger.get_budget()}


def get_job(controller: GymController, job_id: str) -> dict[str, Any]:
    assert controller.store is not None
    return controller.store.get_job(job_id)


def get_result(controller: GymController, job_id: str) -> dict[str, Any]:
    assert controller.store is not None
    job = controller.store.get_job(job_id)
    if job["status"] in ("queued", "running"):
        return {"job_id": job_id, "status": job["status"], "ready": False}
    return {
        "job_id": job_id,
        "status": job["status"],
        "ready": True,
        "metrics": job["metrics"],
        "evidence": job["evidence"],
        "error": job["error"],
    }


def cancel_job(controller: GymController, job_id: str) -> dict[str, Any]:
    assert controller.store is not None
    job = controller.store.get_job(job_id)
    if job["status"] in ("completed", "failed", "cancelled"):
        return job
    profile = _resolve_profile(controller, job["profile"])
    executor = controller.executor_hooks.get(profile.name) or controller.executor_hooks.get(profile.backend)
    if executor is not None:
        executor.cancel(job_id)
    if job["ledger_run_id"] is not None:
        try:
            controller.ledger.settle(int(job["ledger_run_id"]), int(job["quoted_flops"]), "failed")
        except ValueError:
            pass
    updated = controller.store.update_job(
        job_id,
        status="cancelled",
        charged_flops=int(job["quoted_flops"]),
        error="cancelled_by_request",
    )
    controller.store.record_event(job_id, "job_cancelled", {"charged_flops": int(job["quoted_flops"])})
    return updated


def finalize_submission(controller: GymController, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze a winning completed job and full session trajectory into a signed submission."""
    from tinyarch_lab.audit_run import digest
    from tinyarch_lab.export_run import _portable, sealed

    assert controller.store is not None
    winner_id = arguments.get("winner_job_id")
    if not isinstance(winner_id, str) or not winner_id:
        raise ValueError("winner_job_id must be a nonempty string")
    winner = controller.store.get_job(winner_id)
    if winner["status"] != "completed" or not winner.get("metrics") or not winner.get("evidence"):
        raise ValueError("winner_job_id must reference a completed verified job")

    human_level = str(arguments.get("human_involvement", "L1"))
    if human_level not in ("L0", "L1", "L2", "L3"):
        raise ValueError("human_involvement must be L0, L1, L2, or L3")
    title = str(arguments.get("title") or winner["preset"].replace("_", " ").title())
    novelty_summary = str(arguments.get("novelty_summary") or winner.get("hypothesis") or "Agent-explored candidate.")
    llms = list(arguments.get("llms") or [])
    frameworks = list(arguments.get("frameworks") or ["TinyArch Lab Gym"])
    baseline_job_ids: Sequence[str] = list(arguments.get("baseline_job_ids") or [])

    all_jobs = controller.store.list_jobs()
    completed_jobs = [j for j in all_jobs if j["status"] == "completed" and j.get("metrics")]
    noise_floor = None
    if baseline_job_ids:
        baseline_bpbs = []
        for bid in baseline_job_ids:
            bjob = controller.store.get_job(bid)
            bpb = (bjob.get("metrics") or {}).get("dev_bpb")
            if bpb is not None:
                baseline_bpbs.append(float(bpb))
        if baseline_bpbs:
            noise_floor = controller.compare_against_noise_floor(
                candidate_scores=[float(winner["metrics"]["dev_bpb"])],
                baseline_scores=baseline_bpbs,
                lower_is_better=True,
                z_threshold=2.0,
            )

    profile = _resolve_profile(controller, winner["profile"])
    rounds = []
    cum_flops = 0
    best_so_far: float | None = None
    for idx, job in enumerate(all_jobs, 1):
        cum_flops += int(job["charged_flops"])
        dev_bpb = (job.get("metrics") or {}).get("dev_bpb")
        kept = False
        if dev_bpb is not None and (best_so_far is None or float(dev_bpb) < best_so_far):
            best_so_far = float(dev_bpb)
            kept = True
        rounds.append(
            {
                "round": idx,
                "job_id": job["job_id"],
                "preset": job["preset"],
                "profile": job["profile"],
                "status": job["status"],
                "hypothesis": job["hypothesis"],
                "parent_job_id": job["parent_job_id"],
                "target_step": job["target_step"],
                "completed_step": job["completed_step"],
                "charged_flops": job["charged_flops"],
                "cumulative_flops": cum_flops,
                "config_fingerprint": job["config_fingerprint"],
                "dev_bpb": dev_bpb,
                "val_loss": (job.get("metrics") or {}).get("val_loss"),
                "tok_per_sec": (job.get("metrics") or {}).get("tok_per_sec"),
                "step_time_sec": (job.get("metrics") or {}).get("step_time_sec"),
                "achieved_mfu": (job.get("metrics") or {}).get("achieved_mfu"),
                "kept_best": kept,
                "evidence_sha256": _canonical_sha256(job["evidence"]) if job.get("evidence") else None,
            }
        )

    submission_id = str(arguments.get("submission_id") or f"sub-{secrets.token_hex(6)}")
    dataset_label = str(
        arguments.get("dataset_label")
        or ("Deterministic synthetic byte split" if profile.dataset == "synthetic" else "Tokenized text corpus shards")
    )
    hardware_label = str(arguments.get("hardware_label") or profile.hardware_label)
    tier_label = str(arguments.get("tier") or ("T0-v2" if profile.backend == "micro_synthetic" else "T1-Bridge"))

    trajectory_payload = {
        "schema": SUPPORTED_TRAJECTORY_SCHEMA,
        "id": submission_id,
        "title": title,
        "profile": profile.name,
        "backend": profile.backend,
        "tier": tier_label,
        "hardware": hardware_label,
        "dataset": dataset_label,
        "protocol_fingerprint": controller.protocol.fingerprint,
        "human_involvement": human_level,
        "llms": llms,
        "frameworks": frameworks,
        "winner_job_id": winner_id,
        "winner_preset": winner["preset"],
        "winner_dev_bpb": winner["metrics"]["dev_bpb"],
        "total_jobs": len(all_jobs),
        "completed_jobs": len(completed_jobs),
        "total_search_flops": cum_flops,
        "noise_floor": noise_floor,
        "rounds": rounds,
    }
    _portable(trajectory_payload)
    sealed_trajectory = sealed(trajectory_payload)

    winner_ev_payload = winner["evidence"]["payload"]
    cost_audit = winner_ev_payload["audit"]["cost_audit"]
    card_payload = {
        "schema": SUPPORTED_CARD_SCHEMA,
        "id": submission_id,
        "title": title,
        "tier": tier_label,
        "status": "arena-submitted",
        "methodId": winner["preset"],
        "modelHash": winner["config_fingerprint"],
        "protocolHash": controller.protocol.fingerprint,
        "humanInvolvement": human_level,
        "humanInvolvementLevels": {
            "L0": "No intervention",
            "L1": "Task specification",
            "L2": "Guided iteration",
            "L3": "Direct implementation or unrecorded historical involvement",
        },
        "researchers": list(arguments.get("researchers") or []),
        "llms": llms,
        "frameworks": frameworks,
        "internetUsed": bool(arguments.get("internet_used", False)),
        "candidatesTrained": len(completed_jobs),
        "formalAttempts": len(all_jobs),
        "noveltySummary": novelty_summary,
        "selectionSignal": "heldout_dev_bpb_and_noise_floor",
        "verification": "sandbox-signed" if profile.backend == "micro_synthetic" else "accelerator-measured",
        "verificationMetrics": {
            "flops_per_token": float(cost_audit["flops_per_token"]),
            "params_total": int(cost_audit["params_total"]),
            "dev_bpb": float(winner["metrics"]["dev_bpb"]),
            "val_loss": winner["metrics"].get("val_loss"),
            "search_budget_flops": cum_flops,
        },
        "runIds": [winner_id],
        "artifacts": {
            "trajectory": f"results/arena/trajectories/{submission_id}.json",
            "winner_evidence_sha256": _canonical_sha256(winner["evidence"]),
        },
        "designCaveat": f"Agent Arena submission under profile {profile.name} ({hardware_label}; {dataset_label}).",
    }
    _portable(card_payload)
    sealed_card = sealed(card_payload)

    bundle_payload = {
        "schema": SUPPORTED_SUBMISSION_SCHEMA,
        "submission_id": submission_id,
        "winner_job_id": winner_id,
        "card": sealed_card,
        "trajectory": sealed_trajectory,
        "winner_evidence": winner["evidence"],
        "created_at": time.time(),
    }
    bundle_payload["trajectory_digest"] = digest(trajectory_payload)
    _portable(bundle_payload)
    signed_bundle = sign_evidence(bundle_payload, controller.secret_key)

    saved = controller.store.save_submission(
        submission_id=submission_id,
        winner_job_id=winner_id,
        card=sealed_card,
        trajectory=sealed_trajectory,
        bundle=signed_bundle,
    )
    controller.store.record_event(
        winner_id,
        "submission_finalized",
        {"submission_id": submission_id, "winner_dev_bpb": winner["metrics"]["dev_bpb"]},
    )
    return saved


def get_submission(controller: GymController, submission_id: str | None = None) -> dict[str, Any]:
    assert controller.store is not None
    return controller.store.get_submission(submission_id)
