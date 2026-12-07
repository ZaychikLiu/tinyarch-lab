"""One dispatch surface for local JSON-RPC/MCP and HTTP research clients.

Candidate code executes only in bounded child processes. Synthetic checks are
research evidence, never benchmark admission or large-scale quality claims.
"""

from __future__ import annotations

import copy
import hmac
import io
import json
import math
import os
import secrets
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
import urllib.parse
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from tinyarch_lab.protocol.audit import safe_host_identities

from .arena import (
    cancel_job as _arena_cancel_job,
)
from .arena import (
    describe_space as _arena_describe_space,
)
from .arena import (
    finalize_submission as _arena_finalize,
)
from .arena import (
    get_job as _arena_get_job,
)
from .arena import (
    get_resources as _arena_get_resources,
)
from .arena import (
    get_result as _arena_get_result,
)
from .arena import (
    get_submission as _arena_get_submission,
)
from .arena import (
    quote_experiment as _arena_quote_experiment,
)
from .arena import (
    read_reference as _arena_read_reference,
)
from .arena import (
    run_experiment as _arena_run_experiment,
)
from .isolation import (
    docker_image_available,
    probe_isolation_capabilities,
    validate_gpu_resources,
    validate_tpu_resources,
)
from .ledger import BudgetLedger
from .packaging import package_candidate, sign_evidence, verify_evidence
from .profiles import EXECUTION_PROFILES, ExecutionProfile, TrialExecutor
from .sandbox import ExecutionSandbox
from .store import ArenaStore

_IN_WORKER_SUBPROCESS = False


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _host_identities() -> tuple[str, ...]:
    return safe_host_identities()


def _schema(properties=None, required=()):
    return {"type": "object", "properties": properties or {}, "required": list(required), "additionalProperties": False}


_CANDIDATE = {"preset": {"type": "string"}, "config": {"type": "object"}}
_TOOLS = [
    {"name": "list_methods", "description": "List registered TinyArch Lab architectures.", "inputSchema": _schema()},
    {
        "name": "audit_candidate",
        "description": "Static cost audit of a frozen configuration.",
        "inputSchema": _schema(_CANDIDATE),
    },
    {
        "name": "calibrate_candidate",
        "description": "Cost-only calibration to dense_gqa within 1%.",
        "inputSchema": _schema(_CANDIDATE),
    },
    {
        "name": "submit_candidate_run",
        "description": "Calibrate, train 1–8 synthetic steps, evaluate held-out BPB and validation gates; sign and settle evidence.",
        "inputSchema": _schema(
            {
                **_CANDIDATE,
                "files": {"type": "object"},
                "timeout_s": {"type": "number", "minimum": 0.01, "maximum": 300},
                "steps": {"type": "integer", "minimum": 1, "maximum": 8},
                "validate_gates": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "construction",
                            "numerical",
                            "causal",
                            "checkpoint",
                            "cost_coverage",
                            "telemetry_health",
                        ],
                    },
                    "minItems": 1,
                    "maxItems": 16,
                },
            }
        ),
    },
    {"name": "get_budget", "description": "Read shared campaign accounting.", "inputSchema": _schema()},
    {
        "name": "list_runs",
        "description": "List recorded runs in the campaign ledger.",
        "inputSchema": _schema(
            {
                "status": {"type": "string", "enum": ["reserved", "completed", "failed", "rejected"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            }
        ),
    },
    {
        "name": "compare_against_noise_floor",
        "description": "Compare candidate scores or run IDs against baseline noise floor.",
        "inputSchema": _schema(
            {
                "candidate_scores": {"type": "array", "items": {"type": "number"}, "maxItems": 4096},
                "baseline_scores": {"type": "array", "items": {"type": "number"}, "maxItems": 4096},
                "candidate_run_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 1024},
                "baseline_run_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 1024},
                "lower_is_better": {"type": "boolean"},
                "z_threshold": {"type": "number", "minimum": 0.0},
            }
        ),
    },
    {
        "name": "verify_evidence",
        "description": "Authenticate an evidence bundle.",
        "inputSchema": _schema({"signed_bundle": {"type": "object"}}, ("signed_bundle",)),
    },
    {
        "name": "describe_space",
        "description": "Inspect the Arena protocol, execution profiles, resource topology, and workflow contract.",
        "inputSchema": _schema(),
    },
    {
        "name": "get_resources",
        "description": "Inspect sandbox isolation capabilities, execution slots, GPU/TPU resources, and budget.",
        "inputSchema": _schema(),
    },
    {
        "name": "read_reference",
        "description": "Read whitelisted task instructions, protocol details, or built-in preset configurations.",
        "inputSchema": _schema(
            {"topic": {"type": "string", "minLength": 1, "maxLength": 128}},
            ("topic",),
        ),
    },
    {
        "name": "quote_experiment",
        "description": "Calibrate and quote integer FLOPs for a candidate under an execution profile without spending budget.",
        "inputSchema": _schema(
            {
                **_CANDIDATE,
                "profile": {"type": "string", "minLength": 1, "maxLength": 64},
                "target_step": {"type": "integer", "minimum": 1, "maximum": 100000},
                "steps": {"type": "integer", "minimum": 1, "maximum": 100000},
                "eval_batches": {"type": "integer", "minimum": 1, "maximum": 512},
                "anchor_dims": {"type": "object"},
                "validate_gates": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 16,
                },
            }
        ),
    },
    {
        "name": "run_experiment",
        "description": "Idempotently reserve FLOPs and execute a calibrated candidate experiment (sync or async).",
        "inputSchema": _schema(
            {
                **_CANDIDATE,
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 128},
                "profile": {"type": "string", "minLength": 1, "maxLength": 64},
                "target_step": {"type": "integer", "minimum": 1, "maximum": 100000},
                "steps": {"type": "integer", "minimum": 1, "maximum": 100000},
                "hypothesis": {"type": "string", "maxLength": 1024},
                "parent_job_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "async_mode": {"type": "boolean"},
                "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
                "eval_batches": {"type": "integer", "minimum": 1, "maximum": 512},
                "timeout_s": {"type": "number", "minimum": 0.01, "maximum": 86400},
                "files": {"type": "object"},
                "anchor_dims": {"type": "object"},
                "validate_gates": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 16,
                },
            },
            ("idempotency_key",),
        ),
    },
    {
        "name": "get_job",
        "description": "Poll the status and budget metadata of an Arena job.",
        "inputSchema": _schema({"job_id": {"type": "string", "minLength": 1, "maxLength": 128}}, ("job_id",)),
    },
    {
        "name": "get_result",
        "description": "Fetch completed metrics and signed evidence for a finished Arena job.",
        "inputSchema": _schema({"job_id": {"type": "string", "minLength": 1, "maxLength": 128}}, ("job_id",)),
    },
    {
        "name": "cancel_job",
        "description": "Cancel a queued or running Arena job and conservatively settle its reservation.",
        "inputSchema": _schema({"job_id": {"type": "string", "minLength": 1, "maxLength": 128}}, ("job_id",)),
    },
    {
        "name": "finalize",
        "description": "Freeze a winning completed job and session trajectory into a signed Arena submission.",
        "inputSchema": _schema(
            {
                "winner_job_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "submission_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "title": {"type": "string", "minLength": 1, "maxLength": 256},
                "novelty_summary": {"type": "string", "maxLength": 1024},
                "human_involvement": {"type": "string", "enum": ["L0", "L1", "L2", "L3"]},
                "llms": {"type": "array", "items": {"type": "string"}, "maxItems": 16},
                "frameworks": {"type": "array", "items": {"type": "string"}, "maxItems": 16},
                "researchers": {"type": "array", "items": {"type": "string"}, "maxItems": 32},
                "baseline_job_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 64},
                "dataset_label": {"type": "string", "maxLength": 256},
                "hardware_label": {"type": "string", "maxLength": 256},
                "tier": {"type": "string", "maxLength": 64},
                "internet_used": {"type": "boolean"},
            },
            ("winner_job_id",),
        ),
    },
    {
        "name": "get_submission",
        "description": "Fetch a finalized Arena submission card, trajectory, and signed bundle.",
        "inputSchema": _schema({"submission_id": {"type": "string", "minLength": 1, "maxLength": 128}}),
    },
]


def compare_against_noise_floor(
    candidate_scores: Sequence[float] | float,
    baseline_scores: Sequence[float] | float,
    *,
    lower_is_better: bool = True,
    z_threshold: float = 2.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate whether candidate scores clear the multi-seed baseline noise floor."""
    from tinyarch_lab.data.eval import compare_against_noise_floor as _impl

    return _impl(
        candidate_scores,
        baseline_scores,
        lower_is_better=lower_is_better,
        z_threshold=z_threshold,
        **kwargs,
    )


def _stable_cost_audit(cost: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cost.items() if k != "elapsed_seconds"}


def _get_header(headers: Any, name: str) -> str | None:
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    target = name.lower()
    items = headers.items() if hasattr(headers, "items") else ()
    for k, v in items:
        if str(k).lower() == target:
            return str(v)
    return None


def _is_valid_loopback_host(host_header: str) -> bool:
    raw = host_header.strip()
    if not raw:
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return False
        hostname = raw[1:end].lower()
        rest = raw[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        if ":" in raw:
            hostname, port_str = raw.rsplit(":", 1)
            if not port_str.isdigit():
                return False
            hostname = hostname.lower()
        else:
            hostname = raw.lower()
    return hostname in {"127.0.0.1", "localhost", "::1"}


class GymController:
    def __init__(
        self,
        ledger=None,
        *,
        db_path=":memory:",
        total_flops=10**12,
        max_runs=100,
        secret_key=None,
        sandbox=None,
        protocol=None,
        allow_unisolated: bool | None = None,
        auth_token: str | None = None,
        execution_profiles: Mapping[str, ExecutionProfile] | None = None,
        default_profile: str = "micro_synthetic",
        gpu_resources: Mapping[str, Any] | None = None,
        tpu_resources: Mapping[str, Any] | None = None,
        executor_hooks: Mapping[str, TrialExecutor] | None = None,
        state_dir: str | Path | None = None,
        max_concurrent_jobs: int = 1,
    ):
        from tinyarch_lab.protocol.spec import PROTOCOLS

        if allow_unisolated is None:
            self.allow_unisolated = os.environ.get("TINYARCH_LAB_ALLOW_UNISOLATED", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
        else:
            if not isinstance(allow_unisolated, bool):
                raise ValueError("allow_unisolated must be a boolean")
            self.allow_unisolated = allow_unisolated
        if isinstance(max_concurrent_jobs, bool) or not isinstance(max_concurrent_jobs, int) or max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be a positive integer")
        self.ledger = ledger if ledger is not None else BudgetLedger(db_path, total_flops, max_runs)
        self.secret_key = secret_key if secret_key is not None else secrets.token_hex(32)
        if not isinstance(self.secret_key, str) or not self.secret_key:
            raise ValueError("secret_key must be a nonempty string")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("auth_token must be a nonempty string")
        self._has_explicit_auth = auth_token is not None
        self.auth_token = auth_token if auth_token is not None else secrets.token_urlsafe(32)
        if sandbox is None:
            self.sandbox = self._select_default_sandbox()
        else:
            if sandbox.mode == "none" and not self.allow_unisolated:
                raise ValueError("ExecutionSandbox('none') requires allow_unisolated=True")
            self.sandbox = sandbox
        self.protocol = protocol if protocol is not None else PROTOCOLS["local-micro-v1"]
        self.execution_profiles: dict[str, ExecutionProfile] = dict(EXECUTION_PROFILES)
        if execution_profiles is not None:
            self.execution_profiles.update(execution_profiles)
        if default_profile not in self.execution_profiles:
            raise ValueError(f"Unknown default_profile {default_profile!r}")
        self.default_profile = default_profile
        self.gpu_resources = validate_gpu_resources(gpu_resources) if gpu_resources is not None else None
        self.tpu_resources = validate_tpu_resources(tpu_resources) if tpu_resources is not None else None
        self.executor_hooks: dict[str, TrialExecutor] = dict(executor_hooks or {})
        self.max_concurrent_jobs = max_concurrent_jobs
        self._slot_semaphore = threading.BoundedSemaphore(max_concurrent_jobs)
        if state_dir is not None:
            self._owned_temp_state: tempfile.TemporaryDirectory[str] | None = None
            self.state_dir = Path(state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._owned_temp_state = tempfile.TemporaryDirectory(prefix="tinyarch_arena_")
            self.state_dir = Path(self._owned_temp_state.name)
        db_conn = getattr(self.ledger, "_db", None)
        db_lock = getattr(self.ledger, "_lock", None)
        self.store: ArenaStore | None = (
            ArenaStore(db_conn=db_conn, lock=db_lock) if db_conn is not None else ArenaStore()
        )
        self._async_threads: dict[str, threading.Thread] = {}
        self._worker_lock = threading.Lock()
        self._servers: list[tuple[Any, threading.Thread]] = []

    @staticmethod
    def _select_default_sandbox() -> ExecutionSandbox:
        caps = probe_isolation_capabilities()
        if caps["bwrap_available"]:
            return ExecutionSandbox("bwrap")
        if caps["docker_available"] and docker_image_available():
            return ExecutionSandbox("docker")
        return ExecutionSandbox("subprocess_rlimit")

    def _validate_config_bounds(self, config) -> None:
        if (
            config.seq_len != self.protocol.seq_len
            or config.vocab_size != self.protocol.vocab_size
            or config.precision_sim != self.protocol.precision
        ):
            raise ValueError("configuration must match frozen protocol dimensions and precision")
        # This local service has a bounded research scope, independent of run budget.
        for value in config.to_dict().values():
            if isinstance(value, (int, float)) and (not math.isfinite(value) or abs(value) > 1_000_000):
                raise ValueError("configuration exceeds local micro limits")
        if (
            config.n_layers > 16
            or config.d_model > 512
            or config.d_ff > 4096
            or config.seq_len > 512
            or config.vocab_size > 4096
            or config.moe_num_experts > 16
            or config.loop_repeats > 8
        ):
            raise ValueError("configuration exceeds local micro limits")
        if config.beta_max > 1.95:
            raise ValueError("beta_max exceeds 1.95 ceiling")
        if (
            isinstance(config.circle_max_steps, bool)
            or config.circle_max_steps < 0
            or config.circle_max_steps > 8
            or int(config.use_mtp_heads) < 0
            or int(config.use_mtp_heads) > 8
            or isinstance(config.mhc_sinkhorn_iters, bool)
            or config.mhc_sinkhorn_iters < 0
            or config.mhc_sinkhorn_iters > 32
            or isinstance(config.hc_streams, bool)
            or config.hc_streams < 1
            or config.hc_streams > 16
            or isinstance(config.xhc_active_streams, bool)
            or config.xhc_active_streams < 1
            or config.xhc_active_streams > 16
            or config.n_heads < 1
            or config.n_heads > 32
            or config.n_kv_heads < 1
            or config.n_kv_heads > 32
            or config.head_dim < 1
            or config.head_dim > 256
            or isinstance(config.tpa_rank, bool)
            or config.tpa_rank < 1
            or config.tpa_rank > 32
            or isinstance(config.gsa_num_slots, bool)
            or config.gsa_num_slots < 1
            or config.gsa_num_slots > 64
            or isinstance(config.deltaproduct_householder, bool)
            or config.deltaproduct_householder < 1
            or config.deltaproduct_householder > 8
            or isinstance(config.moe_num_shared, bool)
            or config.moe_num_shared < 0
            or config.moe_num_shared > 8
            or isinstance(config.moe_expert_dim, bool)
            or config.moe_expert_dim < 1
            or config.moe_expert_dim > 4096
            or isinstance(config.moe_num_zero_experts, bool)
            or config.moe_num_zero_experts < 0
            or config.moe_num_zero_experts > 16
            or isinstance(config.powlu_degree, bool)
            or config.powlu_degree < 2
            or config.powlu_degree > 8
            or isinstance(config.gka_cheb_iters, bool)
            or config.gka_cheb_iters < 1
            or config.gka_cheb_iters > 8
            or isinstance(config.mom_num_memories, bool)
            or config.mom_num_memories < 1
            or config.mom_num_memories > 8
            or isinstance(config.hymba_meta_tokens, bool)
            or config.hymba_meta_tokens < 0
            or config.hymba_meta_tokens > 32
            or isinstance(config.cartridge_len, bool)
            or config.cartridge_len < 0
            or config.cartridge_len > 64
            or isinstance(config.pkm_num_keys, bool)
            or config.pkm_num_keys < 1
            or config.pkm_num_keys > 4096
            or isinstance(config.engram_table_size, bool)
            or config.engram_table_size < 1
            or config.engram_table_size > 16384
            or isinstance(config.ngram_rows, bool)
            or config.ngram_rows < 1
            or config.ngram_rows > 4096
            or isinstance(config.huginn_mean, bool)
            or not math.isfinite(config.huginn_mean)
            or config.huginn_mean <= 0
            or config.huginn_mean > 8
            or isinstance(config.huginn_backprop_loops, bool)
            or config.huginn_backprop_loops < 0
            or config.huginn_backprop_loops > 8
            or not isinstance(config.ngram_orders, (tuple, list))
            or not 1 <= len(config.ngram_orders) <= 4
        ):
            raise ValueError("configuration exceeds local micro limits")
        if config.loop_mode == "shift1_fbt" and config.seq_len > 64:
            raise ValueError("shift1_fbt sequence length exceeds local micro limit (<= 64)")

    @staticmethod
    def _ensure_builtin_preset(preset_name: str) -> None:
        from tinyarch_lab.models.plugins import ROOT, discover_plugins
        from tinyarch_lab.models.registry import PRESETS

        if preset_name not in PRESETS:
            raise ValueError(
                f"Non-builtin preset {preset_name!r} cannot execute in controller process; use submit_candidate_run"
            )
        if os.environ.get("TINYARCH_LAB_METHOD_PATHS", "").strip():
            plugins = discover_plugins()
            if preset_name in plugins and Path(plugins[preset_name]["path"]).resolve().parent != ROOT.resolve():
                raise ValueError(
                    f"External plugin {preset_name!r} cannot execute in controller process; use submit_candidate_run"
                )

    def _anchor_audit(self, config) -> tuple[float, dict[str, Any]]:
        from tinyarch_lab.models.registry import get_preset
        from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost

        anchor = get_preset(
            "dense_gqa",
            seq_len=self.protocol.seq_len,
            vocab_size=self.protocol.vocab_size,
            precision_sim=self.protocol.precision,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            d_ff=max(16, int(config.d_model * 2.75)),
        )
        anchor_audit = audit_model_cost(anchor, optimizer_step_tokens=self.protocol.global_batch_tokens)
        key = OPTIMIZER_COST_KEYS[self.protocol.optimizer]
        mode: Literal["executed", "algorithmic"] = (
            "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
        )
        cost_key = (
            "algorithmic_flops_per_token_by_optimizer" if mode == "algorithmic" else "flops_per_token_by_optimizer"
        )
        return float(anchor_audit[cost_key][key]), anchor_audit

    def _anchor_cost(self, config) -> float:
        return self._anchor_audit(config)[0]

    def list_mcp_tools(self):
        return copy.deepcopy(_TOOLS)

    @staticmethod
    def _validate_raw_config(raw):
        if not isinstance(raw, dict):
            raise ValueError("configuration must be an object")
        caps = {
            "n_layers": 16,
            "d_model": 512,
            "d_ff": 4096,
            "seq_len": 512,
            "vocab_size": 4096,
            "n_heads": 32,
            "n_kv_heads": 32,
            "head_dim": 256,
            "moe_num_experts": 16,
            "loop_repeats": 8,
        }
        for key, cap in caps.items():
            if key in raw and (type(raw[key]) is not int or not 1 <= raw[key] <= cap):
                raise ValueError("configuration exceeds local micro limits")
        for key, cap in (("layer_mixers", 16), ("ngram_orders", 4)):
            if key in raw and (not isinstance(raw[key], (list, tuple)) or len(raw[key]) > cap):
                raise ValueError("configuration list exceeds local micro limits")
        for value in raw.values():
            if isinstance(value, (int, float)) and not -1_000_000 <= value <= 1_000_000:
                raise ValueError("configuration exceeds local micro limits")

    def _config(self, arguments):
        from tinyarch_lab.models.registry import get_preset

        overrides = arguments.get("config", {})
        if any(k in overrides for k in ("name", "description", "plugin", "plugin_options")):
            raise ValueError("identity and plugin overrides are not supported")
        preset_name = arguments.get("preset", "dense_gqa")
        if not _IN_WORKER_SUBPROCESS:
            self._ensure_builtin_preset(preset_name)
        self._validate_raw_config(overrides)
        config = get_preset(preset_name, **overrides)
        if not _IN_WORKER_SUBPROCESS and config.plugin:
            self._ensure_builtin_preset(config.plugin)
        self._validate_config_bounds(config)
        return config

    def _calibrate(self, config):
        from tinyarch_lab.protocol.calibrate import calibrate_to_anchor

        target = self._anchor_cost(config)
        opt = self.protocol.optimizer
        mode: Literal["executed", "algorithmic"] = (
            "algorithmic" if config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil" else "executed"
        )
        return calibrate_to_anchor(
            config,
            target,
            tolerance=min(0.01, self.protocol.preflight_flops_tol),
            optimizer_step_tokens=self.protocol.global_batch_tokens,
            optimizer=opt,
            cost_mode=mode,
        )

    def call(self, name, arguments=None):
        arguments = {} if arguments is None else arguments
        tool = next((t for t in _TOOLS if t["name"] == name), None)
        if tool is None:
            raise ValueError("unknown tool")
        self._validate(arguments, tool["inputSchema"])
        if name == "list_methods":
            from tinyarch_lab.models.plugins import discover_plugins
            from tinyarch_lab.models.registry import PRESET_META, list_presets

            plugins = discover_plugins()
            return {
                "methods": [
                    {
                        "name": n,
                        **PRESET_META.get(
                            n,
                            {
                                k: v
                                for k, v in plugins.get(n, {}).items()
                                if k in {"family", "description", "title", "options"}
                            },
                        ),
                    }
                    for n in list_presets()
                ]
            }
        if name == "get_budget":
            return self.ledger.get_budget()
        if name == "list_runs":
            return self.list_runs(status=arguments.get("status"), limit=arguments.get("limit"))
        if name == "compare_against_noise_floor":
            return self.compare_against_noise_floor(**arguments)
        if name == "verify_evidence":
            expected_schema = (
                "tinyarch-lab-arena-submission-v1"
                if arguments["signed_bundle"].get("payload", {}).get("schema") == "tinyarch-lab-arena-submission-v1"
                else "tinyarch-lab-gym-evidence-v1"
            )
            return {
                "valid": verify_evidence(arguments["signed_bundle"], self.secret_key, expected_schema=expected_schema)
            }
        if name == "describe_space":
            return _arena_describe_space(self)
        if name == "get_resources":
            return _arena_get_resources(self)
        if name == "read_reference":
            return _arena_read_reference(self, arguments["topic"])
        if name == "quote_experiment":
            return _arena_quote_experiment(self, arguments)
        if name == "run_experiment":
            return _arena_run_experiment(self, arguments)
        if name == "get_job":
            return _arena_get_job(self, arguments["job_id"])
        if name == "get_result":
            return _arena_get_result(self, arguments["job_id"])
        if name == "cancel_job":
            return _arena_cancel_job(self, arguments["job_id"])
        if name == "finalize":
            return _arena_finalize(self, arguments)
        if name == "get_submission":
            return _arena_get_submission(self, arguments.get("submission_id"))
        if name == "submit_candidate_run":
            return self._submit(None, arguments)
        self._ensure_builtin_preset(arguments.get("preset", "dense_gqa"))
        config = self._config(arguments)
        if name == "audit_candidate":
            from tinyarch_lab.protocol.compute import audit_model_cost

            return {
                "config_fingerprint": config.fingerprint,
                "protocol_fingerprint": self.protocol.fingerprint,
                "audit": audit_model_cost(config, optimizer_step_tokens=self.protocol.global_batch_tokens),
            }
        if name == "calibrate_candidate":
            config, report = self._calibrate(config)
            return {"config": config.to_dict(), "config_fingerprint": config.fingerprint, "calibration": report}
        return self._submit(config, arguments)

    def list_runs(self, *, status: str | None = None, limit: int | None = None) -> dict[str, Any]:
        if status is not None and status not in {"reserved", "completed", "failed", "rejected"}:
            raise ValueError("status must be reserved, completed, failed, or rejected")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError("limit must be a positive integer")
        records = []
        if hasattr(self.ledger, "_db") and hasattr(self.ledger, "_lock"):
            with self.ledger._lock:
                rows = self.ledger._db.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()
            run_ids = [row["run_id"] for row in rows]
        else:
            run_ids = list(range(1, self.ledger.get_budget()["used_runs"] + 1))
        for rid in run_ids:
            try:
                rec = self.ledger.get_run(rid)
            except KeyError:
                continue
            if status is not None and rec["status"] != status:
                continue
            evidence = rec.get("evidence") or {}
            payload = evidence.get("payload") or {}
            metrics = payload.get("metrics") or {}
            audit = payload.get("audit") or {}
            records.append(
                {
                    "run_id": rec["run_id"],
                    "status": rec["status"],
                    "allocated_flops": rec["allocated_flops"],
                    "spent_flops": rec["spent_flops"],
                    "released_flops": rec["released_flops"],
                    "candidate_sha256": payload.get("candidate_sha256"),
                    "dev_bpb": metrics.get("dev_bpb"),
                    "steps": metrics.get("steps"),
                    "config_fingerprint": audit.get("config_fingerprint"),
                }
            )
        if limit is not None:
            records = records[-limit:]
        return {"runs": records, "count": len(records), "budget": self.ledger.get_budget()}

    def compare_against_noise_floor(
        self,
        *,
        candidate_scores: Sequence[float] | float | None = None,
        baseline_scores: Sequence[float] | float | None = None,
        candidate_run_ids: Sequence[int] | None = None,
        baseline_run_ids: Sequence[int] | None = None,
        lower_is_better: bool = True,
        z_threshold: float = 2.0,
    ) -> dict[str, Any]:
        def resolve_run_bpbs(run_ids: Sequence[int], label: str) -> list[float]:
            if not run_ids:
                raise ValueError(f"{label} must be nonempty")
            vals = []
            for rid in run_ids:
                if isinstance(rid, bool) or not isinstance(rid, int):
                    raise ValueError(f"{label} entries must be integer run IDs")
                rec = self.ledger.get_run(rid)
                bpb = (((rec.get("evidence") or {}).get("payload") or {}).get("metrics") or {}).get("dev_bpb")
                if isinstance(bpb, bool) or not isinstance(bpb, (int, float)) or not math.isfinite(bpb):
                    raise ValueError(f"Run {rid} has no valid finite dev_bpb metric")
                vals.append(float(bpb))
            return vals

        if candidate_scores is not None and candidate_run_ids is not None:
            raise ValueError("Provide candidate_scores or candidate_run_ids, not both")
        if baseline_scores is not None and baseline_run_ids is not None:
            raise ValueError("Provide baseline_scores or baseline_run_ids, not both")
        if candidate_scores is None:
            if candidate_run_ids is None:
                raise ValueError("Provide candidate_scores or candidate_run_ids")
            candidate_scores = resolve_run_bpbs(candidate_run_ids, "candidate_run_ids")
        if baseline_scores is None:
            if baseline_run_ids is None:
                raise ValueError("Provide baseline_scores or baseline_run_ids")
            baseline_scores = resolve_run_bpbs(baseline_run_ids, "baseline_run_ids")
        return compare_against_noise_floor(
            candidate_scores,
            baseline_scores,
            lower_is_better=lower_is_better,
            z_threshold=z_threshold,
        )

    @classmethod
    def _validate(cls, value: Any, schema: dict[str, Any], _depth: int = 0) -> None:
        if _depth > 16:
            raise ValueError("tool arguments exceed nesting limit")
        types: dict[str, type | tuple[type, ...]] = {
            "object": dict,
            "string": str,
            "number": (int, float),
            "integer": int,
            "array": list,
            "boolean": bool,
        }
        expected_type = schema.get("type")
        if expected_type is not None:
            if not isinstance(value, types[expected_type]) or (
                expected_type in {"number", "integer"} and isinstance(value, bool)
            ):
                raise ValueError("invalid argument type")
        if expected_type in {"number", "integer"}:
            if (
                not math.isfinite(value)
                or value < schema.get("minimum", -math.inf)
                or value > schema.get("maximum", math.inf)
            ):
                raise ValueError("argument outside bounds")
        if expected_type == "string":
            if "minLength" in schema and len(value) < schema["minLength"]:
                raise ValueError("string shorter than minLength")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                raise ValueError("string exceeds maxLength")
        if "enum" in schema:
            if not any(type(value) is type(opt) and value == opt for opt in schema["enum"]):
                raise ValueError("argument not in allowed enum values")
        if expected_type == "array":
            if "minItems" in schema and len(value) < schema["minItems"]:
                raise ValueError("array shorter than minItems")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                raise ValueError("array exceeds maxItems")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for item in value:
                    cls._validate(item, item_schema, _depth + 1)
        if expected_type == "object":
            props = schema.get("properties")
            if props is not None:
                if schema.get("additionalProperties", True) is False and set(value) - set(props):
                    raise ValueError("invalid tool arguments")
                if set(schema.get("required", ())) - set(value):
                    raise ValueError("invalid tool arguments")
                for key, subval in value.items():
                    if key in props:
                        cls._validate(subval, props[key], _depth + 1)
                    elif isinstance(schema.get("additionalProperties"), dict):
                        cls._validate(subval, schema["additionalProperties"], _depth + 1)

    @staticmethod
    def _read_sandbox_bytes(path: Path, *, max_bytes: int) -> bytes | None:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size < 0 or st.st_size > max_bytes:
                return None
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, min(65536, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    return None
                chunks.append(chunk)
            return b"".join(chunks)
        except OSError:
            return None
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    @classmethod
    def _read_sandbox_json(cls, path: Path, *, max_bytes: int = 1_048_576) -> Any | None:
        raw = cls._read_sandbox_bytes(path, max_bytes=max_bytes)
        if raw is None:
            return None
        try:
            return json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeError, ValueError):
            return None

    @classmethod
    def _load_sandbox_pt(
        cls,
        path: Path,
        *,
        max_bytes: int = 33_554_432,
        expected_shape: tuple[int, ...] | None = None,
        max_zip_entries: int = 1024,
        max_uncompressed_bytes: int = 48 * 1024 * 1024,
    ) -> Any | None:
        raw = cls._read_sandbox_bytes(path, max_bytes=max_bytes)
        if raw is None:
            return None
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                infos = zf.infolist()
                if len(infos) > max_zip_entries:
                    return None
                total_uncompressed = 0
                for info in infos:
                    if info.file_size < 0:
                        return None
                    total_uncompressed += info.file_size
                    if total_uncompressed > max_uncompressed_bytes:
                        return None
        except (zipfile.BadZipFile, OSError, ValueError):
            return None
        try:
            import torch

            obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if isinstance(obj, torch.Tensor):
                if expected_shape is not None and obj.shape != expected_shape:
                    return None
                tensors = (obj,)
            elif expected_shape is None and isinstance(obj, dict) and obj and all(isinstance(k, str) for k in obj):
                tensors = tuple(obj.values())
            else:
                return None
            # Compressed storage and expanded tensor views can have very
            # different sizes. Bound logical work before any elementwise op.
            size = 0
            for tensor in tensors:
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.layout != torch.strided
                    or tensor.device.type != "cpu"
                    or tensor.is_quantized
                    or tensor.is_nested
                ):
                    return None
                size += tensor.numel() * tensor.element_size()
                if size > max_bytes:
                    return None
            return obj
        except Exception:
            return None

    @staticmethod
    def _sanitize_failed_calibration(calibration: Any) -> dict[str, Any] | None:
        from tinyarch_lab.protocol.audit import _clean

        if not isinstance(calibration, dict):
            return None
        out: dict[str, Any] = {"matched": False}
        if calibration.get("cost_basis") in ("executed", "algorithmic"):
            out["cost_basis"] = calibration["cost_basis"]
        for num_key in ("rel_error", "tolerance", "anchor_flops_per_token"):
            val = calibration.get(num_key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
                out[num_key] = float(val)
        if calibration.get("adjusted_field") in ("d_ff", "moe_expert_dim"):
            out["adjusted_field"] = calibration["adjusted_field"]
        for int_key in ("original_width", "calibrated_width", "evaluations"):
            val = calibration.get(int_key)
            if type(val) is int and val >= 0:
                out[int_key] = val
        bounds = calibration.get("search_bounds")
        if isinstance(bounds, list) and len(bounds) == 2 and all(type(x) is int and x >= 0 for x in bounds):
            out["search_bounds"] = list(bounds)
        reasons = calibration.get("reasons")
        if isinstance(reasons, list):
            out["reasons"] = [str(r)[:256] for r in reasons[:8] if isinstance(r, str)]
        cleaned: dict[str, Any] = _clean(out, _host_identities())
        try:
            json.dumps(cleaned, allow_nan=False)
        except (TypeError, ValueError):
            return {"matched": False}
        return cleaned

    @staticmethod
    def _validate_and_sanitize_metrics(
        raw_metrics: Any,
        *,
        steps: int,
        seq_len: int,
        gates: list[str],
        expected_dev_bytes: int | None = None,
    ) -> dict[str, Any] | None:
        from tinyarch_lab.protocol.audit import _clean

        if not isinstance(raw_metrics, dict):
            return None
        required = {"steps", "train_losses", "dev_bpb", "dev_bytes", "optimizer", "gates", "benchmark_complete"}
        allowed = required | ({"telemetry_health"} if "telemetry_health" in gates else set())
        if not required <= set(raw_metrics) or (set(raw_metrics) - allowed):
            return None
        if type(raw_metrics["steps"]) is not int or raw_metrics["steps"] != steps:
            return None
        losses = raw_metrics["train_losses"]
        if not isinstance(losses, list) or len(losses) != steps:
            return None
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in losses):
            return None
        dev_bpb = raw_metrics["dev_bpb"]
        if (
            isinstance(dev_bpb, bool)
            or not isinstance(dev_bpb, (int, float))
            or not math.isfinite(dev_bpb)
            or dev_bpb <= 0
        ):
            return None
        target_dev_bytes = seq_len if expected_dev_bytes is None else expected_dev_bytes
        if type(raw_metrics["dev_bytes"]) is not int or raw_metrics["dev_bytes"] != target_dev_bytes:
            return None
        if raw_metrics["optimizer"] != "adamw" or raw_metrics["benchmark_complete"] is not False:
            return None
        gate_map = raw_metrics["gates"]
        if not isinstance(gate_map, dict) or set(gate_map) != set(gates):
            return None
        if any(type(v) is not bool or v is not True for v in gate_map.values()):
            return None
        if "telemetry_health" in raw_metrics:
            th = raw_metrics["telemetry_health"]
            if not isinstance(th, dict) or set(th) != {"passed", "alerts", "max_grad_norm", "steps_checked"}:
                return None
            if th["passed"] is not True or type(th["steps_checked"]) is not int or th["steps_checked"] != steps:
                return None
            if (
                isinstance(th["max_grad_norm"], bool)
                or not isinstance(th["max_grad_norm"], (int, float))
                or not math.isfinite(th["max_grad_norm"])
                or th["max_grad_norm"] < 0
            ):
                return None
            if not isinstance(th["alerts"], list) or any(not isinstance(a, str) for a in th["alerts"]):
                return None
        cleaned: dict[str, Any] = _clean(raw_metrics, _host_identities())
        try:
            json.dumps(cleaned, allow_nan=False)
        except (TypeError, ValueError):
            return None
        return cleaned

    def _verify_prepared_and_compute_charge(
        self,
        prepared: Any,
        arguments: dict[str, Any],
        package: dict[str, Any] | None,
        steps: int,
        gates: list[str],
    ) -> tuple[str | None, Any, dict[str, Any] | None]:
        """Independently compute/verify calibrated config, cost audit, and FLOPs charge."""
        from tinyarch_lab.models.config import LMConfig
        from tinyarch_lab.protocol.audit import _clean, build_run_audit
        from tinyarch_lab.protocol.compute import MUON_OPTIMIZERS, OPTIMIZER_COST_KEYS

        if not isinstance(prepared, dict) or not {"config", "calibration", "audit", "charged_flops"} <= set(prepared):
            return "preflight_tampering_detected", None, None
        calibration = prepared["calibration"]
        if not isinstance(calibration, dict) or not calibration.get("matched"):
            return "cost_calibration_failed", self._sanitize_failed_calibration(calibration), None

        raw_cfg = prepared["config"]
        if not isinstance(raw_cfg, dict):
            return "preflight_tampering_detected", None, None
        try:
            self._validate_raw_config(raw_cfg)
            cfg = LMConfig.from_dict(raw_cfg)
            self._validate_config_bounds(cfg)
            cfg.validate()
        except (ValueError, TypeError, OverflowError):
            return "preflight_tampering_detected", None, None

        calibrated_field = "moe_expert_dim" if cfg.ffn in ("moe", "latent_moe") or cfg.loop_mode == "foil" else "d_ff"
        submitted_overrides = arguments.get("config", {})
        if not isinstance(submitted_overrides, dict):
            return "preflight_tampering_detected", None, None
        if any(k in submitted_overrides for k in ("name", "description", "plugin", "plugin_options")):
            return "preflight_tampering_detected", None, None

        from .worker import validation_forward_count

        validation_forwards = validation_forward_count(gates)
        expected_train_meta = {
            "benchmark_complete": False,
            "dataset": "deterministic synthetic byte-token split",
            "execution_optimizer": "adamw",
            "training_steps": steps,
            "training_tokens": steps * cfg.seq_len,
            "validation_forward_passes": validation_forwards,
        }
        is_plugin_pkg = package is not None and set(package["files"]) != {"architecture.json"}
        anchor_cost: float | None = None
        anchor_audit: dict[str, Any] | None = None
        if not is_plugin_pkg:
            # Trusted builtin / pure-architecture config: controller computes exact audit & charge.
            expected_orig = self._config(arguments)
            if package is not None:
                arch_raw = json.loads(package["files"]["architecture.json"], parse_constant=_reject_json_constant)
                if not isinstance(arch_raw, dict):
                    return "preflight_tampering_detected", None, None
                arch_plugin = arch_raw.get("plugin")
                if not _IN_WORKER_SUBPROCESS and arch_plugin:
                    try:
                        self._ensure_builtin_preset(str(arch_plugin))
                    except ValueError:
                        return "preflight_tampering_detected", None, None
                if arch_raw != expected_orig.to_dict():
                    return "preflight_tampering_detected", None, None
            expected_cfg, expected_cal = self._calibrate(expected_orig)
            if raw_cfg != expected_cfg.to_dict() or not expected_cal.get("matched"):
                return "preflight_tampering_detected", None, None
            cost_audit = expected_cal["audit"]
            audit_record = build_run_audit(
                expected_cfg,
                self.protocol,
                cost_audit,
                expected_train_meta,
            )
            worker_audit = prepared.get("audit")
            if not isinstance(worker_audit, dict):
                return "preflight_tampering_detected", None, None
            if (
                worker_audit.get("config_fingerprint") != expected_cfg.fingerprint
                or worker_audit.get("protocol_fingerprint") != self.protocol.fingerprint
            ):
                return "preflight_tampering_detected", None, None
            worker_cost = worker_audit.get("cost_audit")
            if not isinstance(worker_cost, dict) or _stable_cost_audit(worker_cost) != _stable_cost_audit(cost_audit):
                return "preflight_tampering_detected", None, None
        else:
            if package is None:
                return "preflight_tampering_detected", None, None
            # Uploaded plugin: verify submitted config overrides & cost invariants without importing plugin in-process.
            preset_name = arguments.get("preset")
            if raw_cfg.get("name") != preset_name:
                return "preflight_tampering_detected", None, None
            manifest_raw = package["files"].get(f"plugin/{preset_name}/method.json")
            if manifest_raw is None:
                return "preflight_tampering_detected", None, None
            manifest = json.loads(manifest_raw, parse_constant=_reject_json_constant)
            config_aliases = manifest.get("config_fields", {})
            default_opts = manifest.get("options", {})
            plugin_opts_map = dict(getattr(cfg, "plugin_options", ()))
            cfg_dict = cfg.to_dict()
            for key, val in submitted_overrides.items():
                if key == calibrated_field:
                    continue
                if key in LMConfig.__dataclass_fields__:
                    expected_val = list(val) if isinstance(val, tuple) else val
                    if cfg_dict.get(key) != expected_val:
                        return "preflight_tampering_detected", None, None
                elif key in config_aliases:
                    aliased = config_aliases[key]
                    if aliased != calibrated_field and cfg_dict.get(aliased) != val:
                        return "preflight_tampering_detected", None, None
                elif key in default_opts:
                    actual_opt = plugin_opts_map.get(key, default_opts[key])
                    norm_actual = list(actual_opt) if isinstance(actual_opt, tuple) else actual_opt
                    if norm_actual != val:
                        return "preflight_tampering_detected", None, None
                else:
                    return "preflight_tampering_detected", None, None
            worker_audit = prepared["audit"]
            if not isinstance(worker_audit, dict) or not isinstance(worker_audit.get("cost_audit"), dict):
                return "preflight_tampering_detected", None, None
            if (
                worker_audit.get("schema") != "tinyarch-lab-audit-v1"
                or worker_audit.get("schema_version") != "tinyarch-lab-audit-v1"
                or worker_audit.get("config_fingerprint") != cfg.fingerprint
                or worker_audit.get("protocol_fingerprint") != self.protocol.fingerprint
                or worker_audit.get("config") != raw_cfg
                or worker_audit.get("protocol") != json.loads(json.dumps(asdict(self.protocol), allow_nan=False))
                or worker_audit.get("metrics") != expected_train_meta
            ):
                return "preflight_tampering_detected", None, None
            cost_audit = worker_audit["cost_audit"]
            cal_audit = calibration.get("audit")
            if not isinstance(cal_audit, dict) or _stable_cost_audit(cost_audit) != _stable_cost_audit(cal_audit):
                return "preflight_tampering_detected", None, None
            if (
                cost_audit.get("config_fingerprint") != cfg.fingerprint
                or cost_audit.get("batch_size") != 1
                or cost_audit.get("seq_len") != self.protocol.seq_len
                or cost_audit.get("optimizer_step_tokens") != self.protocol.global_batch_tokens
                or cost_audit.get("zero_real_weight_allocation") is not True
                or cost_audit.get("unknown_ops") != {}
            ):
                return "preflight_tampering_detected", None, None
            anchor_cost, anchor_audit = self._anchor_audit(cfg)
            cal_flops = cost_audit.get("calibration_flops_per_token")
            if (
                isinstance(cal_flops, bool)
                or not isinstance(cal_flops, (int, float))
                or not math.isfinite(cal_flops)
                or cal_flops <= 0
            ):
                return "preflight_tampering_detected", None, None
            tol = min(0.01, self.protocol.preflight_flops_tol)
            if abs(float(cal_flops) / anchor_cost - 1.0) > tol:
                return "preflight_tampering_detected", None, None
            audit_record = _clean(worker_audit, _host_identities())
            try:
                json.dumps(audit_record, allow_nan=False)
            except (TypeError, ValueError):
                return "preflight_tampering_detected", None, None

        fwd = cost_audit.get("forward_flops")
        bwd = cost_audit.get("backward_flops")
        params_total = cost_audit.get("params_total")
        opt_map = cost_audit.get("optimizer_flops_by_name")
        opt_key = OPTIMIZER_COST_KEYS.get(self.protocol.optimizer)
        opt_flops = opt_map.get(opt_key) if (isinstance(opt_map, dict) and opt_key) else None
        adamw_flops = opt_map.get("adamw") if isinstance(opt_map, dict) else None
        if (
            isinstance(fwd, bool)
            or not isinstance(fwd, int)
            or fwd <= 0
            or isinstance(bwd, bool)
            or not isinstance(bwd, int)
            or bwd <= 0
            or isinstance(opt_flops, bool)
            or not isinstance(opt_flops, int)
            or opt_flops <= 0
            or isinstance(adamw_flops, bool)
            or not isinstance(adamw_flops, int)
            or adamw_flops <= 0
            or isinstance(params_total, bool)
            or not isinstance(params_total, int)
            or params_total <= 0
        ):
            return "preflight_tampering_detected", None, None
        if bwd < fwd or adamw_flops < 10 * params_total:
            return "preflight_tampering_detected", None, None
        if anchor_cost is None or anchor_audit is None:
            anchor_cost, anchor_audit = self._anchor_audit(cfg)
        anchor_fwd_bwd = int(anchor_audit["forward_flops"]) + int(anchor_audit["backward_flops"])
        if (fwd + bwd) < 0.5 * anchor_fwd_bwd:
            return "preflight_tampering_detected", None, None

        seq_len = self.protocol.seq_len
        step_tokens = self.protocol.global_batch_tokens
        max_opt_per_param = (
            max(256, 256 * max(1, step_tokens))
            if opt_key in MUON_OPTIMIZERS or opt_key in ("soap_hybrid", "galore_hybrid", "hyperball_hybrid", "muonh")
            else 64
        )
        if opt_flops > max_opt_per_param * params_total:
            return "preflight_tampering_detected", None, None
        expected_mode = "algorithmic" if cfg.ffn in ("moe", "latent_moe") or cfg.loop_mode == "foil" else "executed"
        if cost_audit.get("cost_basis") != expected_mode or calibration.get("cost_basis") != expected_mode:
            return "preflight_tampering_detected", None, None
        exec_total = float(fwd + bwd) + float(opt_flops) * float(seq_len) / float(step_tokens)
        exec_per_tok = exec_total / float(seq_len)
        reported_exec_map = cost_audit.get("flops_per_token_by_optimizer")
        reported_exec = reported_exec_map.get(opt_key) if isinstance(reported_exec_map, dict) else None
        if (
            isinstance(reported_exec, bool)
            or not isinstance(reported_exec, (int, float))
            or not math.isfinite(reported_exec)
            or reported_exec <= 0
        ):
            return "preflight_tampering_detected", None, None
        if self.protocol.optimizer == "muon_clip":
            if float(reported_exec) < exec_per_tok * (1.0 - 1e-6) or float(reported_exec) > exec_per_tok * 1.15:
                return "preflight_tampering_detected", None, None
        elif abs(float(reported_exec) - exec_per_tok) / max(1e-12, exec_per_tok) > 1e-6:
            return "preflight_tampering_detected", None, None

        cal_flops_val = float(cost_audit["calibration_flops_per_token"])
        if expected_mode == "executed":
            if abs(cal_flops_val - float(reported_exec)) / max(1e-12, float(reported_exec)) > 1e-6:
                return "preflight_tampering_detected", None, None
            if (
                self.protocol.optimizer != "muon_clip"
                and abs(cal_flops_val - exec_per_tok) / max(1e-12, exec_per_tok) > 1e-6
            ):
                return "preflight_tampering_detected", None, None
        else:
            discount = cost_audit.get("sparse_discount_ratio")
            if (
                isinstance(discount, bool)
                or not isinstance(discount, (int, float))
                or not math.isfinite(discount)
                or not 0.0 <= float(discount) <= 1.0
            ):
                return "preflight_tampering_detected", None, None
            if cfg.moe_balance == "relu_routing":
                max_discount = 0.0
            elif cfg.moe_balance == "zero_expert_top_p":
                max_discount = max(0.0, 1.0 - float(cfg.moe_top_p))
            else:
                max_discount = max(
                    0.0,
                    (float(cfg.moe_num_experts) - float(cfg.moe_top_k)) / float(max(1, cfg.moe_num_experts)),
                )
            if float(discount) > max_discount + 1e-6:
                return "preflight_tampering_detected", None, None
            alg_per_tok = (
                (float(fwd + bwd) * (1.0 - float(discount))) + float(opt_flops) * float(seq_len) / float(step_tokens)
            ) / float(seq_len)
            if self.protocol.optimizer == "muon_clip":
                monitor_per_tok = float(reported_exec) - exec_per_tok
                if (
                    abs(cal_flops_val - (alg_per_tok + monitor_per_tok)) / max(1e-12, alg_per_tok + monitor_per_tok)
                    > 1e-5
                ):
                    return "preflight_tampering_detected", None, None
            elif abs(cal_flops_val - alg_per_tok) / max(1e-12, alg_per_tok) > 1e-5:
                return "preflight_tampering_detected", None, None

        fwd_per_tok = cost_audit.get("forward_flops_per_token")
        bwd_per_tok = cost_audit.get("backward_flops_per_token")
        if (
            isinstance(fwd_per_tok, bool)
            or not isinstance(fwd_per_tok, (int, float))
            or not math.isfinite(fwd_per_tok)
            or abs(float(fwd_per_tok) - fwd / seq_len) / max(1e-12, fwd / seq_len) > 1e-6
            or isinstance(bwd_per_tok, bool)
            or not isinstance(bwd_per_tok, (int, float))
            or not math.isfinite(bwd_per_tok)
            or abs(float(bwd_per_tok) - bwd / seq_len) / max(1e-12, bwd / seq_len) > 1e-6
            or cost_audit.get("optimizer_flops") != opt_flops
            or cost_audit.get("theory_flops") != fwd + bwd + opt_flops
        ):
            return "preflight_tampering_detected", None, None

        controller_charge = steps * (fwd + bwd + adamw_flops) + validation_forwards * fwd
        if type(prepared.get("charged_flops")) is not int or prepared.get("charged_flops") != controller_charge:
            return "preflight_tampering_detected", None, None
        return None, calibration, {"charge": controller_charge, "audit": audit_record, "config": raw_cfg}

    @staticmethod
    def _lock_readonly_tree(root: Path) -> None:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
            for fname in filenames:
                os.chmod(Path(dirpath) / fname, 0o444)
            for dname in dirnames:
                os.chmod(Path(dirpath) / dname, 0o555)
        os.chmod(root, 0o555)

    @staticmethod
    def _unlock_tree(root: Path) -> None:
        # Unlinking needs writable directories only. Anchor descent to open
        # directory descriptors so substitutions cannot redirect a chmod.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

        def unlock(fd):
            os.fchmod(fd, 0o700)
            for name in os.listdir(fd):
                try:
                    child = os.open(name, flags, dir_fd=fd)
                except OSError:
                    continue
                try:
                    unlock(child)
                finally:
                    os.close(child)

        try:
            fd = os.open(root, flags)
        except OSError:
            return
        try:
            unlock(fd)
        finally:
            os.close(fd)

    @classmethod
    def _score_eval_outputs(
        cls,
        eval_outputs: Any,
        *,
        eval_y: Any,
        steps: int,
        seq_len: int,
        vocab_size: int,
        gates: list[str],
        cost_audit: dict[str, Any],
        causal_cut: int | None = None,
        require_suffix_sensitivity: bool = True,
    ) -> tuple[dict[str, Any] | None, str]:
        import torch

        from .worker import CRITICAL_TELEMETRY_ALERTS, GATES

        if not isinstance(eval_outputs, dict):
            return None, "invalid_result"
        allowed_keys = {"logits", "perturbed_logits", "reloaded_logits", "train_losses", "telemetry_health"}
        if set(eval_outputs) - allowed_keys:
            return None, "invalid_result"
        train_losses = eval_outputs.get("train_losses")
        if not isinstance(train_losses, list) or len(train_losses) != steps:
            return None, "invalid_result"
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in train_losses):
            return None, "invalid_result"

        if not isinstance(eval_y, torch.Tensor) or eval_y.ndim not in (1, 2) or eval_y.shape[0] < 1:
            return None, "invalid_result"
        eval_batch = int(eval_y.shape[0])
        if eval_y.ndim == 2 and eval_y.shape[1] != seq_len:
            return None, "invalid_result"
        dev_bytes = int(eval_y.numel())

        logits = eval_outputs.get("logits")
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (eval_batch, seq_len, vocab_size)
            or not logits.dtype.is_floating_point
            or not bool(torch.isfinite(logits).all())
        ):
            return None, "invalid_result"

        if eval_y.ndim == 1:
            ce = torch.nn.functional.cross_entropy(
                logits[:, -1, :].float(),
                eval_y,
            )
        else:
            ce = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                eval_y.reshape(-1),
            )
        dev_bpb = float(ce) / math.log(2)
        if not math.isfinite(dev_bpb) or dev_bpb <= 0:
            return None, "invalid_result"

        cut = seq_len // 2 if causal_cut is None else int(causal_cut)
        if not 1 <= cut < seq_len:
            return None, "invalid_result"

        gate_map: dict[str, bool] = {}
        for gate in gates:
            if gate in ("construction", "numerical"):
                gate_map[gate] = True
            elif gate == "cost_coverage":
                gate_map[gate] = not bool(cost_audit.get("unknown_ops"))
            elif gate == "causal":
                perturbed = eval_outputs.get("perturbed_logits")
                if (
                    not isinstance(perturbed, torch.Tensor)
                    or perturbed.shape != logits.shape
                    or perturbed.dtype != logits.dtype
                    or not bool(torch.isfinite(perturbed).all())
                ):
                    return None, "invalid_result"
                prefix_ok = bool(torch.allclose(logits[:, :cut], perturbed[:, :cut], atol=1e-5, rtol=1e-5))
                suffix_ok = (not require_suffix_sensitivity) or bool(
                    float((logits[:, cut:] - perturbed[:, cut:]).abs().max()) > 1e-6
                )
                gate_map[gate] = prefix_ok and suffix_ok
            elif gate == "checkpoint":
                reloaded = eval_outputs.get("reloaded_logits")
                if (
                    not isinstance(reloaded, torch.Tensor)
                    or reloaded.shape != logits.shape
                    or reloaded.dtype != logits.dtype
                    or not bool(torch.isfinite(reloaded).all())
                ):
                    return None, "invalid_result"
                gate_map[gate] = bool(torch.equal(logits, reloaded))
            elif gate == "telemetry_health":
                th = eval_outputs.get("telemetry_health")
                if not isinstance(th, dict) or set(th) != {"passed", "alerts", "max_grad_norm", "steps_checked"}:
                    return None, "invalid_result"
                if (
                    not isinstance(th["passed"], bool)
                    or type(th["steps_checked"]) is not int
                    or th["steps_checked"] != steps
                    or isinstance(th["max_grad_norm"], bool)
                    or not isinstance(th["max_grad_norm"], (int, float))
                    or not math.isfinite(th["max_grad_norm"])
                    or th["max_grad_norm"] < 0
                    or not isinstance(th["alerts"], list)
                    or any(not isinstance(a, str) for a in th["alerts"])
                ):
                    return None, "invalid_result"
                fatal = set(th["alerts"]) & CRITICAL_TELEMETRY_ALERTS
                gate_map[gate] = bool(th["passed"] is True and not fatal)

        raw_metrics: dict[str, Any] = {
            "steps": steps,
            "train_losses": [float(v) for v in train_losses],
            "dev_bpb": dev_bpb,
            "dev_bytes": dev_bytes,
            "optimizer": "adamw",
            "gates": gate_map,
            "benchmark_complete": False,
        }
        if "telemetry_health" in gates:
            raw_metrics["telemetry_health"] = eval_outputs["telemetry_health"]

        if not gate_map or not set(GATES) <= set(gate_map) or not all(v is True for v in gate_map.values()):
            return None, "gate_failed"
        metrics = cls._validate_and_sanitize_metrics(
            raw_metrics,
            steps=steps,
            seq_len=seq_len,
            gates=gates,
            expected_dev_bytes=dev_bytes,
        )
        if metrics is None:
            return None, "invalid_result"
        return metrics, "completed"

    def _submit(self, config, arguments):
        import torch

        from tinyarch_lab.models.registry import PRESETS

        from .worker import ALL_GATES, GATES, PROBE_BATCH_SIZE

        gates = arguments.get("validate_gates", list(GATES))
        if not isinstance(gates, list) or not gates:
            raise ValueError("validate_gates must be a non-empty list")
        if any(not isinstance(g, str) or g not in ALL_GATES for g in gates):
            raise ValueError("unknown validation gate")
        if not set(GATES) <= set(gates):
            raise ValueError("validate_gates must include all core gates")
        steps = arguments.get("steps", 2)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 8:
            raise ValueError("steps must be an integer in [1, 8]")
        files = arguments.get("files")
        package = package_candidate(files) if files is not None else None
        if package:
            names = set(package["files"])
            if names != {"architecture.json"}:
                parts = [Path(n).parts for n in names]
                roots = {p[1] for p in parts if len(p) >= 3 and p[0] == "plugin"}
                if len(roots) != 1 or any(len(p) < 3 or p[0] != "plugin" for p in parts):
                    raise ValueError("expected architecture.json or one plugin package")
                name = next(iter(roots))
                if not {f"plugin/{name}/method.json", f"plugin/{name}/__init__.py"} <= names:
                    raise ValueError("plugin declaration and implementation required")
                if arguments.get("preset", name) != name:
                    raise ValueError("package and requested preset differ")
                arguments = dict(arguments, preset=name)
        preset_name = arguments.get("preset", "dense_gqa")
        has_external_method_paths = bool(os.environ.get("TINYARCH_LAB_METHOD_PATHS", "").strip())
        is_trusted_builtin = package is None and not has_external_method_paths and preset_name in PRESETS
        if not is_trusted_builtin and self.sandbox.mode not in ("bwrap", "docker") and not self.allow_unisolated:
            raise RuntimeError(
                "isolated_sandbox_required: untrusted candidate execution requires 'bwrap' or 'docker' isolation "
                "(pass allow_unisolated=True or set TINYARCH_LAB_ALLOW_UNISOLATED=1 for trusted local dev/tests)"
            )
        if is_trusted_builtin:
            self._config(arguments)
        with self._worker_lock:
            root = Path(tempfile.mkdtemp(prefix="tinyarch-lab-candidate-"))
            stage1_in = root / "stage1_in"
            stage1_out = root / "stage1_out"
            stage2_in = root / "stage2_in"
            stage2_out = root / "stage2_out"
            out_mode = 0o777 if self.sandbox.mode == "docker" else 0o700
            request = {
                "arguments": {k: v for k, v in arguments.items() if k != "files"},
                "protocol": asdict(self.protocol),
            }
            request_json = json.dumps(request, allow_nan=False)
            source_root = str(Path(__file__).resolve().parents[2])
            if self.sandbox.mode == "docker":
                py_exe = self.sandbox.container_python
                script = (
                    "import sys;import tinyarch_lab.gym.server as _s;_s._IN_WORKER_SUBPROCESS=True;"
                    "from tinyarch_lab.gym.worker import main;main(sys.argv[1],sys.argv[2],sys.argv[3])"
                )
            else:
                py_exe = sys.executable
                script = (
                    "import sys;sys.path.insert(0," + repr(source_root) + ");"
                    "import tinyarch_lab.gym.server as _s;_s._IN_WORKER_SUBPROCESS=True;"
                    "from tinyarch_lab.gym.worker import main;main(sys.argv[1],sys.argv[2],sys.argv[3])"
                )

            def populate_input_dir(in_dir: Path, pkg: dict[str, Any] | None, req_json: str = request_json) -> None:
                in_dir.mkdir(parents=True, exist_ok=True)
                if pkg:
                    for fname, content in pkg["files"].items():
                        target = in_dir / fname
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(content, encoding="utf-8")
                (in_dir / "request.json").write_text(req_json, encoding="utf-8")

            def launch(stage: str, in_dir: Path, out_dir: Path):
                in_resolved = str(in_dir.resolve())
                out_arg = "." if self.sandbox.mode == "docker" else str(out_dir.resolve())
                env = {"TINYARCH_LAB_METHOD_PATHS": str(in_dir.resolve() / "plugin")}
                if self.sandbox.mode == "docker":
                    ro_paths = [in_resolved]
                else:
                    ro_paths = [str(Path(source_root) / "tinyarch_lab"), in_resolved]
                return self.sandbox.run_bounded(
                    [py_exe, "-I", "-c", script, stage, in_resolved, out_arg],
                    arguments.get("timeout_s", 30),
                    workdir=str(out_dir),
                    environment=env,
                    readonly_paths=ro_paths,
                )

            try:
                populate_input_dir(stage1_in, package)
                self._lock_readonly_tree(stage1_in)
                stage1_out.mkdir(parents=True, exist_ok=True)
                os.chmod(stage1_out, out_mode)

                result = launch("prepare", stage1_in, stage1_out)
                if not result["ok"]:
                    return {"status": "rejected", "reason": "candidate_preflight_failed"}
                prepared = self._read_sandbox_json(stage1_out / "prepared.json", max_bytes=1_048_576)
                if prepared is None:
                    return {"status": "rejected", "reason": "candidate_preflight_failed"}
                err_reason, cal_info, verified = self._verify_prepared_and_compute_charge(
                    prepared, arguments, package, steps, list(gates)
                )
                if err_reason is not None or verified is None:
                    resp: dict[str, Any] = {"status": "rejected", "reason": err_reason or "candidate_preflight_failed"}
                    if cal_info is not None:
                        resp["calibration"] = cal_info
                    return resp
                if package is None:
                    package = package_candidate({"architecture.json": json.dumps(verified["config"], sort_keys=True)})
                charge = verified["charge"]

                # Stage 2 trains ONLY; held-out eval inputs never enter the training sandbox.
                populate_input_dir(stage2_in, package)
                verified_prepared = {
                    "config": verified["config"],
                    "calibration": {"audit": {"unknown_ops": verified["audit"]["cost_audit"].get("unknown_ops", {})}},
                    "controller_eval": True,
                }
                prepared_json = json.dumps(verified_prepared, allow_nan=False)
                (stage2_in / "prepared.json").write_text(prepared_json, encoding="utf-8")
                self._lock_readonly_tree(stage2_in)

                stage2_out.mkdir(parents=True, exist_ok=True)
                os.chmod(stage2_out, out_mode)
                model_state_path = stage2_out / "model_state.pt"
                train_summary_path = stage2_out / "train_summary.json"
                for artifact_path in (model_state_path, train_summary_path):
                    if artifact_path.is_symlink() or artifact_path.exists():
                        artifact_path.unlink()

                reservation = self.ledger.reserve(charge)
                run_id = reservation["run_id"]
                if reservation["status"] == "rejected":
                    return {"run_id": run_id, "status": "rejected", "reason": "budget_exhausted"}
                try:
                    result = launch("train", stage2_in, stage2_out)
                    metrics = None
                    check_status = result["status"]
                    if result["ok"]:
                        train_summary = self._read_sandbox_json(train_summary_path, max_bytes=1_048_576)
                        model_state = self._load_sandbox_pt(model_state_path, max_bytes=33_554_432)
                        if not isinstance(train_summary, dict) or not isinstance(model_state, dict):
                            check_status = "invalid_result"
                        else:
                            seq_len = verified["config"]["seq_len"]
                            vocab_size = verified["config"]["vocab_size"]
                            vocab_bound = max(2, min(256, vocab_size))
                            eval_batch = PROBE_BATCH_SIZE
                            heldout_gen = torch.Generator().manual_seed(secrets.randbits(63))
                            eval_rows = torch.randint(
                                vocab_bound,
                                (eval_batch, seq_len + 1),
                                generator=heldout_gen,
                                dtype=torch.long,
                            )
                            eval_x = eval_rows[:, :-1].clone()
                            eval_y = eval_rows[:, -1].clone()
                            lo = max(1, seq_len // 4)
                            hi = max(lo, min(seq_len - 1, (3 * seq_len) // 4))
                            causal_cut = lo + secrets.randbelow(hi - lo + 1)
                            eval_x_perturbed = eval_x.clone()
                            eval_x_perturbed[:, causal_cut:] = (eval_x_perturbed[:, causal_cut:] + 1) % vocab_bound

                            def run_eval_probe(
                                probe_name: str, eval_tensor: torch.Tensor, *, seed_offset: int = 0
                            ) -> tuple[bool, Any, str]:
                                eval_in = root / f"{probe_name}_in"
                                eval_out = root / f"{probe_name}_out"
                                probe_req = copy.deepcopy(request)
                                probe_req["protocol"]["seed"] = int(self.protocol.seed) + seed_offset
                                populate_input_dir(eval_in, package, json.dumps(probe_req, allow_nan=False))
                                (eval_in / "prepared.json").write_text(prepared_json, encoding="utf-8")
                                torch.save(model_state, eval_in / "model_state.pt")
                                torch.save(eval_tensor, eval_in / "eval_x.pt")
                                self._lock_readonly_tree(eval_in)
                                eval_out.mkdir(parents=True, exist_ok=True)
                                os.chmod(eval_out, out_mode)
                                probe_res = launch("eval", eval_in, eval_out)
                                if not probe_res["ok"]:
                                    return False, None, probe_res["status"]
                                tensor = self._load_sandbox_pt(
                                    eval_out / "eval_logits.pt",
                                    max_bytes=33_554_432,
                                    expected_shape=(eval_batch, seq_len, vocab_size),
                                )
                                if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                                    return False, None, "invalid_result"
                                return True, tensor, "completed"

                            ok_clean, logits, check_status = run_eval_probe("eval_clean", eval_x, seed_offset=0)
                            ok_causal, perturbed_logits, causal_status = (
                                run_eval_probe("eval_causal", eval_x_perturbed, seed_offset=0)
                                if ok_clean and "causal" in gates
                                else (False, None, check_status)
                            )
                            if ok_clean and "causal" in gates and not ok_causal:
                                check_status = causal_status
                            ok_ckpt, reloaded_logits, ckpt_status = (
                                run_eval_probe("eval_ckpt", eval_x, seed_offset=999)
                                if ok_clean and ok_causal and "checkpoint" in gates
                                else (False, None, check_status)
                            )
                            if ok_clean and ok_causal and "checkpoint" in gates and not ok_ckpt:
                                check_status = ckpt_status

                            if (
                                ok_clean
                                and ("causal" not in gates or ok_causal)
                                and ("checkpoint" not in gates or ok_ckpt)
                            ):
                                eval_outputs: dict[str, Any] = {
                                    "train_losses": train_summary.get("train_losses"),
                                    "logits": logits,
                                }
                                if "causal" in gates:
                                    eval_outputs["perturbed_logits"] = perturbed_logits
                                if "checkpoint" in gates:
                                    eval_outputs["reloaded_logits"] = reloaded_logits
                                if "telemetry_health" in train_summary:
                                    eval_outputs["telemetry_health"] = train_summary["telemetry_health"]
                                metrics, check_status = self._score_eval_outputs(
                                    eval_outputs,
                                    eval_y=eval_y,
                                    steps=steps,
                                    seq_len=seq_len,
                                    vocab_size=vocab_size,
                                    gates=list(gates),
                                    cost_audit=verified["audit"]["cost_audit"],
                                    causal_cut=causal_cut,
                                    require_suffix_sensitivity=True,
                                )
                    status = "completed" if (result["ok"] and metrics is not None) else "failed"
                    payload = {
                        "schema": "tinyarch-lab-gym-evidence-v1",
                        "run_id": run_id,
                        "status": status,
                        "candidate_sha256": package["sha256"],
                        "charged_flops": charge,
                        "accounting": "audited training and validation operation costs; failed workers charged their reservation",
                        "audit": verified["audit"],
                        "metrics": metrics,
                        "check_status": check_status,
                    }
                    signed = sign_evidence(payload, self.secret_key)
                    self.ledger.settle(run_id, charge, status, signed)
                    return {"run_id": run_id, "status": status, "evidence": signed}
                except BaseException:
                    self.ledger.settle(run_id, charge, "failed")
                    raise
            finally:
                self._unlock_tree(root)
                shutil.rmtree(root, ignore_errors=True)

    def handle_mcp_request(self, req):
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
        notification = "id" not in req
        response = {"jsonrpc": "2.0", "id": req.get("id")}
        try:
            method = req["method"]
            params = req.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("invalid params")
            result: dict[str, Any]
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "tinyarch-lab-gym", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": self.list_mcp_tools()}
            elif method == "tools/call":
                if "arguments" in params:
                    call_args = params["arguments"]
                    if not isinstance(call_args, dict):
                        raise ValueError("invalid tool arguments")
                else:
                    call_args = {}
                value = self.call(params.get("name"), call_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(value, allow_nan=False)}],
                    "structuredContent": value,
                    "isError": False,
                }
            elif method == "ping" or method.startswith("notifications/"):
                result = {}
            else:
                response["error"] = {"code": -32601, "message": "Method not found"}
                return None if notification else response
            response["result"] = result
        except (ValueError, TypeError, KeyError):
            response["error"] = {"code": -32602, "message": "Invalid tool arguments or candidate"}
        except Exception:
            response["error"] = {"code": -32603, "message": "Tool execution failed"}
        return None if notification else response

    def serve_stdio(self, input_stream=None, output_stream=None, *, max_line_bytes: int = 2_097_152):
        source: Any = input_stream or sys.stdin
        target: Any = output_stream or sys.stdout
        has_readline = hasattr(source, "readline")

        def _write_line(payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, allow_nan=False) + "\n"
            try:
                target.write(encoded)
            except TypeError:
                target.write(encoded.encode("utf-8"))
            target.flush()

        while True:
            if has_readline:
                line = source.readline(max_line_bytes + 1)
                if not line:
                    break
                newline = b"\n" if isinstance(line, bytes) else "\n"
                if len(line) > max_line_bytes and not line.endswith(newline):
                    while True:
                        chunk = source.readline(65536)
                        if not chunk or chunk.endswith(newline):
                            break
                    _write_line(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                    )
                    continue
            else:
                try:
                    line = next(source)
                except StopIteration:
                    break
            if isinstance(line, bytes):
                if len(line) > max_line_bytes:
                    _write_line(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                    )
                    continue
                try:
                    line = line.decode("utf-8")
                except UnicodeDecodeError:
                    _write_line({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    continue
            elif len(line.encode("utf-8")) > max_line_bytes:
                _write_line(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Request line too large"}}
                )
                continue
            if not line.strip():
                continue
            try:
                response = self.handle_mcp_request(json.loads(line, parse_constant=_reject_json_constant))
            except (ValueError, TypeError):
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            if response is not None:
                _write_line(response)

    def start_http_server(
        self,
        host="127.0.0.1",
        port=0,
        *,
        auth_token: str | None = None,
        require_auth: bool | str | None = None,
        header_timeout_s: float = 10.0,
        max_body_bytes: int = 2_097_152,
        max_concurrent_requests: int = 32,
    ):
        """Start a loopback-only service; caller may shutdown/server_close its handle."""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("unauthenticated local service requires loopback")
        if (
            isinstance(header_timeout_s, bool)
            or not isinstance(header_timeout_s, (int, float))
            or not math.isfinite(header_timeout_s)
            or header_timeout_s <= 0
        ):
            raise ValueError("header_timeout_s must be a positive finite number")
        if isinstance(max_body_bytes, bool) or not isinstance(max_body_bytes, int) or max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be a positive integer")
        if (
            isinstance(max_concurrent_requests, bool)
            or not isinstance(max_concurrent_requests, int)
            or max_concurrent_requests <= 0
        ):
            raise ValueError("max_concurrent_requests must be a positive integer")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("auth_token must be a nonempty string")
        active_token = auth_token if auth_token is not None else self.auth_token
        configured_with_auth = (auth_token is not None) or self._has_explicit_auth
        if require_auth is None:
            auth_policy = "all" if configured_with_auth else "mutating"
        elif require_auth is True:
            auth_policy = "all"
        elif require_auth is False:
            auth_policy = "none"
        elif require_auth in ("all", "mutating", "none"):
            auth_policy = require_auth
        else:
            raise ValueError("require_auth must be bool, 'all', 'mutating', or 'none'")
        controller = self
        timeout_val = float(header_timeout_s)
        body_limit = int(max_body_bytes)
        active_requests = threading.BoundedSemaphore(max_concurrent_requests)

        class _HttpSecurityError(Exception):
            def __init__(self, status_code: int, payload: bytes, extra_headers: dict[str, str] | None = None):
                self.status_code = status_code
                self.payload = payload
                self.extra_headers = extra_headers or {}

        class Handler(BaseHTTPRequestHandler):
            timeout = timeout_val
            server_version = "tinyarch-lab-gym"
            sys_version = ""

            def version_string(self):
                return "tinyarch-lab-gym"

            def log_message(self, format, *args):
                pass

            def send_response(self, code, message=None):
                self.send_response_only(code, message)
                self.send_header("Date", self.date_time_string())

            def send_error(self, code, message=None, explain=None):
                send_body = getattr(self, "command", None) != "HEAD"
                if code == 501:
                    self._write_json_bytes(
                        405,
                        b'{"error":"method_not_allowed"}',
                        {"Allow": "POST"},
                        send_body=send_body,
                    )
                else:
                    self._write_json_bytes(
                        code,
                        json.dumps({"error": "bad_request"}).encode(),
                        send_body=send_body,
                    )

            def setup(self):
                self._request_deadline = time.monotonic() + timeout_val
                if getattr(self, "request", None) is not None and hasattr(self.request, "settimeout"):
                    self.request.settimeout(timeout_val)
                super().setup()

            def handle_one_request(self):
                self._request_deadline = time.monotonic() + timeout_val
                if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                    self.connection.settimeout(timeout_val)
                try:
                    super().handle_one_request()
                except TimeoutError:
                    self.close_connection = True

            def _remaining_deadline(self) -> float:
                deadline = getattr(self, "_request_deadline", None)
                if deadline is None:
                    deadline = time.monotonic() + timeout_val
                    self._request_deadline = deadline
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _HttpSecurityError(408, b'{"error":"request_timeout"}')
                return remaining

            def parse_request(self):
                ok = super().parse_request()
                if ok and getattr(self, "_request_deadline", None) is not None:
                    if time.monotonic() > self._request_deadline:
                        self.close_connection = True
                        self._write_json_bytes(408, b'{"error":"request_timeout"}')
                        return False
                return ok

            def _write_json_bytes(
                self,
                code: int,
                data: bytes,
                extra_headers: dict[str, str] | None = None,
                *,
                send_body: bool = True,
            ) -> None:
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self.end_headers()
                    if send_body and data:
                        self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _validate_host_header(self) -> None:
                host_hdr = _get_header(self.headers, "Host")
                if host_hdr is not None:
                    if not _is_valid_loopback_host(host_hdr):
                        raise _HttpSecurityError(403, b'{"error":"invalid_host"}')
                elif getattr(self, "request_version", None) == "HTTP/1.1":
                    raise _HttpSecurityError(400, b'{"error":"missing_host"}')

            def _validate_content_type(self) -> None:
                ct_hdr = _get_header(self.headers, "Content-Type")
                if ct_hdr is not None:
                    media_type = ct_hdr.split(";", 1)[0].strip().lower()
                    if media_type != "application/json":
                        raise _HttpSecurityError(415, b'{"error":"unsupported_media_type"}')
                elif getattr(self, "request_version", None) is not None or getattr(self, "server", None) is not None:
                    raise _HttpSecurityError(415, b'{"error":"unsupported_media_type"}')

            def _validate_host_and_content_type(self) -> None:
                self._validate_host_header()
                self._validate_content_type()

            def _check_bearer_auth(self, *, required: bool) -> None:
                auth_hdr = _get_header(self.headers, "Authorization")
                if auth_hdr is None:
                    if required:
                        raise _HttpSecurityError(401, b'{"error":"unauthorized"}', {"WWW-Authenticate": "Bearer"})
                    return
                scheme, _, token = auth_hdr.partition(" ")
                if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token.strip(), active_token):
                    raise _HttpSecurityError(401, b'{"error":"unauthorized"}', {"WWW-Authenticate": "Bearer"})

            def _method_not_allowed(self, *, send_body: bool = True) -> None:
                if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                    self.connection.settimeout(timeout_val)
                try:
                    self._validate_host_header()
                    self._check_bearer_auth(required=auth_policy != "none")
                    self._write_json_bytes(
                        405,
                        b'{"error":"method_not_allowed"}',
                        {"Allow": "POST"},
                        send_body=send_body,
                    )
                except _HttpSecurityError as sec:
                    self._write_json_bytes(sec.status_code, sec.payload, sec.extra_headers, send_body=send_body)

            def do_GET(self):
                if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                    self.connection.settimeout(timeout_val)
                try:
                    self._validate_host_header()
                    self._check_bearer_auth(required=(auth_policy == "all"))
                    parsed = urllib.parse.urlsplit(self.path)
                    path = parsed.path
                    if path == "/v1/health":
                        self._write_json_bytes(200, b'{"status":"ok","schema":"tinyarch-lab-gym-v1"}')
                        return
                    if path == "/v1/tools":
                        self._write_json_bytes(200, json.dumps({"tools": controller.list_mcp_tools()}).encode())
                        return
                    if path == "/v1/space":
                        self._write_json_bytes(
                            200, json.dumps(controller.call("describe_space", {}), allow_nan=False).encode()
                        )
                        return
                    if path == "/v1/resources":
                        self._write_json_bytes(
                            200, json.dumps(controller.call("get_resources", {}), allow_nan=False).encode()
                        )
                        return
                    if path == "/v1/budget":
                        self._write_json_bytes(
                            200, json.dumps(controller.call("get_budget", {}), allow_nan=False).encode()
                        )
                        return
                    if path.startswith("/v1/jobs/"):
                        job_id = urllib.parse.unquote(path[len("/v1/jobs/") :])
                        self._write_json_bytes(
                            200, json.dumps(controller.call("get_job", {"job_id": job_id}), allow_nan=False).encode()
                        )
                        return
                    if path.startswith("/v1/results/"):
                        job_id = urllib.parse.unquote(path[len("/v1/results/") :])
                        self._write_json_bytes(
                            200, json.dumps(controller.call("get_result", {"job_id": job_id}), allow_nan=False).encode()
                        )
                        return
                    if path == "/v1/submission":
                        self._write_json_bytes(
                            200, json.dumps(controller.call("get_submission", {}), allow_nan=False).encode()
                        )
                        return
                    if path.startswith("/v1/submissions/"):
                        sub_id = urllib.parse.unquote(path[len("/v1/submissions/") :])
                        self._write_json_bytes(
                            200,
                            json.dumps(
                                controller.call("get_submission", {"submission_id": sub_id}), allow_nan=False
                            ).encode(),
                        )
                        return
                    if path == "/v1/call":
                        self._method_not_allowed(send_body=True)
                        return
                    self._write_json_bytes(404, b'{"error":"not_found"}')
                except KeyError:
                    self._write_json_bytes(404, b'{"error":"not_found"}')
                except _HttpSecurityError as sec:
                    self._write_json_bytes(sec.status_code, sec.payload, sec.extra_headers)
                except (ValueError, TypeError):
                    self._write_json_bytes(400, b'{"error":"invalid_request"}')

            def do_HEAD(self):
                self._method_not_allowed(send_body=False)

            def do_PUT(self):
                self._method_not_allowed(send_body=True)

            def do_DELETE(self):
                self._method_not_allowed(send_body=True)

            def do_PATCH(self):
                self._method_not_allowed(send_body=True)

            def do_OPTIONS(self):
                self._method_not_allowed(send_body=True)

            def do_POST(self):
                code, data, extra_headers = 200, b"", None
                try:
                    remaining = self._remaining_deadline()
                    if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                        self.connection.settimeout(remaining)
                    self._validate_host_header()
                    # Check bearer auth BEFORE validating Content-Type or reading any body when auth is enforced.
                    self._check_bearer_auth(required=(auth_policy == "all"))
                    self._validate_content_type()
                    if self.path not in ("/v1/call", "/mcp"):
                        code, result = 404, {"error": "not_found"}
                    else:
                        if _get_header(self.headers, "Transfer-Encoding"):
                            raise ValueError("invalid body size")
                        raw_len = _get_header(self.headers, "Content-Length")
                        if raw_len is None:
                            raise ValueError("invalid body size")
                        size = int(raw_len)
                        if size <= 0:
                            raise ValueError("invalid body size")
                        if size > body_limit:
                            raise _HttpSecurityError(413, b'{"error":"payload_too_large"}')
                        chunks: list[bytes] = []
                        received = 0
                        while received < size:
                            remaining = self._remaining_deadline()
                            if getattr(self, "connection", None) is not None and hasattr(self.connection, "settimeout"):
                                self.connection.settimeout(remaining)
                            chunk = self.rfile.read(min(65536, size - received))
                            if not chunk:
                                break
                            chunks.append(chunk)
                            received += len(chunk)
                        raw_body = b"".join(chunks)
                        if len(raw_body) != size:
                            raise ValueError("incomplete request body")
                        body = json.loads(raw_body, parse_constant=_reject_json_constant)
                        if self.path == "/mcp":
                            self._check_bearer_auth(required=(auth_policy != "none"))
                            mcp_resp = controller.handle_mcp_request(body)
                            result = mcp_resp if mcp_resp is not None else {}
                            data = json.dumps(result, allow_nan=False).encode()
                        else:
                            if not isinstance(body, dict) or set(body) - {"name", "arguments"}:
                                raise ValueError("invalid request")
                            tool_name = body.get("name")
                            if "arguments" in body:
                                call_args = body["arguments"]
                                if not isinstance(call_args, dict):
                                    raise ValueError("invalid arguments")
                            else:
                                call_args = {}
                            is_protected = (auth_policy == "all") or (
                                auth_policy == "mutating"
                                and (
                                    tool_name
                                    in {
                                        "audit_candidate",
                                        "calibrate_candidate",
                                        "submit_candidate_run",
                                        "verify_evidence",
                                        "list_runs",
                                        "quote_experiment",
                                        "run_experiment",
                                        "cancel_job",
                                        "finalize",
                                        "get_job",
                                        "get_result",
                                        "get_submission",
                                    }
                                    or (
                                        tool_name == "compare_against_noise_floor"
                                        and (
                                            call_args.get("candidate_run_ids") is not None
                                            or call_args.get("baseline_run_ids") is not None
                                        )
                                    )
                                )
                            )
                            self._check_bearer_auth(required=is_protected)
                            result = controller.call(tool_name, call_args)
                    data = json.dumps(result, allow_nan=False).encode()
                except _HttpSecurityError as sec:
                    code, data, extra_headers = sec.status_code, sec.payload, sec.extra_headers
                except TimeoutError:
                    code, data = 408, b'{"error":"request_timeout"}'
                except (ValueError, TypeError, KeyError):
                    code, data = 400, b'{"error":"invalid_request_or_candidate"}'
                except Exception:
                    code, data = 500, b'{"error":"execution_failed"}'
                self._write_json_bytes(code, data, extra_headers)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            auth_token: str

            def process_request(self, request, client_address):
                if not active_requests.acquire(blocking=False):
                    try:
                        request.settimeout(timeout_val)
                        request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
                    except OSError:
                        pass
                    finally:
                        self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    active_requests.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    active_requests.release()

            request_queue_size = 64
            timeout = timeout_val

        if host == "::1":
            Server.address_family = socket.AF_INET6
        server = Server((host, port), Handler)
        server.auth_token = active_token
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._servers.append((server, thread))
        return server

    def close(self):
        for server, thread in self._servers:
            server.shutdown()
            server.server_close()
            thread.join()
        self._servers.clear()
        with self._worker_lock:
            threads = list(self._async_threads.values())
            self._async_threads.clear()
        for t in threads:
            if t.is_alive():
                t.join(timeout=5.0)
        with self._worker_lock:
            if self.store is not None:
                self.store.close()
            self.ledger.close()
        if self._owned_temp_state is not None:
            self._owned_temp_state.cleanup()
            self._owned_temp_state = None
