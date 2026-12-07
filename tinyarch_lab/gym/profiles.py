"""Execution profiles and pluggable trial executors for Agent Arena closed loops."""

from __future__ import annotations

import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ExecutionProfile:
    """Bounded execution contract for a Gym / Arena research profile."""

    name: str
    description: str
    backend: str  # "micro_synthetic" | "local_shards" | "gpu_host" | "tpu_xla_host"
    default_steps: int
    max_steps: int
    seq_len: int
    batch_size: int
    grad_accum: int
    vocab_size: int
    precision: str
    optimizer: str
    tokenizer: str = "byte"
    dataset: str = "synthetic"
    allow_custom_plugins: bool = True
    supports_resume: bool = True
    hardware_label: str = "CPU"
    max_d_model: int = 512
    max_layers: int = 16
    max_d_ff: int = 4096

    @property
    def global_batch_tokens(self) -> int:
        return self.batch_size * self.seq_len * self.grad_accum

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "global_batch_tokens": self.global_batch_tokens}


EXECUTION_PROFILES: dict[str, ExecutionProfile] = {
    "micro_synthetic": ExecutionProfile(
        name="micro_synthetic",
        description="Bounded deterministic 1-8 step CPU sandbox with synthetic byte-token validation.",
        backend="micro_synthetic",
        default_steps=2,
        max_steps=8,
        seq_len=128,
        batch_size=1,
        grad_accum=1,
        vocab_size=256,
        precision="fp32",
        optimizer="muon_hybrid",
        tokenizer="byte",
        dataset="synthetic",
        allow_custom_plugins=True,
        supports_resume=False,
        hardware_label="Local CPU Sandbox",
        max_d_model=512,
        max_layers=16,
        max_d_ff=4096,
    ),
    "local_shards": ExecutionProfile(
        name="local_shards",
        description="Local CPU/MPS/single-GPU trainer loop on tokenized ShardDataset splits.",
        backend="local_shards",
        default_steps=20,
        max_steps=2000,
        seq_len=256,
        batch_size=8,
        grad_accum=1,
        vocab_size=259,
        precision="fp32",
        optimizer="adamw",
        tokenizer="byte",
        dataset="shards",
        allow_custom_plugins=False,
        supports_resume=True,
        hardware_label="Local CPU/MPS/GPU",
        max_d_model=1024,
        max_layers=24,
        max_d_ff=4096,
    ),
    "gpu_host": ExecutionProfile(
        name="gpu_host",
        description="CUDA DDP/FSDP2 host training bound to a resources.gpu.json placement manifest.",
        backend="gpu_host",
        default_steps=200,
        max_steps=10000,
        seq_len=512,
        batch_size=16,
        grad_accum=1,
        vocab_size=50304,
        precision="bf16",
        optimizer="muon_hybrid",
        tokenizer="tiktoken:gpt2",
        dataset="shards",
        allow_custom_plugins=False,
        supports_resume=True,
        hardware_label="CUDA GPU Host",
        max_d_model=2048,
        max_layers=32,
        max_d_ff=8192,
    ),
    "tpu_xla_host": ExecutionProfile(
        name="tpu_xla_host",
        description="Single-host 4-chip Cloud TPU PyTorch/XLA GSPMD execution on real tokenized corpus shards.",
        backend="tpu_xla_host",
        default_steps=200,
        max_steps=10000,
        seq_len=512,
        batch_size=16,
        grad_accum=1,
        vocab_size=50304,
        precision="bf16",
        optimizer="muon_hybrid",
        tokenizer="tiktoken:gpt2",
        dataset="shards",
        allow_custom_plugins=False,
        supports_resume=True,
        hardware_label="Cloud TPU Host (PyTorch/XLA GSPMD)",
        max_d_model=2048,
        max_layers=32,
        max_d_ff=8192,
    ),
}


def get_execution_profile(name: str, overrides: Mapping[str, Any] | None = None) -> ExecutionProfile:
    """Resolve an execution profile by name with optional validated overrides."""
    if name not in EXECUTION_PROFILES:
        raise ValueError(f"Unknown execution profile {name!r}; expected one of {sorted(EXECUTION_PROFILES)}")
    base = EXECUTION_PROFILES[name]
    if not overrides:
        return base
    data = asdict(base)
    allowed = set(data) - {"name", "backend"}
    for key, val in overrides.items():
        if key not in allowed:
            raise ValueError(f"Unsupported profile override: {key!r}")
        data[key] = val
    return ExecutionProfile(**data)


class TrialExecutor(Protocol):
    """Protocol implemented by Gym/Arena trial execution backends."""

    def execute(self, job_id: str, request: Mapping[str, Any], workdir: Path) -> dict[str, Any]: ...

    def cancel(self, job_id: str) -> bool: ...


def _validate_finite_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Executor produced non-finite metric {key!r}")
        out[key] = value
    dev_bpb = out.get("dev_bpb")
    if isinstance(dev_bpb, bool) or not isinstance(dev_bpb, (int, float)) or not math.isfinite(dev_bpb) or dev_bpb <= 0:
        raise ValueError("Executor result requires positive finite metrics.dev_bpb")
    return out


class SubprocessTrainExecutor:
    """Execute real training/eval trials via ``python -m tinyarch_lab train`` subprocesses."""

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        data_dir: str | Path | None = None,
        trainer_backend: str = "cpu",
        extra_env: Mapping[str, str] | None = None,
        tpu_chip_type: str | None = None,
        xla_cache_dir: str | None = None,
        tpu_fsdp: int = 0,
    ):
        self.python_executable = python_executable or sys.executable
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.trainer_backend = trainer_backend
        self.extra_env = dict(extra_env or {})
        self.tpu_chip_type = tpu_chip_type
        self.xla_cache_dir = xla_cache_dir
        self.tpu_fsdp = int(tpu_fsdp)
        self._lock = threading.Lock()
        self._active: dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            self._cancelled.add(job_id)
            proc = self._active.get(job_id)
        if proc is None:
            return False
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return True

    def execute(self, job_id: str, request: Mapping[str, Any], workdir: Path) -> dict[str, Any]:
        workdir.mkdir(parents=True, exist_ok=True)
        run_dir = workdir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = workdir / "config.json"
        site_path = workdir / "site.json"
        cfg_path.write_text(json.dumps(request["config"], indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        site_payload = {
            "runtime_dir": str(workdir / "runtime"),
            "hf_cache_dir": str(workdir / "hf_cache"),
            "backend": self.trainer_backend,
        }
        site_path.write_text(json.dumps(site_payload, indent=2, sort_keys=True), encoding="utf-8")

        profile = request["profile"]
        target_step = int(request["target_step"])
        steps = max(1, target_step)
        eval_every = int(request.get("eval_every") or max(1, min(steps, 50)))
        save_every = int(request.get("save_every") or steps)

        argv = [
            self.python_executable,
            "-m",
            "tinyarch_lab",
            "train",
            "--config",
            str(cfg_path),
            "--site-config",
            str(site_path),
            "--output",
            str(run_dir),
            "--backend",
            self.trainer_backend,
            "--steps",
            str(steps),
            "--batch-size",
            str(int(profile["batch_size"])),
            "--grad-accum",
            str(int(profile["grad_accum"])),
            "--optimizer",
            str(request.get("optimizer") or profile["optimizer"]),
            "--tokenizer",
            str(profile.get("tokenizer", "byte")),
            "--eval-every",
            str(eval_every),
            "--save-every",
            str(save_every),
            "--seed",
            str(int(request.get("seed", 42))),
            "--resume",
            "auto" if request.get("resume") else "never",
            "--no-save-checkpoints" if not profile.supports_resume else "--save-checkpoints",
        ]
        if bool(profile.get("precision") == "bf16"):
            argv.append("--bf16")
        if self.data_dir is not None and profile.get("dataset") == "shards":
            argv.extend(["--dataset", "shards", "--data-dir", str(self.data_dir)])
        else:
            argv.extend(["--dataset", "synthetic"])
        if self.trainer_backend == "tpu_xla":
            if self.tpu_chip_type:
                argv.extend(["--tpu-chip-type", self.tpu_chip_type])
            if self.xla_cache_dir:
                argv.extend(["--xla-cache-dir", self.xla_cache_dir])
            if self.tpu_fsdp > 0:
                argv.extend(["--tpu-fsdp", str(self.tpu_fsdp)])

        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        env.update(self.extra_env)

        started = time.monotonic()
        timeout_s = float(request.get("timeout_s") or 3600.0)
        proc = subprocess.Popen(
            argv,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,
        )
        with self._lock:
            self._active[job_id] = proc
            already_cancelled = job_id in self._cancelled
        try:
            if already_cancelled:
                self.cancel(job_id)
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise TimeoutError(f"Training trial {job_id} timed out after {timeout_s}s") from None
        finally:
            with self._lock:
                self._active.pop(job_id, None)
                was_cancelled = job_id in self._cancelled
                self._cancelled.discard(job_id)

        wall_seconds = round(time.monotonic() - started, 4)
        if was_cancelled:
            return {"status": "cancelled", "wall_seconds": wall_seconds}
        if proc.returncode != 0:
            tail = (stderr or stdout or "").strip()[-800:]
            raise RuntimeError(f"Training worker failed (rc={proc.returncode}): {tail}")

        bpb_path = run_dir / "bpb_final.json"
        status_path = run_dir / "run_status.json"
        budget_path = run_dir / "budget.json"
        if not bpb_path.is_file() or not status_path.is_file():
            raise RuntimeError("Training worker exited 0 without bpb_final.json or run_status.json")
        bpb_data = json.loads(bpb_path.read_text(encoding="utf-8"))
        status_data = json.loads(status_path.read_text(encoding="utf-8"))
        budget_data = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.is_file() else {}
        metrics = {
            "dev_bpb": float(bpb_data["val_bpb"]),
            "val_loss": float(bpb_data["val_loss"]),
            "steps": int(status_data.get("step", steps)),
            "tokens_seen": int(status_data.get("tokens", 0)),
            "wall_seconds": wall_seconds,
        }
        return {
            "status": "completed",
            "steps_completed": int(status_data.get("step", steps)),
            "tokens_seen": int(status_data.get("tokens", 0)),
            "charged_flops": int(round(float(budget_data.get("cumulative_flops", request.get("quoted_flops", 0))))),
            "metrics": _validate_finite_metrics(metrics),
            "wall_seconds": wall_seconds,
        }


class CommandHookExecutor:
    """Delegate execution to a user-configured external command or Python hook.

    Designed for remote GPU/TPU clusters or SSH dispatchers configured outside the public repo:
    writes ``request.json`` in ``workdir`` and expects ``result.json`` upon exit 0.
    """

    def __init__(
        self,
        command: Sequence[str] | str | None = None,
        *,
        hook_fn: Callable[[str, Mapping[str, Any], Path], Mapping[str, Any]] | None = None,
        env: Mapping[str, str] | None = None,
    ):
        if command is None and hook_fn is None:
            raise ValueError("CommandHookExecutor requires command or hook_fn")
        if isinstance(command, str):
            self.command: list[str] = shlex.split(command)
        elif command is not None:
            self.command = list(command)
        else:
            self.command = []
        self.hook_fn = hook_fn
        self.env = dict(env or {})
        self._lock = threading.Lock()
        self._active: dict[str, subprocess.Popen[str]] = {}
        self._cancelled: set[str] = set()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            self._cancelled.add(job_id)
            proc = self._active.get(job_id)
        if proc is None:
            return False
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return True

    def execute(self, job_id: str, request: Mapping[str, Any], workdir: Path) -> dict[str, Any]:
        workdir.mkdir(parents=True, exist_ok=True)
        req_path = workdir / "request.json"
        res_path = workdir / "result.json"
        req_payload = {**dict(request), "job_id": job_id, "result_path": str(res_path)}
        req_path.write_text(json.dumps(req_payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

        if self.hook_fn is not None:
            raw = dict(self.hook_fn(job_id, req_payload, workdir))
            metrics = _validate_finite_metrics(raw.get("metrics", {}))
            return {
                "status": str(raw.get("status", "completed")),
                "steps_completed": int(raw.get("steps_completed", request["target_step"])),
                "tokens_seen": int(raw.get("tokens_seen", 0)),
                "charged_flops": int(raw.get("charged_flops", request.get("quoted_flops", 0))),
                "metrics": metrics,
                "wall_seconds": float(raw.get("wall_seconds", 0.0)),
                "artifacts": dict(raw.get("artifacts", {})),
            }

        argv = [
            part.format(request=str(req_path), result=str(res_path), job_id=job_id, workdir=str(workdir))
            for part in self.command
        ]
        env = dict(os.environ)
        env.update(self.env)
        timeout_s = float(request.get("timeout_s") or 7200.0)
        started = time.monotonic()
        proc = subprocess.Popen(
            argv,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,
        )
        with self._lock:
            self._active[job_id] = proc
            already_cancelled = job_id in self._cancelled
        try:
            if already_cancelled:
                self.cancel(job_id)
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise TimeoutError(f"Hook executor timed out after {timeout_s}s") from None
        finally:
            with self._lock:
                self._active.pop(job_id, None)
                was_cancelled = job_id in self._cancelled
                self._cancelled.discard(job_id)

        wall_seconds = round(time.monotonic() - started, 4)
        if was_cancelled:
            return {"status": "cancelled", "wall_seconds": wall_seconds}
        if proc.returncode != 0:
            tail = (stderr or stdout or "").strip()[-800:]
            raise RuntimeError(f"Hook command failed (rc={proc.returncode}): {tail}")
        if not res_path.is_file():
            raise RuntimeError("Hook command exited 0 without writing result.json")
        raw = json.loads(res_path.read_text(encoding="utf-8"))
        metrics = _validate_finite_metrics(raw.get("metrics", {}))
        return {
            "status": str(raw.get("status", "completed")),
            "steps_completed": int(raw.get("steps_completed", request["target_step"])),
            "tokens_seen": int(raw.get("tokens_seen", 0)),
            "charged_flops": int(raw.get("charged_flops", request.get("quoted_flops", 0))),
            "metrics": metrics,
            "wall_seconds": float(raw.get("wall_seconds", wall_seconds)),
            "artifacts": dict(raw.get("artifacts", {})),
        }
