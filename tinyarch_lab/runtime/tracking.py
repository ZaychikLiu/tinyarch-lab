"""Finite JSON tracking with crash-safe metadata replacement."""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import queue
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def atomic_json(path: str | os.PathLike[str], payload: Any) -> None:
    """Write JSON atomically via a temporary file, flush, `os.fsync`, and `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class MetricsLogger:
    """Append events during training; discard uncommitted events on resume."""

    def __init__(self, output_dir: str | os.PathLike[str]) -> None:
        self.path = Path(output_dir) / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: Mapping[str, Any] | None = None, **fields: Any) -> None:
        """Append one finite JSON event row to `metrics.jsonl` and sync to disk."""
        payload = dict(event or {})
        payload.update(fields)
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())

    def rewind_events(self, step: int) -> int:
        """Truncate uncommitted or torn tail events beyond `step` and return the count removed."""
        if not self.path.exists():
            return 0
        retained, removed = [], 0
        lines = self.path.read_bytes().splitlines(keepends=True)

        def finite_float(token):
            number = float(token)
            if not math.isfinite(number):
                raise ValueError(f"Out of range float in {self.path.name} line {index + 1}: {token}")
            return number

        for index, line in enumerate(lines):
            possible_torn_tail = index == len(lines) - 1 and not line.endswith((b"\n", b"\r"))
            try:
                if possible_torn_tail:
                    # Check syntax before a float callback can reject a token in a partial row.
                    json.loads(line)
                event = json.loads(line, parse_float=finite_float, parse_constant=finite_float)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not possible_torn_tail:
                    raise
                removed += 1
                continue
            if event.get("step", 0) <= step:
                retained.append(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            else:
                removed += 1
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.writelines(retained)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        return removed


def write_provenance(output_dir: str | os.PathLike[str], payload: Any) -> None:
    atomic_json(Path(output_dir) / "provenance.json", payload)


def write_run_status(output_dir: str | os.PathLike[str], payload: Any) -> None:
    atomic_json(Path(output_dir) / "run_status.json", payload)


def build_resolved_run_record(
    *,
    model: Any,
    optimizer: Any,
    config: Any,
    args: Any,
    backend: str,
    world_size: int,
    mixed_precision_active: bool,
    source_fingerprint: str | None = None,
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Describe the live training objects using shape metadata only."""
    import platform
    from pathlib import PureWindowsPath

    import torch

    from tinyarch_lab.core.sanitize import _sanitize
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    args_dict = args if isinstance(args, dict) else vars(args)
    launch_args = {}
    for key, value in args_dict.items():
        if isinstance(value, (str, os.PathLike)):
            value = os.fspath(value)
            path = PureWindowsPath(value)
            if path.root or path.drive or value.startswith("~") or ".." in path.parts or "://" in value:
                value = path.name
        elif isinstance(value, float) and not math.isfinite(value):
            value = None
        elif value is not None and not isinstance(value, (bool, int, float)):
            continue
        launch_args[key] = value
    launch_args = _sanitize(launch_args)

    dtypes: dict[str, str] = {}
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        dtype = str(parameter.dtype)
        dtypes[dtype] = dtypes.get(dtype, 0) + count
        if parameter.requires_grad:
            trainable += count

    groups = []
    for group in optimizer.param_groups:
        summary = {"param_count": sum(p.numel() for p in group["params"])}
        for key in ("lr", "weight_decay"):
            value = group.get(key)
            # Some optimizers store device-side scalars. Reading them would
            # introduce a host synchronization during tracker initialization.
            summary[key] = (
                value
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                else None
            )
        groups.append(summary)

    batch_global = args_dict["batch_size"] * args_dict["grad_accum"] * world_size
    return {
        "schema": "tinyarch-lab-run-record-v1",
        "resolved": {
            "config_fingerprint": config_fingerprint or config.fingerprint,
            "source_fingerprint": source_fingerprint or method_source_fingerprint(config),
            "preset": _sanitize(getattr(config, "name", launch_args.get("preset"))),
            "backend": backend,
            "total_params": sum(dtypes.values()),
            "trainable_params": trainable,
            "param_dtypes": dtypes,
            "optimizer_class": type(optimizer).__name__,
            "optimizer_param_group_count": len(groups),
            "optimizer_param_groups": groups,
            "batch_size": args_dict["batch_size"],
            "grad_accum": args_dict["grad_accum"],
            "seq_len": config.seq_len,
            "world_size": world_size,
            "batch_global": batch_global,
            "tokens_per_step": batch_global * config.seq_len,
            "bf16_requested": bool(args_dict.get("bf16")),
            "mixed_precision_active": mixed_precision_active,
        },
        "provenance": {
            "seed": launch_args.get("seed"),
            "dataset": "mixture" if launch_args.get("data_mix") else launch_args.get("dataset"),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "launch_args": launch_args,
        },
    }


def _flatten_metrics(row, separator, prefix=""):
    fields = {}
    for name, value in row.items():
        key = f"{prefix}{separator}{name}" if prefix else str(name)
        if isinstance(value, dict):
            fields.update(_flatten_metrics(value, separator, key))
        else:
            fields[key] = value
    return fields


class CsvMetricsWriter:
    """Append rows, expanding the header atomically when new metrics appear."""

    def __init__(self, run_dir: str | os.PathLike[str]) -> None:
        self.path = Path(run_dir) / "metrics.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields: list[str] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as stream:
                self.fields = next(csv.reader(stream), [])

    def _replace(self, fields, row=None, retain_through=None):
        temporary = self.path.with_suffix(".csv.tmp")
        removed = 0
        with temporary.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fields)
            writer.writeheader()
            if self.path.exists():
                with self.path.open("rb") as source:
                    # A process can stop during an append. Only complete physical
                    # lines belong to the numeric CSV produced by this writer.
                    lines = (line.decode("utf-8") for line in source if line.endswith(b"\n"))
                    for previous in csv.DictReader(lines):
                        if retain_through is None or int(previous["step"]) <= retain_through:
                            writer.writerow(previous)
                        else:
                            removed += 1
            if row is not None:
                writer.writerow(row)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, self.path)
        self.fields = fields
        return removed

    def log(self, row: Mapping[str, Any]) -> None:
        flat = {
            key: value
            for key, value in _flatten_metrics(row, ".").items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        }
        if not flat:
            return
        fields = list(dict.fromkeys([*self.fields, *flat]))
        if fields != self.fields:
            self._replace(fields, row=flat)
        else:
            with self.path.open("a", encoding="utf-8", newline="") as target:
                csv.DictWriter(target, fields).writerow(flat)
                target.flush()
                os.fsync(target.fileno())

    def rewind(self, step: int) -> int:
        if self.fields:
            return int(self._replace(self.fields, retain_through=step))
        return 0


def _crc32c_entry(byte):
    for _ in range(8):
        byte = (byte >> 1) ^ (0x82F63B78 if byte & 1 else 0)
    return byte


_CRC32C_TABLE = tuple(_crc32c_entry(byte) for byte in range(256))


def _masked_crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 255] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return struct.pack("<I", (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF)


def _varint(value):
    if value < 0:
        raise ValueError("negative event step or length")
    encoded = bytearray()
    while value >= 128:
        encoded.append(128 | (value & 127))
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _bytes_field(field, value):
    return bytes([(field << 3) | 2]) + _varint(len(value)) + value


class PureTensorBoardWriter:
    """Write protobuf Event messages to a TFRecord stream using the standard library."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        while True:
            self.path = directory / f"events.out.tfevents.{stamp}.{os.getpid()}"
            try:
                self._stream = self.path.open("xb")
                break
            except FileExistsError:
                stamp += 1
        self._write(b"\x09" + struct.pack("<d", time.time()) + _bytes_field(3, b"brain.Event:2"))

    def _write(self, event):
        size = struct.pack("<Q", len(event))
        self._stream.write(size + _masked_crc32c(size) + event + _masked_crc32c(event))
        self._stream.flush()
        os.fsync(self._stream.fileno())

    def log_scalars(self, step: int, scalars: dict[str, float], *, wall_time: float | None = None) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("Event step must be a nonnegative integer")
        values = []
        for tag, value in scalars.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and abs(value) <= 3.4028234663852886e38
            ):
                scalar = _bytes_field(1, tag.encode("utf-8")) + b"\x15" + struct.pack("<f", value)
                values.append(_bytes_field(1, scalar))
        if values:
            timestamp = time.time() if wall_time is None else wall_time
            event = b"\x09" + struct.pack("<d", timestamp) + b"\x10" + _varint(step)
            self._write(event + _bytes_field(5, b"".join(values)))

    def restart(self, first_step: int) -> None:
        session_start = _bytes_field(7, b"\x08\x01")
        self._write(b"\x09" + struct.pack("<d", time.time()) + b"\x10" + _varint(first_step) + session_start)

    def close(self) -> None:
        self._stream.close()


_SDK_QUEUE_SIZE = 256
_SDK_CLOSE_TIMEOUT = 4.9


def _run_sdk_process(backend, error_path):
    """Read commands over a private pipe and record sanitized error types."""
    # SDK service subprocesses must not keep the command pipe open.
    with os.fdopen(os.dup(sys.stdin.fileno()), encoding="utf-8") as commands:
        with open(os.devnull, "rb") as devnull:
            os.dup2(devnull.fileno(), sys.stdin.fileno())
        with open(error_path, "a", encoding="utf-8", buffering=1) as errors:
            finish = None
            exit_code = 1
            try:
                options = json.loads(next(commands))
                sdk = importlib.import_module(backend)
                run = sdk.init(**options)
                finish = sdk.finish
                writer = run if hasattr(run, "log") else sdk
                for line in commands:
                    command = json.loads(line)
                    if "exit_code" in command:
                        exit_code = command["exit_code"]
                        break
                    if writer is not None:
                        try:
                            writer.log(command["scalars"], step=command["step"])
                        except Exception as exc:
                            errors.write(type(exc).__name__ + "\n")
                            writer = None
            except Exception as exc:
                errors.write(type(exc).__name__ + "\n")
            finally:
                if finish is not None:
                    try:
                        if backend == "wandb":
                            finish(exit_code=exit_code)
                        else:
                            finish(status="CRASHED" if exit_code else "SUCCESS")
                    except Exception as exc:
                        errors.write(type(exc).__name__ + "\n")


class _SDKWorker:
    """Own an SDK process and a parent-side thread that only feeds its pipe."""

    def __init__(self, backend, options, directory):
        # One reserved slot lets close queue a stop even when metrics back up.
        self._pending: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=_SDK_QUEUE_SIZE + 1)
        self._transport_error = None
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".sdk-errors-", delete=False) as stream:
            self._error_path = Path(stream.name)
        try:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import sys; from tinyarch_lab.runtime.tracking import _run_sdk_process; _run_sdk_process(*sys.argv[1:])",
                    backend,
                    str(self._error_path),
                ],
                stdin=subprocess.PIPE,
                encoding="utf-8",
                start_new_session=(os.name == "posix"),
            )
        except BaseException:
            self._error_path.unlink(missing_ok=True)
            raise
        self._sender = threading.Thread(target=self._send_commands, args=(options,), daemon=True)
        try:
            self._sender.start()
        except RuntimeError:
            self.kill()
            if self._process.stdin is not None:
                self._process.stdin.close()
            self.wait(time.monotonic() + _SDK_CLOSE_TIMEOUT)
            self._error_path.unlink(missing_ok=True)
            raise

    def _send_commands(self, options):
        try:
            if self._process.stdin is None:
                return
            with self._process.stdin as commands:
                commands.write(json.dumps(options) + "\n")
                commands.flush()
                while self._process.poll() is None:
                    try:
                        command = self._pending.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    commands.write(json.dumps(command) + "\n")
                    commands.flush()
                    if "exit_code" in command:
                        break
        except BrokenPipeError:
            # The child reports SDK failures independently of the input pipe.
            pass
        except (OSError, TypeError, ValueError) as exc:
            self._transport_error = type(exc).__name__

    def error_type(self):
        if self._transport_error is not None:
            return self._transport_error
        errors = self._error_path.read_text(encoding="utf-8").splitlines()
        if errors:
            return errors[-1]
        return "ChildProcessError" if self._process.poll() not in (None, 0) else None

    def log(self, scalars, step):
        if self._pending.qsize() >= _SDK_QUEUE_SIZE:
            raise queue.Full
        self._pending.put_nowait({"scalars": scalars, "step": step})

    def stop(self, exit_code):
        self._pending.put_nowait({"exit_code": exit_code})

    def wait(self, deadline):
        try:
            self._process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return False
        return True

    def kill(self):
        if os.name != "posix":
            self._process.kill()
            return
        try:
            os.killpg(self._process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def cleanup(self, deadline):
        self._sender.join(max(0.0, deadline - time.monotonic()))
        self._error_path.unlink(missing_ok=True)


class ExperimentTracker:
    """Send step metrics to selected local writers and optional experiment SDKs."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        backends: Sequence[str] = ("jsonl",),
        wandb_mode: str = "offline",
        swanlab_mode: str = "local",
        project: str = "tinyarch_lab",
        run_name: str | None = None,
        config_record: dict[str, Any] | None = None,
        resume_step: int = 0,
        manage_jsonl: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.status: dict[str, Any] = {"backends": {}}
        self._writers: dict[str, Any] = {}
        self._finishers: dict[str, Any] = {}
        self._remote: dict[str, _SDKWorker] = {}
        self._times: deque[float] = deque(maxlen=100)
        self._closed = False
        if isinstance(backends, str):
            backends = backends.split(",")
        selected = tuple(dict.fromkeys(backend.strip() for backend in backends))
        for backend in selected:
            if backend not in {"jsonl", "csv", "tensorboard", "wandb", "swanlab"}:
                raise ValueError(f"unknown tracker backend {backend!r}")
        try:
            self._open(selected, wandb_mode, swanlab_mode, project, run_name, config_record, resume_step, manage_jsonl)
            self._save_status()
        except BaseException:
            self.close(exit_code=1)
            raise

    def _open(self, selected, wandb_mode, swanlab_mode, project, run_name, config_record, resume_step, manage_jsonl):
        for backend in selected:
            state = self.status["backends"][backend] = {"status": "active"}
            if backend == "jsonl":
                if manage_jsonl:
                    jsonl_writer = MetricsLogger(self.output_dir)
                    jsonl_writer.rewind_events(resume_step)
                    self._writers[backend] = jsonl_writer
                continue
            if backend == "csv":
                csv_writer = CsvMetricsWriter(self.output_dir)
                csv_writer.rewind(resume_step)
                self._writers[backend] = csv_writer
                continue
            if backend == "tensorboard":
                tb_writer = PureTensorBoardWriter(self.output_dir / "trackers" / backend)
                self._writers[backend] = tb_writer
                if resume_step:
                    tb_writer.restart(resume_step + 1)
                self._finishers[backend] = tb_writer.close
                continue
            mode = wandb_mode if backend == "wandb" else swanlab_mode
            if backend == "swanlab" and mode == "offline":
                mode = "local"
            state["mode"] = mode
            if mode == "disabled":
                state["status"] = "disabled"
                continue
            directory = self.output_dir / "trackers" / backend
            directory.mkdir(parents=True, exist_ok=True)
            options = {"project": project, "mode": mode, "config": _flatten_metrics(config_record or {}, ".")}
            if backend == "wandb":
                options.update(dir=str(directory), name=run_name, reinit=True)
            else:
                options.update(logdir=str(directory), experiment_name=run_name)
            try:
                self._remote[backend] = _SDKWorker(backend, options, directory)
            except (OSError, RuntimeError) as exc:
                state.update(status="degraded", error_type=type(exc).__name__)

    def _save_status(self):
        atomic_json(self.output_dir / "trackers_status.json", self.status)

    def _degrade(self, backend, error_type):
        state = self.status["backends"][backend]
        if state.get("error_type") != error_type:
            state.update(status="degraded", error_type=error_type)
            self._save_status()

    def log(
        self,
        row: Mapping[str, Any],
        *,
        step_time_sec: float | None = None,
        tokens_per_step: int | None = None,
    ) -> dict[str, Any]:
        """Record a step metrics row across enabled local writers and remote SDK workers."""
        if self._closed:
            raise ValueError("tracker is closed")
        row = dict(row)
        if step_time_sec is not None and math.isfinite(step_time_sec) and step_time_sec > 0:
            self._times.append(step_time_sec)
            ordered = sorted(self._times)
            perf = dict(row.get("perf", {}))
            perf["step_time_sec"] = step_time_sec
            if tokens_per_step is not None:
                perf["tokens_per_sec"] = tokens_per_step / step_time_sec
            for percentile in (50, 90, 99):
                index = (len(ordered) - 1) * percentile / 100
                low, high = math.floor(index), math.ceil(index)
                perf[f"step_time_p{percentile}_sec"] = ordered[low] + (ordered[high] - ordered[low]) * (index - low)
            row["perf"] = perf
        scalars = {
            key: value
            for key, value in _flatten_metrics(row, "/").items()
            if key != "step"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        }
        for backend, writer in self._writers.items():
            if backend == "tensorboard":
                writer.log_scalars(row["step"], scalars)
            else:
                writer.log(row)
        for backend, worker in self._remote.items():
            if error_type := worker.error_type():
                self._degrade(backend, error_type)
            if self.status["backends"][backend]["status"] == "active":
                try:
                    worker.log(scalars, row["step"])
                except queue.Full:
                    self._degrade(backend, "Full")
        return row

    def close(self, exit_code: int = 0) -> None:
        """Flush and terminate all active local writers and remote SDK tracking workers."""
        if self._closed:
            return
        self._closed = True
        for worker in self._remote.values():
            worker.stop(exit_code)
        if "tensorboard" in self._finishers:
            try:
                self._finishers["tensorboard"]()
            except Exception as exc:
                self._degrade("tensorboard", type(exc).__name__)
        deadline = time.monotonic() + _SDK_CLOSE_TIMEOUT
        # Reserve part of the shared deadline to kill and reap every timed-out worker.
        drain_deadline = deadline - min(0.2, _SDK_CLOSE_TIMEOUT / 2)
        timed_out = {backend for backend, worker in self._remote.items() if not worker.wait(drain_deadline)}
        for backend in timed_out:
            self._remote[backend].kill()
        for backend, worker in self._remote.items():
            if backend in timed_out:
                worker.wait(deadline)
                error_type = "TimeoutError"
            else:
                error_type = worker.error_type()
            worker.cleanup(deadline)
            if error_type:
                self._degrade(backend, error_type)
