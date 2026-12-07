"""Verified atomic checkpoint files; completion is the commit marker."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from .tracking import atomic_json


def _signature(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class _HashingWriter:
    """Binary stream wrapper computing SHA-256 and byte length inline without re-reading."""

    def __init__(self, stream):
        self._stream = stream
        self._digest = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data):
        mv = memoryview(data).cast("B")
        total = len(mv)
        offset = 0
        while offset < total:
            written = self._stream.write(mv[offset:])
            if written is None:
                written = total - offset
            if written <= 0:
                raise OSError("Short write while saving checkpoint tensor")
            self._digest.update(mv[offset : offset + written])
            self.bytes_written += written
            offset += written
        return total

    def flush(self):
        return self._stream.flush()

    def seekable(self):
        return False

    def writable(self):
        return True

    def fileno(self):
        return self._stream.fileno()

    def signature(self):
        return {"bytes": self.bytes_written, "sha256": self._digest.hexdigest()}


def _sanitize_stream_state(value):
    """Ensure data_stream state uses only plain Python primitives and torch.Tensors."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if type(value).__module__ == "torch" or hasattr(value, "detach"):
        return value
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        return value.tolist()
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if isinstance(value, dict):
        return {k: _sanitize_stream_state(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_sanitize_stream_state(v) for v in value)
    if isinstance(value, list):
        return [_sanitize_stream_state(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _save_tensor(path, payload):
    import torch

    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        writer = _HashingWriter(stream)
        torch.save(payload, writer)
        writer.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return writer.signature()


def _rng_state():
    import numpy as np
    import torch

    cuda_state = None
    if torch.cuda.is_initialized():
        cuda_state = torch.cuda.get_rng_state(torch.cuda.current_device())
    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            np_state[0],
            [int(x) for x in np_state[1]],
            int(np_state[2]),
            int(np_state[3]),
            float(np_state[4]),
        ),
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
    }


def _resolve_shared_dir(checkpoint_dir: Path, shared_rel: str) -> Path:
    """Resolve and validate a relative FSDP2 shared_dir without escaping or symlinks."""
    if not isinstance(shared_rel, str) or not shared_rel.strip():
        raise ValueError("FSDP2 checkpoint manifest lacks shared_dir")
    rel_path = Path(shared_rel)
    if rel_path.is_absolute():
        raise ValueError("FSDP2 shared_dir must be a relative path")
    ckpt = Path(checkpoint_dir)
    if ckpt.is_symlink():
        raise ValueError("FSDP2 checkpoint directory must not be a symlink")
    base = ckpt.resolve()
    if len(base.parents) < 3:
        raise ValueError("FSDP2 checkpoint directory depth is invalid")
    allowed_root = base.parents[2]
    cur = base
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        cur = cur.parent if part == ".." else cur / part
        if cur.is_symlink():
            raise ValueError("FSDP2 shared_dir must not traverse symlinks")
    candidate = ckpt / rel_path
    if candidate.is_symlink():
        raise ValueError("FSDP2 shared_dir must not be a symlink")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(allowed_root):
        raise ValueError("FSDP2 shared_dir escapes checkpoint root")
    return resolved


@contextmanager
def _stage_checkpoint(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("An existing checkpoint cannot be overwritten")
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        yield stage
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def save_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: Any,
    optimizer: Any,
    trainer_state: Mapping[str, Any],
    *,
    model_hash: str,
    protocol_hash: str,
    mode: str,
    data_stream: Any = None,
) -> Path:
    """Commit a new checkpoint, then publish a relative latest pointer."""
    path = Path(checkpoint_dir)
    with _stage_checkpoint(path) as stage:
        if mode not in {"research", "formal"}:
            raise ValueError("Unsupported checkpoint mode")
        state = dict(trainer_state)
        state.update(model_hash=model_hash, protocol_hash=protocol_hash, mode=mode)
        manifest = {
            "model.pt": _save_tensor(stage / "model.pt", model.state_dict()),
            "optimizer.pt": _save_tensor(stage / "optimizer.pt", optimizer.state_dict()),
            "rng.pt": _save_tensor(stage / "rng.pt", _rng_state()),
        }
        atomic_json(stage / "trainer_state.json", state)
        manifest["trainer_state.json"] = _signature(stage / "trainer_state.json")
        if data_stream is not None:
            manifest["data_stream.pt"] = _save_tensor(
                stage / "data_stream.pt", _sanitize_stream_state(data_stream.state_dict())
            )
        atomic_json(stage / "complete.json", {"version": 1, "files": manifest})
    atomic_json(path.parent / "latest.json", {"checkpoint": path.name, "complete": _signature(path / "complete.json")})
    return path


def save_fsdp2_rank_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    trainer_state: Mapping[str, Any],
    *,
    model_hash: str,
    protocol_hash: str,
    mode: str,
    format_name: str,
    shared_dir: str | os.PathLike[str],
    shared_files: Mapping[str, Any] | None = None,
    data_stream: Any = None,
) -> Path:
    """Commit per-rank RNG/stream/trainer state referencing a shared FSDP2 checkpoint."""
    if format_name not in {"fsdp2_dcp", "fsdp2_rank0"}:
        raise ValueError(f"Unsupported FSDP2 checkpoint format {format_name!r}")
    path = Path(checkpoint_dir)
    with _stage_checkpoint(path) as stage:
        if mode not in {"research", "formal"}:
            raise ValueError("Unsupported checkpoint mode")
        state = dict(trainer_state)
        state.update(model_hash=model_hash, protocol_hash=protocol_hash, mode=mode, fsdp2_format=format_name)
        manifest = {
            "rng.pt": _save_tensor(stage / "rng.pt", _rng_state()),
        }
        atomic_json(stage / "trainer_state.json", state)
        manifest["trainer_state.json"] = _signature(stage / "trainer_state.json")
        if data_stream is not None:
            manifest["data_stream.pt"] = _save_tensor(
                stage / "data_stream.pt", _sanitize_stream_state(data_stream.state_dict())
            )
        rel_shared = os.path.relpath(Path(shared_dir).resolve(), path.resolve())
        complete_payload = {
            "version": 1,
            "format": format_name,
            "shared_dir": rel_shared,
            "files": manifest,
        }
        if format_name == "fsdp2_dcp":
            shared = Path(shared_dir)
            if not (shared / ".metadata").is_file():
                raise ValueError("FSDP2 DCP checkpoint missing .metadata")
            shared_files = {p.relative_to(shared).as_posix(): _signature(p) for p in shared.rglob("*") if p.is_file()}
            complete_payload["version"] = 2
        if shared_files is not None:
            complete_payload["shared_files"] = dict(shared_files)
        atomic_json(stage / "complete.json", complete_payload)
    atomic_json(path.parent / "latest.json", {"checkpoint": path.name, "complete": _signature(path / "complete.json")})
    return path


def verify_checkpoint(checkpoint_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify checkpoint manifest and SHA-256 signatures for all required files."""
    path = Path(checkpoint_dir)
    manifest = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    fmt = manifest.get("format")
    if manifest.get("version") != 1 and not (manifest.get("version") == 2 and fmt == "fsdp2_dcp"):
        raise ValueError("Incomplete checkpoint manifest")
    if fmt in {"fsdp2_dcp", "fsdp2_rank0"}:
        if not {"rng.pt", "trainer_state.json"} <= set(files):
            raise ValueError("Incomplete FSDP2 checkpoint manifest")
        allowed = {"rng.pt", "trainer_state.json", "data_stream.pt"}
        for name, expected in files.items():
            if name not in allowed or _signature(path / name) != expected:
                raise ValueError("Checkpoint integrity verification failed")
        shared_rel = manifest.get("shared_dir")
        if shared_rel is None and manifest["version"] == 1:
            # Older distributed runs used <run>/checkpoints/step-N[/dcp].
            if path.parent.name == "checkpoints" and path.parent.parent.name.startswith("rank-"):
                shared = path.parent.parent.parent / "checkpoints" / path.name
            else:
                shared = path
            if fmt == "fsdp2_dcp":
                shared /= "dcp"
            shared_rel = os.path.relpath(shared, path)
            manifest["shared_dir"] = shared_rel
        shared_dir = _resolve_shared_dir(path, shared_rel)
        if fmt == "fsdp2_dcp":
            if not (shared_dir / ".metadata").is_file():
                raise ValueError("FSDP2 DCP checkpoint missing .metadata")
            if manifest["version"] == 2 or "shared_files" in manifest:
                signatures = manifest.get("shared_files", {})
                names = {p.relative_to(shared_dir).as_posix() for p in shared_dir.rglob("*") if p.is_file()}
                if (
                    ".metadata" not in signatures
                    or set(signatures) != names
                    or any(_signature(shared_dir / name) != expected for name, expected in signatures.items())
                ):
                    raise ValueError("FSDP2 shard integrity verification failed")
        else:
            shared_files = manifest.get("shared_files") or {}
            if not {"model.pt", "optimizer.pt"} <= set(shared_files):
                raise ValueError("Incomplete FSDP2 shared_files manifest")
            for name, expected in shared_files.items():
                if name not in {"model.pt", "optimizer.pt"} or _signature(shared_dir / name) != expected:
                    raise ValueError("FSDP2 shared checkpoint integrity verification failed")
        return cast("dict[str, Any]", manifest)
    if not {"model.pt", "optimizer.pt", "rng.pt", "trainer_state.json"} <= set(files):
        raise ValueError("Incomplete checkpoint manifest")
    allowed = {"model.pt", "optimizer.pt", "rng.pt", "trainer_state.json", "data_stream.pt"}
    for name, expected in files.items():
        if name not in allowed or _signature(path / name) != expected:
            raise ValueError("Checkpoint integrity verification failed")
    return cast("dict[str, Any]", manifest)


def load_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: Any = None,
    optimizer: Any = None,
    *,
    model_hash: str,
    protocol_hash: str,
    mode: str,
    data_stream: Any = None,
    map_location: Any = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Verify and restore model, optimizer, RNG, and optional stream state from `checkpoint_dir`."""
    import numpy as np
    import torch

    path = Path(checkpoint_dir)
    manifest = verify_checkpoint(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    for key, expected in {"model_hash": model_hash, "protocol_hash": protocol_hash, "mode": mode}.items():
        if state.get(key) != expected:
            raise ValueError(f"Resume compatibility mismatch: {key}")
    if data_stream is not None and "data_stream.pt" not in manifest["files"]:
        raise ValueError("Checkpoint lacks required data stream state")
    if manifest.get("format") in {"fsdp2_dcp", "fsdp2_rank0"}:
        if model is not None or optimizer is not None:
            raise ValueError("FSDP2 shared checkpoints must be loaded via the FSDP2 distributed loader")
    else:
        if model is not None:
            model.load_state_dict(torch.load(path / "model.pt", map_location=map_location, weights_only=True))
        if optimizer is not None:
            optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location=map_location, weights_only=True))
    if data_stream is not None:
        data_stream.load_state_dict(torch.load(path / "data_stream.pt", map_location="cpu", weights_only=True))
    if restore_rng:
        rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=True)
        random.setstate(rng["python"])
        np_state = rng["numpy"]
        if isinstance(np_state, (list, tuple)) and len(np_state) == 5 and not isinstance(np_state[1], np.ndarray):
            np_state = (np_state[0], np.asarray(np_state[1], dtype=np.uint32), np_state[2], np_state[3], np_state[4])
        np.random.set_state(np_state)
        torch.set_rng_state(rng["torch"])
        cuda_rng = rng.get("cuda")
        if cuda_rng is not None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA RNG state requires CUDA to resume")
            cur_dev = torch.cuda.current_device()
            if isinstance(cuda_rng, list):
                state_tensor = cuda_rng[cur_dev] if cur_dev < len(cuda_rng) else cuda_rng[0]
                torch.cuda.set_rng_state(state_tensor, cur_dev)
            else:
                torch.cuda.set_rng_state(cuda_rng, cur_dev)
    return cast("dict[str, Any]", state)


def load_weights_for_transfer(
    checkpoint_dir: str | os.PathLike[str],
    model: Any = None,
    *,
    map_location: Any = "cpu",
    allowed_config_changes: Sequence[str] = ("seq_len", "rope_base", "yarn_scale"),
    target_config: Any = None,
) -> dict[str, Any]:
    """Load verified weights only for Stage-2 context extension or transfer.

    Verifies checkpoint integrity and rejects architectural mismatches outside
    ``allowed_config_changes``. Optimizer, RNG, and data stream state are not
    restored. Returns portable SHA-256 provenance without local host paths.
    """
    import torch

    path = Path(checkpoint_dir)
    manifest = verify_checkpoint(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    allowed = set(allowed_config_changes) | {"description", "name", "lm_z_loss_coef"}
    target_cfg = target_config if target_config is not None else getattr(model, "config", None)
    if target_cfg is not None and "config" in state:
        parent_cfg = state["config"]
        target_dict = target_cfg.to_dict() if hasattr(target_cfg, "to_dict") else dict(target_cfg)
        mismatched = [
            key
            for key in set(parent_cfg) | set(target_dict)
            if key not in allowed and parent_cfg.get(key) != target_dict.get(key)
        ]
        if mismatched:
            raise ValueError(f"Transfer checkpoint structural mismatch on: {sorted(mismatched)}")
    fmt = manifest.get("format")
    if fmt == "fsdp2_dcp":
        raise ValueError(
            "Cannot load weights directly from a sharded FSDP2 DCP checkpoint ('fsdp2_dcp'); "
            "consolidate to a full model.pt state_dict first"
        )
    if fmt == "fsdp2_rank0":
        shared_dir = _resolve_shared_dir(path, str(manifest.get("shared_dir") or ""))
        model_path = shared_dir / "model.pt"
        model_sha256 = (manifest.get("shared_files") or {})["model.pt"]["sha256"]
    else:
        model_path = path / "model.pt"
        model_sha256 = manifest["files"]["model.pt"]["sha256"]
    if model is not None:
        weights = torch.load(model_path, map_location=map_location, weights_only=True)
        model.load_state_dict(weights)
    return {
        "parent_checkpoint_sha256": _signature(path / "complete.json")["sha256"],
        "parent_model_sha256": model_sha256,
        "parent_model_hash": state.get("model_hash"),
        "parent_protocol_hash": state.get("protocol_hash"),
        "parent_step": state.get("step"),
        "parent_tokens": state.get("tokens"),
    }


def verified_step(path: str | os.PathLike[str], verify: Any = verify_checkpoint) -> int:
    """Return the signed trainer step and enforce the directory's step claim."""
    path = Path(path)
    verify(path)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    step = state["step"]
    if type(step) is not int or step < 0 or (path.name.startswith("step-") and path.name != f"step-{step}"):
        raise ValueError("Checkpoint directory and trainer step disagree")
    return step


def resolve_checkpoint(output_dir: str | os.PathLike[str], resume: str | os.PathLike[str] = "auto") -> Path | None:
    """Locate and verify the latest or explicitly requested checkpoint in `output_dir`."""
    if resume == "never":
        return None
    if resume != "auto":
        path = Path(resume)
        verified_step(path)
        return path
    root = Path(output_dir)
    failure = None
    numbered = {}
    legacy = []
    errors = (OSError, ValueError, KeyError, TypeError, AttributeError)
    for directory in (root / "checkpoints", root):
        for marker in directory.glob("step-*/complete.json"):
            path = marker.parent
            if path.name[5:].isdigit() and not path.is_symlink() and (path / "trainer_state.json").is_file():
                numbered[path] = int(path.name[5:])
        latest = directory / "latest.json"
        if not latest.exists():
            continue
        try:
            pointer = json.loads(latest.read_text(encoding="utf-8"))
            name = pointer["checkpoint"]
            if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
                raise ValueError("Invalid checkpoint pointer")
            path = directory / name
            if path.is_symlink() or _signature(path / "complete.json") != pointer["complete"]:
                raise ValueError("Checkpoint completion marker verification failed")
            if path not in numbered:
                legacy.append(path)
        except errors as exc:
            failure = exc

    best = None
    for path in legacy:
        try:
            step = verified_step(path)
            if best is None or step > best[0]:
                best = step, path
        except errors as exc:
            failure = exc
    # A valid latest pointer may lag a committed directory after a crash.
    for path in sorted(numbered, key=lambda item: numbered[item], reverse=True):
        if best is not None and best[0] > numbered[path]:
            break
        try:
            verified_step(path)
            return path
        except errors as exc:
            failure = exc
    if best is not None:
        return best[1]
    if failure is not None:
        raise ValueError("No verified checkpoint available") from failure
    return None
