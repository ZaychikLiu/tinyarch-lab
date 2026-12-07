"""Clean, checksummed safetensors / weights-only serialization for ModularLM."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from tinyarch_lab import __version__

from .config import LMConfig

if TYPE_CHECKING:
    from .lm import ModularLM

PRETRAINED_SCHEMA = "tinyarch-lab-pretrained-v1"
MANIFEST_FILENAME = "tinyarch_manifest.json"
CONFIG_FILENAME = "config.json"
SAFETENSORS_FILENAME = "model.safetensors"
TORCH_WEIGHTS_FILENAME = "model.pt"


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _validate_plain_filename(name: Any, *, field: str) -> str:
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValueError(f"Invalid {field}: {name!r}")
    if "/" in name or "\\" in name or "\x00" in name or Path(name).name != name:
        raise ValueError(f"{field} must be a single plain filename without path separators: {name!r}")
    return name


def _validate_user_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping when provided")
    encoded = json.dumps(dict(metadata), sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TypeError("metadata must serialize to a JSON object")
    return decoded


def save_pretrained(
    model: ModularLM,
    save_directory: str | os.PathLike[str],
    *,
    safe_serialization: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a ModularLM config, weights, and SHA-256 manifest atomically.

    Uses ``safetensors`` by default so weights never execute arbitrary pickle
    opcodes when shared across untrusted hosts. Tied weights are cloned cleanly
    to contiguous CPU tensors before writing and re-bound on ``load_pretrained``.
    """
    from .lm import ModularLM

    if not isinstance(model, ModularLM):
        raise TypeError(f"save_pretrained expects a ModularLM instance, got {type(model).__name__}")
    raw_dir = os.fspath(save_directory)
    if not raw_dir or "\x00" in raw_dir:
        raise ValueError("save_directory must be a valid nonempty path")
    dest = Path(raw_dir)
    if dest.exists() and dest.is_symlink():
        raise ValueError("save_directory must not be a symlink")
    dest.mkdir(parents=True, exist_ok=True)
    for fname in (CONFIG_FILENAME, MANIFEST_FILENAME, SAFETENSORS_FILENAME, TORCH_WEIGHTS_FILENAME):
        if (dest / fname).is_symlink():
            raise ValueError(f"Refusing to overwrite symlink target {dest / fname}")

    cfg_dict = model.config.to_dict()
    canonical_cfg = model.config.canonical_json()
    cfg_sha256 = hashlib.sha256(canonical_cfg.encode("utf-8")).hexdigest()
    user_meta = _validate_user_metadata(metadata)

    # Materialize independent contiguous CPU buffers so tied weights save cleanly in safetensors.
    cpu_state = {key: tensor.detach().cpu().contiguous().clone() for key, tensor in model.state_dict().items()}

    if safe_serialization:
        try:
            from safetensors.torch import save_file
        except ImportError as exc:
            raise ImportError(
                "safetensors is required for safe_serialization=True; install with "
                "`pip install 'tinyarch-lab[interop]'` or pass safe_serialization=False"
            ) from exc
        weights_file = SAFETENSORS_FILENAME
        weights_format = "safetensors"
        weights_path = dest / weights_file
        tmp_weights = dest / f".{weights_file}.{os.getpid()}.tmp"
        header_meta = {
            "schema": PRETRAINED_SCHEMA,
            "tinyarch_version": str(__version__),
            "config_fingerprint": model.config.fingerprint,
            "config_sha256": cfg_sha256,
            "preset_name": str(model.config.name),
            "family": str(model.config.family),
        }
        try:
            save_file(cpu_state, str(tmp_weights), metadata=header_meta)
            os.replace(tmp_weights, weights_path)
        finally:
            if tmp_weights.exists():
                tmp_weights.unlink(missing_ok=True)
    else:
        weights_file = TORCH_WEIGHTS_FILENAME
        weights_format = "torch_weights_only"
        weights_path = dest / weights_file
        tmp_weights = dest / f".{weights_file}.{os.getpid()}.tmp"
        try:
            torch.save(cpu_state, tmp_weights)
            os.replace(tmp_weights, weights_path)
        finally:
            if tmp_weights.exists():
                tmp_weights.unlink(missing_ok=True)

    weights_sha256, weights_bytes = _sha256_file(weights_path)
    _atomic_write_json(dest / CONFIG_FILENAME, cfg_dict)

    manifest: dict[str, Any] = {
        "schema": PRETRAINED_SCHEMA,
        "tinyarch_version": str(__version__),
        "preset_name": model.config.name,
        "family": model.config.family,
        "plugin": model.config.plugin,
        "config_file": CONFIG_FILENAME,
        "config_fingerprint": model.config.fingerprint,
        "config_sha256": cfg_sha256,
        "weights_file": weights_file,
        "weights_format": weights_format,
        "weights_sha256": weights_sha256,
        "weights_bytes": weights_bytes,
        "tied_embeddings": bool(model.config.tie_embeddings and not model.config.mup_enabled),
    }
    if user_meta:
        manifest["metadata"] = user_meta
    _atomic_write_json(dest / MANIFEST_FILENAME, manifest)
    return dest.resolve()


def load_pretrained(
    pretrained_dir: str | os.PathLike[str],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    verify_checksum: bool = True,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
) -> ModularLM:
    """Load a ModularLM checkpoint saved by ``save_pretrained``.

    Validates path boundaries, reconstructs ``LMConfig`` / ``PluginConfig``,
    verifies SHA-256 weight integrity when ``verify_checksum=True``, and never
    uses unguarded pickle deserialization (``safetensors`` or ``weights_only=True``).
    """
    from .lm import ModularLM
    from .plugins import build_plugin_model, discover_plugins

    raw_dir = os.fspath(pretrained_dir)
    if not raw_dir or "\x00" in raw_dir:
        raise ValueError("pretrained_dir must be a valid nonempty path")
    root = Path(raw_dir)
    if root.is_symlink():
        raise ValueError("pretrained_dir must not be a symlink")
    if not root.is_dir():
        raise FileNotFoundError(f"Pretrained directory not found: {root}")
    root_resolved = root.resolve()

    cfg_path = root / CONFIG_FILENAME
    if cfg_path.is_symlink() or not cfg_path.is_file() or not cfg_path.resolve().is_relative_to(root_resolved):
        raise FileNotFoundError(f"Missing or unsafe config file in {root}")
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg_raw, Mapping):
        raise ValueError("config.json must decode to a JSON object")
    config = LMConfig.from_dict(cfg_raw)
    config.validate()

    manifest_path = root / MANIFEST_FILENAME
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        if (
            manifest_path.is_symlink()
            or not manifest_path.is_file()
            or not manifest_path.resolve().is_relative_to(root_resolved)
        ):
            raise ValueError(f"Unsafe manifest path in {root}")
        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_manifest, dict) or loaded_manifest.get("schema") != PRETRAINED_SCHEMA:
            raise ValueError(f"Unsupported or invalid {MANIFEST_FILENAME} schema")
        manifest = loaded_manifest

    if manifest is not None:
        manifest_plugin = manifest.get("plugin")
        if isinstance(manifest_plugin, str) and config.plugin != manifest_plugin:
            if "plugin" not in cfg_raw:
                config = LMConfig.from_dict({**cfg_raw, "plugin": manifest_plugin})
                config.validate()
            else:
                raise ValueError(f"Manifest plugin mismatch: expected {manifest_plugin!r}, got {config.plugin!r}")
        if manifest.get("config_fingerprint") != config.fingerprint:
            raise ValueError(
                f"Config fingerprint mismatch: expected {manifest.get('config_fingerprint')}, got {config.fingerprint}"
            )
        expected_cfg_sha = manifest.get("config_sha256")
        if expected_cfg_sha is not None:
            actual_cfg_sha = hashlib.sha256(config.canonical_json().encode("utf-8")).hexdigest()
            if actual_cfg_sha != expected_cfg_sha:
                raise ValueError("Canonical config SHA-256 mismatch")
        weights_file = _validate_plain_filename(manifest.get("weights_file"), field="weights_file")
        weights_format = str(manifest.get("weights_format") or "")
    elif (root / SAFETENSORS_FILENAME).is_file():
        weights_file = SAFETENSORS_FILENAME
        weights_format = "safetensors"
    elif (root / TORCH_WEIGHTS_FILENAME).is_file():
        weights_file = TORCH_WEIGHTS_FILENAME
        weights_format = "torch_weights_only"
    else:
        raise FileNotFoundError(f"No {SAFETENSORS_FILENAME} or {TORCH_WEIGHTS_FILENAME} found in {root}")

    weights_path = root / weights_file
    if (
        weights_path.is_symlink()
        or not weights_path.is_file()
        or not weights_path.resolve().is_relative_to(root_resolved)
    ):
        raise ValueError(f"Unsafe weights path: {weights_path}")

    if verify_checksum and manifest is not None:
        expected_sha = manifest.get("weights_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError("Manifest missing valid weights_sha256")
        actual_sha, actual_bytes = _sha256_file(weights_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Weights SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        if manifest.get("weights_bytes") is not None and int(manifest["weights_bytes"]) != actual_bytes:
            raise ValueError("Weights byte length mismatch")

    if weights_format == "safetensors" or weights_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("safetensors is required to load .safetensors weights") from exc
        state_dict = load_file(str(weights_path), device="cpu")
    elif weights_format == "torch_weights_only" or weights_path.suffix in {".pt", ".bin", ".pth"}:
        loaded = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in loaded.items()
        ):
            raise ValueError("Expected flat tensor state_dict from weights_only=True checkpoint")
        state_dict = loaded
    else:
        raise ValueError(f"Unsupported weights format: {weights_format or weights_file}")

    if manifest is None and not config.plugin and "plugin" not in cfg_raw and extra_paths is not None:
        if config.name and config.name in discover_plugins(extra_paths=extra_paths):
            config = LMConfig.from_dict({**cfg_raw, "plugin": config.name})
            config.validate()

    if config.plugin:
        model = build_plugin_model(config.plugin, config=config, extra_paths=extra_paths)
    else:
        model = ModularLM(config)

    model.load_state_dict(state_dict, strict=True)
    if config.tie_embeddings and not config.mup_enabled:
        model.lm_head.weight = model.token_embedding.weight
        if model.copy_head is not None:
            model.copy_head.lm_head = model.lm_head

    target_device = torch.device(device)
    if dtype is not None:
        model = model.to(device=target_device, dtype=dtype)
    else:
        model = model.to(device=target_device)
    model.eval()
    return cast("ModularLM", model)


__all__ = [
    "CONFIG_FILENAME",
    "MANIFEST_FILENAME",
    "PRETRAINED_SCHEMA",
    "SAFETENSORS_FILENAME",
    "TORCH_WEIGHTS_FILENAME",
    "load_pretrained",
    "save_pretrained",
]
