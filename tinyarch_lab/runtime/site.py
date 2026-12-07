"""Dependency-free, explicit runtime location configuration."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULTS = {
    "runtime_dir": "local/runtime",
    "data_dir": "local/data",
    "output_dir": "local/runs",
    "hf_cache_dir": "local/cache/huggingface",
    "wandb_mode": "disabled",
    "swanlab_mode": "disabled",
    "trackers": "jsonl",
    "backend": "auto",
}


def load_site_config(
    site_config: str | os.PathLike[str] | None = None,
    cli: Any = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve CLI values over a JSON site file, environment and defaults."""
    env = os.environ if environ is None else environ
    result = dict(DEFAULTS)
    for key in result:
        value = env.get("TINYARCH_LAB_" + key.upper())
        if value is not None:
            result[key] = value
    if "TINYARCH_LAB_HF_CACHE_DIR" not in env and env.get("HF_HOME"):
        result["hf_cache_dir"] = env["HF_HOME"]
    if "TINYARCH_LAB_WANDB_MODE" not in env and env.get("WANDB_MODE"):
        result["wandb_mode"] = env["WANDB_MODE"]
    if "TINYARCH_LAB_SWANLAB_MODE" not in env and env.get("SWANLAB_MODE"):
        result["swanlab_mode"] = env["SWANLAB_MODE"]
    if site_config is not None:
        payload = json.loads(Path(site_config).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) - set(DEFAULTS):
            raise ValueError("Site config must contain supported configuration keys only")
        result.update(payload)
    if cli is not None:
        values = cli if isinstance(cli, dict) else vars(cli)
        result.update({key: value for key, value in values.items() if key in DEFAULTS and value is not None})
        if values.get("output") is not None:
            result["output_dir"] = values["output"]
    result = {key: os.fspath(value) if isinstance(value, os.PathLike) else value for key, value in result.items()}
    if any(not isinstance(value, str) or not value.strip() for value in result.values()):
        raise ValueError("Site configuration values must be nonempty strings")
    if result["backend"] not in {"auto", "cpu", "ddp", "fsdp2", "tpu_xla"}:
        raise ValueError("Unsupported runtime backend")
    if result["wandb_mode"] not in {"online", "offline", "disabled"}:
        raise ValueError("Unsupported tracking mode")
    if result["swanlab_mode"] not in {"cloud", "local", "offline", "disabled"}:
        raise ValueError("Unsupported SwanLab mode")
    supported = {"jsonl", "csv", "tensorboard", "wandb", "swanlab"}
    if any(name.strip() not in supported for name in result["trackers"].split(",")):
        raise ValueError("Unknown tracker backend")
    return result


def configure_environment(
    site: Mapping[str, str],
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Create writable cache directories before exposing them to runtimes."""
    env = os.environ if environ is None else environ
    runtime = Path(site["runtime_dir"]).expanduser().resolve()
    paths = {
        "HF_HOME": Path(site["hf_cache_dir"]).expanduser().resolve(),
        "TRITON_CACHE_DIR": runtime / "triton",
        "TORCHINDUCTOR_CACHE_DIR": runtime / "inductor",
        "TMPDIR": runtime / "tmp",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
        # Probe actual writability rather than relying on permission bits.
        import tempfile

        with tempfile.TemporaryFile(dir=path):
            pass
    updates = {key: str(path) for key, path in paths.items()}
    updates["WANDB_MODE"] = site["wandb_mode"]
    updates["SWANLAB_MODE"] = site.get("swanlab_mode", DEFAULTS["swanlab_mode"])
    env.update(updates)
    if environ is None:
        import tempfile

        tempfile.tempdir = None
    return updates
