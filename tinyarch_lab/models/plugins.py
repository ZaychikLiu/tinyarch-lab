"""Manifest-only discovery and lazy, zero-edit method extensions.

Hooks use the TinyArch Lab block interfaces: mixer returns (output, loss, extras),
FFN returns (output, loss), and model subclasses ModularLM. Plugin options are
available as config.option(name); ordinary LMConfig fields remain accessible.
External roots are explicitly trusted code, imported only on load/build.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast  # noqa: F401  # evaluated by get_type_hints(PluginConfig.__init__)
from urllib.parse import urlparse
from urllib.request import url2pathname

from .config import LMConfig

if TYPE_CHECKING:
    from .lm import ModularLM

ROOT = Path(__file__).resolve().parents[1] / "methods"
ENTRY_POINT_GROUP = "tinyarch_lab.methods"
FAMILIES = ("baseline", "linear", "sparse", "kv_friendly", "hybrid", "residual", "moe", "looped", "memory", "others")
HOOKS = ("mixer", "ffn", "block", "model", "init", "stages", "check", "config_overrides", "frozen")
NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DISCOVERY_CACHE: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
_LAST_ENTRY_POINT_ERRORS: list[dict[str, str]] | None = None


def clear_plugin_cache() -> None:
    """Invalidate cached plugin manifest discovery and loaded plugin modules."""
    global _LAST_ENTRY_POINT_ERRORS
    _DISCOVERY_CACHE.clear()
    _load_plugin.cache_clear()
    _LAST_ENTRY_POINT_ERRORS = None


def _dir_signature(roots: list[Path]) -> tuple[tuple[str, float], ...]:
    entries: list[tuple[str, float]] = []
    for root in roots:
        if not root.is_dir():
            entries.append((str(root), -1.0))
            continue
        try:
            entries.append((str(root), root.stat().st_mtime))
            for manifest in sorted(root.glob("*/method.json")):
                entries.append((str(manifest), manifest.stat().st_mtime))
        except OSError:
            entries.append((str(root), -2.0))
    return tuple(entries)


def _value(value):
    return (
        isinstance(value, (str, bool, int))
        or isinstance(value, float)
        and math.isfinite(value)
        or isinstance(value, list)
        and all(_value(v) for v in value)
    )


def _resolve_entry_point_manifest(entry_point: Any) -> Path | None:
    """Locate method.json for an entry point purely on disk without importing it."""
    module_part = str(getattr(entry_point, "value", "")).split(":", 1)[0].strip()
    if not module_part:
        return None
    rel_dir = Path(*module_part.split("."))
    rel_manifest = rel_dir / "method.json"
    dist = getattr(entry_point, "dist", None)
    if dist is not None:
        try:
            located = Path(os.fspath(dist.locate_file(rel_manifest)))
            if located.is_file():
                return located.resolve()
        except Exception:
            pass
        try:
            files = getattr(dist, "files", None) or ()
            target_suffix = rel_manifest.as_posix()
            for item in files:
                posix = Path(os.fspath(item)).as_posix()
                if posix == target_suffix or posix.endswith("/" + target_suffix):
                    located = Path(os.fspath(dist.locate_file(item)))
                    if located.is_file():
                        return located.resolve()
        except Exception:
            pass
        try:
            direct_url_raw = dist.read_text("direct_url.json")
            if direct_url_raw:
                direct_url = json.loads(direct_url_raw)
                raw_url = str(direct_url.get("url", ""))
                parsed = urlparse(raw_url)
                if parsed.scheme == "file":
                    src_root = Path(url2pathname(parsed.path))
                    for candidate_base in (src_root, src_root / "src"):
                        candidate = candidate_base / rel_manifest
                        if candidate.is_file():
                            return candidate.resolve()
        except Exception:
            pass
    return None


def _discover_entry_point_entries() -> list[tuple[str, str, Path, str]]:
    """Return `(ep_name, dist_name, manifest_path, module_name)` without executing entry points."""
    global _LAST_ENTRY_POINT_ERRORS
    if os.environ.get("TINYARCH_LAB_DISABLE_ENTRY_POINTS", "").strip().lower() in {"1", "true", "yes"}:
        _LAST_ENTRY_POINT_ERRORS = []
        return []
    entries: list[tuple[str, str, Path, str]] = []
    errors: list[dict[str, str]] = []
    eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    for ep in sorted(eps, key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", "")))):
        dist = getattr(ep, "dist", None)
        dist_name = str(getattr(dist, "name", "") or "")
        module_part = str(getattr(ep, "value", "")).split(":", 1)[0].strip()
        manifest_path = _resolve_entry_point_manifest(ep)
        if manifest_path is None:
            warnings.warn(
                f"Entry point {ep.name!r} ({ep.value!r}) has no discoverable method.json; skipping.",
                UserWarning,
                stacklevel=3,
            )
            errors.append(
                {
                    "name": str(getattr(ep, "name", "")),
                    "value": str(getattr(ep, "value", "")),
                    "distribution": dist_name,
                    "error": "Could not locate method.json from distribution metadata",
                }
            )
            continue
        entries.append((str(ep.name), dist_name, manifest_path, module_part))
    _LAST_ENTRY_POINT_ERRORS = errors
    return entries


def discover_plugin_errors() -> list[dict[str, str]]:
    """Return discovery errors recorded for unresolved `tinyarch_lab.methods` entry points."""
    if _LAST_ENTRY_POINT_ERRORS is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _discover_entry_point_entries()
    return [dict(item) for item in (_LAST_ENTRY_POINT_ERRORS or ())]


def _validate_manifest_spec(path: Path) -> tuple[str, dict[str, Any]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("Plugin declaration must be a JSON object")
    name, options = spec.get("name"), spec.get("options", {})
    if not isinstance(name, str) or not NAME.fullmatch(name) or name != path.parent.name:
        raise ValueError("Plugin name must match its lowercase package directory")
    if spec.get("family") not in FAMILIES:
        raise ValueError(f"Plugin {name}: invalid family")
    if not isinstance(options, dict) or not all(NAME.fullmatch(k) and _value(v) for k, v in options.items()):
        raise ValueError(f"Plugin {name}: invalid options")
    aliases = spec.get("config_fields", {})
    if (
        not isinstance(aliases, dict)
        or not set(aliases) <= set(options)
        or not all(v in LMConfig.__dataclass_fields__ for v in aliases.values())
    ):
        raise ValueError(f"Plugin {name}: invalid config_fields aliases")
    debug = spec.get("debug_options", {})
    if not isinstance(debug, dict) or not set(debug) <= set(options) or not all(_value(v) for v in debug.values()):
        raise ValueError(f"Plugin {name}: invalid debug_options")
    multiple = spec.get("layer_multiple", 1)
    if type(multiple) is not int or multiple < 1:
        raise ValueError(f"Plugin {name}: layer_multiple must be positive")
    paper = spec.get("paper")
    if paper is not None:
        if not isinstance(paper, dict):
            raise ValueError(f"Plugin {name}: paper must be a JSON object")
        for paper_field in ("title", "url"):
            if paper_field in paper and (not isinstance(paper[paper_field], str) or not paper[paper_field].strip()):
                raise ValueError(f"Plugin {name}: paper.{paper_field} must be a non-empty string")
    if not (path.parent / "__init__.py").is_file():
        raise ValueError(f"Plugin {name}: missing __init__.py")
    return name, dict(spec, options=options, path=str(path.parent))


def discover_plugins(
    extra_paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
    *,
    include_entry_points: bool = True,
) -> dict[str, dict[str, Any]]:
    """Read declarations without importing packages; reject ambiguous names.

    Discovers built-in plugins in ``tinyarch_lab/methods``, explicit roots passed via
    ``TINYARCH_LAB_METHOD_PATHS`` or ``extra_paths``, and PEP 621 external packages
    exposing ``[project.entry-points."tinyarch_lab.methods"]`` (manifest located on
    disk without importing third-party code).
    """
    roots = [
        ROOT,
        *(Path(p).expanduser() for p in os.environ.get("TINYARCH_LAB_METHOD_PATHS", "").split(os.pathsep) if p),
    ]
    if extra_paths is not None:
        roots.extend([Path(extra_paths)] if isinstance(extra_paths, (str, os.PathLike)) else map(Path, extra_paths))
    unique_roots = list(dict.fromkeys(p.resolve() for p in roots))
    ep_entries = _discover_entry_point_entries() if include_entry_points else []
    ep_sig = tuple(
        (ep_name, dist_name, str(mpath), module_name, mpath.stat().st_mtime if mpath.exists() else -1.0)
        for ep_name, dist_name, mpath, module_name in ep_entries
    )
    sig: tuple[Any, ...] = (_dir_signature(unique_roots), ep_sig, bool(include_entry_points))
    cached = _DISCOVERY_CACHE.get(sig)
    if cached is not None:
        return {k: dict(v, options=dict(v["options"])) for k, v in cached.items()}
    found: dict[str, dict[str, Any]] = {}
    resolved_root = ROOT.resolve()
    for root in unique_roots:
        source = "builtin" if root == resolved_root else "path"
        for path in sorted(root.glob("*/method.json")):
            name, record = _validate_manifest_spec(path)
            if name in found:
                raise ValueError(f"Duplicate plugin name: {name}")
            record["source"] = source
            found[name] = record
    for ep_name, dist_name, mpath, module_name in ep_entries:
        name, record = _validate_manifest_spec(mpath)
        if ep_name != name:
            raise ValueError(f"Entry point {ep_name!r} does not match manifest name {name!r}")
        if name in found:
            # Skip only if pointing to the exact same resolved directory already discovered via path/builtin.
            if Path(found[name]["path"]).resolve() == mpath.parent.resolve():
                continue
            raise ValueError(f"Duplicate plugin name: {name}")
        record["source"] = "entry_point"
        if module_name:
            record["module_name"] = module_name
        if dist_name:
            record["distribution"] = dist_name
        found[name] = record
    if len(_DISCOVERY_CACHE) > 32:
        _DISCOVERY_CACHE.clear()
    _DISCOVERY_CACHE[sig] = {k: dict(v, options=dict(v["options"])) for k, v in found.items()}
    return found


def _ensure_parent_packages(dotted_name: str, leaf_dir: Path) -> None:
    """Register ancestor packages in `sys.modules` so relative imports resolve without polluting `sys.path`."""
    parts = dotted_name.split(".")
    if len(parts) <= 1:
        return
    resolved_leaf = leaf_dir.resolve()
    if resolved_leaf.parts[-len(parts) :] != tuple(parts):
        return
    pkg_root = resolved_leaf.parents[len(parts) - 1]
    for depth in range(1, len(parts)):
        pkg_name = ".".join(parts[:depth])
        pkg_dir = pkg_root.joinpath(*parts[:depth])
        existing = sys.modules.get(pkg_name)
        if existing is not None:
            continue
        init_file = pkg_dir / "__init__.py"
        if init_file.is_file():
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                init_file,
                submodule_search_locations=[str(pkg_dir)],
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                mod.__package__ = pkg_name
                sys.modules[pkg_name] = mod
                try:
                    spec.loader.exec_module(mod)
                except BaseException:
                    sys.modules.pop(pkg_name, None)
                    raise
                continue
        ns_mod = ModuleType(pkg_name)
        ns_mod.__path__ = [str(pkg_dir)]
        ns_mod.__package__ = pkg_name
        sys.modules[pkg_name] = ns_mod


def load_plugin(
    name: str,
    *,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
) -> SimpleNamespace:
    """Import and cache hooks from one explicitly selected plugin."""
    specs = discover_plugins(extra_paths=extra_paths)
    if name not in specs:
        raise KeyError(f"Unknown plugin {name!r}")
    spec = specs[name]
    return _load_plugin(name, spec["path"], spec.get("module_name"))


@cache
def _load_plugin(name: str, plugin_dir: str, ep_module_name: str | None = None) -> SimpleNamespace:
    spec = json.loads((Path(plugin_dir) / "method.json").read_text(encoding="utf-8"))
    spec.setdefault("options", {})
    spec["path"] = plugin_dir
    path = Path(plugin_dir).resolve()
    init_path = (path / "__init__.py").resolve()
    is_builtin = path.parent.resolve() == ROOT.resolve()
    if is_builtin:
        module_name = f"tinyarch_lab.methods.{name}"
        module = importlib.import_module(module_name)
    else:
        loaded_module: ModuleType | None = None
        if ep_module_name:
            existing = sys.modules.get(ep_module_name)
            existing_file = getattr(existing, "__file__", None)
            if existing is not None and existing_file is not None and Path(existing_file).resolve() == init_path:
                loaded_module = existing
            else:
                try:
                    found_spec = importlib.util.find_spec(ep_module_name)
                except (ImportError, ValueError):
                    found_spec = None
                if (
                    found_spec is not None
                    and found_spec.origin is not None
                    and Path(found_spec.origin).resolve() == init_path
                ):
                    loaded_module = importlib.import_module(ep_module_name)

        if loaded_module is not None:
            module = loaded_module
        else:
            if ep_module_name:
                _ensure_parent_packages(ep_module_name, path)
                module_name = ep_module_name
            else:
                module_name = f"tinyarch_lab_plugin_{name}_{hashlib.sha256(plugin_dir.encode()).hexdigest()[:12]}"
            loader = importlib.util.spec_from_file_location(
                module_name, init_path, submodule_search_locations=[str(path)]
            )
            if loader is None or loader.loader is None:
                raise ImportError(f"Plugin {name}: unable to load module spec from {path}")
            module = importlib.util.module_from_spec(loader)
            module.__package__ = module_name
            sys.modules[module_name] = module
            try:
                loader.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
    hooks = SimpleNamespace(spec=spec, **{key: getattr(module, key, None) for key in HOOKS})
    for key in ("mixer", "ffn", "block", "init", "stages", "check"):
        if getattr(hooks, key) is not None and not callable(getattr(hooks, key)):
            raise ValueError(f"Plugin {name}: {key} must be callable")
    if (
        hooks.config_overrides is not None
        and not isinstance(hooks.config_overrides, dict)
        and not callable(hooks.config_overrides)
    ):
        raise ValueError(f"Plugin {name}: invalid config_overrides")
    if not any(getattr(hooks, k) is not None for k in ("mixer", "ffn", "block", "model", "config_overrides")):
        raise ValueError(f"Plugin {name}: no implementation hooks")
    if hooks.model is not None:
        from .lm import ModularLM

        if not isinstance(hooks.model, type) or not issubclass(hooks.model, ModularLM):
            raise ValueError(f"Plugin {name}: model must subclass ModularLM")
    if hooks.frozen is not None and (
        not isinstance(hooks.frozen, (tuple, list)) or not all(isinstance(k, str) for k in hooks.frozen)
    ):
        raise ValueError(f"Plugin {name}: frozen must list parameter names")
    return hooks


def _tupleize_option(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_tupleize_option(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _tupleize_option(v)) for k, v in value.items()))
    return value


def _normalize_plugin_options(raw: Any) -> tuple:
    if raw is None:
        return ()
    if isinstance(raw, dict):
        return tuple(sorted((str(k), _tupleize_option(v)) for k, v in raw.items()))
    if isinstance(raw, (list, tuple)):
        items = []
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"Invalid plugin_options entry: {entry!r}")
            items.append((entry[0], _tupleize_option(entry[1])))
        return tuple(items)
    raise ValueError(f"plugin_options must be a sequence of pairs or a mapping, got {type(raw).__name__}")


@dataclass(frozen=True)
class PluginConfig(LMConfig):
    """Retain non-core options in the config fingerprint, never in global state."""

    plugin_options: tuple = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PluginConfig:
        """Reconstruct a `PluginConfig` from a serialized mapping, normalizing `plugin_options`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected a mapping for {cls.__name__}.from_dict, got {type(data).__name__}")
        d = dict(data)
        if "plugin" not in d:
            name = d.get("name")
            if isinstance(name, str) and name:
                if name in discover_plugins():
                    d["plugin"] = name
                else:
                    from .registry import PRESETS

                    if name in PRESETS:
                        d["plugin"] = ""
        if "layer_mixers" in d and isinstance(d["layer_mixers"], list):
            d["layer_mixers"] = tuple(d["layer_mixers"])
        if "ngram_orders" in d and isinstance(d["ngram_orders"], list):
            d["ngram_orders"] = tuple(d["ngram_orders"])
        if "plugin_options" in d:
            d["plugin_options"] = _normalize_plugin_options(d["plugin_options"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(d.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown PluginConfig fields: {sorted(unknown)}")
        return cls(**d)


class _HookConfig:
    def __init__(self, config, options):
        self._config, self._options = config, options

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        options = object.__getattribute__(self, "_options")
        if key in options:
            return options[key]
        return getattr(object.__getattribute__(self, "_config"), key)

    def option(self, key):
        return self._options[key]


def _configure(
    config,
    name,
    options,
    *,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
):
    hooks = load_plugin(name, extra_paths=extra_paths)
    values = dict(hooks.spec["options"])
    aliases = hooks.spec.get("config_fields", {})
    if config.name == name or config.plugin == name:
        values.update({key: getattr(config, field) for key, field in aliases.items()})
    values.update(dict(getattr(config, "plugin_options", ())))
    values.update({key: options[field] for key, field in aliases.items() if field in options})
    fields = LMConfig.__dataclass_fields__
    unknown = set(options) - set(values) - set(fields)
    if unknown:
        raise ValueError(f"Plugin {name}: unknown options {sorted(unknown)}")
    values.update({k: v for k, v in options.items() if k in values})
    view = _HookConfig(config, values)
    updates = hooks.config_overrides(view) if callable(hooks.config_overrides) else dict(hooks.config_overrides or {})
    updates.update({k: v for k, v in options.items() if k in fields})
    resolved_name = options.get("name", config.name if config.plugin == name else name)
    updates.update(name=resolved_name, plugin=name, family=hooks.spec["family"])
    config = config.with_updates(**updates)
    # Store only non-default options: built-in default configurations remain plain LMConfig.
    custom = tuple(
        sorted(
            (k, _tupleize_option(v))
            for k, v in values.items()
            if k not in aliases and v != hooks.spec["options"].get(k)
        )
    )
    if custom:
        data = config.to_dict()
        data.pop("plugin_options", None)
        data["plugin"] = name
        data["layer_mixers"] = tuple(data["layer_mixers"])
        data["ngram_orders"] = tuple(data["ngram_orders"])
        config = PluginConfig(**data, plugin_options=custom)
    elif isinstance(config, PluginConfig):
        data = config.to_dict()
        data.pop("plugin_options", None)
        data["plugin"] = name
        data["layer_mixers"] = tuple(data["layer_mixers"])
        data["ngram_orders"] = tuple(data["ngram_orders"])
        config = LMConfig(**data)
    config.validate()
    if config.n_layers % hooks.spec.get("layer_multiple", 1):
        raise ValueError(f"Plugin {name}: incompatible layer count")
    view = _HookConfig(config, values)
    if hooks.check:
        hooks.check(view)
    return config, view, hooks


def _install(model, view, hooks):
    for i, block in enumerate(model.blocks):
        if hooks.mixer:
            block.mixer = hooks.mixer(view, i)
        if hooks.ffn:
            block.ffn = hooks.ffn(view, i)
        if hooks.block:
            model.blocks[i] = hooks.block(block, view, i)
            block = model.blocks[i]
        if hooks.mixer or hooks.block:
            sig_params = inspect.signature(block.mixer.forward).parameters
            block.mixer_keywords = frozenset(sig_params)
            block.mixer_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if hooks.init:
        hooks.init(model)
    for name, parameter in model.named_parameters():
        if any(fnmatchcase(name, prefix) or name.startswith(prefix + ".") for prefix in hooks.frozen or ()):
            parameter.requires_grad_(False)
    model.plugin_stages = hooks.stages(view) if callable(hooks.stages) else None
    return model


def apply_plugin(
    model_or_config: LMConfig | ModularLM,
    name: str,
    /,
    *,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
    **options: Any,
) -> LMConfig | ModularLM:
    """Configure an LMConfig, or install hooks on a structurally compatible model.

    Applying structural config changes to an already built model is rejected;
    use build_plugin_model so its parameters agree with its configuration.
    """
    if isinstance(model_or_config, LMConfig):
        return cast("LMConfig", _configure(model_or_config, name, options, extra_paths=extra_paths)[0])
    from .lm import ModularLM

    if not isinstance(model_or_config, ModularLM):
        raise TypeError("Expected LMConfig or ModularLM")
    config, view, hooks = _configure(model_or_config.config, name, options, extra_paths=extra_paths)
    before, after = model_or_config.config.to_dict(), config.to_dict()
    identity = {"name", "family", "description", "plugin", "plugin_options"}
    if any(before.get(k) != v for k, v in after.items() if k not in identity):
        raise ValueError("Structural plugin changes require build_plugin_model")
    if hooks.model and not isinstance(model_or_config, hooks.model):
        raise ValueError("Plugin model subclass requires build_plugin_model")
    model_or_config.config = config
    return cast("ModularLM", _install(model_or_config, view, hooks))


def build_plugin_model(
    name: str,
    /,
    config: LMConfig | None = None,
    *,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
    **overrides: Any,
) -> ModularLM:
    """Build a method without requiring registration in shared core files."""
    from .lm import ModularLM

    if config is None:
        from .registry import PRESETS

        config = PRESETS.get(name, LMConfig())
    config, view, hooks = _configure(config, name, overrides, extra_paths=extra_paths)
    model = (hooks.model or ModularLM)(view if hooks.model else config)
    model.config = config
    return cast("ModularLM", _install(model, view, hooks))


def validate_plugin_contract(
    name: str,
    *,
    extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
) -> dict:
    """Exercise shell shape, optimizer partition, fake backward and causal prefixes.

    This checks the local micro shell, not numerical equivalence to a published
    checkpoint or the correctness of a custom training-stage scheduler.
    """
    import torch
    from torch import nn
    from torch._subclasses.fake_tensor import FakeTensorMode

    shape: dict[str, int] = dict(
        vocab_size=32, seq_len=8, d_model=32, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64, n_layers=4
    )
    shape_any: dict[str, Any] = dict(shape)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = build_plugin_model(name, extra_paths=extra_paths, **shape_any).eval()
        if (
            not isinstance(model.token_embedding, nn.Embedding)
            or not isinstance(model.lm_head, nn.Linear)
            or len(model.blocks) != 4
        ):
            raise ValueError(f"Plugin {name}: invalid LM shell")
        if any(
            not isinstance(getattr(b, k, None), nn.Module)
            for b in model.blocks
            for k in ("mixer", "ffn", "norm1", "norm2")
        ):
            raise ValueError(f"Plugin {name}: invalid block shell")
        model.parameter_groups_by_role()
        ids = torch.randint(0, 32, (2, 8))
        changed = ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 32
        with torch.no_grad():
            logits = model(ids)["logits"]
            future = model(changed)["logits"]
        if logits.shape != (2, 8, 32) or not torch.isfinite(logits).all():
            raise ValueError(f"Plugin {name}: invalid logits")
        error = (logits[:, :4] - future[:, :4]).abs().max().item()
        model(ids, targets=ids)["loss"].backward()
        missing = [key for key, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise ValueError(f"Plugin {name}: unused trainable shell parameters {missing}")
        if error > 1e-5:
            raise ValueError(f"Plugin {name}: noncausal prefix, max error {error}")
        model.zero_grad(set_to_none=True)
        captured_embed: list[torch.Tensor] = []

        def _capture_embed(_mod, _args, output):
            emb = output.detach().requires_grad_(True)
            captured_embed.append(emb)
            return emb

        handle = model.token_embedding.register_forward_hook(_capture_embed)
        try:
            bwd_logits = model(ids)["logits"]
        finally:
            handle.remove()
        bwd_probe = bwd_logits[:, :4]
        (bwd_probe * torch.randn_like(bwd_probe)).sum().backward()
        if not captured_embed or all(e.grad is None for e in captured_embed):
            raise ValueError(f"Plugin {name}: token_embedding did not receive backward gradient")
        bwd_error = max(
            (e.grad[:, 4:].abs().max().item() for e in captured_embed if e.grad is not None),
            default=0.0,
        )
        model.zero_grad(set_to_none=True)
        if bwd_error > 1e-6:
            raise ValueError(f"Plugin {name}: backward noncausal prefix, max grad {bwd_error}")
        with FakeTensorMode():
            fake = build_plugin_model(name, extra_paths=extra_paths, **shape_any)
            tokens = torch.zeros((2, 8), dtype=torch.long)
            fake(tokens, targets=tokens)["loss"].backward()
    return {
        "name": name,
        "shell": True,
        "gradients": True,
        "fake_tensor": True,
        "causal": True,
        "causal_max_abs_diff": error,
        "backward_causal": True,
        "backward_causal_max_grad": bwd_error,
    }
