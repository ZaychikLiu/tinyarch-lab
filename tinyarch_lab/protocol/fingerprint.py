"""Source fingerprints ignore comments, formatting and documentation strings."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any


class _StripDocstrings(ast.NodeTransformer):
    def visit(self, node):
        node = super().visit(node)
        if getattr(node, "type_params", None) == []:
            node._fields = tuple(field for field in node._fields if field != "type_params")
        return node

    def _strip(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr):
            value = node.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                node.body.pop(0)
        return node

    visit_Module = _strip
    visit_ClassDef = _strip
    visit_FunctionDef = _strip
    visit_AsyncFunctionDef = _strip


@lru_cache(maxsize=512)
def _source_metadata(filename: str, mtime_ns: int, size: int) -> tuple[str, frozenset[str]]:
    """Share one parse between portable source hashing and dependency discovery."""
    tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
    imports = frozenset(
        alias.asname or (alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    )
    normalized = ast.dump(_StripDocstrings().visit(tree), annotate_fields=True, include_attributes=False)
    return normalized, imports


_AST_HASH_CACHE: dict[
    tuple[frozenset[Path], tuple[Path, ...]],
    tuple[dict[Path, tuple[int, int]], str],
] = {}


def _file_metadata(path: str | Path) -> tuple[str, frozenset[str]]:
    path = Path(path).resolve()
    stat = path.stat()
    return _source_metadata(str(path), stat.st_mtime_ns, stat.st_size)


def _relative_label(path: Path, roots: tuple[Path, ...], common_root: Path | None) -> str | None:
    for root in roots:
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    if common_root is not None:
        try:
            return path.relative_to(common_root).as_posix()
        except ValueError:
            return path.name
    return None


def ast_source_hash(paths: list[str | Path], *, roots: Sequence[str | Path] | None = None) -> str:
    """Hash an order-independent source set without including host filenames."""
    resolved_paths = [Path(path).resolve() for path in paths]
    resolved_roots = tuple(Path(root).resolve() for root in roots) if roots else ()
    path_set = frozenset(resolved_paths)
    cache_key = (path_set, resolved_roots)
    cached = _AST_HASH_CACHE.get(cache_key)
    if cached is not None:
        cached_sigs, digest_value = cached
        if all(
            (st := p.stat()).st_mtime_ns == mtime and st.st_size == size for p, (mtime, size) in cached_sigs.items()
        ):
            return digest_value

    common_root: Path | None = None
    if not resolved_roots and len(path_set) > 1:
        try:
            common_root = Path(os.path.commonpath([str(p) for p in path_set]))
        except ValueError:
            common_root = None

    entries: list[Any] = []
    sigs: dict[Path, tuple[int, int]] = {}
    for path in sorted(path_set):
        st = path.stat()
        sigs[path] = (st.st_mtime_ns, st.st_size)
        tree_dump = _source_metadata(str(path), st.st_mtime_ns, st.st_size)[0]
        label = _relative_label(path, resolved_roots, common_root)
        entries.append([label, tree_dump] if label is not None else tree_dump)

    digest_value = hashlib.sha256(json.dumps(sorted(entries), separators=(",", ":")).encode()).hexdigest()
    if len(_AST_HASH_CACHE) >= 512:
        _AST_HASH_CACHE.clear()
    _AST_HASH_CACHE[cache_key] = (sigs, digest_value)
    return digest_value


def project_fingerprint() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    return {
        name: ast_source_hash(list((package / name).rglob("*.py")), roots=(package,)) for name in ("models", "protocol")
    }


def method_source_fingerprint(config: Any, *, trace_seq_len: int | None = None) -> str:
    """Hash executed method sources and their imported local module closure.

    Combines two stages:
    1. Dynamic trace: runs a zero-allocation FakeTensorMode forward/backward pass
       over ``trace_seq_len`` tokens (defaulting to ``min(config.seq_len, 4)``)
       under ``sys.settrace`` to record every executed local Python module,
       restoring the previous trace function and RNG state on exit.
    2. Static AST closure: expands imported local modules from those frames,
       strips comments, formatting, and docstrings via ``ast_source_hash``
       (excluding host filenames), and mixes in any plugin ``method.json``.
    """
    import inspect
    import sys
    import types

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tinyarch_lab.models.registry import build_model

    if trace_seq_len is not None:
        if isinstance(trace_seq_len, bool) or not isinstance(trace_seq_len, int) or trace_seq_len < 1:
            raise ValueError("trace_seq_len must be a positive integer")
        effective_trace_seq_len = max(1, min(int(config.seq_len), trace_seq_len))
    else:
        effective_trace_seq_len = max(1, min(int(config.seq_len), 4))

    # Resolve lazy model imports before tracing so cold and warm calls agree.
    importlib.import_module("tinyarch_lab.models.lm")
    from tinyarch_lab.models.plugins import discover_plugins

    package = Path(__file__).resolve().parents[1]
    plugin_key = config.name if config.plugin is None else config.plugin
    plugin = discover_plugins().get(plugin_key)
    roots = [package]
    if plugin:
        roots.append(Path(plugin["path"]).resolve())
    paths, modules = set(), set()
    seen_files: dict[str, Path | None] = {}

    def local(path: Path) -> bool:
        return any(path.is_relative_to(root) for root in roots)

    def trace(frame, event, arg):
        if event == "call":
            filename = frame.f_code.co_filename
            resolved = seen_files.get(filename)
            if resolved is None and filename not in seen_files:
                if filename.endswith(".py"):
                    cand = Path(filename).resolve()
                    resolved = cand if local(cand) else None
                seen_files[filename] = resolved
            if resolved is not None:
                paths.add(resolved)
                modules.add(frame.f_globals.get("__name__", ""))
        # Only call events matter; suppress per-line tracing in tensor libraries.
        return None

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_non_fake_inputs=True):
            model = build_model(config)
            ids = torch.zeros((1, effective_trace_seq_len), dtype=torch.long)
            model(ids, targets=ids, collect_telemetry=False)["loss"].backward()
    finally:
        sys.settrace(previous)
    pending = list(modules)
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        module = sys.modules.get(name)
        if module is None:
            continue
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if not local(path):
            continue
        if path.suffix == ".py":
            paths.add(path)
        # Import machinery attaches loaded children to package namespaces. Those
        # implicit attributes are not source dependencies of the parent package.
        imports = _file_metadata(path)[1]
        for binding, value in vars(module).items():
            if isinstance(value, types.ModuleType) and binding not in imports:
                continue
            dependency = (
                value.__name__
                if isinstance(value, types.ModuleType)
                else getattr(value, "__module__", None)
                if inspect.isclass(value) or inspect.isfunction(value)
                else None
            )
            if dependency and dependency not in visited:
                pending.append(dependency)
    manifests = []
    if plugin:
        root = Path(plugin["path"]).resolve()
        paths.update(
            p.resolve()
            for p in root.rglob("*.py")
            if not any(part.startswith(".") for part in p.relative_to(root).parts)
        )
        manifests.append(json.loads((root / "method.json").read_text(encoding="utf-8")))
    payload = {"sources": ast_source_hash(sorted(paths), roots=roots), "manifests": manifests}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
