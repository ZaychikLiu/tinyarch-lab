"""Deterministic candidate snapshots and authenticated research evidence.

AST screening catches common accidental filesystem/network use. It is not a
security boundary for adversarial Python; execute candidates in a sandbox.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import io
import json
import os
import stat
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

_IMPORTS = frozenset(
    {
        "__future__",
        "math",
        "cmath",
        "typing",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
        "operator",
        "enum",
        "abc",
        "torch",
        "numpy",
        "tinyarch_lab",
    }
)
_ALLOWED_TINYARCH_LAB_PREFIXES = (
    "tinyarch_lab.models.config",
    "tinyarch_lab.models.norms",
    "tinyarch_lab.models.lm",
    "tinyarch_lab.models.mixers",
    "tinyarch_lab.models.macro",
    "tinyarch_lab.methods",
    "tinyarch_lab.losses",
)
_DANGEROUS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "help",
        "memoryview",
        "attrgetter",
        "methodcaller",
    }
)
_ATTRIBUTES = (
    frozenset(
        {
            "load",
            "save",
            "loadtxt",
            "savetxt",
            "fromfile",
            "tofile",
            "memmap",
            "load_library",
            "load_inline",
            "system",
            "popen",
            "spawn",
            "fork",
            "connect",
            "urlopen",
            "download",
            "hub",
            "distributed",
            "multiprocessing",
            "utils",
            "ctypes",
            "ctypeslib",
            "attrgetter",
            "methodcaller",
            "format_map",
            "_C",
            "ops",
            "jit",
            "package",
            "serialization",
            "storage",
            "_utils",
            "_subclasses",
            "_globals",
            "_builtins",
            "_loader",
            "_spec",
            "gi_frame",
            "gi_code",
            "gi_yieldfrom",
            "cr_frame",
            "cr_code",
            "cr_await",
            "ag_frame",
            "ag_code",
            "ag_await",
            "f_globals",
            "f_locals",
            "f_builtins",
            "f_back",
            "f_code",
            "func_globals",
            "func_code",
            "func_closure",
            "func_defaults",
            "im_func",
            "im_self",
            "im_class",
            "mro",
            "subclasses",
            "builtins",
            "__builtins__",
            "os",
            "sys",
            "_sys",
            "importlib",
            "inspect",
            "subprocess",
            "shutil",
            "pathlib",
            "io",
            "socket",
            "http",
            "urllib",
            "json",
            "pickle",
            "marshal",
            "signal",
            "open",
            "exit",
            "_exit",
        }
    )
    | _DANGEROUS
)
_FORBIDDEN_DUNDER_DEFS = frozenset(
    {
        "__del__",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
        "__getattr__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__import__",
        "__subclasscheck__",
        "__instancecheck__",
        "__init_subclass__",
    }
)
_BUILTIN_NAMES_CACHE: frozenset[str] | None = None


def _builtin_names() -> frozenset[str]:
    global _BUILTIN_NAMES_CACHE
    if _BUILTIN_NAMES_CACHE is None:
        from tinyarch_lab.models.registry import PRESETS

        methods_dir = Path(__file__).resolve().parents[1] / "methods"
        method_names = {p.name for p in methods_dir.iterdir() if p.is_dir()} if methods_dir.is_dir() else set()
        _BUILTIN_NAMES_CACHE = frozenset(PRESETS) | frozenset(method_names) | frozenset(sys.builtin_module_names)
    return _BUILTIN_NAMES_CACHE


def _is_allowed_tinyarch_module(module_name: str) -> bool:
    return any(
        module_name == prefix or module_name.startswith(prefix + ".") for prefix in _ALLOWED_TINYARCH_LAB_PREFIXES
    )


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def _name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("invalid candidate filename")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in name.split("/")):
        raise ValueError("candidate paths must be normalized and relative")
    if ":" in name or path.suffix not in {".py", ".json", ".md", ".txt", ".toml"}:
        raise ValueError("candidate file type is not permitted")
    reserved = _IMPORTS | sys.stdlib_module_names | {"sitecustomize", "usercustomize"} | _builtin_names()
    top = path.parts[0].split(".")[0]
    if top in reserved:
        raise ValueError("candidate shadows a runtime module or builtin preset")
    if path.parts[0] == "plugin" and len(path.parts) >= 2 and path.parts[1] in reserved:
        raise ValueError("candidate plugin name shadows a builtin preset or runtime module")
    return name


def _scan(source: str, local_modules: set[str], whitelist: frozenset[str]) -> None:
    try:
        tree = ast.parse(source, filename="<candidate>")
    except (SyntaxError, ValueError):
        raise ValueError("candidate Python syntax is invalid") from None
    allowed = _IMPORTS | local_modules | whitelist
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                top = parts[0]
                if top not in allowed or any(p in _ATTRIBUTES or p.startswith("__") for p in parts[1:]):
                    raise ValueError("candidate imports a forbidden module")
                if top == "tinyarch_lab" and not _is_allowed_tinyarch_module(alias.name):
                    raise ValueError("candidate imports a forbidden tinyarch_lab module")
                if alias.asname and (alias.asname in _DANGEROUS or alias.asname.startswith("__")):
                    raise ValueError("candidate uses a forbidden import alias")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1:
                raise ValueError("candidate uses a forbidden relative import")
            if node.level == 1:
                if node.module and any(p in _ATTRIBUTES or p.startswith("__") for p in node.module.split(".")):
                    raise ValueError("candidate imports a forbidden module")
            else:
                if not node.module:
                    raise ValueError("candidate imports a forbidden module")
                parts = node.module.split(".")
                top = parts[0]
                if top not in allowed or any(p in _ATTRIBUTES or p.startswith("__") for p in parts):
                    raise ValueError("candidate imports a forbidden module")
                if top == "tinyarch_lab" and not _is_allowed_tinyarch_module(node.module):
                    raise ValueError("candidate imports a forbidden tinyarch_lab module")
            for a in node.names:
                if a.name == "*" or a.name in _ATTRIBUTES or a.name in _DANGEROUS or a.name.startswith("__"):
                    raise ValueError("candidate imports a forbidden capability")
                if a.asname and (a.asname in _DANGEROUS or a.asname.startswith("__")):
                    raise ValueError("candidate uses a forbidden import alias")
        elif isinstance(node, ast.Name) and (node.id in _DANGEROUS or node.id.startswith("__")):
            raise ValueError("candidate uses a forbidden builtin")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                raise ValueError("candidate uses forbidden introspection")
            if node.attr in _ATTRIBUTES:
                raise ValueError("candidate uses a forbidden capability")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _DANGEROUS or node.name in _FORBIDDEN_DUNDER_DEFS:
                raise ValueError("candidate defines a forbidden capability")
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            if any(arg.arg in _DANGEROUS or arg.arg.startswith("__") for arg in all_args):
                raise ValueError("candidate uses a forbidden parameter name")
        elif isinstance(node, ast.ClassDef):
            if node.name in _DANGEROUS or node.name.startswith("__"):
                raise ValueError("candidate defines a forbidden class name")
        elif isinstance(node, ast.keyword) and node.arg is not None:
            if node.arg in _DANGEROUS or node.arg.startswith("__"):
                raise ValueError("candidate uses a forbidden keyword argument")


def package_candidate(
    candidate_dir_or_files, max_bytes: int = 1_048_576, max_files: int = 32, *, import_whitelist=()
) -> dict:
    """Snapshot UTF-8 source; hashes never depend on host paths or timestamps.

    Inputs are a directory or a mapping of relative paths to text/bytes.
    ``import_whitelist`` is an operator-owned extension to the import policy.
    """
    if type(max_bytes) is not int or max_bytes < 1 or type(max_files) is not int or max_files < 1:
        raise ValueError("candidate limits must be positive integers")
    files: dict[str, bytes] = {}
    total = 0

    def add(name, content):
        nonlocal total
        name = _name(name)
        if name in files:
            raise ValueError("duplicate candidate path")
        if len(files) >= max_files:
            raise ValueError("candidate exceeds file limit")
        if not isinstance(content, (str, bytes)):
            raise ValueError("candidate contents must be text or bytes")
        data = content.encode("utf-8") if isinstance(content, str) else content
        if total + len(data) > max_bytes:
            raise ValueError("candidate exceeds byte limit")
        try:
            text = data.decode("utf-8")
        except UnicodeError:
            raise ValueError("candidate files must be UTF-8 text") from None
        if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
            raise ValueError("candidate contains binary content")
        files[name] = data
        total += len(data)

    if isinstance(candidate_dir_or_files, Mapping):
        for name, content in candidate_dir_or_files.items():
            add(name, content)
    else:
        root = Path(candidate_dir_or_files)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("candidate must be a regular directory")

        def _raise_walk_error(err: OSError) -> None:
            raise err

        try:
            for directory, dirs, names in os.walk(root, followlinks=False, onerror=_raise_walk_error):
                for name in dirs + names:
                    if (Path(directory) / name).is_symlink():
                        raise ValueError("candidate symlinks are forbidden")
                for name in names:
                    path = Path(directory) / name
                    relative = path.relative_to(root).as_posix()
                    _name(relative)
                    if len(files) >= max_files:
                        raise ValueError("candidate exceeds file limit")
                    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                    with os.fdopen(fd, "rb") as stream:
                        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                            raise ValueError("candidate contains a non-regular file")
                        add(relative, stream.read(max_bytes - total + 1))
        except OSError:
            raise ValueError("candidate files could not be read") from None
    if not files:
        raise ValueError("candidate is empty")
    local_modules = {p.split("/")[0].removesuffix(".py") for p in files}
    for name, data in files.items():
        if name.endswith(".py"):
            _scan(data.decode("utf-8"), local_modules, frozenset(import_whitelist))
    manifest: list[dict[str, Any]] = [
        {"path": name, "size_bytes": len(files[name]), "sha256": hashlib.sha256(files[name]).hexdigest()}
        for name in sorted(files)
    ]
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for entry in manifest:
            info = tarfile.TarInfo(entry["path"])
            info.size = entry["size_bytes"]
            info.mode = 0o444
            try:
                tar.addfile(info, io.BytesIO(files[entry["path"]]))
            except (ValueError, UnicodeError):
                raise ValueError("candidate path cannot be archived") from None
    return {
        "sha256": hashlib.sha256(archive.getvalue()).hexdigest(),
        "manifest_sha256": hashlib.sha256(_canonical({"files": manifest})).hexdigest(),
        "manifest": manifest,
        "files": {n: files[n].decode("utf-8") for n in sorted(files)},
        "total_bytes": total,
        "file_count": len(files),
    }


_EVIDENCE_DOMAIN = "tinyarch-lab-evidence-v1"
_CORE_GATES = frozenset({"construction", "numerical", "causal", "checkpoint", "cost_coverage"})


def sign_evidence(payload: dict, secret_key: str, *, domain: str = _EVIDENCE_DOMAIN) -> dict:
    """Sign a detached JSON snapshot with domain-separated HMAC-SHA256."""
    if not isinstance(payload, dict) or not isinstance(secret_key, str) or not secret_key:
        raise ValueError("evidence requires a dictionary and nonempty secret key")
    if not isinstance(domain, str) or not domain:
        raise ValueError("evidence domain must be a nonempty string")
    data = _canonical(payload)
    mac_input = domain.encode("utf-8") + b"\x00" + data
    return {
        "payload": json.loads(data),
        "algorithm": "hmac-sha256",
        "signature": hmac.new(secret_key.encode("utf-8"), mac_input, hashlib.sha256).hexdigest(),
    }


def verify_evidence(
    signed_bundle: dict,
    secret_key: str,
    expected_schema: str | None = None,
    require_completed: bool = False,
    *,
    domain: str = _EVIDENCE_DOMAIN,
) -> bool:
    """Reject malformed, modified, or incorrectly authenticated evidence."""
    try:
        if not isinstance(signed_bundle, dict):
            return False
        if set(signed_bundle) != {"payload", "algorithm", "signature"}:
            return False
        if signed_bundle["algorithm"] != "hmac-sha256":
            return False
        if not isinstance(signed_bundle["signature"], str):
            return False
        payload = signed_bundle["payload"]
        if not isinstance(payload, dict):
            return False
        if expected_schema is not None and payload.get("schema") != expected_schema:
            return False
        if require_completed:
            if payload.get("status") != "completed":
                return False
            metrics = payload.get("metrics")
            if not isinstance(metrics, dict):
                return False
            gates = metrics.get("gates")
            if (
                not isinstance(gates, dict)
                or not _CORE_GATES <= set(gates)
                or not all(v is True for v in gates.values())
            ):
                return False
        expected = sign_evidence(payload, secret_key, domain=domain)["signature"]
        return hmac.compare_digest(expected, signed_bundle["signature"])
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return False
