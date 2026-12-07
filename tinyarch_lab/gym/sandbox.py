"""Bounded checks with explicit, operator-selected isolation.

``none`` and ``subprocess_rlimit`` are for trusted code: limits do not prevent
filesystem or network access. macOS does not enforce an address-space limit;
CPU time, output-file size, core dumps and open-file limits still apply. Bubblewrap exposes required system directories and explicitly selected runtime
paths read-only, plus an isolated writable workspace. Do not place controller secrets where an
untrusted worker can read them. No backend silently falls back to another.
Worker output and exception text never cross the result boundary; command specs
are operator-facing and must not be included in public evidence.
"""

from __future__ import annotations

import base64
import math
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path, PurePosixPath

_CID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


# Apply limits inside a fresh interpreter, avoiding preexec_fn after HTTP threads
# have started. exec preserves the process group used for timeout cleanup.
_LIMIT_WRAPPER = """
import json, os, resource, sys
limits = json.loads(sys.argv[1])
for name, value in limits.items():
    key = getattr(resource, name)
    _, hard = resource.getrlimit(key)
    cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(key, (cap, cap))
os.execvpe(sys.argv[2], sys.argv[2:], os.environ)
"""
_CALL_WRAPPER = """
from contextlib import nullcontext
from pathlib import Path
import base64, pickle, sys
fn = pickle.loads(base64.b64decode(sys.argv[1]))
result = fn()
if result is False:
    raise SystemExit(1)
"""


class ExecutionSandbox:
    """Run argv without a shell, or a pickleable importable zero-arg callable.

    Callable return values are deliberately not exposed. Returning exactly
    ``False`` fails the check; other normal returns succeed. Lambdas, closures,
    and functions in ``__main__`` are unsupported; use an explicit argv instead.
    """

    def __init__(
        self,
        mode: str = "none",
        *,
        memory_bytes: int = 2_147_483_648,
        file_bytes: int = 16_777_216,
        max_open_files: int = 64,
        docker_image: str = "tinyarch-lab-gym-worker:local",
        docker_cpus: float = 1.0,
        container_python: str = "python3",
    ):
        if mode not in {"none", "subprocess_rlimit", "bwrap", "docker"}:
            raise ValueError("unsupported sandbox mode")
        for value in (memory_bytes, file_bytes, max_open_files):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("resource limits must be positive integers")
        if (
            isinstance(docker_cpus, bool)
            or not isinstance(docker_cpus, (int, float))
            or not math.isfinite(docker_cpus)
            or docker_cpus <= 0
        ):
            raise ValueError("docker_cpus must be positive finite")
        if not isinstance(container_python, str) or not container_python or "\x00" in container_python:
            raise ValueError("container_python must be a nonempty string without NUL")
        self.mode = mode
        self.memory_bytes = memory_bytes
        self.file_bytes = file_bytes
        self.max_open_files = max_open_files
        self.docker_image = docker_image
        self.docker_cpus = float(docker_cpus)
        self.container_python = container_python

    @staticmethod
    def _timeout(timeout_s: float) -> float:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise ValueError("timeout must be a positive finite number")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout must be a positive finite number")
        return float(timeout_s)

    @staticmethod
    def _docker_method_paths(raw_paths: str, cwd: str, readonly_paths: Sequence[str | Path] = ()) -> str:
        resolved_cwd = Path(cwd).resolve()
        resolved_ro = [Path(ro).resolve() for ro in readonly_paths]
        mapped: list[str] = []
        for item in raw_paths.split(os.pathsep):
            if not item:
                continue
            if item == "/workspace" or item.startswith("/workspace/"):
                norm = PurePosixPath(item)
                if ".." in norm.parts:
                    raise ValueError("docker method path cannot traverse above /workspace")
                mapped.append(norm.as_posix())
                continue
            resolved_item = Path(item).resolve()
            try:
                rel = resolved_item.relative_to(resolved_cwd)
            except ValueError:
                if any(resolved_item == ro or resolved_item.is_relative_to(ro) for ro in resolved_ro):
                    mapped.append(resolved_item.as_posix())
                    continue
                raise ValueError(
                    "docker TINYARCH_LAB_METHOD_PATHS must reside inside workdir, readonly_paths, or /workspace"
                ) from None
            mapped.append("/workspace" if str(rel) == "." else f"/workspace/{rel.as_posix()}")
        return ":".join(mapped)

    def build_spec(
        self,
        cmd: Sequence[str],
        timeout_s: float = 30,
        workdir: str | None = None,
        *,
        environment=None,
        readonly_paths=(),
        allow_missing_binary: bool = False,
        cidfile: str | Path | None = None,
    ) -> dict:
        """Build an internal launch spec; it contains operator-local paths."""
        timeout_s = self._timeout(timeout_s)
        if isinstance(cmd, (str, bytes)) or not isinstance(cmd, Sequence) or not cmd:
            raise ValueError("command must be a nonempty argv sequence")
        if any(not isinstance(arg, str) or "\x00" in arg for arg in cmd):
            raise ValueError("command arguments must be strings without NUL")
        command = list(cmd)
        env = {
            "PATH": os.defpath,
            "LANG": "C",
            "LC_ALL": "C",
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
        }
        if environment:
            if set(environment) != {"TINYARCH_LAB_METHOD_PATHS"}:
                raise ValueError("unsupported worker environment")
            if self.mode != "docker":
                env.update(environment)
        raw_cwd = workdir if workdir is not None else tempfile.gettempdir()
        cwd = os.fspath(raw_cwd) if isinstance(raw_cwd, os.PathLike) else raw_cwd
        if not isinstance(cwd, str) or not cwd or "\x00" in cwd:
            raise ValueError("invalid working directory")
        if str(Path(cwd).resolve()) == "/":
            raise ValueError("sandbox cannot expose host root")
        if self.mode == "docker":
            from .isolation import build_docker_command, filtered_docker_host_env

            docker_bin = shutil.which("docker")
            if docker_bin is None:
                if not allow_missing_binary:
                    raise RuntimeError("sandbox_unavailable")
                docker_bin = "docker"
            if command[0] == sys.executable:
                command[0] = self.container_python
            container_env: dict[str, str] | None = None
            if environment and "TINYARCH_LAB_METHOD_PATHS" in environment:
                container_env = {
                    "TINYARCH_LAB_METHOD_PATHS": self._docker_method_paths(
                        environment["TINYARCH_LAB_METHOD_PATHS"],
                        cwd,
                        readonly_paths=readonly_paths,
                    )
                }
            container_name = f"tinyarch-lab-gym-{uuid.uuid4().hex[:16]}"
            command = build_docker_command(
                command,
                image=self.docker_image,
                workdir=cwd,
                readonly_paths=readonly_paths,
                memory_bytes=self.memory_bytes,
                file_bytes=self.file_bytes,
                max_open_files=self.max_open_files,
                cpus=self.docker_cpus,
                extra_env=container_env,
                docker_bin=docker_bin,
                cidfile=cidfile,
                container_name=container_name,
                entrypoint="",
            )
            command = [
                sys.executable,
                "-I",
                "-c",
                "import os,sys;os.setsid();os.chdir(sys.argv[1]);os.execvpe(sys.argv[2],sys.argv[2:],os.environ)",
                cwd,
                *command,
            ]
            return {
                "command": command,
                "env": filtered_docker_host_env(),
                "cwd": cwd,
                "timeout_s": timeout_s,
                "mode": self.mode,
                "docker_bin": docker_bin,
                "container_name": container_name,
            }
        if self.mode != "none":
            import json

            limits = {
                "RLIMIT_CPU": max(1, math.ceil(timeout_s)),
                "RLIMIT_FSIZE": self.file_bytes,
                "RLIMIT_NOFILE": self.max_open_files,
                "RLIMIT_CORE": 0,
            }
            if sys.platform != "darwin":
                limits["RLIMIT_AS"] = self.memory_bytes
            command = [sys.executable, "-I", "-c", _LIMIT_WRAPPER, json.dumps(limits), *command]
        if self.mode == "bwrap":
            from .isolation import _BWRAP_TMPFS_BYTES, build_bwrap_readonly_binds

            bwrap = shutil.which("bwrap")
            if sys.platform != "linux" or bwrap is None:
                raise RuntimeError("sandbox_unavailable")
            binds = build_bwrap_readonly_binds(readonly_paths)
            command = [
                bwrap,
                "--die-with-parent",
                "--new-session",
                "--unshare-all",
                "--size",
                str(_BWRAP_TMPFS_BYTES),
                "--tmpfs",
                "/tmp",
                *binds,
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--bind",
                cwd,
                cwd,
                "--chdir",
                cwd,
                "--",
                *command,
            ]
        # A fresh launcher owns the session and cwd so Popen can use posix_spawn
        # after numerical libraries have initialized in the controller.
        command = [
            sys.executable,
            "-I",
            "-c",
            "import os,sys;os.setsid();os.chdir(sys.argv[1]);os.execvpe(sys.argv[2],sys.argv[2:],os.environ)",
            cwd,
            *command,
        ]
        return {"command": command, "env": env, "cwd": cwd, "timeout_s": timeout_s, "mode": self.mode}

    def run_bounded(
        self, fn_or_cmd, timeout_s: float = 30, *, workdir=None, environment=None, readonly_paths=()
    ) -> dict:
        """Return only fixed status labels and numeric exit codes, never output."""
        timeout_s = self._timeout(timeout_s)
        command = fn_or_cmd
        if callable(fn_or_cmd):
            if getattr(fn_or_cmd, "__module__", None) == "__main__" or "<locals>" in getattr(
                fn_or_cmd, "__qualname__", ""
            ):
                return {"ok": False, "status": "failed", "returncode": None, "error": "unsupported_callable"}
            try:
                encoded = base64.b64encode(pickle.dumps(fn_or_cmd)).decode("ascii")
            except (pickle.PickleError, TypeError, AttributeError):
                return {"ok": False, "status": "failed", "returncode": None, "error": "unsupported_callable"}
            py_exe = self.container_python if self.mode == "docker" else sys.executable
            command = [py_exe, "-I", "-c", _CALL_WRAPPER, encoded]
        try:
            with ExitStack() as stack:
                directory = stack.enter_context(
                    nullcontext(workdir) if workdir else tempfile.TemporaryDirectory(prefix="tinyarch-lab-gym-")
                )
                cidfile: Path | None = None
                if self.mode == "docker":
                    cid_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="tinyarch-lab-cid-"))
                    cidfile = Path(cid_dir) / "container.cid"
                spec = self.build_spec(
                    command,
                    timeout_s,
                    directory,
                    environment=environment,
                    readonly_paths=readonly_paths,
                    cidfile=cidfile,
                )
                proc = subprocess.Popen(
                    spec["command"],
                    env=spec["env"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                try:
                    code = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self._kill_group(proc)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    return {"ok": False, "status": "timeout", "returncode": None, "error": "timeout"}
                finally:
                    # Stop descendants even when the direct child exits early.
                    self._kill_group(proc)
                    if self.mode == "docker":
                        self._cleanup_docker_container(
                            spec["docker_bin"],
                            cidfile,
                            spec["env"],
                            container_name=spec.get("container_name"),
                        )
                return {"ok": code == 0, "status": "completed" if code == 0 else "failed", "returncode": code}
        except (OSError, RuntimeError, ValueError, OverflowError):
            return {
                "ok": False,
                "status": "failed",
                "returncode": None,
                "error": "sandbox_unavailable" if self.mode in {"bwrap", "docker"} else "launch_failed",
            }

    @staticmethod
    def _cleanup_docker_container(
        docker_bin: str,
        cidfile: Path | None,
        env: dict[str, str],
        *,
        container_name: str | None = None,
    ) -> None:
        targets: list[str] = []
        try:
            if cidfile is not None and cidfile.is_file():
                cid = cidfile.read_text(encoding="utf-8", errors="ignore").strip()
                if cid and _CID_RE.fullmatch(cid):
                    targets.append(cid)
        except OSError:
            pass
        if container_name and _CID_RE.fullmatch(container_name) and container_name not in targets:
            targets.append(container_name)
        if not targets:
            return
        try:
            subprocess.run(
                [docker_bin, "rm", "-f", *targets],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
                close_fds=True,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            if proc.poll() is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
