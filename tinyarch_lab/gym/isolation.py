"""Host capability probing, hardened Docker argv construction, and GPU resource specs."""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,255}$")
_CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_BWRAP_PROBE_CACHE: dict[tuple[str, str], bool] = {}
_BWRAP_SYSTEM_PATHS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache")
_BWRAP_TMPFS_BYTES = 268_435_456
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_SYSNO = {
    "x86_64": 444,
    "aarch64": 444,
    "arm64": 444,
}
_SAFE_DOCKER_HOST_VARS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "USER",
    "LOGNAME",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
)


def _probe_linux_landlock() -> tuple[bool, int | None]:
    if sys.platform != "linux":
        return False, None
    lsm_path = Path("/sys/kernel/security/lsm")
    if lsm_path.is_file():
        try:
            active_lsm = lsm_path.read_text(encoding="utf-8", errors="ignore")
            if "landlock" not in {part.strip() for part in active_lsm.split(",") if part.strip()}:
                return False, None
        except OSError:
            pass
    try:
        sysno = _LANDLOCK_SYSNO.get(os.uname().machine.lower(), 444)
        libc = ctypes.CDLL(None, use_errno=True)
        syscall = libc.syscall
        syscall.argtypes = [ctypes.c_long, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        syscall.restype = ctypes.c_long
        abi = int(syscall(sysno, None, 0, _LANDLOCK_CREATE_RULESET_VERSION))
        if abi >= 1:
            return True, abi
    except Exception:
        pass
    return False, None


def filtered_docker_host_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a minimal host environment for invoking the ``docker`` CLI without leaking secrets."""
    source = os.environ if base_env is None else base_env
    env: dict[str, str] = {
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
    for key in _SAFE_DOCKER_HOST_VARS:
        if key in source and "\x00" not in source[key]:
            env[key] = source[key]
    return env


def docker_image_available(image: str = "tinyarch-lab-gym-worker:local", docker_bin: str | None = None) -> bool:
    """Return True only when the Docker daemon is reachable and ``image`` exists locally."""
    if not isinstance(image, str) or not _IMAGE_RE.fullmatch(image):
        return False
    binary = docker_bin or shutil.which("docker")
    if binary is None:
        return False
    try:
        proc = subprocess.run(
            [binary, "image", "inspect", image],
            env=filtered_docker_host_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
            close_fds=True,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _safe_home_dir() -> Path | None:
    try:
        return Path.home().resolve()
    except (RuntimeError, OSError):
        return None


def _repo_root_dir() -> Path | None:
    try:
        candidate = Path(__file__).resolve().parents[2]
    except (RuntimeError, OSError, IndexError):
        return None
    if "site-packages" in candidate.parts or "dist-packages" in candidate.parts:
        return None
    if not (candidate / ".git").exists() and not (candidate / "pyproject.toml").is_file():
        return None
    return candidate


def _home_local_dir(home_dir: Path | None) -> Path | None:
    if home_dir is None:
        return None
    local = home_dir / ".local"
    try:
        return local.resolve()
    except OSError:
        return local


def _is_home_or_ancestor(resolved_path: Path, home_dir: Path | None) -> bool:
    if str(resolved_path) == "/":
        return True
    if home_dir is None:
        return False
    return resolved_path == home_dir or home_dir.is_relative_to(resolved_path)


def _is_broad_restricted_dir(
    resolved_path: Path,
    home_dir: Path | None,
    repo_root: Path | None,
) -> bool:
    if _is_home_or_ancestor(resolved_path, home_dir):
        return True
    home_local = _home_local_dir(home_dir)
    if home_local is not None and (resolved_path == home_local or home_local.is_relative_to(resolved_path)):
        return True
    if repo_root is not None and (resolved_path == repo_root or repo_root.is_relative_to(resolved_path)):
        return True
    return False


def _is_under_dir(resolved_path: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    return resolved_path == parent or resolved_path.is_relative_to(parent)


def build_bwrap_readonly_binds(readonly_paths: Sequence[str | Path] = ()) -> list[str]:
    """Construct read-only bind arguments for bwrap without exposing ``/``, ``$HOME``, ``$HOME/.local``, or repo root."""
    home_dir = _safe_home_dir()
    home_local = _home_local_dir(home_dir)
    repo_root = _repo_root_dir()
    runtime_candidates: list[str] = [sys.prefix, sys.base_prefix]
    exe_paths = []
    for raw_exe in (Path(sys.executable),):
        exe_paths.append(raw_exe)
        try:
            exe_paths.append(raw_exe.resolve())
        except OSError:
            pass
    py_under_home_local = any(_is_under_dir(p, home_local) for p in exe_paths) or any(
        _is_under_dir(Path(p).resolve(), home_local) for p in (sys.prefix, sys.base_prefix) if Path(p).exists()
    )

    for exe in exe_paths:
        parent_parent = exe.parent.parent
        try:
            resolved_pp = parent_parent.resolve()
        except OSError:
            continue
        if _is_broad_restricted_dir(resolved_pp, home_dir, repo_root):
            # Python lives directly under $HOME, $HOME/.local, or the repo/project root;
            # bind only narrower runtime subdirectories (never $HOME/.local or repo root itself).
            try:
                resolved_parent = exe.parent.resolve()
            except OSError:
                resolved_parent = None
            if resolved_parent is not None and not _is_broad_restricted_dir(resolved_parent, home_dir, repo_root):
                runtime_candidates.append(str(exe.parent))
            else:
                try:
                    resolved_exe = exe.resolve()
                except OSError:
                    resolved_exe = None
                if resolved_exe is not None and not _is_broad_restricted_dir(resolved_exe, home_dir, repo_root):
                    runtime_candidates.append(str(exe))
            for entry in sys.path:
                if not entry:
                    continue
                try:
                    entry_resolved = Path(entry).resolve()
                except OSError:
                    continue
                if not entry_resolved.exists():
                    continue
                if _is_broad_restricted_dir(entry_resolved, home_dir, repo_root):
                    continue
                if _is_under_dir(entry_resolved, home_local) and not py_under_home_local:
                    continue
                runtime_candidates.append(str(entry_resolved))
        else:
            runtime_candidates.extend((str(parent_parent), str(resolved_pp)))

    filtered_runtime: list[str] = []
    for candidate in [*_BWRAP_SYSTEM_PATHS, *runtime_candidates]:
        path_obj = Path(candidate)
        try:
            resolved = path_obj.resolve()
        except OSError:
            continue
        if _is_broad_restricted_dir(resolved, home_dir, repo_root):
            continue
        if _is_under_dir(resolved, home_local) and not py_under_home_local:
            continue
        if path_obj.exists():
            filtered_runtime.append(str(path_obj))

    for ro in readonly_paths:
        path_obj = Path(ro)
        resolved = path_obj.resolve()
        if _is_broad_restricted_dir(resolved, home_dir, repo_root):
            raise ValueError("sandbox cannot expose host root, home directory, or repo root")
        if path_obj.exists():
            filtered_runtime.append(str(path_obj))

    binds: list[str] = []
    for path_str in dict.fromkeys(filtered_runtime):
        binds.extend(["--ro-bind", path_str, path_str])
    return binds


def _probe_bwrap_works(bwrap_bin: str) -> bool:
    """Return True only when ``bwrap`` can execute a minimal unshared namespace probe."""
    key = (bwrap_bin, sys.executable)
    cached = _BWRAP_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        binds = build_bwrap_readonly_binds()
        proc = subprocess.run(
            [
                bwrap_bin,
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
                "--",
                sys.executable,
                "-I",
                "-c",
                "pass",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
            close_fds=True,
        )
        ok = proc.returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        ok = False
    _BWRAP_PROBE_CACHE[key] = ok
    return ok


def probe_isolation_capabilities() -> dict[str, Any]:
    """Inspect available OS isolation backends without falling back silently."""
    bwrap_bin = shutil.which("bwrap")
    docker_bin = shutil.which("docker")
    bwrap_available = sys.platform == "linux" and bwrap_bin is not None and _probe_bwrap_works(bwrap_bin)
    docker_available = docker_bin is not None
    landlock_supported, landlock_abi = _probe_linux_landlock()
    if docker_available:
        recommended = "docker"
    elif bwrap_available:
        recommended = "bwrap"
    else:
        recommended = "subprocess_rlimit"
    return {
        "schema": "tinyarch-lab-gym-isolation-v1",
        "platform": sys.platform,
        "bwrap_available": bwrap_available,
        "docker_available": docker_available,
        "landlock_supported": landlock_supported,
        "landlock_abi": landlock_abi,
        "recommended_mode": recommended,
    }


def _validate_mount_source(path: str | Path, *, label: str) -> str:
    raw = str(path)
    if not raw or "\x00" in raw or ":" in raw:
        raise ValueError(f"{label} must be a valid host path without ':' or NUL")
    resolved = str(Path(raw).resolve())
    if "\x00" in resolved or ":" in resolved:
        raise ValueError(f"{label} resolves to an invalid host path without ':' or NUL")
    if resolved == "/" or _is_home_or_ancestor(Path(resolved), _safe_home_dir()):
        raise ValueError("sandbox cannot expose host root or home directory")
    return resolved


def build_docker_command(
    cmd: Sequence[str],
    *,
    image: str,
    workdir: str | Path,
    readonly_paths: Sequence[str | Path] = (),
    memory_bytes: int = 2_147_483_648,
    file_bytes: int = 16_777_216,
    max_open_files: int = 64,
    cpus: float = 1.0,
    pids_limit: int = 128,
    network_disabled: bool = True,
    read_only_rootfs: bool = True,
    extra_env: Mapping[str, str] | None = None,
    docker_bin: str = "docker",
    cidfile: str | Path | None = None,
    container_name: str | None = None,
    entrypoint: str | None = "",
) -> list[str]:
    """Build a hardened, non-root Docker invocation for isolated worker execution."""
    if isinstance(cmd, (str, bytes)) or not isinstance(cmd, Sequence) or not cmd:
        raise ValueError("command must be a nonempty argv sequence")
    if any(not isinstance(arg, str) or "\x00" in arg for arg in cmd):
        raise ValueError("command arguments must be strings without NUL")
    if not isinstance(image, str) or not _IMAGE_RE.fullmatch(image):
        raise ValueError("invalid container image reference")
    if not isinstance(docker_bin, str) or not docker_bin or "\x00" in docker_bin:
        raise ValueError("docker_bin must be a nonempty path or binary name")
    if isinstance(memory_bytes, bool) or not isinstance(memory_bytes, int) or memory_bytes <= 0:
        raise ValueError("memory_bytes must be a positive integer")
    if isinstance(file_bytes, bool) or not isinstance(file_bytes, int) or file_bytes <= 0:
        raise ValueError("file_bytes must be a positive integer")
    if isinstance(max_open_files, bool) or not isinstance(max_open_files, int) or max_open_files <= 0:
        raise ValueError("max_open_files must be a positive integer")
    if isinstance(pids_limit, bool) or not isinstance(pids_limit, int) or pids_limit < 8:
        raise ValueError("pids_limit must be an integer >= 8")
    if isinstance(cpus, bool) or not isinstance(cpus, (int, float)) or not math.isfinite(cpus) or cpus <= 0:
        raise ValueError("cpus must be a positive finite number")
    if entrypoint is not None and (not isinstance(entrypoint, str) or "\x00" in entrypoint):
        raise ValueError("entrypoint must be None or a string without NUL")
    cid_str: str | None = None
    if cidfile is not None:
        cid_str = str(cidfile)
        if not cid_str or "\x00" in cid_str:
            raise ValueError("cidfile must be a nonempty path without NUL")
    if container_name is None:
        resolved_name = f"tinyarch-lab-gym-{uuid.uuid4().hex[:16]}"
    else:
        if not isinstance(container_name, str) or not _CONTAINER_NAME_RE.fullmatch(container_name):
            raise ValueError("container_name must be a valid Docker container name")
        resolved_name = container_name

    host_workdir = _validate_mount_source(workdir, label="workdir")
    argv: list[str] = [
        docker_bin,
        "run",
        "--rm",
        "--init",
        "--name",
        resolved_name,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--ipc=none",
        f"--pids-limit={pids_limit}",
        f"--memory={memory_bytes}",
        f"--memory-swap={memory_bytes}",
        f"--cpus={float(cpus):g}",
        "--ulimit",
        f"fsize={file_bytes}",
        "--ulimit",
        f"nofile={max_open_files}",
        "--ulimit",
        "core=0",
        "--user",
        "65532:65532",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
    ]
    if network_disabled:
        argv.append("--network=none")
    if read_only_rootfs:
        argv.append("--read-only")
    if entrypoint is not None:
        argv.extend(["--entrypoint", entrypoint])
    if cid_str is not None:
        argv.extend(["--cidfile", cid_str])

    env: dict[str, str] = {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if extra_env is not None:
        for k, v in extra_env.items():
            if not isinstance(k, str) or not isinstance(v, str) or "\x00" in k or "\x00" in v or "=" in k:
                raise ValueError("invalid container environment override")
            env[k] = v
    for k, v in sorted(env.items()):
        argv.extend(["-e", f"{k}={v}"])

    seen_ro: set[str] = set()
    for ro in readonly_paths:
        src = _validate_mount_source(ro, label="readonly_path")
        if src in seen_ro:
            continue
        seen_ro.add(src)
        if Path(src).exists():
            argv.extend(["-v", f"{src}:{src}:ro"])

    argv.extend(["-v", f"{host_workdir}:/workspace:rw", "-w", "/workspace", image, *cmd])
    return argv


def validate_gpu_resources(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and summarize a GPU worker resource placement manifest."""
    if not isinstance(spec, Mapping):
        raise ValueError("GPU resource manifest must be a mapping")
    if spec.get("schema") != "tinyarch-lab-gym-gpu-resources-v1":
        raise ValueError("GPU resource manifest requires schema 'tinyarch-lab-gym-gpu-resources-v1'")
    devices = spec.get("devices")
    if not isinstance(devices, list) or not devices:
        raise ValueError("GPU resource manifest requires a nonempty devices list")
    exclusive = spec.get("exclusive_workers", True)
    if not isinstance(exclusive, bool):
        raise ValueError("exclusive_workers must be a boolean")

    seen_indices: set[int] = set()
    normalized: list[dict[str, Any]] = []
    total_vram = 0.0
    max_workers_sum = 0
    for item in devices:
        if not isinstance(item, Mapping):
            raise ValueError("Each device entry must be an object")
        idx = item.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError("Device index must be a nonnegative integer")
        if idx in seen_indices:
            raise ValueError(f"Duplicate GPU device index: {idx}")
        seen_indices.add(idx)

        vram = item.get("vram_gib")
        if isinstance(vram, bool) or not isinstance(vram, (int, float)) or not math.isfinite(vram) or vram <= 0:
            raise ValueError(f"Device {idx} requires positive finite vram_gib")
        max_w = item.get("max_workers", 1)
        if isinstance(max_w, bool) or not isinstance(max_w, int) or max_w < 1:
            raise ValueError(f"Device {idx} requires integer max_workers >= 1")
        if exclusive and max_w != 1:
            raise ValueError(f"Device {idx} has max_workers={max_w}, incompatible with exclusive_workers=True")
        mig = item.get("mig_profile")
        if mig is not None and (not isinstance(mig, str) or not mig.strip()):
            raise ValueError(f"Device {idx} mig_profile must be a nonempty string when set")

        entry = {
            "index": idx,
            "vram_gib": float(vram),
            "max_workers": max_w,
            "mig_profile": mig.strip() if isinstance(mig, str) else None,
        }
        normalized.append(entry)
        total_vram += float(vram)
        max_workers_sum += max_w

    normalized.sort(key=lambda d: d["index"])
    return {
        "schema": "tinyarch-lab-gym-gpu-resources-v1",
        "exclusive_workers": exclusive,
        "total_gpus": len(normalized),
        "total_vram_gib": round(total_vram, 2),
        "max_concurrent_workers": max_workers_sum,
        "devices": normalized,
    }


_VALID_TPU_TYPES = frozenset({"v4", "v5e", "v5p", "v6e"})


def validate_tpu_resources(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and summarize a Cloud TPU worker resource placement manifest."""
    if not isinstance(spec, Mapping):
        raise ValueError("TPU resource manifest must be a mapping")
    if spec.get("schema") != "tinyarch-lab-gym-tpu-resources-v1":
        raise ValueError("TPU resource manifest requires schema 'tinyarch-lab-gym-tpu-resources-v1'")
    tpu_type = spec.get("tpu_type")
    if not isinstance(tpu_type, str) or tpu_type.strip().lower() not in _VALID_TPU_TYPES:
        raise ValueError(f"tpu_type must be one of {sorted(_VALID_TPU_TYPES)}")
    raw_chips_per_host = spec.get("chips_per_host")
    raw_num_hosts = spec.get("num_hosts", 1)
    raw_data_parallel = spec.get("data_parallel", 1)
    raw_fsdp_parallel = spec.get("fsdp_parallel", raw_chips_per_host)
    for label, val in (
        ("chips_per_host", raw_chips_per_host),
        ("num_hosts", raw_num_hosts),
        ("data_parallel", raw_data_parallel),
        ("fsdp_parallel", raw_fsdp_parallel),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{label} must be a positive integer")
    assert isinstance(raw_chips_per_host, int)
    assert isinstance(raw_num_hosts, int)
    assert isinstance(raw_data_parallel, int)
    assert isinstance(raw_fsdp_parallel, int)
    chips_per_host = raw_chips_per_host
    num_hosts = raw_num_hosts
    data_parallel = raw_data_parallel
    fsdp_parallel = raw_fsdp_parallel
    total_chips = chips_per_host * num_hosts
    if data_parallel * fsdp_parallel != total_chips:
        raise ValueError("data_parallel * fsdp_parallel must equal chips_per_host * num_hosts")
    precision = spec.get("precision", "bf16")
    if precision not in ("bf16", "fp32"):
        raise ValueError("TPU precision must be 'bf16' or 'fp32'")
    exclusive = spec.get("exclusive_workers", True)
    if not isinstance(exclusive, bool):
        raise ValueError("exclusive_workers must be a boolean")
    xla_cache_dir = spec.get("xla_cache_dir")
    if xla_cache_dir is not None and (
        not isinstance(xla_cache_dir, str) or not xla_cache_dir.strip() or "\x00" in xla_cache_dir
    ):
        raise ValueError("xla_cache_dir must be a nonempty string without NUL")

    hosts_raw = spec.get("hosts")
    if not isinstance(hosts_raw, list) or len(hosts_raw) != num_hosts:
        raise ValueError("hosts list length must equal num_hosts")
    seen_ids: set[str] = set()
    normalized_hosts: list[dict[str, Any]] = []
    max_workers_sum = 0
    for item in hosts_raw:
        if not isinstance(item, Mapping):
            raise ValueError("Each TPU host entry must be an object")
        host_id = item.get("host_id")
        if not isinstance(host_id, str) or not host_id.strip() or "\x00" in host_id:
            raise ValueError("TPU host entry requires a nonempty host_id")
        host_id = host_id.strip()
        if host_id in seen_ids:
            raise ValueError(f"Duplicate TPU host_id: {host_id}")
        seen_ids.add(host_id)
        chips = item.get("chips", list(range(chips_per_host)))
        if (
            not isinstance(chips, list)
            or len(chips) != chips_per_host
            or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in chips)
            or len(set(chips)) != len(chips)
        ):
            raise ValueError(f"Host {host_id} chips must contain {chips_per_host} unique nonnegative integers")
        max_w = item.get("max_workers", 1)
        if isinstance(max_w, bool) or not isinstance(max_w, int) or max_w < 1:
            raise ValueError(f"Host {host_id} requires integer max_workers >= 1")
        if exclusive and max_w != 1:
            raise ValueError(f"Host {host_id} has max_workers={max_w}, incompatible with exclusive_workers=True")
        normalized_hosts.append({"host_id": host_id, "chips": list(chips), "max_workers": max_w})
        max_workers_sum += max_w

    return {
        "schema": "tinyarch-lab-gym-tpu-resources-v1",
        "tpu_type": tpu_type.strip().lower(),
        "chips_per_host": chips_per_host,
        "num_hosts": num_hosts,
        "total_chips": total_chips,
        "data_parallel": data_parallel,
        "fsdp_parallel": fsdp_parallel,
        "precision": precision,
        "exclusive_workers": exclusive,
        "xla_cache_dir": xla_cache_dir.strip() if isinstance(xla_cache_dir, str) else None,
        "max_concurrent_workers": max_workers_sum,
        "hosts": normalized_hosts,
    }
