"""End-to-end Agent Arena trial launcher (TOML config -> Gym HTTP/MCP server -> agent -> verified output)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import secrets
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .isolation import validate_gpu_resources, validate_tpu_resources
from .profiles import CommandHookExecutor, SubprocessTrainExecutor, get_execution_profile
from .server import GymController
from .verify_submission import verify_submission_file


def _load_toml(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    for mod_name in ("tomllib", "tomli"):
        try:
            mod = importlib.import_module(mod_name)
            return dict(mod.loads(raw.decode("utf-8")))
        except ImportError:
            continue
    raise ImportError("Reading TOML session configs requires Python >=3.11 (tomllib) or 'tomli'")


def _resolve_auth_token(agent_cfg: Mapping[str, Any]) -> str:
    env_var = agent_cfg.get("token_env")
    if isinstance(env_var, str) and env_var and os.environ.get(env_var):
        return str(os.environ[env_var])
    return secrets.token_urlsafe(32)


def run_trial(
    *,
    config_path: str | Path,
    dry_run: bool = False,
    profile_override: str | None = None,
    resources_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    agent_cmd: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Launch a Gym HTTP server from a TOML session config, run the configured agent, and verify outputs."""
    cfg_file = Path(config_path).resolve()
    cfg = _load_toml(cfg_file)
    proto_cfg = dict(cfg.get("protocol") or {})
    budget_cfg = dict(cfg.get("budget") or {})
    iso_cfg = dict(cfg.get("isolation") or {})
    agent_cfg = dict(cfg.get("agent") or {})

    profile_name = profile_override or str(proto_cfg.get("execution_profile") or "micro_synthetic")
    profile = get_execution_profile(profile_name)

    gpu_res = None
    tpu_res = None
    if resources_path is not None:
        res_doc = json.loads(Path(resources_path).read_text(encoding="utf-8"))
        schema = res_doc.get("schema")
        if schema == "tinyarch-lab-gym-gpu-resources-v1":
            gpu_res = validate_gpu_resources(res_doc)
        elif schema == "tinyarch-lab-gym-tpu-resources-v1":
            tpu_res = validate_tpu_resources(res_doc)
        else:
            raise ValueError(f"Unsupported resource manifest schema: {schema!r}")

    total_flops = int(budget_cfg.get("total_flops", 10**12))
    max_runs = int(budget_cfg.get("max_runs", 64))
    out_root = Path(output_dir).resolve() if output_dir is not None else cfg_file.parent / ".arena_trial_out"
    cmd_spec = agent_cmd if agent_cmd is not None else agent_cfg.get("command")
    argv = shlex.split(cmd_spec) if isinstance(cmd_spec, str) else list(cmd_spec or [])

    if dry_run:
        return {
            "dry_run": True,
            "config_path": str(cfg_file),
            "profile": profile.to_dict(),
            "budget": {"total_flops": total_flops, "max_runs": max_runs},
            "isolation_requested": iso_cfg.get("mode", "auto"),
            "gpu_resources": gpu_res,
            "tpu_resources": tpu_res,
            "agent_command": argv,
            "output_dir": str(out_root),
        }

    out_root.mkdir(parents=True, exist_ok=True)
    db_path = out_root / "arena_ledger.sqlite"
    auth_token = _resolve_auth_token(agent_cfg)
    secret_key = secrets.token_hex(32)

    executor_hooks: dict[str, Any] = {}
    hook_cmd = proto_cfg.get("hook_command")
    if hook_cmd:
        executor_hooks[profile_name] = CommandHookExecutor(hook_cmd)
    elif profile.backend in ("local_shards", "gpu_host", "tpu_xla_host"):
        trainer_backend = (
            "tpu_xla" if profile.backend == "tpu_xla_host" else ("ddp" if profile.backend == "gpu_host" else "cpu")
        )
        executor_hooks[profile_name] = SubprocessTrainExecutor(
            data_dir=data_dir,
            trainer_backend=trainer_backend,
            tpu_chip_type=(tpu_res or {}).get("tpu_type") if tpu_res else None,
            xla_cache_dir=(tpu_res or {}).get("xla_cache_dir") if tpu_res else None,
            tpu_fsdp=int((tpu_res or {}).get("fsdp_parallel", 0)) if tpu_res else 0,
        )

    from tinyarch_lab.protocol.spec import PROTOCOLS

    proto_name = str(proto_cfg.get("name") or "local-micro-v1")
    protocol = PROTOCOLS[proto_name] if proto_name in PROTOCOLS else PROTOCOLS["local-micro-v1"]
    controller = GymController(
        db_path=str(db_path),
        total_flops=total_flops,
        max_runs=max_runs,
        secret_key=secret_key,
        protocol=protocol,
        auth_token=auth_token,
        default_profile=profile_name,
        gpu_resources=gpu_res,
        tpu_resources=tpu_res,
        executor_hooks=executor_hooks,
        state_dir=out_root / "state",
    )
    server = controller.start_http_server(host="127.0.0.1", port=0, auth_token=auth_token, require_auth="all")
    port = int(server.server_address[1])
    endpoint = f"http://127.0.0.1:{port}"

    cred_dir = tempfile.TemporaryDirectory(prefix="tinyarch_auth_")
    cred_path = Path(cred_dir.name) / "credential.json"
    try:
        cred_payload = {
            "endpoint": endpoint,
            "token": auth_token,
            "profile": profile_name,
            "task_instruction": str(
                Path(__file__).resolve().parent / "tasks" / "architecture-research" / "instruction.md"
            ),
        }
        cred_path.write_text(json.dumps(cred_payload, indent=2), encoding="utf-8")
        os.chmod(cred_path, 0o600)

        env = dict(os.environ)
        env.update(
            {
                "TINYARCH_GYM_ENDPOINT": endpoint,
                "TINYARCH_GYM_TOKEN": auth_token,
                "TINYARCH_GYM_CREDENTIAL_FILE": str(cred_path),
                "TINYARCH_GYM_PROFILE": profile_name,
            }
        )
        if not argv:
            argv = [
                sys.executable,
                str(Path(__file__).resolve().parent / "examples" / "run_reference_agent.py"),
            ]
        else:
            formatted: list[str] = []
            repo_root = str(Path(__file__).resolve().parents[2])
            for token in argv:
                formatted.append(
                    token.format(
                        python=sys.executable,
                        repo_root=repo_root,
                        endpoint=endpoint,
                        credential=str(cred_path),
                        profile=profile_name,
                    )
                )
            argv = formatted

        timeout_s = float(budget_cfg.get("max_wall_minutes", 45)) * 60.0
        proc = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Agent command failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")

        submission = controller.call("get_submission", {})
        bundle_path = out_root / "submission_bundle.json"
        trajectory_path = out_root / "trajectory.json"
        card_path = out_root / "arena_card.json"
        bundle_path.write_text(json.dumps(submission["bundle"], indent=2, sort_keys=True), encoding="utf-8")
        trajectory_path.write_text(json.dumps(submission["trajectory"], indent=2, sort_keys=True), encoding="utf-8")
        card_path.write_text(json.dumps(submission["card"], indent=2, sort_keys=True), encoding="utf-8")
        verification = verify_submission_file(bundle_path, secret_key=secret_key)
        return {
            "status": "verified",
            "submission_id": submission["submission_id"],
            "winner_job_id": submission["winner_job_id"],
            "bundle_path": str(bundle_path),
            "trajectory_path": str(trajectory_path),
            "card_path": str(card_path),
            "verification": verification,
            "agent_stdout": proc.stdout.strip()[-1000:],
        }
    finally:
        cred_dir.cleanup()
        controller.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch a TinyArch Lab Agent Arena trial.")
    parser.add_argument("--config", type=Path, required=True, help="TOML session config path")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved trial configuration without running")
    parser.add_argument("--profile", type=str, default=None, help="Override execution profile")
    parser.add_argument("--resources", type=Path, default=None, help="Optional GPU/TPU resource JSON path")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional tokenized dataset directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for trial ledger and artifacts")
    parser.add_argument("--agent-cmd", type=str, default=None, help="Override agent shell command")
    args = parser.parse_args(argv)
    result = run_trial(
        config_path=args.config,
        dry_run=args.dry_run,
        profile_override=args.profile,
        resources_path=args.resources,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        agent_cmd=args.agent_cmd,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
