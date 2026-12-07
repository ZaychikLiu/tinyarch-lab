"""Tests for Gym production isolation, exact speedups, Megatron bridge, scaling launchers, and CORE-22 parity."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from tinyarch_lab.backends.speedups import (
    AsyncBatchPrefetcher,
    parse_speedup_mode,
    verify_speedups_parity,
)
from tinyarch_lab.cli import main as cli_main
from tinyarch_lab.data.core_eval import CORE_22_TASKS
from tinyarch_lab.gym.isolation import (
    build_docker_command,
    probe_isolation_capabilities,
    validate_gpu_resources,
)
from tinyarch_lab.gym.sandbox import ExecutionSandbox
from tinyarch_lab.models.registry import get_preset
from tinyarch_lab.scaling.megatron_bridge import (
    export_megatron_recipe,
    validate_megatron_compatibility,
)
from tinyarch_lab.train import main as train_main

ROOT = Path(__file__).resolve().parents[2]


def test_gym_isolation_probe_docker_cmd_and_gpu_resources(tmp_path):
    caps = probe_isolation_capabilities()
    assert caps["schema"] == "tinyarch-lab-gym-isolation-v1"
    assert isinstance(caps["bwrap_available"], bool)
    assert isinstance(caps["docker_available"], bool)
    assert isinstance(caps["landlock_supported"], bool)
    assert caps["recommended_mode"] in {"docker", "bwrap", "subprocess_rlimit"}

    cmd = build_docker_command(
        ["python3", "-m", "tinyarch_lab", "doctor"],
        image="tinyarch-lab-gym-worker:local",
        workdir=tmp_path,
        readonly_paths=[],
        docker_bin="docker",
    )
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "65532:65532" in cmd
    assert f"{tmp_path.resolve()}:/workspace:rw" in cmd

    with pytest.raises(ValueError, match="host root"):
        build_docker_command(["python3"], image="tinyarch-lab-gym-worker:local", workdir="/")
    with pytest.raises(ValueError, match="NUL"):
        build_docker_command(["python3\x00bad"], image="tinyarch-lab-gym-worker:local", workdir=tmp_path)

    res_manifest = json.loads((ROOT / "tinyarch_lab/gym/examples/resources.gpu.json").read_text(encoding="utf-8"))
    summary = validate_gpu_resources(res_manifest)
    assert summary["total_gpus"] == 8
    assert summary["total_vram_gib"] == 640.0
    assert summary["max_concurrent_workers"] == 8

    with pytest.raises(ValueError, match="Duplicate"):
        validate_gpu_resources(
            {
                "schema": "tinyarch-lab-gym-gpu-resources-v1",
                "exclusive_workers": True,
                "devices": [
                    {"index": 0, "vram_gib": 80, "max_workers": 1},
                    {"index": 0, "vram_gib": 80, "max_workers": 1},
                ],
            }
        )


def test_execution_sandbox_docker_spec_and_fail_closed(monkeypatch, tmp_path):
    sandbox = ExecutionSandbox(mode="docker", docker_image="tinyarch-lab-gym-worker:local")
    spec = sandbox.build_spec(["python3", "-V"], workdir=str(tmp_path), allow_missing_binary=True)
    assert spec["mode"] == "docker"
    assert "--network=none" in spec["command"]

    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="sandbox_unavailable"):
        sandbox.build_spec(["python3", "-V"], workdir=str(tmp_path))
    outcome = sandbox.run_bounded(["python3", "-V"], workdir=str(tmp_path))
    assert outcome["ok"] is False
    assert outcome["error"] == "sandbox_unavailable"


def test_dockerfile_and_agent_session_templates_hygiene():
    dockerfile = (ROOT / "tinyarch_lab/gym/Dockerfile").read_text(encoding="utf-8")
    assert "USER 65532:65532" in dockerfile
    assert "/" + "home/" not in dockerfile
    assert "/" + "Users/" not in dockerfile

    session_toml = (ROOT / "tinyarch_lab/gym/examples/agent_session.toml").read_text(encoding="utf-8")
    assert "tinyarch-lab-gym-agent-session-v1" in session_toml
    assert "compare_against_noise_floor" in session_toml


def test_speedups_policy_prefetcher_and_exact_parity(tmp_path):
    assert parse_speedup_mode("exact", formal=True)["prefetch_data"] is True
    with pytest.raises(ValueError, match="Formal runs"):
        parse_speedup_mode("fast", formal=True)

    class _CountingStream:
        def __init__(self):
            self.idx = 0

        def batch(self):
            import torch

            self.idx += 1
            x = torch.full((2, 8), self.idx, dtype=torch.long)
            y = torch.full((2, 8), self.idx + 1, dtype=torch.long)
            return x, y

        def state_dict(self):
            return {"idx": self.idx}

        def load_state_dict(self, state):
            self.idx = state["idx"]

    s1, s2 = _CountingStream(), _CountingStream()
    pf = AsyncBatchPrefetcher(s2, depth=2, pin_memory=False)
    for _ in range(3):
        b1 = [s1.batch(), s1.batch()]
        b2 = pf.prefetch_step(2)
        assert [t[0].tolist() for t in b1] == [t[0].tolist() for t in b2]
        assert pf.state_dict() == s1.state_dict()

    for preset in ("dense_gqa", "kda"):
        rep = verify_speedups_parity(preset, mode="exact", steps=2, seed=42)
        assert rep["passed"] is True
        assert rep["finite"] is True
        assert rep["max_loss_diff"] <= 1e-5
        assert rep["max_param_diff"] <= 1e-5

    out_dir = tmp_path / "run_exact"
    rc = train_main(
        [
            "--preset",
            "dense_gqa",
            "--backend",
            "cpu",
            "--mode",
            "formal",
            "--speedups",
            "exact",
            "--width",
            "32",
            "--seq-len",
            "16",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--eval-every",
            "2",
            "--save-every",
            "2",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    provenance = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["protocol"]["speedups"] == "exact"
    assert provenance["speedups"]["mode"] == "exact"

    assert cli_main(["check-speedups", "--preset", "dense_gqa", "--mode", "exact", "--steps", "2"]) == 0


@pytest.mark.parametrize(
    "preset,tp,pp,ep,cp,expected_mode",
    [
        ("dense_gqa", 2, 1, 1, 1, "native_core"),
        ("mla", 2, 1, 1, 1, "native_core"),
        ("t3_moe_relu2", 1, 1, 8, 1, "native_core"),
        ("t3_hybrid_kda_dsa_moe", 1, 1, 8, 1, "requires_custom_layer_spec"),
        ("t3_looped_moe", 1, 1, 8, 1, "requires_custom_layer_spec"),
    ],
)
def test_megatron_bridge_recipes_and_cli(preset, tp, pp, ep, cp, expected_mode):
    cfg = get_preset(preset)
    compat = validate_megatron_compatibility(cfg)
    assert compat["mode"] == expected_mode
    recipe = export_megatron_recipe(cfg, tp=tp, pp=pp, ep=ep, cp=cp)
    assert recipe["schema"] == "tinyarch-lab-megatron-recipe-v1"
    assert recipe["config_fingerprint"] == cfg.fingerprint
    assert recipe["transformer_config"]["tensor_model_parallel_size"] == tp
    assert recipe["cli_args"]
    if expected_mode == "requires_custom_layer_spec":
        assert compat["custom_hooks"]

    assert (
        cli_main(
            ["megatron-export", "--preset", preset, "--tp", str(tp), "--pp", str(pp), "--ep", str(ep), "--cp", str(cp)]
        )
        == 0
    )


def test_megatron_bridge_divisibility_validation():
    cfg = get_preset("dense_gqa")
    with pytest.raises(ValueError, match="divisible by tp"):
        export_megatron_recipe(cfg, tp=7)
    with pytest.raises(ValueError, match="non-MoE"):
        export_megatron_recipe(cfg, ep=2)


def test_scaling_shell_scripts_syntax_and_core22_ts_parity():
    scripts = sorted((ROOT / "launch/scaling").glob("*.sh"))
    assert [p.name for p in scripts] == ["benchmark.sh", "node.sh", "s3_sync.sh"]
    for script in scripts:
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert proc.returncode == 0, f"{script.name}: {proc.stderr}"

    ts_text = (ROOT / "website/src/lib/coreTasks.ts").read_text(encoding="utf-8")
    ts_ids = re.findall(r"id:\s*'([a-z0-9_]+)'", ts_text)
    py_ids = [item["id"] for item in CORE_22_TASKS]
    assert len(ts_ids) == 22
    assert ts_ids == py_ids
