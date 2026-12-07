"""End-to-end tests for the upgraded TinyArch Lab Agent Arena closed loop."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tinyarch_lab.gym import (
    CommandHookExecutor,
    GymClient,
    GymController,
    validate_tpu_resources,
)
from tinyarch_lab.gym.run_trial import run_trial
from tinyarch_lab.gym.verify_submission import verify_submission_file

SMALL = {"d_model": 64, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16, "n_layers": 4, "d_ff": 176}


def test_validate_tpu_resources_contract():
    manifest = json.loads(Path("tinyarch_lab/gym/examples/resources.tpu.json").read_text(encoding="utf-8"))
    summary = validate_tpu_resources(manifest)
    assert summary["tpu_type"] == "v5p"
    assert summary["total_chips"] == 4
    assert summary["data_parallel"] * summary["fsdp_parallel"] == 4

    with pytest.raises(ValueError, match="data_parallel"):
        validate_tpu_resources({**manifest, "data_parallel": 4, "fsdp_parallel": 2})

    with pytest.raises(ValueError, match="tpu_type"):
        validate_tpu_resources({**manifest, "tpu_type": "unknown"})


def test_arena_lifecycle_idempotency_async_cancel_and_finalize(tmp_path):
    cancel_gate = threading.Event()

    def slow_hook(job_id, req, workdir):
        cancel_gate.wait(timeout=5.0)
        return {"status": "cancelled"}

    c = GymController(
        db_path=str(tmp_path / "arena.sqlite"),
        total_flops=10**14,
        max_runs=16,
        secret_key="arena-test-key",
        auth_token="arena-tok",
        state_dir=tmp_path / "state",
        tpu_resources=json.loads(Path("tinyarch_lab/gym/examples/resources.tpu.json").read_text(encoding="utf-8")),
        executor_hooks={"local_shards": CommandHookExecutor(hook_fn=slow_hook)},
    )
    srv = c.start_http_server(host="127.0.0.1", port=0, auth_token="arena-tok", require_auth="all")
    try:
        endpoint = f"http://127.0.0.1:{srv.server_address[1]}"
        client = GymClient(endpoint, auth_token="arena-tok")

        space = client.describe_space()
        assert space["schema"] == "tinyarch-lab-arena-space-v1"
        assert "tpu_xla_host" in space["execution_profiles"]

        resources = client.get_resources()
        assert resources["tpu_resources"]["total_chips"] == 4

        instr = client.read_reference("instruction")
        assert "TinyArch Lab" in instr["content"]
        with pytest.raises(RuntimeError, match="400"):
            client.read_reference("../secret")

        budget_before = client.get_budget()["available_flops"]
        quote = client.quote_experiment(preset="dense_gqa", config=SMALL, profile="micro_synthetic", target_step=2)
        assert quote["fits_budget"] and quote["quoted_flops"] > 0
        assert client.get_budget()["available_flops"] == budget_before

        # Anchor 1 + idempotent replay + mismatch rejection
        j1 = client.run_experiment(
            idempotency_key="anchor-42",
            preset="dense_gqa",
            config=SMALL,
            target_step=2,
            seed=42,
            hypothesis="Anchor baseline seed 42",
        )
        assert j1["status"] == "completed"
        j1_replay = client.run_experiment(
            idempotency_key="anchor-42",
            preset="dense_gqa",
            config=SMALL,
            target_step=2,
            seed=42,
            hypothesis="Anchor baseline seed 42",
        )
        assert j1_replay["idempotent_replay"] is True
        assert j1_replay["job_id"] == j1["job_id"]

        with pytest.raises(RuntimeError, match="400"):
            client.run_experiment(
                idempotency_key="anchor-42",
                preset="dense_gqa",
                config=SMALL,
                target_step=3,
                seed=42,
            )

        # Anchor 2 + Candidate
        j2 = client.run_experiment(
            idempotency_key="anchor-43",
            preset="dense_gqa",
            config=SMALL,
            target_step=2,
            seed=43,
            hypothesis="Anchor baseline seed 43",
        )
        j3 = client.run_experiment(
            idempotency_key="cand-1",
            preset="attnres_canon_abcd",
            config=SMALL,
            target_step=2,
            seed=42,
            parent_job_id=j1["job_id"],
            hypothesis="AttnRes + Canon ABCD",
        )
        assert j2["status"] == "completed" and j3["status"] == "completed"
        assert client.get_result(j3["job_id"])["ready"] is True

        # Async + cancel path on CommandHookExecutor
        slow_cfg = {**SMALL, "seq_len": 256}
        j_slow = client.run_experiment(
            idempotency_key="slow-cancel-1",
            preset="dense_gqa",
            config=slow_cfg,
            profile="local_shards",
            target_step=10,
            async_mode=True,
        )
        cancelled = client.cancel_job(j_slow["job_id"])
        assert cancelled["status"] == "cancelled"
        cancel_gate.set()
        time.sleep(0.05)

        winner = min((j1, j2, j3), key=lambda x: float(x["metrics"]["dev_bpb"]))
        sub = client.finalize(
            winner_job_id=winner["job_id"],
            baseline_job_ids=[j1["job_id"], j2["job_id"]],
            human_involvement="L1",
            llms=["test-llm"],
            frameworks=["TinyArch Lab Gym"],
            novelty_summary="Test Arena closed-loop trajectory.",
        )
        fetched = client.get_submission(sub["submission_id"])
        assert fetched["winner_job_id"] == winner["job_id"]

        bundle_file = tmp_path / "bundle.json"
        bundle_file.write_text(json.dumps(fetched["bundle"], indent=2), encoding="utf-8")
        verified = verify_submission_file(bundle_file, secret_key="arena-test-key")
        assert verified["passed"] and verified["hmac_verified"] is True
        assert verified["trajectory"]["rounds"] == 4
    finally:
        cancel_gate.set()
        c.close()


def test_command_hook_executor_subprocess_and_run_trial_end_to_end(tmp_path):
    hook_script = tmp_path / "mock_hook.py"
    hook_script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "req = json.loads(Path(sys.argv[1]).read_text())\n"
        "Path(sys.argv[2]).write_text(json.dumps({'status': 'completed', 'steps_completed': req['target_step'], "
        "'charged_flops': req['quoted_flops'], 'metrics': {'dev_bpb': 1.234, 'val_loss': 0.85}}))\n",
        encoding="utf-8",
    )
    hook = CommandHookExecutor([sys.executable, str(hook_script), "{request}", "{result}"])
    out = hook.execute("job-hook-1", {"target_step": 5, "quoted_flops": 1000}, tmp_path / "hook_work")
    assert out["status"] == "completed" and out["metrics"]["dev_bpb"] == 1.234

    dry = run_trial(
        config_path="tinyarch_lab/gym/examples/openai_compatible.toml",
        dry_run=True,
        resources_path="tinyarch_lab/gym/examples/resources.tpu.json",
    )
    assert dry["dry_run"] is True and dry["tpu_resources"]["total_chips"] == 4

    trial_res = run_trial(
        config_path="tinyarch_lab/gym/examples/openai_compatible.toml",
        output_dir=tmp_path / "trial_out",
        agent_cmd=[sys.executable, "tinyarch_lab/gym/examples/run_reference_agent.py"],
    )
    assert trial_res["status"] == "verified"
    assert Path(trial_res["bundle_path"]).is_file()
    assert Path(trial_res["trajectory_path"]).is_file()

    proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "gym-verify-submission", trial_res["trajectory_path"]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert json.loads(proc.stdout)["passed"] is True
