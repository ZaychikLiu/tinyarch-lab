"""Bounded gym execution, receipts, external metadata, and isolation contracts."""

import json
import math
import sys
from dataclasses import replace

import pytest

from tinyarch_lab.gym import ExecutionSandbox, GymController
from tinyarch_lab.protocol.spec import PROTOCOLS

SMALL = dict(d_model=32, n_heads=2, n_kv_heads=1, head_dim=16, n_layers=1, d_ff=88)


def plugin_files():
    return {
        "plugin/gym_fixture/method.json": json.dumps(
            {"name": "gym_fixture", "family": "baseline", "description": "Synthetic fixture", "options": {}}
        ),
        "plugin/gym_fixture/__init__.py": "config_overrides = {}\n",
    }


@pytest.mark.parametrize("optimizer", ["adamw", "muon_hybrid", "cautious_adamw", "soap_hybrid"])
def test_registered_optimizer_calibration(optimizer):
    c = GymController(protocol=replace(PROTOCOLS["local-micro-v1"], optimizer=optimizer))
    try:
        audit = c.call("audit_candidate", {"config": SMALL})
        assert audit["audit"]["config_fingerprint"] == audit["config_fingerprint"]
        calibrated = c.call("calibrate_candidate", {"config": SMALL})
        assert calibrated["calibration"]["matched"]
        assert calibrated["calibration"]["rel_error"] <= 0.01
    finally:
        c.close()


def test_external_metadata_is_manifest_only(tmp_path, monkeypatch):
    directory = tmp_path / "gym_fixture"
    directory.mkdir()
    files = plugin_files()
    (directory / "method.json").write_text(files["plugin/gym_fixture/method.json"])
    (directory / "__init__.py").write_text("raise RuntimeError('must not import metadata')\n")
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(tmp_path))
    c = GymController()
    try:
        methods = c.call("list_methods")["methods"]
        assert next(m for m in methods if m["name"] == "gym_fixture")["family"] == "baseline"
        assert all("path" not in m for m in methods)
    finally:
        c.close()


@pytest.mark.parametrize("uploaded", [False, True])
def test_multistep_signed_receipt_exact_settlement(uploaded, monkeypatch):
    monkeypatch.delenv("TINYARCH_LAB_ALLOW_UNISOLATED", raising=False)
    args = {"config": SMALL, "steps": 3}
    if uploaded:
        args.update(files=plugin_files(), preset="gym_fixture")
        fail_closed = GymController(
            total_flops=10**14,
            secret_key="test-receipt-key",
            sandbox=ExecutionSandbox("subprocess_rlimit"),
            allow_unisolated=False,
        )
        try:
            with pytest.raises(RuntimeError, match="isolated_sandbox_required"):
                fail_closed.call("submit_candidate_run", dict(args))
            assert fail_closed.call("get_budget")["used_runs"] == 0
        finally:
            fail_closed.close()

    c = GymController(total_flops=10**14, secret_key="test-receipt-key", allow_unisolated=uploaded)
    before_modules = set(sys.modules)
    try:
        result = c.call("submit_candidate_run", dict(args))
        assert result["status"] == "completed", result
        evidence = result["evidence"]
        assert c.call("verify_evidence", {"signed_bundle": evidence})["valid"]
        payload = evidence["payload"]
        metrics = payload["metrics"]
        assert metrics["steps"] == len(metrics["train_losses"]) == 3
        assert math.isfinite(metrics["dev_bpb"]) and metrics["dev_bpb"] > 0
        assert all(metrics["gates"].values())
        from tinyarch_lab.gym.worker import GATES, validation_forward_count

        cost = payload["audit"]["cost_audit"]
        val_fwds = validation_forward_count(list(GATES))
        expected = (
            3 * (cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"])
            + val_fwds * cost["forward_flops"]
        )
        assert payload["charged_flops"] == expected == c.call("get_budget")["spent_flops"]
        assert c.call("get_budget")["reserved_flops"] == 0
        assert not any("gym_fixture" in n for n in set(sys.modules) - before_modules)
        evidence["payload"]["metrics"]["dev_bpb"] += 1
        assert not c.call("verify_evidence", {"signed_bundle": evidence})["valid"]
    finally:
        c.close()


@pytest.mark.parametrize(
    "arguments", [{"steps": 0}, {"steps": 9}, {"steps": True}, {"steps": 1.5}, {"validate_gates": ["unknown"]}]
)
def test_invalid_run_bounds(arguments):
    c = GymController()
    try:
        with pytest.raises(ValueError):
            c.call("submit_candidate_run", arguments)
        assert c.call("get_budget")["used_runs"] == 0
    finally:
        c.close()


def test_ast_rejected_before_execution():
    c = GymController()
    files = plugin_files()
    files["plugin/gym_fixture/__init__.py"] = "import subprocess\n"
    try:
        with pytest.raises(ValueError):
            c.call("submit_candidate_run", {"files": files})
        assert c.call("get_budget")["used_runs"] == 0
    finally:
        c.close()


def test_sandbox_success_failure_timeout_and_environment():
    sandbox = ExecutionSandbox("subprocess_rlimit")
    assert sandbox.run_bounded([sys.executable, "-c", "pass"])["ok"]
    assert not sandbox.run_bounded([sys.executable, "-c", "raise SystemExit(3)"])["ok"]
    assert sandbox.run_bounded([sys.executable, "-c", "import time;time.sleep(5)"], 0.1)["status"] == "timeout"
    env = sandbox.build_spec([sys.executable, "-c", "pass"])["env"]
    assert env["OMP_NUM_THREADS"] == "1"
    assert "TINYARCH_LAB_METHOD_PATHS" not in env


def test_bwrap_mounts_no_host_root(tmp_path, monkeypatch):
    import tinyarch_lab.gym.sandbox as module

    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/bwrap")
    command = ExecutionSandbox("bwrap").build_spec([sys.executable, "-c", "pass"], workdir=str(tmp_path))["command"]
    assert not any(command[i : i + 3] == ["--ro-bind", "/", "/"] for i in range(len(command)))
    assert "--unshare-all" in command
    assert ["--size", "268435456", "--tmpfs", "/tmp"] == command[command.index("--size") : command.index("--size") + 4]
    assert ["--bind", str(tmp_path), str(tmp_path)] == command[command.index("--bind") : command.index("--bind") + 3]


def test_bwrap_does_not_bind_home_when_python_under_home(tmp_path, monkeypatch):
    import tinyarch_lab.gym.isolation as iso
    import tinyarch_lab.gym.sandbox as sandbox_mod

    fake_home = tmp_path / "fakehome"
    fake_bin = fake_home / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python3"
    fake_py.write_text("#!/bin/sh\n")

    monkeypatch.setattr(iso.sys, "platform", "linux")
    monkeypatch.setattr(iso.sys, "executable", str(fake_py))
    monkeypatch.setattr(iso.sys, "prefix", str(fake_home))
    monkeypatch.setattr(iso.sys, "base_prefix", str(fake_home))
    monkeypatch.setattr(iso.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(sandbox_mod.sys, "platform", "linux")
    monkeypatch.setattr(sandbox_mod.sys, "executable", str(fake_py))
    monkeypatch.setattr(sandbox_mod.shutil, "which", lambda _: "/usr/bin/bwrap")

    workdir = tmp_path / "work"
    workdir.mkdir()
    command = ExecutionSandbox("bwrap").build_spec([str(fake_py), "-c", "pass"], workdir=str(workdir))["command"]
    ro_binds = [command[i + 1] for i in range(len(command) - 1) if command[i] == "--ro-bind"]
    assert str(fake_home) not in ro_binds
    assert str(fake_home.resolve()) not in ro_binds
    assert str(fake_bin) in ro_binds


@pytest.mark.parametrize(
    "bad_source",
    [
        "import torch\ntorch.builtins.open('secret')\n",
        "import torch\ntorch.os.symlink('a', 'b')\n",
        "import torch\ntorch.importlib.import_module('os')\n",
        "import collections\ncollections._sys.exit(1)\n",
        "import tinyarch_lab\ntinyarch_lab.inspect.stack()\n",
        "import torch\ntorch.subprocess.run(['id'])\n",
        "import torch\ntorch.shutil.rmtree('/')\n",
        "import torch\ntorch.pathlib.Path('/')\n",
        "import torch\ntorch.io.open('x')\n",
        "import torch\ntorch.socket.socket()\n",
        "import torch\ntorch.http.client\n",
        "import torch\ntorch.urllib.request\n",
        "import torch\ntorch.json.loads('{}')\n",
        "import torch\ntorch.pickle.loads(b'')\n",
        "import torch\ntorch.marshal.loads(b'')\n",
        "import torch\ntorch.signal.alarm(1)\n",
        "import torch\ntorch.ctypes.CDLL(None)\n",
        "import torch\ntorch.exit(0)\n",
        "import torch\ntorch._exit(0)\n",
        "import torch\ntorch.eval('1')\n",
    ],
)
def test_ast_blocks_dangerous_module_and_builtin_attributes(bad_source):
    from tinyarch_lab.gym.packaging import package_candidate

    with pytest.raises(ValueError, match="forbidden"):
        package_candidate(
            {
                "plugin/bad/method.json": json.dumps({"name": "bad", "family": "others"}),
                "plugin/bad/__init__.py": bad_source,
            }
        )


def test_verify_evidence_strict_schema_and_completed():
    from tinyarch_lab.gym.packaging import sign_evidence, verify_evidence

    good_payload = {
        "schema": "tinyarch-lab-gym-evidence-v1",
        "status": "completed",
        "metrics": {
            "gates": {
                "construction": True,
                "numerical": True,
                "causal": True,
                "checkpoint": True,
                "cost_coverage": True,
            }
        },
    }
    signed = sign_evidence(good_payload, "k1")
    assert verify_evidence(signed, "k1")
    assert verify_evidence(signed, "k1", expected_schema="tinyarch-lab-gym-evidence-v1", require_completed=True)
    assert not verify_evidence(signed, "k1", expected_schema="other-schema")

    partial_payload = {
        "schema": "tinyarch-lab-gym-evidence-v1",
        "status": "completed",
        "metrics": {"gates": {"causal": True, "checkpoint": True}},
    }
    signed_partial = sign_evidence(partial_payload, "k1")
    assert verify_evidence(signed_partial, "k1", expected_schema="tinyarch-lab-gym-evidence-v1")
    assert not verify_evidence(
        signed_partial, "k1", expected_schema="tinyarch-lab-gym-evidence-v1", require_completed=True
    )

    failed_payload = {
        "schema": "tinyarch-lab-gym-evidence-v1",
        "status": "failed",
        "metrics": {"gates": {"causal": False}},
    }
    signed_failed = sign_evidence(failed_payload, "k1")
    assert verify_evidence(signed_failed, "k1", expected_schema="tinyarch-lab-gym-evidence-v1")
    assert not verify_evidence(signed_failed, "k1", require_completed=True)

    c = GymController(secret_key="k1")
    try:
        wrong_schema = sign_evidence({"schema": "other", "x": 1}, "k1")
        assert not c.call("verify_evidence", {"signed_bundle": wrong_schema})["valid"]
    finally:
        c.close()


def test_allow_unisolated_false_not_overridden_by_env(monkeypatch):
    monkeypatch.setenv("TINYARCH_LAB_ALLOW_UNISOLATED", "1")
    c_explicit_false = GymController(sandbox=ExecutionSandbox("subprocess_rlimit"), allow_unisolated=False)
    try:
        assert c_explicit_false.allow_unisolated is False
        with pytest.raises(RuntimeError, match="isolated_sandbox_required"):
            c_explicit_false.call(
                "submit_candidate_run", {"config": SMALL, "files": plugin_files(), "preset": "gym_fixture"}
            )
    finally:
        c_explicit_false.close()

    c_default = GymController(sandbox=ExecutionSandbox("subprocess_rlimit"))
    try:
        assert c_default.allow_unisolated is True
    finally:
        c_default.close()


def test_docker_hardening_flags_and_controller_script(tmp_path, monkeypatch):
    from tinyarch_lab.gym.isolation import build_docker_command

    cmd = build_docker_command(
        ["python3", "-c", "pass"],
        image="tinyarch-lab-gym-worker:local",
        workdir=tmp_path,
        memory_bytes=536_870_912,
        file_bytes=8_388_608,
        max_open_files=48,
    )
    assert "--memory=536870912" in cmd
    assert "--memory-swap=536870912" in cmd
    assert "--ipc=none" in cmd
    assert "--ulimit" in cmd and "fsize=8388608" in cmd
    assert "nofile=48" in cmd and "core=0" in cmd
    name_idx = cmd.index("--name")
    assert cmd[name_idx + 1].startswith("tinyarch-lab-gym-")

    seen_cmds = []

    class FakeDockerSandbox(ExecutionSandbox):
        def run_bounded(self, fn_or_cmd, timeout_s=30, *, workdir=None, environment=None, readonly_paths=()):
            seen_cmds.append((fn_or_cmd, workdir, readonly_paths))
            return {"ok": False, "status": "failed", "returncode": 1}

    sb = FakeDockerSandbox("docker")
    c = GymController(sandbox=sb, allow_unisolated=False)
    try:
        res = c.call("submit_candidate_run", {"config": SMALL, "steps": 1})
        assert res["status"] == "rejected"
        assert seen_cmds
        docker_script = seen_cmds[0][0][3]
        assert docker_script.startswith("import sys;")
    finally:
        c.close()


def test_docker_timeout_cleans_up_container_by_name(tmp_path, monkeypatch):
    import subprocess as sp

    import tinyarch_lab.gym.sandbox as sb_mod

    monkeypatch.setattr(sb_mod.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)

    class TimeoutProc:
        pid = 999998

        def wait(self, timeout=None):
            if timeout == 0.05:
                raise sp.TimeoutExpired("docker", timeout)
            return 0

        def poll(self):
            return 0

    rm_calls = []
    monkeypatch.setattr(sb_mod.subprocess, "Popen", lambda *a, **kw: TimeoutProc())
    monkeypatch.setattr(sb_mod.subprocess, "run", lambda argv, **kw: rm_calls.append(argv))
    monkeypatch.setattr(sb_mod.os, "killpg", lambda pid, sig: None)

    res = ExecutionSandbox("docker").run_bounded(["python3", "-c", "pass"], timeout_s=0.05, workdir=str(tmp_path))
    assert res["status"] == "timeout"
    assert rm_calls and rm_calls[0][:3] == ["/usr/bin/docker", "rm", "-f"]
    assert any(arg.startswith("tinyarch-lab-gym-") for arg in rm_calls[0][3:])


def test_controller_separates_stages_withholds_eval_y_and_rejects_noncausal_plugin():
    import torch

    # Non-causal plugin: matches anchor FLOPs via StandardAttentionMixer but leaks future tokens;
    # worker cannot self-certify causal=True because controller scores eval_outputs.pt.
    bad_causal = {
        "plugin/bad_causal/method.json": json.dumps(
            {"name": "bad_causal", "family": "others", "description": "noncausal", "options": {}}
        ),
        "plugin/bad_causal/__init__.py": (
            "from torch import nn\n"
            "from tinyarch_lab.models.mixers.attention import StandardAttentionMixer\n"
            "class BadMixer(nn.Module):\n"
            "    def __init__(self, c, i):\n"
            "        super().__init__()\n"
            "        self.inner = StandardAttentionMixer(c, i, 'gqa', c.pe)\n"
            "    def forward(self, x):\n"
            "        out, loss, extras = self.inner(x)\n"
            "        return out + out.flip(1) * 0.5, loss, extras\n"
            "def mixer(c, i):\n"
            "    return BadMixer(c, i)\n"
        ),
    }
    c = GymController(total_flops=10**14, secret_key="anti-cheat-key", allow_unisolated=True)
    try:
        res = c.call("submit_candidate_run", {"config": SMALL, "steps": 1, "files": bad_causal, "preset": "bad_causal"})
        assert res["status"] == "failed"
        assert res["evidence"]["payload"]["check_status"] == "gate_failed"
        assert res["evidence"]["payload"]["metrics"] is None
    finally:
        c.close()

    # Check Stage-1, Stage-2, and independent stateless Stage-3 eval invocations use
    # separate dirs; Stage-2 receives NO eval inputs, and each eval invocation sees
    # ONLY a single eval_x.pt tensor and model_state.pt in a 0o555 dir.
    seen_eval_types = []
    seen_ro_modes = []
    seen_stage_dirs = {"eval": []}
    train_saw_eval_inputs = []
    orig_run = ExecutionSandbox.run_bounded

    def spy_run(self, fn_or_cmd, timeout_s=30, *, workdir=None, environment=None, readonly_paths=()):
        if isinstance(fn_or_cmd, list) and len(fn_or_cmd) >= 7 and fn_or_cmd[4] in ("prepare", "train", "eval"):
            from pathlib import Path

            stage_name = fn_or_cmd[4]
            in_dir = Path(fn_or_cmd[5])
            if stage_name == "eval":
                seen_stage_dirs["eval"].append((str(in_dir), str(workdir)))
                seen_ro_modes.append(in_dir.stat().st_mode & 0o777)
                assert not (in_dir / "eval_inputs.pt").exists()
                data = torch.load(in_dir / "eval_x.pt", map_location="cpu", weights_only=True)
                seen_eval_types.append((type(data), tuple(data.shape)))
            else:
                seen_stage_dirs[stage_name] = (str(in_dir), str(workdir))
                if stage_name == "train":
                    seen_ro_modes.append(in_dir.stat().st_mode & 0o777)
                    train_saw_eval_inputs.append(
                        (in_dir / "eval_inputs.pt").exists() or (in_dir / "eval_x.pt").exists()
                    )
        return orig_run(
            self, fn_or_cmd, timeout_s, workdir=workdir, environment=environment, readonly_paths=readonly_paths
        )

    c2 = GymController(total_flops=10**14, secret_key="anti-cheat-key", allow_unisolated=True)
    c2.sandbox.run_bounded = spy_run.__get__(c2.sandbox, ExecutionSandbox)
    try:
        res2 = c2.call("submit_candidate_run", {"config": SMALL, "steps": 1})
        assert res2["status"] == "completed"
        assert train_saw_eval_inputs == [False]
        assert len(seen_eval_types) == 3
        assert all(t is torch.Tensor and shape == (16, 128) for t, shape in seen_eval_types)
        assert seen_ro_modes == [0o555, 0o555, 0o555, 0o555]
        assert seen_stage_dirs["prepare"][0] != seen_stage_dirs["train"][0]
        assert seen_stage_dirs["prepare"][1] != seen_stage_dirs["train"][1]
        assert len({d[0] for d in seen_stage_dirs["eval"]}) == 3
        assert len({d[1] for d in seen_stage_dirs["eval"]}) == 3
        assert res2["evidence"]["payload"]["metrics"]["dev_bytes"] == 16
    finally:
        c2.close()


def test_controller_rejects_cheating_worker_outputs_and_preserves_legacy_worker_fallback(tmp_path, monkeypatch):
    import torch

    from tinyarch_lab.gym.worker import main as worker_main
    from tinyarch_lab.protocol.spec import PROTOCOLS

    # Controller rejects mismatched reloaded_logits on checkpoint gate
    c = GymController(total_flops=10**14, secret_key="ckpt-key", allow_unisolated=True)
    try:
        eval_y = torch.zeros((1, 128), dtype=torch.long)
        logits = torch.zeros((1, 128, 256))
        metrics, status = c._score_eval_outputs(
            {
                "logits": logits,
                "perturbed_logits": logits.clone(),
                "reloaded_logits": logits + 1.0,
                "train_losses": [2.5],
            },
            eval_y=eval_y,
            steps=1,
            seq_len=128,
            vocab_size=256,
            gates=["construction", "numerical", "causal", "checkpoint", "cost_coverage"],
            cost_audit={"unknown_ops": {}},
        )
        assert metrics is None and status == "gate_failed"
    finally:
        c.close()

    # Standalone worker.py without eval_inputs.pt preserves legacy unit-test path
    (tmp_path / "request.json").write_text(
        json.dumps(
            {
                "arguments": {"preset": "dense_gqa", "config": SMALL, "steps": 1},
                "protocol": PROTOCOLS["local-micro-v1"].__dict__,
            },
            default=list,
        )
    )
    monkeypatch.chdir(tmp_path)
    worker_main("prepare")
    worker_main("train")
    assert (tmp_path / "result.json").is_file()
    assert not (tmp_path / "eval_outputs.pt").exists()


def test_sandbox_output_hardening_symlinks_metrics_calibration_and_charge_shifting(tmp_path):
    c = GymController(total_flops=10**14, secret_key="harden-key", allow_unisolated=True)
    try:
        # 1. _read_sandbox_json rejects symlinks & oversized files
        target = tmp_path / "real.json"
        target.write_text('{"ok": true}')
        link = tmp_path / "link.json"
        link.symlink_to(target)
        assert c._read_sandbox_json(link) is None
        big = tmp_path / "big.json"
        big.write_text(" " * 2048)
        assert c._read_sandbox_json(big, max_bytes=128) is None

        # 2. _validate_and_sanitize_metrics rejects extra keys and False gates
        valid = {
            "steps": 1,
            "train_losses": [1.0],
            "dev_bpb": 2.0,
            "dev_bytes": 128,
            "optimizer": "adamw",
            "gates": {"causal": True},
            "benchmark_complete": False,
        }
        assert c._validate_and_sanitize_metrics(valid, steps=1, seq_len=128, gates=["causal"]) is not None
        assert c._validate_and_sanitize_metrics({**valid, "extra": 1}, steps=1, seq_len=128, gates=["causal"]) is None
        assert (
            c._validate_and_sanitize_metrics(
                {**valid, "gates": {"causal": False}}, steps=1, seq_len=128, gates=["causal"]
            )
            is None
        )

        # 3. _sanitize_failed_calibration strips arbitrary keys and redacts paths
        raw_cal = {
            "matched": False,
            "cost_basis": "executed",
            "rel_error": 0.25,
            "reasons": ["failed at /" + "Users/alice/secret"],
            "audit": {"huge": "secret"},
            "evil_extra": "drop_me",
        }
        cleaned_cal = c._sanitize_failed_calibration(raw_cal)
        assert set(cleaned_cal) == {"matched", "cost_basis", "rel_error", "reasons"}
        assert "alice" not in json.dumps(cleaned_cal)

        # 4. _verify_prepared_and_compute_charge blocks 11-FLOPs charge shifting & config tampering
        cfg_obj = c._config({"config": SMALL})
        cal_cfg, cal_rep = c._calibrate(cfg_obj)
        anchor_cost = c._anchor_cost(cal_cfg)
        tampered_cost = dict(cal_rep["audit"])
        tampered_cost["forward_flops"] = 1
        tampered_cost["backward_flops"] = 10
        tampered_cost["forward_flops_per_token"] = 1 / 128
        tampered_cost["backward_flops_per_token"] = 10 / 128
        tampered_opt = int(round((anchor_cost - 11 / 128) * 1024))
        tampered_cost["optimizer_flops_by_name"] = dict(
            tampered_cost["optimizer_flops_by_name"], adamw=1, muon_hybrid=tampered_opt
        )
        tampered_cost["optimizer_flops"] = tampered_opt
        tampered_cost["theory_flops"] = 11 + tampered_opt
        tampered_cost["flops_per_token_by_optimizer"] = dict(
            tampered_cost["flops_per_token_by_optimizer"], muon_hybrid=anchor_cost
        )
        tampered_cost["calibration_flops_per_token"] = anchor_cost

        from tinyarch_lab.protocol.audit import build_run_audit

        plug = plugin_files()
        pkg = __import__("tinyarch_lab.gym.packaging", fromlist=["package_candidate"]).package_candidate(plug)
        tampered_cfg_dict = dict(cal_cfg.to_dict(), name="gym_fixture")
        tampered_cost["config_fingerprint"] = cal_cfg.fingerprint
        tampered_audit = build_run_audit(
            cal_cfg,
            c.protocol,
            tampered_cost,
            {
                "benchmark_complete": False,
                "dataset": "deterministic synthetic byte-token split",
                "execution_optimizer": "adamw",
                "training_steps": 1,
                "training_tokens": 128,
                "validation_forward_passes": 1,
            },
        )
        tampered_audit["config"] = tampered_cfg_dict
        prepared = {
            "config": tampered_cfg_dict,
            "calibration": {"matched": True, "cost_basis": "executed", "audit": tampered_cost},
            "audit": tampered_audit,
            "charged_flops": 1 * (1 + 10 + 1) + 1 * 1,
        }
        err, _, _ = c._verify_prepared_and_compute_charge(
            prepared, {"config": SMALL, "preset": "gym_fixture"}, pkg, 1, ["construction"]
        )
        assert err == "preflight_tampering_detected"
    finally:
        c.close()


def test_ledger_file_permissions_wal_and_rejected_cap(tmp_path):
    from tinyarch_lab.gym.ledger import BudgetLedger

    db_path = tmp_path / "ledger.sqlite"
    ledger = BudgetLedger(db_path, total_flops=100, max_runs=2, max_rejected_rows=3)
    try:
        assert (db_path.stat().st_mode & 0o777) == 0o600
        mode = ledger._db.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        results = [ledger.reserve(200) for _ in range(10)]
        assert all(r["status"] == "rejected" for r in results)
        rejected_in_db = ledger._db.execute("SELECT COUNT(*) FROM runs WHERE status='rejected'").fetchone()[0]
        assert rejected_in_db == 3
        assert results[-1]["run_id"] is None
    finally:
        ledger.close()


def test_http_server_auth_before_body_and_limits():
    import io

    c = GymController(total_flops=100, secret_key="http-sec-key", auth_token="top-secret-token")

    class MemoryServer:
        def __init__(self, address, handler):
            self.handler = handler

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    import tinyarch_lab.gym.server as server_mod

    orig_http = server_mod.ThreadingHTTPServer
    server_mod.ThreadingHTTPServer = MemoryServer
    try:
        srv = c.start_http_server(max_body_bytes=64, max_concurrent_requests=1)

        class ExplodingReader:
            def read(self, n):
                raise AssertionError("body must not be read before auth")

        # Missing auth with huge Content-Length must fail 401 BEFORE reading body
        h = object.__new__(srv.handler)
        h.path = "/v1/call"
        h.headers = {"Content-Type": "application/json", "Content-Length": "999999999"}
        h.rfile, h.wfile = ExplodingReader(), io.BytesIO()
        h.connection = type("C", (), {"settimeout": lambda self, v: None})()
        statuses = []
        h.send_response = statuses.append
        h.send_header = lambda *a: None
        h.end_headers = lambda: None
        h.do_POST()
        assert statuses == [401]

        # Valid auth with oversized body returns 413
        h2 = object.__new__(srv.handler)
        h2.path = "/v1/call"
        h2.headers = {
            "Authorization": "Bearer top-secret-token",
            "Content-Type": "application/json",
            "Content-Length": "100",
        }
        h2.rfile, h2.wfile = ExplodingReader(), io.BytesIO()
        h2.connection = type("C", (), {"settimeout": lambda self, v: None})()
        statuses2 = []
        h2.send_response = statuses2.append
        h2.send_header = lambda *a: None
        h2.end_headers = lambda: None
        h2.do_POST()
        assert statuses2 == [413]

        # Valid auth with valid body succeeds (default require_auth='all' when configured with auth_token)
        body = b'{"name":"get_budget"}'
        h3 = object.__new__(srv.handler)
        h3.path = "/v1/call"
        h3.headers = {
            "Authorization": "Bearer top-secret-token",
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        }
        h3.rfile, h3.wfile = io.BytesIO(body), io.BytesIO()
        h3.connection = type("C", (), {"settimeout": lambda self, v: None})()
        statuses3 = []
        h3.send_response = statuses3.append
        h3.send_header = lambda *a: None
        h3.end_headers = lambda: None
        h3.do_POST()
        assert statuses3 == [200]
        assert json.loads(h3.wfile.getvalue())["total_flops"] == 100
    finally:
        server_mod.ThreadingHTTPServer = orig_http
        c.close()


def test_bwrap_tmpfs_before_readonly_tmp_bind_and_isolation_excludes_home_local_and_repo(tmp_path, monkeypatch):
    import tinyarch_lab.gym.isolation as iso
    import tinyarch_lab.gym.sandbox as sb_mod

    # 1. --tmpfs /tmp must appear BEFORE --ro-bind /tmp/... in bwrap command
    monkeypatch.setattr(sb_mod.sys, "platform", "linux")
    monkeypatch.setattr(sb_mod.shutil, "which", lambda _: "/usr/bin/bwrap")
    ro_tmp = tmp_path / "stage1_in"
    ro_tmp.mkdir()
    workdir = tmp_path / "stage1_out"
    workdir.mkdir()
    cmd = ExecutionSandbox("bwrap").build_spec(
        [sys.executable, "-c", "pass"],
        workdir=str(workdir),
        readonly_paths=[str(ro_tmp)],
    )["command"]
    tmpfs_idx = cmd.index("--tmpfs")
    ro_indices = [i for i in range(len(cmd) - 1) if cmd[i] == "--ro-bind" and cmd[i + 1] == str(ro_tmp)]
    assert ro_indices and tmpfs_idx < ro_indices[0]

    # 2. build_bwrap_readonly_binds never binds $HOME/.local or repo root
    fake_home = tmp_path / "fakehome"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake_py = local_bin / "python3"
    fake_py.write_text("#!/bin/sh\n")
    repo_root = iso._repo_root_dir()
    monkeypatch.setattr(iso.sys, "executable", str(fake_py))
    monkeypatch.setattr(iso.sys, "prefix", str(fake_home / ".local"))
    monkeypatch.setattr(iso.sys, "base_prefix", str(fake_home / ".local"))
    monkeypatch.setattr(iso.Path, "home", classmethod(lambda cls: fake_home))
    binds = iso.build_bwrap_readonly_binds()
    ro_paths = {binds[i + 1] for i in range(len(binds) - 1) if binds[i] == "--ro-bind"}
    assert str(fake_home / ".local") not in ro_paths
    assert str((fake_home / ".local").resolve()) not in ro_paths
    if repo_root is not None:
        assert str(repo_root) not in ro_paths


def test_gym_anti_cheat_gates_constant_model_opt_inflation_and_sparse_discount():
    import torch

    # Constant-output model passes prefix invariance trivially, must FAIL suffix sensitivity
    const_plugin = {
        "plugin/const_plug/method.json": json.dumps(
            {"name": "const_plug", "family": "others", "description": "const", "options": {}}
        ),
        "plugin/const_plug/__init__.py": (
            "from tinyarch_lab.models.lm import ModularLM\n"
            "class ConstModel(ModularLM):\n"
            "    def forward(self, input_ids, targets=None, **kw):\n"
            "        out = super().forward(input_ids, targets=targets, **kw)\n"
            "        out['logits'] = out['logits'] * 0.0\n"
            "        return out\n"
            "model = ConstModel\n"
        ),
    }
    c = GymController(total_flops=10**14, secret_key="anti-cheat-2", allow_unisolated=True)
    try:
        # Constant-output plugin passes prefix invariance trivially, must FAIL suffix sensitivity
        res_const = c.call(
            "submit_candidate_run", {"config": SMALL, "steps": 1, "files": const_plugin, "preset": "const_plug"}
        )
        assert res_const["status"] == "failed"
        assert res_const["evidence"]["payload"]["check_status"] == "gate_failed"

        # Missing core gates rejected
        with pytest.raises(ValueError, match="core gates"):
            c.call("submit_candidate_run", {"config": SMALL, "steps": 1, "validate_gates": ["construction"]})

        # Constant mixer / zero sensitivity fails causal gate when scored
        eval_y = torch.zeros((16,), dtype=torch.long)
        const_logits = torch.zeros((16, 128, 256))
        metrics, status = c._score_eval_outputs(
            {
                "logits": const_logits,
                "perturbed_logits": const_logits.clone(),
                "reloaded_logits": const_logits.clone(),
                "train_losses": [2.0],
            },
            eval_y=eval_y,
            steps=1,
            seq_len=128,
            vocab_size=256,
            gates=["construction", "numerical", "causal", "checkpoint", "cost_coverage"],
            cost_audit={"unknown_ops": {}},
            causal_cut=48,
            require_suffix_sensitivity=True,
        )
        assert metrics is None and status == "gate_failed"

        # Partial gates fail _score_eval_outputs
        varying = torch.randn((16, 128, 256))
        perturbed = varying.clone()
        perturbed[:, 48:] += 1.0
        metrics_p, status_p = c._score_eval_outputs(
            {"logits": varying, "perturbed_logits": perturbed, "train_losses": [2.0]},
            eval_y=eval_y,
            steps=1,
            seq_len=128,
            vocab_size=256,
            gates=["construction", "numerical", "causal", "cost_coverage"],
            cost_audit={"unknown_ops": {}},
            causal_cut=48,
        )
        assert metrics_p is None and status_p == "gate_failed"

        # Opt_flops inflation trying to shrink fwd+bwd by 75% is rejected
        from tinyarch_lab.protocol.audit import build_run_audit

        cfg_obj = c._config({"config": SMALL})
        cal_cfg, cal_rep = c._calibrate(cfg_obj)
        anchor_cost, anchor_audit = c._anchor_audit(cal_cfg)
        plug = plugin_files()
        pkg = __import__("tinyarch_lab.gym.packaging", fromlist=["package_candidate"]).package_candidate(plug)
        tampered_cost = dict(cal_rep["audit"])
        small_fwd = int(0.12 * anchor_audit["forward_flops"])
        small_bwd = int(0.12 * anchor_audit["backward_flops"])
        tampered_cost["forward_flops"] = small_fwd
        tampered_cost["backward_flops"] = small_bwd
        tampered_cost["forward_flops_per_token"] = small_fwd / 128
        tampered_cost["backward_flops_per_token"] = small_bwd / 128
        tampered_opt = int(round((anchor_cost - (small_fwd + small_bwd) / 128) * 1024))
        tampered_cost["optimizer_flops_by_name"] = dict(
            tampered_cost["optimizer_flops_by_name"], muon_hybrid=tampered_opt
        )
        tampered_cost["optimizer_flops"] = tampered_opt
        tampered_cost["theory_flops"] = small_fwd + small_bwd + tampered_opt
        tampered_cost["flops_per_token_by_optimizer"] = dict(
            tampered_cost["flops_per_token_by_optimizer"], muon_hybrid=anchor_cost
        )
        tampered_cost["calibration_flops_per_token"] = anchor_cost
        tampered_cfg_dict = dict(cal_cfg.to_dict(), name="gym_fixture")
        tampered_cost["config_fingerprint"] = cal_cfg.fingerprint
        tampered_audit = build_run_audit(
            cal_cfg,
            c.protocol,
            tampered_cost,
            {
                "benchmark_complete": False,
                "dataset": "deterministic synthetic byte-token split",
                "execution_optimizer": "adamw",
                "training_steps": 1,
                "training_tokens": 128,
                "validation_forward_passes": 5,
            },
        )
        tampered_audit["config"] = tampered_cfg_dict
        prepared = {
            "config": tampered_cfg_dict,
            "calibration": {"matched": True, "cost_basis": "executed", "audit": tampered_cost},
            "audit": tampered_audit,
            "charged_flops": 1 * (small_fwd + small_bwd + tampered_cost["optimizer_flops_by_name"]["adamw"])
            + 5 * small_fwd,
        }
        err, _, _ = c._verify_prepared_and_compute_charge(
            prepared,
            {"config": SMALL, "preset": "gym_fixture"},
            pkg,
            1,
            ["construction", "numerical", "causal", "checkpoint", "cost_coverage"],
        )
        assert err == "preflight_tampering_detected"

        # Cost-amplifier bounds reject oversized overrides
        for bad_override in (
            {"moe_num_shared": 9},
            {"moe_expert_dim": 8192},
            {"powlu_degree": 9},
            {"ngram_orders": [2, 3, 4, 5, 6]},
        ):
            with pytest.raises(ValueError, match="local micro limits"):
                c.call("audit_candidate", {"config": {**SMALL, **bad_override}})
    finally:
        c.close()


def test_zip_bomb_stdio_bytes_cleanup_and_ledger_uri_edge_cases(tmp_path):
    import io
    import zipfile

    from tinyarch_lab.gym.ledger import BudgetLedger

    c = GymController(total_flops=100, secret_key="dos-key")
    try:
        # 1. ZIP bomb with >1024 entries or >48MiB uncompressed rejected BEFORE torch.load
        many_entries = tmp_path / "many.pt"
        with zipfile.ZipFile(many_entries, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx in range(1025):
                zf.writestr(f"e_{idx}.txt", b"x")
        assert c._load_sandbox_pt(many_entries) is None

        bomb = tmp_path / "bomb.pt"
        with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("big.bin", b"\x00" * (49 * 1024 * 1024))
        assert c._load_sandbox_pt(bomb) is None

        # 2. serve_stdio handles bytes lines with b"\n" without TypeError
        raw_in = io.BytesIO(b"x" * 128 + b"\n" + b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
        raw_out = io.BytesIO()
        c.serve_stdio(raw_in, raw_out, max_line_bytes=64)
        lines = raw_out.getvalue().decode("utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["error"]["code"] == -32700
        assert json.loads(lines[1])["id"] == 1
    finally:
        c.close()

    # 3. BudgetLedger file: URI permissions + closes _db on limit mismatch
    uri_db = tmp_path / "uri_ledger.sqlite"
    ledger = BudgetLedger(f"file:{uri_db}", total_flops=500, max_runs=5)
    assert (uri_db.stat().st_mode & 0o777) == 0o600
    ledger.close()
    with pytest.raises(ValueError, match="campaign limits"):
        BudgetLedger(uri_db, total_flops=999, max_runs=5)


def test_http_overall_request_deadline(monkeypatch):
    import io
    import time as time_mod

    import tinyarch_lab.gym.server as server_mod

    class MemoryServer:
        def __init__(self, address, handler):
            self.handler = handler

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    orig_http = server_mod.ThreadingHTTPServer
    server_mod.ThreadingHTTPServer = MemoryServer
    c = GymController(total_flops=100, secret_key="deadline-key", auth_token="tok")
    try:
        srv = c.start_http_server(header_timeout_s=0.05)

        class SlowReader:
            def __init__(self):
                self.calls = 0

            def read(self, n):
                self.calls += 1
                time_mod.sleep(0.03)
                return b"{" if self.calls < 4 else b""

        h = object.__new__(srv.handler)
        h.path = "/v1/call"
        h.headers = {"Authorization": "Bearer tok", "Content-Type": "application/json", "Content-Length": "40"}
        h.rfile, h.wfile = SlowReader(), io.BytesIO()
        h.connection = type("C", (), {"settimeout": lambda self, v: None})()
        statuses = []
        h.send_response = statuses.append
        h.send_header = lambda *a: None
        h.end_headers = lambda: None
        h.do_POST()
        assert statuses == [408]
        assert json.loads(h.wfile.getvalue()) == {"error": "request_timeout"}
    finally:
        server_mod.ThreadingHTTPServer = orig_http
        c.close()


def test_gym_rejects_plugin_overrides_and_protects_mutating_audit_endpoints(tmp_path, monkeypatch):
    import io

    import tinyarch_lab.gym.isolation as iso
    import tinyarch_lab.gym.server as server_mod

    c = GymController(total_flops=10**12, secret_key="plug-sec", allow_unisolated=True)
    try:
        for tool in ("audit_candidate", "calibrate_candidate"):
            with pytest.raises(ValueError, match="plugin overrides"):
                c.call(tool, {"config": {**SMALL, "plugin": "evil_plug"}})
            with pytest.raises(ValueError, match="plugin overrides"):
                c.call(tool, {"config": {**SMALL, "plugin_options": (("x", 1),)}})
        with pytest.raises(ValueError, match="plugin overrides"):
            c.call("submit_candidate_run", {"config": {**SMALL, "plugin": "evil_plug"}, "steps": 1})

        # architecture.json setting a non-builtin plugin is rejected by _verify_prepared_and_compute_charge
        cfg_obj = c._config({"config": SMALL})
        cal_cfg, cal_rep = c._calibrate(cfg_obj)
        bad_arch = dict(cfg_obj.to_dict(), plugin="evil_plug")
        err, _, _ = c._verify_prepared_and_compute_charge(
            {"config": cal_cfg.to_dict(), "calibration": cal_rep, "audit": {}, "charged_flops": 1},
            {"config": SMALL},
            {"files": {"architecture.json": json.dumps(bad_arch)}},
            1,
            ["construction"],
        )
        assert err == "preflight_tampering_detected"
    finally:
        c.close()

    # Mutating HTTP auth policy protects audit_candidate and calibrate_candidate while keeping get_budget readable
    class MemoryServer:
        def __init__(self, address, handler):
            self.handler = handler

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    orig_http = server_mod.ThreadingHTTPServer
    server_mod.ThreadingHTTPServer = MemoryServer
    c2 = GymController(total_flops=100, secret_key="http-mut-key")
    try:
        srv = c2.start_http_server(require_auth="mutating", auth_token="mut-tok")
        for tool_name, expected in (("get_budget", 200), ("audit_candidate", 401), ("calibrate_candidate", 401)):
            body = json.dumps({"name": tool_name, "arguments": {}}).encode()
            h = object.__new__(srv.handler)
            h.path = "/v1/call"
            h.headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
            h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
            h.connection = type("C", (), {"settimeout": lambda self, v: None})()
            statuses = []
            h.send_response = statuses.append
            h.send_header = lambda *a: None
            h.end_headers = lambda: None
            h.do_POST()
            assert statuses == [expected], (tool_name, statuses)
    finally:
        server_mod.ThreadingHTTPServer = orig_http
        c2.close()

    # compare_against_noise_floor forwards **kwargs such as cluster_ids and alpha
    nf = server_mod.compare_against_noise_floor(
        [2.0, 2.1, 2.05],
        [2.5, 2.6, 2.55],
        cluster_ids=[0, 1, 2],
        baseline_cluster_ids=[0, 1, 2],
        alpha=0.1,
    )
    assert "clears_noise_floor" in nf

    # _validate_mount_source rejects $HOME and _repo_root_dir returns None for site-packages
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setattr(iso, "_safe_home_dir", lambda: home_dir.resolve())
    with pytest.raises(ValueError, match="cannot expose host root"):
        iso._validate_mount_source(home_dir, label="workdir")
    fake_site = tmp_path / "lib" / "python3.12" / "site-packages" / "tinyarch_lab" / "gym" / "isolation.py"
    fake_site.parent.mkdir(parents=True)
    fake_site.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(iso, "__file__", str(fake_site))
    assert iso._repo_root_dir() is None
