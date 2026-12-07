"""Public CLI routes exercise actual bounded computation and persisted run evidence."""

import json
import os
import subprocess
import sys

import pytest

from tinyarch_lab.models.config import LMConfig


def cli(*args, expected=0, timeout=600):
    process = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", *map(str, args)],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        close_fds=False,
        timeout=timeout,
    )
    assert process.returncode == expected, process.stderr + process.stdout
    return json.loads(process.stdout)


@pytest.mark.parametrize(
    "args",
    [
        ("plugins", "--audit", "--name", "simplehc", "--check-unknown-ops"),
        ("doctor", "--preset", "dense_gqa"),
        ("diff", "dense_gqa", "mla"),
        ("conjectures", "--lab", "attention_key_shift_invariance", "--fast"),
        ("ablate", "--suite", "short_conv_placement", "--fast"),
        ("dlm-demo", "--fast"),
        ("rl-demo",),
        ("gym-demo",),
        ("check-public",),
    ],
)
def test_cli_computation_routes(args):
    result = cli(*args)
    assert isinstance(result, dict) and result
    if "passed" in result:
        assert result["passed"] is True


def test_train_resume_eval_generate_audit_export(tmp_path):
    config = tmp_path / "model.json"
    config.write_text(
        json.dumps(
            LMConfig(
                vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16
            ).to_dict()
        )
    )
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}))
    run = tmp_path / "run"
    args = (
        "train",
        "--config",
        config,
        "--site-config",
        site,
        "--output",
        run,
        "--backend",
        "cpu",
        "--steps",
        "2",
        "--batch-size",
        "2",
        "--eval-every",
        "1",
        "--save-every",
        "1",
    )
    assert cli(*args, "--max-wall-hours", "0.000000001", expected=3)["status"] == "paused"
    assert cli(*args)["status"] == "complete"
    from tinyarch_lab.runtime.checkpoint import resolve_checkpoint

    checkpoint = resolve_checkpoint(run)
    assert cli("eval", "--checkpoint", checkpoint)["metrics"]["val_bpb"] > 0
    generated = cli("generate", "--checkpoint", checkpoint, "--tokens", "1,2", "--max-new-tokens", "2")
    assert generated["tokens"][:2] == [1, 2] and len(generated["tokens"]) == 4
    audit = tmp_path / "audit.json"
    assert cli("audit-run", "--run-dir", run, "--output", audit)["passed"]
    exported = cli(
        "export-run",
        "--run-dir",
        run,
        "--run-id",
        "synthetic_test",
        "--title",
        "Synthetic diagnostic",
        "--method-id",
        "dense_gqa",
        "--audit-path",
        audit,
        "--out-dir",
        tmp_path / "results",
        "--tier",
        "T0",
    )
    assert exported
    metrics = run / "metrics.jsonl"
    rows = metrics.read_text().splitlines()
    metrics.write_text("\n".join([*rows, rows[-1]]) + "\n")
    assert not cli("audit-run", run, expected=1)["passed"]
