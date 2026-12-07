"""Tests for grouped CLI namespaces, error formatting, zero-torch routes, and CLI hardening."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from tinyarch_lab.cli import build_parser
from tinyarch_lab.cli import main as cli_main
from tinyarch_lab.cli.train_args import ALL_OPTIMIZER_NAMES, FRONTIER_OPTIMIZER_NAMES, SUPPORTED_OPTIMIZERS


def _run_cli(*args: str, expected: int = 0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", *args],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        close_fds=False,
        timeout=300,
    )
    assert proc.returncode == expected, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    return proc


def test_model_group_subcommands(tmp_path: Path):
    list_proc = _run_cli("model", "list", "--family", "linear")
    assert "kda" in list_proc.stdout

    diff_payload = json.loads(_run_cli("model", "diff", "dense_gqa", "mla").stdout)
    assert diff_payload["schema"] == "tinyarch-lab-diff-v1"
    assert diff_payload["presets"] == ["dense_gqa", "mla"]

    plugins_payload = json.loads(_run_cli("model", "plugins", "--name", "simplehc").stdout)
    assert plugins_payload["plugin_count"] == 1
    assert "simplehc" in plugins_payload["plugins"]

    out_dir = tmp_path / "methods"
    new_payload = json.loads(
        _run_cli(
            "model",
            "new",
            "demo_cli_method",
            "--family",
            "residual",
            "--hook",
            "config_overrides",
            "--out-dir",
            str(out_dir),
            "--with-test",
        ).stdout
    )
    assert new_payload["schema"] == "tinyarch-lab-plugin-scaffold-v1"
    assert (out_dir / "demo_cli_method" / "method.json").is_file()
    assert (out_dir / "test_demo_cli_method.py").is_file()


def test_systems_group_subcommands(tmp_path: Path):
    roof = json.loads(_run_cli("systems", "roofline", "--hw", "h100_sxm", "--arch", "gqa", "--seq-len", "8192").stdout)
    assert roof["hw_id"] == "h100_sxm"

    par = json.loads(
        _run_cli("systems", "parallelism", "--params-total", "70", "--params-active", "70", "--n-gpus", "32").stdout
    )
    assert par["dp"] >= 1

    mup = json.loads(_run_cli("systems", "mup", "--preset", "dense_gqa").stdout)
    assert mup["preset"] == "dense_gqa"

    fit = json.loads(_run_cli("systems", "scaling-fit", "--demo").stdout)
    assert fit["schema"] == "tinyarch-lab-universal-fit-v1"

    transfer_path = tmp_path / "transfer.json"
    transfer_path.write_text(
        json.dumps([{"method": f"m{i}", "source": float(i), "target": float(i)} for i in range(5)]),
        encoding="utf-8",
    )
    transfer = json.loads(_run_cli("systems", "transfer", "--input", str(transfer_path)).stdout)
    assert transfer["schema"] == "tinyarch-lab-transfer-diag-v1"
    assert transfer["passed"] is True

    meg = json.loads(_run_cli("systems", "megatron-export", "--preset", "t3_moe_relu2").stdout)
    assert "transformer_config" in meg

    backends = json.loads(_run_cli("systems", "backends").stdout)
    assert backends["schema"] == "tinyarch-lab-kernel-capabilities-v1"


def test_conjectures_list_and_optional_audit_preset():
    payload = json.loads(_run_cli("conjectures", "--list").stdout)
    assert payload["core"] == sorted(payload["core"])
    assert payload["frontier"] == sorted(payload["frontier"])
    assert payload["all"] == sorted(payload["all"])
    assert payload["core_count"] == len(payload["core"]) >= 45
    assert payload["frontier_count"] == len(payload["frontier"]) >= 13
    assert payload["total_count"] == len(payload["all"])

    audit_default = json.loads(_run_cli("audit").stdout)
    assert audit_default["flops_per_token"] > 0


def test_monitor_nonexistent_run_dir_exits_1_and_help_lists_components():
    proc = _run_cli("monitor", "--run-dir", "/nonexistent", expected=1)
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "run_dir"
    assert payload["diagnostics"]["status"] == "invalid"

    help_proc = _run_cli("monitor", "--help")
    for comp in ("moe", "loop", "depth_residual", "mixers", "precision_rlvr"):
        assert comp in help_proc.stdout


def test_clean_value_and_key_error_formatting_without_usage_dump(tmp_path: Path):
    bad_cfg = tmp_path / "list.json"
    bad_cfg.write_text("[1, 2, 3]", encoding="utf-8")
    cfg_proc = _run_cli("train", "--config", str(bad_cfg), expected=2)
    assert cfg_proc.stderr.startswith("tinyarch-lab train: error:")
    assert "usage: tinyarch-lab" not in cfg_proc.stderr
    assert "{list," not in cfg_proc.stderr

    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"not a valid torch checkpoint")
    ckpt_proc = _run_cli(
        "merge-checkpoints", "--checkpoints", str(bad_ckpt), "--out", str(tmp_path / "merged.pt"), expected=2
    )
    assert ckpt_proc.stderr.startswith("tinyarch-lab merge-checkpoints: error:")
    assert "usage: tinyarch-lab" not in ckpt_proc.stderr

    typo_proc = _run_cli("audit", "--preset", "dense_gq", expected=2)
    assert typo_proc.stderr.startswith("tinyarch-lab audit: error:")
    assert "dense_gqa" in typo_proc.stderr
    assert "usage: tinyarch-lab" not in typo_proc.stderr
    assert "{list," not in typo_proc.stderr


def test_zero_torch_plugins_and_train_args_registry_parity():
    code = (
        "import sys\n"
        "from tinyarch_lab.cli import main\n"
        "rc = main(['plugins', '--name', 'simplehc'])\n"
        "assert rc == 0\n"
        "assert 'torch' not in sys.modules, 'plugins --name simplehc imported torch'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout

    reg_path = Path(__file__).resolve().parents[2] / "tinyarch_lab" / "optim" / "registry.py"
    reg = runpy.run_path(str(reg_path))
    assert SUPPORTED_OPTIMIZERS == reg["CORE_OPTIMIZERS"]
    assert FRONTIER_OPTIMIZER_NAMES == reg["FRONTIER_OPTIMIZER_NAMES"]
    assert len(ALL_OPTIMIZER_NAMES) == 62

    parser = build_parser()
    for flag in (
        "--steps",
        "--batch-size",
        "--grad-accum",
        "--seq-len",
        "--width",
        "--save-every",
        "--eval-every",
        "--log-every",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["train", flag, "0"])

    args = parser.parse_args(["train", "--optimizer", "dion3"])
    assert args.optimizer == "dion3"


def test_cli_main_returns_2_on_key_error_directly(capsys: pytest.CaptureFixture[str]):
    rc = cli_main(["plugins", "--name", "nonexistent_plugin_xyz"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("tinyarch-lab plugins: error:")
    assert not err.strip().endswith('"')


def test_grouped_help_sections_and_hidden_aliases():
    help_proc = _run_cli("--help")
    out = help_proc.stdout
    assert "<command>" in out
    assert "{list," not in out
    for section in (
        "Core Workflows:",
        "Models & Plugins:",
        "Diagnostics & Verification:",
        "Systems & Scaling:",
        "Demos & Maintainer:",
    ):
        assert section in out

    # Duplicate flat aliases remain parseable even when hidden from top-level --help.
    parser = build_parser()
    for alias_argv, expected_cmd in (
        (["roofline", "--hw", "h100_sxm"], "roofline"),
        (["parallelism", "--n-gpus", "8"], "parallelism"),
        (["mup-check", "--preset", "dense_gqa"], "mup-check"),
        (["universal-fit", "--demo"], "universal-fit"),
        (["megatron-export", "--preset", "dense_gqa"], "megatron-export"),
        (["backends"], "backends"),
    ):
        parsed = parser.parse_args(alias_argv)
        assert parsed._resolved_command == expected_cmd


def test_human_table_and_json_formats():
    list_tbl = _run_cli("list", "--family", "linear", "--format", "table").stdout
    assert "PRESET" in list_tbl and "SOURCE" in list_tbl and "TITLE" in list_tbl
    assert "62 linear presets (56 core, 6 plugins)" in list_tbl
    assert "TTT-Linear" in list_tbl and "RetNet" in list_tbl

    list_json = json.loads(_run_cli("list", "--family", "linear", "--json").stdout)
    assert list_json["schema"] == "tinyarch-lab-list-v1"
    assert list_json["count"] == 62
    assert list_json["core_count"] == 56
    assert list_json["plugin_count"] == 6

    audit_tbl = _run_cli("audit", "--preset", "dense_gqa", "--format", "table").stdout
    audit_lines = audit_tbl.strip().splitlines()
    assert len(audit_lines) <= 25
    assert "Params Total / Active" in audit_tbl
    assert "23.24M/tok" in audit_tbl
    assert "Unknown Ops" in audit_tbl
    assert "Top Optimizers" in audit_tbl

    audit_verbose = _run_cli("audit", "--preset", "dense_gqa", "--format", "table", "--verbose").stdout
    assert "All Optimizers (62 tracked):" in audit_verbose
    assert "Top Forward Ops:" in audit_verbose

    audit_json = json.loads(_run_cli("audit", "--preset", "dense_gqa", "--json").stdout)
    assert audit_json["flops_per_token"] > 0

    diff_tbl = _run_cli("diff", "dense_gqa", "gdn", "--format", "table").stdout
    assert "AXIS / METRIC" in diff_tbl
    assert "+18.0%" in diff_tbl
    assert "-100.0%" in diff_tbl
    assert "76.0 KiB" in diff_tbl

    doctor_proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "doctor", "--preset", "dense_gqa", "--format", "table"],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        close_fds=False,
        timeout=300,
    )
    assert doctor_proc.returncode in (0, 1)
    assert "[PASS]" in doctor_proc.stdout or "[FAIL]" in doctor_proc.stdout
    assert "Hint:" in doctor_proc.stdout

    lenses_tbl = _run_cli(
        "lenses",
        "--preset",
        "loop_prc",
        "--mode",
        "all",
        "--fit-steps",
        "2",
        "--seq-len",
        "8",
        "--format",
        "table",
    ).stdout
    assert "SLOT" in lenses_tbl and "LOGIT_KL" in lenses_tbl and "CodaLens Passes" in lenses_tbl

    monitor_tbl = _run_cli("monitor", "--preset", "loop_prc", "--seq-len", "8", "--format", "table").stdout
    assert "METRIC" in monitor_tbl and "VALUE" in monitor_tbl and "[PASS] alerts: none" in monitor_tbl

    # Render module must remain torch-free.
    zero_torch = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tinyarch_lab.cli import main; rc = main(['list', '--family', 'linear']); assert rc == 0; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert zero_torch.returncode == 0, zero_torch.stderr + zero_torch.stdout


def test_preset_meta_acronyms_and_no_boilerplate_blurbs():
    from tinyarch_lab.models.registry import PRESET_META

    expected_titles = {
        "retnet": "RetNet",
        "ttt_linear": "TTT-Linear",
        "ttt_mlp": "TTT-MLP",
        "gsa": "GSA",
        "hgrn2": "HGRN2",
        "lact": "LaCT",
        "mesanet": "MesaNet",
        "mom_sse": "MoM-SSE",
        "kda_no_ve": "KDA (no VE)",
        "mha_no_ve": "MHA (no VE)",
        "kv_mirror": "KV Mirror",
        "moba_moe": "MoBA-MoE",
        "yoco_swa": "YOCO-SWA",
        "attnres_canon_abcd": "AttnRes Canon ABCD",
    }
    for key, expected_title in expected_titles.items():
        assert PRESET_META[key]["title"] == expected_title

    for key, meta in PRESET_META.items():
        tagline = meta["tagline"]
        assert "causal recurrent token mixing." not in tagline, (key, tagline)
        assert "attention mechanism ablation." not in tagline, (key, tagline)
        assert "not a published checkpoint recipe." not in tagline, (key, tagline)
