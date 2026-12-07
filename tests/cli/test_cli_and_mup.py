"""Integration tests for μP coordinate check, CLI subcommands, and benchmark export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tinyarch_lab.scaling.mup import run_coordinate_check


def test_mup_coordinate_check_runs_and_reports_slopes():
    res = run_coordinate_check(preset="dense_gqa", widths=(32, 64, 128), steps=4, seed=42)
    params = res["parameterizations"]
    assert [r["width"] for r in params["SP"]["widths"]] == [32, 64, 128]
    assert [r["width"] for r in params["muP"]["widths"]] == [32, 64, 128]
    for row in params["SP"]["widths"] + params["muP"]["widths"]:
        assert row["act_rms"] > 0
        assert row["delta_h_rms"] >= 0
        assert row["logit_rms"] > 0
    assert "delta_h_rms" in params["SP"]["slopes"] and "delta_h_rms" in params["muP"]["slopes"]


def test_cli_list_audit_roofline_and_parallelism(monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo)
    for args in (
        ["list"],
        ["audit", "--preset", "dense_gqa", "--seq-len", "32"],
        ["roofline", "--hw", "h100_sxm", "--arch", "gqa", "--seq-len", "8192"],
        ["parallelism", "--params-total", "70", "--params-active", "70", "--n-gpus", "32"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "tinyarch_lab", *args],
            # Permit posix_spawn: fork after OpenMP initialization can fail in
            # restricted macOS environments before the new interpreter starts.
            close_fds=False,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip()
        if args[0] != "list":
            payload = json.loads(proc.stdout)
            assert isinstance(payload, dict)


def test_doctor_determinism_suite_and_safetensors_fallback(monkeypatch):
    import importlib.util

    from tinyarch_lab.checks.doctor import check_determinism, check_determinism_suite

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo)

    # Standalone --determinism includes environment and public_check in JSON and table modes.
    det_json_proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "doctor", "--determinism", "--json"],
        close_fds=False,
        capture_output=True,
        text=True,
        check=True,
    )
    det_payload = json.loads(det_json_proc.stdout)
    assert det_payload["schema"] == "tinyarch-lab-determinism-v1"
    assert det_payload["passed"] is True
    assert "environment" in det_payload and "public_check" in det_payload
    assert det_payload["safetensors_mode"] in {"safetensors", "torch_fallback"}

    det_tbl_proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "doctor", "--determinism", "--format", "table"],
        close_fds=False,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Doctor · Determinism" in det_tbl_proc.stdout
    assert "public_check" in det_tbl_proc.stdout
    assert "roundtrip_logits" in det_tbl_proc.stdout

    # Determinism suite covers dense, linear, MoE, and looped presets.
    suite = check_determinism_suite(seed=42)
    assert suite["schema"] == "tinyarch-lab-determinism-suite-v1"
    assert suite["passed"] is True
    assert suite["presets"] == ["dense_gqa", "gdn", "moe_aux_free", "loop_prc"]
    assert all(row["passed"] for row in suite["results"])

    suite_proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "doctor", "--determinism-suite", "--json"],
        close_fds=False,
        capture_output=True,
        text=True,
        check=True,
    )
    suite_cli = json.loads(suite_proc.stdout)
    assert suite_cli["schema"] == "tinyarch-lab-determinism-suite-v1"
    assert suite_cli["passed"] is True
    assert "environment" in suite_cli and "public_check" in suite_cli

    # Graceful fallback when safetensors is absent unless require_safetensors=True.
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "safetensors" else orig_find_spec(name, package),
    )
    fb = check_determinism(preset="dense_gqa", seed=42, require_safetensors=False)
    assert fb["passed"] is True
    assert fb["safetensors_mode"] == "torch_fallback"
    assert fb["roundtrip_logits_exact"] is True

    req = check_determinism(preset="dense_gqa", seed=42, require_safetensors=True)
    assert req["passed"] is False
    assert req["safetensors_mode"] == "missing_required"


def test_cli_render_terminal_taste_and_plugins_errors(monkeypatch, capsys):
    import io

    from tinyarch_lab.cli import main as cli_main
    from tinyarch_lab.cli.render import (
        _strip_ansi,
        render_diff,
        render_lenses,
        render_list,
        render_monitor,
        render_plugins,
    )

    # 1. `tinyarch-lab plugins` JSON includes entry_point_errors and render_plugins surfaces them cleanly.
    capsys.readouterr()
    rc = cli_main(["plugins", "--name", "simplehc"])
    assert rc == 0
    plugins_json = json.loads(capsys.readouterr().out)
    assert "entry_point_errors" in plugins_json
    assert isinstance(plugins_json["entry_point_errors"], list)

    rendered_plugins = render_plugins(
        {
            "plugins": {"simplehc": {"family": "residual", "source": "builtin", "title": "SimpleHC"}},
            "plugin_count": 1,
            "entry_point_errors": [
                {
                    "name": "broken_ep",
                    "value": "broken_pkg.ep",
                    "distribution": "broken-pkg",
                    "error": "Could not locate method.json from distribution metadata",
                }
            ],
        }
    )
    assert "Entry-Point Discovery Errors:" in rendered_plugins
    assert "broken_ep (broken-pkg)" in rendered_plugins
    assert "[WARN]" in rendered_plugins

    # 2. FORCE_COLOR enables slate dim (\033[90m) and green/cyan FLOPs/KV deltas in render_diff;
    #    dividers use Unicode box-drawing ─ on UTF-8 stdout and strip ANSI before width calculation.
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("FORCE_COLOR", "1")
    diff_payload = {
        "presets": ["dense_gqa", "gdn"],
        "anchor": "dense_gqa",
        "seq_len": 32,
        "axes_summary": {
            "dense_gqa": {"family": "baseline", "mixer": "gqa"},
            "gdn": {"family": "linear", "mixer": "gdn"},
        },
        "metrics": {
            "dense_gqa": {"flops_per_token": 1000.0, "kv_or_state_bytes_per_token": 1024.0},
            "gdn": {"flops_per_token": 1180.0, "kv_or_state_bytes_per_token": 0.0},
        },
        "delta_pct_vs_anchor": {
            "gdn": {"flops_per_token": 18.0, "kv_or_state_bytes_per_token": -100.0},
        },
    }
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
        colored_diff = render_diff(diff_payload)
        assert "\033[90m" in colored_diff
        assert "\033[2m" not in colored_diff
        assert "\033[36m+18.0%\033[0m" in colored_diff
        assert "\033[32m-100.0%\033[0m" in colored_diff
        assert "\u2500" in colored_diff
        table_lines = [line for line in colored_diff.splitlines() if "FLOPs/tok" in line or "KV+State/tok" in line]
        assert len(table_lines) == 3
        assert len({len(_strip_ansi(line)) for line in table_lines}) == 1

        rows = [{"name": "dense_gqa", "family": "baseline", "source": "core", "title": "Dense GQA"}]
        colored_list = render_list(rows)
        colored_dividers = [
            _strip_ansi(line) for line in colored_list.splitlines() if set(_strip_ansi(line)) == {"\u2500"}
        ]
        assert len(colored_dividers) == 2
        assert len(colored_dividers[1]) == max(40, len(_strip_ansi(colored_list.splitlines()[0])))

        # 3. Blank spacer lines before sub-tables in render_lenses and render_monitor.
        lenses_txt = render_lenses(
            {
                "preset": "loop_prc",
                "mode": "all",
                "seq_len": 8,
                "top_k": 5,
                "tuned_lens": {
                    "fit": {"steps": 2, "initial_mean_kl": 1.2, "final_mean_kl": 0.4},
                    "probe": {"slots": [{"step_index": 0, "layer_index": 0, "loop_pass": 0, "kl_to_final": 0.5}]},
                },
                "coda_lens": {
                    "repeats": 2,
                    "final_pass_parity_max_abs_diff": 0.0,
                    "passes": [{"pass_index": 0, "coda_lens_kl_to_final": 0.3}],
                },
            }
        )
        lenses_lines = lenses_txt.splitlines()
        fit_idx = next(i for i, line in enumerate(lenses_lines) if _strip_ansi(line).startswith("TunedLens Fit:"))
        assert lenses_lines[fit_idx + 1] == ""
        coda_hdr_idx = next(i for i, line in enumerate(lenses_lines) if _strip_ansi(line).startswith("CodaLens Passes"))
        assert lenses_lines[coda_hdr_idx + 1] == ""

        monitor_txt = render_monitor(
            {
                "mode": "run_dir",
                "run_dir": "runs/demo",
                "diagnostics": {
                    "status": "healthy",
                    "alerts": [],
                    "summary": {"loss": {"min": 0.1, "mean": 0.2, "max": 0.3, "last": 0.15}},
                },
            }
        )
        mon_lines = monitor_txt.splitlines()
        alerts_idx = next(i for i, line in enumerate(mon_lines) if "alerts: none" in _strip_ansi(line))
        assert mon_lines[alerts_idx + 1] == ""

    # 4. NO_COLOR overrides FORCE_COLOR and ASCII stdout falls back to '-'.
    monkeypatch.setenv("NO_COLOR", "1")
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
        plain_diff = render_diff(diff_payload)
        assert "\033[" not in plain_diff
        assert "\u2500" not in plain_diff
        assert "-" * 10 in plain_diff

    plugins_proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "plugins", "--json"],
        close_fds=False,
        capture_output=True,
        text=True,
        check=True,
    )
    plugins_json = json.loads(plugins_proc.stdout)
    assert "entry_point_errors" in plugins_json
    assert plugins_json["plugin_count"] >= 40
