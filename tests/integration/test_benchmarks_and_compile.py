"""Execute reproducible benchmark scripts under benchmarks/ and verify compile/scaling rigor."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

BENCHMARKS_DIR = Path(__file__).resolve().parents[2] / "benchmarks"


def _load_bench_module(name: str):
    path = BENCHMARKS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_architectures_fast_csv_kv_decode_and_output(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(BENCHMARKS_DIR / "bench_architectures.py"), "--fast", "--seed", "123"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "tinyarch-lab-bench-architectures-v1"
    assert payload["seed"] == 123
    assert "environment" in payload and "torch" in payload["environment"]
    assert len(payload["results"]) == 3
    for row in payload["results"]:
        assert row["prefill_tok_s"] > 0
        assert row["median_ms"] > 0
        assert row["p95_ms"] >= row["median_ms"]
        assert row["std_ms"] >= 0.0
        assert row["forward_backward_median_ms"] > 0

    out_csv = tmp_path / "arch.csv"
    proc_csv = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_architectures.py"),
            "--fast",
            "--include-kv-decode",
            "--no-backward",
            "--csv",
            "--output",
            str(out_csv),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_csv.returncode == 0, proc_csv.stderr
    assert out_csv.is_file()
    rows = list(csv.DictReader(io.StringIO(out_csv.read_text(encoding="utf-8"))))
    assert [r["preset"] for r in rows] == ["dense_gqa", "mla", "gdn"]
    by_preset = {r["preset"]: r for r in rows}
    assert by_preset["dense_gqa"]["decode_supported"] == "True"
    assert float(by_preset["dense_gqa"]["decode_tok_s"]) > 0
    assert by_preset["mla"]["decode_supported"] == "False"
    assert by_preset["gdn"]["decode_supported"] == "False"

    proc_kv = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_architectures.py"),
            "--fast",
            "--include-kv-decode",
            "--no-backward",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_kv.returncode == 0, proc_kv.stderr
    kv_payload = json.loads(proc_kv.stdout)
    kv_by_preset = {r["preset"]: r for r in kv_payload["results"]}
    assert kv_by_preset["dense_gqa"]["decode_supported"] is True
    assert kv_by_preset["dense_gqa"]["decode_mode"] == "kv_cache"
    assert kv_by_preset["dense_gqa"]["decode_tok_s"] > 0
    assert kv_by_preset["dense_gqa"]["decode_median_ms_per_tok"] > 0
    assert kv_by_preset["mla"]["decode_supported"] is False
    assert kv_by_preset["gdn"]["decode_supported"] is False


def test_bench_context_scaling_fast_and_state_distinction() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_context_scaling.py"),
            "--fast",
            "--device",
            "cpu",
            "--warmup",
            "1",
            "--steps",
            "2",
            "--seed",
            "77",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "tinyarch-lab-bench-context-scaling-v1"
    assert payload["seed"] == 77
    assert payload["warmup"] == 1 and payload["steps"] == 2
    assert "environment" in payload and "torch" in payload["environment"]
    assert len(payload["rows"]) == 6

    by_preset = {row["preset"]: [] for row in payload["rows"]}
    for row in payload["rows"]:
        assert row["median_ms"] > 0 and row["p95_ms"] >= row["median_ms"] and row["std_ms"] >= 0.0
        by_preset[row["preset"]].append(row)

    # Dense GQA and MLA grow KV linearly with seq_len; GDN keeps fixed O(1) recurrent state.
    for kv_preset in ("dense_gqa", "mla"):
        r16, r32 = sorted(by_preset[kv_preset], key=lambda r: r["seq_len"])
        assert r16["kv_bytes_per_token"] > 0
        assert r32["total_kv_bytes_at_seq_len"] == pytest.approx(2.0 * r16["total_kv_bytes_at_seq_len"])
        assert r16["recurrent_state_bytes"] == 0.0
        assert r16["scaling_regime"] == "O(T)_kv_cache"

    g16, g32 = sorted(by_preset["gdn"], key=lambda r: r["seq_len"])
    assert g16["kv_bytes_per_token"] == 0.0
    assert g16["recurrent_state_bytes"] > 0.0
    assert g16["recurrent_state_bytes"] == pytest.approx(g32["recurrent_state_bytes"])
    assert g16["scaling_regime"] == "O(1)_state"


def test_bench_compile_parity_active_disabled_and_strict() -> None:
    env_enabled = os.environ.copy()
    env_enabled.pop("TORCH_COMPILE_DISABLE", None)
    proc_active = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_compile_parity.py"),
            "--fast",
            "--backend",
            "aot_eager",
            "--strict",
        ],
        capture_output=True,
        text=True,
        env=env_enabled,
        check=False,
        timeout=60,
    )
    assert proc_active.returncode == 0, proc_active.stderr
    active_payload = json.loads(proc_active.stdout)
    assert active_payload["schema"] == "tinyarch-lab-bench-compile-parity-v1"
    assert active_payload["passed"] is True
    row0 = active_payload["rows"][0]
    assert row0["status"] == "passed"
    assert row0["graph_breaks"] == 0
    assert row0["max_abs_diff"] < 1e-4
    assert row0["loss_abs_diff"] < 1e-4
    assert row0["grad_max_abs_diff"] < 1e-4
    assert row0["eager_median_ms"] > 0 and row0["compiled_median_ms"] > 0
    assert row0["backward_eager_median_ms"] > 0 and row0["backward_compiled_median_ms"] > 0

    # Verify looped preset resolves micro n_layers safely and completes train-mode backward parity.
    proc_loop = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_compile_parity.py"),
            "--presets",
            "loop_prc",
            "--backend",
            "aot_eager",
            "--strict",
            "--steps",
            "1",
        ],
        capture_output=True,
        text=True,
        env=env_enabled,
        check=False,
        timeout=60,
    )
    assert proc_loop.returncode == 0, proc_loop.stderr
    loop_payload = json.loads(proc_loop.stdout)
    assert loop_payload["passed"] is True
    loop_row = loop_payload["rows"][0]
    assert loop_row["preset"] == "loop_prc"
    assert loop_row["status"] == "passed"
    assert loop_row["graph_breaks"] == 0
    assert loop_row["backward_eager_median_ms"] > 0 and loop_row["backward_compiled_median_ms"] > 0

    # Verify explicit skip reporting when TORCH_COMPILE_DISABLE=1 is set under default --allow-compile-skip.
    env_disabled = os.environ.copy()
    env_disabled["TORCH_COMPILE_DISABLE"] = "1"
    proc_disabled = subprocess.run(
        [sys.executable, str(BENCHMARKS_DIR / "bench_compile_parity.py"), "--fast"],
        capture_output=True,
        text=True,
        env=env_disabled,
        check=False,
        timeout=60,
    )
    assert proc_disabled.returncode == 0, proc_disabled.stderr
    disabled_payload = json.loads(proc_disabled.stdout)
    assert disabled_payload["passed"] is True
    assert disabled_payload["rows"][0]["status"] == "skipped"
    assert disabled_payload["rows"][0]["reason"] == "TORCH_COMPILE_DISABLE=1"

    # Under --strict, skipped presets must fail and return non-zero exit code.
    proc_strict_disabled = subprocess.run(
        [sys.executable, str(BENCHMARKS_DIR / "bench_compile_parity.py"), "--fast", "--strict"],
        capture_output=True,
        text=True,
        env=env_disabled,
        check=False,
        timeout=60,
    )
    assert proc_strict_disabled.returncode == 1
    strict_payload = json.loads(proc_strict_disabled.stdout)
    assert strict_payload["passed"] is False
    assert strict_payload["rows"][0]["status"] == "failed"


def test_bench_compile_parity_never_masks_model_bugs_and_fullgraph(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_bench_module("bench_compile_parity")
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)

    # All three core presets pass --fullgraph --strict with zero graph breaks.
    proc_fg = subprocess.run(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_compile_parity.py"),
            "--presets",
            "dense_gqa",
            "mla",
            "gdn",
            "--fullgraph",
            "--strict",
            "--no-backward",
            "--steps",
            "1",
        ],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "TORCH_COMPILE_DISABLE"},
        check=False,
        timeout=60,
    )
    assert proc_fg.returncode == 0, proc_fg.stderr
    fg_payload = json.loads(proc_fg.stdout)
    assert fg_payload["passed"] is True
    assert [row["preset"] for row in fg_payload["rows"]] == ["dense_gqa", "mla", "gdn"]
    for row in fg_payload["rows"]:
        assert row["status"] == "passed"
        assert row["graph_breaks"] == 0

    # Fullgraph still fails cleanly and exits non-zero when a module causes a genuine graph break.
    class GraphBreakModule(torch.nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, 8)
            self.head = torch.nn.Linear(8, vocab_size)

        def forward(self, input_ids: torch.Tensor, targets=None, collect_telemetry: bool = False):
            hidden = self.embed(input_ids)
            torch._dynamo.graph_break()
            return {"logits": self.head(hidden)}

    dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    dynamo_patch = (
        dynamo_cfg.patch(disable=False)
        if dynamo_cfg is not None and hasattr(dynamo_cfg, "patch")
        else contextlib.nullcontext()
    )
    with monkeypatch.context() as ctx, dynamo_patch:
        ctx.setattr(mod, "build_model", lambda cfg: GraphBreakModule(cfg.vocab_size))
        ctx.setattr(
            sys,
            "argv",
            [
                "bench_compile_parity.py",
                "--presets",
                "dense_gqa",
                "--fullgraph",
                "--strict",
                "--no-backward",
                "--steps",
                "1",
            ],
        )
        with pytest.raises(SystemExit) as exc_info:
            mod.main()
        assert exc_info.value.code == 1
        fg_fail_payload = json.loads(capsys.readouterr().out)
        assert fg_fail_payload["passed"] is False
        assert fg_fail_payload["rows"][0]["status"] == "failed"
        assert fg_fail_payload["rows"][0]["graph_breaks"] >= 1
        assert "fullgraph_unsupported" in fg_fail_payload["rows"][0]["reason"]

    def broken_compile(*args, **kwargs):
        raise AttributeError("unexpected attribute bug inside model")

    monkeypatch.setattr(torch, "compile", broken_compile)
    with pytest.raises(AttributeError, match="unexpected attribute bug"):
        mod.check_compile_parity(("dense_gqa",), allow_compile_skip=True)
