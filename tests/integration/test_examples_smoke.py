"""Execute all runnable scripts under examples/ and verify clean JSON outputs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
EXAMPLE_SCRIPTS = sorted(EXAMPLES_DIR.glob("0[1-8]_*.py"))


def test_examples_directory_contains_eight_scripts() -> None:
    assert len(EXAMPLE_SCRIPTS) == 8


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_script_runs_cleanly(script_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"{script_path.name} failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert isinstance(payload, dict) and payload
    if script_path.name.startswith("02_"):
        assert all(c["matched_calibration"] for c in payload["candidates"])
        assert all(c["admitted"] for c in payload["candidates"])
    elif script_path.name.startswith("03_"):
        assert payload["logits_bitwise_equal"] is True
        assert isinstance(payload["greedy_text"], str)
    elif script_path.name.startswith("07_"):
        assert payload["resumed_from_step"] == 2
        assert payload["resume_max_abs_diff"] < 1e-6
    elif script_path.name.startswith("08_"):
        assert payload["splits_verified"] is True
        assert payload["packed_loss_finite"] is True
