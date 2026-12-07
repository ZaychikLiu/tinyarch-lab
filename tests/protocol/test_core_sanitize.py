"""Unit tests for zero-torch tinyarch_lab.core.digest and tinyarch_lab.core.sanitize."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import tinyarch_lab.core as core_pkg
import tinyarch_lab.core.sanitize as sanitize_mod
from tinyarch_lab.core.digest import digest
from tinyarch_lab.core.sanitize import _sanitize, sanitize_for_json


def test_core_sanitize_and_digest_zero_heavy_imports():
    code = """
import sys
from tinyarch_lab.core.digest import digest
from tinyarch_lab.core.sanitize import sanitize_for_json

clean = sanitize_for_json({
    "url": "https://example.com/model",
    "path": "/" + "Users/alice/secret",
    "note": "file at /tmp/local_run.json",
    "nested": [1, "C:\\\\" + "Users\\\\alice\\\\data.bin"],
})
assert "path" not in clean
assert clean["url"] == "https://example.com/model"
assert "[redacted-path]" in clean["note"]
assert clean["nested"][1] == "[redacted-path]"
assert len(digest({"a": 1, "b": [2, 3]})) == 64

forbidden_prefixes = ("torch", "numpy", "tinyarch_lab.diagnostics", "tinyarch_lab.experiments")
loaded = [
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
]
assert loaded == [], f"Unexpected heavy imports: {loaded}"
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        close_fds=False,
        capture_output=True,
        text=True,
    )


def test_core_public_exports_exclude_private_alias():
    assert "_sanitize" not in core_pkg.__all__
    assert "_sanitize" not in sanitize_mod.__all__
    assert _sanitize is sanitize_for_json


def test_sanitize_handles_tensors_paths_and_identities():
    t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    payload = {
        "tensor": t,
        "posix": "/" + "Users/bob/project/run.json",
        "win": "C:\\" + "Users\\bob\\run.json",
        "url": "https://huggingface.co/models",
        "msg": "owned by testuser on testhost" + ".local",
        "hostname": "testhost",
        "cwd": "/tmp/work",
    }
    cleaned = sanitize_for_json(payload, identities=("testhost", "testuser"))
    assert cleaned["tensor"] == [[1.0, 2.0], [3.0, 4.0]]
    assert cleaned["posix"] == "[redacted-path]"
    assert cleaned["win"] == "[redacted-path]"
    assert cleaned["url"] == "https://huggingface.co/models"
    assert "[redacted-identity]" in cleaned["msg"]
    assert "hostname" not in cleaned
    assert "cwd" not in cleaned


def test_sanitize_sealed_record_accepts_valid_and_rejects_tamper():
    base = {"schema": "test-v1", "metrics": {"val_bpb": 2.5}}
    sealed = {**base, "record_fingerprint": digest(base)}
    assert sanitize_for_json(sealed) == sealed

    tampered = {**sealed, "metrics": {"val_bpb": 1.0}}
    with pytest.raises(ValueError, match="Invalid or non-portable"):
        sanitize_for_json(tampered)

    non_portable = {"schema": "test-v1", "path": "/" + "Users/alice/x"}
    non_portable["record_fingerprint"] = digest(non_portable)
    with pytest.raises(ValueError, match="Invalid or non-portable"):
        sanitize_for_json(non_portable)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_sanitize_and_digest_reject_nonfinite(bad):
    with pytest.raises(ValueError, match="Non-finite"):
        sanitize_for_json({"x": bad})
    with pytest.raises(ValueError, match="Non-finite"):
        sanitize_for_json(torch.tensor([bad]))
    with pytest.raises(ValueError):
        digest({"x": bad})
