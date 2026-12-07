"""Public hygiene negatives, deterministic regression sensitivity, and diff routing."""

import copy
import json
from pathlib import Path

import pytest
import torch

from tinyarch_lab.checks.changes import classify_paths
from tinyarch_lab.checks.golden import check_golden, golden_snapshot
from tinyarch_lab.checks.public import check_public_repo, scan_text


@pytest.mark.parametrize(
    "leak,rule",
    [
        ("AKIA" + "A" * 16, "access_token"),
        ("ghp_" + "a" * 36, "access_token"),
        ("sk-ant-" + "x" * 32, "access_token"),
        ("sk-proj-" + "z" * 32, "access_token"),
        ("hf_" + "H" * 28, "access_token"),
        ("AIza" + "G" * 35, "access_token"),
        ("wandb_v1_" + "w" * 24, "access_token"),
        ("WANDB_API_" + "KEY=" + "a" * 40, "access_token"),
        ("eyJ" + "a" * 12 + ".eyJ" + "b" * 12 + "." + "c" * 12, "access_token"),
        ("pypi-" + "p" * 20, "access_token"),
        ("npm_" + "n" * 24, "access_token"),
        ("xox" + "b-" + "1" * 16, "access_token"),
        ("-----BEGIN OPENSSH " + "PRIVATE KEY-----", "private_key"),
        ("-----BEGIN PGP " + "PRIVATE KEY BLOCK-----", "private_key"),
        ("/" + "Users/private/run", "local_path"),
        ("/" + "home/private/run", "local_path"),
        ("/" + "root/.ssh/id", "local_path"),
        ("/" + "Volumes/Drive/data", "local_path"),
        ("/" + "var/folders/xx/yy/T/tmp", "local_path"),
        ("/" + "private/var/folders/xx/yy/T/tmp", "local_path"),
        ("C:\\" + "Users\\private\\run", "local_path"),
        ("C:\\\\" + "Users\\\\private\\\\run", "local_path"),
        (".gemini/" + "antigravity/brain/1234", "agent_scratch"),
        (".gemini/" + "foo/scratch/note.md", "agent_scratch"),
        ("brain/abcd1234" + "/scratch/out.txt", "agent_scratch"),
        ("SWANLAB_API_" + "KEY=" + "s" * 24, "access_token"),
        ("glpat-" + "g" * 22, "access_token"),
        ("proj.iam." + "gserviceaccount.com", "private_hostname"),
        ("person@private-domain.net", "personal_email"),
        ("10." + "23.42.1", "private_ip"),
        ("192." + "168.1.4", "private_ip"),
        ("172." + "31.0.3", "private_ip"),
        ("169." + "254.169.254", "private_ip"),
        ("100." + "64.12.34", "private_ip"),
        ("worker." + "internal", "private_hostname"),
        ("node01." + "local", "private_hostname"),
        ("nas." + "lan", "private_hostname"),
        ("devbox.tail123." + "ts.net", "private_hostname"),
    ],
)
def test_sanitizer_catches_synthetic_leaks_without_echo(tmp_path, leak, rule):
    (tmp_path / "readme.md").write_text("public\n" + leak)
    report = check_public_repo(tmp_path)
    assert not report["passed"]
    assert {"file": "readme.md", "rule": rule, "line": 2} in report["findings"]
    assert leak not in json.dumps(report)


def test_extra_private_terms_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYARCH_LAB_EXTRA_PRIVATE_TERMS", "custom-codename-xyz,secret-bucket-99")
    (tmp_path / "notes.md").write_text("clean\ncustom-codename-xyz\n")
    report = check_public_repo(tmp_path)
    assert not report["passed"]
    assert {"file": "notes.md", "rule": "extra_private_term", "line": 2} in report["findings"]
    assert "custom-codename-xyz" not in json.dumps(report)


def test_agent_scratch_exempts_clean_brain_wildcard_doc_pattern(tmp_path):
    (tmp_path / "readme.md").write_text("pattern .gemini/" + "antigravity/brain/*/notes.md\n")
    report = check_public_repo(tmp_path)
    assert report["passed"] and report["findings"] == []
    (tmp_path / "scratch_leak.md").write_text(".gemini/" + "antigravity/brain/abc-123/scratch/tmp.py\n")
    bad = check_public_repo(tmp_path)
    assert not bad["passed"]
    assert {"file": "scratch_leak.md", "rule": "agent_scratch", "line": 1} in bad["findings"]


@pytest.mark.parametrize(
    "filename",
    [
        ".env",
        ".env.local",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "secret.pem",
        "id.key",
        "notebook.ipynb",
        "train.log",
        "Dockerfile.prod",
        "id_rsa",
        "id_ed25519",
    ],
)
def test_public_scanner_covers_sensitive_filenames_and_extensions(tmp_path, filename):
    (tmp_path / filename).write_text("hf_" + "x" * 28)
    report = check_public_repo(tmp_path)
    assert not report["passed"]
    assert {"file": filename, "rule": "access_token", "line": 1} in report["findings"]


def test_public_scanner_skips_binary_files_and_handles_non_utf8_git_paths(tmp_path, monkeypatch):
    import subprocess

    (tmp_path / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + ("hf_" + "x" * 28).encode())
    (tmp_path / "clean.txt").write_text("ok\n", encoding="utf-8")
    report = check_public_repo(tmp_path)
    assert report["passed"]

    class FakeProc:
        stdout = b"clean.txt\x00bad\xffname.txt\x00"

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: FakeProc())
    git_report = check_public_repo(tmp_path)
    assert git_report["passed"]
    assert git_report["scanned_files"] == 1


def test_sanitizer_allowlist_never_skips_credentials(tmp_path):
    tests_dir = tmp_path / "tests" / "protocol"
    tests_dir.mkdir(parents=True)
    target = tests_dir / "test_public_and_golden.py"
    # Non-credential local_path is allowlisted here, but access_token and private_key are NOT.
    target.write_text("/" + "Users/ok\n" + "hf_" + "a" * 28 + "\n" + "-----BEGIN OPENSSH " + "PRIVATE KEY-----\n")
    report = check_public_repo(tmp_path)
    assert not report["passed"]
    assert report["findings"] == [
        {"file": "tests/protocol/test_public_and_golden.py", "rule": "access_token", "line": 2},
        {"file": "tests/protocol/test_public_and_golden.py", "rule": "private_key", "line": 3},
    ]


def test_scan_text_deduplicates_same_rule_on_same_line():
    line = "/" + "private/var/folders/xx/yy/T/a and /" + "var/folders/aa/bb/T/b"
    assert scan_text(line) == [{"rule": "local_path", "line": 1}]


def test_doctor_all_skips_external_method_paths_unless_requested(tmp_path, monkeypatch):
    from tinyarch_lab.checks.doctor import run_doctor

    ext_dir = tmp_path / "ext_plug"
    ext_dir.mkdir()
    (ext_dir / "method.json").write_text(
        json.dumps(
            {
                "name": "ext_plug",
                "family": "baseline",
                "description": "external",
                "options": {},
            }
        )
    )
    (ext_dir / "__init__.py").write_text("raise RuntimeError('must not import external plugin')\n")
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(tmp_path))

    # Default check_all skips external plugins completely (never imports __init__.py)
    rep = run_doctor(check_all=True)
    assert rep["schema"] == "tinyarch-lab-doctor-v1"
    assert "ext_plug" not in rep["findings_by_preset"]

    # Opt-in include_external_plugins=True attempts to load the external plugin
    with pytest.raises(RuntimeError, match="must not import external plugin"):
        run_doctor(check_all=True, include_external_plugins=True)


def test_public_repository_is_clean():
    report = check_public_repo(Path(__file__).resolve().parents[2])
    assert report["passed"], report["findings"]
    assert report["scanned_files"] > 100


def test_public_scanner_boundaries_and_dependency_exclusion(tmp_path):
    assert not scan_text(
        "127.0.0.1 172.15.0.1 172.32.0.1 100.63.0.1 100.128.0.1 169.253.1.1 "
        "user@example.com self." + "local mixer." + "local site." + "local.json "
        "threading." + "local() ctx." + "local "
        "https://example.com/" + "users/alice https://example.com/" + "Users/alice"
    )
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "fixture.md").write_text("/" + "Users/private/run")
    (tmp_path / "public.md").write_text("No personal data")
    assert check_public_repo(tmp_path)["passed"]


def test_golden_is_reproducible_and_detects_tensor_change():
    state, threads = torch.random.get_rng_state(), torch.get_num_threads()
    snapshot = golden_snapshot(["dense_gqa", "loop_prc"])
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.get_num_threads() == threads
    assert check_golden(snapshot)["passed"]
    changed = copy.deepcopy(snapshot)
    changed["presets"]["dense_gqa"]["gradients_sha256"] = "0" * 64
    verdict = check_golden(changed)
    assert not verdict["passed"] and verdict["mismatches"] == ["dense_gqa"]
    assert golden_snapshot(["dense_gqa"], seed=7)["presets"]["dense_gqa"] != snapshot["presets"]["dense_gqa"]
    with pytest.raises(ValueError):
        check_golden({"schema": "tinyarch-lab-golden-v1", "presets": {}})


def test_change_classifier_preserves_all_unique_paths():
    paths = [
        "tests/test_one.py",
        "website/src/App.tsx",
        "docs/guide.md",
        "README.md",
        "tinyarch_lab/train.py",
        "configs/scaling/t3.json",
        "results/runs/one.json",
        "evidence/audits/one.json",
    ]
    groups = classify_paths(paths + paths)
    assert groups["tests"] == ["tests/test_one.py"]
    assert groups["website"] == ["website/src/App.tsx"]
    assert groups["docs"] == ["README.md", "docs/guide.md"]
    assert groups["contract"] == ["configs/scaling/t3.json", "tinyarch_lab/train.py"]
    assert len(groups["results"]) == 2
    assert sorted(sum(groups.values(), [])) == sorted(paths)
    with pytest.raises(ValueError):
        classify_paths(["../outside.py"])
