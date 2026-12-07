"""Scan public text without echoing secret values in diagnostic reports."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

# These files deliberately contain adversarial sanitizer fixtures or non-credential redaction rules.
# Credential rules (access_token, private_key) are NEVER allowlisted.
SANITIZER_ALLOWLIST = frozenset(
    {
        "tinyarch_lab/checks/public.py",
        "tests/protocol/test_public_and_golden.py",
    }
)
_CREDENTIAL_RULES = frozenset({"access_token", "private_key"})
IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".agent-work",
        ".venv",
        "venv",
        "local",
        "internal",
        "dist",
        "build",
        ".astro",
        ".next",
    }
)
RULES = {
    "access_token": re.compile(
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
        r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
        r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
        r"|\bglpat-[A-Za-z0-9_-]{20,}\b"
        r"|\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"
        r"|\bhf_[A-Za-z0-9]{25,}\b"
        r"|\bAIza[0-9A-Za-z_-]{35}\b"
        r"|\bwandb_v1_[A-Za-z0-9_-]{20,}\b"
        r"|\bWANDB_API_KEY\s*=\s*[\"']?[0-9a-fA-F]{40}[\"']?"
        r"|\bSWANLAB_API_KEY\s*=\s*[\"']?[A-Za-z0-9_.-]{16,}[\"']?"
        r"|\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        r"|\bpypi-[A-Za-z0-9_-]{16,}\b"
        r"|\bnpm_[A-Za-z0-9]{20,}\b"
        r"|\bxox[baprs]-[0-9A-Za-z-]{10,}\b"
    ),
    "private_key": re.compile(r"-----BEGIN (?:(?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?)-----"),
    "local_path": re.compile(
        r"(?<![A-Za-z0-9_.\]-])(?:/Users/|/home/|/root/|/Volumes/|/(?:private/)?var/folders/)"
        r"|(?<![A-Za-z0-9_\\.-])(?i:[A-Za-z]:[\\/]+Users[\\/]+)"
    ),
    "agent_scratch": re.compile(
        r"(?<![A-Za-z0-9_.-])(?:"
        r"\.gemini/antigravity(?!/brain/\*/)"
        r"|\.gemini/(?!antigravity/brain/\*/)[A-Za-z0-9._-]+/scratch(?:/|\b)"
        r"|brain/[A-Za-z0-9_-]{4,}/scratch(?:/|\b)"
        r")"
    ),
    "private_ip": re.compile(
        r"(?<![\w.])(?:"
        r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
        r"|192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
        r"|172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
        r"|169\.254(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
        r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
        r")(?!\w|\.\w)"
    ),
    "private_hostname": re.compile(
        r"(?:[\"'])(?!(?:self|cls|this|ctx|context|threading|thread|mixer|site|obj|state|app|req|request|config|cfg|env|data|cache|storage|mod|module|g)\.local\b)[A-Za-z0-9][A-Za-z0-9.-]*\.(?:local|internal|lan|ts\.net)(?=[\"'/:\s,;)\]]|$)"
        r"|https?://[A-Za-z0-9][A-Za-z0-9.-]*\.(?:local|internal|lan|ts\.net)(?=[\"'/:\s,;)\]]|$)"
        r"|(?<![A-Za-z0-9._-])[A-Za-z0-9][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\.(?:internal|lan|ts\.net)(?![A-Za-z0-9_-]|\.\w)"
        r"|(?<![A-Za-z0-9._-])(?!(?:self|cls|this|ctx|context|threading|thread|mixer|site|obj|state|app|req|request|config|cfg|env|data|cache|storage|mod|module|g)\.local\b)[A-Za-z0-9][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\.local(?![A-Za-z0-9._(-])"
        r"|(?:[A-Za-z0-9._-]+\.)?gserviceaccount\.com(?![A-Za-z0-9_-]|\.\w)",
        re.I,
    ),
    "personal_email": re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"),
}


_RULE_FAST_HINTS = (
    (
        "access_token",
        False,
        (
            "AKIA",
            "ASIA",
            "gh",
            "github_pat_",
            "glpat-",
            "sk-",
            "hf_",
            "AIza",
            "wandb_v1_",
            "WANDB_API_KEY",
            "SWANLAB_API_KEY",
            "eyJ",
            "pypi-",
            "npm_",
            "xox",
        ),
    ),
    ("private_key", False, ("-----BEGIN ",)),
    ("local_path", True, ("users", "/home/", "/root/", "/volumes/", "/var/folders/")),
    ("agent_scratch", False, (".gemini/", "/scratch")),
    ("private_ip", False, ("10.", "192.168.", "172.", "169.254.", "100.")),
    ("private_hostname", True, (".local", ".internal", ".lan", ".ts.net", "gserviceaccount.com")),
    ("personal_email", False, ("@",)),
)
_HINT_BY_RULE = {rule: (lower, hints) for rule, lower, hints in _RULE_FAST_HINTS}


def _extra_private_pattern() -> re.Pattern[str] | None:
    raw = os.environ.get("TINYARCH_LAB_EXTRA_PRIVATE_TERMS", "")
    terms = [term.strip() for term in raw.split(",") if term.strip()]
    if not terms:
        return None
    return re.compile("|".join(re.escape(term) for term in terms), re.I)


def scan_text(text: str) -> list[dict[str, Any]]:
    """Return only rule names and line numbers; never return matched credentials."""
    findings = []
    seen: set[tuple[int, str]] = set()
    text_lower: str | None = None
    extra_pattern = _extra_private_pattern()
    rules = list(RULES.items())
    if extra_pattern is not None:
        rules.append(("extra_private_term", extra_pattern))
    for rule, pattern in rules:
        hint = _HINT_BY_RULE.get(rule)
        if hint is not None:
            use_lower, needles = hint
            haystack = text
            if use_lower:
                if text_lower is None:
                    text_lower = text.lower()
                haystack = text_lower
            if not any(needle in haystack for needle in needles):
                continue
        for match in pattern.finditer(text):
            if rule == "personal_email":
                domain = match.group().rsplit("@", 1)[1].lower()
                if match.group().lower() == "git@github.com" and text[match.end() :].startswith(":"):
                    continue
                if domain in {"example.com", "example.org", "example.net"} or domain.endswith(".invalid"):
                    continue
            elif rule == "local_path":
                line_start = text.rfind("\n", 0, match.start()) + 1
                if re.search(r"https?://[^\s\"'<>()\[\]]*$", text[line_start : match.start()], re.I):
                    continue
            line = text.count("\n", 0, match.start()) + 1
            key = (line, rule)
            if key not in seen:
                seen.add(key)
                findings.append({"rule": rule, "line": line})
    return sorted(findings, key=lambda item: (item["line"], item["rule"]))


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return b"\x00" in stream.read(8192)
    except OSError:
        return False


def _files(root: Path):
    try:
        proc = subprocess.run(
            [
                shutil.which("git") or "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            check=True,
            capture_output=True,
            close_fds=True,
        )
        names = [Path(os.fsdecode(p)) for p in proc.stdout.split(b"\0") if p]
    except (OSError, subprocess.CalledProcessError):
        names = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    for relative in sorted(set(names)):
        path = root / relative
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if _is_binary_file(path):
            continue
        yield relative, path


def check_public_repo(root: str | os.PathLike[str] = ".") -> dict[str, Any]:
    """Check tracked and nonignored project text, or all project text without Git."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Public scan root must be an existing directory")
    findings, count = [], 0
    for relative, path in _files(root):
        count += 1
        rel_posix = relative.as_posix().encode("utf-8", "surrogateescape").decode("utf-8", "replace")
        allowlisted = rel_posix in SANITIZER_ALLOWLIST
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            if not allowlisted:
                findings.append({"file": rel_posix, "rule": "unreadable_text", "line": 0})
            continue
        if path.suffix.lower() in {".json", ".jsonl", ".ipynb"}:
            content = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), content).replace(r"\/", "/")
        for item in scan_text(content):
            if allowlisted and item["rule"] not in _CREDENTIAL_RULES:
                continue
            findings.append({"file": rel_posix, **item})
    return {
        "schema": "tinyarch-lab-public-check-v1",
        "passed": not findings,
        "scanned_files": count,
        "findings": findings,
    }
