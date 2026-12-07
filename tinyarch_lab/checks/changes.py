"""Classify changed paths for selecting public contract checks."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import PurePosixPath

CATEGORIES = ("tests", "website", "docs", "contract", "results")


def classify_paths(paths: Iterable[str | os.PathLike[str]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {category: [] for category in CATEGORIES}
    for raw in sorted({os.fspath(item) for item in paths}):
        path = PurePosixPath(str(raw).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Diff paths must be repository relative")
        name = path.as_posix()
        first = path.parts[0] if path.parts else ""
        if first == "tests":
            category = "tests"
        elif first == "website":
            category = "website"
        elif first == "docs" or name.lower().endswith((".md", ".rst")):
            category = "docs"
        elif first in {"results", "evidence"}:
            category = "results"
        else:
            category = "contract"
        result[category].append(name)
    return result


def classify_diff(root: str | os.PathLike[str] = ".", base: str = "HEAD") -> dict[str, list[str]]:
    """Compare working tree to a verified Git revision, including removed paths."""
    revision = subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), "rev-parse", "--verify", "--end-of-options", base],
        check=True,
        capture_output=True,
        text=True,
        close_fds=False,
    ).stdout.strip()
    output = subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), "diff", "--name-only", "-z", revision, "--"],
        check=True,
        capture_output=True,
        close_fds=False,
    ).stdout.decode()
    output += subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    ).stdout.decode()
    return classify_paths(name for name in output.split("\0") if name)
