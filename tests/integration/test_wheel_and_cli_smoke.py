"""Packaging metadata, lazy top-level API, and fast CLI startup smoke tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[2]


def test_top_level_import_is_lazy_without_torch():
    code = (
        "import sys, tinyarch_lab\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported on import tinyarch_lab'\n"
        "assert tinyarch_lab.__version__\n"
        "for sym in ('LMConfig', 'ModularLM', 'get_preset', 'build_model', 'list_presets', 'audit_model_cost', 'MonitorSuite'):\n"
        "    assert sym in tinyarch_lab.__all__\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_cli_help_does_not_import_torch():
    code = (
        "import sys\n"
        "from tinyarch_lab.cli import build_parser\n"
        "p = build_parser()\n"
        "assert 'torch' not in sys.modules, 'build_parser eagerly imported torch'\n"
        "assert p.prog\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_pyproject_package_data_covers_plugins_and_py_typed():
    raw = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject = tomllib.loads(raw)
        pkg_data = pyproject["tool"]["setuptools"]["package-data"]
        assert "py.typed" in pkg_data["tinyarch_lab"]
        assert "*/method.json" in pkg_data["tinyarch_lab.methods"]
        assert "Dockerfile" in pkg_data["tinyarch_lab.gym"]
    else:
        assert '"py.typed"' in raw
        assert '"*/method.json"' in raw
        assert '"Dockerfile"' in raw
    assert (ROOT / "tinyarch_lab" / "py.typed").is_file()
    manifests = list((ROOT / "tinyarch_lab" / "methods").glob("*/method.json"))
    assert len(manifests) >= 40
    assert (ROOT / "tinyarch_lab" / "gym" / "Dockerfile").is_file()


def test_version_parity_across_package_pyproject_and_citation():
    import tinyarch_lab

    raw_pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject_version = tomllib.loads(raw_pyproject)["project"]["version"]
    else:
        m = re.search(r'^version\s*=\s*"([^"]+)"', raw_pyproject, re.M)
        assert m is not None
        pyproject_version = m.group(1)

    raw_citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_cff = re.search(r'^version:\s*["\']?([^\s"\']+)["\']?', raw_citation, re.M)
    assert m_cff is not None
    citation_version = m_cff.group(1)

    assert tinyarch_lab.__version__ == pyproject_version == citation_version


def test_check_public_cli_does_not_import_torch_or_numpy():
    code = (
        "import sys\n"
        "from tinyarch_lab.cli import main\n"
        "rc = main(['check-public', '--root', " + repr(str(ROOT)) + "])\n"
        "assert rc == 0, rc\n"
        "assert 'torch' not in sys.modules, 'check-public imported torch'\n"
        "assert 'numpy' not in sys.modules, 'check-public imported numpy'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
