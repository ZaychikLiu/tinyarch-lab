"""Example 05: Discover, build, and contract-verify drop-in and path plugins."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab import build_plugin_model, discover_plugins, validate_plugin_contract  # noqa: E402
from tinyarch_lab.models.plugins import clear_plugin_cache  # noqa: E402

TEMPLATE_PKG_DIR = Path(__file__).resolve().parent / "external_plugin_template" / "tinyarch_demo_plugin"


def run_example(*, plugin_name: str = "simplehc") -> dict[str, object]:
    """Verify both a built-in method plugin and the external PEP 621 template plugin."""
    builtin_plugins = discover_plugins()
    prev_paths = os.environ.get("TINYARCH_LAB_METHOD_PATHS")
    os.environ["TINYARCH_LAB_METHOD_PATHS"] = (
        f"{TEMPLATE_PKG_DIR}{os.pathsep}{prev_paths}" if prev_paths else str(TEMPLATE_PKG_DIR)
    )
    clear_plugin_cache()
    try:
        ext_plugins = discover_plugins()
        demo_model = build_plugin_model(
            "demo_rms_residual",
            vocab_size=64,
            seq_len=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ff=64,
        )
        demo_contract = validate_plugin_contract("demo_rms_residual")
        builtin_contract = validate_plugin_contract(plugin_name)
        return {
            "builtin_plugin_count": len(builtin_plugins),
            "external_demo_discovered": "demo_rms_residual" in ext_plugins,
            "external_demo_fingerprint": demo_model.config.fingerprint,
            "external_demo_contract": demo_contract,
            "builtin_checked": plugin_name,
            "builtin_contract": builtin_contract,
        }
    finally:
        if prev_paths is None:
            os.environ.pop("TINYARCH_LAB_METHOD_PATHS", None)
        else:
            os.environ["TINYARCH_LAB_METHOD_PATHS"] = prev_paths
        clear_plugin_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", default="simplehc")
    args = parser.parse_args()
    print(json.dumps(run_example(plugin_name=args.plugin), indent=2))


if __name__ == "__main__":
    main()
