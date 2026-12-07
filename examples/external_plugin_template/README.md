# External PEP 621 Plugin Template

This directory demonstrates how a third-party Python package registers a custom
architecture or method plugin into **TinyArch Lab** without modifying TinyArch Lab's source tree.

## How It Works

1. Declare `[project.entry-points."tinyarch_lab.methods"]` in `pyproject.toml`:

```toml
[project.entry-points."tinyarch_lab.methods"]
demo_rms_residual = "tinyarch_demo_plugin.demo_rms_residual"
```

2. Place `method.json` and `__init__.py` inside the target package directory
   (`tinyarch_demo_plugin/demo_rms_residual/`). TinyArch Lab locates `method.json` from
   distribution metadata on disk during `discover_plugins()` **without** importing
   external Python code until `build_plugin_model("demo_rms_residual")` or
   `load_plugin("demo_rms_residual")` is explicitly called.

3. Install locally in editable or wheel mode and verify:

```bash
pip install -e examples/external_plugin_template
# Or in offline / unreleased dev environments (when tinyarch-lab is installed locally):
pip install --no-build-isolation --no-deps -e examples/external_plugin_template
python3 -m tinyarch_lab plugins --audit --check-unknown-ops
```

Set `TINYARCH_LAB_DISABLE_ENTRY_POINTS=1` to restrict plugin discovery strictly to
built-in methods and explicit `TINYARCH_LAB_METHOD_PATHS`.
