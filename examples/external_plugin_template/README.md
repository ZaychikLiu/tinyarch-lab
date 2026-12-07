# External PEP 621 Plugin Template

This directory demonstrates how a third-party Python package registers a custom
architecture or method plugin into **MicroLM Lab** without modifying MicroLM Lab's source tree.

## How It Works

1. Declare `[project.entry-points."microlm_lab.methods"]` in `pyproject.toml`:

```toml
[project.entry-points."microlm_lab.methods"]
demo_rms_residual = "microlm_demo_plugin.demo_rms_residual"
```

2. Place `method.json` and `__init__.py` inside the target package directory
   (`microlm_demo_plugin/demo_rms_residual/`). MicroLM Lab locates `method.json` from
   distribution metadata on disk during `discover_plugins()` **without** importing
   external Python code until `build_plugin_model("demo_rms_residual")` or
   `load_plugin("demo_rms_residual")` is explicitly called.

3. Install locally in editable or wheel mode and verify:

```bash
pip install -e examples/external_plugin_template
# Or in offline / unreleased dev environments (when microlm-lab is installed locally):
pip install --no-build-isolation --no-deps -e examples/external_plugin_template
python3 -m microlm_lab plugins --audit --check-unknown-ops
```

Set `MICROLM_LAB_DISABLE_ENTRY_POINTS=1` to restrict plugin discovery strictly to
built-in methods and explicit `MICROLM_LAB_METHOD_PATHS`.
