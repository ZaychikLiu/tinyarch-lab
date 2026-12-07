# Drop-In Method Plugins (`tinyarch_lab/methods/`)

Plugins let researchers add a new sequence mixer, FFN, residual block, multi-stage training schedule, or full model wrapper without modifying shared `tinyarch_lab/models/lm.py` or `tinyarch_lab/models/config.py`.

## Contract

Each plugin directory contains:
1. `method.json`: manifest declaring `name`, `family`, `title`, `options`, `debug_options`, `config_fields`, `layer_multiple`, and `paper`.
2. `__init__.py`: module exposing zero-argument or config-accepting factory hooks from `HOOKS`:
   `mixer`, `ffn`, `block`, `model`, `init`, `stages`, `check`, `config_overrides`, and `frozen`.

## Local Validation

```bash
python3 -m tinyarch_lab plugins --audit
```

External plugin directories can be added without modifying this repository via `TINYARCH_LAB_METHOD_PATHS=/path/to/plugins`. See [Plugins Guide](../../docs/src/content/docs/methods/plugins.md) for the complete schema and runnable template.
