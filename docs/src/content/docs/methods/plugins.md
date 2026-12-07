---
title: Drop-In Method Plugins
description: Author isolated method.json manifests and module-hook PyTorch extensions under tinyarch_lab/methods/ without modifying core files (47 built-in plugins registered).
---

Plugins allow adding new sequence mixers, FFNs, residual blocks, full models, or training stage schedules without editing shared `tinyarch_lab/models/lm.py` or `tinyarch_lab/models/config.py`.

## Plugin Manifest Schema (`method.json`)

Every plugin lives in its own subdirectory (`tinyarch_lab/methods/<name>/` or any external directory in `TINYARCH_LAB_METHOD_PATHS`):

```json
{
  "name": "my_method",
  "family": "others",
  "title": "My Custom Method",
  "description": "Short 1-sentence technical summary.",
  "options": { "output_gate": "headwise", "width": 32 },
  "debug_options": { "width": 32 },
  "config_fields": { "width": "d_model" },
  "layer_multiple": 1
}
```

## Module Hooks (`tinyarch_lab/models/plugins.py`)

Expose any combination of the module hooks in `__init__.py` (note: TinyArch Lab uses explicit module hooks rather than a monolithic base class):

| Hook Name | Signature / Type | Purpose |
|---|---|---|
| `config_overrides` | `dict[str, Any] \| Callable[[LMConfig], dict[str, Any]]` | Static or dynamic `LMConfig` field overrides |
| `mixer` | `(config, layer_idx) -> nn.Module` | Replace or wrap block sequence mixer |
| `ffn` | `(config, layer_idx) -> nn.Module` | Replace feed-forward / MoE block |
| `block` | `(block, config, layer_idx) -> nn.Module` | Replace entire transformer block |
| `model` | `ModularLM` subclass | Build full custom model shell |
| `init` | `(model) -> None` | Post-build weight initialization / `_tinyarch_role` parameter tagging |
| `stages` | `(config) -> list[dict]` | Multi-stage schedule metadata surfaced to cost auditing & `audit-run` |
| `frozen` | `list[str]` | Parameter patterns set to `requires_grad_(False)` |
| `check` | `(config) -> None` | Custom configuration check |

## Minimal Working Example

```python
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer

def mixer(config, layer_idx):
    return StandardAttentionMixer(config, layer_idx, mixer_type="gqa", pe_type=config.pe)

def init(model):
    for p in model.parameters():
        if p.ndim == 1:
            setattr(p, "_tinyarch_role", "gate_1d")
```

Validate all discovered plugins cleanly against the contract:

```bash
python3 -m tinyarch_lab plugins --audit
```
