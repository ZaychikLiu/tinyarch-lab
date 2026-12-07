---
title: 即插即用方法插件开发指南
description: 基于 method.json 清单与模块钩子零改动扩展 TinyArch Lab（现已内置 47 个插件）。
---

通过 `tinyarch_lab/methods/<name>/` 插件接口，开发者无需修改共享核心 `tinyarch_lab/models/lm.py` 与 `config.py`，即可注入全新的序列混合器、FFN、整块 Block、训练阶段配置或整套模型架构。

## 清单结构（`method.json`）

```json
{
  "name": "my_method",
  "family": "others",
  "title": "My Custom Method",
  "description": "简短清晰的技术摘要。",
  "options": { "output_gate": "headwise", "width": 32 },
  "debug_options": { "width": 32 },
  "config_fields": { "width": "d_model" },
  "layer_multiple": 1
}
```

## 标准模块钩子（`tinyarch_lab/models/plugins.py`）

TinyArch Lab 通过模块级钩子加载插件（非基类继承）：

| 钩子名称 | 类型/签名 | 作用 |
|---|---|---|
| `config_overrides` | `dict[str, Any] \| Callable[[LMConfig], dict[str, Any]]` | 静态或动态覆盖 `LMConfig` 默认字段 |
| `mixer` | `(config, layer_idx) -> nn.Module` | 替换单层序列混合器 |
| `ffn` | `(config, layer_idx) -> nn.Module` | 替换前馈或 MoE 子层 |
| `block` | `(block, config, layer_idx) -> nn.Module` | 替换完整 Transformer Block |
| `model` | `ModularLM` 子类 | 构造自定义完整模型壳 |
| `init` | `(model) -> None` | 模型后置初始化与 `_tinyarch_role` 参数标注 |
| `stages` | `(config) -> list[dict]` | 暴露多阶段训练调度信息给核验流水线 |
| `frozen` | `list[str]` | 将匹配参数设为 `requires_grad_(False)` |
| `check` | `(config) -> None` | 自定义配置检查 |

## 最小示例

```python
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer

def mixer(config, layer_idx):
    return StandardAttentionMixer(config, layer_idx, mixer_type="gqa", pe_type=config.pe)

def init(model):
    for p in model.parameters():
        if p.ndim == 1:
            setattr(p, "_tinyarch_role", "gate_1d")
```

使用以下命令检查发现的插件：

```bash
python3 -m tinyarch_lab plugins --audit
```
