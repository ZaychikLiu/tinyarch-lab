---
title: 模型 Python API
description: 加载标准预设、组合五轴 LMConfig、构建 ModularLM 壳层、Safetensors 持久化、生成解码及按优化器角色划分参数。
---

TinyArch Lab 中的每套模型均绑定至不可变 SHA-256 哈希绑定的 `LMConfig`（`tinyarch_lab/models/config.py`），并在统一架构壳 `ModularLM`（`tinyarch_lab/models/lm.py`）内执行。

## 加载注册预设

```python
from tinyarch_lab import build_model, get_preset, list_presets

print(len(list_presets()))
cfg = get_preset("hybrid_kda_mla_3_1", d_model=256, n_layers=8)
print(cfg.fingerprint)
model = build_model(cfg)
```

## 自由组合五轴架构

```python
from tinyarch_lab import LMConfig, ModularLM

cfg = LMConfig(
    d_model=128,
    n_layers=4,
    n_heads=4,
    n_kv_heads=2,
    head_dim=32,
    d_ff=352,
    mixer="stable_gdn2",
    pe="nope",
    residual="block_attnres",
    norm="rmsnorm",
    ffn="conv_swiglu",
    carving_gates=True,
    loop_mode="fixed_recursive",
    loop_repeats=4,
    loop_truncate_bptt=2,
)
model = ModularLM(cfg)
```

## 按优化器角色划分参数

`model.parameter_groups_by_role()` 自动拆分 `embedding`、`lm_head`、`matrix_muon`（仅 2D 隐层矩阵）、`router`、`norm_1d`、`gate_1d` 与 `memory_no_wd`。

## Safetensors 序列化与自回归生成

```python
import torch
from tinyarch_lab import TinyArchEvalAdapter, ModularLM

model.save_pretrained("./runs/model_ckpt", safe_serialization=True)
reloaded = ModularLM.from_pretrained("./runs/model_ckpt", verify_checksum=True)

prompt = torch.tensor([[256, 72, 105]], dtype=torch.long)
tokens = reloaded.generate(prompt, max_new_tokens=16, temperature=0.8, top_k=16, top_p=0.9, seed=42)
eval_adapter = TinyArchEvalAdapter(reloaded)
```

## 打包序列输入（cu_seqlens）

传入 `cu_seqlens` 时 `ModularLM.forward` 自动执行块对角因果隔离掩码，隔离跨文档注意力、短卷积、线性状态及外部记忆。
