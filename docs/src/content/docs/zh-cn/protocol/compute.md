---
title: 算力核验与校准
description: 基于 FakeTensor __torch_dispatch__ 的精确算子计数、已支持的优化器开销模型与宽度校准。
---

`tinyarch_lab/protocol/compute.py` 在 PyTorch `FakeTensorMode` 中拦截实际执行图的所有 ATen 算子并精确累计理论 FLOPs（零真实显存分配）。

## 计费覆盖范围（`CostLedger`）

| 算子类别 | 前向 + 反向公式 | 说明 |
|---|---|---|
| 矩阵乘法（`mm`、`addmm`、`bmm`、`matmul`） | 每次 GEMM 精确计入 `2 × M × N × K` ×（`1` 前向 + `2` 反向） | 覆盖全部 Q/K/V/O、FFN、隐空间与路由投影 |
| 缩放点积注意力（SDPA） | 因果三角边计数 `4 × B × H × [S(S + 1) / 2] × (d_k + d_v)`（含前反向倍率） | 严格遵守打包序列 `cu_seqlens` 分段边界 |
| 一维短卷积 / 深度卷积（`conv1d`） | 每次前/反向计入 `2 × B × C_out × L_out × (C_in / groups) × K` | 涵盖 Q/K/V 短卷积与 `ConvSwiGLU` FFN 卷积 |
| 矩阵分解与求逆（`linalg_solve_triangular`、`cholesky`、`lu`、`matrix_exp`、`svd`、`qr`） | 多项式 `O(n³)` 算子计数 | 覆盖分块 `(I + L)^{-1}` 求解与 Householder 正交化 |
| 逐元素激活与归一化 | 精确张量元素乘数 | 包括 `silu`、`gelu`、`tanh`、`pow`、`rsqrt`、`softmax`、`log_softmax` 与 scatter/gather |
| 优化器步开销（`OPTIMIZER_COST_KEYS`） | 覆盖全部注册优化器的参数逐元素与 Newton-Schulz 矩阵开销 | 涵盖 AdamW、Cautious AdamW、Adam-atan2、Lion、Schedule-Free、Muon/NorMuon/Hyperball/SSO/SOAP/Dion/MARS/GaLore 混合策略、Scion 与 PolarAdamW |

**失败即阻断保证：** 任何未识别的浮点 ATen 算子都会累加 `unknown_ops`，并在基准导出（`export_data.py`）或账本准入（`audit_run.py`）时抛出 `ValueError`。

## 命令行使用

```bash
python3 -m tinyarch_lab audit --preset model_carving_attnres --seq-len 128
python3 -m tinyarch_lab calibrate --preset moe_aux_free --anchor dense_gqa --tol 0.01
```
