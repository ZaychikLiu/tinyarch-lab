---
title: 规模扩展总览
description: 严格区分 T0 合成宽度诊断、completeP/μP 迁移检查、数据受限拟合与开放认领的 T1-Bridge / T2-50B / T3 / Fixed-TPP 扩展计划。
---

TinyArch Lab 对机制验证与大尺度扩展工作流保持清晰边界，避免将合成微尺度测试误解为集群训练结论。

## 层级对比

| 层级 | 配置 / 模块 | 单元 / 运行数 | 规模与算力预算 | 当前状态 |
|---|---|---:|---|---|
| **T0 / T0-v2 微型 CPU** | `tinyarch_lab/scaling/isoflop.py` | 110 条运行 | 合成字节序列宽度（`48–128`） | 已完成（仅限机制验证） |
| **T1-Bridge** | `configs/scaling/t1_bridge.json` | 24 单元 | 多档过渡阶梯（目标 `B200`） | `open` |
| **T2-50B** | `configs/scaling/t2_50b.json` | 10 单元 | `tinyarch-reference-50b-v1`（50B tokens） | `open` |
| **T3** | `configs/scaling/t3.json` | 16 单元 | `tinyarch-scale-2k-v1`（`10²⁰` FLOPs，2K 上下文） | `open` |
| **Fixed-TPP 阶梯** | `configs/scaling/fixed_tpp_ladder.json` | 80 单元 | `125M–2.5B`，`TPP=20` 与 `TPP=100` | `open` |

## 1. T0 合成宽度诊断与 CompleteP/μP

- 在宽度序列（`48, 64, 96, 128`）的**每个固定宽度内**对不同架构族做等算力对齐比较，并检验幂律单调收敛与 `verify_scaling_ladder()`，支持重复数据受限幂律（`fit_data_constrained_law`、`effective_repeated_tokens`）与批大小/学习率缩放（`batch_lr.py`）。
- 在宽度与深度上检验 SP、μP 与 CompleteP（`apply_completep_scaling`、`verify_hp_transfer_grid`）激活/输出 RMS 不变性（`python3 -m tinyarch_lab mup-check`）。

## 2. 开放 T1-Bridge、T2-50B 与 T3 矩阵

- 包含 `T1-Bridge`（`t1_bridge.json`，24 单元）、`T2-50B`（`t2_50b.json`，10 单元，`tinyarch-reference-50b-v1`）与 `T3`（`t3.json`，16 单元，`tinyarch-scale-2k-v1`）。
- 所有尚未集群实跑的 50 个单元均诚实标注为 **`open`**，等待可复现的集群提交而非合成估计。

## 3. 通用缩放律与开放 Fixed-TPP 阶梯

- 提供闭合解轨迹坍缩 `Φ(x)`（`fit_universal_collapse`、`fit_universal_scaling_law`）与 20% 前缀早期预测（`predict_early_stop_trajectory`），并支持定理 1 `sqrt_t` / `completep` 时程 LR/WD 缩放（`scale_lr_wd_for_batch_and_horizon` 保持 `η · λ · T` 不变）。
- 内置 `scale_regime_guard`（强制 `>= 10M` 参数、`>= 10` TPP 与显式退火阶段；`constant` 调度显式标为不可外推，且绝不从 T0 微型 CPU 运行外推大集群结果）。
- `configs/scaling/fixed_tpp_ladder.json` 注册 80 个开放单元，覆盖 `TPP=20 (cosine)` 与 `TPP=100 (wsd_linear)` 两条赛道（`125M / 350M / 1B / 2.5B`），全部显式标注 **`open`**（`val_loss = null`、`core_score = null`）。
