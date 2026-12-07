---
title: 协议版本目录
description: 从 T0 微诊断到 T3 10²⁰ FLOPs 规模扩展的已注册协议规范与 SHA-256 哈希值。
---

所有协议定义位于 `tinyarch_lab/protocol/spec.py`，每条 `Protocol` 均生成确定的 SHA-256 `protocol_fingerprint`。

## 已注册规范

| 协议 ID | 层级与定位 | 上下文 | 词表 | 全局批 Token | 优化器 | 学习率调度 | 精度 | 当前状态 |
|---|---|---:|---:|---:|---|---|---|---|
| `local-micro-v1` | `T0` 本地与 Gym 微验证 | 128 | 256 | 1,024 | `muon_hybrid` | `constant` | `fp32` | 运行中（CPU / Gym） |
| `lab-mps-v1` | `T1` 工作站开发配方 | 512 | 4,096 | 4,096 | `muon_hybrid` | `constant` | `fp32` | `tinyarch-lab train` 开发规格 |
| `scaling-ladder-v1` | `T0` 合成多宽度稳定性诊断 | 512 | 4,096 | 4,096 | `muon_hybrid` | `constant` | `fp32` | 运行中诊断 |
| `longctx-32k-v1` | `T2` 32K 长上下文记忆规范 | 32,768 | 4,096 | 32,768 | `muon_hybrid` | `constant` | `bf16` | 需 CUDA 与本地分片数据 |
| `longctx-32k-batch-v1` | `T2` 32K 大批量长上下文规范 | 32,768 | 4,096 | 131,072 | `muon_hybrid` | `constant` | `bf16` | 需 CUDA 与本地分片数据 |
| `formal-50b-v1` | `T2` 全规模正式对照预算 | 2,048 | 50,304 | 524,288 | `muon_hybrid` | `constant` | `bf16` | 开放认领 |
| `tinyarch-reference-50b-v1` | `T2` 49.152B 参考对齐规格 | 2,048 | 32,768 | 1,048,576 | `muon_hybrid` | `constant` | `bf16` | 开放单元（`configs/scaling/t2_50b.json`） |
| `tinyarch-scale-2k-v1` | `T3` `10²⁰` FLOPs 2K 扩展阶梯 | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `constant` | `bf16` | 开放单元（`configs/scaling/t3.json`） |
| `t3-isoflop-v1` | `T3` IsoFLOP 余弦退火协议 | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `cosine` | `bf16` | 已在 `spec.py` 注册 |
| `t1-bridge-real-corpus-v1` | `T1-Bridge` 真实语料 20× 激活 TPP | 2,048 | 32,768 | 262,144 | `muon_hybrid` | `cosine` | `bf16` | 开放单元（`configs/scaling/t1_bridge.json`） |
| `fixed-tpp-20-v1` | `Fixed-TPP` 20× 激活参数阶梯 | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `cosine` | `bf16` | 开放单元（`configs/scaling/fixed_tpp_ladder.json`） |
| `fixed-tpp-100-v1` | `Fixed-TPP` 100× 激活参数阶梯 | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `wsd_linear` | `bf16` | 开放单元（`configs/scaling/fixed_tpp_ladder.json`） |

注：`tinyarch_lab/protocol/spec.py` 中 `Protocol` 默认 `lr_schedule` 为 `constant`，而 `t3-isoflop-v1` / `t1-bridge-real-corpus-v1` / `fixed-tpp-20-v1` 显式设为 `cosine`，`fixed-tpp-100-v1` 设为 `wsd_linear`。独立调用 `tinyarch-lab train` 时默认采用 `cosine`，并支持全部 11 种调度（`cosine`、`wsd`、`wsd_cosine`、`wsd_linear`、`wsd_1sqrt`、`constant`、`air`、`variational_wn`、`reciprocal_wd`、`adam_elr`、`scheduleless`）。

## 累计权重衰减

框架通过 `cumulative_decay_exposure(lrs, weight_decay)` 记录跨学习率与预热步数的真实权重衰减积分暴露量。
