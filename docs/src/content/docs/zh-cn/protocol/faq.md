---
title: 协议常见问题（FAQ）
description: 解答为何对比理论算力、为何强制双指标报告、SMELT 三对齐及 T0/T3 层级划分。
---

## 为什么优先对齐理论 FLOPs 而不是直接比真实耗时？

真实吞吐高度依赖特定 GPU 型号、Triton 算子实现成熟度与软件版本；对齐理论 ATen FLOPs 可先剥离工程实现偏置，同时站点也会独立汇报真实吞吐与硬件 Roofline 分析曲线。

## 为什么禁止只汇报 Validation BPB？

仅看困惑度容易掩盖“短卷积捷径偷跑”或“状态忘记”的伪收敛现象——绑定 `MQAR` 与 `Induction` 检索指标后，任何未学到长程关联记忆的模型都会立即暴露。

## 什么是 SMELT 三指标对齐？

对于 MoE 与循环深度架构，`总参数`、`激活参数` 和 `KV/状态字节数` 难以同时与稠密基线完全相等。`triple_alignment` 将算力误差、激活参数比与缓存字节比并列披露，避免隐性不公平优势。

## T0 Micro-CPU 基准等同于大尺度预训练结论吗？

**不是。** 110 个 `T0` / `T0-v2` 运行是在单 CPU 线程合成多任务语料上执行的快速闭环机制检查（用于验证算力准入、数值一致性、训练稳定性、`MDS-6` 六维诊断、`FairnessLedger` 公平门禁与记忆可区分性）；真实集群预训练请通过 `tinyarch-lab train --dataset shards`、`prepare.py` 以及覆盖 `T1-Bridge`（`configs/scaling/t1_bridge.json`，24 单元）、`T2-50B`（`configs/scaling/t2_50b.json`，10 单元）、`T3` `10²⁰` FLOPs（`configs/scaling/t3.json`，16 单元）与 `Fixed-TPP`（`configs/scaling/fixed_tpp_ladder.json`，80 单元）的 130 个开放扩展单元运行并提交审计记录。
