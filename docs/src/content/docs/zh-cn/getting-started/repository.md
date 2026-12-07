---
title: 仓库目录索引
description: 核心框架、插件、协议、运行时、Gym、检查门禁、配置与前端/文档站点全览。
---

| 路径 | 职责 |
|---|---|
| `microlm_lab/models/` | 五轴 `LMConfig`、`ModularLM`、序列混合器、残差连接、MoE、循环深度、记忆、298 核心预设（含插件共 329 项注册预设）与插件加载器 |
| `microlm_lab/methods/` | 零改动即插即用架构插件（`method.json` 清单 + 9 项钩子；内置 47 个插件） |
| `microlm_lab/protocol/` | 协议版本、`FakeTensorMode` 算力账本、校准、单方法源码指纹、`FairnessLedger`（`microlm-lab-fairness-ledger-v1`）与审计器 |
| `microlm_lab/runtime/` | 站点路径解析、带 SHA-256 校验的原子检查点、JSONL 日志与断点回卷 |
| `microlm_lab/train.py`, `microlm_lab/evaluate.py` | 支持 `cpu`/`ddp`/`fsdp2`/`tpu_xla` 的可断点续训引擎与检查点评估 |
| `microlm_lab/audit_run.py`, `microlm_lab/export_run.py` | 事后累计步数与算力审计器（`microlm-lab-run-audit-v1`）、不可变 `results/` 导出与校验门禁 |
| `microlm_lab/cli/` | 模块化快速启动 CLI（`commands.py`、`helpers.py`、`train_args.py`），`--help`、`list` 与 `plugins` 零 `torch` 预加载 |
| `microlm_lab/diagnostics/` | 四合一机理透镜（`LogitLens`、`TunedLens`、`CodaLens`、`JLens`）、`MonitorSuite`（`moe`、`loop`、`depth_residual`、`mixers`、`precision_rlvr`）、健康规则与 `diagnose-run` |
| `microlm_lab/checks/` | 公开内容防泄露扫描（`public.py`）、配置陷阱诊断（`doctor.py`）、确定性黄金回归（`golden.py`）、变更分类器 |
| `microlm_lab/data/` | 流式混合词元数据集、变长文档边界检查、分词器审计与 `MDS-6`（`microlm-lab-diag-v1`）六维诊断 |
| `microlm_lab/optim/` | 62 种优化器（41 核心 + 21 前沿，含 `Pion`、`MuonH`、`Dion3`）、角色路由、KV/PTQ 低精度模拟、分块与文档边界一致性、14 项健康信号 + 分角色范数遥测与 `SpikeForensicsTracker` |
| `microlm_lab/experiments/` | T0 / T0-v2 微基准（110 默认候选）、24 + 6 组受控消融、45 + 13 项假设验证实验与站点 JSON 导出器 |
| `microlm_lab/scaling/` & `microlm_lab/systems/` | 通用缩放律（`universal.py`）、幂律与数据受限拟合、μP/completeP 迁移、定理 1 时程/批缩放、16 硬件规格、微吞吐（`throughput.py`）、KV 墙、CP/EP/分块 Roofline、P/D、投机解码与 3D+ 并行 |
| `microlm_lab/backends/` & `microlm_lab/posttrain/` | 算子与 TPU 分发层（`kernels.py`、`tpu_kernels.py`）、RLVR/DPO/SimPO/ORPO/OPO、`rsLoRA`/`LoRA+` 与 `Eagle3DraftHead` |
| `microlm_lab/gym/` | 8 工具 MCP/HTTP 受限实验控制器、SQLite `BudgetLedger`、AST 打包与 HMAC 签名 |
| `configs/` | 开放集群规模扩展清单 `configs/scaling/*.json`：`t1_bridge.json`（24 单元）、`t2_50b.json`（10 单元）、`t3.json`（16 单元）、`fixed_tpp_ladder.json`（80 单元）、`t3_looped_r4_moe.json`（7 单元）及 `t3_*.json` 参考配置 |
| `results/` & `evidence/` | 已提交的不可变运行记录、方法卡、Arena 披露档案、算力证明与审计报告 |
| `launch/` | `torchrun` DDP、FSDP2、Accelerate、Slurm 与 `watchdog.sh` 自动重启脚本 |
| `website/` | 基于 Vite + React 19 + Zod 运行时校验的交互式观测台 |
| `docs/` | Astro Starlight 双语文档站与 `docs/scripts/generate.py` 防漂移生成校验器 |
| `tests/` | 覆盖核心模型、协议、运行时、Gym、CLI 与导出契约的 pytest 测试集 |
