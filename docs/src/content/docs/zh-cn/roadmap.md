---
title: 路线图
description: 从 T0 微型 CPU 验证实验台、零改动插件隔离执行走向开放多机扩展单元的公开路线图。
---

- **当前版本（`v0.2.0`）**：
  - **深度残差缩放、轻量按轮解绑与 Splash `head_dim=64`**：为 `AttnResAggregator` / `DepthResidualAggregator` 新增点积缩放 `attnres_scale_sqrt_d`，新增 `loop_untied_attn` 插件（内置插件增至 `48` 个 / 共 `330` 项注册预设），并为 `tpu_splash_attention` 新增 `head_dim=64 -> 128` 补齐与原始维度缩放。
  - **公开 Cloud TPU `2B-token` 实证案例（`results/tpu_studies/`）**：补充跨越五套公开开源语料（`FineWeb-Edu`、`Dolma 3`、`ClimbMix`、`DCLM`、`Atlantic-CC v1.0`）的受控机制实证与 6 域分层探针，同时保持全部 `130` 项集群扩展单元处于 `status: "open"`。
- **首个公开基座（`v0.1.0`）**：
  - **五轴可组合架构实验台**：覆盖 `mixer`、`pe`、`residual`、`norm` 与 `ffn`/`moe` 的 298 个核心预设、47 个清单驱动方法插件（`tinyarch_lab/methods/`）、PEP 621 第三方入口发现（`tinyarch_lab.methods` 及 `examples/external_plugin_template/`）、62 种注册优化器与 16 套解析加速器 Roofline 规格。
  - **等算力对齐与数值门禁协议**：SHA-256 `LMConfig` 规范化指纹、训练前 `FakeTensorMode` 算力准入（`1%` / `1.5%` / `2%` 容差）、FP32/FP64 分块-递归等价核验、反向 Jacobian 因果性校验、不可变 `FairnessLedger` 账本导出、`MDS-6` 机理诊断、多类可读探针与 `MonitorSuite`、24 组核心 + 6 组扩展受控消融，以及 45 项确定性 CPU 验证实验。
  - **互操作、签名 Gym 与文档**：`safetensors` / `weights_only=True` 安全序列化（`ModularLM.save_pretrained` / `from_pretrained`）、确定性 `ModularLM.generate(...)`、零强依赖 `TinyArchEvalAdapter`（兼容 `lm-evaluation-harness`）与 HuggingFace 配置导出、非 root 签名研究 Gym（8 工具 MCP/HTTP）、可运行 `examples/`（`01..06`）、`benchmarks/`、双语 Starlight 文档（`/docs/`）与 Zod 强校验交互式 Web 实验台。
- **下一步里程碑（`v0.2+`）**：
  - 协同社区逐单元推进 `T1-Bridge`、`T2-50B` 与 `T3` `10²⁰` FLOPs 开放单元（`status: "open"`）的多机 GPU/TPU 实测，严禁从 `T0-v2` 微基准外推；
  - 扩展可选高性能 CUDA/Triton/TPU 融合内核并保持 FP64/FP32 严格精度等价；
  - 在 `evidence/forecasts/` 开展事前预注册的跨尺度缩放外推预测检验。
