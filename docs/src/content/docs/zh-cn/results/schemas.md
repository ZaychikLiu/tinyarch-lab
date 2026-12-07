---
title: 数据与导出契约（Schemas）
description: benchmark_data.json、research_atlas.json、results/runs/*.json 与 tinyarch-lab-run-audit-v1 / tinyarch-lab-diag-v1 / tinyarch-lab-fairness-ledger-v1 字段说明。
---

观测台所消费的 JSON 载荷位于 `website/src/data/`（`benchmark_data.json`、`research_atlas.json`、`ablations_data.json`、`labs_tracks_data.json`、`scaling_systems_data.json`、`arena_cards.json`、`core_results.json`、`fixed_tpp_ladder.json`、`t1_bridge.json`、`t2_50b.json`、`t3_scaling.json`、`t3_looped_r4_moe.json` 与 `search_index.json`），由 `python3 -m tinyarch_lab export-site` 导出，并在前端通过 Zod（`website/src/lib/schemas.ts`）执行严格运行时校验：

- **`benchmark_data.json`**：严格有限浮点数（`allow_nan=False`），涵盖 `isoflop`（`tier: "T0"` / `"T0-v2"`、110 个默认候选、训练轨迹点、一致性预检、14 项健康信号 + 分角色 Frobenius 范数遥测、双口径 FLOPs、三指标对齐、`MDS-6` 六维诊断与 `FairnessLedger` 状态）、`optimizers`（41 种优化器，含 `Pion`、`MuonH`）、`parity`、`scaling`、`mup`、`systems`（16 套硬件配置）与 `vertical_tracks`（24 组消融位于 `ablations_data.json`，45 项实验室位于 `labs_tracks_data.json`，缩放扩展参考位于 `scaling_systems_data.json` / `fixed_tpp_ladder.json`）。
- **`research_atlas.json` 及集群/Arena 载荷**：包含 298 个导出静态审计预设（含 `tier` 分层；`tinyarch_lab/methods/` 现已注册 47 个插件共 329 项注册预设）、12 个研究域、7 项原则与工程验证规则；开放 `T1-Bridge`、`T2-50B`、`T3` 扩展清单、7 单元 `T3` r=4 循环 MoE 清单（`t3_looped_r4_moe.json`）与 Arena 卡片分别位于 `t1_bridge.json`、`t2_50b.json`、`t3_scaling.json`、`t3_looped_r4_moe.json` 与 `arena_cards.json`。
- **`results/runs/*.json` 及审计/诊断契约**：可通过 `python3 -m tinyarch_lab export-run --check` 校验的不可变运行档案，并配套 `tinyarch-lab-run-audit-v1`（`tinyarch-lab audit-run` 事后审计）、`tinyarch-lab-audit-v1`（预检账本）、`tinyarch-lab-diag-v1`（`MDS-6` 诊断）、`tinyarch-lab-fairness-ledger-v1`（`FairnessLedger` 公平准入）、`tinyarch-lab-universal-fit-v1` 与 `tinyarch-lab-throughput-v1`。
