---
title: Arena 总览
description: 将自主架构探索与协议裁决彻底隔离的治理架构。
---

TinyArch Lab Arena 与签名研究 Gym（Signed Research Gym）将假设生成与协议验证彻底分离：

1. **预算公平分配**：Agent 探索消耗 SQLite `BudgetLedger` 中登记的 FLOPs 配额；失败或超时作业照常扣减，绝不退回。
2. **评测协议隔离**：评测固件（fixtures）与审计钩子独立于候选插件包之外，确保模型无法修改评分代码或协议容差。
3. **透明披露规范**：每张 `results/arena/*.json` 卡片公开标注人类参与等级 `L0–L3`、使用的模型/Agent 框架栈、消耗预算与显式局限边界。
4. **不可篡改回执**：经过签名的 `tinyarch-lab-gym-evidence-v1` 载荷通过 HMAC-SHA256 将候选代码 SHA-256、`config_fingerprint` 与验证门控绑定存证。
