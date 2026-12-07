---
title: 协议总览
description: 等算力准入流水线、预先宽/深校准、双指标汇报与层级诚实边界。
---

TinyArch Lab 中的每项基准对比在导出前都必须通过同一条闭环确定性流水线：

## 完整流程

```text
LMConfig / 插件 ─▶ FakeTensor 算力核验 ─▶ 评估前算力校准 (≤1.0%)
                                                │
  不可变导出 / 观测台 ◀─ 事后累计核验 (≤2.0%) ◀─ 训练 + 评估 + 一致性检验
```

1. **配置冻结与哈希绑定**，通过 `LMConfig.canonical_json()` 计算不可变 SHA-256 `config_fingerprint`。
2. **闭环算力核算**，`audit_model_cost()` 在 PyTorch `FakeTensorMode` 下拦截 ATen 算子；一旦出现未知浮点算子（`unknown_ops` 非空）立即拒绝准入。
3. **预先校准**，在见到任何验证集 Loss 之前仅微调自由前馈/专家宽度，使前向+反向+优化器摊销 FLOPs 对齐锚点。
4. **严格容差**，
   - IsoFLOP 主对比，预检 **`<= 1.0%`**，运行结束后累计摊销误差 **`<= 2.0%`**；
   - 单变量消融实验，预检 **`<= 1.5%`**，累计 **`<= 2.0%`**。
5. **拒绝单一困惑度对比（`MDS-6` + `FairnessLedger`）**，同时报告 `Val BPB`、`MQAR`、`Induction`、总/激活/有效参数量与 KV/状态字节占用；`T0-v2` 进一步强制要求 6 维 `MDS-6` 诊断（`tinyarch-lab-diag-v1`）及反循环论证、噪声底限、对齐与 HPO 公平门禁（`FairnessLedger` / `tinyarch-lab-fairness-ledger-v1`）。
6. **层级诚实隔离**，单 CPU 线程合成微基准明确标记为 **`T0 Micro-CPU`** / **`T0-v2`**，不与集群预训练或 **`T3`** 10²⁰ FLOPs 计划混为一谈。
