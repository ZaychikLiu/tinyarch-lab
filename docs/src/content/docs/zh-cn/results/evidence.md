---
title: 证据链与审计账本
description: 算力证明（evidence/costs）、运行审计（evidence/audits）与 HMAC 签名回执。
---

TinyArch Lab 在 `evidence/` 与 `results/` 中持久保存可机检的审计档案：

- **`evidence/costs/`**：锚点架构与候选架构的 `FakeTensorMode` 算力证明（要求 `unknown_ops` 为空）。
- **`evidence/audits/`**：已提交的基线审计档案（`tinyarch-lab-benchmark-audit-v1`，并配合 `python3 -m tinyarch_lab audit-run` 输出的单次运行 `tinyarch-lab-run-audit-v1` 报告），核对步数单调递增、总 Token 数、累计摊销 FLOPs 误差（`<= 2%`）及指纹匹配情况。
- **`results/arena/`**：符合 `tinyarch-lab-arena-card-v2` 规范的人机协同研究披露卡片（早期纯算力核验卡片兼容 `tinyarch-lab-arena-card-v1`）。
- **`results/tpu_studies/`**：公开开源语料上的 Cloud TPU `2B-token` 实证账本（`v020_tpu_2b_empirical_studies.json`），对应案例拆解见[Cloud TPU 2B 实证案例研究](../tpu-case-studies/)，并保持全部 `130` 项集群扩展单元处于 `status: "open"`。

随时运行以下门禁校验全部已提交账本与公开卫生规范：

```bash
python3 -m tinyarch_lab export-run --check
python3 -m tinyarch_lab check-public
```
