---
title: 修改共享核心代码规范
description: 变更协议、公共外壳与历史账本目录下的防护准则。
---

涉及 `tinyarch_lab/protocol/`、`tinyarch_lab/train.py`、`tinyarch_lab/runtime/`、`configs/scaling/t3.json`、`results/` 与 `evidence/` 的改动影响全库跨架构可比性：

1. 修改前需先提交 Issue 说明影响范围；
2. 禁止放松容差（预检 `1%` / 消融 `1.5%` / 累计 `2%`）或篡改锚点随机种子；
3. 必须同步运行 `tinyarch_lab.checks.golden` 与 `tinyarch-lab export-run --check`；
4. 历史 `results/` 与 `evidence/` 目录遵循只增不改原则。
