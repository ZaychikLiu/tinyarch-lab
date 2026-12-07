---
title: Arena 参赛与提交规则
description: 数据隔离、协议保护、公开内容净化与负结果如实报告准则。
---

- 候选搜索只可使用开发诊断集，不得在保留评估集上直接挑参；
- 不得擅自篡改 `tinyarch_lab/protocol/` 容差、基准锚点或历史 `results/` / `evidence/`；
- 提交 PR 前必须通过 `python3 -m tinyarch_lab check-public` 与 `export-run --check`；
- 对表现不及预期的方向须在 `designCaveat` 中如实披露失效条件。
