---
title: 人类参与度与披露规范
description: L0–L3 人类参与度分级与 tinyarch-lab-arena-card-v2 JSON 规范。
---

`results/arena/*.json` 中的每条实测记录均遵循 `/tinyarch-lab/docs/arena/card.template.json`（`tinyarch-lab-arena-card-v2`，早期纯算力核验条目保留 `tinyarch-lab-arena-card-v1`）。

## 人类参与度分级（`L0`–`L3`）

| 层级 | 含义 |
|---|---|
| `L0` | 仅给初始任务提示后零人工干预，全自主探索与校验 |
| `L1` | 人类仅撰写任务与约束说明，候选架构由 Agent 独立提出 |
| `L2` | 人机协同多轮审查假设、修改超参或调试错误 |
| `L3` | 人工直接编写代码，或历史工作未能完整记录归属与资源来源 |

具体示例可参阅 `results/arena/attnres_canon.json` 与 `results/arena/loop_urm.json`，也可在观测台 `#arena` 面板中交互式检查。
