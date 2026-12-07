---
title: 认领规模扩展研究单元
description: 认领 configs/scaling/*.json 开放单元并提交经过审计结果的工作流。
---

1. 通过 **`Claim a Scaling Cell`** Issue 模板（`.github/ISSUE_TEMPLATE/scaling_cell.yml`）声明拟执行的开放 `cell_id`（对应 `configs/scaling/t1_bridge.json`、`t2_50b.json`、`t3.json` 或 `fixed_tpp_ladder.json`）。
2. 固定数据集校验摘要与机器存储配置 `site.local.json`。
3. 通过 `launch/train_ddp.sh` 或 `launch/train_fsdp2.sh` 以 `--mode formal` 完成训练。
4. 运行 `python3 -m tinyarch_lab audit-run <run_dir>` 与 `python3 -m tinyarch_lab check-public` 并提交 PR。
