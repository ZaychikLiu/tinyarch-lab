---
title: Claim a Scaling Cell
description: Workflow for preregistering and contributing an audited T1-Bridge, T2-50B, T3, or Fixed-TPP scaling cell result.
---

1. Open the **`Claim a Scaling Cell`** issue form (`.github/ISSUE_TEMPLATE/scaling_cell.yml`) naming an open `cell_id` from `configs/scaling/*.json` (`t1_bridge.json`, `t2_50b.json`, `t3.json`, or `fixed_tpp_ladder.json`).
2. Pin dataset shards (`tinyarch_lab/data/pipeline.py` disjoint splits) and site configuration (`site.local.json`).
3. Run distributed training via `launch/train_ddp.sh` or `launch/train_fsdp2.sh` under `--mode formal`.
4. Verify the run directory with `python3 -m tinyarch_lab audit-run <run_dir>` and submit an immutable PR with the sanitized audit and result JSON (`python3 -m tinyarch_lab check-public`).
