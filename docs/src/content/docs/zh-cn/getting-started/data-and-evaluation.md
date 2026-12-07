---
title: 数据管线与评估
description: 确定性多任务/MQAR/归纳头探针、分片隔离检查、BPB 口径与检查点评估。
---

TinyArch Lab 将快速确定性微诊断（`T0`）与基于真实文件分片的训练/验证严格分离。

## 确定性多任务微基准探针（`tinyarch_lab/experiments/runner.py`）

`make_multitask_dataset(...)` 在同一条序列中联合嵌入三类任务，避免只看语言模型困惑度掩盖记忆能力退化：

- **背景自回归序列**：统计 `val_loss` 与字节归一化 `val_bpb = val_loss / log(2)`；
- **MQAR 多查询联想记忆**：在上下文前段写入键值对并于末尾随机检索；
- **Induction Head 归纳复现**：在上下文中段嵌入随机多词元模式并在尾部测试上下文延续复制。

## 分片隔离数据管线（`tinyarch_lab/data/pipeline.py`）

使用 `tinyarch-lab train --dataset shards --data-dir <dir>` 时：

- 在 `--data-dir` 下按 `train/`、`dev/`、`heldout_val/` 组织分片文件（支持 `.txt`、`.jsonl`、`.bin`、`.parquet`）；
- `SplitManager` 基于规范路径、inode 与缓存 SHA-256 校验，禁止任何集合间重叠或镜像文件；
- `ShardDataset` 支持通过 `state_dict()` / `load_state_dict()` 保存并精确恢复文档游标。

## 检查点评估 CLI（`tinyarch_lab/evaluate.py`）

```bash
python3 -m tinyarch_lab eval --checkpoint runs/example/checkpoints/step-60 --probes
```

## CORE-22、长上下文评测、变长打包与数据准备

- **`tinyarch_lab/data/core_eval.py`**：`evaluate_core22`（22 项中心化任务，支持 `smoke=True`）与 `evaluate_long_context`（`needle_acc`、`causal_bpb`）。
- **`tinyarch_lab/data/diagnostics.py`**：`run_mds6_diagnostics`（`tinyarch-lab-diag-v1`）执行 6 维 `MDS-6` 诊断（`recall_needle`、`state_tracking`、`copy_induction`、`long_context_slope`、`tokenizer_audit_bpb`、`spike_forensics`），并提供 `compare_against_noise_floor`、`evaluate_bpb_and_cdf` 与兼容 tiktoken/ByteLevel 的 `audit_tokenizer`。
- **`tinyarch_lab/data/pipeline.py` 与 `eval.py`**：`pack_sequences_varlen` + `check_doc_boundary_isolation`（文档边界零泄露校验）、`WeightedMixtureDataset`（支持精确断点恢复）、`paired_clustered_bootstrap` 与 `min_k_percent_pp`。
- **`tinyarch_lab/data/prepare.py`**：`prepare_dataset('synthetic' | 'local' | 'climbmix')`，本地校验分片或仅导出固定版本清单而不盲目触发大文件下载。
