---
title: 垂直赛道（DLM · RLVR · 后训练 · 推理）
description: 扩散语言模型、RLVR 训推一致性、低秩微调蒸馏与投机/并行解码诊断工具。
---

## 扩散语言模型（`tinyarch_lab/dlm/diffusion.py`）

`run_dlm_vs_ar_multiepoch(...)` 在相同有限语料上对照自回归 `AR`、掩码扩散 `MDM` 与块扩散 `Block Diffusion` 的多轮训练表现，量化随机掩码的隐式正则效果。

```bash
python3 -m tinyarch_lab dlm-demo --fast
```

## RLVR 训推一致性（`tinyarch_lab/rl/{algorithms,trainer}.py`）

内置多种可验证奖励与偏好对齐策略目标：`grpo`、`dapo`、`reinforce_pp`、`rloo`、`maxrl`、`gspo`、`cispo`、`sapo`、`reinforce_zero`、`vimco`、`opo_loss`、`decoupled_gae`、`dpo_loss`、`simpo_loss`、`orpo_loss` 与 `implicit_prm_loss`，并支持重要度采样校正（`TIS`）、分布偏移噪声注入（`--mismatch-noise`）以及 `opo_length_weighted_baseline`。

```bash
python3 -m tinyarch_lab rl-demo --algorithm grpo --mismatch-noise 0.6
```

## 后训练合并与加速解码

- **后训练（`tinyarch_lab/posttrain/peft_distill_merge.py`）**：提供 `LoRA`/`rsLoRA`/`DoRA`/`LoRA+`、`NoRA`、`PISSA`、`OFT`，在线/采样蒸馏与尾部 SFT（`OPD`、`sampled_opd_advantage_loss`、`generalized_jsd_loss`、`tail_sft_loss`），以及 WSM 权重合并（`tinyarch-lab merge-checkpoints`）。
- **推理加速（`tinyarch_lab/inference/decoding.py`）**：提供 `Eagle3DraftHead` 多步预测、`tree_speculative_verify`、`BoundedPrefixCacheSimulator` 与 Jacobi 并行解码工具，并与 `tinyarch-lab generate` 集成。
