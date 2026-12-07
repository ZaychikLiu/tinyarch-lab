---
title: Vertical Tracks (DLM · RLVR · Post-Training · Inference)
description: Deterministic micro probes for diffusion language models, RLVR parity stability, PEFT/merging, and decoding.
---

Beyond causal pretraining comparisons, `tinyarch_lab` ships focused diagnostic modules examining training objectives, post-training methods, and inference schemes.

## Diffusion Language Models (`tinyarch_lab/dlm/diffusion.py`)

`run_dlm_vs_ar_multiepoch(...)` compares autoregressive next-token cross-entropy, masked diffusion (`mdm`), and block-diffusion losses across repeated data epochs, illustrating data-constrained implicit regularization and causal-vs-bidirectional tradeoffs.

```bash
python3 -m tinyarch_lab dlm-demo --fast
```

## RLVR Train–Infer Parity (`tinyarch_lab/rl/{algorithms,trainer}.py`)

Supports verifiable-reward & preference policy optimization: `grpo`, `dapo`, `reinforce_pp`, `rloo`, `maxrl`, `gspo`, `cispo`, `sapo`, `reinforce_zero`, `vimco`, `opo_loss`, `decoupled_gae`, `dpo_loss`, `simpo_loss`, `orpo_loss`, and `implicit_prm_loss`, plus token-level Importance Sampling (`TIS`), mismatch noise injection (`--mismatch-noise`), `opo_length_weighted_baseline`, and `length_penalty_reward`.

```bash
python3 -m tinyarch_lab rl-demo --algorithm grpo --mismatch-noise 0.6
```

## Post-Training & Inference Utilities

- **Post-Training (`tinyarch_lab/posttrain/peft_distill_merge.py`)**: low-rank & orthogonal PEFT (`LoRA`, `rsLoRA`, `DoRA`, `LoRA+`, `NoRA`, `PISSA`, `OFT`), distillation (`OPD`, `sampled_opd_advantage_loss`, `generalized_jsd_loss`, `tail_sft_loss`), and WSM checkpoint merging (`tinyarch-lab merge-checkpoints`).
- **Inference (`tinyarch_lab/inference/decoding.py`)**: `Eagle3DraftHead` TTT unroll + `tree_speculative_verify`, `BoundedPrefixCacheSimulator`, Jacobi parallel decoding, and verification helpers wired into `python3 -m tinyarch_lab generate`.
