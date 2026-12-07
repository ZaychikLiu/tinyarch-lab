---
title: Engineering Playbook (31 Rules)
description: Seven core benchmark principles and 31 executable verification & stability rules.
---

## 7 Core Principles

| Stage | Principle | Summary Rule |
|---:|---|---|
| 1 | Memory capacity before perplexity | Pair language loss with recall and induction. |
| 2 | Hybrid recurrent and global attention | Measure retrieval alongside state and KV costs. |
| 3 | Fair sparse and recurrent comparisons | Align compute, parameters, storage, and throughput. |
| 4 | Observe numerical stability | Track logits, entropy, tail loss, and recurrent drift. |
| 5 | Separate optimizer roles | Separate matrix and other parameter updates; check width transfer. |
| 6 | Serving-aware architecture choices | Include bandwidth, communication, state copies, prefill and decode. |
| 7 | Reproducible evidence | Freeze protocols, fingerprint source, and report limitations. |

## 31 Verification Rules

| # | Domain | Failure Mode | Verification Rule |
|---:|---|---|---|
| 1 | Linear / SSM | Perplexity hides memory failures | Always pair language loss with MQAR/phonebook and induction accuracy. |
| 2 | Linear / SSM | Fixed state has finite recall capacity | Report recurrent-state bytes and sweep the number of queried associations. |
| 3 | Linear / SSM | Unstable delta updates | Keep DeltaNet/GDN beta below 2, with a 1.95 ceiling. |
| 4 | Linear / SSM | KDA chunk instability | Use chunk size 16 by default, at most 32, and a -5.0 log-decay floor. |
| 5 | Linear / SSM | Removing key short convolution | Test recall and induction before removing key short convolution. |
| 6 | Sparse Attention | Reference sparsity is not kernel speed | Include indexer overhead and measured wall-clock throughput. |
| 7 | KV-Friendly | MLA normalization breaks absorption assumptions | Check absorption semantics before adding QK normalization to MLA. |
| 8 | MoE Routing | Sparse parameter-count shortcuts | Report total, active, and geometric-mean effective parameters with FLOPs. |
| 9 | MoE Routing | Router precision and balancing drift | Keep routing in FP32 and update auxiliary-free bias after each optimizer step. |
| 10 | Looped Depth | Looped depth counted as independent parameters | Count tied weights once and repeated execution in compute; use square-root residual scaling. |
| 11 | External Memory | Decaying memory tables | Exclude Engram n-gram tables from weight decay. |
| 12 | Residuals | Uncontrolled residual mixing | Monitor residual amplification and validate constrained mixing and normalized depth keys. |
| 13 | Optimizers | Matrix optimizers applied indiscriminately | Route only hidden 2D matrices to Muon/NorMuon/Hyperball; use AdamW for other roles. |
| 14 | Low Precision | Low-precision sensitive arithmetic | Keep RoPE construction, recurrent state/cumsum, A_log, routers, and cross-entropy in FP32. |
| 15 | Diagnostics | Mean loss conceals instability | Track logit maxima, entropy, update/weight RMS, effective rank, load violation, and NLL p99. |
| 16 | Train-Infer Parity | Chunkwise train-infer mismatch | Require canonical FP32 chunk/recurrent max error below 1e-4 and test batch invariance. |
| 17 | Scaling & muP | Hyperparameters transferred without a coordinate check | Compare SP and muP activation/update slopes across widths before claiming transfer. |
| 18 | Low Precision | Sequence-shared V scales leak future tokens | Perturb suffix outliers and require unchanged prefix outputs; use causal V quantization scales. |
| 19 | MoE Routing | Expert-Choice routing leaks suffix capacity | Use causal admission for autoregression; bidirectional DLM context is a separate setting. |
| 20 | Position & Attention | QKVO-RoPE placement changes the operator | Audit rotation placement and train/decode parity, including V/O rotations. |
| 21 | Optimizers | Unmatched angular effective learning rate | Match per-step angular displacement before comparing Hyperball and Muon plus weight decay. |
| 22 | Low Precision | Sparse updates vanish in BF16 | Measure update survival under round-to-nearest and stochastic rounding at matched update norms. |
| 23 | Low Precision | Expert reduction outliers | Compare direct low-precision reduction with a common Hadamard basis across all experts. |
| 24 | Diffusion LM | Mean order log likelihood is not mixture likelihood | Use logsumexp over exact reveal orders and report the Jensen gap. |
| 25 | RLVR | RL rollout and training distributions differ | Measure actual sampling likelihood ratios and compare TIS and sequence-level correction. |
| 26 | Linear / SSM | ShortConv loses key/value alignment | Compare Q-only, K+V, tied K/V, and dynamic convolution on recall and K/V correlation. |
| 27 | Linear / SSM | Hybrid layers compete for local loss | Report global retrieval and local language loss under full-attention LR and linear-layer throttle controls. |
| 28 | Protocol | Evaluation-driven compute matching | Calibrate costs before evaluation; enforce 1% preflight and 2% cumulative FLOPs tolerances. |
| 29 | Linear / SSM | Asymmetric erase and unconstrained writes can amplify state norms | Use normalized symmetric erase with beta below 2 and decay-constrained writes; check the O(sqrt(T)) bound for bounded inputs and FP32 chunk/recurrent parity. |
| 30 | Depth & Serving | Token-level early exits do not guarantee batched GPU savings | Compare static training-time carving followed by pruning against the batch bottleneck E[max_i tau_i]; report useful-token utilization and measured throughput. |
| 31 | Tokenizer Benchmarks | Pretokenization mismatch and int32 pair-count overflow distort comparisons | Align normalization and pretokenization before comparing compression; use int64 pair counters and verify counts above 2**31 - 1. |
