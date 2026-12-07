---
title: Protocol Versions
description: Registered protocol specifications (T0 micro through T3 scaling) and SHA-256 fingerprinting.
---

Protocol contracts are defined in `tinyarch_lab/protocol/spec.py`. Each `Protocol` dataclass binds to a deterministic SHA-256 `protocol_fingerprint`.

## Registered Specifications

| Protocol ID | Tier / Intent | Seq Len | Vocab | Global Batch Tokens | Optimizer | LR Schedule | Precision | Current Status |
|---|---|---:|---:|---:|---|---|---|---|
| `local-micro-v1` | `T0` local & Gym micro validation | 128 | 256 | 1,024 | `muon_hybrid` | `constant` | `fp32` | Active (CPU / Gym) |
| `lab-mps-v1` | `T1` workstation dev exploration | 512 | 4,096 | 4,096 | `muon_hybrid` | `constant` | `fp32` | Dev recipe (`tinyarch-lab train`) |
| `scaling-ladder-v1` | `T0` synthetic multi-width check | 512 | 4,096 | 4,096 | `muon_hybrid` | `constant` | `fp32` | Active diagnostic |
| `longctx-32k-v1` | `T2` long-context recall spec | 32,768 | 4,096 | 32,768 | `muon_hybrid` | `constant` | `bf16` | Requires CUDA + shard data |
| `longctx-32k-batch-v1` | `T2` long-context large-batch spec | 32,768 | 4,096 | 131,072 | `muon_hybrid` | `constant` | `bf16` | Requires CUDA + shard data |
| `formal-50b-v1` | `T2` full-scale comparison budget | 2,048 | 50,304 | 524,288 | `muon_hybrid` | `constant` | `bf16` | Open / cluster compute |
| `tinyarch-reference-50b-v1` | `T2` 49.152B-token alignment | 2,048 | 32,768 | 1,048,576 | `muon_hybrid` | `constant` | `bf16` | Open cells (`configs/scaling/t2_50b.json`) |
| `tinyarch-scale-2k-v1` | `T3` `10²⁰`-FLOPs 2K scaling ladder | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `constant` | `bf16` | Open cells (`configs/scaling/t3.json`) |
| `t3-isoflop-v1` | `T3` IsoFLOP cosine protocol | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `cosine` | `bf16` | Registered in `spec.py` |
| `t1-bridge-real-corpus-v1` | `T1-Bridge` real-corpus 20× active TPP | 2,048 | 32,768 | 262,144 | `muon_hybrid` | `cosine` | `bf16` | Open cells (`configs/scaling/t1_bridge.json`) |
| `fixed-tpp-20-v1` | `Fixed-TPP` 20× active-param ladder | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `cosine` | `bf16` | Open cells (`configs/scaling/fixed_tpp_ladder.json`) |
| `fixed-tpp-100-v1` | `Fixed-TPP` 100× active-param ladder | 2,048 | 32,768 | 524,288 | `muon_hybrid` | `wsd_linear` | `bf16` | Open cells (`configs/scaling/fixed_tpp_ladder.json`) |

Note: `Protocol` defaults `lr_schedule` to `constant` in `tinyarch_lab/protocol/spec.py`, while `t3-isoflop-v1` / `t1-bridge-real-corpus-v1` / `fixed-tpp-20-v1` set `cosine` and `fixed-tpp-100-v1` sets `wsd_linear`. Standalone `tinyarch-lab train` defaults to `cosine` and supports all 11 schedules (`cosine`, `wsd`, `wsd_cosine`, `wsd_linear`, `wsd_1sqrt`, `constant`, `air`, `variational_wn`, `reciprocal_wd`, `adam_elr`, `scheduleless`).

## Cumulative Weight-Decay Exposure

TinyArch Lab tracks effective weight decay across schedule steps via `cumulative_decay_exposure(lrs, weight_decay)`, guaranteeing that comparisons across learning rates and warmup shapes log actual parameter shrinkage exposure alongside `weight_decay`.
