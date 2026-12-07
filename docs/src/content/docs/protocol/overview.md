---
title: Protocol Overview
description: Fair IsoFLOP admission lifecycle, baseline calibration, dual quality metrics, and scope honesty guarantees.
---

Every benchmark claim in TinyArch Lab passes one reproducible, fail-closed pipeline before any result or comparison chart is exported.

## End-to-End Lifecycle

```text
LMConfig / Plugin ─▶ FakeTensor Cost Audit ─▶ Preflight Calibration (≤1.0%)
                                                      │
  Export / Observatory ◀─ Post-Run Audit (≤2.0%) ◀─ Training + Eval + Parity
```

1. **Frozen Architecture Contract**: Configurations serialize deterministically (`LMConfig.canonical_json()`) and bind to a SHA-256 `config_fingerprint`.
2. **Fail-Closed FLOPs Accounting**: `audit_model_cost()` traces forward and backward execution under PyTorch `FakeTensorMode` via `__torch_dispatch__`. Unrecognized floating-point operators reject admission rather than under-counting.
3. **Pre-Eval Compute Calibration**: `calibrate_to_anchor()` adjusts only free width capacity (`d_ff` for dense FFNs, `moe_expert_dim` for MoE experts, or `d_model` only when specified) **before** inspecting any validation loss.
4. **Preflight & Cumulative Tolerances**:
   - Main IsoFLOP admission: **`1.0%`** preflight FLOPs error, **`2.0%`** cumulative amortized error across executed updates.
   - Single-axis Ablation suites: **`1.5%`** preflight, **`2.0%`** cumulative tolerance.
5. **No Single-Metric Wins (`MDS-6` + `FairnessLedger`)**: Validation loss / BPB is paired with associative recall (`MQAR`), induction accuracy (`Induction`), parameter counts (`Total`, `Active`, `Effective`), KV/recurrent-state bytes (`FP32` recurrent state, `BF16`/`FP16` KV cache), 6-axis `MDS-6` diagnostics (`tinyarch-lab-diag-v1`), and `FairnessLedger` (`tinyarch-lab-fairness-ledger-v1`) anti-circularity, noise-floor, and HPO gating under `T0-v2`.
6. **Honest Tier Separation**: Deterministic CPU mechanism runs are explicitly stamped **`T0 Micro-CPU`** / **`T0-v2`** and are never conflated with formal cluster-scale pretraining or `T3` `10²⁰`-FLOPs scaling plans.
