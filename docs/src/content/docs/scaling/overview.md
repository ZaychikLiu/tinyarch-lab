---
title: Scaling Overview
description: Separating T0 synthetic width-scaling checks, completeP/μP diagnostics, data-constrained fits, and open T1-Bridge, T2-50B, T3 & Fixed-TPP scaling cells.
---

TinyArch Lab separates synthetic CPU scaling checks from empirical cluster scaling plans so synthetic runs are never confused with large-scale pretraining results.

## Tier Comparison

| Tier | Config / Module | Cells / Runs | Scale & Budget | Status |
|---|---|---:|---|---|
| **T0 / T0-v2 Micro-CPU** | `tinyarch_lab/scaling/isoflop.py` | 110 runs | Synthetic byte-token widths (`48–128`) | Completed (mechanism-only) |
| **T1-Bridge** | `configs/scaling/t1_bridge.json` | 24 cells | Multi-rung bridge (`B200` target) | `open` |
| **T2-50B** | `configs/scaling/t2_50b.json` | 10 cells | `tinyarch-reference-50b-v1` (50B tokens) | `open` |
| **T3** | `configs/scaling/t3.json` | 16 cells | `tinyarch-scale-2k-v1` (`10²⁰` FLOPs, 2K ctx) | `open` |
| **Fixed-TPP Ladder** | `configs/scaling/fixed_tpp_ladder.json` | 80 cells | `125M–2.5B`, `TPP=20` & `TPP=100` | `open` |

## 1. T0 Synthetic Width-Scaling & CompleteP/μP

- Compares model families at matched FLOPs **within each width** across compact widths (`48, 64, 96, 128`) (`scaling-ladder-v1`).
- Fits Chinchilla power-law coefficients (`E, A, B, α, β`), data-constrained repeated-token laws (`fit_data_constrained_law`, `effective_repeated_tokens`), gradient-noise batch/LR scaling (`batch_lr.py`), and verifies monotonic convergence (`verify_scaling_ladder()`).
- Evaluates SP vs μP vs CompleteP (`apply_completep_scaling`, `verify_hp_transfer_grid`) across width and depth (`python3 -m tinyarch_lab mup-check`).

## 2. Open T1-Bridge, T2-50B & T3 Matrices

- `T1-Bridge` (`configs/scaling/t1_bridge.json`, 24 cells), `T2-50B` (`configs/scaling/t2_50b.json`, 10 cells, `tinyarch-reference-50b-v1`), and `T3` (`configs/scaling/t3.json`, 16 cells, `tinyarch-scale-2k-v1`).
- All 50 cells across these matrices remain strictly **`open`** for reproducible cluster contributions rather than synthetic estimates.

## 3. Universal Scaling Law & Open Fixed-TPP Ladder

- Fits closed-form trajectory collapse `Φ(x)` (`fit_universal_collapse`, `fit_universal_scaling_law`) and 20% prefix early-stop forecasts (`predict_early_stop_trajectory`) alongside Theorem-1 `sqrt_t` / `completep` horizon scaling (`scale_lr_wd_for_batch_and_horizon` preserving `η · λ · T`).
- Enforces `scale_regime_guard` (`>= 10M` params, `>= 10` TPP, explicit decay phase — constant LR is flagged non-collapsible and T0 micro-CPU runs are NEVER extrapolated to cluster predictions).
- `configs/scaling/fixed_tpp_ladder.json` defines 80 open cells across `TPP=20 (cosine)` and `TPP=100 (wsd_linear)` (`125M / 350M / 1B / 2.5B`), all strictly badged **`open`** (`val_loss = null`, `core_score = null`).
