---
title: T3 Scaling Protocol (10²⁰ FLOPs)
description: Machine-readable scaling matrix across Dense, MoE, KDA-DSA Hybrid, and Looped Transformer families.
---

The canonical manifest lives at `configs/scaling/t3.json` under protocol **`tinyarch-scale-2k-v1`**.

## Matrix Geometry

- **Compute budget**: `1.0 × 10²⁰` training FLOPs per cell
- **Context length**: `2,048` tokens · **Head dimension**: `128`
- **Depths**: `L16`, `L20`, `L28`, `L32` (`d_model = 64 × n_layers` → `1024, 1280, 1792, 2048`)
- **Families**:
  - `dense` (`Dense GQA`)
  - `moe` (`MoE + ReLU²`; expert widths and capacity require preflight calibration)
  - `kda-dsa` (`3:1 KDA + DSA Sparse Hybrid + MoE`)
  - `looped` (`Looped Shared-Depth + MoE`)

## Progressive Forecast Tiers (`T3 → T4 → T5 → C200`)

1. **T3** fits baseline iso-compute behavior across the open cells.
2. **T4** refines cross-depth power-law parameters.
3. **T5** evaluates pre-registered scaling forecasts before observing T5 outcomes.
4. **C200** tests blind held-out predictions frozen prior to execution.

The cells are planned architecture bindings with `pending_preflight` calibration status. Hardware budgets are planning estimates and exclude evaluation, retries and idle time. No cell should be presented as a completed cluster measurement.
