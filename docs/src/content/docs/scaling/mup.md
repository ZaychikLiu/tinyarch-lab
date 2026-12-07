---
title: μP Coordinate Checks
description: Width-invariance verification for Standard Parameterization (SP) vs Maximal Update Parameterization (μP).
---

Hyperparameters tuned at narrower widths (`d=64`) transfer cleanly across widths (`d=64 → 512`) only when layerwise activation RMS, per-step `Δh` RMS, and output logit RMS stay width-invariant (`slope ≈ 0`).

```bash
python3 -m tinyarch_lab mup-check --preset dense_gqa
```

`run_coordinate_check()` (`tinyarch_lab/scaling/mup.py`) sweeps `widths = (64, 128, 256, 512)` by default on deterministic inputs, logs `act_rms`, `delta_h_rms`, and `logit_rms` slopes on log-width axes for both `SP` and `muP`, and verifies variance boundedness. `apply_completep_scaling()` and `verify_hp_transfer_grid()` extend transfer diagnostics jointly across width and depth (`alpha_depth`) while preserving `_tinyarch_role == "gate_1d"` identity matrices such as `talking_heads`.
