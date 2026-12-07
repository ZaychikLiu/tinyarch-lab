---
title: Parity, Fingerprinting & Audits
description: FP32 chunkwise/recurrent equivalence, per-method source fingerprinting, and post-run cumulative auditing.
---

## Train–Inference Numerical Parity (`tinyarch_lab/optim/parity.py`)

Linear and fast-weight sequence mixers implement both parallel **chunkwise** and step-by-step **recurrent** forward paths. Every benchmarked linear architecture must pass:

1. **`chunk_vs_recurrent` parity**: FP32 max absolute difference **`< 1e-4`** across all depths under `--mode formal` and `python3 -m tinyarch_lab parity` (micro benchmarks run with `n_layers <= 4`; any `--mode research` relaxation is disclosed explicitly).
2. **Teacher-forcing logit parity (`compute_logit_parity`)**: reports conditional `top20_kl`, full-vocabulary coarse lower bound `top20_plus_other_kl` (pooling ranks beyond top-20 into a single tail bucket), `ref_topk_mass`, `topk_overlap`, and margin-bucketed `top1_flip_rate`.
3. **BF16 kernel gold parity (`check_bf16_kernel_gold_parity`)**: compares candidate kernels against an FP32 reference (evaluating both tensors in FP64 during aggregate normalization) on aggregate relative error (`rel_avg`) and elementwise max relative error (`rel_max`) with `eps`-floored denominators.
4. **`batch_invariance` check**: Batched evaluation logits match per-sample sliced execution within tolerance.
5. **Low-precision stress simulation**: Quantifies `bf16` / `mxfp8` / `fp4` rounding and accumulation drift cleanly via `precision.py`.

```bash
python3 -m tinyarch_lab parity --preset stable_gdn2
```

## Source & Config Fingerprinting (`tinyarch_lab/protocol/fingerprint.py`)

- `LMConfig.fingerprint`: deterministic 16-char / 64-char SHA-256 of canonical JSON parameters.
- `method_source_fingerprint(config)`: execution-traced SHA-256 (`sys.settrace`) over the Python modules touched during FakeTensor tracing (including plugin directories under `tinyarch_lab/methods/<name>/`), isolating per-method proofs so unrelated edits do not invalidate untouched presets. Read-only forward probes (`tinyarch_lab/diagnostics/hooks.py`) attach only outside model source files when `collect_telemetry=True` so fingerprints stay bit-identical.

## Post-Run Audit, Forensics & Public Hygiene Gates

- **`python3 -m tinyarch_lab audit-run --run-dir <run_dir> [--output <audit.json>]`**: verifies step monotonicity, token totals, cumulative amortized FLOPs within `<= 2%` of proof, and software/config hashes.
- **`python3 -m tinyarch_lab diagnose-run <run_dir> [--rank N] [--policy default] [--verify-audit]`**: read-only forensics CLI (`tinyarch-lab-run-diagnostics-v1`) that parses live or completed `metrics.jsonl` rows (supporting legacy flat keys, multi-rank telemetry, sparse XLA logging steps, and an interrupted live JSONL tail while rejecting non-finite numbers and corrupted artifacts) without modifying disk outputs; pair with `diagnose_monitor_plan(...)` (`tinyarch_lab/checks/doctor.py`) to pre-audit backend visibility and sync boundaries.
- **`python3 -m tinyarch_lab export-run --run-dir <run_dir> --run-id <id> --title <title> --method-id <method> --audit-path <audit.json> [--tier T0]` / `--check`**: creates immutable run records under `results/runs/` and validates every committed ledger JSON.
- **`python3 -m tinyarch_lab check-public`**: scans tracked repository files for leaked user-home paths, hostnames, credentials, or private terms.
