---
title: Distributed Training & Backends
description: Configure site paths, run DDP/FSDP2/TPU/XLA backends, and recover cleanly from preemption via watchdog scripts.
---

## Site Path Configuration (`site.example.json`)

Copy `site.example.json` to `site.local.json` (gitignored) to route persistent storage, Hugging Face cache, Triton/Inductor caches, and outputs:

```bash
cp site.example.json site.local.json
python3 -m tinyarch_lab train --preset dense_gqa --site-config site.local.json --output runs/local
```

Precedence: **CLI flags > `--site-config` > `TINYARCH_LAB_*` env vars > defaults**.

## Backends (`tinyarch-lab train --backend`)

| Backend | Launcher | Checkpointing & State |
|---|---|---|
| `cpu` | `python3 -m tinyarch_lab train` | Deterministic single-thread CPU, atomic `.pt` + JSONL ledger |
| `ddp` | `launch/train_ddp.sh` (`torchrun`) | Supports CPU & CUDA, intermediate `no_sync()`, `all_reduce` validation, per-rank RNG/data cursor state |
| `fsdp2` | `launch/train_fsdp2.sh` | CUDA PyTorch FSDP2 (`apply_fsdp2`), saves shared DCP shards plus per-rank state (preserve complete rank+shared archive set; consolidate to full weights before `--init-from`) |
| `tpu_xla` | `tinyarch_lab/backends/tpu_xla.py` | SPMD controller + optional `torch-xla` tensor sharding |

## Watchdog & Resume Safety

`launch/watchdog.sh` automatically restarts transient failures with `--resume auto`, while halting immediately on graceful wall-budget exits (`exit code 3` after saving an atomic checkpoint). `tinyarch_lab/runtime/checkpoint.py` verifies `model_hash`, `protocol_hash`, `mode`, step count, and SHA-256 digests before rewinding `metrics.jsonl`. For Stage-2 context transfer, `load_weights_for_transfer` (or `tinyarch-lab train --init-from`) permits audited `seq_len`/`rope_base`/`yarn_scale` deltas while rejecting hidden structural mismatches.

## Attention & TPU Kernel Dispatchers (`tinyarch_lab/backends/`)

- **`tinyarch_lab/backends/kernels.py`**: `detect_kernel_capabilities()`, `dispatch_attention` (rectangular `t_q != t_k` causal parity, `FakeTensorMode`-safe reference fallback), and `dispatch_sparse_attention_hook` (30 linear mixer kernel mappings in `FLA_TRITON_MAP` across the 51 registered linear mixers, plus 12 sparse `FlexAttention` hooks in `SPARSE_FLEX_MIXERS`).
- **`tinyarch_lab/backends/tpu_kernels.py`**: `tpu_splash_attention` (rectangular causal parity) and `pad_to_xla_bucket` for static XLA shapes.

## Opt-In Execution Speedups & Megatron-Core Bridge

- **`--speedups {none,exact,fast}` (`tinyarch_lab/backends/speedups.py`)**: `--speedups exact` activates bounded single-step `AsyncBatchPrefetcher` + pinned memory without changing checkpoint cursors or FP32/BF16 numerical outputs (`--mode formal` permits `none` and `exact` only, rejecting `fast`). Verify parity with `python3 -m tinyarch_lab check-speedups --preset dense_gqa --mode exact`.
- **`tinyarch-lab megatron-export` (`tinyarch_lab/scaling/megatron_bridge.py`)**: Validates `TP`/`PP`/`EP`/`CP` divisibility and exports a pure-Python `TransformerConfig` + `pretrain_gpt.py` CLI recipe (`native_core` vs `requires_custom_layer_spec` for custom linear/looped/residual hooks).
- **Multi-node scaling scripts (`launch/scaling/`)**: `node.sh`, `benchmark.sh`, and `s3_sync.sh` launch multi-node `T2-50B`/`T3` FSDP2 jobs and sync atomic checkpoints safely.
