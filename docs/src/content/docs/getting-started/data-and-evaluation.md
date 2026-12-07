---
title: Data & Evaluation
description: Synthetic multitask/MQAR/induction benchmarks, shard-isolated data pipelines, BPB accounting, and checkpoint evaluation.
---

TinyArch Lab separates fast deterministic micro diagnostics (`T0`) from local shard-based training and downstream checkpoint evaluation.

## Deterministic T0 Multitask Probes (`tinyarch_lab/experiments/runner.py`)

`make_multitask_dataset(...)` generates deterministic sequences mixing three sub-tasks in one stream so perplexity can never hide retrieval collapse:

- **Background Markov/Autoregressive tokens**: tests base next-token compression (`val_loss` and `val_bpb = val_loss / log(2)`).
- **MQAR (Multi-Query Associative Recall)**: plants key-value pairs early in context and queries a random subset at tail positions.
- **Induction Head Copying**: plants a random 4-token motif mid-sequence and tests exact continuation upon motif repetition.

Held-out validation rows are sampled from disjoint draws so keys/motifs cannot be memorized across splits.

## Shard-Isolated Training Data (`tinyarch_lab/data/pipeline.py`)

When running `tinyarch-lab train --dataset shards --data-dir <dir>`:

- Expected subdirectories: `train/`, `dev/`, and `heldout_val/` containing `.txt`, `.jsonl`, `.bin`, or `.parquet` shards.
- `SplitManager` verifies disjointness by canonical file paths, inodes, and cached SHA-256 content digests—refusing accidental split overlap.
- `ShardDataset` tracks document cursors and residual token buffers via `state_dict()` / `load_state_dict()`, enabling deterministic checkpoint resumption.

## Checkpoint Evaluation CLI (`tinyarch_lab/evaluate.py`)

```bash
python3 -m tinyarch_lab eval --checkpoint runs/example/checkpoints/step-60 --probes
```

Computes validation loss, exact bits-per-byte (`BPB`), and optional `MQAR`, `Induction`, and `NC¹` state-tracking accuracy, emitting sanitized JSON metrics.

## CORE-22, Long-Context, Varlen Packing & Preparation

- **`tinyarch_lab/data/core_eval.py`**: `evaluate_core22` (22 centered tasks, `smoke=True` fast CPU check) and `evaluate_long_context` (`needle_acc`, `causal_bpb`).
- **`tinyarch_lab/data/diagnostics.py`**: `run_mds6_diagnostics` (`tinyarch-lab-diag-v1`), reporting the 6-axis `MDS-6` suite (`recall_needle`, `state_tracking`, `copy_induction`, `long_context_slope`, `tokenizer_audit_bpb`, `spike_forensics`), plus `compare_against_noise_floor`, `evaluate_bpb_and_cdf`, and `audit_tokenizer` (supporting tiktoken / ByteLevel tokenizers).
- **`tinyarch_lab/data/pipeline.py` & `eval.py`**: `pack_sequences_varlen` + `check_doc_boundary_isolation`, `WeightedMixtureDataset` deterministic domain cursor persistence, `paired_clustered_bootstrap`, and `min_k_percent_pp`.
- **`tinyarch_lab/data/prepare.py`**: `prepare_dataset('synthetic' | 'local' | 'climbmix')` producing verified binary shards or manifest-only outputs without unwanted bulk downloads.
