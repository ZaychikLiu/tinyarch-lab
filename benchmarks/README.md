# TinyArch Lab Reproducible Benchmark Harness

Micro-throughput, context-scaling, and `torch.compile` parity scripts inspired by
production serving and pretraining harnesses (**vLLM**, **SGLang**, **TorchTitan**).

> **Scope Caveat**: CPU runs measure reference-kernel latency, Python heap peak,
> and exact `FakeTensorMode` / `meta` FLOPs and state bytes. Cluster wallclock
> speedups require CUDA/TPU runners with optional kernels enabled.

| Script | Purpose | Fast Local Run |
|---|---|---|
| [`bench_architectures.py`](bench_architectures.py) | Cross-family prefill + backward tokens/s, distribution stats, GFLOP/s & peak memory | `OMP_NUM_THREADS=1 python3 benchmarks/bench_architectures.py --fast` |
| [`bench_context_scaling.py`](bench_context_scaling.py) | Sequence-length sweep contrasting `O(T)` KV growth vs `O(1)` recurrent state | `OMP_NUM_THREADS=1 python3 benchmarks/bench_context_scaling.py --fast` |
| [`bench_compile_parity.py`](bench_compile_parity.py) | Eager vs `torch.compile` forward/backward parity, `graph_breaks`, and latency check | `OMP_NUM_THREADS=1 python3 benchmarks/bench_compile_parity.py --fast` |

## CLI Options & Output Schemas

### 1. `bench_architectures.py` (`tinyarch-lab-bench-architectures-v1`)
- **Flags**: `--presets ...`, `--batch-size`, `--seq-len`, `--warmup`, `--steps`, `--no-backward`, `--include-kv-decode`, `--device`, `--seed`, `--fast`, `--markdown`, `--csv`, `--output <path>`.
- **Top-level fields**: `schema`, `environment` (`python`, `platform`, `torch`, `omp_num_threads`, `cuda_available`, `mps_available`, `device_requested`), `device`, `seed`, `results`.
- **Per-row fields** (`tinyarch-lab-throughput-v1`): `preset`, `config_fingerprint`, `device`, `batch_size`, `seq_len`, `tokens_per_step`, `params_total`, `params_active`, `audited_flops_per_token`, `forward_flops_per_token`, `train_forward_flops_per_token`, `backward_flops_per_token`, `audit_basis`, `prefill_elapsed_s`, `prefill_tok_s`, `median_ms`, `p95_ms`, `std_ms`, `prefill_median_ms`, `prefill_p95_ms`, `prefill_std_ms`, `achieved_gflops_s`, `forward_backward_elapsed_s`, `forward_backward_tok_s`, `forward_backward_median_ms`, `forward_backward_p95_ms`, `forward_backward_std_ms`, `achieved_train_gflops_s`, `decode_supported`, `decode_mode`, `decode_steps`, `decode_elapsed_s`, `decode_tok_s`, `decode_median_ms_per_tok`, `memory_scope`, `peak_memory_bytes`, `peak_memory_mb`, `python_heap_peak_mb`.

### 2. `bench_context_scaling.py` (`tinyarch-lab-bench-context-scaling-v1`)
- **Flags**: `--presets ...`, `--lengths ...`, `--batch-size`, `--warmup`, `--steps`, `--device`, `--seed`, `--fast`.
- **Top-level fields**: `schema`, `environment`, `device`, `seed`, `warmup`, `steps`, `presets`, `lengths`, `rows`.
- **Per-row fields**: `preset`, `seq_len`, `prefill_ms`, `median_ms`, `p95_ms`, `std_ms`, `tok_per_s`, `flops_per_token`, `kv_bytes_per_token`, `kv_or_state_bytes_per_token`, `total_kv_bytes_at_seq_len`, `recurrent_state_bytes`, `scaling_regime` (`O(T)_kv_cache`, `O(1)_state`, or `hybrid_kv_and_state`).

### 3. `bench_compile_parity.py` (`tinyarch-lab-bench-compile-parity-v1`)
- **Flags**: `--presets ...`, `--backend`, `--seq-len`, `--warmup`, `--steps`, `--device`, `--seed`, `--fullgraph`, `--with-backward` / `--no-backward`, `--allow-compile-skip` / `--strict`, `--fast`.
- **Exit status**: Exits with code `1` whenever `report["passed"]` is `False` (or on unhandled model/runtime bugs).
- **Top-level fields**: `schema`, `passed`, `backend`, `fullgraph`, `with_backward`, `allow_compile_skip`, `warmup`, `steps`, `device`, `environment`, `rows`.
- **Per-row fields**: `preset`, `status` (`passed` | `failed` | `skipped`), `backend`, `fullgraph`, `with_backward`, `warmup`, `steps`, `eager_ms`, `eager_median_ms`, `eager_p95_ms`, `eager_std_ms`, `compiled_ms`, `compiled_median_ms`, `compiled_p95_ms`, `compiled_std_ms`, `graph_breaks`, `max_abs_diff`, `backward_eager_median_ms`, `backward_compiled_median_ms`, `loss_abs_diff`, `grad_max_abs_diff`, `grad_norm_abs_diff`, and `reason` (when skipped or failed).

## CPU Reference Baseline (`OMP_NUM_THREADS=1`, PyTorch 2.5.1, `--fast`)

Measured on single-thread CPU with synthetic tokens (`batch_size=2, seq_len=16` for architecture throughput with `--include-kv-decode`; `batch_size=1, d_model=64, n_layers=2` for context scaling; `seq_len=16, backend=aot_eager, --fullgraph --strict` for compile parity):

| Preset | Params Active | Audited FLOPs/tok | KV bytes/tok | Recurrent State (B) | Scaling Regime | Compile Graph Breaks | Fwd Max Abs Diff | Grad Max Abs Diff | Decode (`--include-kv-decode`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `dense_gqa` | 771,456 | 75,683,320 | 512 | 0 | `O(T)_kv_cache` | 0 | 0.0 | 1.04e-07 | `kv_cache` (~973 tok/s, ~0.99 ms/tok) |
| `mla` | 779,776 | 69,710,001 | 192 | 0 | `O(T)_kv_cache` | 0 | 0.0 | 7.45e-08 | `n/a` (`decode_supported: false`) |
| `gdn` | 846,128 | 89,162,744 | 0 | 11,264 | `O(1)_state` | 0 | 0.0 | 3.58e-07 | `n/a` (`decode_supported: false`) |

`loop_prc` (micro `n_layers=3` via `_resolve_micro_layers` so prelude + core + coda is valid) also passes `--fullgraph --strict` with `0` graph breaks, `max_abs_diff=0.0`, and `grad_max_abs_diff=1.19e-07`.

## Compile, Scaling & Decode Notes

- **CI & Disabled Compile**: Setting `TORCH_COMPILE_DISABLE=1` causes `bench_compile_parity.py` to mark presets `skipped` under default `--allow-compile-skip`, while `--strict` fails with exit code `1` whenever any preset is skipped. Model/code bugs (`AttributeError`, `TypeError`, etc.) always fail loudly instead of being masked as skipped.
- **Full-Graph Compile & Backward Parity**: `dense_gqa`, `mla`, `gdn`, and `loop_prc` compile under `torch.compile(..., backend="aot_eager", fullgraph=True)` with `0` graph breaks. Backward parity runs inside `.train()` mode (restoring `.eval()` in `finally`), warms up both eager and compiled backward steps, and reports `backward_eager_median_ms` / `backward_compiled_median_ms` alongside gradient parity.
- **Context Scaling (`O(T)` vs `O(1)`)**: `dense_gqa` (`512` B/tok) and `mla` (`192` B/tok) grow KV cache linearly with context length (`8,192 -> 16,384` B and `3,072 -> 6,144` B between `seq_len=16` and `32`), whereas `gdn` keeps fixed `O(1)` recurrent state (`11,264` B independent of `seq_len`).
- **Incremental KV-Cache Decode (`--include-kv-decode`)**: `_measure_kv_decode` preserves custom `forward_step` hooks (`decode_mode="forward_step"`) and otherwise routes built-in models with `_can_use_kv_cache()` / `_kv_cache_forward()` (`decode_mode="kv_cache"`) through prefill plus `decode_steps` single-token incremental steps, reporting `decode_tok_s` and `decode_median_ms_per_tok`. Built-in `StandardAttentionMixer` presets (`dense_gqa`, `moe_aux_free`) report `decode_supported=True`, while `mla` and `gdn` currently report `decode_supported=False` because `ModularLM._can_use_kv_cache()` targets `StandardAttentionMixer` blocks only.
- **Memory Scope**: On CPU, `peak_memory_mb` reports `python_heap_only` (`tracemalloc` peak) rather than tensor allocator RSS; on CUDA, `peak_memory_mb` reports `cuda_device` (`torch.cuda.max_memory_allocated`) and device synchronization (`_sync_device`) brackets every timed step.
