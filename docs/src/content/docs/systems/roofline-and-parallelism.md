---
title: Roofline, KV Wall & Parallelism
description: Analytical memory walls, serving rooflines, MoE speculative decoding inflation, P/D disaggregation, and 3D+ sharding.
---

TinyArch Lab's systems suite (`tinyarch_lab/systems/`) computes **analytical** memory and communication estimates alongside its compute-matched model benchmarks.

:::note
All `roofline`, `kv_wall`, `prefill_crossover`, `pd_disaggregation`, `speculative_decoding`, and `parallelism` outputs are **analytical formulas, not measured GPU kernel benchmarks**.
:::

## Hardware Catalog (`tinyarch_lab/systems/hardware.py`)

The hardware catalog supplies **16 accelerator specification profiles**, including `a100_80gb`, `h100_sxm`, `h200_sxm`, `b200_sxm`, `gb200_nvl72`, `gb300_nvl144`, `vera_rubin_nvl72` (`announced_spec`), `tpu_v7_ironwood` (`announced_spec`), `h20_96gb`, `rtx_5090`, `apple_m4_max`, and `apple_m3_ultra`.

## KV Cache Wall & Crossovers (`tinyarch_lab/systems/kv_cache.py`)

Compares KV and recurrent-state layout families (`mha`, `gqa`, `mqa`, `mla`, `gva_kv`, `swa`, `gdn`, `kda`, `hybrid_3_1_gdn_full`, `hybrid_3_1_kda_mla`, `hybrid_5_1_swa_full`, `yoco`) across `1K → 1024K` sequence lengths:

- `70B` default sweep runs on `b200_sxm` (`192 GB` HBM, `140 GB` weights -> positive concurrent sequences).
- `7B` companion sweep runs on `h100_sxm` (`80 GB` HBM, `14 GB` weights).
- Exact equality crossover lengths (`equal_seq_len`) compute the exact context where FP32 recurrent matrix state becomes smaller than BF16 KV cache.

## Speculative Decoding, P/D, CP/EP & Chunked Goodput

- `compare_cp_strategies(...)` models `ring`, `zigzag_ring`, `ulysses`, `usp_2d`, and `lasp2_linear` state exchange across context parallelism degrees.
- `analyze_ep_alltoall_roofline(...)` models expert-parallel dispatch/combine bandwidth vs DeepEP overlap compute.
- `simulate_chunked_goodput(...)` compares colocated Sarathi chunked prefill against P/D disaggregation (`pd_disagg=True`) under TTFT/TPOT SLOs.
- `BoundedPrefixCacheSimulator` tracks HBM/DRAM eviction, TTL expiry, and SSM state checkpoint recompute tradeoffs alongside `Eagle3DraftHead` and `tree_speculative_verify`.

```bash
python3 -m tinyarch_lab roofline --hw b200_sxm --arch mla --seq-len 32768 --params-total 70 --params-active 70
python3 -m tinyarch_lab parallelism --n-gpus 64 --params-total 671 --params-active 37 --ep 8 --cp 2 --cp-mode ring
```

## Local Micro-Throughput Harness (`tinyarch_lab/systems/throughput.py`)

`benchmark_model_throughput(...)` (`tinyarch-lab-throughput-v1`) measures local-host synthetic prefill, forward+backward, and optional `forward_step` decode token/s alongside audited FLOPs (`achieved_gflops_s`) and peak memory (`peak_memory_bytes`). Outputs carry an explicit scope note clarifying that local host measurements do not represent cluster GPU/TPU wallclock throughput.

```bash
python3 -m tinyarch_lab throughput --preset dense_gqa --batch-size 2 --seq-len 32 --steps 3
```
