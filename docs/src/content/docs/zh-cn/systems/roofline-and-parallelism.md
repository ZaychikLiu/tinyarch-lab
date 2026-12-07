---
title: 推理 Roofline、KV 显存墙与并行
description: 解析硬件规格、注意力 KV 与递归状态账本、投机解码、P/D 分离与通信切分。
---

TinyArch Lab 的系统分析套件（`tinyarch_lab/systems/`）在等算力模型基准之外，同步提供**解析**显存与通信开销估算。

:::note[注意]
所有 `roofline`、`kv_wall`、`prefill_crossover`、`pd_disaggregation`、`speculative_decoding` 与 `parallelism` 输出均基于**解析公式估算，而非实测 GPU 内核基准**。
:::

## 硬件目录（`tinyarch_lab/systems/hardware.py`）

目录提供 **16 套加速器规格配置**，包含 `a100_80gb`、`h100_sxm`、`h200_sxm`、`b200_sxm`、`gb200_nvl72`、`gb300_nvl144`、`vera_rubin_nvl72`（`announced_spec`）、`tpu_v7_ironwood`（`announced_spec`）、`h20_96gb`、`rtx_5090`、`apple_m4_max` 与 `apple_m3_ultra`。规格用于公式估计，实际吞吐取决于运行负载与实现。

## KV 缓存与交叉点（`tinyarch_lab/systems/kv_cache.py`）

覆盖 `1K → 1024K` 上下文长度，比较以下 KV 与递归状态布局家族（`mha`、`gqa`、`mqa`、`mla`、`gva_kv`、`swa`、`gdn`、`kda`、`hybrid_3_1_gdn_full`、`hybrid_3_1_kda_mla`、`hybrid_5_1_swa_full`、`yoco`）：

- `70B` 默认扫描运行在 `b200_sxm`（`192 GB` HBM，`140 GB` 权重 -> 正数并发序列容量）。
- `7B` 对照扫描运行在 `h100_sxm`（`80 GB` HBM，`14 GB` 权重）。
- 精确交叉长度（`equal_seq_len`）计算 FP32 递归矩阵状态体积与 BF16 KV 缓存相等时的上下文阈值。

## 投机解码、P/D 分离、CP/EP 与分块吞吐

- `compare_cp_strategies(...)` 比较 `ring`、`zigzag_ring`、`ulysses`、`usp_2d` 与 `lasp2_linear` 在上下文并行下的通信与负载均衡；
- `analyze_ep_alltoall_roofline(...)` 分析专家并行分发/聚合通信量与 DeepEP 两批重叠计算时间；
- `simulate_chunked_goodput(...)` 对比共部署 Sarathi 分块预填充与 P/D 分离（`pd_disagg=True`）在 TTFT/TPOT SLO 约束下的有效吞吐；
- `BoundedPrefixCacheSimulator` 联合建模 HBM/DRAM 逐出、TTL 过期、SSM 检查点步长重算，配合 `Eagle3DraftHead` 与 `tree_speculative_verify`。

```bash
python3 -m tinyarch_lab roofline --hw b200_sxm --arch mla --seq-len 32768 --params-total 70 --params-active 70
python3 -m tinyarch_lab parallelism --n-gpus 64 --params-total 671 --params-active 37 --ep 8 --cp 2 --cp-mode ring
```

## 本地微吞吐基准工具（`tinyarch_lab/systems/throughput.py`）

`benchmark_model_throughput(...)`（`tinyarch-lab-throughput-v1`）在当前宿主机上测量合成序列的 prefill、forward+backward 与可选 `forward_step` 步进解码吞吐（tok/s），同时结合 `FakeTensorMode` 审计算力报告 `achieved_gflops_s` 与峰值内存 `peak_memory_bytes`。所有输出均附带作用域声明，明确其仅反映本地宿主机微基准，不代表分布式集群 GPU/TPU 真实挂钟吞吐。

```bash
python3 -m tinyarch_lab throughput --preset dense_gqa --batch-size 2 --seq-len 32 --steps 3
```
