---
title: T0-v2 IsoFLOP 参考运行汇总（110 条运行）
description: 同构计算预算、统一数据与双指标（Val BPB + MQAR）的 T0-v2 微型基准参考运行结果。
---

:::note
以下全部运行属于 **T0-v2 Micro-CPU Reference（60 步，配对种子 42, 137, 2026，合成序列，非大规模 GPU 50B 训练结果）**，仅用于在同一算力锚点下对比结构机制表现与数值稳定性。
:::

所有运行以 `dense_gqa` 为算力锚点（`525,345` FLOPs/tok），预检误差均小于 1%、累计误差小于 2%，并同步报告三维度对齐参数。交互回放见[实验台基准结果页](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#leaderboard)，完整 110 条运行矢量图见 [110 条完整 SVG 图表](/tinyarch-lab/docs/charts/isoflop-results-zh.svg)（[浅色版](/tinyarch-lab/docs/charts/isoflop-results-zh-light.svg) / [深色版](/tinyarch-lab/docs/charts/isoflop-results-zh-dark.svg)）。

<img class="theme-img-light" src="/tinyarch-lab/docs/charts/isoflop-top20-zh-light.svg" alt="T0-v2 IsoFLOP Top-20 与锚点基线对比（浅色主题）" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/charts/isoflop-top20-zh-dark.svg" alt="T0-v2 IsoFLOP Top-20 与锚点基线对比（深色主题）" />

| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR 召回 ↑ | 归纳 ↑ | 激活参数 | 状态/KV/tok | 算力误差 | 公平准入 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | [`canon_depth_lab`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=canon_depth_lab) | `residual` | 2.143 | -0.226 | 13.9% | 10.9% | 44,528 | 512 B/tok · 0 B | 0.03% | `WITHIN_NOISE` |
| 2 | [`attnres_full_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=attnres_full_canon_abcd) | `residual` | 2.153 | -0.216 | 14.6% | 12.5% | 44,536 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 3 | [`ngram_canon_attnres`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=ngram_canon_attnres) | `residual` | 2.156 | -0.213 | 10.8% | 12.0% | 52,376 | 512 B/tok · 0 B | 0.81% | `WITHIN_NOISE` |
| 4 | [`attnres_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=attnres_canon_abcd) | `residual` | 2.169 | -0.200 | 13.9% | 13.0% | 45,896 | 512 B/tok · 0 B | 0.15% | `WITHIN_NOISE` |
| 5 | [`hydra`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hydra) | `residual` | 2.234 | -0.135 | 14.2% | 13.0% | 59,400 | 512 B/tok · 0 B | 0.13% | `WITHIN_NOISE` |
| 6 | [`stickbreaking_attn`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=stickbreaking_attn) | `others` | 2.239 | -0.130 | 9.0% | 10.4% | 42,848 | 512 B/tok · 0 B | 0.22% | `WITHIN_NOISE` |
| 7 | [`engram_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=engram_gqa) | `memory` | 2.301 | -0.068 | 16.3% | 11.5% | 55,808 | 512 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 8 | [`gated_attention_headwise`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gated_attention_headwise) | `others` | 2.304 | -0.065 | 16.7% | 15.1% | 47,968 | 512 B/tok · 0 B | 0.73% | `WITHIN_NOISE` |
| 9 | [`nanogpt_speedrun`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=nanogpt_speedrun) | `residual` | 2.322 | -0.047 | 12.5% | 10.4% | 44,552 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 10 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hnet_chunk_gqa) | `memory` | 2.326 | -0.043 | 13.2% | 15.1% | 72,065 | 512 B/tok · 0 B | 0.14% | `WITHIN_NOISE` |
| 11 | [`dense_sssl`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dense_sssl) | `others` | 2.344 | -0.025 | 12.5% | 10.9% | 49,504 | 512 B/tok · 0 B | 0.02% | `WITHIN_NOISE` |
| 12 | [`sconv_dynamic_out`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=sconv_dynamic_out) | `others` | 2.345 | -0.024 | 14.6% | 14.1% | 47,200 | 560 B/tok · 4608 B | 0.18% | `WITHIN_NOISE` |
| 13 | [`yoco`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=yoco) | `kv_friendly` | 2.349 | -0.020 | 14.9% | 12.0% | 49,376 | 256 B/tok · 0 B | 0.06% | `WITHIN_NOISE` |
| 14 | [`attnres`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=attnres) | `residual` | 2.350 | -0.019 | 15.6% | 12.5% | 43,880 | 512 B/tok · 0 B | 0.06% | `WITHIN_NOISE` |
| 15 | [`sconv_out`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=sconv_out) | `others` | 2.356 | -0.013 | 16.3% | 13.0% | 47,456 | 560 B/tok · 4608 B | 0.15% | `WITHIN_NOISE` |
| 16 | [`block_attnres`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=block_attnres) | `residual` | 2.363 | -0.006 | 14.9% | 12.5% | 45,032 | 512 B/tok · 0 B | 0.06% | `WITHIN_NOISE` |
| 17 | [`laurel_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=laurel_gqa) | `residual` | 2.363 | -0.006 | 10.8% | 10.9% | 45,792 | 512 B/tok · 0 B | 0.05% | `WITHIN_NOISE` |
| 18 | [`powlu_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=powlu_gqa) | `others` | 2.366 | -0.003 | 11.8% | 12.5% | 47,084 | 512 B/tok · 0 B | 0.48% | `WITHIN_NOISE` |
| 19 | [`gemma4_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gemma4_hybrid) | `hybrid` | 2.368 | -0.001 | 13.2% | 14.1% | 44,644 | 448 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 20 | [`gated_attention`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gated_attention) | `others` | 2.368 | -0.001 | 14.6% | 14.1% | 47,712 | 512 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 21 | [`dense_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dense_gqa) | `baseline` | 2.369 | +0.000 | 15.6% | 16.1% | 47,456 | 512 B/tok · 0 B | 0.00% | `ANCHOR` |
| 22 | [`residual_standard`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=residual_standard) | `residual` | 2.369 | +0.000 | 15.6% | 16.1% | 47,456 | 512 B/tok · 0 B | 0.00% | `WITHIN_NOISE` |
| 23 | [`dense_mha`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dense_mha) | `baseline` | 2.374 | +0.005 | 11.8% | 13.0% | 46,560 | 1024 B/tok · 0 B | 0.14% | `WITHIN_NOISE` |
| 24 | [`yoco_pp`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=yoco_pp) | `kv_friendly` | 2.382 | +0.013 | 10.1% | 12.5% | 47,464 | 512 B/tok · 0 B | 0.97% | `WITHIN_NOISE` |
| 25 | [`gated_mla`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gated_mla) | `kv_friendly` | 2.384 | +0.015 | 15.3% | 14.6% | 39,168 | 256 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 26 | [`ihc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=ihc) | `residual` | 2.385 | +0.016 | 12.8% | 11.5% | 44,341 | 512 B/tok · 0 B | 0.19% | `WITHIN_NOISE` |
| 27 | [`denseformer_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=denseformer_gqa) | `residual` | 2.385 | +0.016 | 16.3% | 14.1% | 46,376 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 28 | [`cla_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=cla_gqa) | `kv_friendly` | 2.390 | +0.021 | 13.9% | 13.5% | 47,312 | 256 B/tok · 0 B | 0.16% | `WITHIN_NOISE` |
| 29 | [`dense_mqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dense_mqa) | `kv_friendly` | 2.403 | +0.034 | 13.9% | 10.4% | 47,712 | 256 B/tok · 0 B | 0.25% | `WITHIN_NOISE` |
| 30 | [`situ_glu_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=situ_glu_gqa) | `others` | 2.409 | +0.040 | 17.0% | 13.5% | 46,304 | 512 B/tok · 0 B | 0.01% | `WITHIN_NOISE` |
| 31 | [`qsa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=qsa) | `sparse` | 2.409 | +0.040 | 12.5% | 10.4% | 44,384 | 512 B/tok · 0 B | 0.05% | `WITHIN_NOISE` |
| 32 | [`dense_full`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dense_full) | `baseline` | 2.411 | +0.042 | 15.3% | 9.4% | 50,656 | 1024 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 33 | [`mhc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mhc) | `residual` | 2.418 | +0.049 | 10.1% | 12.5% | 38,048 | 512 B/tok · 0 B | 0.11% | `WITHIN_NOISE` |
| 34 | [`pko_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=pko_gqa) | `others` | 2.424 | +0.055 | 13.2% | 12.0% | 47,392 | 512 B/tok · 0 B | 0.29% | `WITHIN_NOISE` |
| 35 | [`simplehc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=simplehc) | `residual` | 2.425 | +0.056 | 10.1% | 13.0% | 43,112 | 512 B/tok · 0 B | 0.16% | `WITHIN_NOISE` |
| 36 | [`mamba2`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mamba2) | `linear` | 2.429 | +0.060 | 12.8% | 12.0% | 61,680 | 74 B/tok · 7168 B | 0.10% | `WITHIN_NOISE` |
| 37 | [`mudd_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mudd_gqa) | `residual` | 2.447 | +0.078 | 13.2% | 9.9% | 47,144 | 512 B/tok · 0 B | 0.00% | `WITHIN_NOISE` |
| 38 | [`llama4_irope`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=llama4_irope) | `hybrid` | 2.450 | +0.080 | 12.8% | 13.0% | 47,456 | 512 B/tok · 0 B | 0.07% | `WITHIN_NOISE` |
| 39 | [`moe_attnres`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=moe_attnres) | `moe` | 2.458 | +0.089 | 15.3% | 15.6% | 39,144 | 512 B/tok · 0 B | 0.70% | `WITHIN_NOISE` |
| 40 | [`seer`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=seer) | `sparse` | 2.458 | +0.089 | 11.1% | 9.9% | 42,208 | 512 B/tok · 0 B | 0.25% | `WITHIN_NOISE` |
| 41 | [`mla_nope_qknorm`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mla_nope_qknorm) | `kv_friendly` | 2.459 | +0.090 | 10.1% | 9.4% | 48,832 | 128 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 42 | [`moba_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=moba_hybrid) | `hybrid` | 2.460 | +0.091 | 12.8% | 12.5% | 45,392 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 43 | [`moba`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=moba) | `sparse` | 2.460 | +0.091 | 15.6% | 11.5% | 44,704 | 512 B/tok · 0 B | 0.14% | `WITHIN_NOISE` |
| 44 | [`gsa_qknorm`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gsa_qknorm) | `linear` | 2.463 | +0.094 | 12.2% | 12.0% | 43,120 | 373 B/tok · 35840 B | 0.07% | `WITHIN_NOISE` |
| 45 | [`xsa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=xsa) | `others` | 2.469 | +0.100 | 8.7% | 13.5% | 47,456 | 512 B/tok · 0 B | 0.64% | `WITHIN_NOISE` |
| 46 | [`grug_moe_ihc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=grug_moe_ihc) | `moe` | 2.477 | +0.108 | 10.8% | 12.5% | 42,373 | 512 B/tok · 0 B | 0.05% | `WITHIN_NOISE` |
| 47 | [`tpa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=tpa) | `kv_friendly` | 2.478 | +0.109 | 13.2% | 9.4% | 46,880 | 1536 B/tok · 0 B | 0.03% | `WITHIN_NOISE` |
| 48 | [`deepseek_v3_group_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=deepseek_v3_group_moe) | `moe` | 2.478 | +0.109 | 12.5% | 10.9% | 40,032 | 512 B/tok · 0 B | 0.37% | `WITHIN_NOISE` |
| 49 | [`mhc_lite`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mhc_lite) | `residual` | 2.480 | +0.111 | 11.5% | 12.5% | 41,504 | 512 B/tok · 0 B | 0.10% | `WITHIN_NOISE` |
| 50 | [`moe_aux_free`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=moe_aux_free) | `moe` | 2.487 | +0.118 | 13.9% | 10.4% | 40,032 | 512 B/tok · 0 B | 0.39% | `WITHIN_NOISE` |
| 51 | [`mla`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mla) | `kv_friendly` | 2.488 | +0.119 | 12.5% | 12.5% | 38,400 | 256 B/tok · 0 B | 0.18% | `WITHIN_NOISE` |
| 52 | [`hc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hc) | `residual` | 2.495 | +0.126 | 15.3% | 8.9% | 41,504 | 512 B/tok · 0 B | 0.13% | `WITHIN_NOISE` |
| 53 | [`hymba`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hymba) | `hybrid` | 2.503 | +0.134 | 16.0% | 12.0% | 44,128 | 440 B/tok · 5376 B | 0.02% | `WITHIN_NOISE` |
| 54 | [`remoe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=remoe) | `moe` | 2.508 | +0.139 | 12.8% | 13.5% | 49,248 | 512 B/tok · 0 B | 0.67% | `WITHIN_NOISE` |
| 55 | [`nsa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=nsa) | `sparse` | 2.509 | +0.140 | 14.6% | 11.5% | 26,384 | 512 B/tok · 0 B | 0.33% | `WITHIN_NOISE` |
| 56 | [`parallax`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=parallax) | `others` | 2.516 | +0.147 | 12.5% | 13.0% | 25,440 | 512 B/tok · 0 B | 0.16% | `WITHIN_NOISE` |
| 57 | [`loop_fixed_recursive`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_fixed_recursive) | `looped` | 2.518 | +0.149 | 12.8% | 12.0% | 24,032 | 768 B/tok · 0 B | 0.86% | `WITHIN_NOISE` |
| 58 | [`gdn_hybrid_swa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gdn_hybrid_swa) | `hybrid` | 2.518 | +0.149 | 13.2% | 9.4% | 52,584 | 293 B/tok · 3584 B | 0.05% | `WITHIN_NOISE` |
| 59 | [`grug_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=grug_moe) | `moe` | 2.529 | +0.160 | 13.9% | 10.9% | 41,648 | 512 B/tok · 0 B | 0.79% | `WITHIN_NOISE` |
| 60 | [`loop_prc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_prc) | `looped` | 2.529 | +0.160 | 12.8% | 12.0% | 24,096 | 768 B/tok · 0 B | 0.82% | `WITHIN_NOISE` |
| 61 | [`grug_moe_hc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=grug_moe_hc) | `moe` | 2.536 | +0.166 | 12.5% | 15.1% | 39,920 | 512 B/tok · 0 B | 0.25% | `WITHIN_NOISE` |
| 62 | [`grug_moe_simplehc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=grug_moe_simplehc) | `moe` | 2.539 | +0.170 | 14.2% | 12.0% | 39,608 | 512 B/tok · 0 B | 0.87% | `WITHIN_NOISE` |
| 63 | [`grug_moe_mhc`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=grug_moe_mhc) | `moe` | 2.540 | +0.171 | 13.5% | 12.0% | 34,160 | 512 B/tok · 0 B | 0.37% | `WITHIN_NOISE` |
| 64 | [`mla_qknorm`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mla_qknorm) | `kv_friendly` | 2.540 | +0.171 | 15.3% | 10.9% | 28,096 | 384 B/tok · 0 B | 0.09% | `WITHIN_NOISE` |
| 65 | [`gdn_hybrid_swa512`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gdn_hybrid_swa512) | `hybrid` | 2.543 | +0.173 | 12.8% | 12.0% | 52,584 | 293 B/tok · 3584 B | 0.05% | `WITHIN_NOISE` |
| 66 | [`gdn_hybrid_1_1`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gdn_hybrid_1_1) | `hybrid` | 2.549 | +0.180 | 12.2% | 9.4% | 52,712 | 549 B/tok · 3584 B | 0.65% | `WITHIN_NOISE` |
| 67 | [`inkling_rel`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=inkling_rel) | `others` | 2.589 | +0.220 | 12.5% | 12.0% | 164,168 | 384 B/tok · 0 B | 0.32% | `WITHIN_NOISE` |
| 68 | [`paired_head_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=paired_head_gqa) | `others` | 2.597 | +0.228 | 11.1% | 13.5% | 24,032 | 512 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 69 | [`latent_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=latent_moe) | `moe` | 2.623 | +0.254 | 15.3% | 10.9% | 42,976 | 512 B/tok · 0 B | 0.44% | `WITHIN_NOISE` |
| 70 | [`deltanet_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=deltanet_hybrid) | `hybrid` | 2.633 | +0.264 | 14.6% | 13.5% | 55,700 | 184 B/tok · 5376 B | 0.16% | `WITHIN_NOISE` |
| 71 | [`t3_hybrid_kda_dsa_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=t3_hybrid_kda_dsa_moe) | `hybrid` | 2.676 | +0.307 | 10.1% | 12.5% | 47,512 | 184 B/tok · 5376 B | 0.15% | `WITHIN_NOISE` |
| 72 | [`loop_latent_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_latent_moe) | `looped` | 2.682 | +0.313 | 16.0% | 10.9% | 24,032 | 768 B/tok · 0 B | 0.82% | `WITHIN_NOISE` |
| 73 | [`retnet`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=retnet) | `linear` | 2.704 | +0.334 | 9.4% | 13.0% | 66,384 | 74 B/tok · 7168 B | 0.25% | `WITHIN_NOISE` |
| 74 | [`loop_attnres_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_attnres_moe) | `looped` | 2.726 | +0.357 | 12.8% | 9.4% | 24,612 | 576 B/tok · 0 B | 0.01% | `WITHIN_NOISE` |
| 75 | [`loop_deeploop`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_deeploop) | `looped` | 2.730 | +0.360 | 16.0% | 14.1% | 18,072 | 768 B/tok · 0 B | 0.19% | `WITHIN_NOISE` |
| 76 | [`deltanet`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=deltanet) | `linear` | 2.739 | +0.370 | 7.3% | 10.9% | 58,320 | 74 B/tok · 7168 B | 0.16% | `WITHIN_NOISE` |
| 77 | [`loop_loom_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_loom_moe) | `looped` | 2.742 | +0.373 | 6.2% | 13.0% | 26,904 | 576 B/tok · 0 B | 0.77% | `WITHIN_NOISE` |
| 78 | [`loop_loopformer`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_loopformer) | `looped` | 2.746 | +0.377 | 17.4% | 13.0% | 18,648 | 768 B/tok · 0 B | 0.34% | `WITHIN_NOISE` |
| 79 | [`loop_engram_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_engram_moe) | `looped` | 2.788 | +0.419 | 14.6% | 13.0% | 33,168 | 576 B/tok · 0 B | 0.26% | `WITHIN_NOISE` |
| 80 | [`qwen3_next_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=qwen3_next_hybrid) | `hybrid` | 2.800 | +0.431 | 11.5% | 6.8% | 49,196 | 184 B/tok · 5376 B | 0.95% | `WITHIN_NOISE` |
| 81 | [`hybrid_kda_mla_3_1`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hybrid_kda_mla_3_1) | `hybrid` | 2.823 | +0.454 | 9.0% | 3.6% | 52,572 | 88 B/tok · 5376 B | 0.18% | `WITHIN_NOISE` |
| 82 | [`kda_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=kda_hybrid) | `hybrid` | 2.823 | +0.454 | 9.0% | 3.6% | 52,572 | 88 B/tok · 5376 B | 0.18% | `WITHIN_NOISE` |
| 83 | [`gdn_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gdn_hybrid) | `hybrid` | 2.831 | +0.462 | 9.4% | 9.4% | 55,340 | 184 B/tok · 5376 B | 0.10% | `WITHIN_NOISE` |
| 84 | [`hybrid_gdn_full_3_1`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=hybrid_gdn_full_3_1) | `hybrid` | 2.831 | +0.462 | 9.4% | 9.4% | 55,340 | 184 B/tok · 5376 B | 0.10% | `WITHIN_NOISE` |
| 85 | [`loop_ouro`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_ouro) | `looped` | 2.848 | +0.479 | 9.7% | 10.9% | 17,521 | 768 B/tok · 0 B | 0.12% | `WITHIN_NOISE` |
| 86 | [`loop_circle`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_circle) | `looped` | 2.859 | +0.490 | 10.1% | 9.4% | 17,809 | 768 B/tok · 0 B | 0.27% | `WITHIN_NOISE` |
| 87 | [`msar`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=msar) | `residual` | 2.860 | +0.491 | 10.4% | 10.9% | 38,136 | 512 B/tok · 0 B | 0.15% | `WITHIN_NOISE` |
| 88 | [`loop_ut_act`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_ut_act) | `looped` | 2.865 | +0.496 | 8.3% | 12.0% | 17,809 | 768 B/tok · 0 B | 0.34% | `WITHIN_NOISE` |
| 89 | [`loop_mor`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_mor) | `looped` | 2.885 | +0.516 | 12.5% | 10.4% | 17,521 | 768 B/tok · 0 B | 0.27% | `WITHIN_NOISE` |
| 90 | [`t3_looped_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=t3_looped_moe) | `looped` | 2.885 | +0.516 | 17.0% | 12.0% | 27,288 | 1152 B/tok · 0 B | 0.30% | `WITHIN_NOISE` |
| 91 | [`qsa_hybrid`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=qsa_hybrid) | `hybrid` | 2.886 | +0.517 | 9.7% | 6.8% | 54,572 | 184 B/tok · 5376 B | 0.11% | `WITHIN_NOISE` |
| 92 | [`momentum_deltanet`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=momentum_deltanet) | `linear` | 2.897 | +0.528 | 6.9% | 8.3% | 59,008 | 117 B/tok · 11264 B | 0.50% | `WITHIN_NOISE` |
| 93 | [`k3`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=k3) | `hybrid` | 2.904 | +0.535 | 9.0% | 5.7% | 43,236 | 88 B/tok · 5376 B | 0.42% | `WITHIN_NOISE` |
| 94 | [`gla`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gla) | `linear` | 2.917 | +0.548 | 9.4% | 5.7% | 63,440 | 74 B/tok · 7168 B | 0.24% | `WITHIN_NOISE` |
| 95 | [`loop_hybrid_kda_mla_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_hybrid_kda_mla_moe) | `looped` | 2.960 | +0.591 | 9.7% | 14.6% | 28,422 | 248 B/tok · 2304 B | 0.80% | `WITHIN_NOISE` |
| 96 | [`loop_foil`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_foil) | `looped` | 2.963 | +0.594 | 14.2% | 11.5% | 10,128 | 768 B/tok · 0 B | 0.91% | `WITHIN_NOISE` |
| 97 | [`loop_prc_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_prc_moe) | `looped` | 3.053 | +0.684 | 10.8% | 10.9% | 26,040 | 576 B/tok · 0 B | 0.32% | `WITHIN_NOISE` |
| 98 | [`loop_huginn`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=loop_huginn) | `looped` | 3.060 | +0.690 | 7.3% | 12.5% | 17,784 | 768 B/tok · 0 B | 0.14% | `WITHIN_NOISE` |
| 99 | [`kda`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=kda) | `linear` | 3.062 | +0.693 | 8.0% | 2.1% | 53,456 | 74 B/tok · 7168 B | 0.06% | `WITHIN_NOISE` |
| 100 | [`mamba3`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=mamba3) | `linear` | 3.108 | +0.739 | 8.0% | 2.1% | 60,208 | 74 B/tok · 7168 B | 0.10% | `WITHIN_NOISE` |
| 101 | [`dsa_moe`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dsa_moe) | `sparse` | 3.131 | +0.762 | 0.7% | 6.8% | 44,528 | 512 B/tok · 0 B | 0.73% | `WITHIN_NOISE` |
| 102 | [`gdn`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gdn) | `linear` | 3.138 | +0.769 | 3.5% | 0.5% | 57,712 | 74 B/tok · 7168 B | 0.10% | `WITHIN_NOISE` |
| 103 | [`rwkv7`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=rwkv7) | `linear` | 3.162 | +0.793 | 4.9% | 0.5% | 47,568 | 74 B/tok · 7168 B | 0.08% | `WITHIN_NOISE` |
| 104 | [`stable_gdn2`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=stable_gdn2) | `linear` | 3.168 | +0.799 | 4.2% | 0.0% | 46,064 | 74 B/tok · 7168 B | 0.09% | `WITHIN_NOISE` |
| 105 | [`precond_gdn`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=precond_gdn) | `linear` | 3.174 | +0.804 | 1.4% | 2.6% | 54,928 | 80 B/tok · 7680 B | 0.20% | `WITHIN_NOISE` |
| 106 | [`gka`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=gka) | `linear` | 3.190 | +0.821 | 5.2% | 5.7% | 49,264 | 117 B/tok · 11264 B | 0.23% | `WITHIN_NOISE` |
| 107 | [`elu_qknorm`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=elu_qknorm) | `linear` | 3.221 | +0.852 | 0.0% | 11.5% | 70,400 | 74 B/tok · 7168 B | 0.15% | `WITHIN_NOISE` |
| 108 | [`stable_gdn2_jproj`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=stable_gdn2_jproj) | `linear` | 3.265 | +0.896 | 3.5% | 1.6% | 56,048 | 74 B/tok · 7168 B | 0.23% | `WITHIN_NOISE` |
| 109 | [`dsa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=dsa) | `sparse` | 3.306 | +0.937 | 0.0% | 7.3% | 31,600 | 512 B/tok · 0 B | 0.20% | `WITHIN_NOISE` |
| 110 | [`derf_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#results?run=derf_gqa) | `others` | 3.960 | +1.591 | 0.0% | 0.0% | 48,177 | 512 B/tok · 0 B | 0.42% | `WITHIN_NOISE` |
