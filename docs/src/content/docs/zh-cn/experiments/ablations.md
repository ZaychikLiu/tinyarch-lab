---
title: 消融实验（24 组）
description: 消融实验（24 组）
---

本页直接读取导出的基准数据。合成任务用于机制验证；宽度校准属于需记录的干扰变量，不能据此推断规模训练排名。


## [短卷积位置与门控消融](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=short_conv_placement)

在同一 GDN 骨架上仅改变短卷积位置或算子（Q/K/V/输出投影与动态门控）。

`axis=short_convolution` · `anchor=None` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `None` | 3.8704 | 3.47% | 0.00% | 0.00% | 是 |
| `Q-only` | 4.0880 | 0.69% | 0.85% | 0.85% | 是 |
| `K-only` | 4.3702 | 0.00% | 0.85% | 0.85% | 是 |
| `K+V` | 4.3833 | 4.17% | 0.56% | 0.56% | 是 |
| `Tied-KV` | 4.2739 | 0.00% | 0.56% | 0.56% | 是 |
| `Q+K+V` | 4.2039 | 0.00% | 0.29% | 0.29% | 是 |
| `Dynamic-Conv` | 4.9538 | 2.78% | 1.08% | 1.08% | 是 |

## [混合层比例（8 层全 NoPE）](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=hybrid_ratio)

固定 8 层全使用 NoPE，使 7:1 混合比例精确落地。

`axis=layer_mixers` · `anchor=Pure GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Pure GDN` | 4.7798 | 0.00% | 0.00% | 0.00% | 是 |
| `7:1` | 4.7604 | 1.39% | 0.95% | 0.95% | 是 |
| `3:1` | 4.6920 | 0.69% | 0.33% | 0.33% | 是 |
| `1:1` | 4.2157 | 0.00% | 0.66% | 0.66% | 是 |
| `Pure GQA` | 3.3663 | 7.64% | 0.92% | 0.92% | 是 |

## [注意力修饰算子](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=attention_modifiers)

每次仅加入单一注意力修饰包；Smear+Backout 作为联合包测试。

`axis=attention_modifier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 3.4255 | 4.86% | 0.00% | 0.00% | 是 |
| `+QK-Norm` | 3.2712 | 7.64% | 0.58% | 0.58% | 是 |
| `+LearnableSink` | 3.4264 | 4.17% | 1.40% | 1.40% | 是 |
| `+HeadwiseGate` | 3.1202 | 7.64% | 0.69% | 0.69% | 是 |
| `+XSA` | 3.1671 | 4.86% | 0.46% | 0.46% | 是 |
| `+DiffAttnV2` | 3.1805 | 8.33% | 0.16% | 0.16% | 是 |
| `+CanonABCD` | 3.5391 | 0.00% | 0.61% | 0.61% | 是 |
| `+Smear+Backout` | 3.5833 | 2.08% | 0.08% | 0.08% | 是 |
| `+PairedHead+KeyOffset` | 3.6299 | 0.00% | 0.92% | 0.92% | 是 |
| `+ISRU-Softcap` | 3.5725 | 0.00% | 0.62% | 0.62% | 是 |

## [深度残差通道](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=residual_highways)

固定稠密骨架与归一化，对比不同深度残差通道机制。

`axis=residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `PeriNorm` | 3.1739 | 6.94% | 0.74% | 0.74% | 是 |
| `HC` | 3.4376 | 3.47% | 0.92% | 0.92% | 是 |
| `mHC` | 3.4377 | 3.47% | 0.68% | 0.68% | 是 |
| `mHC-lite` | 3.3492 | 2.08% | 1.14% | 1.14% | 是 |
| `SimpleHC` | 3.3406 | 4.86% | 1.13% | 1.13% | 是 |
| `AttnRes` | 3.2507 | 6.94% | 0.08% | 0.08% | 是 |
| `Block-AttnRes` | 3.2841 | 7.64% | 1.02% | 1.02% | 是 |
| `MHAR` | 3.2965 | 9.03% | 0.24% | 0.24% | 是 |
| `nGPT` | 3.3901 | 9.72% | 0.29% | 0.29% | 是 |
| `MUDD` | 3.3688 | 12.50% | 0.99% | 0.99% | 是 |
| `Model Carving` | 3.2628 | 6.25% | 0.18% | 0.18% | 是 |

## [AttnRes 2×2×2 析因对照](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=attnres_2x2x2_factorial)

8 个析因单元与 12 条单因子边；相对锚点差值不等同于主效应因果。

`axis=attnres_factorial` · `anchor=embed=True,init=zero,separate=True` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `embed=True,init=zero,separate=True` | 3.2704 | 9.03% | 0.00% | 0.00% | 是 |
| `embed=True,init=zero,separate=False` | 3.2830 | 6.94% | 1.38% | 1.38% | 是 |
| `embed=True,init=prev_focus,separate=True` | 4.1575 | 0.00% | 0.00% | 0.00% | 是 |
| `embed=True,init=prev_focus,separate=False` | 3.9303 | 3.47% | 1.38% | 1.38% | 是 |
| `embed=False,init=zero,separate=True` | 3.2993 | 4.86% | 0.93% | 0.93% | 是 |
| `embed=False,init=zero,separate=False` | 3.2750 | 9.03% | 0.03% | 0.03% | 是 |
| `embed=False,init=prev_focus,separate=True` | 4.1566 | 0.69% | 0.93% | 0.93% | 是 |
| `embed=False,init=prev_focus,separate=False` | 3.8636 | 0.00% | 0.03% | 0.03% | 是 |

## [MoE 负载均衡策略](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=moe_balancing)

固定专家容量；在 Aux-Loss 基线上切换无辅助损失与共享专家池。

`axis=moe_routing_policy` · `anchor=Aux-Loss` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Aux-Loss` | 3.3712 | 8.33% | 0.00% | 0.00% | 是 |
| `Loss-Free Bias` | 3.4183 | 9.03% | 0.11% | 0.11% | 是 |
| `Quantile Balance` | 3.3556 | 11.81% | 0.10% | 0.10% | 是 |
| `Causal MQB` | 3.3087 | 7.64% | 0.14% | 0.14% | 是 |
| `Hash` | 3.2340 | 5.56% | 0.11% | 0.11% | 是 |
| `Zero-Expert Top-P` | 3.3940 | 7.64% | 1.04% | 1.04% | 是 |
| `Shared-Pool` | 3.4005 | 1.39% | 0.13% | 0.13% | 是 |
| `No-ReNorm Softmax` | 3.4089 | 5.56% | 0.02% | 0.02% | 是 |

## [循环深度与三重对齐](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=loop_depth_triple_aligned)

固定 4 物理层参数预算，沿等效深度 R 与三重对齐维度扫描循环策略。

`axis=loop_mode` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `ABCABC (2x)` | 3.4720 | 4.86% | 0.66% | 0.66% | 是 |
| `Huginn (2x)` | 3.4466 | 4.86% | 1.09% | 1.09% | 是 |
| `Ouro Multi-Exit` | 3.6932 | 4.86% | 1.14% | 1.14% | 是 |
| `DeepLoop` | 3.4256 | 4.86% | 0.66% | 0.66% | 是 |
| `UT-ACT` | 3.6116 | 4.17% | 0.86% | 0.86% | 是 |
| `PLT` | 3.7051 | 0.00% | 0.80% | 0.80% | 是 |
| `DiscoLoop` | 4.3165 | 0.00% | 1.26% | 1.26% | 是 |
| `Untied Depth-Matched Dense (6 layers)` | 3.3717 | 4.17% | 0.91% | 0.91% | 是 |
| `URM (ConvSwiGLU+TBPTL)` | 3.4866 | 7.64% | 0.03% | 0.03% | 是 |

## [优化器等预算对照](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=optimizer_comparison)

固定 Dense GQA 骨架，在等预算下对照核心矩阵与一阶优化器。

`axis=optimizer` · `anchor=AdamW` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `AdamW` | 2.6144 | 16.67% | 0.00% | 0.00% | 是 |
| `Muon` | 2.3012 | 9.03% | 0.93% | 0.93% | 是 |
| `NorMuon` | 2.3002 | 8.33% | 0.93% | 0.93% | 是 |
| `Contra→Soft-Muon` | 2.4142 | 8.33% | 0.64% | 0.64% | 是 |
| `Hyperball` | 2.3684 | 8.33% | 0.96% | 0.96% | 是 |
| `MuonH` | 2.2875 | 15.97% | 0.96% | 0.96% | 是 |
| `SSO` | 2.3842 | 9.72% | 0.12% | 0.12% | 是 |
| `SOAP` | 2.7358 | 10.42% | 0.02% | 0.02% | 是 |
| `Dion` | 2.3306 | 11.11% | 0.64% | 0.64% | 是 |
| `MARS` | 2.5805 | 18.06% | 0.02% | 0.02% | 是 |
| `PolarAdamW` | 2.2961 | 12.50% | 0.64% | 0.64% | 是 |
| `Scion` | 2.2763 | 15.97% | 0.64% | 0.64% | 是 |
| `Adam-atan2` | 2.6154 | 13.89% | 0.01% | 0.01% | 是 |
| `ANVIL` | 2.2899 | 11.81% | 1.38% | 1.38% | 是 |
| `Streaming-Muon` | 2.3098 | 7.64% | 1.01% | 1.01% | 是 |
| `Cautious AdamW` | 2.5670 | 9.03% | 0.02% | 0.02% | 是 |
| `GaLore` | 2.7454 | 3.47% | 0.40% | 0.40% | 是 |
| `Lion` | 3.1667 | 6.25% | 0.01% | 0.01% | 是 |
| `Schedule-Free` | 2.5650 | 20.83% | 0.03% | 0.03% | 是 |
| `Transport-Muon` | 2.6157 | 7.64% | 0.64% | 0.64% | 是 |
| `MuonR` | 2.8911 | 6.25% | 0.05% | 0.05% | 是 |
| `Echelon` | 2.4070 | 11.11% | 0.64% | 0.64% | 是 |
| `MuonClip` | 2.3151 | 10.42% | 1.07% | 1.07% | 是 |
| `Cautious Muon` | 2.2811 | 14.58% | 0.94% | 0.94% | 是 |
| `AdEMAMix` | 2.6038 | 15.28% | 0.01% | 0.01% | 是 |
| `PSGD-Kron` | 2.7665 | 11.81% | 0.31% | 0.31% | 是 |
| `Shampoo` | 2.4824 | 11.11% | 0.29% | 0.29% | 是 |
| `Polar-Express` | 2.3033 | 9.03% | 0.93% | 0.93% | 是 |
| `Newton-Muon` | 2.3616 | 6.94% | 0.95% | 0.95% | 是 |
| `Pion` | 2.3782 | 10.42% | 0.99% | 0.99% | 是 |
| `MuonC` | 2.2969 | 8.33% | 0.93% | 0.93% | 是 |
| `MuonC-Hybrid` | 2.2969 | 8.33% | 0.93% | 0.93% | 是 |
| `Stiefel-Muon` | 2.2727 | 11.11% | 0.15% | 0.15% | 是 |
| `MuonT` | 2.2898 | 15.97% | 0.31% | 0.31% | 是 |
| `AdamT` | 2.6313 | 6.25% | 0.02% | 0.02% | 是 |
| `Muon-SODA` | 2.7636 | 9.03% | 1.33% | 1.33% | 是 |
| `KL-PSGD` | 2.7664 | 11.81% | 0.31% | 0.31% | 是 |
| `Feature-Newton-Muon` | 2.3510 | 8.33% | 1.33% | 1.33% | 是 |
| `Conic-Lifting` | 2.2710 | 15.28% | 0.97% | 0.97% | 是 |
| `Spectral-Sphere-Muon` | 2.3100 | 9.72% | 0.95% | 0.95% | 是 |
| `Row-Spectral-Muon` | 2.3033 | 8.33% | 0.94% | 0.94% | 是 |

## [线性与状态空间家族](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=linear_families_isoflop)

在等 FLOPs 约束下横向比较主要线性注意力与状态空间家族。

`axis=mixer_mechanism` · `anchor=GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `GDN` | 4.4337 | 0.00% | 0.00% | 0.00% | 是 |
| `Stable GDN-2` | 4.4290 | 0.00% | 0.54% | 0.54% | 是 |
| `KDA` | 4.2965 | 0.00% | 0.52% | 0.52% | 是 |
| `DeltaNet` | 4.2929 | 0.69% | 1.12% | 1.12% | 是 |
| `Stable GDN-2 (D-Clamp)` | 4.4308 | 1.39% | 1.01% | 1.01% | 是 |
| `Stable GDN-2 (j-Proj)` | 4.4090 | 1.39% | 0.56% | 0.56% | 是 |
| `DeltaNet+QKVO-RoPE` | 4.2297 | 3.47% | 0.34% | 0.34% | 是 |
| `GLA` | 4.1691 | 2.08% | 1.27% | 1.27% | 是 |
| `Mamba-2` | 3.2496 | 11.11% | 0.26% | 0.26% | 是 |
| `Mamba-3` | 4.4916 | 0.69% | 0.31% | 0.31% | 是 |
| `RWKV-7` | 4.2277 | 2.78% | 0.40% | 0.40% | 是 |
| `HGRN2` | 4.0310 | 0.00% | 0.89% | 0.89% | 是 |
| `DeltaProduct` | 4.7358 | 1.39% | 0.83% | 0.83% | 是 |
| `MoM/SSE` | 4.3280 | 1.39% | 0.75% | 0.75% | 是 |
| `Comba` | 4.3034 | 0.00% | 0.34% | 0.34% | 是 |
| `GSA2` | 3.6861 | 2.08% | 0.99% | 0.99% | 是 |
| `ELU-QKNorm` | 3.7029 | 2.08% | 0.46% | 0.46% | 是 |
| `TTT-MLP` | 3.0477 | 7.64% | 0.09% | 0.09% | 是 |
| `LaCT` | 3.1410 | 9.03% | 0.89% | 0.89% | 是 |

## [稀疏、MLA 与 KV 共享](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=sparse_and_kv_families)

在等算力约束下横向比较稀疏注意力、MLA（统一 NoPE 与关闭 QK-Norm 骨架）与跨层 KV 共享机制。

`axis=mixer_mechanism` · `anchor=GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `GQA` | 3.3611 | 6.94% | 0.00% | 0.00% | 是 |
| `MLA` | 3.3874 | 6.25% | 0.90% | 0.90% | 是 |
| `YOCO` | 3.3331 | 4.86% | 0.20% | 0.20% | 是 |
| `HySparse2` | 3.3478 | 10.42% | 0.18% | 0.18% | 是 |
| `DSA` | 3.8711 | 6.25% | 0.01% | 0.01% | 是 |
| `IndexCache` | 3.7053 | 0.00% | 1.14% | 1.14% | 是 |
| `NSA` | 3.6538 | 4.86% | 0.51% | 0.51% | 是 |
| `MoBA` | 3.6937 | 0.69% | 0.21% | 0.21% | 是 |
| `QSA` | 3.4933 | 0.00% | 0.18% | 0.18% | 是 |
| `Seer` | 3.6824 | 1.39% | 0.44% | 0.44% | 是 |
| `COBS` | 3.7686 | 0.69% | 0.23% | 0.23% | 是 |
| `WallAttn` | 3.8045 | 0.00% | 0.75% | 0.75% | 是 |
| `FoX` | 3.0254 | 11.81% | 0.88% | 0.88% | 是 |
| `Entmax` | 3.4053 | 11.11% | 0.24% | 0.24% | 是 |

## [循环 × MoE 2×2 析因](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=loop_moe_2x2_factorial)

循环步数、MoE 路由共享与激活参数的 2x2 析因对照。

`axis=loop_moe_factorial` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 2.9860 | 13.19% | 0.00% | 0.00% | 是 |
| `MoE (1x)` | 3.1875 | 7.64% | 0.03% | 0.03% | 是 |
| `Dense PRC (2x)` | 3.1803 | 6.94% | 0.01% | 0.01% | 是 |
| `MoE PRC (2x)` | 3.3021 | 6.25% | 0.28% | 0.28% | 是 |
| `Untied Depth-Matched Dense` | 3.0767 | 7.64% | 0.08% | 0.08% | 是 |
| `Untied Depth-Matched MoE` | 3.1981 | 7.64% | 0.17% | 0.17% | 是 |

## [循环 MoE 设计空间](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=looped_moe_design_space)

探索循环深度与混合专家正交组合的设计空间及三重对齐边界。

`axis=loop_moe_design` · `anchor=PRC-MoE (Shared Router)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `PRC-MoE (Shared Router)` | 3.3992 | 3.47% | 0.00% | 0.00% | 是 |
| `LOOM (Per-Step Router + PostNorm)` | 3.2726 | 15.28% | 0.17% | 0.17% | 是 |
| `Step-Conditioned Router` | 3.3778 | 4.17% | 0.01% | 0.01% | 是 |
| `LoopMoE (IterAdaLN)` | 3.1783 | 9.72% | 0.11% | 0.11% | 是 |
| `FOIL` | 3.5290 | 0.00% | 0.13% | 0.13% | 是 |
| `Shared-Pool PRC-MoE` | 3.2677 | 7.64% | 0.37% | 0.37% | 是 |
| `LatentMoE-PRC` | 3.4693 | 0.00% | 0.22% | 0.22% | 是 |
| `Ouro-MoE` | 3.3573 | 7.64% | 0.10% | 0.10% | 是 |
| `MoR-MoE` | 3.4093 | 9.72% | 0.38% | 0.38% | 是 |
| `YOCO-U-MoE` | 3.4503 | 6.94% | 0.00% | 0.00% | 是 |

## [残差通道 × 循环 MoE](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=residual_highways_x_looped_moe)

在循环 MoE 骨架上交叉测试残差通道机制。

`axis=loop_moe_residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.3992 | 3.47% | 0.00% | 0.00% | 是 |
| `DeepLoop` | 3.2886 | 5.56% | 0.52% | 0.52% | 是 |
| `mHC` | 3.3564 | 10.42% | 0.34% | 0.34% | 是 |
| `mHC-lite` | 3.3372 | 1.39% | 0.55% | 0.55% | 是 |
| `SimpleHC` | 3.3112 | 4.86% | 0.57% | 0.57% | 是 |
| `Block-AttnRes (Tied Q)` | 3.2226 | 4.86% | 0.65% | 0.65% | 是 |
| `Block-AttnRes (Untied Q)` | 3.2340 | 6.94% | 0.65% | 0.65% | 是 |
| `MSAR` | 3.6528 | 4.86% | 0.52% | 0.52% | 是 |
| `Canon ABCD` | 3.4996 | 3.47% | 0.68% | 0.68% | 是 |

## [跨轴混合与记忆 × 循环 MoE](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=cross_axis_hybrid_and_memory_loop_moe)

跨轴测试混合层比例、外部记忆与循环 MoE 的协同与干扰效应。

`axis=loop_moe_cross_axis` · `anchor=GQA PRC-MoE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `GQA PRC-MoE` | 3.5557 | 4.17% | 0.00% | 0.00% | 是 |
| `+SharedKV` | 3.6293 | 4.86% | 0.69% | 0.69% | 是 |
| `KDA+MLA PRC-MoE (+SharedKV)` | 3.7889 | 5.56% | 0.37% | 0.37% | 是 |
| `GDN+DSA PRC-MoE` | 3.8959 | 0.00% | 0.84% | 0.84% | 是 |
| `Engram + MoE (1x)` | 3.2422 | 5.56% | 0.45% | 0.45% | 是 |
| `Engram + PRC-MoE` | 3.3410 | 6.94% | 0.39% | 0.39% | 是 |
| `Over-Embedding + PRC-MoE` | 3.4961 | 4.17% | 0.58% | 0.58% | 是 |
| `PRC-MoE + HeadwiseGate + XSA` | 2.9778 | 13.19% | 0.53% | 0.53% | 是 |

## [MoE 残差通道（Grug 240 TPP）](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=moe_residual_240tpp)

在 T0-v2 微尺度与等 MoE 算力下对比 Grug MoE 骨架上的 PreNorm、HC、mHC、SimpleHC 与 iHC 残差通道（高 Token 比例 240 TPP 目标位于 T2/T3 集群）。

`axis=moe_residual` · `anchor=grug_moe` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `grug_moe` | 3.0880 | 8.33% | 0.00% | 0.00% | 是 |
| `grug_moe_hc` | 3.2254 | 4.17% | 0.25% | 0.25% | 是 |
| `grug_moe_mhc` | 3.1946 | 6.94% | 0.24% | 0.24% | 是 |
| `grug_moe_simplehc` | 3.1042 | 3.47% | 1.12% | 1.12% | 是 |
| `grug_moe_ihc` | 3.1475 | 3.47% | 0.19% | 0.19% | 是 |

## [Canon ABCD 与短卷积](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=canon_shortconv_ablation)

对照位置化 Canon ABCD 卷积与短卷积（包括输出投影卷积及动态门控）对线性/注意力的收益。

`axis=canon_shortconv` · `anchor=dense_gqa` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `dense_gqa` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `attnres` | 3.2507 | 6.94% | 0.08% | 0.08% | 是 |
| `attnres_full_canon_abcd` | 3.0627 | 12.50% | 0.07% | 0.07% | 是 |
| `canon_depth_lab` | 2.9960 | 11.81% | 0.79% | 0.79% | 是 |
| `ngram_canon_attnres` | 3.0641 | 13.19% | 0.30% | 0.30% | 是 |
| `hydra` | 3.2024 | 0.00% | 0.10% | 0.10% | 是 |
| `sconv_out` | 3.3450 | 6.94% | 0.60% | 0.60% | 是 |
| `sconv_dynamic_out` | 3.2809 | 4.17% | 0.13% | 0.13% | 是 |

## [位置编码与 2 倍长上下文外推](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=pe_longctx_ablation)

在共享 GQA + QK-Norm 骨架下对比 RoPE、NoPE、Partial-RoPE、YaRN、FoPE、ALiBi、DRoPE、Half-Trunc-RoPE 与 PoPE 的 2 倍上下文长度外推表现。

`axis=pe` · `anchor=RoPE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `RoPE` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `NoPE` | 3.1810 | 8.33% | 0.32% | 0.32% | 是 |
| `Partial-RoPE` | 3.2546 | 11.11% | 0.14% | 0.14% | 是 |
| `YaRN` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `FoPE` | 3.2651 | 10.42% | 0.21% | 0.21% | 是 |
| `ALiBi` | 3.1262 | 11.11% | 0.14% | 0.14% | 是 |
| `DRoPE` | 3.3185 | 9.03% | 0.00% | 0.00% | 是 |
| `Half-Trunc-RoPE` | 3.2473 | 9.03% | 0.00% | 0.00% | 是 |
| `PoPE` | 3.6004 | 0.00% | 0.11% | 0.11% | 是 |

## [归一化与前馈网络变体](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=norm_ffn_ablation)

在等 FLOPs 约束下对比 RMSNorm、LayerNorm、Zero-Centered RMSNorm、DyT、Derf、Param-Free RMSNorm 与 SwiGLU、ReLU²、SiTU-GLU、PowLU、ConvSwiGLU 等归一化与前馈组合。

`axis=norm_ffn` · `anchor=RMSNorm+SwiGLU` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `RMSNorm+SwiGLU` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `LayerNorm+SwiGLU` | 3.2537 | 8.33% | 0.65% | 0.65% | 是 |
| `Zero-Centered RMSNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `DyT` | 4.2116 | 0.00% | 0.22% | 0.22% | 是 |
| `Derf` | 4.2653 | 0.00% | 0.40% | 0.40% | 是 |
| `Param-Free RMSNorm` | 3.3527 | 5.56% | 0.35% | 0.35% | 是 |
| `ReLU2 FFN` | 3.0793 | 11.11% | 0.23% | 0.23% | 是 |
| `SiTU-GLU` | 3.3797 | 4.86% | 0.96% | 0.96% | 是 |
| `PowLU FFN` | 3.2002 | 9.72% | 0.94% | 0.94% | 是 |
| `ConvSwiGLU` | 3.4786 | 7.64% | 0.94% | 0.94% | 是 |

## [数值精度与因果 KV 量化](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=precision_kv_quant_ablation)

对照 FP32、FP8、MXFP8、MXFP4+RHT、NVFP4 与因果 KV 量化对输出失真、饱和率及困惑度的影响。

`axis=precision_kv` · `anchor=FP32` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `FP32` | 3.2712 | 7.64% | 0.00% | 0.00% | 是 |
| `BF16` | 3.2709 | 6.94% | 0.00% | 0.00% | 是 |
| `FP8-Block` | 3.2824 | 6.94% | 0.00% | 0.00% | 是 |
| `MXFP8` | 3.2838 | 7.64% | 0.00% | 0.00% | 是 |
| `MXFP4+RHT` | 3.3838 | 6.94% | 0.00% | 0.00% | 是 |
| `NVFP4` | 3.3812 | 4.86% | 0.00% | 0.00% | 是 |
| `NVFP4+SR` | 3.5127 | 4.17% | 0.00% | 0.00% | 是 |
| `FourOverSix` | 3.3481 | 9.72% | 0.00% | 0.00% | 是 |
| `BitNet-1.58` | 3.5123 | 11.81% | 0.00% | 0.00% | 是 |
| `CLA KV-Share` | 3.2846 | 6.25% | 0.57% | 0.57% | 是 |
| `KV-FP8` | 3.2737 | 6.25% | 0.00% | 0.00% | 是 |
| `KV-KIVI-4bit` | 3.2707 | 8.33% | 0.00% | 0.00% | 是 |
| `KV-KIVI-2bit` | 3.3245 | 9.03% | 0.00% | 0.00% | 是 |

## [Pion、MuonH 与训练时程缩放](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=optimizer_pion_horizon_ablation)

在等步数与不同训练时程下对比 Pion 保谱正交优化器与 MuonH、Muon 及 AdamW 的收敛与权重范数轨迹。

`axis=optimizer` · `anchor=AdamW (cosine)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `AdamW (cosine)` | 3.0059 | 11.81% | 0.00% | 0.00% | 是 |
| `Muon (cosine)` | 2.3927 | 9.03% | 0.93% | 0.93% | 是 |
| `Muon (WSD-linear)` | 2.2942 | 8.33% | 0.93% | 0.93% | 是 |
| `Muon (constant)` | 2.3591 | 9.03% | 0.93% | 0.93% | 是 |
| `MuonH (cosine)` | 3.8330 | 14.58% | 0.96% | 0.96% | 是 |
| `Pion (msign, cosine)` | 2.4517 | 4.86% | 0.99% | 0.99% | 是 |
| `Pion (msign, WSD-linear)` | 2.4379 | 6.25% | 0.99% | 0.99% | 是 |
| `Hyperball (cosine)` | 2.4892 | 6.94% | 0.96% | 0.96% | 是 |
| `Polar-Express (cosine)` | 2.3867 | 9.72% | 0.93% | 0.93% | 是 |
| `MuonR (cosine)` | 3.0173 | 7.64% | 0.05% | 0.05% | 是 |
| `AdamW (WSD-linear, 1x)` | 2.6436 | 11.81% | 0.00% | 0.00% | 是 |
| `AdamW (WSD-linear, 2x, wd_only)` | 2.1933 | 14.58% | 0.00% | 0.00% | 是 |
| `AdamW (WSD-linear, 2x, sqrt_t)` | 2.2620 | 9.03% | 0.00% | 0.00% | 是 |
| `Muon (WSD-linear, 2x, sqrt_t)` | 2.1236 | 13.89% | 0.93% | 0.93% | 是 |

## [四次循环 R=4 与 LoopTitan](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=looped_r4_and_looptitan_ablation)

固定微型稀疏专家骨架，以单次前向为对照，测试 PRC 重复两次或四次、嵌入注入和各层独立的 Block-AttnRes 查询。

`axis=loop_moe_r4` · `anchor=Non-Looped Baseline` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Non-Looped Baseline` | 3.2443 | 6.25% | 0.00% | 0.00% | 是 |
| `PRC r=2` | 3.3341 | 9.03% | 0.17% | 0.17% | 是 |
| `PRC r=4` | 3.5029 | 0.00% | 0.76% | 0.76% | 是 |
| `PRC r=4 (Embed Injection)` | 3.6180 | 0.00% | 0.76% | 0.76% | 是 |
| `PRC r=4 + Block-AttnRes (Untied)` | 3.4775 | 4.17% | 0.12% | 0.12% | 是 |

## [MoLT、ALF 与循环分支](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=molt_alf_and_loop_branching_ablation)

固定两次循环，对比 MoLT-R、MoLT-KV、U-MoLT 的跨循环注意力读出、多分支末端混合、滑窗 LoopRes 与 ALF。

`axis=loop_molt_alf` · `anchor=PRC (Standard)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `PRC (Standard)` | 3.2341 | 4.86% | 0.00% | 0.00% | 是 |
| `MoLT-R` | 3.2365 | 11.11% | 0.59% | 0.59% | 是 |
| `MoLT-KV` | 3.5277 | 4.86% | 0.60% | 0.60% | 是 |
| `U-MoLT` | 3.2275 | 10.42% | 0.49% | 0.49% | 是 |
| `Final-Loop Mixture (2x)` | 3.4423 | 11.11% | 1.41% | 1.41% | 是 |
| `LoopRes` | 3.6670 | 4.86% | 0.97% | 0.97% | 是 |
| `ALF Feedback` | 3.6936 | 3.47% | 0.08% | 0.08% | 是 |

## [Loomformer、EFLA 与稀疏前沿](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=loom_olmicro_and_sparse_frontier_ablation)

在同一 NoPE 骨架上比较 QKV 分离的 Block-AttnRes、Loomformer 超连接、线性深度记忆、时序残差、EFLA、Ellipsoid GDN-2、M2RNN、HLA-2 与 Cumulant Sparse。

`axis=mixer_depth_frontier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 3.1810 | 8.33% | 0.00% | 0.00% | 是 |
| `Block-AttnRes (QKV-Split)` | 3.1171 | 13.89% | 0.81% | 0.81% | 是 |
| `Loomformer` | 3.3223 | 2.08% | 0.22% | 0.22% | 是 |
| `LDM` | 4.7356 | 0.00% | 0.37% | 0.37% | 是 |
| `Temporal Residual` | 3.3447 | 6.94% | 0.11% | 0.11% | 是 |
| `EFLA` | 3.6176 | 5.56% | 0.63% | 0.63% | 是 |
| `Stable GDN-2 (Ellipsoid)` | 4.4614 | 0.00% | 0.71% | 0.71% | 是 |
| `M2RNN` | 4.7783 | 0.69% | 0.33% | 0.33% | 是 |
| `HLA-2` | 4.5193 | 1.39% | 1.13% | 1.13% | 是 |
| `Cumulant Sparse` | 3.4193 | 2.78% | 0.19% | 0.19% | 是 |

## [AIR、MuonC 与谱几何优化器](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=air_muonc_and_relu2_geometry_ablation)

在等 FLOPs 下比较 AIR、无调度衰减、MuonC、StiefelMuon、Toner、Muon-SODA、KL-PSGD、FeatureNewtonMuon、ConicLifting、SpectralSphere 与 RowSpectralMuon 的优化器和学习率策略。

`axis=optimizer` · `anchor=AdamW (AIR)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| 实验臂 | Val BPB ↓ | MQAR ↑ | 预检误差 | 累计误差 | 准入 |
|---|---:|---:|---:|---:|---|
| `AdamW (AIR)` | 3.3502 | 3.47% | 0.00% | 0.00% | 是 |
| `AdamW (Scheduleless)` | 3.3791 | 2.78% | 0.00% | 0.00% | 是 |
| `MuonC` | 2.2969 | 8.33% | 0.93% | 0.93% | 是 |
| `MuonC-Hybrid` | 2.2969 | 8.33% | 0.93% | 0.93% | 是 |
| `Stiefel-Muon` | 2.2727 | 11.11% | 0.15% | 0.15% | 是 |
| `MuonT` | 2.2898 | 15.97% | 0.31% | 0.31% | 是 |
| `AdamT` | 2.6313 | 6.25% | 0.02% | 0.02% | 是 |
| `Muon-SODA` | 2.7636 | 9.03% | 1.33% | 1.33% | 是 |
| `KL-PSGD` | 2.7664 | 11.81% | 0.31% | 0.31% | 是 |
| `Feature-Newton-Muon` | 2.3510 | 8.33% | 1.33% | 1.33% | 是 |
| `Conic-Lifting` | 2.2710 | 15.28% | 0.97% | 0.97% | 是 |
| `Spectral-Sphere-Muon` | 2.3100 | 9.72% | 0.95% | 0.95% | 是 |
| `Row-Spectral-Muon` | 2.3033 | 8.33% | 0.94% | 0.94% | 是 |
