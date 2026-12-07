---
title: Ablation Suites (24 Suites)
description: Ablation Suites (24 Suites)
---

Generated directly from the benchmark export. Synthetic tasks probe mechanisms; width calibration is a recorded nuisance adjustment and does not establish rankings at scale.


## [Short-Conv Placement & Gating](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=short_conv_placement)

Vary convolution placement or operator on the same GDN shell.

`axis=short_convolution` · `anchor=None` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `None` | 3.8704 | 3.47% | 0.00% | 0.00% | True |
| `Q-only` | 4.0880 | 0.69% | 0.85% | 0.85% | True |
| `K-only` | 4.3702 | 0.00% | 0.85% | 0.85% | True |
| `K+V` | 4.3833 | 4.17% | 0.56% | 0.56% | True |
| `Tied-KV` | 4.2739 | 0.00% | 0.56% | 0.56% | True |
| `Q+K+V` | 4.2039 | 0.00% | 0.29% | 0.29% | True |
| `Dynamic-Conv` | 4.9538 | 2.78% | 1.08% | 1.08% | True |

## [Hybrid Layer Ratio (NoPE 8L)](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=hybrid_ratio)

Eight fixed layers make 7:1 exact; all layers use NoPE.

`axis=layer_mixers` · `anchor=Pure GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Pure GDN` | 4.7798 | 0.00% | 0.00% | 0.00% | True |
| `7:1` | 4.7604 | 1.39% | 0.95% | 0.95% | True |
| `3:1` | 4.6920 | 0.69% | 0.33% | 0.33% | True |
| `1:1` | 4.2157 | 0.00% | 0.66% | 0.66% | True |
| `Pure GQA` | 3.3663 | 7.64% | 0.92% | 0.92% | True |

## [Attention Modifiers](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=attention_modifiers)

One modifier package at a time; +Smear+Backout and +PairedHead+KeyOffset are bundled joint packages over Dense GQA (qk_norm=False).

`axis=attention_modifier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 3.4255 | 4.86% | 0.00% | 0.00% | True |
| `+QK-Norm` | 3.2712 | 7.64% | 0.58% | 0.58% | True |
| `+LearnableSink` | 3.4264 | 4.17% | 1.40% | 1.40% | True |
| `+HeadwiseGate` | 3.1202 | 7.64% | 0.69% | 0.69% | True |
| `+XSA` | 3.1671 | 4.86% | 0.46% | 0.46% | True |
| `+DiffAttnV2` | 3.1805 | 8.33% | 0.16% | 0.16% | True |
| `+CanonABCD` | 3.5391 | 0.00% | 0.61% | 0.61% | True |
| `+Smear+Backout` | 3.5833 | 2.08% | 0.08% | 0.08% | True |
| `+PairedHead+KeyOffset` | 3.6299 | 0.00% | 0.92% | 0.92% | True |
| `+ISRU-Softcap` | 3.5725 | 0.00% | 0.62% | 0.62% | True |

## [Residual Highways](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=residual_highways)

Fixed dense shell and normalization; vary the depth-routing mechanism.

`axis=residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `PeriNorm` | 3.1739 | 6.94% | 0.74% | 0.74% | True |
| `HC` | 3.4376 | 3.47% | 0.92% | 0.92% | True |
| `mHC` | 3.4377 | 3.47% | 0.68% | 0.68% | True |
| `mHC-lite` | 3.3492 | 2.08% | 1.14% | 1.14% | True |
| `SimpleHC` | 3.3406 | 4.86% | 1.13% | 1.13% | True |
| `AttnRes` | 3.2507 | 6.94% | 0.08% | 0.08% | True |
| `Block-AttnRes` | 3.2841 | 7.64% | 1.02% | 1.02% | True |
| `MHAR` | 3.2965 | 9.03% | 0.24% | 0.24% | True |
| `nGPT` | 3.3901 | 9.72% | 0.29% | 0.29% | True |
| `MUDD` | 3.3688 | 12.50% | 0.99% | 0.99% | True |
| `Model Carving` | 3.2628 | 6.25% | 0.18% | 0.18% | True |

## [AttnRes 2×2×2 Factorial](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=attnres_2x2x2_factorial)

Eight cells and twelve single-factor edges; anchor deltas alone are not causal main effects.

`axis=attnres_factorial` · `anchor=embed=True,init=zero,separate=True` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `embed=True,init=zero,separate=True` | 3.2704 | 9.03% | 0.00% | 0.00% | True |
| `embed=True,init=zero,separate=False` | 3.2830 | 6.94% | 1.38% | 1.38% | True |
| `embed=True,init=prev_focus,separate=True` | 4.1575 | 0.00% | 0.00% | 0.00% | True |
| `embed=True,init=prev_focus,separate=False` | 3.9303 | 3.47% | 1.38% | 1.38% | True |
| `embed=False,init=zero,separate=True` | 3.2993 | 4.86% | 0.93% | 0.93% | True |
| `embed=False,init=zero,separate=False` | 3.2750 | 9.03% | 0.03% | 0.03% | True |
| `embed=False,init=prev_focus,separate=True` | 4.1566 | 0.69% | 0.93% | 0.93% | True |
| `embed=False,init=prev_focus,separate=False` | 3.8636 | 0.00% | 0.03% | 0.03% | True |

## [MoE Load Balancing](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=moe_balancing)

Fixed expert inventory; Shared-Pool toggles sharing against Aux-Loss.

`axis=moe_routing_policy` · `anchor=Aux-Loss` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Aux-Loss` | 3.3712 | 8.33% | 0.00% | 0.00% | True |
| `Loss-Free Bias` | 3.4183 | 9.03% | 0.11% | 0.11% | True |
| `Quantile Balance` | 3.3556 | 11.81% | 0.10% | 0.10% | True |
| `Causal MQB` | 3.3087 | 7.64% | 0.14% | 0.14% | True |
| `Hash` | 3.2340 | 5.56% | 0.11% | 0.11% | True |
| `Zero-Expert Top-P` | 3.3940 | 7.64% | 1.04% | 1.04% | True |
| `Shared-Pool` | 3.4005 | 1.39% | 0.13% | 0.13% | True |
| `No-ReNorm Softmax` | 3.4089 | 5.56% | 0.02% | 0.02% | True |

## [Loop Depth (Triple-Aligned)](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=loop_depth_triple_aligned)

Two repeats per arm except URM (four, final two differentiated); loop_mode=none executes once. URM is a bundled intervention. Report parameter/cache gaps.

`axis=loop_mode` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `ABCABC (2x)` | 3.4720 | 4.86% | 0.66% | 0.66% | True |
| `Huginn (2x)` | 3.4466 | 4.86% | 1.09% | 1.09% | True |
| `Ouro Multi-Exit` | 3.6932 | 4.86% | 1.14% | 1.14% | True |
| `DeepLoop` | 3.4256 | 4.86% | 0.66% | 0.66% | True |
| `UT-ACT` | 3.6116 | 4.17% | 0.86% | 0.86% | True |
| `PLT` | 3.7051 | 0.00% | 0.80% | 0.80% | True |
| `DiscoLoop` | 4.3165 | 0.00% | 1.26% | 1.26% | True |
| `Untied Depth-Matched Dense (6 layers)` | 3.3717 | 4.17% | 0.91% | 0.91% | True |
| `URM (ConvSwiGLU+TBPTL)` | 3.4866 | 7.64% | 0.03% | 0.03% | True |

## [Optimizer Comparison](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=optimizer_comparison)

Optimizer-inclusive IsoFLOP comparison with matched seed, batches, token budget, and WSD-SH LR tuning; FFN capacity and bounded model-width changes are recorded nuisance adjustments.

`axis=optimizer` · `anchor=AdamW` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW` | 2.6144 | 16.67% | 0.00% | 0.00% | True |
| `Muon` | 2.3012 | 9.03% | 0.93% | 0.93% | True |
| `NorMuon` | 2.3002 | 8.33% | 0.93% | 0.93% | True |
| `Contra→Soft-Muon` | 2.4142 | 8.33% | 0.64% | 0.64% | True |
| `Hyperball` | 2.3684 | 8.33% | 0.96% | 0.96% | True |
| `MuonH` | 2.2875 | 15.97% | 0.96% | 0.96% | True |
| `SSO` | 2.3842 | 9.72% | 0.12% | 0.12% | True |
| `SOAP` | 2.7358 | 10.42% | 0.02% | 0.02% | True |
| `Dion` | 2.3306 | 11.11% | 0.64% | 0.64% | True |
| `MARS` | 2.5805 | 18.06% | 0.02% | 0.02% | True |
| `PolarAdamW` | 2.2961 | 12.50% | 0.64% | 0.64% | True |
| `Scion` | 2.2763 | 15.97% | 0.64% | 0.64% | True |
| `Adam-atan2` | 2.6154 | 13.89% | 0.01% | 0.01% | True |
| `ANVIL` | 2.2899 | 11.81% | 1.38% | 1.38% | True |
| `Streaming-Muon` | 2.3098 | 7.64% | 1.01% | 1.01% | True |
| `Cautious AdamW` | 2.5670 | 9.03% | 0.02% | 0.02% | True |
| `GaLore` | 2.7454 | 3.47% | 0.40% | 0.40% | True |
| `Lion` | 3.1667 | 6.25% | 0.01% | 0.01% | True |
| `Schedule-Free` | 2.5650 | 20.83% | 0.03% | 0.03% | True |
| `Transport-Muon` | 2.6157 | 7.64% | 0.64% | 0.64% | True |
| `MuonR` | 2.8911 | 6.25% | 0.05% | 0.05% | True |
| `Echelon` | 2.4070 | 11.11% | 0.64% | 0.64% | True |
| `MuonClip` | 2.3151 | 10.42% | 1.07% | 1.07% | True |
| `Cautious Muon` | 2.2811 | 14.58% | 0.94% | 0.94% | True |
| `AdEMAMix` | 2.6038 | 15.28% | 0.01% | 0.01% | True |
| `PSGD-Kron` | 2.7665 | 11.81% | 0.31% | 0.31% | True |
| `Shampoo` | 2.4824 | 11.11% | 0.29% | 0.29% | True |
| `Polar-Express` | 2.3033 | 9.03% | 0.93% | 0.93% | True |
| `Newton-Muon` | 2.3616 | 6.94% | 0.95% | 0.95% | True |
| `Pion` | 2.3782 | 10.42% | 0.99% | 0.99% | True |
| `MuonC` | 2.2969 | 8.33% | 0.93% | 0.93% | True |
| `MuonC-Hybrid` | 2.2969 | 8.33% | 0.93% | 0.93% | True |
| `Stiefel-Muon` | 2.2727 | 11.11% | 0.15% | 0.15% | True |
| `MuonT` | 2.2898 | 15.97% | 0.31% | 0.31% | True |
| `AdamT` | 2.6313 | 6.25% | 0.02% | 0.02% | True |
| `Muon-SODA` | 2.7636 | 9.03% | 1.33% | 1.33% | True |
| `KL-PSGD` | 2.7664 | 11.81% | 0.31% | 0.31% | True |
| `Feature-Newton-Muon` | 2.3510 | 8.33% | 1.33% | 1.33% | True |
| `Conic-Lifting` | 2.2710 | 15.28% | 0.97% | 0.97% | True |
| `Spectral-Sphere-Muon` | 2.3100 | 9.72% | 0.95% | 0.95% | True |
| `Row-Spectral-Muon` | 2.3033 | 8.33% | 0.94% | 0.94% | True |

## [Linear & SSM Families](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=linear_families_isoflop)

Common NoPE shell; QKVO-RoPE is an explicit DeltaNet variant.

`axis=mixer_mechanism` · `anchor=GDN` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GDN` | 4.4337 | 0.00% | 0.00% | 0.00% | True |
| `Stable GDN-2` | 4.4290 | 0.00% | 0.54% | 0.54% | True |
| `KDA` | 4.2965 | 0.00% | 0.52% | 0.52% | True |
| `DeltaNet` | 4.2929 | 0.69% | 1.12% | 1.12% | True |
| `Stable GDN-2 (D-Clamp)` | 4.4308 | 1.39% | 1.01% | 1.01% | True |
| `Stable GDN-2 (j-Proj)` | 4.4090 | 1.39% | 0.56% | 0.56% | True |
| `DeltaNet+QKVO-RoPE` | 4.2297 | 3.47% | 0.34% | 0.34% | True |
| `GLA` | 4.1691 | 2.08% | 1.27% | 1.27% | True |
| `Mamba-2` | 3.2496 | 11.11% | 0.26% | 0.26% | True |
| `Mamba-3` | 4.4916 | 0.69% | 0.31% | 0.31% | True |
| `RWKV-7` | 4.2277 | 2.78% | 0.40% | 0.40% | True |
| `HGRN2` | 4.0310 | 0.00% | 0.89% | 0.89% | True |
| `DeltaProduct` | 4.7358 | 1.39% | 0.83% | 0.83% | True |
| `MoM/SSE` | 4.3280 | 1.39% | 0.75% | 0.75% | True |
| `Comba` | 4.3034 | 0.00% | 0.34% | 0.34% | True |
| `GSA2` | 3.6861 | 2.08% | 0.99% | 0.99% | True |
| `ELU-QKNorm` | 3.7029 | 2.08% | 0.46% | 0.46% | True |
| `TTT-MLP` | 3.0477 | 7.64% | 0.09% | 0.09% | True |
| `LaCT` | 3.1410 | 9.03% | 0.89% | 0.89% | True |

## [Sparse, MLA & KV-Sharing](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=sparse_and_kv_families)

Common NoPE shell and disabled QK norm permit valid MLA comparison; IndexCache toggles DSA sharing.

`axis=mixer_mechanism` · `anchor=GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA` | 3.3611 | 6.94% | 0.00% | 0.00% | True |
| `MLA` | 3.3874 | 6.25% | 0.90% | 0.90% | True |
| `YOCO` | 3.3331 | 4.86% | 0.20% | 0.20% | True |
| `HySparse2` | 3.3478 | 10.42% | 0.18% | 0.18% | True |
| `DSA` | 3.8711 | 6.25% | 0.01% | 0.01% | True |
| `IndexCache` | 3.7053 | 0.00% | 1.14% | 1.14% | True |
| `NSA` | 3.6538 | 4.86% | 0.51% | 0.51% | True |
| `MoBA` | 3.6937 | 0.69% | 0.21% | 0.21% | True |
| `QSA` | 3.4933 | 0.00% | 0.18% | 0.18% | True |
| `Seer` | 3.6824 | 1.39% | 0.44% | 0.44% | True |
| `COBS` | 3.7686 | 0.69% | 0.23% | 0.23% | True |
| `WallAttn` | 3.8045 | 0.00% | 0.75% | 0.75% | True |
| `FoX` | 3.0254 | 11.81% | 0.88% | 0.88% | True |
| `Entmax` | 3.4053 | 11.11% | 0.24% | 0.24% | True |

## [Loop × MoE 2×2 Factorial](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=loop_moe_2x2_factorial)

Dense/MoE × one pass/PRC two repeats, with untied six-layer controls. Width calibration is a recorded nuisance adjustment.

`axis=loop_moe_factorial` · `anchor=Dense (1x)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense (1x)` | 2.9860 | 13.19% | 0.00% | 0.00% | True |
| `MoE (1x)` | 3.1875 | 7.64% | 0.03% | 0.03% | True |
| `Dense PRC (2x)` | 3.1803 | 6.94% | 0.01% | 0.01% | True |
| `MoE PRC (2x)` | 3.3021 | 6.25% | 0.28% | 0.28% | True |
| `Untied Depth-Matched Dense` | 3.0767 | 7.64% | 0.08% | 0.08% | True |
| `Untied Depth-Matched MoE` | 3.1981 | 7.64% | 0.17% | 0.17% | True |

## [Looped MoE Design Space](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=looped_moe_design_space)

Paired recurrent expert packages; bundled router, normalization and depth changes are explicitly descriptive.

`axis=loop_moe_design` · `anchor=PRC-MoE (Shared Router)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PRC-MoE (Shared Router)` | 3.3992 | 3.47% | 0.00% | 0.00% | True |
| `LOOM (Per-Step Router + PostNorm)` | 3.2726 | 15.28% | 0.17% | 0.17% | True |
| `Step-Conditioned Router` | 3.3778 | 4.17% | 0.01% | 0.01% | True |
| `LoopMoE (IterAdaLN)` | 3.1783 | 9.72% | 0.11% | 0.11% | True |
| `FOIL` | 3.5290 | 0.00% | 0.13% | 0.13% | True |
| `Shared-Pool PRC-MoE` | 3.2677 | 7.64% | 0.37% | 0.37% | True |
| `LatentMoE-PRC` | 3.4693 | 0.00% | 0.22% | 0.22% | True |
| `Ouro-MoE` | 3.3573 | 7.64% | 0.10% | 0.10% | True |
| `MoR-MoE` | 3.4093 | 9.72% | 0.38% | 0.38% | True |
| `YOCO-U-MoE` | 3.4503 | 6.94% | 0.00% | 0.00% | True |

## [Residual Highways × Looped MoE](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=residual_highways_x_looped_moe)

Fixed PRC sparse-expert core; residual routing or the declared Canon convolution package varies.

`axis=loop_moe_residual` · `anchor=PreNorm` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PreNorm` | 3.3992 | 3.47% | 0.00% | 0.00% | True |
| `DeepLoop` | 3.2886 | 5.56% | 0.52% | 0.52% | True |
| `mHC` | 3.3564 | 10.42% | 0.34% | 0.34% | True |
| `mHC-lite` | 3.3372 | 1.39% | 0.55% | 0.55% | True |
| `SimpleHC` | 3.3112 | 4.86% | 0.57% | 0.57% | True |
| `Block-AttnRes (Tied Q)` | 3.2226 | 4.86% | 0.65% | 0.65% | True |
| `Block-AttnRes (Untied Q)` | 3.2340 | 6.94% | 0.65% | 0.65% | True |
| `MSAR` | 3.6528 | 4.86% | 0.52% | 0.52% | True |
| `Canon ABCD` | 3.4996 | 3.47% | 0.68% | 0.68% | True |

## [Cross-Axis Hybrid & Memory × Loop MoE](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=cross_axis_hybrid_and_memory_loop_moe)

Declared mixer/memory packages over a PRC expert core; Engram one-pass control isolates recurrence.

`axis=loop_moe_cross_axis` · `anchor=GQA PRC-MoE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `GQA PRC-MoE` | 3.5557 | 4.17% | 0.00% | 0.00% | True |
| `+SharedKV` | 3.6293 | 4.86% | 0.69% | 0.69% | True |
| `KDA+MLA PRC-MoE (+SharedKV)` | 3.7889 | 5.56% | 0.37% | 0.37% | True |
| `GDN+DSA PRC-MoE` | 3.8959 | 0.00% | 0.84% | 0.84% | True |
| `Engram + MoE (1x)` | 3.2422 | 5.56% | 0.45% | 0.45% | True |
| `Engram + PRC-MoE` | 3.3410 | 6.94% | 0.39% | 0.39% | True |
| `Over-Embedding + PRC-MoE` | 3.4961 | 4.17% | 0.58% | 0.58% | True |
| `PRC-MoE + HeadwiseGate + XSA` | 2.9778 | 13.19% | 0.53% | 0.53% | True |

## [MoE Residuals (Grug 240 TPP)](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=moe_residual_240tpp)

Compares PreNorm, HC, mHC, SimpleHC, and iHC residual streams over the Grug MoE architecture under matched algorithmic MoE compute at T0-v2 micro scale (240-TPP targets live on T2/T3 cluster).

`axis=moe_residual` · `anchor=grug_moe` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `grug_moe` | 3.0880 | 8.33% | 0.00% | 0.00% | True |
| `grug_moe_hc` | 3.2254 | 4.17% | 0.25% | 0.25% | True |
| `grug_moe_mhc` | 3.1946 | 6.94% | 0.24% | 0.24% | True |
| `grug_moe_simplehc` | 3.1042 | 3.47% | 1.12% | 1.12% | True |
| `grug_moe_ihc` | 3.1475 | 3.47% | 0.19% | 0.19% | True |

## [Canon ABCD & Short-Conv](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=canon_shortconv_ablation)

Compares Dense GQA, AttnRes, Canon-ABCD depth variants, N-gram Canon AttnRes, Hydra, and output-side ShortConv placements; note that Canon/Hydra presets bundle ffn='relu2' (and N-gram memory, gating, or softcap packages) against SwiGLU baselines.

`axis=canon_shortconv` · `anchor=dense_gqa` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `dense_gqa` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `attnres` | 3.2507 | 6.94% | 0.08% | 0.08% | True |
| `attnres_full_canon_abcd` | 3.0627 | 12.50% | 0.07% | 0.07% | True |
| `canon_depth_lab` | 2.9960 | 11.81% | 0.79% | 0.79% | True |
| `ngram_canon_attnres` | 3.0641 | 13.19% | 0.30% | 0.30% | True |
| `hydra` | 3.2024 | 0.00% | 0.10% | 0.10% | True |
| `sconv_out` | 3.3450 | 6.94% | 0.60% | 0.60% | True |
| `sconv_dynamic_out` | 3.2809 | 4.17% | 0.13% | 0.13% | True |

## [Positional Encoding & 2× Context](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=pe_longctx_ablation)

Controlled positional encoding ablation over a shared GQA + QK-Norm shell with 2x context-length extrapolation evaluation.

`axis=pe` · `anchor=RoPE` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `RoPE` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `NoPE` | 3.1810 | 8.33% | 0.32% | 0.32% | True |
| `Partial-RoPE` | 3.2546 | 11.11% | 0.14% | 0.14% | True |
| `YaRN` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `FoPE` | 3.2651 | 10.42% | 0.21% | 0.21% | True |
| `ALiBi` | 3.1262 | 11.11% | 0.14% | 0.14% | True |
| `DRoPE` | 3.3185 | 9.03% | 0.00% | 0.00% | True |
| `Half-Trunc-RoPE` | 3.2473 | 9.03% | 0.00% | 0.00% | True |
| `PoPE` | 3.6004 | 0.00% | 0.11% | 0.11% | True |

## [Normalization & FFN Variants](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=norm_ffn_ablation)

Controlled comparison of normalization layers (including weight-decayed Zero-Centered RMSNorm) and gated/polynomial FFN activations.

`axis=norm_ffn` · `anchor=RMSNorm+SwiGLU` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `RMSNorm+SwiGLU` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `LayerNorm+SwiGLU` | 3.2537 | 8.33% | 0.65% | 0.65% | True |
| `Zero-Centered RMSNorm` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `DyT` | 4.2116 | 0.00% | 0.22% | 0.22% | True |
| `Derf` | 4.2653 | 0.00% | 0.40% | 0.40% | True |
| `Param-Free RMSNorm` | 3.3527 | 5.56% | 0.35% | 0.35% | True |
| `ReLU2 FFN` | 3.0793 | 11.11% | 0.23% | 0.23% | True |
| `SiTU-GLU` | 3.3797 | 4.86% | 0.96% | 0.96% | True |
| `PowLU FFN` | 3.2002 | 9.72% | 0.94% | 0.94% | True |
| `ConvSwiGLU` | 3.4786 | 7.64% | 0.94% | 0.94% | True |

## [Precision & Causal KV Quantization](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=precision_kv_quant_ablation)

Simulated low-precision Linear STE, stochastic rounding, BitNet-1.58, causal KV-cache quantization (FP8/KIVI-4/KIVI-2), and CLA KV sharing over GQA.

`axis=precision_kv` · `anchor=FP32` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `FP32` | 3.2712 | 7.64% | 0.00% | 0.00% | True |
| `BF16` | 3.2709 | 6.94% | 0.00% | 0.00% | True |
| `FP8-Block` | 3.2824 | 6.94% | 0.00% | 0.00% | True |
| `MXFP8` | 3.2838 | 7.64% | 0.00% | 0.00% | True |
| `MXFP4+RHT` | 3.3838 | 6.94% | 0.00% | 0.00% | True |
| `NVFP4` | 3.3812 | 4.86% | 0.00% | 0.00% | True |
| `NVFP4+SR` | 3.5127 | 4.17% | 0.00% | 0.00% | True |
| `FourOverSix` | 3.3481 | 9.72% | 0.00% | 0.00% | True |
| `BitNet-1.58` | 3.5123 | 11.81% | 0.00% | 0.00% | True |
| `CLA KV-Share` | 3.2846 | 6.25% | 0.57% | 0.57% | True |
| `KV-FP8` | 3.2737 | 6.25% | 0.00% | 0.00% | True |
| `KV-KIVI-4bit` | 3.2707 | 8.33% | 0.00% | 0.00% | True |
| `KV-KIVI-2bit` | 3.3245 | 9.03% | 0.00% | 0.00% | True |

## [Pion, MuonH & Horizon Scaling](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=optimizer_pion_horizon_ablation)

Optimizer comparison crossing AdamW, Muon, MuonH, Pion, Hyperball, Polar-Express, and MuonR with cosine, WSD-linear, constant, and live 2x-horizon wd_only vs sqrt_t scaling; MuonH (cosine) sets tie_embeddings=False (untied input/output embeddings) and 2x-horizon arms run under comparison_basis='horizon_scaling'.

`axis=optimizer` · `anchor=AdamW (cosine)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW (cosine)` | 3.0059 | 11.81% | 0.00% | 0.00% | True |
| `Muon (cosine)` | 2.3927 | 9.03% | 0.93% | 0.93% | True |
| `Muon (WSD-linear)` | 2.2942 | 8.33% | 0.93% | 0.93% | True |
| `Muon (constant)` | 2.3591 | 9.03% | 0.93% | 0.93% | True |
| `MuonH (cosine)` | 3.8330 | 14.58% | 0.96% | 0.96% | True |
| `Pion (msign, cosine)` | 2.4517 | 4.86% | 0.99% | 0.99% | True |
| `Pion (msign, WSD-linear)` | 2.4379 | 6.25% | 0.99% | 0.99% | True |
| `Hyperball (cosine)` | 2.4892 | 6.94% | 0.96% | 0.96% | True |
| `Polar-Express (cosine)` | 2.3867 | 9.72% | 0.93% | 0.93% | True |
| `MuonR (cosine)` | 3.0173 | 7.64% | 0.05% | 0.05% | True |
| `AdamW (WSD-linear, 1x)` | 2.6436 | 11.81% | 0.00% | 0.00% | True |
| `AdamW (WSD-linear, 2x, wd_only)` | 2.1933 | 14.58% | 0.00% | 0.00% | True |
| `AdamW (WSD-linear, 2x, sqrt_t)` | 2.2620 | 9.03% | 0.00% | 0.00% | True |
| `Muon (WSD-linear, 2x, sqrt_t)` | 2.1236 | 13.89% | 0.93% | 0.93% | True |

## [Looped R=4 & LoopTitan](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=looped_r4_and_looptitan_ablation)

Matched micro sparse-expert shell comparing 1x non-looped control against r=2/r=4 PRC recurrence, embedding injection, and untied Block-AttnRes queries.

`axis=loop_moe_r4` · `anchor=Non-Looped Baseline` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Non-Looped Baseline` | 3.2443 | 6.25% | 0.00% | 0.00% | True |
| `PRC r=2` | 3.3341 | 9.03% | 0.17% | 0.17% | True |
| `PRC r=4` | 3.5029 | 0.00% | 0.76% | 0.76% | True |
| `PRC r=4 (Embed Injection)` | 3.6180 | 0.00% | 0.76% | 0.76% | True |
| `PRC r=4 + Block-AttnRes (Untied)` | 3.4775 | 4.17% | 0.12% | 0.12% | True |

## [MoLT, ALF & Loop Branching](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=molt_alf_and_loop_branching_ablation)

Fixed two-pass recurrent shell comparing cross-loop attention readout (MoLT-R/MoLT-KV/U-MoLT), multi-branch terminal core mixture, sliding-window LoopRes, and ALF.

`axis=loop_molt_alf` · `anchor=PRC (Standard)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `PRC (Standard)` | 3.2341 | 4.86% | 0.00% | 0.00% | True |
| `MoLT-R` | 3.2365 | 11.11% | 0.59% | 0.59% | True |
| `MoLT-KV` | 3.5277 | 4.86% | 0.60% | 0.60% | True |
| `U-MoLT` | 3.2275 | 10.42% | 0.49% | 0.49% | True |
| `Final-Loop Mixture (2x)` | 3.4423 | 11.11% | 1.41% | 1.41% | True |
| `LoopRes` | 3.6670 | 4.86% | 0.97% | 0.97% | True |
| `ALF Feedback` | 3.6936 | 3.47% | 0.08% | 0.08% | True |

## [Loomformer, EFLA & Sparse Frontier](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=loom_olmicro_and_sparse_frontier_ablation)

Shared NoPE shell comparing QKV-split Block-AttnRes, Loomformer hyper-connections, Linear Depth Memory, Temporal Residuals, EFLA, Ellipsoid GDN-2, M2RNN, HLA-2, and Cumulant Sparse.

`axis=mixer_depth_frontier` · `anchor=Dense GQA` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `Dense GQA` | 3.1810 | 8.33% | 0.00% | 0.00% | True |
| `Block-AttnRes (QKV-Split)` | 3.1171 | 13.89% | 0.81% | 0.81% | True |
| `Loomformer` | 3.3223 | 2.08% | 0.22% | 0.22% | True |
| `LDM` | 4.7356 | 0.00% | 0.37% | 0.37% | True |
| `Temporal Residual` | 3.3447 | 6.94% | 0.11% | 0.11% | True |
| `EFLA` | 3.6176 | 5.56% | 0.63% | 0.63% | True |
| `Stable GDN-2 (Ellipsoid)` | 4.4614 | 0.00% | 0.71% | 0.71% | True |
| `M2RNN` | 4.7783 | 0.69% | 0.33% | 0.33% | True |
| `HLA-2` | 4.5193 | 1.39% | 1.13% | 1.13% | True |
| `Cumulant Sparse` | 3.4193 | 2.78% | 0.19% | 0.19% | True |

## [AIR, MuonC & Spectral Geometry](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=air_muonc_and_relu2_geometry_ablation)

IsoFLOP optimizer & LR schedule ablation covering AIR, scheduleless decay, MuonC, StiefelMuon, Toner, Muon-SODA, KL-PSGD, FeatureNewtonMuon, ConicLifting, SpectralSphere, and RowSpectralMuon.

`axis=optimizer` · `anchor=AdamW (AIR)` · `comparison=iso_flops`
`steps=36` · `seed=42` · `preflight=1.5%` · `cumulative=2.0%`

| Arm | Val BPB ↓ | MQAR ↑ | Preflight error | Cumulative error | Admitted |
|---|---:|---:|---:|---:|---|
| `AdamW (AIR)` | 3.3502 | 3.47% | 0.00% | 0.00% | True |
| `AdamW (Scheduleless)` | 3.3791 | 2.78% | 0.00% | 0.00% | True |
| `MuonC` | 2.2969 | 8.33% | 0.93% | 0.93% | True |
| `MuonC-Hybrid` | 2.2969 | 8.33% | 0.93% | 0.93% | True |
| `Stiefel-Muon` | 2.2727 | 11.11% | 0.15% | 0.15% | True |
| `MuonT` | 2.2898 | 15.97% | 0.31% | 0.31% | True |
| `AdamT` | 2.6313 | 6.25% | 0.02% | 0.02% | True |
| `Muon-SODA` | 2.7636 | 9.03% | 1.33% | 1.33% | True |
| `KL-PSGD` | 2.7664 | 11.81% | 0.31% | 0.31% | True |
| `Feature-Newton-Muon` | 2.3510 | 8.33% | 1.33% | 1.33% | True |
| `Conic-Lifting` | 2.2710 | 15.28% | 0.97% | 0.97% | True |
| `Spectral-Sphere-Muon` | 2.3100 | 9.72% | 0.95% | 0.95% | True |
| `Row-Spectral-Muon` | 2.3033 | 8.33% | 0.94% | 0.94% | True |
