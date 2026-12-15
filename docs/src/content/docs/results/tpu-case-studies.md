---
title: Cloud TPU 2B Empirical Case Studies
description: Controlled 2B-token Cloud TPU v5e/v5p empirical results across five public open corpora (v0.2.0).
---

TinyArch Lab v0.2.0 adds public empirical case studies run on Cloud TPU `v5e` and `v5p` across **five public open corpora** (`FineWeb-Edu`, `Dolma 3`, `ClimbMix`, `DCLM`, and `Atlantic-CC v1.0`), persisted in machine-readable form at [`results/tpu_studies/v020_tpu_2b_empirical_studies.json`](https://github.com/ZaychikLiu/tinyarch-lab/blob/main/results/tpu_studies/v020_tpu_2b_empirical_studies.json).

:::note[Strict Scope & Scaling Boundary]
These `2B-token` studies (`7,629` steps) document controlled mechanism ablations rather than full cluster scaling sweeps. The `T0-v2` micro-CPU ledger (`d=32`) remains untouched, and all `130` formal scaling cells across `T1-Bridge`, `T2-50B`, `T3`, and `Fixed-TPP` remain strictly `status: "open"`. Within each table below, held-out BPB is compared **only within the fixed held-out split and exact byte denominator of that corpus and hardware track**.
:::

## 1. Scaled BlockAttnRes & Loop Untying (`Dolma 3` Pure Dense `2B`, TPU `v5e`)

Setting `bs=32, ga=4` (`7,629` steps; `MHAR4` variants use `bs=16, ga=8` to match global batch within `v5e` HBM) on the fixed `Dolma 3` held-out split (`9,961,472` tokens / `40,892,522` bytes):

- **Causal fix for single-head `Block AttnRes (H=1)`**: Enabling `attnres_scale_sqrt_d=True` (dividing depth-attention dot products by $\sqrt{d_{\text{model}}}$ for `H=1` and $\sqrt{d_h}$ for `H>1` in `AttnResAggregator`) lowers `Dense L12 + BlockAttnRes (H=1)` by **`-8.83 mBPB`** on `Dolma 3` (`1.021533` $\to$ **`1.012706`** mean across seeds `47, 48`, seed spread `0.024 mBPB`), surpassing `4`-head `Dense L12 + MHAR4` (`1.016667`) while keeping near-2x throughput (`223.3K–231.7K tok/s`, `MFU 0.257–0.270`).
- **Iteration untying (`loop_untied_attn`)**: Untying attention per loop step (`Dense K3 + UntiedAttn`, `140.21M` params) improves `Dense K3` (`1.034012`) by **`-8.74 mBPB`** (`1.025276` mean across seeds `47, 48`) on `Dolma 3` and by `-5.12 mBPB` vs `Dense L12` on `FineWeb-Edu` (`0.953799` mean across seeds `47, 48` vs `0.958920`), with <`0.25 mBPB` difference whether `norm1` is shared or untied. Combining with `GV` (`Dense K3 + UntiedAttn + GV`, `140.35M`) reaches `1.014857` (beat `Dense L16` `1.019000` with `21.1%` fewer parameters), and `Dense K3 + UntiedAttn + MHAR4` reaches `1.014285`.

| Variant (Pure Dense `v5e`, `Dolma 3`) | Seed `47` BPB ↓ | Seed `48` BPB ↓ | Mean BPB ↓ | Δ vs `Dense L12` (mBPB) | `MFU` Range |
|---|---:|---:|---:|---:|---|
| `Dense L12 + Scaled BlockAttnRes` (`scale_sqrt_d=True`) | `1.012694` | `1.012718` | **`1.012706`** | **`-20.23`** | `0.257–0.270` |
| `Dense K3 + UntiedAttn + MHAR4` (`bs=16, ga=8`) | `1.014746` | `1.013823` | `1.014285` | `-18.65` | `0.117–0.146` |
| `Dense K3 + UntiedAttn + GV` | `1.014687` | `1.015026` | `1.014857` | `-18.08` | `0.168–0.188` |
| `Dense L12 + MHAR4` (`bs=16, ga=8`) | `1.017924` | `1.015409` | `1.016667` | `-16.27` | `0.126–0.158` |
| `Dense L16` (16 physical layers) | `1.018471` | `1.019529` | `1.019000` | `-13.94` | `0.303–0.337` |
| `Dense L12 + VRes` | `1.020199` | `1.019407` | `1.019803` | `-13.14` | `0.322–0.323` |
| `Dense K3 + MHAR4` (`bs=16, ga=8`) | `1.019536` | `1.020972` | `1.020254` | `-12.68` | `0.130–0.132` |
| `Dense L12 + GV` | `1.020063` | `1.021636` | `1.020850` | `-12.09` | `0.297–0.335` |
| `Dense L12 + BlockAttnRes` (unscaled `H=1`) | `1.021533` | — | `1.021533` | `-11.41` | `0.259–0.261` |
| `Dense K3 + GV` | `1.023322` | `1.022318` | `1.022820` | `-10.12` | `0.220–0.250` |
| `Dense K3 + UntiedAttn` | `1.025078` | `1.025474` | `1.025276` | `-7.66` | `~0.280` |
| `Dense L12 + XSA` | `1.030271` | — | `1.030271` | `-2.67` | `0.321–0.344` |
| `Dense L12` (**anchor**) | `1.033188` | `1.032688` | `1.032938` | `0.00` | `~0.351` |
| `Dense K3` (`4L x 3 loops`) | `1.033378` | `1.034645` | `1.034012` | `+1.07` | `0.349–0.354` |
| `Dense L12 + CED` | `1.037192` | — | `1.037192` | `+4.25` | `0.349–0.354` |
| `Dense L12 + CLA` | `1.042790` | — | `1.042790` | `+9.85` | `~0.349` |

## 2. `FineWeb-Edu` Pure Dense `2B` Control (`v5e`)

On the `FineWeb-Edu` held-out split (`8,126,464` tokens / `37,472,620` bytes, `bs=32, ga=4`, `7,629` steps):

| Variant (Pure Dense `v5e`, `FineWeb-Edu`) | Seed `47` BPB ↓ | Seed `48` BPB ↓ | Mean BPB ↓ | Δ vs `Dense L12` (mBPB) |
|---|---:|---:|---:|---:|
| `Dense L16` | `0.945225` | — | `0.945225` | `-13.70` |
| `Dense L12 + MHAR4` | `0.946039` | — | `0.946039` | `-12.88` |
| `Dense K3 + GV` | `0.950493` | — | `0.950493` | `-8.43` |
| `Dense L12 + GV` | `0.951751` | — | `0.951751` | `-7.17` |
| `Dense L12 + VRes` | `0.952217` | — | `0.952217` | `-6.70` |
| `Dense L12 + BlockAttnRes` (unscaled `H=1`) | `0.952785` | — | `0.952785` | `-6.14` |
| `Dense K3 + UntiedAttn` | `0.953497` | `0.954101` | `0.953799` | `-5.12` |
| `Dense L12` (**anchor**) | `0.958920` | — | `0.958920` | `0.00` |
| `Dense K3` | `0.959004` | — | `0.959004` | `+0.08` |
| `Dense L12 + CED` | `0.962567` | — | `0.962567` | `+3.65` |
| `Dense L12 + CLA` | `0.968461` | — | `0.968461` | `+9.54` |

## 3. Open-Corpus Sensitivity & Multi-Seed Variance (MoE `2B`, TPU `v5p`)

Comparing paired `MoE 2B` runs (`bs=64, ga=2`, `7,629` steps) across `FineWeb-Edu`, `ClimbMix`, `DCLM`, `Dolma 3`, and `Atlantic-CC v1.0` highlights why single-seed web-only evaluations can mislead:

- **Unscaled `BlockAttnRes (H=1)` shows strong seed bimodality on multi-domain / dense mixes**: paired deltas against same-seed `Deep` span `+6.96 / -6.32 / -9.72 mBPB` across seeds `42 / 43 / 44` on `Dolma 3` (spread `16.68 mBPB`) and `+0.71 / -4.58 / -6.30 mBPB` on `ClimbMix` (spread `7.01 mBPB`), whereas `MHAR4 (H=4)` stays uniformly strong across all seeds (`-10.83` to `-19.87 mBPB`).
- **`XSA` & `VRes` scale strongly with multi-domain diversity**: `Deep + XSA` improves only `-0.53 / -1.64 mBPB` on `FineWeb-Edu` vs `-4.19 / -3.63 mBPB` on `Dolma 3`; `Deep + VRes` nearly doubles from `-6.18..-7.80 mBPB` on single-domain web corpora to `-13.29 / -13.67 mBPB` on `Dolma 3`.
- **Corpus-invariant penalties (`CLA` / `CED`)**: Across Muon-trained controls, `CLA` degrades all tested corpora (`+6.34` to `+8.63 mBPB`) and `CED` degrades or stalls (`+0.12` to `+3.56 mBPB`).

| Corpus (`MoE 2B v5p`) | `Deep` Anchor (`s42` / `s43`) | `BlockAttnRes (H=1)` Δ mBPB | `MHAR4 (H=4)` Δ mBPB | `Loop K3 + GV` Δ mBPB | `XSA` Δ mBPB |
|---|---|---|---|---|---|
| `FineWeb-Edu` | `0.954993` / `0.956223` | `-6.54` / `-6.15` | `-10.83` / `-12.44` | `-10.45` (`s42`) | `-0.53` / `-1.64` |
| `ClimbMix` | `0.907159` / `0.906057` | `+0.71` / `-4.58` / `-6.30` (`s44`) | `-13.91` / `-13.27` / `-12.03` (`s44`) | `-11.19` / `-9.90` | `-3.17` / `-1.61` |
| `DCLM` | `1.112601` / `1.113050` | `-3.55` / `-8.30` | `-12.98` (`s42`) | `-13.12` / `-11.92` | `-1.54` / `-1.68` |
| `Dolma 3` | `1.030137` / `1.030275` | `+6.96` / `-6.32` / `-9.72` (`s44`) | `-16.15` / `-16.31` / `-16.59` (`s44`) | `-11.98` / `-11.77` | `-4.19` / `-3.63` |
| `Atlantic-CC v1.0` | `1.081175` / `1.081088` | `-5.89` / `-9.02` | `-19.87` (`s42`) | `-17.38` (`s42`) | — |

## 4. Stratified 6-Domain & Synthetic Behavioral Probe (`Dolma 3`, 0-TPU Eval)

Exact FP32 CPU evaluation across `128` stratified windows (`262,144` tokens across all `6` `Dolma 3` subdomains with EOT history reset + synthetic diagnostics) exposes mechanism trade-offs invisible to aggregate held-out loss:

- **`VRes` vs `MHAR4` split**: `Dense L12 + VRes` achieves lower `Code` BPB (`1.0768` vs `1.0827`) and the strongest `copy_4gram` (`0.1902`), while `Dense L12 + MHAR4` leads `CommonCrawl` (`1.0527` vs `1.0546`) and `novel_in_ctx` (`1.3987` vs `1.4036`).
- **Spam interference fragility**: Under `1024`-token periodic repetition (`repeat_spam_middle`), first-key accuracy drops sharply on `L12 + VRes` (`0.625` $\to$ `0.062`) and `L12 + XSA` (`0.688` $\to$ `0.188`), whereas `K3 + r2dgrid` (`0.750` $\to$ `0.875`) and `K3 + UntiedAttn + GV` (`0.500` $\to$ `0.625`) remain resilient.
- **2D-RoPE Grid64 (`r2dgrid`) retrieval vs overwrite trade-off**: `K3 + r2dgrid` and `K3 + UntiedAttn` both double `pk1280 key0_acc` across 3 Grid64 columns (`0.625` vs `K3 0.333`, `L12 0.292`), while `K3 + r2dgrid` shows elevated overwrite lock-in (`ov2_F = 0.250` vs `<= 0.062` for baselines).

| `Dolma 3` (`s47`) Checkpoint | Weighted BPB ↓ | `CC` ↓ | `PDF` ↓ | `Code` ↓ | `copy_4gram` ↓ | `novel_in_ctx` ↓ | `pk1280 key0` ↑ | `spam x_div -> x_rep` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `K3 + UntiedAttn + GV` | **`1.0301`** | `1.0507` | **`0.9435`** | **`1.0691`** | `0.1910` | `1.3996` | `0.458` | `0.500 -> 0.625` |
| `K3 + UntiedAttn + MHAR4` | `1.0307` | **`1.0505`** | `0.9458` | `1.0750` | `0.1916` | `1.4019` | `0.375` | `0.625 -> 0.438` |
| `Dense L12 + MHAR4` | `1.0334` | `1.0527` | `0.9492` | `1.0827` | `0.2014` | **`1.3987`** | `0.333` | `0.625 -> 0.562` |
| `Dense L12 + VRes` | `1.0347` | `1.0546` | `0.9499` | `1.0768` | **`0.1902`** | `1.4036` | `0.458` | `0.625 -> 0.062` |
| `K3 + UntiedAttn` | `1.0415` | `1.0614` | `0.9558` | `1.0858` | `0.1946` | `1.4111` | **`0.625`** | `0.375 -> 0.438` |
| `Dense L12 + XSA` | `1.0447` | `1.0632` | `0.9626` | `1.0968` | `0.1986` | `1.4102` | `0.458` | `0.688 -> 0.188` |
| `Dense L12` | `1.0475` | `1.0661` | `0.9645` | `1.0981` | `0.2023` | `1.4172` | `0.292` | `0.312 -> 0.750` |
| `Dense K3` | `1.0496` | `1.0690` | `0.9651` | `1.0957` | `0.1990` | `1.4213` | `0.333` | `0.625 -> 0.500` |
| `K3 + r2dgrid` | `1.0505` | `1.0702` | `0.9645` | `1.0973` | `0.1992` | `1.4244` | **`0.625`** | **`0.750 -> 0.875`** |
