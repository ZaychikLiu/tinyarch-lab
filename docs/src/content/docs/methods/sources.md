---
title: Method Sources & Adaptations
description: Primary paper references and clean-room reference adaptations across TinyArch Lab's architecture families.
---

All built-in presets under `tinyarch_lab/models/` and drop-in plugins under `tinyarch_lab/methods/` are clean-room PyTorch reference implementations designed to isolate architectural mechanisms on CPU and GPU hardware without bundling proprietary checkpoints.

## Family Provenance & Local Reference Scope

| Family | Primary Literature | Isolated Mechanism in Reference Shell | Known Simplification vs Full-Scale Papers |
|---|---|---|---|
| `baseline` | Multi-Head Attention (`1706.03762`), GQA (`2305.13245`), Chunk Attn (`chunk_attn`) | Canonical `ModularLM` PreNorm RMSNorm + SwiGLU causal & chunked attention | Optional QK-Norm, RoPE, Learnable Sink, Talking-Heads & Value Residual toggles |
| `linear` | RetNet (`2307.08621`), GLA (`2312.06635`), DeltaNet (`2406.06484`), GDN (`2412.06464`), KDA (`2510.26692`), Stable GDN-2 (`2611.34051`), Mamba-2 (`2405.21060`), Mamba-3 (`2603.15569`), RWKV-7 (`2503.14456`), Titans (`2501.00663`), TTT (`2407.04620`), LaCT (`2505.23884`), Comba (`2506.02475`), MesaNet (`2506.05233`), PaTH (`2505.16381`) | Exact FP32 reference state recurrences + parallel chunkwise WY/UT formulations checked for `< 1e-4` parity | Executes in eager PyTorch reference mode when Triton/CUDA kernels are absent |
| `sparse` | DSA, NSA (`2502.11089`), MoBA (`2502.13189`), SeerAttn (`2410.13276`), QSA, HySparse2, IndexCache, COBS | Exact block/top-k routing masks paired with FLOPs-weighted attention edges | Materializes causal attention on CPU reference shell unless custom kernel backend is bound |
| `kv_friendly` | MLA (`2405.04434`), YOCO (`2405.05254`), GVA, MOVA | Latent KV projection & decoupled RoPE dimensions; cross-half shared caches | Analytical KV savings audited explicitly alongside decoded throughput |
| `hybrid` | 3:1 / 5:1 / 7:1 Linear + Full Attention & MLA Hybrids | Layer-interleaved recurrent + global attention schedule | Exposes head/SM imbalance diagnostics for intra-layer vs inter-layer ratios |
| `looped` | Ouro (`2510.25741`), Huginn PRC (`2502.05171`), DeepLoop (`2605.04680`), URM (`2512.14693`), UT-ACT, Circle (`2604.06090`) | Parameter-shared block unrolling (`execution_plan()`), early-exit halting, `ConvSwiGLU`, `TBPTL`, per-iteration untying (`loop_untied_attn`) | Tracks triple-alignment KV-read vs weight-reuse tradeoffs candidly |
| `residual` | AttnRes & Block AttnRes (`2603.15031`), HC (`2409.19606`), mHC (`2512.24880`), MSAR, SimpleHC, Model Carving (`2611.27962`), Canon-A/B/C/D | Multi-stream Sinkhorn/orthostochastic mixing, block depth attention, L1 carving sublayer gates | Includes rank-collapse telemetry (`health.alerts`) during training |
| `moe` | Loss-Free Bias (`2408.15664`), Quantile, Causal MQB, Shared Pool, Latent MoE | Top-k token routing, bias updates, load-CV & max-violation diagnostics | Capacity factors parameterized for single-host reference or FSDP2/DDP runs |
| `memory` | Engram (`2601.07372`), PKM, PLE Stem, Cartridge, MemoryAttn | Decoupled lookup tables, n-gram hashing embeddings & WD exclusion policies | Embedding tables exclude 2D matrix decay to avoid hash erasure |
| `others` | DroPE (`2512.12167`), PoPE, GRAPE, FoX (`2503.02130`), SWA, DiffAttnV2, XSA (`2603.09078`), Headwise Gated Attention (`2505.06708`) | Isolated positional encodings (`irope`/`ssmax`/`yarn_mscale`), forgetting gates, sequential MTP, `output_z_loss` & heterogeneous global/local KV tying | Composable cleanly across all presets (`flagship` / `reference` / `study` / `archive`) |

Full per-preset `arxiv_id`, `domain_code`, `key_mechanism`, and `design_caveat` fields are machine-verified in [Model Zoo](../zoo/).
