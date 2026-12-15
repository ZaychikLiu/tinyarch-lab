---
title: Roadmap
description: Public milestones from the T0 micro-scale architecture workbench and isolated plugin execution to open multi-node scaling cells.
---

- **Current Release (`v0.2.0`)**:
  - **Scaled Depth Residuals, Loop Untying & Splash Attention `head_dim=64`**: Added causal dot-product scaling (`attnres_scale_sqrt_d`) to `AttnResAggregator` / `DepthResidualAggregator`, the `loop_untied_attn` drop-in plugin (`48` built-in plugins / `330` registered presets), and `head_dim=64 -> 128` padding with `1/sqrt(orig_d)` scaling in `tpu_splash_attention`.
  - **Public Cloud TPU `2B-token` Case Studies (`results/tpu_studies/`)**: Added controlled `v5e`/`v5p` mechanisms across five open corpora (`FineWeb-Edu`, `Dolma 3`, `ClimbMix`, `DCLM`, `Atlantic-CC v1.0`) plus stratified 6-domain probing while keeping all `130` formal scaling cells `status: "open"`.
- **Previous Foundation (`v0.1.0`)**:
  - **5-Axis Composable Workbench**: 298 core presets across `mixer`, `pe`, `residual`, `norm`, and `ffn`/`moe`, 47 manifest-only method plugins (`tinyarch_lab/methods/`), PEP 621 third-party entry points (`tinyarch_lab.methods`, plus `examples/external_plugin_template/`), 62 registered optimizers, and 16 analytical accelerator roofline profiles.
  - **Iso-FLOP & Verification Protocol**: SHA-256 `LMConfig` canonicalization, pre-training `FakeTensorMode` compute admission (`1%` / `1.5%` / `2%` tolerances), FP32/FP64 chunkwise-recurrent parity checks, backward Jacobian causality verification, immutable `FairnessLedger` export, `MDS-6` mechanistic diagnostics, logit/tuned/coda/Jacobian interpretability lenses, `MonitorSuite`, 24 core + 6 extended controlled ablation suites, and 45 deterministic CPU verification labs.
  - **Interoperability, Signed Gym & Docs**: Safe `safetensors` / `weights_only=True` serialization (`ModularLM.save_pretrained` / `from_pretrained`), deterministic `ModularLM.generate(...)`, zero-dependency `TinyArchEvalAdapter` (`lm-evaluation-harness`) & HuggingFace config export, non-root Signed Research Gym (`8` MCP/HTTP tools), runnable `examples/` (`01..06`), `benchmarks/`, Starlight bilingual documentation (`/docs/`), and Zod-validated interactive web Workbench.
- **Next Milestones (`v0.2+`)**:
  - Populate open `T1-Bridge`, `T2-50B`, and `T3` (`10²⁰` FLOPs) scaling cells via reproducible multi-node GPU/TPU runs (`status: "open"`, never extrapolated from `T0-v2` micro-CPU checks).
  - Expand optional CUDA/Triton/TPU accelerated linear & sparse kernel backends while preserving FP64/FP32 parity gates.
  - Preregistered multi-scale scaling forecasts under `evidence/forecasts/`.
