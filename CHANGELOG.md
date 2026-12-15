# Changelog

All notable changes to TinyArch Lab will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-15

### Added
- **Scaled Depth Residual Attention (`attnres_scale_sqrt_d`)**: Added dot-product scaling ($\div \sqrt{d_{\text{model}}}$ for single-head and $\div \sqrt{d_h}$ for multi-head `AttnResAggregator` / `DepthResidualAggregator` paths, guarded via `_use_fast_depth_attention`). On `Dolma 3` Pure Dense `2B` (`v5e`), `attnres_scale_sqrt_d=True` eliminates single-head bimodal seed variance (`1.021533` -> `1.012706` mean across seeds `47, 48`, spread `0.024 mBPB`), surpassing `Dense L12 + MHAR4` (`1.016667`) at nearly `2x` throughput (`MFU 0.257-0.270`).
- **Lightweight Iteration-Untying Plugin (`loop_untied_attn`)**: Added built-in plugin `#48` (`330` total registered presets) supporting configurable `loop_untie_target` (`"attn"` / `"ffn_down"` / `"none"`), `loop_untie_norm1`, and `loop_untie_norm2`. On `Dolma 3` (`v5e`), `Dense K3 + UntiedAttn` improves `Dense K3` by `-8.74 mBPB` (`1.025276` vs `1.034012`), and `Dense K3 + UntiedAttn + GV` (`1.014857`, `140.35M`) beats `Dense L16` (`1.019000`, `177.96M`) with `21.1%` fewer parameters.
- **Cloud TPU Splash Attention `head_dim=64` Padding & Unit Tests**: Extended `tpu_splash_attention` (`backends/tpu_kernels.py`, `backends/tpu_xla.py`, `models/mixers/attention.py`) with active mesh tracking, automatic `head_dim=64 -> 128` padding using original `1/sqrt(orig_d)` scaling, and CPU unit coverage in `tests/models/test_v020_features.py`.
- **Public Cloud TPU `2B-token` Empirical Studies (`results/tpu_studies/`)**: Published curated open-corpus mechanisms across `FineWeb-Edu`, `Dolma 3`, `ClimbMix`, `DCLM`, and `Atlantic-CC v1.0` (`results/tpu_studies/v020_tpu_2b_empirical_studies.json`), plus bilingual case studies (`docs/src/content/docs/results/tpu-case-studies.md` & `zh-cn/results/tpu-case-studies.md`) while keeping all `130` `T1-Bridge`/`T2-50B`/`T3`/`Fixed-TPP` scaling cells strictly `status: "open"`.

## [0.1.0] - 2026-12-07

### Added
- **Initial Open-Source Release (`TinyArch Lab v0.1.0`)**:
  - **5-Axis Composable Architecture Workbench**: Clean-room PyTorch implementations across `mixer`, `pe`, `residual`, `norm`, and `ffn`/`moe` with orthogonal depth, memory, and precision controls across 298 core presets (`tinyarch_lab/models/`), plus 47 manifest-driven method plugins (`tinyarch_lab/methods/`) and third-party PEP 621 entry-point discovery (`tinyarch_lab.methods`, exemplified in `examples/external_plugin_template/`).
  - **Iso-FLOP & Accounting Protocol (`tinyarch_lab/checks/`)**: Canonical SHA-256 `LMConfig` fingerprinting, pre-training `FakeTensorMode` compute admission (`1%` preflight, `1.5%` ablation, `2%` cumulative tolerance), optimizer FLOPs accounting, FP32 chunkwise/recurrent parity checks, backward Jacobian causality verification, and immutable `FairnessLedger` export (`tinyarch-lab-fairness-ledger-v1`).
  - **Controlled Micro-Scale Suites & Diagnostics (`tinyarch_lab/experiments/`, `tinyarch_lab/diagnostics/`)**: `T0-v2` (`d=32`) CPU verification ledger covering 24 core + 6 extended controlled ablation suites, 45 deterministic conjecture labs, `MDS-6` mechanistic diagnostics, logit/tuned/coda/Jacobian interpretability lenses, and specialist training monitors (`MonitorSuite`).
  - **Optimizers, Systems & Scaling Matrices (`tinyarch_lab/optim/`, `tinyarch_lab/systems/`)**: 62 optimizer variants (including 21 frontier optimizer schedules), analytical roofline estimates across 16 accelerator profiles, and open scaling-cell manifests (`T1-Bridge`, `T2-50B`, `T3` `10^20`-FLOPs, `Fixed-TPP`).
  - **Serialization, Decoding & Ecosystem Interop (`tinyarch_lab/interop/`)**: Safe `safetensors` / `weights_only=True` serialization (`ModularLM.save_pretrained` / `from_pretrained`), deterministic autoregressive decoding (`ModularLM.generate`), zero-dependency EleutherAI `lm-evaluation-harness` adapter (`TinyArchEvalAdapter`), and HuggingFace config export (`to_hf_config_dict`).
  - **Signed Research Gym, Bilingual Docs & Static Workbench (`tinyarch_lab/gym/`, `docs/`, `website/`)**: Hardened non-root Gym MCP server (`8` tools, Bearer auth on mutating routes), Starlight bilingual documentation (`remark-math` + `rehype-katex`), Zod-validated interactive web workbench, runnable `examples/` (`01..06`), and reproducible `benchmarks/`.

[0.2.0]: https://github.com/ZaychikLiu/tinyarch-lab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ZaychikLiu/tinyarch-lab/releases/tag/v0.1.0
