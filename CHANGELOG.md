# Changelog

All notable changes to TinyArch Lab will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added
- **Initial Open-Source Release (`TinyArch Lab v0.1.0`)**:
  - **5-Axis Composable Architecture Workbench**: Clean-room PyTorch implementations across `mixer`, `pe`, `residual`, `norm`, and `ffn`/`moe` with orthogonal depth, memory, and precision controls across 298 core presets (`tinyarch_lab/models/`), plus 47 manifest-driven method plugins (`tinyarch_lab/methods/`) and third-party PEP 621 entry-point discovery (`tinyarch_lab.methods`, exemplified in `examples/external_plugin_template/`).
  - **Iso-FLOP & Accounting Protocol (`tinyarch_lab/checks/`)**: Canonical SHA-256 `LMConfig` fingerprinting, pre-training `FakeTensorMode` compute admission (`1%` preflight, `1.5%` ablation, `2%` cumulative tolerance), optimizer FLOPs accounting, FP32 chunkwise/recurrent parity checks, backward Jacobian causality verification, and immutable `FairnessLedger` export (`tinyarch-lab-fairness-ledger-v1`).
  - **Controlled Micro-Scale Suites & Diagnostics (`tinyarch_lab/experiments/`, `tinyarch_lab/diagnostics/`)**: `T0-v2` (`d=32`) CPU verification ledger covering 24 core + 6 extended controlled ablation suites, 45 deterministic conjecture labs, `MDS-6` mechanistic diagnostics, logit/tuned/coda/Jacobian interpretability lenses, and specialist training monitors (`MonitorSuite`).
  - **Optimizers, Systems & Scaling Matrices (`tinyarch_lab/optim/`, `tinyarch_lab/systems/`)**: 62 optimizer variants (including 21 frontier optimizer schedules), analytical roofline estimates across 16 accelerator profiles, and open scaling-cell manifests (`T1-Bridge`, `T2-50B`, `T3` `10^20`-FLOPs, `Fixed-TPP`).
  - **Serialization, Decoding & Ecosystem Interop (`tinyarch_lab/interop/`)**: Safe `safetensors` / `weights_only=True` serialization (`ModularLM.save_pretrained` / `from_pretrained`), deterministic autoregressive decoding (`ModularLM.generate`), zero-dependency EleutherAI `lm-evaluation-harness` adapter (`TinyArchEvalAdapter`), and HuggingFace config export (`to_hf_config_dict`).
  - **Signed Research Gym, Bilingual Docs & Static Workbench (`tinyarch_lab/gym/`, `docs/`, `website/`)**: Hardened non-root Gym MCP server (`8` tools, Bearer auth on mutating routes), Starlight bilingual documentation (`remark-math` + `rehype-katex`), Zod-validated interactive web workbench, runnable `examples/` (`01..06`), and reproducible `benchmarks/`.

[0.1.0]: https://github.com/ZaychikLiu/tinyarch-lab/releases/tag/v0.1.0
