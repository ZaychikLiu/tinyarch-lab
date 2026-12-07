---
title: Repository Layout
description: Directory map across models, protocols, runtime, experiments, gym, checks, configs, website, and docs.
---

| Path | Role |
|---|---|
| `tinyarch_lab/models/` | Composable `LMConfig`, `ModularLM`, attention/linear/sparse mixers, residuals, MoE, looped depth, memory, 298 core presets (329 total registered presets incl. plugins) & plugin loader |
| `tinyarch_lab/methods/` | Drop-in zero-edit architecture plugins (`method.json` manifests + hooks; 47 built-in plugins) |
| `tinyarch_lab/protocol/` | `Protocol` specs, `CostLedger` (`FakeTensorMode`), `calibrate`, per-method source `fingerprint`, `audit`, `FairnessLedger` (`tinyarch-lab-fairness-ledger-v1`) |
| `tinyarch_lab/runtime/` | Site config precedence, atomic SHA-256 checkpointing, JSONL `metrics.jsonl` tracking & resume rewinding |
| `tinyarch_lab/train.py`, `tinyarch_lab/evaluate.py` | Resumable trainer (`cpu`/`ddp`/`fsdp2`/`tpu_xla`) and checkpoint evaluator |
| `tinyarch_lab/audit_run.py`, `tinyarch_lab/export_run.py` | Post-run cumulative verification (`tinyarch-lab-run-audit-v1`) and immutable `results/` exporter/checker |
| `tinyarch_lab/cli/` | Modular fast-startup CLI (`commands.py`, `helpers.py`, `train_args.py`) with zero eager `torch` import on `--help`, `list`, and `plugins` |
| `tinyarch_lab/diagnostics/` | 4-in-1 mechanistic lenses (`LogitLens`, `TunedLens`, `CodaLens`, `JLens`), `MonitorSuite` (`moe`, `loop`, `depth_residual`, `mixers`, `precision_rlvr`), health rules & `diagnose-run` |
| `tinyarch_lab/checks/` | Public-content/leak scanner (`public.py`), config trap diagnostics (`doctor.py`), golden regression (`golden.py`), PR path classifier (`changes.py`) |
| `tinyarch_lab/data/` | Streaming tokenized mixtures, varlen boundary checks, tokenizer auditing & `MDS-6` (`tinyarch-lab-diag-v1`) diagnostics |
| `tinyarch_lab/optim/` | 62 optimizers (41 core + 21 frontier, incl. `Pion`, `MuonH`, `Dion3`), role routing, KV/PTQ quantization simulation, chunk/recurrent & doc-boundary parity, 14-signal + per-role norm telemetry + `SpikeForensicsTracker` |
| `tinyarch_lab/experiments/` | T0 / T0-v2 IsoFLOP/optimizer/parity suites (110 default candidates), 24 + 6 ablation matrices, 45 + 13 verification labs, Observatory exporter |
| `tinyarch_lab/scaling/` & `tinyarch_lab/systems/` | Universal Scaling Law (`universal.py`), Chinchilla & data-constrained fits, μP/completeP transfer, Theorem-1 horizon/batch LR scaling, 16 hardware profiles, micro-throughput (`throughput.py`), CP/EP/chunked goodput rooflines |
| `tinyarch_lab/backends/` & `tinyarch_lab/posttrain/` | Attention & TPU kernel dispatchers (`kernels.py`, `tpu_kernels.py`), `DPO`/`SimPO`/`ORPO`/`OPO` RL, `rsLoRA`/`LoRA+`/merge, `Eagle3DraftHead` |
| `tinyarch_lab/gym/` | Local 8-tool MCP/HTTP sandboxed research controller, SQLite `BudgetLedger`, AST packaging & HMAC signing |
| `configs/` | Open cluster scaling matrices under `configs/scaling/*.json`: `t1_bridge.json` (24 open cells), `t2_50b.json` (10 open cells), `t3.json` (16 open cells), `fixed_tpp_ladder.json` (80 open cells), `t3_looped_r4_moe.json` (7 cells), and `t3_*.json` reference specs |
| `results/` & `evidence/` | Committed immutable run records, method cards, Arena disclosures, cost proofs & audits |
| `launch/` | `torchrun` DDP, FSDP2, Accelerate, Slurm & watchdog scripts |
| `website/` | Vite + React 19 Observatory SPA with Zod runtime schemas and `node:test` verification |
| `docs/` | Astro Starlight bilingual documentation site and `docs/scripts/generate.py` drift checker |
| `tests/` | Pytest verification suites covering all mechanisms, runtime, checks, gym, CLI & exports |
