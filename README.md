<div align="center">

<a href="https://zaychikliu.github.io/tinyarch-lab/">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img src="assets/banner-light.svg" alt="TinyArch Lab — Independent Small-Scale LLM Architecture Workbench" width="100%">
</picture>
</a>

<p><strong>Independent clean-room PyTorch workbench for small-scale LLM architecture composition, controlled ablations, and iso-FLOP accounting.</strong></p>

<p>
  <a href="https://zaychikliu.github.io/tinyarch-lab/">Interactive Workbench</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/">Starlight Docs</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/reference/api/">API & CLI Reference</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/protocol/comparison/">Ecosystem Comparison</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
<a href="CHANGELOG.md"><img alt="Version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-A83650?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://github.com/ZaychikLiu/tinyarch-lab/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/ZaychikLiu/tinyarch-lab/ci.yml?branch=main&style=flat-square&label=CI&color=157056&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard"><img alt="T0-v2 Runs" src="https://img.shields.io/badge/T0--v2%20Runs-110-1C5B9E?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://zaychikliu.github.io/tinyarch-lab/#architectures?sub=atlas"><img alt="Presets" src="https://img.shields.io/badge/Presets-298%20%2B%2048%20Plugins-A83650?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-157056?style=flat-square&labelColor=242B35" height="20">&nbsp;
<a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-525B68?style=flat-square&labelColor=242B35" height="20"></a>
</p>

</div>

<p align="center">
<a href="https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workbench-preview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/workbench-preview-light.png">
  <img src="assets/workbench-preview-light.png" alt="TinyArch Lab Interactive Workbench Preview" width="100%">
</picture>
</a>
</p>

## Scope & Attribution

- **Independent research engineering workbench**: `TinyArch Lab` is an independent clean-room PyTorch workbench for small-scale LLM architecture composition, controlled ablations, and iso-FLOP accounting—not a competing official release or a frontier-scale benchmark.
- **Credit to original papers & upstream open-source work**: Every architecture, optimizer, and diagnostic idea re-implemented in clean-room PyTorch here belongs to its original paper authors and upstream open-source implementations (including `Flash Linear Attention`, `nanochat`, `nanogpt`, `OLMo-core`, `TorchTitan`, `LitGPT`, `TransformerLens`, `Megatron-LM`, and `lm-evaluation-harness`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [Method Sources](docs/src/content/docs/methods/sources.md) for primary `arXiv` citations and provenance.
- **Tiny CPU sanity controls only (`T0-v2`)**: The bundled `T0-v2` (`d=32`) numbers are tiny deterministic CPU sanity and comparison controls on synthetic byte-token tasks. All `130` cluster scaling cells across `T1-Bridge`, `T2-50B`, `T3`, and `Fixed-TPP` remain `status: "open"`, and `T0-v2` numbers are never extrapolated to large-scale claims.

## Quick Start

```bash
git clone https://github.com/ZaychikLiu/tinyarch-lab.git && cd tinyarch-lab
python3 -m pip install -e ".[dev]"
```

> On Linux CPU hosts, install the CPU PyTorch wheel (`python3 -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"`) before `pip install -e ".[dev]"` to avoid pulling multi-GB CUDA wheels.

**Python API (5 lines):**

```python
from tinyarch_lab import build_model, get_preset, audit_model_cost

cfg = get_preset("hybrid_kda_mla_3_1", d_model=256, n_layers=8)
model = build_model(cfg)
audit = audit_model_cost(cfg)
print(cfg.fingerprint[:12], audit["flops_per_token"], audit["unknown_ops"])
```

**CLI & Examples:**

```bash
python3 -m tinyarch_lab list --family linear
python3 -m tinyarch_lab audit --preset kda
python3 -m tinyarch_lab doctor --determinism --preset dense_gqa
python3 -m tinyarch_lab gym-trial --config tinyarch_lab/gym/examples/openai_compatible.toml --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"
OMP_NUM_THREADS=1 python3 examples/03_save_load_safetensors_and_generate.py
OMP_NUM_THREADS=1 python3 benchmarks/bench_architectures.py --fast --markdown
```

> Use `python3 -m tinyarch_lab gym-serve` (MCP stdio / HTTP) with Claude Code, Codex CLI, or OpenAI-compatible agents across `micro_synthetic`, `local_shards`, `gpu_host`, and `tpu_xla_host` execution profiles, and verify trajectories offline via `gym-verify-submission`. Install optional `safetensors` + HuggingFace interop with `pip install -e ".[interop]"` (`TinyArchEvalAdapter` integrates directly with EleutherAI `lm-evaluation-harness`).

## 10-Family Composable Architecture

Every architecture binds a frozen SHA-256 `LMConfig` across 5 orthogonal axes (`mixer`, `pe`, `residual`, `norm`, `ffn`) plus looped depth and memory controls, executed inside `ModularLM` with zero-allocation `FakeTensorMode` cost auditing across **298 core presets**, **48 `method.json` plugins (330 registered presets)**, **41 core + 21 frontier optimizers**, **24 + 6 ablation suites**, **45 + 13 verification labs**, and **16 hardware profiles**.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/five_axis_architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/five_axis_architecture-light.svg">
  <img src="assets/five_axis_architecture-light.svg" alt="TinyArch Lab Architecture and Evaluation Stack" width="100%">
</picture>
</p>

<!-- generated:model-zoo -->
| Family | Count | Representative Presets (all 298 in Docs) |
|---|---:|---|
| **Baseline** | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| **Linear / SSM** | 56 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+50) |
| **KV-Friendly** | 19 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+13) |
| **Sparse** | 19 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` · (+13) |
| **Hybrid** | 27 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+21) |
| **MoE** | 28 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+22) |
| **Looped** | 42 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+36) |
| **Residual** | 37 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+31) |
| **Memory** | 13 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+7) |
| **Modifiers & PE** | 53 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+47) |
<!-- /generated:model-zoo -->

## Empirical Status & T0-v2 Results

- **Verified local baselines (T0 / T0-v2)**: All current empirical numbers are deterministic **T0-v2 Micro-CPU Reference** runs (`110` IsoFLOP candidates, `45 + 13` verification labs, `24 + 6` ablation suites) on synthetic byte-token tasks.
- **Strict compute & parity gating**: Every candidate matches `dense_gqa` within `±1%` preflight and `±2%` cumulative FLOPs via `FakeTensorMode`, with FP32 chunkwise-vs-recurrent parity `< 1e-4` and `FairnessLedger` checks.
- **Open cluster scaling tracks (unclaimed)**: All `130` GPU/TPU scaling cells across `T1-Bridge` (`24`), `T2-50B` (`10`), `T3` (`16`), and `Fixed-TPP` (`80`) remain strictly `open`; synthetic T0-v2 baselines do not claim large-scale pretraining rankings.
- **Reproducible verification**: Run `OMP_NUM_THREADS=1 python3 -m pytest -q`, `python3 -m tinyarch_lab plugins --audit`, `python3 -m tinyarch_lab export-run --check`, and `python3 -m tinyarch_lab check-public` locally on CPU.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/isoflop-top20-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/isoflop-top20-en-light.svg">
  <img src="assets/isoflop-top20-en-light.svg" alt="T0-v2 IsoFLOP Top-20 and dense_gqa Anchor Comparison" width="100%">
</picture>
</p>

<!-- generated:leaderboard -->
> **Scope note**: Top-10 summary from the **T0-v2 Micro-CPU Reference suite** (60 steps, paired seeds 42, 137, 2026, synthetic byte-token tasks — not large-scale GPU pretraining), gated within `±1%` preflight / `±2%` cumulative FLOPs against `dense_gqa`.

| Rank | Preset | Family | Val BPB ↓ | Δ BPB | MQAR ↑ | Induction ↑ |
|---:|---|---|---:|---:|---:|---:|
| 1 | [`canon_depth_lab`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=canon_depth_lab) | Residual | 2.143 | -0.226 | 13.9% | 10.9% |
| 2 | [`attnres_full_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=attnres_full_canon_abcd) | Residual | 2.153 | -0.216 | 14.6% | 12.5% |
| 3 | [`ngram_canon_attnres`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=ngram_canon_attnres) | Residual | 2.156 | -0.213 | 10.8% | 12.0% |
| 4 | [`attnres_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=attnres_canon_abcd) | Residual | 2.169 | -0.200 | 13.9% | 13.0% |
| 5 | [`hydra`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=hydra) | Residual | 2.234 | -0.135 | 14.2% | 13.0% |
| 6 | [`stickbreaking_attn`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=stickbreaking_attn) | Modifiers & PE | 2.239 | -0.130 | 9.0% | 10.4% |
| 7 | [`engram_gqa`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=engram_gqa) | Memory | 2.301 | -0.068 | 16.3% | 11.5% |
| 8 | [`gated_attention_headwise`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=gated_attention_headwise) | Modifiers & PE | 2.304 | -0.065 | 16.7% | 15.1% |
| 9 | [`nanogpt_speedrun`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=nanogpt_speedrun) | Residual | 2.322 | -0.047 | 12.5% | 10.4% |
| 10 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=hnet_chunk_gqa) | Memory | 2.326 | -0.043 | 13.2% | 15.1% |
| … | *10 runs omitted* | | | | | |
| 21 | [`dense_gqa`](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard&run=dense_gqa) **ANCHOR** | Baseline | 2.369 | +0.000 | 15.6% | 16.1% |

[Full 110-run T0-v2 reference runs](docs/src/content/docs/results/leaderboard.md) · [Online Docs](https://zaychikliu.github.io/tinyarch-lab/docs/results/leaderboard/) · [Interactive Results](https://zaychikliu.github.io/tinyarch-lab/#benchmarks?sub=leaderboard)
<!-- /generated:leaderboard -->

## Cloud TPU 2B Empirical Case Studies (`v0.2.0`)

Separate from the synthetic `T0-v2` CPU controls above (while all `130` `T1-Bridge` / `T2-50B` / `T3` / `Fixed-TPP` scaling cells remain `status: "open"`), `v0.2.0` adds curated Cloud TPU `v5e`/`v5p` `2B-token` (`7,629` steps) mechanism studies across **five public open corpora** (`FineWeb-Edu`, `Dolma 3`, `ClimbMix`, `DCLM`, and `Atlantic-CC v1.0`). Selected `Dolma 3` Pure Dense (`v5e`, `bs=32, ga=4`, fixed `9.96M` held-out tokens) results:

| Variant (`Dolma 3` Pure Dense `v5e`) | Seeds `47 / 48` BPB ↓ | Mean BPB ↓ | Δ vs `Dense L12` (mBPB) | `MFU` |
|---|---:|---:|---:|---:|
| `Dense L12 + Scaled BlockAttnRes` (`attnres_scale_sqrt_d=True`) | `1.012694 / 1.012718` | **`1.012706`** | **`-20.23`** | `0.257–0.270` |
| `Dense K3 + UntiedAttn + GV` (`loop_untied_attn`) | `1.014687 / 1.015026` | `1.014857` | `-18.08` | `0.168–0.188` |
| `Dense L12 + MHAR4` (`H=4`, `bs=16, ga=8`) | `1.017924 / 1.015409` | `1.016667` | `-16.27` | `0.126–0.158` |
| `Dense L16` (16 physical layers) | `1.018471 / 1.019529` | `1.019000` | `-13.94` | `0.303–0.337` |
| `Dense L12` (**anchor**) | `1.033188 / 1.032688` | `1.032938` | `0.00` | `~0.351` |
| `Dense K3` (`4L x 3 loops`) | `1.033378 / 1.034645` | `1.034012` | `+1.07` | `0.349–0.354` |

Cross-corpus `MoE 2B` (`v5p`) controls also show unscaled `BlockAttnRes (H=1)` exhibits strong bimodal seed variance on multi-domain mixes (`+6.96 / -6.32 / -9.72 mBPB` across seeds `42/43/44` on `Dolma 3`), which `attnres_scale_sqrt_d=True` eliminates cleanly (`0.024 mBPB` spread). Full tables and stratified 6-domain behavioral probes: [Cloud TPU 2B Case Studies](docs/src/content/docs/results/tpu-case-studies.md) · [Online Docs](https://zaychikliu.github.io/tinyarch-lab/docs/results/tpu-case-studies/) · [JSON Ledger](results/tpu_studies/v020_tpu_2b_empirical_studies.json).

## Where TinyArch Lab Fits

TinyArch Lab complements large-scale pretraining engines and downstream eval suites by isolating **5-axis architecture comparisons** under matched `±1%` `FakeTensorMode` FLOPs and FP32 parity gates.

| OSS Project | Primary Role | Where TinyArch Lab Complements & Connects |
|---|---|---|
| **TorchTitan** | Native PyTorch 4D pretraining (`FSDP2`, TP/PP/CP/EP) | Compares 298+ non-standard architectures (`GDN`, `KDA`, `mHC`, `LoopLM`, `MLA`, `DSA`, + 48 plugins) under matched FLOPs before cluster runs |
| **OLMo-core** | End-to-end open pretraining & immutable manifests | Isolates single-axis ablations (`24 + 6` suites) and `45 + 13` falsification labs prior to multi-node training |
| **LitGPT** | Clean Python API, checkpoints & fine-tuning CLI | Ships clean-room `safetensors` + SHA-256 verification and zero-alloc `FakeTensorMode` op-level cost audits |
| **`lm-evaluation-harness`** | Standardized downstream evaluation benchmarks | Exposes `TinyArchEvalAdapter` (`loglikelihood`, `loglikelihood_rolling`, `generate_until`) and `[project.entry-points."tinyarch_lab.methods"]` |

Full 7-project matrix & interop recipes: [Ecosystem Comparison (Docs)](https://zaychikliu.github.io/tinyarch-lab/docs/protocol/comparison/) · [Local Markdown](docs/src/content/docs/protocol/comparison.md)

## Navigation & Contributing

| Resource | Link |
|---|---|
| **Interactive Workbench** | [zaychikliu.github.io/tinyarch-lab](https://zaychikliu.github.io/tinyarch-lab/) (`#architectures?sub=atlas`, `#benchmarks?sub=leaderboard`, `#ablations`, `#scaling`, `#architectures?sub=arena`) |
| **Starlight Documentation** | [Online Docs (EN)](https://zaychikliu.github.io/tinyarch-lab/docs/) · [中文文档](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/) · [API Reference](https://zaychikliu.github.io/tinyarch-lab/docs/reference/api/) · [CLI Reference](https://zaychikliu.github.io/tinyarch-lab/docs/reference/cli/) · [Local Docs Guide](docs/README.md) |
| **Examples, Benchmarks & Ecosystem** | [`examples/`](examples/README.md) (`01..08` + PEP 621 plugin template) · [`benchmarks/`](benchmarks/README.md) · [OSS Peer Comparison](https://zaychikliu.github.io/tinyarch-lab/docs/protocol/comparison/) |
| **Plugin Authoring Guide** | [Drop-In Method Plugins](https://zaychikliu.github.io/tinyarch-lab/docs/methods/plugins/) · scaffold via `tinyarch-lab new-method <slug> --family <fam> --hook <hook> --with-test` |
| **Release History, Attribution & Governance** | [CHANGELOG.md](CHANGELOG.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [SUPPORT.md](SUPPORT.md) · [LICENSE (MIT)](LICENSE) |

## Citation

```bibtex
@software{tinyarchlab2026,
  title   = {TinyArch Lab: Independent Clean-Room PyTorch Workbench for Small-Scale LLM Architecture Composition and Iso-FLOP Ablations},
  author  = {{TinyArch Lab contributors}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ZaychikLiu/tinyarch-lab}
}
```
