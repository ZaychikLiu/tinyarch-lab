---
title: Installation
description: Install TinyArch Lab for CPU development, GPU DDP/FSDP2 training, TPU XLA, and the web Workbench.
---

TinyArch Lab 0.1.0 supports **Python 3.10–3.13**, **PyTorch >= 2.5**, and **Node.js 22.13+** (for building the Workbench and documentation site).

## Core CPU Installation

```bash
git clone https://github.com/ZaychikLiu/tinyarch-lab.git
cd tinyarch-lab
# On Linux, install the CPU PyTorch wheel first to avoid pulling multi-GB CUDA wheels:
# pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"
pip install -e ".[dev]"
```

Verify the installation cleanly:

```bash
python3 -m pytest -q
python3 -m tinyarch_lab list
python3 -m tinyarch_lab plugins --audit
```

## Optional Runtime Extras

| Extra | Purpose |
|---|---|
| `.[gpu]` | PyTorch CUDA (`>=2.6.0`) and `triton>=3.0` (Linux) kernel compatibility |
| `.[distributed]` | `torch>=2.6.0` + `accelerate>=1.0` multi-node launcher support |
| `.[tpu]` | `torch-xla>=2.6` SPMD runtime (Linux / Cloud TPU VMs) |
| `.[data]` | `pyarrow`, `datasets`, `tiktoken`, and `transformers` for parquet/tokenized shards |
| `.[interop]` | `safetensors>=0.4.3` and `transformers>=4.40` for `save_pretrained` / `lm-evaluation-harness` adapters |
| `.[tracking]` | `wandb`, `swanlab`, and `tensorboard` experiment tracking integrations |
| `.[dev]` | `pytest`, `pytest-xdist`, `pytest-cov`, `ruff`, `mypy`, `build`, `twine`, and `safetensors` |

## Site Paths Configuration (`site.local.json`)

Keep local storage paths outside git-tracked configs by copying `site.example.json`:

```bash
cp site.example.json site.local.json
```

CLI flags override `--site-config`, which overrides `TINYARCH_LAB_*` environment variables and defaults. Model caches, compiler caches, and `TMPDIR` are redirected cleanly before backend initialization.

## Frontend & Docs Toolchains

```bash
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```
