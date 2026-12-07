# Contributing to MicroLM Lab

Welcome to MicroLM Lab (**Compute-Matched LLM Architecture Observatory**)! Contributions of method plugins, architecture presets, verification labs, ablation suites, runtime/kernel improvements, `T1-Bridge`/`T2-50B`/`T3` scaling cell runs, and documentation/Observatory enhancements are welcome.

## What a Pull Request Contains

| Contribution Type | Required Files & Artifacts | Required Local Checks |
|---|---|---|
| **Drop-in Method Plugin** | `microlm_lab/methods/<name>/{method.json,__init__.py}` (via `microlm-lab new-method`), unit/parity tests | `pytest`, `microlm-lab plugins --audit`, `microlm-lab doctor --all`, `microlm-lab check-public` |
| **Built-in Preset / Axis Variant** | `microlm_lab/models/`, unit & parity tests | `pytest`, `microlm-lab audit --preset <name>`, `microlm-lab doctor --preset <name>`, `docs/scripts/generate.py --check` |
| **Ablation / Verification Lab** | `microlm_lab/experiments/{ablations,conjectures}.py`, tests | `pytest`, `microlm-lab conjectures --lab ...` / `microlm-lab ablate --suite ...` |
| **Audited Training Result / Scaling Cell** | `evidence/audits/<run>.json`, `results/runs/<id>.json` (`T0`, `T2-50B`, or `T3`), Arena card if applicable | `microlm-lab audit-run`, `microlm-lab export-run --check`, `microlm-lab check-public` |
| **Shared Protocol / Core Runtime** | Linked GitHub Issue explaining motivation + updated tests | Full `pytest`, `microlm_lab.checks.golden`, `microlm-lab export-run --check` |
| **Observatory / Docs** | `website/src/`, `docs/src/content/docs/{,zh-cn}/`, refreshed `docs/scripts/generate.py` outputs | `npm test && npm run typecheck && npm run build` (`website`), `npm run build` (`docs`) |

## Workflow

1. **Open an issue first** using `.github/ISSUE_TEMPLATE/` before proposing a new method, `T2-50B`/`T3` cell claim, or shared-code change (or scaffold a plugin quickly with `python3 -m microlm_lab new-method <slug> --family <fam> --hook mixer --with-test`).
2. **Work on a clean branch** from your fork with focused commits and complete `.github/PULL_REQUEST_TEMPLATE.md` (including AI assistance tier `L0–L3`).
3. **Run local gates before opening a PR (or use `Makefile` targets such as `make check-fast` / `make check-pr`):**

```bash
# On Linux, install the CPU PyTorch wheel first to avoid pulling multi-GB CUDA wheels:
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"
pip install -e ".[dev]"

ruff check microlm_lab tests scripts examples benchmarks docs/scripts/generate.py
ruff format --check --exclude microlm_lab/backends/depth_attention_triton.py microlm_lab tests scripts examples benchmarks docs/scripts/generate.py
mypy microlm_lab
OMP_NUM_THREADS=1 python3 -m pytest -q -n auto --dist worksteal -m "not slow and not gpu"
python3 -m microlm_lab doctor --all
python3 -m microlm_lab plugins --audit --check-unknown-ops
python3 -m microlm_lab check-public
python3 -m microlm_lab export-run --check --integrity-only
python3 docs/scripts/generate.py --check
cd website && npm ci && npm test && npm run typecheck && npm run build
cd ../docs && npm ci && npm run build
```

The `tests/` directory is organized by domain (models/presets/parity, runtime/backends, fairness/ablations/labs, diagnostics/lenses/monitors, systems/scaling, and gym/plugins) so you can run targeted slices quickly during development (e.g. `pytest tests/diagnostics/test_mechanistic_lenses.py tests/diagnostics/test_monitor_components.py`).

## Fairness & Immutability Rules

- Never relax admission tolerances (`1%` preflight, `1.5%` ablation preflight, `2%` cumulative) or swap baseline seeds to favor a candidate.
- Always report total, active, and geometric-mean effective parameters alongside KV/token and fixed recurrent state bytes, plus retrieval/induction metrics alongside validation BPB.
- Historical files in `results/runs/` and `evidence/` are append-only.
- Never commit local user-home paths, private hostnames, credentials, large checkpoints, or unredacted host artifacts.

By contributing, you agree your contributions are licensed under the [MIT License](LICENSE).
