---
title: Runnable Examples & Benchmarks
description: Step-by-step CPU scripts under examples/ and reproducible performance/compile checks under benchmarks/.
---

All scripts in `examples/` and `benchmarks/` execute deterministically on CPU in CI and require zero external datasets or GPU hardware in `--fast` mode.

## Runnable Examples (`examples/`)

| Script | Demonstrated Capability | Command |
| --- | --- | --- |
| `01_compose_and_audit.py` | 5-axis `LMConfig`, `ModularLM`, `FakeTensorMode` FLOPs & role partition | `OMP_NUM_THREADS=1 python3 examples/01_compose_and_audit.py` |
| `02_fair_isoflop_comparison.py` | Width calibration & `admit_config` (`±1%`) vs `dense_gqa` | `OMP_NUM_THREADS=1 python3 examples/02_fair_isoflop_comparison.py` |
| `03_save_load_safetensors_and_generate.py` | Atomic `safetensors` checkpointing + SHA-256 verification + `generate()` | `OMP_NUM_THREADS=1 python3 examples/03_save_load_safetensors_and_generate.py` |
| `04_mechanistic_lenses_and_monitors.py` | `MonitorSuite` health telemetry + `probe_logit_lens` trajectory | `OMP_NUM_THREADS=1 python3 examples/04_mechanistic_lenses_and_monitors.py` |
| `05_custom_plugin_and_verify.py` | Lazy plugin discovery, external template build & causal contract check | `OMP_NUM_THREADS=1 python3 examples/05_custom_plugin_and_verify.py` |
| `06_lm_eval_harness_bridge.py` | `TinyArchEvalAdapter` (`loglikelihood`, rolling, `generate_until`) + HF config dict | `OMP_NUM_THREADS=1 python3 examples/06_lm_eval_harness_bridge.py` |

## External PEP 621 Plugin Package Template

```bash
pip install -e examples/external_plugin_template
python3 -m tinyarch_lab plugins --audit --check-unknown-ops
```

## Reproducible Benchmarks (`benchmarks/`)

```bash
# Cross-family prefill + forward/backward throughput and memory
OMP_NUM_THREADS=1 python3 benchmarks/bench_architectures.py --fast --markdown

# Context-length sweep contrasting dense KV vs MLA vs fixed-state GDN/KDA
OMP_NUM_THREADS=1 python3 benchmarks/bench_context_scaling.py --fast

# Eager vs torch.compile numerical parity probe
OMP_NUM_THREADS=1 python3 benchmarks/bench_compile_parity.py --fast
```
