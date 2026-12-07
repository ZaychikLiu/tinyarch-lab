# TinyArch Lab Runnable Examples

Self-contained CPU-friendly scripts demonstrating TinyArch Lab's end-to-end research and engineering workflow. After initial Python/PyTorch import warmup, each script completes in `< 2s` on CPU with deterministic JSON outputs. Disk-artifact examples (`03`, `06`, `07`, `08`) write temporary files inside `tempfile.TemporaryDirectory()` (`03` and `07` also accept `--output <dir>` to persist checkpoints/logs).

| Script | Topic | Run Command |
|---|---|---|
| [`01_compose_and_audit.py`](01_compose_and_audit.py) | 5-axis `LMConfig`, `ModularLM`, `FakeTensorMode` FLOPs audit, parameter roles | `OMP_NUM_THREADS=1 python3 examples/01_compose_and_audit.py` |
| [`02_fair_isoflop_comparison.py`](02_fair_isoflop_comparison.py) | Compute-matched calibration (`calibrate_to_anchor` & `admit_config`) vs `dense_gqa` | `OMP_NUM_THREADS=1 python3 examples/02_fair_isoflop_comparison.py` |
| [`03_save_load_safetensors_and_generate.py`](03_save_load_safetensors_and_generate.py) | Checksummed `save_pretrained` / `from_pretrained` (safetensors + `--output`) & `ModularLM.generate` | `OMP_NUM_THREADS=1 python3 examples/03_save_load_safetensors_and_generate.py` |
| [`04_mechanistic_lenses_and_monitors.py`](04_mechanistic_lenses_and_monitors.py) | `MonitorSuite` telemetry & `probe_logit_lens` interpretability | `OMP_NUM_THREADS=1 python3 examples/04_mechanistic_lenses_and_monitors.py` |
| [`05_custom_plugin_and_verify.py`](05_custom_plugin_and_verify.py) | Zero-edit drop-in plugin discovery, loading, and `validate_plugin_contract` | `OMP_NUM_THREADS=1 python3 examples/05_custom_plugin_and_verify.py` |
| [`06_lm_eval_harness_bridge.py`](06_lm_eval_harness_bridge.py) | `TinyArchEvalAdapter.create_from_arg_string`, HuggingFace config export, & guarded `lm_eval` | `OMP_NUM_THREADS=1 python3 examples/06_lm_eval_harness_bridge.py` |
| [`07_micro_pretrain_and_resume.py`](07_micro_pretrain_and_resume.py) | Micro CPU training (`build_optimizer`, `save_checkpoint` / `load_checkpoint` resume, `MetricsLogger`) | `OMP_NUM_THREADS=1 python3 examples/07_micro_pretrain_and_resume.py` |
| [`08_tokenizer_and_data_audit.py`](08_tokenizer_and_data_audit.py) | `audit_tokenizer`, `SplitManager` shard isolation, & `pack_sequences_varlen` | `OMP_NUM_THREADS=1 python3 examples/08_tokenizer_and_data_audit.py` |
| [`external_plugin_template/`](external_plugin_template/README.md) | Standalone PEP 621 `entry_points` package template | `pip install --no-build-isolation --no-deps -e examples/external_plugin_template` |
