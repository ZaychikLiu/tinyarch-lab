---
title: CLI Command Reference
description: Auto-generated reference for all TinyArch Lab CLI subcommands, groups, positional arguments, and flags extracted from build_parser().
---

Run via `python3 -m tinyarch_lab <command>` or installed console script `tinyarch-lab <command>`. Outputs format as clean terminal tables on TTYs and machine-readable JSON on pipes (or via `--json` / `--format`).

## Global Invocation

```bash
tinyarch-lab --help
tinyarch-lab --version
tinyarch-lab <command> --help
```

## All Top-Level Commands

| Command | Help | Arguments & Primary Flags |
|---|---|---|
| `tinyarch-lab ablate` | Run CPU ablation suites | `--suite`, `--all`, `--list`, `--include-extended`, `--strict-triple-alignment`, `--per-arm-hpo` ([all 8 below ↓](#cmd-ablate)) |
| `tinyarch-lab audit` | Audit model FLOPs, parameters, and KV/state footprint | `--preset`, `--seq-len`, `--verbose`, `--format`, `--json` ([details ↓](#cmd-audit)) |
| `tinyarch-lab audit-run` | Verify a completed training run without modifying it | `[run_dir]`, `--run-dir`, `--output` ([details ↓](#cmd-audit-run)) |
| `tinyarch-lab backends` | Probe optional kernel and accelerator capabilities | — |
| `tinyarch-lab bench` | Run all six deterministic micro benchmark suites | `--fast`, `--workers`, `--out` ([details ↓](#cmd-bench)) |
| `tinyarch-lab calibrate` | Calibrate preset width/depth to match anchor FLOPs/token | `--preset`, `--anchor`, `--tol` ([details ↓](#cmd-calibrate)) |
| `tinyarch-lab check-public` | Check repository files for private data | `--root` ([details ↓](#cmd-check-public)) |
| `tinyarch-lab check-speedups` | Verify deterministic numerical parity of --speedups modes | `--preset`, `--mode`, `--steps`, `--seed` ([details ↓](#cmd-check-speedups)) |
| `tinyarch-lab conjectures` | Run CPU conjecture verification labs | `--lab`, `--all`, `--list`, `--fast`, `--workers` ([details ↓](#cmd-conjectures)) |
| `tinyarch-lab core-eval` | Run CORE-22 evaluation or synthetic smoke scaffold | `--preset`, `--checkpoint`, `--tasks-dir`, `--smoke`, `--long-context`, `--long-context-mode` ([all 9 below ↓](#cmd-core-eval)) |
| `tinyarch-lab diagnose-run` | Inspect training telemetry and health history | `<run_dir>`, `--rank`, `--policy`, `--verify-audit` ([details ↓](#cmd-diagnose-run)) |
| `tinyarch-lab diff` | Compare 2 or 3 presets across axes, modifiers, and audited cost | `<preset_a>`, `<preset_b>`, `[preset_c]`, `--seq-len`, `--format`, `--json` ([details ↓](#cmd-diff)) |
| `tinyarch-lab dlm-demo` | Run the toy multi-epoch AR/DLM study | `--fast` ([details ↓](#cmd-dlm-demo)) |
| `tinyarch-lab doctor` | Diagnose config traps, runtime environment, and public hygiene | `--preset`, `--config`, `--all`, `--determinism`, `--determinism-suite`, `--presets` ([all 10 below ↓](#cmd-doctor)) |
| `tinyarch-lab eval` | Evaluate a verified checkpoint | `--checkpoint`, `--dataset`, `--data-dir`, `--batch-size`, `--seed`, `--probes` ([all 9 below ↓](#cmd-eval)) |
| `tinyarch-lab export-run` | Create or verify immutable public result ledgers | `--check`, `--run-dir`, `--root`, `--run-id`, `--title`, `--method-id` ([all 10 below ↓](#cmd-export-run)) |
| `tinyarch-lab export-site` | Write benchmark and research atlas JSON | `--fast`, `--workers`, `--out-dir` ([details ↓](#cmd-export-site)) |
| `tinyarch-lab generate` | Generate token IDs with reference decoding | `--checkpoint`, `--preset`, `--prompt`, `--tokens`, `--max-new-tokens`, `--temperature` ([all 7 below ↓](#cmd-generate)) |
| `tinyarch-lab gym-demo` | Submit a bounded micro run and verify signed evidence | — |
| `tinyarch-lab gym-serve` | Start the TinyArch Lab Arena MCP stdio or HTTP server | `--transport`, `--host`, `--port`, `--db`, `--profile`, `--resources` ([all 9 below ↓](#cmd-gym-serve)) |
| `tinyarch-lab gym-trial` | Run an end-to-end Agent Arena trial from a TOML session spec | `--config`, `--dry-run`, `--profile`, `--resources`, `--data-dir`, `--output-dir` ([all 7 below ↓](#cmd-gym-trial)) |
| `tinyarch-lab gym-verify-submission` | Verify an exported Arena submission bundle, trajectory, or card | `<path>`, `--secret-key` ([details ↓](#cmd-gym-verify-submission)) |
| `tinyarch-lab lenses` | Run 4-in-1 mechanistic lenses (LogitLens, TunedLens, CodaLens, JLens) | `--preset`, `--checkpoint`, `--mode`, `--seq-len`, `--top-k`, `--fit-steps` ([all 11 below ↓](#cmd-lenses)) |
| `tinyarch-lab list` | List architecture presets | `--family`, `--format`, `--json` ([details ↓](#cmd-list)) |
| `tinyarch-lab megatron-export` | Export a Megatron-Core TransformerConfig recipe for a preset or config | `--preset`, `--config`, `--tp`, `--pp`, `--ep`, `--cp` ([all 9 below ↓](#cmd-megatron-export)) |
| `tinyarch-lab merge-checkpoints` | Merge verified checkpoints via WSMCheckpointMerger | `--checkpoints`, `--weights`, `--out` ([details ↓](#cmd-merge-checkpoints)) |
| `tinyarch-lab model` | Model preset, diff, plugin, and scaffolding commands | — |
| `tinyarch-lab monitor` | Run pluggable specialist monitoring components or inspect a run directory | `--preset`, `--checkpoint`, `--run-dir`, `--components`, `--seq-len`, `--seed` ([all 11 below ↓](#cmd-monitor)) |
| `tinyarch-lab multimodal-demo` | Run compact multimodal prefix-embedding verification | `--preset`, `--fast`, `--seed` ([details ↓](#cmd-multimodal-demo)) |
| `tinyarch-lab mup-check` | Run muP/SP width-scaling coordinate check | `--preset` ([details ↓](#cmd-mup-check)) |
| `tinyarch-lab new-method` | Scaffold a zero-edit method plugin | `<slug>`, `--family`, `--hook`, `--out-dir`, `--with-test` ([details ↓](#cmd-new-method)) |
| `tinyarch-lab parallelism` | Analytical TP/PP/EP/CP/FSDP planner | `--preset`, `--params-total`, `--params-active`, `--n-gpus`, `--gpus-per-node`, `--n-layers` ([all 20 below ↓](#cmd-parallelism)) |
| `tinyarch-lab parity` | Verify FP32 chunkwise-vs-recurrent and batch-invariance parity | `--preset` ([details ↓](#cmd-parity)) |
| `tinyarch-lab plugins` | List method plugin metadata | `--audit`, `--name`, `--check-unknown-ops`, `--format`, `--json` ([details ↓](#cmd-plugins)) |
| `tinyarch-lab prepare` | Prepare synthetic shards, validate local data, or emit pinned Climbmix manifest | `--source`, `--out-dir`, `--data-dir`, `--num-tokens`, `--vocab-size`, `--seed` ([all 10 below ↓](#cmd-prepare)) |
| `tinyarch-lab rl-demo` | Run the toy parity RLVR study | `--algorithm`, `--mismatch-noise` ([details ↓](#cmd-rl-demo)) |
| `tinyarch-lab roofline` | Analytical inference roofline (not a measured benchmark) | `--preset`, `--hw`, `--arch`, `--seq-len`, `--params-total`, `--params-active` ([all 12 below ↓](#cmd-roofline)) |
| `tinyarch-lab systems` | Systems roofline, parallelism, scaling, and backend commands | — |
| `tinyarch-lab throughput` | Measure local-host synthetic micro-throughput (not cluster wallclock) | `--preset`, `--batch-size`, `--seq-len`, `--steps`, `--no-backward` ([details ↓](#cmd-throughput)) |
| `tinyarch-lab train` | Run resumable training | `--config`, `--preset`, `--init-from`, `--seq-len`, `--width`, `--rope-base` ([all 58 below ↓](#cmd-train)) |
| `tinyarch-lab transfer-diag` | Fail-closed n>=5 cross-scale Spearman rank-inversion diagnostic for T1-Bridge/T2 telemetry | `--input`, `--min-spearman`, `--higher-is-better` ([details ↓](#cmd-transfer-diag)) |
| `tinyarch-lab universal-fit` | Fit universal scaling law collapse and companion horizon LR/WD scaling | `--input`, `--demo`, `--schedule`, `--horizon-rule` ([details ↓](#cmd-universal-fit)) |

## Grouped Subcommands (`model` / `systems`)

| Grouped Command | Direct Equivalent | Description |
|---|---|---|
| `tinyarch-lab model list` | `tinyarch-lab list` | List architecture presets |
| `tinyarch-lab model diff` | `tinyarch-lab diff` | Compare 2 or 3 presets across axes, modifiers, and audited cost |
| `tinyarch-lab model plugins` | `tinyarch-lab plugins` | List method plugin metadata |
| `tinyarch-lab model new` | `tinyarch-lab new-method` | Scaffold a zero-edit method plugin |
| `tinyarch-lab systems roofline` | `tinyarch-lab roofline` | Analytical inference roofline (not a measured benchmark) |
| `tinyarch-lab systems parallelism` | `tinyarch-lab parallelism` | Analytical TP/PP/EP/CP/FSDP planner |
| `tinyarch-lab systems mup` | `tinyarch-lab mup-check` | Run muP/SP width-scaling coordinate check |
| `tinyarch-lab systems scaling-fit` | `tinyarch-lab universal-fit` | Fit universal scaling law collapse and companion horizon LR/WD scaling |
| `tinyarch-lab systems transfer` | `tinyarch-lab transfer-diag` | Fail-closed n>=5 cross-scale Spearman rank-inversion diagnostic for T1-Bridge/T2 telemetry |
| `tinyarch-lab systems megatron-export` | `tinyarch-lab megatron-export` | Export a Megatron-Core TransformerConfig recipe for a preset or config |
| `tinyarch-lab systems backends` | `tinyarch-lab backends` | Probe optional kernel and accelerator capabilities |

## Complete Flag & Argument Reference

<details id="cmd-ablate">
<summary><code>tinyarch-lab ablate</code> — all 8 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--suite` | — | — | Run a single suite by ID |
| `--all` | — | `False` | Run all registered ablate |
| `--list` | — | `False` | List core and extended ablation suite names |
| `--include-extended` | — | `False` | Include extended suites with --all |
| `--strict-triple-alignment` | — | `False` | Enforce strict triple alignment |
| `--per-arm-hpo` | — | `False` | Enable bounded per-arm HPO sweep |
| `--fast` | — | `False` | Use fast micro-step settings |
| `--workers` | — | `1` | Parallel worker processes |

</details>

<details id="cmd-audit">
<summary><code>tinyarch-lab audit</code> — all 5 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Registered preset or plugin name (default: dense_gqa) |
| `--seq-len` | — | — | Override sequence length for cost trace |
| `--verbose` | — | `False` | Include full optimizer and ATen op breakdowns in table mode |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-audit-run">
<summary><code>tinyarch-lab audit-run</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `[run_dir]` | — | — | Training run directory |
| `--run-dir` | — | — | Training run directory (flag form) |
| `--output` | — | — | Optional path to write audit report JSON |

</details>

<details id="cmd-bench">
<summary><code>tinyarch-lab bench</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--fast` | — | `False` | Run reduced-step smoke benchmark |
| `--workers` | — | `1` | Parallel worker processes |
| `--out` | — | `results/bench.json` | Output JSON path |

</details>

<details id="cmd-calibrate">
<summary><code>tinyarch-lab calibrate</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Registered preset or plugin name (default: dense_gqa) |
| `--anchor` | — | `dense_gqa` | Reference anchor preset (default: dense_gqa) |
| `--tol` | — | `0.01` | Relative FLOPs/token calibration tolerance |

</details>

<details id="cmd-check-public">
<summary><code>tinyarch-lab check-public</code> — all 1 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--root` | — | `.` | Repository root directory |

</details>

<details id="cmd-check-speedups">
<summary><code>tinyarch-lab check-speedups</code> — all 4 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Preset name |
| `--mode` | `exact`, `fast` | `exact` | Speedup mode to verify |
| `--steps` | — | `2` | Verification steps |
| `--seed` | — | `42` | PRNG seed |

</details>

<details id="cmd-conjectures">
<summary><code>tinyarch-lab conjectures</code> — all 5 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--lab` | — | — | Run a single lab by ID |
| `--all` | — | `False` | Run all registered conjectures |
| `--list` | — | `False` | List core and frontier conjecture lab IDs |
| `--fast` | — | `False` | Use fast micro-step settings |
| `--workers` | — | `1` | Parallel worker processes |

</details>

<details id="cmd-core-eval">
<summary><code>tinyarch-lab core-eval</code> — all 9 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Preset name |
| `--checkpoint` | — | — | Verified checkpoint path |
| `--tasks-dir` | — | — | Directory with CORE-22 task files |
| `--smoke` | — | `False` | Run fast synthetic smoke evaluation |
| `--long-context` | — | `False` | Run long-context needle/multikey evaluation |
| `--long-context-mode` | `random`, `natural_multikey` | `random` | Long-context probe mode |
| `--strict-length` | — | `False` | Enforce full configured sequence length |
| `--generative-em` | — | `False` | Run generative exact-match evaluation |
| `--seed` | — | `42` | PRNG seed |

</details>

<details id="cmd-diagnose-run">
<summary><code>tinyarch-lab diagnose-run</code> — all 4 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `<run_dir>` | — | — | Training run directory |
| `--rank` | — | — | Specific distributed rank to inspect |
| `--policy` | `default` | `default` | Health alert policy |
| `--verify-audit` | — | `False` | Also verify run audit integrity |

</details>

<details id="cmd-diff">
<summary><code>tinyarch-lab diff</code> — all 6 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `<preset_a>` | — | — | Anchor preset name |
| `<preset_b>` | — | — | Second preset name to compare |
| `[preset_c]` | — | — | Optional third preset name to compare |
| `--seq-len` | — | — | Sequence length override for cost comparison |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-dlm-demo">
<summary><code>tinyarch-lab dlm-demo</code> — all 1 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--fast` | — | `False` | Run reduced-step smoke demo |

</details>

<details id="cmd-doctor">
<summary><code>tinyarch-lab doctor</code> — all 10 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | — | Preset name to diagnose |
| `--config` | — | — | Config JSON file to diagnose |
| `--all` | — | `False` | Diagnose all registered presets |
| `--determinism` | — | `False` | Verify seeded forward/backward determinism and checkpoint round-trip parity |
| `--determinism-suite` | — | `False` | Run determinism checks across representative dense, linear, MoE, and looped presets |
| `--presets` | — | — | Preset list for --determinism-suite or multi-preset --determinism |
| `--require-safetensors` | — | `False` | Fail determinism check if safetensors is not installed |
| `--seed` | — | `2026` | Seed used with --determinism |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-eval">
<summary><code>tinyarch-lab eval</code> — all 9 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--checkpoint` | — | — | Checkpoint directory or file |
| `--dataset` | `synthetic`, `shards` | `synthetic` | Evaluation data source |
| `--data-dir` | — | — | Directory containing binary token shards |
| `--batch-size` | — | `8` | Evaluation batch size |
| `--seed` | — | `42` | Evaluation PRNG seed |
| `--probes` | — | `False` | Run MQAR and induction probes |
| `--run-audits` | — | `False` | Run diagnostic evaluation audits |
| `--max-docs` | — | `256` | Maximum shard documents to evaluate |
| `--output` | — | — | Optional output JSON path |

</details>

<details id="cmd-export-run">
<summary><code>tinyarch-lab export-run</code> — all 10 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--check` | — | `False` | Verify all committed public evidence ledgers |
| `--run-dir` | — | — | Run directory to export into a sealed ledger |
| `--root` | — | `.` | Repository root for --check |
| `--run-id` | — | — | Immutable run ledger ID |
| `--title` | — | — | Human-readable ledger title |
| `--method-id` | — | — | Registered method or preset ID |
| `--audit-path` | — | — | Path to audit-run JSON output |
| `--out-dir` | — | `results/runs` | Output directory for run ledger |
| `--tier` | — | — | Benchmark tier label (e.g. T0) |
| `--integrity-only` | — | `False` | Verify ledger seals and schema integrity without re-tracing model costs |

</details>

<details id="cmd-export-site">
<summary><code>tinyarch-lab export-site</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--fast` | — | `False` | Run reduced-step fast export |
| `--workers` | — | — | Parallel worker processes |
| `--out-dir` | — | `website/src/data` | Output directory |

</details>

<details id="cmd-generate">
<summary><code>tinyarch-lab generate</code> — all 7 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--checkpoint` | — | — | Verified checkpoint path |
| `--preset` | — | `dense_gqa` | Preset name when no checkpoint is supplied |
| `--prompt` | — | `""` | UTF-8 prompt string for byte-level generation |
| `--tokens` | — | — | Comma-separated token IDs |
| `--max-new-tokens` | — | `16` | Maximum tokens to generate |
| `--temperature` | — | `0.0` | Sampling temperature (0 for greedy) |
| `--seed` | — | `42` | PRNG seed for sampling |

</details>

<details id="cmd-gym-serve">
<summary><code>tinyarch-lab gym-serve</code> — all 9 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--transport` | `stdio`, `http` | `stdio` | Server transport mode |
| `--host` | — | `127.0.0.1` | Loopback HTTP bind host |
| `--port` | — | `0` | HTTP port (0 chooses an ephemeral port) |
| `--db` | — | `:memory:` | SQLite ledger and Arena store path |
| `--profile` | — | `micro_synthetic` | Default Arena execution profile |
| `--resources` | — | — | Optional GPU or TPU resource manifest JSON |
| `--data-dir` | — | — | Optional tokenized dataset directory |
| `--auth-token` | — | — | Optional explicit HTTP bearer token |
| `--isolation` | `auto`, `subprocess_rlimit`, `bwrap`, `docker`, `none` | `auto` | Sandbox isolation mode |

</details>

<details id="cmd-gym-trial">
<summary><code>tinyarch-lab gym-trial</code> — all 7 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--config` | — | — | TOML session config path |
| `--dry-run` | — | `False` | Inspect resolved trial configuration without running |
| `--profile` | — | — | Override execution profile |
| `--resources` | — | — | Optional GPU or TPU resource manifest JSON |
| `--data-dir` | — | — | Optional tokenized dataset directory |
| `--output-dir` | — | — | Directory for trial ledger and artifacts |
| `--agent-cmd` | — | — | Override coding-agent command |

</details>

<details id="cmd-gym-verify-submission">
<summary><code>tinyarch-lab gym-verify-submission</code> — all 2 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `<path>` | — | — | Path to submission bundle, trajectory, or card JSON |
| `--secret-key` | — | — | Optional HMAC secret key for bundle verification |

</details>

<details id="cmd-lenses">
<summary><code>tinyarch-lab lenses</code> — all 11 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `loop_prc` | Preset name |
| `--checkpoint` | — | — | Verified checkpoint path |
| `--mode` | `logit`, `tuned`, `coda`, `jlens`, `all` | `all` | Lens mode |
| `--seq-len` | — | `16` | Probe sequence length |
| `--top-k` | — | `5` | Top-k predicted tokens per layer |
| `--fit-steps` | — | `15` | TunedLens fitting steps |
| `--position` | — | `-1` | Token position for JLens Jacobian probe |
| `--seed` | — | `42` | PRNG seed |
| `--output` | — | — | Optional output JSON path |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-list">
<summary><code>tinyarch-lab list</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--family` | `baseline`, `linear`, `sparse`, `kv_friendly`, `hybrid`, `residual`, `moe`, `looped`, `memory`, `others` | — | Filter presets by architecture family |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-megatron-export">
<summary><code>tinyarch-lab megatron-export</code> — all 9 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `t3_moe_relu2` | Preset to export |
| `--config` | — | — | Serialized LMConfig JSON to export |
| `--tp` | — | `1` | TP parallelism degree |
| `--pp` | — | `1` | PP parallelism degree |
| `--ep` | — | `1` | EP parallelism degree |
| `--cp` | — | `1` | CP parallelism degree |
| `--global-batch-tokens` | — | `1048576` | Global batch size in tokens |
| `--seq-len` | — | — | Sequence length override |
| `--fp32` | — | `False` | Export FP32 recipe instead of bf16 |

</details>

<details id="cmd-merge-checkpoints">
<summary><code>tinyarch-lab merge-checkpoints</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--checkpoints` | — | — | Checkpoint paths to merge |
| `--weights` | — | — | Optional positive weights per checkpoint |
| `--out` | — | — | Output checkpoint file or directory |

</details>

<details id="cmd-monitor">
<summary><code>tinyarch-lab monitor</code> — all 11 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | — | Preset name for live forward monitoring |
| `--checkpoint` | — | — | Verified checkpoint path |
| `--run-dir` | — | — | Existing training run directory to inspect |
| `--components` | — | `all` | Comma-separated monitor names (moe, loop, depth_residual, mixers, precision_rlvr) or 'all' |
| `--seq-len` | — | `16` | Sequence length |
| `--seed` | — | `42` | PRNG seed |
| `--depthbench` | — | `False` | Include real DepthBench probe |
| `--rank` | — | — | Distributed rank for --run-dir inspection |
| `--output` | — | — | Optional output JSON path |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-multimodal-demo">
<summary><code>tinyarch-lab multimodal-demo</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Preset name |
| `--fast` | — | `False` | Run reduced-step demo |
| `--seed` | — | `42` | PRNG seed |

</details>

<details id="cmd-mup-check">
<summary><code>tinyarch-lab mup-check</code> — all 1 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Preset name for muP/SP coordinate check |

</details>

<details id="cmd-new-method">
<summary><code>tinyarch-lab new-method</code> — all 5 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `<slug>` | — | — | Lowercase snake_case plugin identifier |
| `--family` | `baseline`, `linear`, `sparse`, `kv_friendly`, `hybrid`, `residual`, `moe`, `looped`, `memory`, `others` | — | Target architecture family |
| `--hook` | `mixer`, `ffn`, `block`, `model`, `config_overrides` | — | Plugin extension hook type |
| `--out-dir` | — | `tinyarch_lab/methods` | Parent directory for plugin package |
| `--with-test` | — | `False` | Generate contract and cost-audit pytest smoke test |

</details>

<details id="cmd-parallelism">
<summary><code>tinyarch-lab parallelism</code> — all 20 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | — | Populate model dimensions from a registered preset |
| `--params-total` | — | — | Total parameters in billions |
| `--params-active` | — | — | Active parameters in billions |
| `--n-gpus` | — | — | Override n-gpus |
| `--gpus-per-node` | — | — | Override gpus-per-node |
| `--n-layers` | — | — | Override n-layers |
| `--d-model` | — | — | Override d-model |
| `--n-heads` | — | — | Override n-heads |
| `--n-kv-heads` | — | — | Override n-kv-heads |
| `--seq-len` | — | — | Override seq-len |
| `--global-batch-tokens` | — | — | Override global-batch-tokens |
| `--tp` | — | — | Override tp |
| `--pp` | — | — | Override pp |
| `--ep` | — | — | Override ep |
| `--cp` | — | — | Override cp |
| `--hw` | `a100_80gb`, `apple_m3_ultra`, `apple_m4_max`, `b200_sxm`, `gb200_nvl72`, `gb300_nvl144`, `h100_sxm`, `h200_sxm`, `h20_96gb`, `mi300x`, `mi355x`, `rtx_5090`, `tpu_v5p`, `tpu_v6e`, `tpu_v7_ironwood`, `vera_rubin_nvl72` | `h100_sxm` | Hardware profile ID |
| `--cp-mode` | `ring`, `ulysses` | `ring` | Context-parallel communication mode |
| `--optimizer` | `muon_hybrid`, `adamw`, `adam`, `sgd` | `muon_hybrid` | Optimizer state memory profile |
| `--activation-checkpointing / --no-activation-checkpointing` | — | `True` | Account for activation checkpointing |
| `--dualpipe` | — | `False` | Use DualPipe bidirectional pipeline schedule |

</details>

<details id="cmd-parity">
<summary><code>tinyarch-lab parity</code> — all 1 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Registered preset or plugin name (default: dense_gqa) |

</details>

<details id="cmd-plugins">
<summary><code>tinyarch-lab plugins</code> — all 5 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--audit` | — | `False` | Validate every plugin contract |
| `--name` | — | — | Filter plugins by exact plugin name |
| `--check-unknown-ops` | — | `False` | Require unknown_ops == {} under cost tracing during --audit |
| `--format` | `auto`, `table`, `json` | `auto` | Output format (auto: table on TTY or for list, json when piped) |
| `--json` | — | `False` | Emit machine-readable JSON output (shorthand for --format json) |

</details>

<details id="cmd-prepare">
<summary><code>tinyarch-lab prepare</code> — all 10 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--source` | `synthetic`, `local`, `climbmix` | `synthetic` | Dataset source |
| `--out-dir` | — | `data/prepared` | Output directory |
| `--data-dir` | — | — | Input directory for local validation |
| `--num-tokens` | — | `4096` | Token count for synthetic shards |
| `--vocab-size` | — | `256` | Vocabulary size for synthetic shards |
| `--seed` | — | `42` | PRNG seed |
| `--binary-dtype` | `uint16`, `uint32` | `uint16` | Shard binary integer dtype |
| `--layout` | `flat`, `split` | `split` | Shard directory layout |
| `--max-tokens` | — | — | Optional token cap |
| `--dry-run` | — | `False` | Validate/plan without writing shards |

</details>

<details id="cmd-rl-demo">
<summary><code>tinyarch-lab rl-demo</code> — all 2 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--algorithm` | `grpo`, `dapo`, `reinforce_pp`, `rloo`, `maxrl`, `gspo`, `cispo`, `sapo`, `reinforce_zero`, `vimco`, `dr_grpo`, `gmpo` | `grpo` | RLVR policy optimization algorithm |
| `--mismatch-noise` | — | `0.0` | Synthetic rollout-policy mismatch noise |

</details>

<details id="cmd-roofline">
<summary><code>tinyarch-lab roofline</code> — all 12 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | — | Populate architecture geometry from a registered preset |
| `--hw` | `a100_80gb`, `apple_m3_ultra`, `apple_m4_max`, `b200_sxm`, `gb200_nvl72`, `gb300_nvl144`, `h100_sxm`, `h200_sxm`, `h20_96gb`, `mi300x`, `mi355x`, `rtx_5090`, `tpu_v5p`, `tpu_v6e`, `tpu_v7_ironwood`, `vera_rubin_nvl72` | `h100_sxm` | Hardware profile ID |
| `--arch` | `mha`, `gqa`, `mqa`, `mla`, `gva_kv`, `swa`, `gdn`, `kda`, `hybrid_3_1_gdn_full`, `hybrid_3_1_kda_mla`, `hybrid_5_1_swa_full`, `yoco` | `gqa` | Attention/cache layout family |
| `--seq-len` | — | — | Sequence length override |
| `--params-total` | — | `7` | Total parameters in billions |
| `--params-active` | — | `7` | Active parameters in billions |
| `--n-layers` | — | `32` | Number of transformer layers |
| `--n-heads` | — | `32` | Number of query heads |
| `--n-kv-heads` | — | `8` | Number of KV heads |
| `--head-dim` | — | `128` | Head dimension |
| `--batch-size` | — | `1` | Inference batch size |
| `--precision` | `bf16`, `fp16`, `fp8`, `fp4` | `bf16` | Compute precision |

</details>

<details id="cmd-throughput">
<summary><code>tinyarch-lab throughput</code> — all 5 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--preset` | — | `dense_gqa` | Preset name |
| `--batch-size` | — | `2` | Micro-batch size |
| `--seq-len` | — | — | Sequence length override |
| `--steps` | — | `3` | Timed steps |
| `--no-backward` | — | `False` | Measure forward pass only |

</details>

<details id="cmd-train">
<summary><code>tinyarch-lab train</code> — all 58 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--config` | — | — | Path to a serialized LMConfig JSON file |
| `--preset` | — | `dense_gqa` | Registered preset or plugin name (default: dense_gqa) |
| `--init-from` | — | — | Initialize weights from an existing checkpoint |
| `--seq-len` | — | — | Override preset sequence length |
| `--width` | — | — | Override preset model width (d_model) |
| `--rope-base` | — | — | Override RoPE base frequency theta |
| `--yarn-scale` | — | — | Override YaRN context scaling factor |
| `--meta-init` | — | `False` | Construct model on meta device before sharding |
| `--dataset` | `synthetic`, `shards` | `synthetic` | Training data source (default: synthetic) |
| `--data-dir` | — | — | Directory containing binary token shards |
| `--data-mix` | — | — | Path to multi-source data mix JSON manifest |
| `--tokenizer` | — | `byte` | Tokenizer mode for shard preparation (default: byte) |
| `--binary-dtype` | `uint16`, `uint32` | — | Token dtype for binary shards (auto-detected if omitted) |
| `--pack-mode` | `concat`, `varlen` | `concat` | Sequence packing mode across documents (default: concat) |
| `--eos-id` | — | — | End-of-sequence token ID for varlen document boundaries |
| `--doc-mask-ratio` | — | `0.0` | Fraction of batches using intra-document causal masks |
| `--batch-size` | — | `8` | Per-rank micro-batch size (default: 8) |
| `--grad-accum` | — | `1` | Gradient accumulation micro-steps per optimizer step (default: 1) |
| `--steps` | — | `60` | Total optimizer steps to execute (default: 60) |
| `--optimizer` | `adamw`, `muon_hybrid`, `normuon_hybrid`, `anvil_hybrid`, `streaming_muon`, `cautious_adamw`, `hyperball_hybrid`, `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `sso_hybrid`, `galore_hybrid`, `lion`, `schedule_free`, `contra_soft_muon`, `transport_muon`, `muonr_hybrid`, `polar_adamw`, `scion_hybrid`, `echelon_hybrid`, `adam_atan2`, `muon_clip`, `cautious_muon`, `ademamix`, `psgd_kron`, `shampoo_hybrid`, `polar_express_hybrid`, `newton_muon`, `muonh`, `pion`, `muonc`, `muonc_hybrid`, `stiefel_muon`, `muont`, `adamt`, `muon_soda`, `kl_psgd`, `feature_newton_muon`, `conic_lifting`, `spectral_sphere_muon`, `row_spectral_muon`, `dion3`, `auon`, `magma`, `kl_shampoo`, `kl_soap`, `okls`, `independent_wd`, `amuse`, `low_bit_muon_momentum`, `muloco`, `aurora`, `unormuon`, `aro`, `bam`, `conda`, `adamuon`, `pisa`, `nexus_sgd`, `dimuon`, `feature_newton_muon_cov`, `spectral_switch_muonr` | `adamw` | Optimizer family or hybrid matrix/AdamW split across 41 core + 21 frontier optimizers (default: adamw) |
| `--muon-scale-mode` | `moonlight`, `spectral_mup`, `annealed_mup` | — | Width/aspect scaling rule for matrix optimizers |
| `--lr` | — | `0.001` | Peak learning rate for primary/matrix parameters (default: 1e-3) |
| `--adam-lr` | — | — | Optional separate LR for AdamW-protected parameter roles |
| `--min-lr-ratio` | — | — | Minimum LR ratio at end of decay schedule |
| `--lr-schedule` | `cosine`, `wsd`, `wsd_cosine`, `wsd_linear`, `wsd_1sqrt`, `constant`, `air`, `variational_wn`, `reciprocal_wd`, `adam_elr`, `scheduleless` | `cosine` | Learning-rate decay schedule (default: cosine) |
| `--warmup-steps` | — | `5` | Linear warmup steps (default: 5) |
| `--decay-steps` | — | — | Explicit decay phase steps for WSD schedules |
| `--weight-decay` | — | `0.01` | Decoupled weight decay coefficient (default: 0.01) |
| `--grad-clip` | — | `1.0` | Global gradient L2 norm clip threshold (default: 1.0) |
| `--z-loss-coef` | — | `0.0` | Output log-Z stabilization auxiliary loss weight (default: 0.0) |
| `--qk-clip-tau` | — | `0.0` | MuonClip attention logit threshold tau; 0 disables (default: 0.0) |
| `--wsm-merge-window` | — | `0` | WSM trailing checkpoint merge window; 0 disables (default: 0) |
| `--seed` | — | `42` | PRNG seed for model init and synthetic data (default: 42) |
| `--backend` | `auto`, `cpu`, `ddp`, `fsdp2`, `tpu_xla` | — | Execution backend (default: auto-detected) |
| `--mode` | `research`, `formal` | `research` | Run admission mode: research allows diagnostics; formal enforces full audit (default: research) |
| `--speedups` | `none`, `exact`, `fast` | `none` | Kernel speedup mode (default: none) |
| `--bf16` | — | `False` | Enable bfloat16 mixed-precision compute |
| `--activation-checkpointing / --no-activation-checkpointing` | — | `False` | Enable transformer block activation checkpointing (default: False) |
| `--tpu-fsdp` | — | `0` | TPU FSDP sharding degree; 0 disables (default: 0) |
| `--tpu-chip-type` | — | `v6e` | Target TPU chip profile for XLA compilation (default: v6e) |
| `--xla-cache-dir` | — | `""` | Persistent XLA compilation cache directory |
| `--tpu-profile-dir` | — | — | Output directory for TPU XProf traces |
| `--tpu-profile-steps` | — | `""` | Comma-separated one-based TPU steps or inclusive ranges to trace (default: all) |
| `--site-config` | — | — | Path to local site config JSON (runtime/cache roots) |
| `--output` | — | — | Run output directory for checkpoints, metrics, and audit provenance |
| `--run-name` | — | — | Human-readable run name for experiment trackers |
| `--resume` | — | `auto` | Resume policy: auto, never, or explicit checkpoint path (default: auto) |
| `--save-every` | — | `10` | Checkpoint interval in steps (default: 10) |
| `--save-checkpoints / --no-save-checkpoints` | — | `True` | Persist step checkpoints to disk (default: True) |
| `--eval-every` | — | `10` | Validation evaluation interval in steps (default: 10) |
| `--log-every` | — | `1` | Metric logging interval in steps (default: 1) |
| `--telemetry-every` | — | `0` | Internal health telemetry interval; 0 disables (default: 0) |
| `--telemetry-profile` | `core`, `full` | `core` | Internal telemetry collection detail profile (default: core) |
| `--max-wall-hours` | — | — | Soft wallclock limit in hours for clean preemption pause |
| `--trackers` | — | — | Comma-separated tracking backends |
| `--tracker-project` | — | `tinyarch-lab` | Project name for experiment trackers (default: tinyarch-lab) |
| `--wandb-mode` | `disabled`, `offline`, `online` | — | Weights & Biases sync mode |
| `--swanlab-mode` | `disabled`, `local`, `offline`, `cloud` | — | SwanLab tracking mode |

</details>

<details id="cmd-transfer-diag">
<summary><code>tinyarch-lab transfer-diag</code> — all 3 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--input` | — | — | JSON file of cross-scale source/target scores |
| `--min-spearman` | — | `0.7` | Minimum Spearman rho threshold |
| `--higher-is-better` | — | `False` | Rank higher metric values first |

</details>

<details id="cmd-universal-fit">
<summary><code>tinyarch-lab universal-fit</code> — all 4 arguments &amp; options</summary>

| Argument / Flag | Choices | Default | Help |
|---|---|---|---|
| `--input` | — | — | Input scaling trajectory JSON file |
| `--demo` | — | `False` | Run built-in synthetic scaling family demo |
| `--schedule` | — | `cosine` | LR schedule assumed in trajectory fit |
| `--horizon-rule` | `wd_only`, `sqrt_t`, `completep` | `wd_only` | Companion horizon LR/WD scaling rule |

</details>
