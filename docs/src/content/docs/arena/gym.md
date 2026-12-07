---
title: Signed Research Arena & Gym
description: MCP/HTTP experimentation server, multi-backend profiles (CPU/GPU/TPU), trajectory replay, SQLite FLOPs accounting, and HMAC receipts.
---

`tinyarch_lab/gym/` exposes a local JSON-RPC / MCP and HTTP server (`GymController`) enabling autonomous coding agents (`Claude Code`, `Codex CLI`, `OpenAI-compatible` agents, or custom Python scripts) to discover the search space, quote iso-FLOP costs, run sandboxed CPU or GPU/TPU trials, track multi-round trajectories, and emit verifiable signed submissions.

## Exposed Tools (`18` MCP & HTTP Tools)

| Tool | Role |
|---|---|
| `describe_space` | Inspect protocol metadata, execution profiles (`micro_synthetic`, `local_shards`, `gpu_host`, `tpu_xla_host`), and workflow rules |
| `get_resources` | Probe sandbox isolation backends, concurrency slots, and validated GPU/TPU resource manifests |
| `read_reference` | Read whitelisted task instructions (`instruction`), `task`, `protocol`, `presets`, or `preset:<name>` |
| `quote_experiment` | Calibrate width to `dense_gqa` (`<= 1%`) and quote integer FLOPs without debiting `BudgetLedger` |
| `run_experiment` | Idempotently (`idempotency_key`) reserve FLOPs, run sync/async trial, evaluate held-out `dev_bpb`, sign receipt, and append trajectory |
| `get_job` / `get_result` | Poll job status (`queued`/`running`/`completed`/`failed`/`cancelled`) and fetch signed metrics |
| `cancel_job` | Stop an active trial worker and conservatively settle its reservation |
| `finalize` / `get_submission` | Freeze winning `job_id`, noise-floor check, and `L0–L3` disclosure into signed submission, card, and trajectory JSON |
| `list_methods` | Enumerate built-in presets and discovered `TINYARCH_LAB_METHOD_PATHS` plugins |
| `audit_candidate` | Run fail-closed `FakeTensorMode` FLOPs accounting |
| `calibrate_candidate` | Match FFN/MoE width to `dense_gqa` within `<= 1%` across supported optimizers |
| `submit_candidate_run` | Direct 1–8 step sandboxed CPU submission with immediate `BudgetLedger` settlement |
| `get_budget` / `list_runs` | Inspect `BudgetLedger` quota and recorded runs |
| `compare_against_noise_floor` | Compare candidate run scores against a baseline noise floor at a configurable z-threshold |
| `verify_evidence` | Authenticate `tinyarch-lab-gym-evidence-v1` or `tinyarch-lab-arena-submission-v1` payloads via HMAC-SHA256 |

```bash
# Quick local trial with the zero-API-key reference agent
python3 -m tinyarch_lab gym-trial \
  --config tinyarch_lab/gym/examples/openai_compatible.toml \
  --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"

# Verify exported trajectories or submission bundles offline
python3 -m tinyarch_lab gym-verify-submission results/arena/trajectories/tpu_v5p_fineweb_arena_v1.json
```

## Multi-Backend Execution & Container Isolation

`tinyarch_lab/gym/isolation.py` exposes `probe_isolation_capabilities()`, `build_docker_command()`, `validate_gpu_resources()`, and `validate_tpu_resources()` without silent fallback across isolation tiers:

- `subprocess_rlimit`: cross-platform process/FD/CPU limits (`RLIMIT_AS` on Linux) for trusted local experiments.
- `bwrap`: Linux Bubblewrap unprivileged namespaces with read-only system/runtime binds.
- `docker`: hardened non-root container invocation (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--user 65532:65532`) built from `tinyarch_lab/gym/Dockerfile`.
- `gpu_host` & `tpu_xla_host`: resource placement manifests in `tinyarch_lab/gym/examples/resources.gpu.json` and `resources.tpu.json` for single-host CUDA or PyTorch/XLA GSPMD execution on real tokenized corpus shards.

Gym receipts and trajectories verify integrity, iso-FLOP admission, and public hygiene; they remain scoped to the disclosed dataset, step horizon, and accelerator profile.
