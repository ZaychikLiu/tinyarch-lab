---
title: Signed Research Gym
description: MCP/HTTP experimentation server, isolated plugin validation, SQLite FLOPs accounting, and HMAC receipts.
---

`tinyarch_lab/gym/` exposes a local JSON-RPC / MCP and HTTP server (`GymController`) enabling autonomous research agents to inspect presets, audit costs, calibrate FLOPs, run bounded sandboxed candidate trials, and sign evidence receipts.

## Exposed Tools

| Tool | Role |
|---|---|
| `list_methods` | Enumerate built-in presets and discovered `TINYARCH_LAB_METHOD_PATHS` plugins |
| `audit_candidate` | Run fail-closed `FakeTensorMode` FLOPs accounting |
| `calibrate_candidate` | Match FFN/MoE width to `dense_gqa` within `<= 1%` across supported optimizers |
| `submit_candidate_run` | Reserve FLOPs, validate config + optional isolated plugin package via deterministic child sandbox steps + `dev_bpb` check, sign receipt, and settle budget |
| `get_budget` | Inspect `total_flops`, `reserved_flops`, `spent_flops`, `available_flops`, and remaining runs |
| `list_runs` | List recorded candidate runs filtered by status and limit |
| `compare_against_noise_floor` | Compare candidate run scores against a baseline noise floor with configurable z-threshold |
| `verify_evidence` | Authenticate `tinyarch-lab-gym-evidence-v1` payloads via HMAC-SHA256 |

```bash
python3 -m tinyarch_lab gym-demo
```

## Container Isolation & Kernel Capabilities

`tinyarch_lab/gym/isolation.py` exposes `probe_isolation_capabilities()`, `build_docker_command()`, and `validate_gpu_resources()` without silent fallback across isolation tiers:

- `subprocess_rlimit`: cross-platform process/FD/CPU limits (`RLIMIT_AS` on Linux) for trusted local experiments.
- `bwrap`: Linux Bubblewrap unprivileged namespaces with read-only system/runtime binds.
- `docker`: hardened non-root container invocation (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--user 65532:65532`) built from `tinyarch_lab/gym/Dockerfile`, plus sample configs in `tinyarch_lab/gym/examples/agent_session.toml` and `tinyarch_lab/gym/examples/resources.gpu.json`.

```bash
docker build -f tinyarch_lab/gym/Dockerfile --target worker -t tinyarch-lab-gym-worker:local .
docker build -f tinyarch_lab/gym/Dockerfile --target verifier -t tinyarch-lab-gym-verifier:local .
```

Gym trials are bounded local validation runs. A signed receipt authenticates the recorded evidence; it does not establish T3 completion or measured accelerator performance.
