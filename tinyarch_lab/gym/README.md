# Signed Research Arena & Gym (`tinyarch_lab/gym/`)

Local JSON-RPC / MCP + HTTP sandboxed experimentation controller backed by SQLite FLOPs accounting, multi-round trajectory ledgers, multi-backend execution profiles (`micro_synthetic`, `local_shards`, `gpu_host`, `tpu_xla_host`), and HMAC-SHA256 evidence signing.

## Exposed Tools (`GymController` · 18 Tools)

### Arena Lifecycle & Trajectory Tools

- `describe_space` — inspect active protocol hash, execution profiles, resource topology, and workflow rules
- `get_resources` — probe sandbox capabilities (`subprocess_rlimit` / `bwrap` / `docker`), concurrency slots, and GPU/TPU manifests
- `read_reference` — read whitelisted task instructions (`instruction`), task metadata (`task`), `protocol`, `presets`, or `preset:<name>`
- `quote_experiment` — run iso-FLOP calibration (`<= 1%` vs `dense_gqa`) and compute integer FLOPs quote without spending budget
- `run_experiment` — idempotently (`idempotency_key`) reserve budget, execute sync/async trial under the chosen profile, score held-out `dev_bpb`, sign evidence, and log trajectory
- `get_job` / `get_result` — poll status and retrieve metrics + HMAC-SHA256 signed evidence for queued/running/completed trials
- `cancel_job` — terminate an active child worker cleanly and settle its reservation conservatively
- `finalize` / `get_submission` — freeze a winning `job_id`, noise-floor comparison, and session trajectory into a signed `tinyarch-lab-arena-submission-v1`, `tinyarch-lab-arena-card-v2`, and `tinyarch-lab-arena-trajectory-v1`

### Core Cost, Ledger & Verification Tools

- `list_methods` — enumerate registered presets and discovered `TINYARCH_LAB_METHOD_PATHS` plugins without importing plugin code
- `audit_candidate` — run fail-closed `FakeTensorMode` cost accounting
- `calibrate_candidate` — match candidate flops/token within `1%` of `dense_gqa`
- `submit_candidate_run` — bounded 1–8 step AdamW CPU sandbox submission with immediate `BudgetLedger` settlement
- `get_budget` — inspect remaining FLOPs and run quota
- `list_runs` — query recorded runs from the SQLite campaign ledger
- `compare_against_noise_floor` — compare candidate scores or run IDs against baseline noise floor at a configured z-threshold
- `verify_evidence` — authenticate `tinyarch-lab-gym-evidence-v1` or `tinyarch-lab-arena-submission-v1` receipts

## CLI Quickstart & Multi-Agent Integrations

```bash
# Quick built-in smoke check
python3 -m tinyarch_lab gym-demo

# Start MCP stdio server (Claude Code / MCP clients; see examples/mcp_config.json)
python3 -m tinyarch_lab gym-serve --transport stdio --profile micro_synthetic

# Start HTTP server bound to a Cloud TPU or GPU resource manifest
python3 -m tinyarch_lab gym-serve --transport http --profile tpu_xla_host \
  --resources tinyarch_lab/gym/examples/resources.tpu.json --data-dir /path/to/shards

# Run an end-to-end trial (zero-key reference agent or Claude Code / Codex CLI / OpenAI-compatible)
python3 -m tinyarch_lab gym-trial --config tinyarch_lab/gym/examples/openai_compatible.toml \
  --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"

# Offline verify exported submission bundles, trajectories, or Arena v2 cards
python3 -m tinyarch_lab gym-verify-submission results/arena/trajectories/tpu_v5p_fineweb_arena_v1.json
```

See `tinyarch_lab/gym/tasks/architecture-research/instruction.md`, `tinyarch_lab/gym/examples/` (`claude_code.toml`, `codex_cli.toml`, `openai_compatible.toml`, `resources.gpu.json`, `resources.tpu.json`), and [Arena & Gym Docs](../../docs/src/content/docs/arena/gym.md).

## Isolation Tiers & Container Deployment (`tinyarch_lab/gym/isolation.py`)

`probe_isolation_capabilities()` inspects Linux Landlock ABI availability, Bubblewrap (`bwrap`), and Docker without silent downgrade between backends:

- `subprocess_rlimit` — cross-platform CPU/file-size/FD bounds (`RLIMIT_AS` on Linux) for trusted local code
- `bwrap` — Linux Bubblewrap unprivileged namespace isolation with read-only runtime binds and isolated writable workspace
- `docker` — hardened non-root container execution (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit`, `--user 65532:65532`) via `tinyarch_lab/gym/Dockerfile`:

```bash
docker build -f tinyarch_lab/gym/Dockerfile --target worker -t tinyarch-lab-gym-worker:local .
docker build -f tinyarch_lab/gym/Dockerfile --target verifier -t tinyarch-lab-gym-verifier:local .
```
