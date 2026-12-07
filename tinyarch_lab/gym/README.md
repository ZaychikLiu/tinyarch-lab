# Signed Research Gym (`tinyarch_lab/gym/`)

Local JSON-RPC / MCP + HTTP sandboxed experimentation controller backed by SQLite FLOPs accounting and HMAC-SHA256 evidence signing.

## Exposed Tools (`GymController` · 8 Tools)

- `list_methods` — list registered presets and discovered plugins without importing plugin code
- `audit_candidate` — run fail-closed `FakeTensorMode` cost accounting
- `calibrate_candidate` — match candidate flops/token within `1%` of `dense_gqa`
- `submit_candidate_run` — reserve budget, validate candidate config/package inside `ExecutionSandbox`, sign receipt, and settle SQLite `BudgetLedger`
- `get_budget` — inspect remaining FLOPs and run quota
- `list_runs` — query recorded runs from the SQLite campaign ledger (status & limit filters)
- `compare_against_noise_floor` — compare candidate scores or run IDs against baseline noise floor at a configured z-threshold
- `verify_evidence` — authenticate an HMAC-SHA256 `tinyarch-lab-gym-evidence-v1` receipt

```bash
python3 -m tinyarch_lab gym-demo
```

## Isolation Tiers & Container Deployment (`tinyarch_lab/gym/isolation.py`)

`probe_isolation_capabilities()` inspects Linux Landlock ABI availability, Bubblewrap (`bwrap`), and Docker without silent downgrade between backends:

- `subprocess_rlimit` — cross-platform CPU/file-size/FD bounds (`RLIMIT_AS` on Linux) for trusted local code
- `bwrap` — Linux Bubblewrap unprivileged namespace isolation with read-only runtime binds and isolated writable workspace
- `docker` — hardened non-root container execution (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit`, `--user 65532:65532`) via `tinyarch_lab/gym/Dockerfile`:

```bash
docker build -f tinyarch_lab/gym/Dockerfile --target worker -t tinyarch-lab-gym-worker:local .
docker build -f tinyarch_lab/gym/Dockerfile --target verifier -t tinyarch-lab-gym-verifier:local .
```

See `tinyarch_lab/gym/examples/agent_session.toml` and `tinyarch_lab/gym/examples/resources.gpu.json` (validated by `validate_gpu_resources()`) as well as [Arena & Gym Docs](../../docs/src/content/docs/arena/gym.md).

Submissions execute 1–8 deterministic AdamW steps (default 2), evaluate held-out synthetic byte-token BPB, and check construction, finite gradients, causality, checkpoint restoration, and cost coverage. Receipts disclose the synthetic scope and actual execution optimizer; calibration still uses the frozen protocol optimizer. Training and validation forward costs settle as exact integers under the analytical cost contract. Failed workers retain the full reservation.
