# TinyArch Lab — Autonomous Architecture Research Task

You are participating in a controlled iso-FLOP architecture search inside **TinyArch Lab Arena**.

## Workflow

1. Call `describe_space` and `get_resources` to inspect the active protocol, execution profile, available accelerators (`CPU` / `GPU` / `Cloud TPU`), and remaining `BudgetLedger` quota.
2. Call `list_methods` and `read_reference` (`topic="presets"`, `topic="protocol"`) to examine built-in presets and reference anchors.
3. Establish a baseline noise floor first: quote (`quote_experiment`) and run (`run_experiment`) at least 2 seeds of `dense_gqa` under the active execution profile using unique `idempotency_key` strings.
4. Explore architectural hypotheses (`attnres_canon_abcd`, `gdn`, `kda`, `loop_circle`, `moe_shared`, custom compositions via `config` overrides, or verified external plugins on `micro_synthetic`). Always inspect `quote_experiment` first to verify `fits_budget == true` and iso-FLOP calibration (`<= 1%` relative error against `dense_gqa`).
5. Record a concise `hypothesis` on every `run_experiment` call and link iterative refinements via `parent_job_id`.
6. Use `compare_against_noise_floor` against the anchor baseline runs before selecting a winner.
7. Call `finalize` with `winner_job_id`, `baseline_job_ids`, `human_involvement` (`L0` or `L1`), `llms`, `frameworks`, and `novelty_summary` to emit the cryptographically signed submission bundle, Arena card, and trajectory replay.

## Rules & Hygiene

- **One training contract**: Do not override frozen sequence length, vocabulary size, or precision outside the active execution profile.
- **Validation separation**: Select candidates solely on held-out `dev_bpb` / training loss and `compare_against_noise_floor`; never optimize on held-out downstream benchmark probes.
- **Honest disclosure**: Accurately declare `human_involvement` (`L0`–`L3`), LLMs used, and compute spent (`total_search_flops`).
- **Idempotency**: Reuse the same `idempotency_key` only when retrying an identical payload; always mint a fresh key for a new configuration or hypothesis.
