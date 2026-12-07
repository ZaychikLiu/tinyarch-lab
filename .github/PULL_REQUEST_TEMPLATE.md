## Summary

Closes #

## Change Scope

- [ ] Drop-in method plugin (`tinyarch_lab/methods/<name>/`)
- [ ] Built-in preset / architecture module (`tinyarch_lab/models/`)
- [ ] Ablation suite / Verification lab (`tinyarch_lab/experiments/`)
- [ ] Audited result / evidence ledger (`results/`, `evidence/`)
- [ ] Systems / Scaling (`tinyarch_lab/systems/`, `tinyarch_lab/scaling/`, `configs/scaling/`)
- [ ] Shared protocol / core training contract (`tinyarch_lab/protocol/`, `tinyarch_lab/train.py`, `tinyarch_lab/runtime/`)
- [ ] Workbench UI / Docs (`website/`, `docs/`, `README*.md`)

## Protocol & Verification Checklist

- [ ] `python3 -m pytest -q -m "not slow"` (or full `python3 -m pytest -q`) passes locally
- [ ] `python3 -m tinyarch_lab plugins --audit` passes with zero unknown operations
- [ ] `python3 -m tinyarch_lab check-public` reports zero leaked paths, hostnames, secrets, or private terms
- [ ] `python3 -m tinyarch_lab export-run --check` passes for all ledgered runs
- [ ] `python3 docs/scripts/generate.py --check` reports all generated docs and charts up to date
- [ ] `cd website && npm test && npm run typecheck && npm run build` passes
- [ ] No protocol tolerances (`1%` preflight, `1.5%` ablation, `2%` cumulative) or baseline seeds were modified without explicit justification

## AI Assistance & Autonomy Disclosure

- Involvement tier (`L0` no intervention / `L1` task specification / `L2` guided iteration / `L3` direct implementation):
- Tools / models used (if any) and verification summary:
