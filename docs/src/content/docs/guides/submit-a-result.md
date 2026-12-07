---
title: Submit a Result or Method
description: End-to-end contribution workflow from Issue claim through audit-run, export-run, and CI verification.
---

1. **Open an Issue First**: Select the matching form (`Propose a Method / Plugin`, `Propose a Verification Lab or Ablation Suite`, or `Claim a Scaling Cell`).
2. **Implement Without Touching Core When Possible**: Prefer drop-in plugins under `tinyarch_lab/methods/<name>/` and validate with `python3 -m tinyarch_lab plugins --audit`.
3. **Train & Audit**: Run `python3 -m tinyarch_lab train ...` and write the unsealed post-run audit report next to the run directory (never inside `--run-dir` itself):
   ```bash
   python3 -m tinyarch_lab audit-run --run-dir runs/my_run --output runs/my_run.audit.json
   ```
4. **Export Immutable Ledger Record**:
   ```bash
   python3 -m tinyarch_lab export-run --run-dir runs/my_run --run-id t0_my_method --title "My Method" --method-id my_method --audit-path runs/my_run.audit.json --tier T0
   ```
5. **Refresh Generated Docs & Verify Hygiene**:
   ```bash
   python3 docs/scripts/generate.py
   python3 -m tinyarch_lab check-public
   python3 -m tinyarch_lab export-run --check
   ```
6. Open a single clean Pull Request referencing `Closes #<issue>` and completing all checklist items in `.github/PULL_REQUEST_TEMPLATE.md`.
