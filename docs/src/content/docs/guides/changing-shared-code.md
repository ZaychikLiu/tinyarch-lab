---
title: Changing Shared Code
description: Rules for modifying protected protocol, core shell, or ledger contracts.
---

Changes under `tinyarch_lab/protocol/`, `tinyarch_lab/train.py`, `tinyarch_lab/runtime/`, `configs/scaling/t3.json`, `results/`, and `evidence/` affect cross-model comparability and require extra verification:

1. Open an issue explaining the change before altering shared protocol or shell files.
2. Never relax protocol tolerances (`1%` preflight, `1.5%` ablation preflight, `2%` cumulative amortized) or swap baseline anchor seeds to benefit a candidate model.
3. Run deterministic golden forward/backward verification (`tinyarch_lab.checks.golden`) and re-check all ledgered records (`tinyarch-lab export-run --check`).
4. Keep `results/runs/`, `evidence/audits/`, and `evidence/costs/` append-only: never overwrite historical verified run records with altered numbers.
