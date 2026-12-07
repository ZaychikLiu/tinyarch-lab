---
title: Evidence & Audit Ledger
description: Immutable preflight cost proofs, post-run audits (tinyarch-lab-run-audit-v1), and HMAC-signed Gym receipts.
---

TinyArch Lab persists verifiable audit records under `evidence/` alongside published run summaries in `results/`:

- **`evidence/costs/`**: `FakeTensorMode` FLOPs proofs for baseline anchors and candidate architectures (`unknown_ops: {}`).
- **`evidence/audits/`**: committed baseline verification records (`tinyarch-lab-benchmark-audit-v1`, alongside per-run `tinyarch-lab-run-audit-v1` outputs from `python3 -m tinyarch_lab audit-run`) checking monotonic training steps, cumulative FLOPs variance (`<= 2%`), config/protocol hashes, and host-path sanitization.
- **`results/arena/`**: disclosure cards matching `tinyarch-lab-arena-card-v2` (and legacy cost-only `tinyarch-lab-arena-card-v1`).

Verify all committed ledger files at any time:

```bash
python3 -m tinyarch_lab export-run --check
python3 -m tinyarch_lab check-public
```
