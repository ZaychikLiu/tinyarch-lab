---
title: Arena Rules
description: Eligibility, selection signals, isolation boundaries, and zero-leak submission rules.
---

- **No Selection on Held-Out Validation**: Candidates iterate against `dev` / diagnostic splits; final held-out scoring happens only after freezing candidate configuration and source hashes.
- **No Unaudited Protocol Edits**: Candidate submissions must not alter `tinyarch_lab/protocol/`, baseline anchors, or previously committed `results/` or `evidence/` artifacts.
- **Clean Public Hygiene**: Submissions must pass `python3 -m tinyarch_lab check-public` before review (zero local paths, private hostnames, secrets, or proprietary leakage).
- **Candid Negative Results**: Mechanism regressions or incomplete cells are documented alongside gains in `designCaveat`.
