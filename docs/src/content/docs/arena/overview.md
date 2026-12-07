---
title: Arena Overview
description: Governance principles separating autonomous architecture discovery from audited benchmark verification.
---

The TinyArch Lab Arena & Signed Research Gym separates hypothesis generation from protocol verification:

1. **Fair Allocation**: Agent loops consume FLOPs under a bounded SQLite `BudgetLedger`. Failed/timed-out work is settled against the budget, never refunded.
2. **Protocol Separation**: Evaluation fixtures and audit hooks live outside candidate packages so models cannot modify scoring code or protocol tolerances.
3. **Candid Disclosure**: Every entry publishes an `L0–L3` human-involvement tier, model/agent harness stack, budget consumed, and explicit caveats (`results/arena/*.json`).
4. **Immutable Receipt**: Signed `tinyarch-lab-gym-evidence-v1` payloads bind candidate code SHA-256, `config_fingerprint`, and validation gates via HMAC-SHA256.
