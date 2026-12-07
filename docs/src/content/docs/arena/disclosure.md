---
title: Arena Disclosure Contract
description: L0–L3 human-involvement taxonomy and microlm-lab-arena-card-v2 disclosure schema.
---

Every measured entry in `results/arena/*.json` follows `/microlm-lab/docs/arena/card.template.json` (`microlm-lab-arena-card-v2`, with `microlm-lab-arena-card-v1` retained for legacy cost-only entries).

## Human-Involvement Tiers (`L0`–`L3`)

| Tier | Definition |
|---|---|
| `L0` | Autonomous exploration and verification after initial task prompt with zero manual intervention |
| `L1` | Human writes task specification and constraints; candidate architecture is proposed independently |
| `L2` | Collaborative human–agent review of hypotheses, hyperparameters, or debugging edits |
| `L3` | Direct human implementation or unrecorded historical authorship/resource provenance |

See `results/arena/attnres_canon.json` and `results/arena/loop_urm.json` for concrete examples inspectable interactively inside Observatory `#arena`.
