---
title: Reproduce & Export
description: Rebuild Observatory JSON payloads, verify immutable ledgers, and run CI gates locally.
---

Run all deterministic benchmarks, regenerate Observatory exports, and check freshness locally:

```bash
python3 -m pytest -q
python3 -m tinyarch_lab plugins --audit
python3 -m tinyarch_lab check-public
python3 -m tinyarch_lab export-run --check
python3 -m tinyarch_lab export-site --out-dir website/src/data
python3 docs/scripts/generate.py --check
cd website && npm test && npm run typecheck && npm run build
cd ../docs && DOCS_BASE=/tinyarch-lab/docs/ npm run build
```

All outputs written to `website/src/data/` are validated against runtime Zod schemas (`website/src/lib/schemas.ts`) and tested for strict finiteness (`allow_nan=False`) and zero leaked paths/hostnames.
