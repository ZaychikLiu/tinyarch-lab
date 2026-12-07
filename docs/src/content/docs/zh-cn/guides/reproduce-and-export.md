---
title: 复现实验与站点导出
description: 一键本地复现全部测试、账本校验、观测台 JSON 导出及双语文档站构建。
---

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
