# TinyArch Lab Documentation Site

Bilingual English and Simplified Chinese documentation built with [Astro Starlight](https://starlight.astro.build/) and deployed under `/tinyarch-lab/docs/`.

## Commands

```bash
# Regenerate auto-synced tables (298 core presets, 47 plugins, 41+21 optimizers, 24+6 ablation suites, 45+13 labs, 31 rules) & SVG charts
python3 docs/scripts/generate.py
python3 docs/scripts/generate.py --check

# Build static Starlight documentation site (output: docs/dist/)
cd docs
npm ci
DOCS_BASE=/tinyarch-lab/docs/ OBSERVATORY_URL=/tinyarch-lab/ npm run build
```

- English sources live under `src/content/docs/`; Simplified Chinese counterparts live at identical paths under `src/content/docs/zh-cn/`.
- `docs/scripts/generate.py --check` enforces 1:1 EN ↔ `zh-cn/` route parity and zero drift across generated docs, SVG charts, and `README*.md` summary tables.
