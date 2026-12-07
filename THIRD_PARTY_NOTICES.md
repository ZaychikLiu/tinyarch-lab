# Third-Party Notices and Attribution

TinyArch Lab is released under the [MIT License](LICENSE).

## Design & Ecosystem Inspiration

- **Open LLM Architecture & Systems Research** — TinyArch Lab's Observatory information architecture, `method.json` manifest-only plugin discovery pattern, per-method execution source fingerprinting design, `T3` `10^20`-FLOPs scaling ladder schema, Arena L0–L3 autonomy disclosure structure, and Starlight bilingual docs organization are original clean-room engineering designs inspired by open research across efficient sequence modeling, sparse attention, looped computation, residual highways, matrix optimizers, and fair compute-matched evaluation protocols.

## Clean-Room Reference Implementations

- Architecture presets, linear/fast-weight mixers, sparse attention patterns, residual connections, looped-depth modules, MoE routing rules, optimizers, and verification labs under `tinyarch_lab/` are original, clean-room PyTorch reference implementations written from public academic papers cited by `arXiv` identifier in `docs/src/content/docs/methods/sources.md` and `tinyarch_lab/models/registry.py`. They do not bundle proprietary weights or copied third-party CUDA/Triton kernels.

## Core Software Stack

- **Python runtime**: PyTorch, NumPy, pytest (each governed by its respective OSI-approved license).
- **Observatory & Docs**: React, Vite, TypeScript, Lucide React (`lucide-react`), Zod (`zod`), Astro (`astro`), and Starlight (`@astrojs/starlight`), governed by their respective MIT/ISC licenses.
