# Core Model Library (`tinyarch_lab/models/`)

`tinyarch_lab/models/` implements the composable 5-axis `ModularLM` architecture shell (`LMConfig`), reference sequence mixers, residual highways, FFN/MoE routing strategies, looped recurrence schedules, parametric memory augmentations, and drop-in `method.json` plugins.

The current registry contains **298 core presets** across **10 families** alongside **47 `method.json` plugins** under `tinyarch_lab/methods/`. The surrounding framework exposes **41 core + 21 frontier optimizers**, **24 core + 6 extended ablation suites**, **45 conjecture + 13 frontier verification labs**, and **110 T0-v2 IsoFLOP reference runs**; these are catalog and micro-CPU reference counts, not completed large-scale GPU pretraining experiments.

## Structure

- `config.py`: Canonical frozen `LMConfig` dataclass and deterministic SHA-256 `fingerprint` builder.
- `lm.py`: `TransformerBlock` / `ModularBlock` and `ModularLM` executing `execution_plan()` (including looped recurrence, `Model Carving` sublayer gates, `TBPTL` truncated unrolling, optional `cu_seqlens` packed block-diagonal masking, and telemetry capture).
- `mixers/`:
  - `attention.py`: Causal MHA/GQA/MQA/MLA/GVA/SWA/FoX/YOCO/DiffAttnV2/XSA/HeadwiseGate/LearnableSink (`F.scaled_dot_product_attention` fast path on standard attention, eager fallback when custom score modifiers are active).
  - `linear.py`: Unified causal linear/fast-weight/SSM/Delta-rule reference mixers (`deltanet`, `gdn`, `gdn2`, `stable_gdn2`, `kda`, `gla`, `retnet`, `rwkv7`, `hgrn2`, `mamba2`, `mamba3`, `ttt_*`, `titans`, `lact`, `comba`, `mesanet`, `path`, `cyfa`, `kla`, `eda`, `lightning`, `mlstm`, `efla`, `m2rnn`, `hla2`, `gka`) with exact FP32 chunkwise-vs-recurrent parity checks.
  - `sparse.py`: Structural sparse selection mechanisms (`dsa`, `nsa`, `moba`, `qsa`, `seer`, `cobs`, `indexcache`, `hysparse2`, `cumulant_sparse`, `dosa`, `cat_attn`, `infllm_v2`, `twilight`).
  - `hybrid.py`: Dispatches hybrid schedules (`3:1` / `7:1` / `4:1`), Hymba, and tensor-product attention (`tpa`) alongside standard mixer families.
- `macro/`:
  - `residual.py`: `PreNorm`, `PeriNorm`, `AttnRes`, `Block AttnRes`, `HC`, `mHC`, `mHC-lite`, `go-mHC`, `xHC`, `MHAR`, `MSAR`, `SimpleHC`, `DenseFormer`, `LAuReL`, `MUDD`, `Canon-A/B/C/D`, `Smear`, and `Backout`.
  - `moe.py`: `DenseFFN` (`situ_glu`, `swiglu`, `conv_swiglu`, `relu2`, `powlu`), MoE routing (`aux_free`, `quantile`, `causal_mqb`, `hash`, `zero_top_p`, `shared_pool`, `latent_moe`, `relu_routing`).
  - `looped.py` & `memory.py`: `PRC`, `Ouro`, `DeepLoop`, `UT-ACT`, `Circle`, `Fixed Recursive` / `URM`, `DEQ`, `MoLT`, `ALF`, `LoopRes`, plus `Engram`, `PLE`, `XGram`, `PKM`, `Cartridge`, `MemoryAttn`.
- `registry.py` & `plugins.py`: Canonical preset descriptors (`PRESETS`, `PRESET_META`) and manifest-driven plugin loader (`HOOKS`: `mixer`, `ffn`, `block`, `model`, `init`, `stages`, `check`, `config_overrides`, `frozen`).

## Notes & Scope

- Supported top-level FFN values include `situ_glu`, `swiglu`, `conv_swiglu`, `relu2`, `powlu`, `moe`, and `latent_moe`; router selection belongs to `moe_balance`, separately from the FFN type. Check `config.py` for accepted configuration fields and `registry.py` for the full preset inventory.
- Reference implementations, deterministic labs, and T0-v2 micro-CPU baselines establish local mechanism behavior and compute-audit parity. They do not establish large-scale GPU pretraining quality or measured cluster throughput.
