---
title: Ecosystem Comparison & Interoperability
description: How TinyArch Lab relates to TorchTitan, OLMo-core, LitGPT, lm-evaluation-harness, TransformerLens, vLLM, SGLang, and Megatron-LM.
---

TinyArch Lab is an **independent clean-room PyTorch research engineering & ablation workbench** for small-scale LLM architecture composition, controlled ablations, and iso-FLOP accounting—not a replacement for multi-thousand-GPU training engines, high-throughput inference servers, standard benchmark suites, or official upstream model releases. It isolates the pre-cluster **architecture-comparison layer**: composable 5-axis design (`298` core presets + `47` plugins, `41` core + `21` frontier optimizers, `16` hardware profiles) + `FakeTensorMode` FLOPs/state auditing + causal & numerical parity verification + lightweight adapters into the wider PyTorch ecosystem.

:::note[Scope & Attribution]
- **Upstream paper & open-source credit**: Every architecture, optimizer, and diagnostic mechanism re-implemented in clean-room PyTorch here credits its original paper authors and upstream open-source implementations—including `Flash Linear Attention`, `nanochat`, `nanogpt`, `OLMo-core`, `TorchTitan`, `LitGPT`, `TransformerLens`, `Megatron-LM`, and `lm-evaluation-harness`. See [Method Sources](/tinyarch-lab/docs/methods/sources/) and [`THIRD_PARTY_NOTICES.md`](https://github.com/ZaychikLiu/tinyarch-lab/blob/main/THIRD_PARTY_NOTICES.md) for primary `arXiv` provenance.
- **Tiny CPU sanity controls only (`T0-v2`)**: Bundled `T0-v2` (`d=32`) runs are deterministic micro-CPU sanity and comparison controls on synthetic byte-token tasks (`status: "open"` across all `130` `T1-Bridge`, `T2-50B`, `T3`, and `Fixed-TPP` cluster cells), never extrapolated to large-scale claims.
:::

## Positioning Against Flagship OSS LLM Projects

| Project | Primary Focus | What TinyArch Lab Credits & Learns From | Where TinyArch Lab Differs & Connects |
| --- | --- | --- | --- |
| **TorchTitan** | Native PyTorch 4D pretraining (`FSDP2`, TP/PP/CP/EP) | FSDP2 sharding ordering and reproducible config discipline | TinyArch Lab compares 298 core presets (+ 47 plugins) such as `GDN`, `KDA`, `mHC`, `LoopLM`, `MLA`, and `DSA` under matched `±1%` FLOPs |
| **OLMo-core** | End-to-end open pretraining & immutable manifests | Strict typing, checkpoint provenance, and config hygiene | TinyArch Lab isolates single-axis architectural ablations (`24 + 6` suites) and `45 + 13` falsification labs before full training |
| **LitGPT** | Clean Python API, `save_pretrained`, and CLI fine-tuning | Ergonomic `from_pretrained` / `generate` UX and runnable recipes | TinyArch Lab ships clean-room `safetensors` + SHA-256 verification and automatic `FakeTensorMode` op-level accounting |
| **lm-evaluation-harness** | Standardized downstream eval & PEP 621 entry points | `[project.entry-points."tinyarch_lab.methods"]` plugin discovery & eval contract | Use `TinyArchEvalAdapter` to run `loglikelihood`, `loglikelihood_rolling`, and `generate_until` on any TinyArch Lab checkpoint |
| **TransformerLens** | Hook-based mechanistic interpretability on standard LMs | Clean forward hooks and Logit/Tuned/Jacobian lens APIs | `MonitorSuite` and `probe_*_lens` extend hooks across looped depth, MoE routing, depth residuals, and recurrent state decay |
| **vLLM / SGLang** | Production serving, PagedAttention & RadixAttention | Prefix-cache benchmarks and roofline/KV-wall modeling | TinyArch Lab exports `safetensors` weights and includes analytical roofline, KV-cache, and `benchmarks/` micro harnesses |
| **Megatron-LM** | Large-scale distributed pretraining on NVIDIA clusters | Structured model config contracts and scaling checklists | Export TinyArch Lab configs cleanly via `python3 -m tinyarch_lab megatron-export --preset <name>` |

## Direct Interoperability Workflows

```python
from tinyarch_lab import TinyArchEvalAdapter, ModularLM, build_model, get_preset, to_hf_config_dict

cfg = get_preset("hybrid_kda_mla_3_1", vocab_size=259, seq_len=64, d_model=128, n_layers=4)
model = build_model(cfg).eval()

# 1. Clean-room safetensors checkpoint with SHA-256 manifest (never unguarded pickle)
model.save_pretrained("runs/hybrid_ckpt", safe_serialization=True)
reloaded = ModularLM.from_pretrained("runs/hybrid_ckpt", verify_checksum=True)

# 2. HuggingFace-style config export & EleutherAI lm-evaluation-harness adapter
hf_cfg = to_hf_config_dict(cfg)
eval_model = TinyArchEvalAdapter.create_from_arg_string("pretrained=runs/hybrid_ckpt,batch_size=1")
scores = eval_model.loglikelihood([("Input context", " target continuation")])
```

```bash
# Export Megatron-Core recipe and check runtime/determinism health
python3 -m tinyarch_lab megatron-export --preset hybrid_kda_mla_3_1
python3 -m tinyarch_lab doctor --determinism --preset hybrid_kda_mla_3_1
```
