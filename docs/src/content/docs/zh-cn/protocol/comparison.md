---
title: 开源生态定位与互操作指南
description: TinyArch Lab 与 TorchTitan、OLMo-core、LitGPT、lm-evaluation-harness、TransformerLens、vLLM、SGLang 及 Megatron-LM 的定位对照与衔接方式。
---

TinyArch Lab 是一个面向小尺度大模型架构组合、受控变量消融与等算力（Iso-FLOP）核算的**独立净室 PyTorch 研究工程实验台**——并非用于替代大规模分布式训练引擎、高吞吐推理引擎、下游评测基准或上游官方模型发布，而是补齐进入集群之前的**小尺度架构公平对照层**：五轴可组合架构（`298` 核心预设 + `47` 插件、`41` 核心 + `21` 前沿优化器、`16` 套硬件配置）、基于 `FakeTensorMode` 的前反向算力/状态审计、因果与数值等价验证实验室，以及面向主流 PyTorch 生态的轻量级适配器。

:::note[定位与归属声明]
- **原论文作者与上游开源归属**：仓库中以净室 PyTorch 重新实现的每一项架构、优化器与诊断思路，均明确归功于原论文作者与上游开源实现——包括 `Flash Linear Attention`、`nanochat`、`nanogpt`、`OLMo-core`、`TorchTitan`、`LitGPT`、`TransformerLens`、`Megatron-LM` 与 `lm-evaluation-harness`。完整 `arXiv` 引用与溯源见[方法来源与适配说明](/tinyarch-lab/docs/zh-cn/methods/sources/)与 [`THIRD_PARTY_NOTICES.md`](https://github.com/ZaychikLiu/tinyarch-lab/blob/main/THIRD_PARTY_NOTICES.md)。
- **仅限微型 CPU 健全性对照（`T0-v2`）**：内置的 `T0-v2`（`d=32`）数字全部为合成字节任务上的确定性微型 CPU 健全性与机制对照基线（`T1-Bridge`、`T2-50B`、`T3` 与 `Fixed-TPP` 全部 `130` 个集群单元保持 `status: "open"`），绝不外推为大规模预训练结论。
:::

## 与主流开源 LLM 系统项目的对比定位

| 开源项目 | 核心定位 | TinyArch Lab 致敬与借鉴的工程实践 | TinyArch Lab 的差异化与衔接点 |
| --- | --- | --- | --- |
| **TorchTitan** | PyTorch 原生 4D 并行预训练引擎 | FSDP2 分片顺序规范与可复现配置 | TinyArch Lab 在 `±1%` 等 FLOPs 下横向对照 298 项核心预设（+ 47 插件，含 `GDN`、`KDA`、`mHC`、`LoopLM`、`MLA`、`DSA`） |
| **OLMo-core** | 端到端开源预训练与严格实验记录 | 静态类型约束、检查点溯源与代码洁净门禁 | TinyArch Lab 在大规模集群前先用 `24 + 6` 组控制变量消融与 `45 + 13` 个证伪实验室收敛设计空间 |
| **LitGPT** | 简洁的 Python API、`save_pretrained` 与微调 CLI | 直观的 `from_pretrained` / `generate` 与可运行示例脚本 | TinyArch Lab 提供 `safetensors` + SHA-256 校验与零实际显存分配的 `FakeTensorMode` 算力核算 |
| **lm-evaluation-harness** | 标准化下游任务评测与 PEP 621 插件生态 | `[project.entry-points."tinyarch_lab.methods"]` 插件发现与评测协议 | 通过 `TinyArchEvalAdapter` 直接在 TinyArch Lab 检查点上执行 `loglikelihood`、`loglikelihood_rolling` 与 `generate_until` |
| **TransformerLens** | 基于前向钩子的机理可解释性工具 | 清晰的层间探针接口与激活追踪习惯 | `MonitorSuite` 与 `probe_*_lens` 将钩子扩展到循环深度、MoE 专家路由、深度残差与线性衰减状态 |
| **vLLM / SGLang** | 高并发线上服务、PagedAttention 与前缀复用 | 前缀缓存对比与 Roofline / KV 墙基准建模 | TinyArch Lab 支持 `safetensors` 导出、解析 Roofline / 并行规划与 `benchmarks/` 微基准验证 |
| **Megatron-LM** | 大规模集群训练基础设施 | 结构化模型配置契约与并行缩放核验 | 可通过 `python3 -m tinyarch_lab megatron-export --preset <name>` 一键导出对应配置配方 |

## 开箱即用的生态互操作流

```python
from tinyarch_lab import TinyArchEvalAdapter, ModularLM, build_model, get_preset, to_hf_config_dict

cfg = get_preset("hybrid_kda_mla_3_1", vocab_size=259, seq_len=64, d_model=128, n_layers=4)
model = build_model(cfg).eval()

# 1. Safetensors 安全权重保存与 SHA-256 完整性加载
model.save_pretrained("runs/hybrid_ckpt", safe_serialization=True)
reloaded = ModularLM.from_pretrained("runs/hybrid_ckpt", verify_checksum=True)

# 2. HuggingFace 风格配置导出与 EleutherAI lm-evaluation-harness 评测适配器
hf_cfg = to_hf_config_dict(cfg)
eval_model = TinyArchEvalAdapter.create_from_arg_string("pretrained=runs/hybrid_ckpt,batch_size=1")
scores = eval_model.loglikelihood([("Input context", " target continuation")])
```

```bash
# 导出 Megatron-Core 配置并执行确定性往返自检
python3 -m tinyarch_lab megatron-export --preset hybrid_kda_mla_3_1
python3 -m tinyarch_lab doctor --determinism --preset hybrid_kda_mla_3_1
```
