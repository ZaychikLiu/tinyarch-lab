<div align="center">

<a href="https://zaychikliu.github.io/tinyarch-lab/?lang=zh">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-zh-light.svg">
  <img src="assets/banner-zh-light.svg" alt="TinyArch Lab — 独立轻量级大模型架构研究实验台" width="100%">
</picture>
</a>

<p><strong>面向小尺度大模型架构组合、受控变量消融与等算力（Iso-FLOP）核算的独立净室 PyTorch 研究实验台。</strong></p>

<p>
  <a href="https://zaychikliu.github.io/tinyarch-lab/?lang=zh">交互式实验台</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/">Starlight 中文文档</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/reference/api/">API 与 CLI 手册</a> ·
  <a href="https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/protocol/comparison/">开源生态对比</a> ·
  <a href="CHANGELOG.md">更新日志</a> ·
  <a href="README.md">English</a>
</p>

<p>
<a href="CHANGELOG.md"><img alt="Version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-A83650?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://github.com/ZaychikLiu/tinyarch-lab/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/ZaychikLiu/tinyarch-lab/ci.yml?branch=main&style=flat-square&label=CI&color=157056&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard"><img alt="T0-v2 运行" src="https://img.shields.io/badge/T0--v2%20%E8%BF%90%E8%A1%8C-110-1C5B9E?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<a href="https://zaychikliu.github.io/tinyarch-lab/?lang=zh#architectures?sub=atlas"><img alt="架构预设" src="https://img.shields.io/badge/%E6%9E%B6%E6%9E%84%E9%A2%84%E8%AE%BE-298%20%2B%2048%20%E6%8F%92%E4%BB%B6-A83650?style=flat-square&labelColor=242B35" height="20"></a>&nbsp;
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-157056?style=flat-square&labelColor=242B35" height="20">&nbsp;
<a href="LICENSE"><img alt="MIT 协议" src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MIT-525B68?style=flat-square&labelColor=242B35" height="20"></a>
</p>

</div>

<p align="center">
<a href="https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workbench-preview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/workbench-preview-light.png">
  <img src="assets/workbench-preview-light.png" alt="TinyArch Lab 交互式实验台界面预览" width="100%">
</picture>
</a>
</p>

## 定位与归属声明

- **独立研究工程实验台**：`TinyArch Lab` 是一个面向小尺度大模型架构组合、受控消融实验与等算力（Iso-FLOP）核算的独立净室 PyTorch 研究实验台——并非官方模型发布，也不是前沿大模型榜单。
- **原论文作者与上游开源归属**：仓库中以净室 PyTorch 重新实现的每一项架构机制、优化器与诊断探针，其思想与原始贡献均归属于原论文作者与上游开源实现（包括 `Flash Linear Attention`、`nanochat`、`nanogpt`、`OLMo-core`、`TorchTitan`、`LitGPT`、`TransformerLens`、`Megatron-LM` 与 `lm-evaluation-harness`）。完整 `arXiv` 引用与溯源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与[方法来源与适配说明](docs/src/content/docs/zh-cn/methods/sources.md)。
- **仅限微型 CPU 健全性对照（`T0-v2`）**：内置的 `T0-v2`（`d=32`）结果仅用于合成字节任务上的确定性微型 CPU 健全性与机制对照。跨越 `T1-Bridge`、`T2-50B`、`T3` 与 `Fixed-TPP` 的 `130` 个扩展单元均保持 `status: "open"`，绝不将 `T0-v2` 数值外推为大规模预训练结论。

## 快速开始

```bash
git clone https://github.com/ZaychikLiu/tinyarch-lab.git && cd tinyarch-lab
python3 -m pip install -e ".[dev]"
```

> 在 Linux CPU 环境中，建议先安装 CPU 版 PyTorch wheel（`python3 -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"`），再执行 `pip install -e ".[dev]"`，避免拉取数 GB 的 CUDA 依赖。

**Python API（5 行）：**

```python
from tinyarch_lab import build_model, get_preset, audit_model_cost

cfg = get_preset("hybrid_kda_mla_3_1", d_model=256, n_layers=8)
model = build_model(cfg)
audit = audit_model_cost(cfg)
print(cfg.fingerprint[:12], audit["flops_per_token"], audit["unknown_ops"])
```

**CLI 与快速示例：**

```bash
python3 -m tinyarch_lab list --family linear
python3 -m tinyarch_lab audit --preset kda
python3 -m tinyarch_lab doctor --determinism --preset dense_gqa
python3 -m tinyarch_lab gym-trial --config tinyarch_lab/gym/examples/openai_compatible.toml --agent-cmd "python3 tinyarch_lab/gym/examples/run_reference_agent.py"
OMP_NUM_THREADS=1 python3 examples/03_save_load_safetensors_and_generate.py
OMP_NUM_THREADS=1 python3 benchmarks/bench_architectures.py --fast --markdown
```

> 可通过 `python3 -m tinyarch_lab gym-serve`（MCP stdio / HTTP）接入 Claude Code、Codex CLI 或 OpenAI 兼容 Agent，支持 `micro_synthetic`、`local_shards`、`gpu_host` 与 `tpu_xla_host` 四档执行环境，并用 `gym-verify-submission` 离线校验提交包与轨迹回放。通过 `pip install -e ".[interop]"` 启用 `safetensors` 与 HuggingFace 生态互操作（内置兼容 EleutherAI `lm-evaluation-harness` 的 `TinyArchEvalAdapter`）。

## 10 大家族五轴可组合架构

每个架构都绑定不可变 SHA-256 `LMConfig`，跨五个正交轴（`mixer`、`pe`、`residual`、`norm`、`ffn`）以及循环深度与外部记忆控制，在统一 `ModularLM` 外壳与零权重分配 `FakeTensorMode` 算力追踪下运行。仓库现注册 **298 个核心预设**、**48 个 `method.json` 插件（共 330 项注册预设）**、**41 核心 + 21 前沿优化器**、**24 + 6 组消融套件**、**45 + 13 项验证实验室**与 **16 套硬件配置**。

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/five_axis_architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/five_axis_architecture-light.svg">
  <img src="assets/five_axis_architecture-light.svg" alt="TinyArch Lab 架构与评测全栈图" width="100%">
</picture>
</p>

<!-- generated:model-zoo -->
| 家族 | 数量 | 代表预设（全部 298 项完整清单见文档） |
|---|---:|---|
| **稠密基线** | 4 | `dense_gqa` · `dense_mha` · `dense_full` · `mha_no_ve` |
| **线性 / 状态空间** | 56 | `gdn` · `kda` · `deltanet` · `gla` · `mamba2` · `retnet` · (+50) |
| **KV 高效** | 19 | `mla` · `yoco` · `yoco_pp` · `dense_mqa` · `mla_nope` · `mla_qknorm` · (+13) |
| **稀疏注意力** | 19 | `dsa` · `nsa` · `moba` · `qsa` · `seer` · `cobs_sparse` · (+13) |
| **混合架构** | 27 | `hybrid_kda_mla_3_1` · `hybrid_gdn_full_3_1` · `deltanet_hybrid` · `gdn_hybrid_swa` · `qsa_hybrid` · `moba_hybrid` · (+21) |
| **混合专家** | 28 | `moe_aux_free` · `latent_moe` · `moe_hash` · `moe_quantile` · `moe_mqb` · `moe_zero_top_p` · (+22) |
| **循环深度** | 42 | `loop_prc` · `loop_ouro` · `loop_mor` · `loop_deeploop` · `t3_looped_moe` · `loop_fixed_recursive` · (+36) |
| **残差通道** | 37 | `hc` · `mhc` · `attnres` · `block_attnres` · `residual_standard` · `simplehc` · (+31) |
| **外部记忆** | 13 | `engram_gqa` · `memory_attn_gqa` · `xgram_gqa` · `pkm_gqa` · `ple_stem_gqa` · `cartridge_gqa` · (+7) |
| **位置与修饰算子** | 53 | `dense_sssl` · `swa` · `fox` · `fix` · `wall_attn` · `multimax` · (+47) |
<!-- /generated:model-zoo -->

## 实验边界声明与 T0-v2 基准结果

- **已验证的本地微尺度基准（T0 / T0-v2）**：当前全部实测数据均为 **T0-v2 微型 CPU 合成参考基准**（`110` 条 IsoFLOP 运行、`45 + 13` 项验证实验室、`24 + 6` 组消融实验）。
- **严格算力与一致性门禁**：所有候选均基于 `FakeTensorMode` 相对 `dense_gqa` 对齐到 `±1%` 预检与 `±2%` 累计 FLOPs，并受 FP32 分块 vs 递归误差 `< 1e-4` 与 `FairnessLedger` 约束。
- **开放集群扩展矩阵（尚未认领）**：跨越 `T1-Bridge`（24）、`T2-50B`（10）、`T3`（16）与 `Fixed-TPP`（80）的 `130` 个 GPU/TPU 扩展单元仍严格处于 `open` 状态；合成 T0-v2 基准不代表大规模预训练排名。
- **本地一键核验**：可在 CPU 本地执行 `OMP_NUM_THREADS=1 python3 -m pytest -q`、`python3 -m tinyarch_lab plugins --audit`、`python3 -m tinyarch_lab export-run --check` 与 `python3 -m tinyarch_lab check-public`。

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/isoflop-top20-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/isoflop-top20-zh-light.svg">
  <img src="assets/isoflop-top20-zh-light.svg" alt="T0-v2 IsoFLOP Top-20 与 dense_gqa 锚点对比" width="100%">
</picture>
</p>

<!-- generated:leaderboard -->
> **范围说明**：以下 Top-10 摘要全部属于 **T0-v2 微型 CPU 合成参考基准**（60 步，配对种子 42, 137, 2026，非大规模 GPU 预训练排名），相对 `dense_gqa` 满足 `±1%` 预检与 `±2%` 累计 FLOPs 准入。

| 排名 | 预设 | 家族 | Val BPB ↓ | Δ BPB | MQAR ↑ | 归纳 ↑ |
|---:|---|---|---:|---:|---:|---:|
| 1 | [`canon_depth_lab`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=canon_depth_lab) | 残差通道 | 2.143 | -0.226 | 13.9% | 10.9% |
| 2 | [`attnres_full_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=attnres_full_canon_abcd) | 残差通道 | 2.153 | -0.216 | 14.6% | 12.5% |
| 3 | [`ngram_canon_attnres`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=ngram_canon_attnres) | 残差通道 | 2.156 | -0.213 | 10.8% | 12.0% |
| 4 | [`attnres_canon_abcd`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=attnres_canon_abcd) | 残差通道 | 2.169 | -0.200 | 13.9% | 13.0% |
| 5 | [`hydra`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=hydra) | 残差通道 | 2.234 | -0.135 | 14.2% | 13.0% |
| 6 | [`stickbreaking_attn`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=stickbreaking_attn) | 位置与修饰算子 | 2.239 | -0.130 | 9.0% | 10.4% |
| 7 | [`engram_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=engram_gqa) | 外部记忆 | 2.301 | -0.068 | 16.3% | 11.5% |
| 8 | [`gated_attention_headwise`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=gated_attention_headwise) | 位置与修饰算子 | 2.304 | -0.065 | 16.7% | 15.1% |
| 9 | [`nanogpt_speedrun`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=nanogpt_speedrun) | 残差通道 | 2.322 | -0.047 | 12.5% | 10.4% |
| 10 | [`hnet_chunk_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=hnet_chunk_gqa) | 外部记忆 | 2.326 | -0.043 | 13.2% | 15.1% |
| … | *略去 10 条* | | | | | |
| 21 | [`dense_gqa`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard&run=dense_gqa) **基准锚点** | 稠密基线 | 2.369 | +0.000 | 15.6% | 16.1% |

[全部 110 条 T0-v2 参考运行](docs/src/content/docs/zh-cn/results/leaderboard.md) · [在线文档](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/results/leaderboard/) · [实验台交互回放](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#benchmarks?sub=leaderboard)
<!-- /generated:leaderboard -->

## Cloud TPU 2B 实证案例（`v0.2.0`）

与上方的 `T0-v2` 微型 CPU 对照严格隔离（跨越 `T1-Bridge` / `T2-50B` / `T3` / `Fixed-TPP` 的 `130` 个集群扩展单元仍保持 `status: "open"`），`v0.2.0` 补充了在 **五套公开开源预训练语料**（`FineWeb-Edu`、`Dolma 3`、`ClimbMix`、`DCLM`、`Atlantic-CC v1.0`）上完成的 Cloud TPU `v5e`/`v5p` `2B-token`（`7,629` 步）受控机制研究。以下为 `Dolma 3` 纯 Dense（`v5e`, `bs=32, ga=4`, 固定 `9.96M` held-out tokens）核心摘要：

| 构型（`Dolma 3` 纯 Dense `v5e`） | 种子 `47 / 48` BPB ↓ | 均值 BPB ↓ | 相对 `Dense L12`（mBPB） | 实测 `MFU` |
|---|---:|---:|---:|---:|
| `Dense L12 + Scaled BlockAttnRes` (`attnres_scale_sqrt_d=True`) | `1.012694 / 1.012718` | **`1.012706`** | **`-20.23`** | `0.257–0.270` |
| `Dense K3 + UntiedAttn + GV` (`loop_untied_attn`) | `1.014687 / 1.015026` | `1.014857` | `-18.08` | `0.168–0.188` |
| `Dense L12 + MHAR4` (`H=4`, `bs=16, ga=8`) | `1.017924 / 1.015409` | `1.016667` | `-16.27` | `0.126–0.158` |
| `Dense L16`（16 个独立物理层） | `1.018471 / 1.019529` | `1.019000` | `-13.94` | `0.303–0.337` |
| `Dense L12`（**基准锚点**） | `1.033188 / 1.032688` | `1.032938` | `0.00` | `~0.351` |
| `Dense K3`（`4 层 × 3 轮循环`） | `1.033378 / 1.034645` | `1.034012` | `+1.07` | `0.349–0.354` |

五套开源语料上的 `MoE 2B`（`v5p`）对照亦证实：未缩放单头 `BlockAttnRes (H=1)` 在多域语料上存在强烈双稳态波动（`Dolma 3` 三种子差跨度达 `+6.96 / -6.32 / -9.72 mBPB`），开启 `attnres_scale_sqrt_d=True` 后双种子极差收窄至 `0.024 mBPB`。完整实验与 6 域分层行为探针见：[Cloud TPU 2B 实证案例](docs/src/content/docs/zh-cn/results/tpu-case-studies.md) · [在线文档](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/results/tpu-case-studies/) · [JSON 账本](results/tpu_studies/v020_tpu_2b_empirical_studies.json)。

## 开源生态定位（Where TinyArch Lab Fits）

TinyArch Lab 与大规模预训练引擎、下游标准评测框架互补，专注补齐**五轴架构公平对照层**：在 `±1%` `FakeTensorMode` 等算力与 FP32 数值等价门禁下先收敛结构与机制选择。

| 开源项目 | 核心定位 | TinyArch Lab 的差异化定位与衔接 |
|---|---|---|
| **TorchTitan** | PyTorch 原生 4D 并行预训练引擎（`FSDP2`、TP/PP/CP/EP） | 在进入集群预训练前，于等算力约束下横向对比 298+ 架构（`GDN`、`KDA`、`mHC`、`LoopLM`、`MLA`、`DSA` 及 48 个内置插件） |
| **OLMo-core** | 端到端开源预训练与不可变实验清单 | 通过 `24 + 6` 组控制变量消融与 `45 + 13` 项证伪实验室在微尺度提前收束设计空间 |
| **LitGPT** | 简洁 Python API、权重保存与微调 CLI | 提供 `safetensors` + SHA-256 校验以及零显存分配的 `FakeTensorMode` 算子级成本审计 |
| **`lm-evaluation-harness`** | 标准化下游任务评测基准 | 内置 `TinyArchEvalAdapter`（`loglikelihood`、`loglikelihood_rolling`、`generate_until`）与 PEP 621 插件入口 |

完整 7 项开源项目对照与互操作代码：[开源生态对比（在线文档）](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/protocol/comparison/) · [本地文档](docs/src/content/docs/zh-cn/protocol/comparison.md)

## 导航与贡献

| 资源 | 入口 |
|---|---|
| **交互式实验台** | [zaychikliu.github.io/tinyarch-lab](https://zaychikliu.github.io/tinyarch-lab/?lang=zh)（`#architectures?sub=atlas`、`#benchmarks?sub=leaderboard`、`#ablations`、`#scaling`、`#architectures?sub=arena`） |
| **Starlight 文档站** | [中文文档](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/) · [English Docs](https://zaychikliu.github.io/tinyarch-lab/docs/) · [API 手册](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/reference/api/) · [CLI 手册](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/reference/cli/) · [本地文档说明](docs/README.md) |
| **示例、基准与生态定位** | [`examples/`](examples/README.md)（`01..08` 与 PEP 621 插件模版）· [`benchmarks/`](benchmarks/README.md) · [开源项目对比指南](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/protocol/comparison/) |
| **插件开发指南** | [零修改方法插件](https://zaychikliu.github.io/tinyarch-lab/docs/zh-cn/methods/plugins/) · 脚手架 `tinyarch-lab new-method <slug> --family <fam> --hook <hook> --with-test` |
| **版本历史、归属与社区规范** | [CHANGELOG.md](CHANGELOG.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [SUPPORT.md](SUPPORT.md) · [LICENSE (MIT)](LICENSE) |

## 引用

```bibtex
@software{tinyarchlab2026,
  title   = {TinyArch Lab: Independent Clean-Room PyTorch Workbench for Small-Scale LLM Architecture Composition and Iso-FLOP Ablations},
  author  = {{TinyArch Lab contributors}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ZaychikLiu/tinyarch-lab}
}
```
