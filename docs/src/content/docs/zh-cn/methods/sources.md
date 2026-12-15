---
title: 方法来源与参考适配说明
description: 各架构系列原始公开论文出处及纯净 PyTorch 参考实现范围说明。
---

TinyArch Lab 下所有内置预设与 `tinyarch_lab/methods/` 插件均为依据公开学术论文（通过 arXiv 编号索引）从零编写的纯净 PyTorch 参考实现，旨在隔离并验证核心机制，不包含任何第三方闭源权重或外部定制算子代码。

## 方法来源与本地参考范围

| 家族 | 核心公开文献 | 参考实现隔离机制 | 与大尺度工程版本的边界 |
|---|---|---|---|
| `baseline` | MHA (`1706.03762`)、GQA (`2305.13245`)、Chunk Attn (`chunk_attn`) | 标准 `ModularLM` PreNorm RMSNorm + SwiGLU 因果与分块注意力 | 可选 QK-Norm、RoPE、Learnable Sink、Talking-Heads 与 Value Residual |
| `linear` | RetNet (`2307.08621`)、GLA (`2312.06635`)、DeltaNet (`2406.06484`)、GDN (`2412.06464`)、KDA (`2510.26692`)、Stable GDN-2 (`2611.34051`)、Mamba-2 (`2405.21060`)、Mamba-3 (`2603.15569`)、RWKV-7 (`2503.14456`)、Titans (`2501.00663`)、TTT (`2407.04620`)、LaCT (`2505.23884`)、Comba (`2506.02475`)、MesaNet (`2506.05233`)、PaTH (`2505.16381`) | 精确 FP32 递推与分块 WY/UT 并行形式，并通过 `< 1e-4` 一致性检验 | 无 Triton 后端时默认采用参照级张量实现 |
| `sparse` | DSA、NSA (`2502.11089`)、MoBA (`2502.13189`)、SeerAttn (`2410.13276`)、QSA、HySparse2、IndexCache、COBS | 块级/Top-K 稀疏选择掩码与真实因果边计数 | CPU 参照壳下物化因果掩码，真实吞吐需配合专用稀疏算子 |
| `kv_friendly` | MLA (`2405.04434`)、YOCO (`2405.05254`)、GVA、MOVA | 低秩潜态 KV 与解耦 RoPE、跨半区缓存共享 | KV 节省比例与解码带宽账本显式并列报告 |
| `hybrid` | 3:1 / 5:1 / 7:1 混合线性与全局注意力 | 层间交替线性记忆与全局/MLA 注意力 | 支持层间配比与单层负载均衡诊断 |
| `looped` | Ouro (`2510.25741`)、Huginn PRC (`2502.05171`)、DeepLoop (`2605.04680`)、URM (`2512.14693`)、UT-ACT、Circle (`2604.06090`) | 权重共享循环展开（`execution_plan()`）、早退停机、`ConvSwiGLU`、`TBPTL`、轻量逐轮解绑（`loop_untied_attn`） | 显式核验循环导致的 KV 读取倍数差异 |
| `residual` | AttnRes & Block AttnRes (`2603.15031`)、HC (`2409.19606`)、mHC (`2512.24880`)、MSAR、SimpleHC、Model Carving (`2611.27962`)、Canon-A/B/C/D | 多流流形投影残差、深度注意、L1 门控自动剪层与短因果卷积 | 内置训练期 `rank_collapse` 遥测报警 |
| `moe` | Loss-Free Bias (`2408.15664`)、Quantile、Causal MQB、Shared Pool、Latent MoE | Top-k 路由均衡策略、偏置动态调整与负载方差监控 | 支持单机参考与 DDP/FSDP2 扩展 |
| `memory` | Engram (`2601.07372`)、PKM、PLE Stem、Cartridge、MemoryAttn | 解耦参数查找表与 n-gram 哈希记忆 | 对嵌入记忆表自动排除矩阵权重衰减 |
| `others` | DroPE (`2512.12167`)、PoPE、GRAPE、FoX (`2503.02130`)、SWA、DiffAttnV2、XSA (`2603.09078`)、Headwise Gated Attention (`2505.06708`) | 位置编码、温度缩放（`irope`/`ssmax`/`yarn_mscale`）、序列 MTP、`output_z_loss` 与异构全局 KV 绑定 | 支持五轴自由组合（`flagship` / `reference` / `study` / `archive` 分层） |

全部预设的五轴参数与算力账本见[模型图谱全集](../zoo/)。
