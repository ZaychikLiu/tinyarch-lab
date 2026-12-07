---
title: 稀疏注意力与 KV 缓存
description: 稀疏注意力与 KV 缓存的参考机制、接口设计与证据边界。
---

缓存压缩、token 选择和跨层共享处理不同的成本。可在[稀疏与 KV 消融](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=sparse_and_kv_families)中比较。实现位于 `tinyarch_lab/models/` 下的 `mixers/attention.py`、`mixers/sparse.py` 和 `mixers/hybrid.py`。

## 缓存表示

设 batch 为 `B`、序列长度为 `T`、缓存头数为 `Hkv`、头宽为 `D`、层数为 `L`、每元素字节数为 `s`，普通 KV 存储为 `2 B T Hkv D L s`。GQA 减少 `Hkv`，query 头数不变。[MLA](https://arxiv.org/abs/2405.04434) 保存压缩隐表示，[TPA](https://arxiv.org/abs/2501.06425) 将依赖当前 token 的头与通道表示分解为因子。

$$
\begin{aligned}
\text{MLA:}\quad & c_t = W_{\text{down}} x_t, \quad k_t = W_{\text{up},k} c_t, \quad v_t = W_{\text{up},v} c_t \\
\text{TPA:}\quad & K_t = \sum_{r=1}^{R_k} a_{t,r} b_{t,r}^\top, \qquad
\text{每 token 因子存储} \approx R_k(H_{\text{kv}} + D) + R_v(H_{\text{kv}} + D)
\end{aligned}
$$

公式未计入可能独立缓存的位置分量。应根据实际张量与秩计算压缩比例。本地 `MLAMixer` 和 `TPAMixer` 便于检查分解过程，参考注意力中展开完整键值不能证明部署时已使用压缩缓存。查看 [MLA](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=mla)。


吸收式 MLA 解码将内容键的上投影移入 query，并在注意力聚合后展开 value。

$$
\begin{aligned}
q'_h &= W_{\text{up},k,h}^\top q_h \\
\operatorname{score}_{t,j,h} &= \frac{{q'_h}^\top c_j + q_{R,t,h}^\top k_{R,j}}{\sqrt{d_{\text{content}} + d_R}} \\
o_h &= W_{\text{up},v,h} \sum_j p_{t,j,h} c_j \\
\text{每层缓存字节数} &= B \, T \, (\text{kv\_lora\_rank} + d_R)\, s
\end{aligned}
$$

RoPE 键分量独立缓存并跨头共享。本地吸收路径要求启用 `mla_absorb_decode`、query 长度为一、关闭逐头 QK 归一化，且没有不兼容的 value 增强或嵌入。其他组合使用显式投影，应以相同缓存张量比较吸收与展开路径。

## 跨层共享与混合头

[YOCO](https://arxiv.org/abs/2405.05254) 将 self-decoding 与 cross-decoding 分开，后半部分可复用上下文。当前 `yoco` 和 `yoco_pp` 都选择 `YOCOCrossAttentionMixer`。`yoco_pp` 是本地变体名称，本页未确认同名论文。跨层共享要求形状兼容，并明确哪一层生成缓存。跨解码步复用过期隐状态投影则是另一种近似。

[Hymba](https://arxiv.org/abs/2411.13676) 组合注意力与状态空间头。本地 `HymbaMixer` 添加因果 meta token，并行执行 GQA 和 Mamba-2 分支，通过逐头 sigmoid 门控融合后投影。该实现验证融合语义，生产环境的跨层共享和内核效率仍需单独测量。可比较 [YOCO](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=yoco) 与 [KDA/MLA 混合](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=hybrid_kda_mla_3_1)。


[Universal YOCO / YOCO-U](https://arxiv.org/abs/2604.01220) 只在 self-decoder 中递归，保留共享的全局 KV 缓存。本地 `loop_yoco_u_moe` 将 `loop_mode='yoco_u'` 与 MoE 组合。`yoco_pp`（YOCO++）是另一个本地跨层上下文变体，不能把 YOCO-U 文献改标成 YOCO++ 论文。缓存归属必须按实际生成层调度确定，并检查递归边界。

## 稀疏上下文选择

对于因果选集 `J_t ⊆ {0,…,t}`，数学上的注意力只读取选中上下文。

$$
\begin{aligned}
p_{tj} &= \frac{\exp(q_t^\top k_j / \sqrt{D})}{\sum_{i \in J_t} \exp(q_t^\top k_i / \sqrt{D})} \\
y_t &= \sum_{j \in J_t} p_{tj} v_j
\end{aligned}
$$

| Mixer | 选择机制 | 仍需计入的成本 |
|---|---|---|
| `nsa` | 压缩、选择与局部窗口分支 | 压缩、分支门控、选择与保留的 KV |
| `moba` | 基于内容的块路由 | 块摘要、路由和活跃块读取 |
| `dsa` | 轻量可学习索引器 | 索引器投影、打分与选中注意力 |
| `seer` | 带学习门控的本地参考选择器 | 选择器计算与完整参考分数缓冲 |

[NSA](https://arxiv.org/abs/2502.11089) 和 [MoBA](https://arxiv.org/abs/2502.13189) 支持上述论文机制。本页未独立核实 DSA 和 Seer 的准确书目信息，对应行仅描述仓库实现。对稠密分数矩阵加掩码可以验证选择逻辑，却仍可能执行二次复杂度计算。应同时保留算法成本与参考实现实际执行成本。减少读取 token 数也不自动减少持久 KV 存储。

## 状态与缓存的交叉点

假设一个递归层保存 `H d_k d_v` 个标量，注意力层每个 token 增加 `2 Hkv D` 个标量。在精度相同时，单层存储交叉点约为

$$
\begin{aligned}
T_{\text{cross}} &= \frac{H \, d_k \, d_v}{2 \, H_{\text{kv}} \, D} \\
B_{\text{recurrent}} &= B \, H \, d_k \, d_v \, s \\
B_{\text{attention}} &= 2 \, B \, T \, H_{\text{kv}} \, D \, s
\end{aligned}
$$

这里未计入投影、临时激活、分配器开销和额外动量或槽状态。隐空间注意力改变分母，跨层共享改变独立缓存份数，混合模型必须对所有分支求和。字节交叉点预测容量，不预测延迟。带宽、索引器成本和内核启动开销都可能改变运行时间排序。

## 验证与适用范围

检查因果前缀不变性、选集、全选情况下与稠密注意力的等价性，以及缓存字节数。测试 chunk 边界与缓存生成和消费层的对应关系。`max_abs_diff < 1e-4` 的 FP32 要求适用于数学等价路径，不适用于有意删减上下文的近似。T0 合成实验与解析缓存模型不能证明生产吞吐或复现论文指标。
