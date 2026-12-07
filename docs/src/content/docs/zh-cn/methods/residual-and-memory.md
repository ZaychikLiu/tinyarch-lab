---
title: 残差路径、归一化与记忆
description: 残差路径、归一化与记忆的参考机制、接口设计与证据边界。
---

深度路由、数值变换和外部记忆属于不同配置轴，组合后会同时改变参数与激活存储。实现位于 `tinyarch_lab/models/macro/residual.py`、`macro/memory.py`、`norms.py` 和 `lm.py`。[比较残差路径](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=residual_highways)。

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/residual_and_optim-light.svg" alt="深度残差通道与 Muon 正交化（浅色主题）" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/residual_and_optim-dark.svg" alt="深度残差通道与 Muon 正交化（深色主题）" />

## 并行残差流

用矩阵 `X` 的行保存 `n` 条流。超连接先读取加权混合，再通过残差矩阵和写入向量更新。

$$
\begin{aligned}
z &= p^\top X \\
X_{\text{next}} &= R X + q f(z)^\top \\
\text{mHC 目标:}\quad & R_{ij} \ge 0, \quad R \mathbf{1} = \mathbf{1}, \quad R^\top \mathbf{1} = \mathbf{1}
\end{aligned}
$$

[Hyper-Connections](https://arxiv.org/abs/2409.19606) 研究可学习的深度和宽度连接。本地 `hc` 允许无约束映射。`mhc` 使用有限次 Sinkhorn 迭代，需数值检查行列和误差，不能假设严格双随机。`mhc_lite` 混合循环置换矩阵，属于严格双随机矩阵的受限子集。`xhc` 保留恒等残差传输，只向 top-k 流写入。这些变体未保证与所有同名论文完全等价。查看 [mHC](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=mhc)。

## 深度注意力与可学习残差更新

注意力残差对深度来源的键归一化，并沿来源维做 softmax，不沿 token 位置做 softmax。完整与分组块变体的区别在于来源如何收集。是否保留 embedding、初始化方式、是否区分子层，都会改变计算。

$$
\begin{aligned}
a_i &= \operatorname{softmax}_i\bigl(q^\top \operatorname{RMS}(h_i)\bigr), \qquad h = \sum_i a_i h_i \\
\text{DenseFormer:}\quad h &= h_{\text{latest}} + \sum_i w_i h_i \\
\text{LAuReL:}\quad h_{\text{next}} &= \alpha \odot h + W_{\text{up}} W_{\text{down}} h + f(h) \\
\text{DDL:}\quad h_{\text{next}} &= h - \beta k \bigl(k^\top h - k^\top f(h)\bigr), \qquad \|k\|_2 = 1
\end{aligned}
$$

[DenseFormer](https://arxiv.org/abs/2402.02622) 提出深度加权平均。本地聚合器通过累积子层更新重建隐状态，初始化时选择最新状态。[LAuReL](https://arxiv.org/abs/2411.07501) 提出学习低秩残差增强，公式描述当前仓库的参数化。DDL 使用 `(0,2)` 范围的 beta，可表示投影和反射行为。本页未核实其准确论文归属。


`AttnRes`（`attnres`）读取完整深度来源，`Block AttnRes`（`block_attnres`）先分组再聚合。本地 `MSAR`（`msar`）先对每个深度来源做多个尺度的因果时间深度卷积，通过 softmax 门控混合尺度，再对得到的深度来源做注意力。因此它同时改变时间预处理与深度聚合，不能套用普通 AttnRes 的计算成本。

## 结构裁剪与因果滤波

[Model Carving](https://arxiv.org/abs/2611.27962) 在训练中学习子层标量门控。本地 `carving_gates` 和[裁剪预设](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=model_carving) 加入稀疏惩罚。门值很小不能证明计算已跳过，门控参考执行与真正压缩后的模型需要分开统计。

`canon_abcd` 在四处配置位置插入因果短卷积，改变子层周围的 token 混合，不能直接当作深度注意力。[块注意力与 Canon](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=attnres_canon_abcd) 同时改变多个设置。本页未核实 Canon 的论文身份，该选项的结论应依据本地实现与消融对照。


当前 `LMBlock` 中，Canon A 位于 mixer 分支归一化之前，B 位于 mixer 输出之后、残差处理之前，C 位于 FFN 分支归一化之前，D 位于 FFN 输出之后、残差处理之前。代码在滤波前保存分支输入。四者都是因果短卷积，修改未来 token 不应改变先前输出。

## DyT 与 Derf

这些逐元素变换不计算运行时均值和方差，但仍含学习参数。

$$
\begin{aligned}
\operatorname{DyT}(x) &= \gamma \odot \tanh(\alpha x) + \beta \\
\operatorname{Derf}(x) &= \gamma \odot \operatorname{erf}(\alpha x + \text{shift}) + \beta
\end{aligned}
$$

[DyT](https://arxiv.org/abs/2503.10622) 和 [Derf](https://arxiv.org/abs/2512.10938) 提供原始研究依据。`norm='dyt'` 与 `norm='derf'` 选择对应本地模块。Derf 在 FP32 中计算后转换回输入精度。比较时检查梯度饱和与激活尺度，不能只检查结果是否有限。归一化变换与残差路由应作为独立干预。

## 检索记忆与层次处理

本地 `EngramMemory` 将因果 n-gram 哈希到可学习表，再用依赖隐状态的门控组合读取向量。哈希碰撞是预期行为，表容量同时影响存储和碰撞率。[Engram + GQA](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=engram_gqa) 在记忆旁保留注意力。本页未核实 Engram 的准确原始文献。

[乘积键记忆](https://arxiv.org/abs/1907.05242) 拆分 query，对笛卡尔积键对打分。本地 `ProductKeyMemory` 显式形成所有键对分数再取 top-k，适合验证正确性，但未证明已实现论文中的高效搜索。

$$
\begin{aligned}
\operatorname{score}(i,j) &= \frac{q_1^\top k_i + q_2^\top k_j}{\sqrt{d_{\text{key}}}} \\
m &= \sum_{(i,j) \in \text{TopK}} \operatorname{softmax}(\text{score})_{i,j}\, V_{i,j}
\end{aligned}
$$

本地 HNet 风格处理依次执行快速前段、门控摘要、按步长处理的中间网络和末段。`hnet_chunk_stride` 控制参考调度，固定步长摘要未复现完整的可学习无 tokenizer 层次架构。原始研究见 [H-Net](https://arxiv.org/abs/2507.07955)。记忆表权重标记为 `memory_no_wd`，优化器不对其施加权重衰减。


本地 H-Net 的因果分块旁路在每个 token 保留快速流。EMA 摘要满足 `s_t = (1−p_t)s_(t−1) + p_t h_t`，按 `0, stride, ...` 采样，token `t` 只读取 `floor(t/stride)` 对应摘要。末段之前用 `h_fused = h_fast + p_t(h_slow − h_fast)` 重建。保持左侧已完成摘要可防止读取块末尾的未来信息，快速流则保留块内细节。

## 实验与解释

可比较[残差与循环 MoE](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=residual_highways_x_looped_moe)和[记忆混合](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=cross_axis_hybrid_and_memory_loop_moe)。检查流形状、因果前缀、门控梯度、表索引和 FP32 等价路径误差低于 `1e-4`。报告额外深度来源激活、记忆表参数和检索计算。T0 合成结果不能证明广泛的推理或语言质量提升。

## MUDD 与 speedrun 组合

本地 `residual='mudd'` 从最新状态的 RMS 归一化结果预测带符号的深度源权重，将加权和加回最新状态。预测器零初始化，对应恒等路径。[PR #259](https://github.com/KellerJordan/modded-nanogpt/pull/259) 在 speedrun 最后两层引入 MUDDFormer 连接；[PR #315](https://github.com/KellerJordan/modded-nanogpt/pull/315) 加入 MUDD 生成的门控和轻量 DC。本地深度混合器未复现其中全部注意力门控路径。

[modded-nanogpt 仓库](https://github.com/KellerJordan/modded-nanogpt)记录了包括 @YouJiacheng 在内的注意力和位置机制贡献。本地 `half_truncated_rope` 旋转一半坐标对，其余频率为零。Partial Key Offset（`key_offset=True`）将 key 的后半维度向后移一个因果 token。Paired-Head Attention（`paired_heads=True`）让相邻两个头共同访问允许 token 的两个头，要求头数为偶数。

`nanogpt_speedrun` 组合 MUDD、Half-Truncated RoPE、ReLU²、Q/K/V 归一化、Smear、Backout、XSA、ISRU 与 value embedding。`value_embed_pattern='ends'` 在深度至少为六时应用于前三层和后三层，更浅时只用于首尾两层。Partial Key Offset 与 Paired-Head Attention 是独立开关，该组合未启用它们。这些可移植组合不能证明 speedrun 计时或预训练质量。
