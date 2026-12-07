---
title: 线性注意力与状态空间
description: 线性注意力与状态空间的参考机制、接口设计与证据边界。
---

这些方法用递归状态保存上下文。`tinyarch_lab/models/mixers/linear.py` 提供显式参考递推。选择论文名称不会加载论文检查点、训练配方或优化内核。[比较线性系列](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=linear_families_isoflop)。

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/mixer_taxonomy-light.svg" alt="序列混合器显存与计算机制总览（浅色主题）" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/mixer_taxonomy-dark.svg" alt="序列混合器显存与计算机制总览（深色主题）" />

## Delta 更新与遗忘

采用键乘值方向的状态 `S ∈ R^(d_k × d_v)`，`k、q、v` 为列向量，读取结果为 `y = Sᵀq`。下列公式采用相同方向。

$$
\begin{aligned}
\text{DeltaNet:}\quad & S_t = S_{t-1} + \beta_t k_t \bigl(v_t - S_{t-1}^\top k_t\bigr)^\top \\
\text{GDN:}\quad & \bar{S}_t = \alpha_t S_{t-1}, \qquad S_t = \bar{S}_t + \beta_t k_t \bigl(v_t - \bar{S}_t^\top k_t\bigr)^\top \\
\text{KDA:}\quad & \bar{S}_t = \operatorname{diag}(\alpha_t) S_{t-1}
\end{aligned}
$$

DeltaNet 修正当前键上的预测。GDN 加入标量遗忘，KDA 使用逐通道遗忘。实现先累计负的 log-decay，再取指数。当前 KDA 限制衰减下界，并要求 `chunk_size <= 32`。这些限制属于当前参考实现，不能推广到所有论文实现。[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 给出遗忘与 delta 更新的组合动机。可查看 [GDN](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=gdn) 和 [KDA](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=kda)。

## GDN2 与谱稳定条件

当前 `gdn2` 使用独立写入方向 `j = k + δ`，其中 `||δ||₂ <= 1`，擦除矩阵为 `I − βjkᵀ`。单个矩阵的特征值条件不能保证多个非正规矩阵乘积的范数有界。`stable_gdn2` 对 `k、j` 归一化，采用对称擦除，并根据衰减量限制写入。

$$
\begin{aligned}
E_t &= I - \beta_t k_t k_t^\top, \qquad \|k_t\|_2 = 1, \quad 0 \le \beta_t \le 2 \\
\|E_t\|_2 &= \max(1, |1 - \beta_t|) \le 1 \\
S_t &= E_t \alpha_t S_{t-1} + \sqrt{1 - \alpha_t^2}\, j_t u_t^\top \\
u_t &= \frac{\beta_t}{\beta_{\max}}\, v_t
\end{aligned}
$$

当初始状态为零、标量 `0 <= α_t <= 1`、`j` 为单位向量且 `||u_t||₂ <= M` 时，由范数递推及 Cauchy–Schwarz 不等式可得 `||S_T||_F <= M sqrt(T)`。该结论只约束满足条件的状态增长，不约束 logits、梯度或训练损失。实现把 beta 上限设为 1.95。[Stable GDN2](https://arxiv.org/abs/2611.34051) 分析了非对称擦除引起的不稳定性，可查看[对应预设](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=stable_gdn2)。

## 状态空间与结构化转移

| 本地 mixer | 参考操作 | 实现范围 |
|---|---|---|
| `mamba2` | 标量衰减与离散化缩放的外积写入 | SSD 风格递推，未复现完整预训练架构 |
| `mamba3` | 实数对表示复旋转，指数衰减，当前与前一步的梯形写入 | SISO 参数化，未覆盖论文全部变体 |
| `rwkv7` | 对角衰减与秩一替换修正 | 使用本地投影的可移植递推 |
| `path` | 学习 Householder 风格仿射转移，再做外积写入 | 机制名称，不承诺检查点兼容 |
| `cyfa` | 用实数 Fourier 操作对相对年龄槽做分数循环传输 | 显式槽状态，未提供融合传输内核 |

公开来源包括 [Mamba-2 的状态空间对偶](https://arxiv.org/abs/2405.21060)、[Mamba-3](https://arxiv.org/abs/2603.15569)、[RWKV-7 的广义 delta 规则](https://arxiv.org/abs/2503.14456) 和 [CyFA 相对时间记忆](https://arxiv.org/abs/2609.36259)。[PaTH](https://arxiv.org/abs/2505.16381) 用依赖输入的累积 Householder 变换编码位置。本地 `path` 提取仿射递推与加性写入机制，未复现论文的完整注意力架构。


本地 Mamba-2 使用 `dt = softplus(raw)` 和 `α = exp(−exp(A_log) dt)` 离散化，并把写入 value 乘以 `dt`。读取状态后加入逐头学习的直接项 `D × v_raw`，再乘独立投影得到的 `silu(z)`。归一化前输出为 `(Sᵀq + D v_raw) ⊙ silu(z)`，省略 D、z 或 dt 都会改变当前参考机制。

## 快速权重与测试时学习

TTT 把学习器权重作为递归状态，`W_t = W_(t−1) − η∇_W ℓ(W_(t−1); k_t,v_t)`。当前 `ttt_linear` 是平方误差 delta 更新。`ttt_mlp` 用同一组更新前权重计算两层梯度，更新后读取当前 query。[TTT 论文](https://arxiv.org/abs/2407.04620) 给出以学习过程表示状态的框架。

本地 Titans 另存动量矩阵，`m_t = μm_(t−1) + ηk_t(v_t − S_(t−1)ᵀk_t)ᵀ`，随后对状态做衰减并加上 `m_t`。它未实现 [Titans](https://arxiv.org/abs/2501.00663) 的全部记忆与注意力组合。LaCT 先读取再更新，累积负点积梯度，只在完整 chunk 结束时正交化梯度并更新 MLP 权重。局部注意力需通过混合层调度添加。参见 [Test-Time Training Done Right](https://arxiv.org/abs/2505.23884)。

## FP32 递推、分块与实验

`forward_recurrent` 与 `forward_chunkwise` 提供一致的 mixer 接口。状态、累计 log-decay、内层更新和三角求解使用 FP32。仿射分块计算重新组织因果依赖，非仿射记忆可能仍在 chunk 内逐 token 更新。Titans 保留完整动量递推。因此 chunk 模式本身不能作为并行执行或加速的证据。

分别验证输出与梯度一致性，FP32 输出要求 `max_abs_diff < 1e-4`，并覆盖不完整末块、长序列和强衰减。单个矩阵状态约占 `B H d_k d_v s` 字节，动量和槽式状态还要增加对应存储。T0 合成诊断用于检查实现行为，不能证明长上下文语言质量或 T3 吞吐。


WY/UT 分块表示求解残差写入，避免显式连乘稠密状态转移矩阵。标量累计衰减为 `a_i = product_(t=1..i) α_t`，仅在 `i >= j` 时定义 `w_ij = a_i/a_j`，实现中用 log 差计算。

$$
\begin{aligned}
L_{ij} &= \beta_i w_{ij} k_i^\top j_j \qquad (j < i;\; 0\text{ 其余位置}) \\
b_i &= \beta_i \bigl(v_i - (a_i S_{\text{in}})^\top k_i\bigr) \\
(I + L)\, r &= b \\
S_i &= a_i S_{\text{in}} + \sum_{j \le i} w_{ij} j_j r_j^\top
\end{aligned}
$$

KDA 的 `w_ij` 是参与键收缩的通道向量。Stable GDN2 将独立写入放进驱动项，只对对称擦除求解同一个单位下三角系统。FP32 三角求解或可微前向代入保留因果依赖，不需要数值矩阵求逆。

## Stable GDN2 的收缩控制

`stable_gdn2_dclamp` 与 `stable_gdn2_jproj` 保留不对称的擦除和写入向量。设单位擦除 key 为 `k`、写入向量为 `u = βj`、衰减为 `λ`，递归转移为 `λ(I−u kᵀ)`。`d_clamp` 降低衰减以限制转移的谱范数；`j_proj` 调整写入向量，并在可行时保留平行于 key 的擦除分量。如果该分量在当前衰减下不可行，本地实现也会裁剪它。这些路径与原有 symmetric 模式不同。应检查转移范数、状态增长、梯度和因果前缀一致性，短程训练损失有限不足以证明长程稳定。
