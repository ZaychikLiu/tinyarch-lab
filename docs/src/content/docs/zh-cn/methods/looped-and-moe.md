---
title: 循环深度与混合专家
description: 循环深度与混合专家的参考机制、接口设计与证据边界。
---

权重共享减少独立参数，稀疏路由减少算法定义的活跃计算。两者都不能保证实际 FLOPs 或网络流量同比下降。相关实现位于 `tinyarch_lab/models/macro/looped.py`、`macro/moe.py` 及 `tinyarch_lab/models/lm.py`。[查看循环 MoE 设计](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=looped_moe_design_space)。

## 深度递归与退出

$$
\begin{aligned}
h_0 &= \operatorname{Prelude}(\operatorname{embed}(\text{tokens})) \\
h_{r+1} &= \operatorname{Core}(h_r;\, \theta_{\text{shared}}, r) \\
y &= \operatorname{Coda}(h_R) \\
L_{\text{effective}} &= L_{\text{prelude}} + R \, L_{\text{core}} + L_{\text{coda}}
\end{aligned}
$$

`LoopController.execution_plan()` 返回 `(layer, step)` 对。`prc` 和 `fixed_recursive` 只重复中间核心，`yoco_u` 重复 self-decoder，再执行共享 cross-decoder。实际模块数与执行次数应分别统计。[PRC](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=loop_prc) 是一种组合结构。

本地 `ouro` 学习退出权重并支持多出口损失。`huginn` 支持输入注入，以及只对末尾若干轮求导。[Huginn 论文](https://arxiv.org/abs/2502.05171) 提供通过深度递归执行隐空间推理的方法。[URM](https://arxiv.org/abs/2512.14693) 对应 `loop_urm` 中因果 ConvSwiGLU 与截断反向传播的组合。它同时改变 FFN 和梯度范围，不能单独用于判断循环深度效果。[Ouro](https://arxiv.org/abs/2510.25741) 将隐空间迭代与熵正则的学习深度分配组合。本地退出实现用于研究机制，未加载其预训练检查点。

## 路由、共享专家与负载均衡

设 `s_i(x)` 为路由分数，`b_i` 为均衡偏置。无辅助损失路由中，偏置用于选择专家，输出混合权重仍由原始分数计算。

$$
\begin{aligned}
J(x) &= \operatorname{TopK}_i\bigl(s_i(x) + b_i\bigr) \\
f(x) &= \sum_{i \in J} w_i(x) E_i(x) + \sum_j g_j(x) E_{\text{shared},j}(x)
\end{aligned}
$$

共享专家的执行不受路由专家 top-k 选择约束。共享专家池表示跨层绑定权重，共享专家分支则为每个 token 增加计算，两种设置不能互换。比较激活参数时要计入共享分支及其门控。`LatentMoE` 在更窄的投影空间分发 token，也要计入投影成本。

当前路由包括辅助损失、无辅助损失偏置、哈希、分位数均衡、因果 MQB 和零专家 top-p。[DeepSeek-V3 报告](https://arxiv.org/abs/2412.19437) 提供无辅助损失均衡的公开依据。[ReMoE](https://arxiv.org/abs/2412.14711) 采用 ReLU 门控与自适应稀疏正则，活跃集合可变，不能按固定 top-k 描述。


分组受限路由通过 `moe_n_groups` 划分专家，通过 `moe_topk_groups` 限制候选组数。参考实现用组内最高两个原始 logits 之和打分，以稳定规则处理并列，屏蔽未选组后再对 token 取 top-k。组选择与最终归一化混合权重不同，辅助选择偏置不能暗中进入输出权重。

## FOIL 与 LOOM 组合

[FOIL](https://arxiv.org/abs/2609.35751) 研究展平专家池和解除注意力共享。本地 `loop_foil` 使用独立循环模式，分析共享核心之前，应检查实际组装的注意力模块。[LOOM](https://arxiv.org/abs/2610.01153) 研究更深的循环 MoE。本地 `loop_loom_moe` 使用按轮独立的路由器及归一化专家输出。这些实现用于研究机制，未复现预训练模型或论文规模实验。

可以比较 [FOIL](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=loop_foil)、[LOOM](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=loop_loom_moe) 和 [URM](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#atlas?preset=loop_urm)。分别报告输入注入、路由器共享、专家共享、注意力共享、残差缩放和求导轮数。组合预设不能单独识别每个设置的贡献。

## 三重对齐与通信量

比较时记录独立参数、激活参数、有效深度、训练 FLOPs、缓存归属和 token 数。套件记录 `params_effective = sqrt(params_total × params_active)`，并单独输出 `triple_alignment` 报告。通过 FLOPs 容差不能证明这些量同时对齐。校准引起的 FFN 容量变化仍需作为伴随调整保留。

$$
\begin{aligned}
\text{单次专家分发载荷} &\approx N_{\text{tokens}} \times \text{top\_k} \times d_{\text{dispatch}} \times s \\
\text{往返载荷} &\approx 2 \times \text{分发载荷} \\
\text{循环载荷} &\approx R \times \text{往返载荷}
\end{aligned}
$$

上述估计未计入拓扑、局部性、padding、容量溢出和集合通信开销。共享的本地专家不一定经过相同通信路径。复用权重不会消除后续循环中的通信。固定形状参考 MoE 会计算专家输出后加掩码，因此算法 top-k 成本与实际执行成本可能相差很大。


解码权重流量分两种情况。递归核心权重为 `W_core` 字节、重复 `R` 次时，若首次加载后核心持续驻留于可用 L2，单步 HBM 权重读取约为 `W_core`。若工作集超出缓存容量，或其他访问使其被逐出，则接近 `R W_core`。独立首尾层、专家工作集变化、KV 与激活读取还会增加流量。

$$
\begin{aligned}
\text{HBM 权重流量} &\approx W_{\text{endpoints}} + W_{\text{core}} \qquad\text{(核心驻留)} \\
\text{HBM 权重流量} &\approx W_{\text{endpoints}} + R \, W_{\text{core}} \qquad\text{(核心重新加载)} \\
\text{时间下界} &\ge \max\!\left(\frac{\text{FLOPs}}{\text{计算速率}},\; \frac{\text{HBM\_bytes}}{\text{带宽}}\right)
\end{aligned}
$$

这是解析情形，不是实测 L2 驻留率。多请求 batch 与专家路由都会改变工作集，仅凭参数共享不能判断适用哪种情况。

## 证据与检查

可使用[深度对齐](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=loop_depth_triple_aligned)和[均衡](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=moe_balancing)套件。检查路由梯度、负载分布、损失有限性、共享参数对象，以及退出 token 的状态是否保持不变。稠密参考执行可以保留已退出状态，却未必跳过实际计算。T0 曲线用于机制诊断，通信公式是解析估计，开放 T3 单元仍属于计划中的规模实验。

## K3 组合与不重归一化门控

本地 `k3` 组合依据 [K3 架构讨论](https://spaces.ac.cn/archives/11848)，包含 KDA 与周期性 MLA、NoPE、LatentMoE、SiTU-GLU、瓶颈 RMSNorm、分位数均衡 QB 和块注意力残差。SiTU-GLU 限制两个中间分支，默认 `β1=4`、`β2=25`；瓶颈归一化位于投影回模型宽度之前。设计消融时应分别记录这些组件。紧凑预设不复现 K3 的规模、全局直方图 QB 实现、数据或检查点。

`moe_no_renorm` 设置 `moe_renorm=False`，从全专家 softmax 概率中选 top-k，保留选中概率而不除以其总和。选中概率质量可以小于一，因此输出幅度会随路由置信度变化。通常的重归一化路径则让选中权重之和为一。这些行为对应本地 `macro/moe.py` 的实现。应固定其余模型设置，比较门控质量之和、专家负载、路由梯度和残差 RMS。
