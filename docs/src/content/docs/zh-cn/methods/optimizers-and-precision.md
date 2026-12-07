---
title: 优化器、精度与训练目标
description: 优化器、精度与训练目标的参考机制、接口设计与证据边界。
---

优化器、精度和训练目标独立于架构。比较机制时应同时记录三者。公开接口位于 `tinyarch_lab/optim/optimizers.py`、`optim/precision.py`、`rl/algorithms.py` 和 `dlm/diffusion.py`。[比较优化器](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?suite=optimizer_comparison)。

## 优化器目录（41 核心 + 21 前沿）

`build_optimizer(model, name, lr, weight_decay, group_mode)` 分发全部 62 种注册优化器（下表列出 41 个核心 `SUPPORTED_OPTIMIZERS`，另有 `21` 个位于 `FRONTIER_OPTIMIZER_NAMES` 的前沿优化器，如 `dion3`、`auon`、`magma`、`kl_soap`、`feature_newton_muon_cov`、`spectral_switch_muonr`）。这些名称指当前实现与混合组合，不表示已复现各论文的完整训练配方。

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/residual_and_optim-light.svg" alt="残差路由与 Muon 正交化角色分组示意图（浅色主题）" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/residual_and_optim-dark.svg" alt="残差路由与 Muon 正交化角色分组示意图（深色主题）" />

| 系列 | 注册名称 |
|---|---|
| 自适应与符号更新 | `adamw`, `cautious_adamw`, `ademamix`, `lion`, `schedule_free`, `adam_atan2` |
| 极分解与矩阵更新 | `muon_hybrid`, `normuon_hybrid`, `cautious_muon`, `muon_clip`, `muonc`, `muonc_hybrid`, `contra_soft_muon`, `stiefel_muon`, `muont`, `adamt`, `muon_soda`, `transport_muon`, `muonr_hybrid`, `polar_adamw`, `polar_express_hybrid`, `newton_muon`, `anvil_hybrid`, `streaming_muon` |
| 预条件、Kronecker 与低秩 | `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `sso_hybrid`, `galore_hybrid`, `psgd_kron`, `kl_psgd`, `feature_newton_muon`, `shampoo_hybrid` |
| 约束与谱更新 | `hyperball_hybrid`, `scion_hybrid`, `echelon_hybrid`, `conic_lifting`, `spectral_sphere_muon`, `row_spectral_muon`, `muonh`, `pion` |

$$
\begin{aligned}
\text{Adam 方向:}\quad & \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} \\
\text{极分解方向:}\quad & U V^\top \quad (\text{动量 } M = U \Sigma V^\top) \\
\text{低秩方向:}\quad & \text{投影梯度} \to \text{更新低维状态} \to \text{恢复原空间}
\end{aligned}
$$

Muon 使用迭代矩阵映射，其他参考算法可能使用 SVD 或特征分解，计算与状态成本各不相同。小型 CPU 实验不能证明加速器效率。本页未逐一核实所有优化器与原始论文的等价性，源码 docstring 标明近似范围，包括与论文切空间求解不同的回缩更新。


CautiousMuon 将[谨慎优化器规则](https://arxiv.org/abs/2411.16085) 用于已计算的矩阵更新 `u`，保留 `u ⊙ g > 0` 的位置，再按掩码均值归一化，并处理全零情况。这是本地与 Muon 的组合，原论文标题并非 CautiousMuon。

$$
\begin{aligned}
\text{mask} &= \mathbf{1}[u \odot g > 0], \qquad u_{\text{cautious}} = \frac{u \odot \text{mask}}{\max(\operatorname{mean}(\text{mask}),\, 1/N)} \\
\text{AdEMAMix:}\quad u &= \frac{m_{\text{fast}} / (1 - \beta_1^t) + \alpha_t m_{\text{slow}}}{\sqrt{v / (1 - \beta_2^t)} + \varepsilon}, \qquad \alpha_t = \alpha \min\!\left(1,\, \frac{t}{\max(1, T_\alpha)}\right)
\end{aligned}
$$

[AdEMAMix](https://arxiv.org/abs/2409.03137) 混合快慢梯度 EMA，本地慢动量不做偏差修正。

本地 `MuonClip` 先执行混合优化器，再在实测或保守估计的注意力 logits 超阈值时缩放 Q/K 投影。投影范数乘积提供 Cauchy–Schwarz 上界，变换后的 Q/K 需要实测峰值。给定 [2605.26459](https://arxiv.org/abs/2605.26459) 对应 MuCon，操作为奇异值裁剪 `U diag(min(σ_i,τ)) Vᵀ`。不能把它的谱裁剪归到本地 QK 裁剪接口。

## 矩阵分组之前的角色保护

构建器将 `embedding`、`lm_head`、`router`、`norm_1d`、`gate_1d` 和 `memory_no_wd` 分配到受保护的 AdamW 组。不做衰减的角色优先，绑定参数按对象身份去重。未分类参数保留在 AdamW。二维形状本身不足以判定一个参数可用矩阵优化器。

只有符合条件的 `matrix_muon` 权重进入按头或联合分组。分组包装器同步实际权重与序列化分组状态。将损失差异归因于更新规则之前，检查参数全覆盖、分组互斥、绑定权重身份和状态保存恢复。优化器比较固定架构与 token 数，更新 FLOPs 应单独披露。


`ModularLM.parameter_groups_by_role()` 优先检查显式 `_tinyarch_role`，再检查名称与形状。Inkling 的相对位置 `nn.Embedding` 属于受保护的 `embedding`，普通 query 投影仍可进入矩阵组。二维 `log_linear.scale_logits` 显式标记为 `gate_1d`，只按形状分类会误判。衰减、beta、索引、退出投影与输出门控符合受保护路由规则，其余标量或向量门控归入 `gate_1d`。

## 精度作为数值实验

`optim/precision.py` 使用 FP32 算术模拟量化和反量化。E4M3 表示有限 FP8 值，E2M1 表示 FP4 级别，four-over-six 使用 block-32 计算并可先模拟 E3M2 主权重舍入。这些函数不属于硬件低精度内核。

$$
\begin{aligned}
z &= \frac{x}{\text{scale}}, \qquad Q(x) = \text{scale} \times \bigl(\lfloor z \rfloor + \operatorname{Bernoulli}(z - \lfloor z \rfloor)\bigr) \\
\mathbb{E}[Q(x)] &= x \qquad (\text{scale}>0\text{，尚未截断时}) \\
\operatorname{RHT}(x) &= H D x, \qquad \operatorname{RHT}^{-1}(y) = D H y
\end{aligned}
$$

随机 Hadamard 变换使用确定性符号，并填充到二次幂宽度。逆变换前应保留填充维度，提前裁剪会破坏正交性。`apply_2_4_sparsity` 每四个元素保留幅度最大的两个，并拒绝不完整分组。它验证结构化掩码，不证明硬件加速。量化误差、截断、梯度行为和端到端损失应与存储估计分开比较。


| 模拟选项 | 缩放与失真来源 |
|---|---|
| `fp8_tensor` / `fp8_block` | E4M3，整张量或 128 元素缩放，大离群值降低小值分辨率 |
| MXFP8 (`mxfp8`) | E4M3，32 元素分块，二次幂 scale，额外产生 scale 舍入误差 |
| MXFP4 + RHT (`mxfp4_rht`) | E2M1，RHT 后按 32 元素分块，二次幂 scale，逆变换分散量化误差 |
| NVFP4 (`nvfp4`) | E2M1，16 元素分块，E4M3 块 scale 配合张量 scale，值与 scale 都量化 |

`measure_precision_distortion` 量化符合条件的 Linear 输入和权重，不修改模型参数，并报告 logits 一致性指标。归一化、路由器、输出头和递归门控保留 FP32。应比较 `||logits_q−logits_fp32||`、最大误差与分布偏差，名义位数不足以决定不同激活分布下的失真排序。

## 十二种 RLVR 目标参考

`rl/algorithms.py` 提供 GRPO、DAPO、REINFORCE++、RLOO、MaxRL pass-at-k、GSPO、Dr. GRPO、GMPO、CISPO、SAPO、REINFORCE-zero 和 VIMCO 目标函数。通常 log probability 形状为 `(..., G, T)`，奖励为 `(..., G)`，掩码与 log probability 同形。VIMCO 接收 log weight 和样本 log probability，不能与所有结果奖励函数直接互换。

$$
\begin{aligned}
A_i &= \frac{r_i - \operatorname{mean}(r)}{\max(\operatorname{std}(r),\, \varepsilon)}, \qquad \rho_{it} = \exp(\log \pi_{\text{current}} - \log \pi_{\text{rollout}}) \\
L_{\text{clip}} &= -\operatorname{mean}_{\text{mask}} \min\!\bigl(\rho A,\, \operatorname{clip}(\rho, 1 - \varepsilon_{\text{low}}, 1 + \varepsilon_{\text{high}}) A\bigr)
\end{aligned}
$$

公式描述带裁剪的组相对核心，不代表全部十二种损失。GRPO 对响应等权平均，DAPO 使用全局有效 token 平均和非对称裁剪。旧策略、参考策略量及 advantage 均停止梯度。应测试不等长响应、全掩码组、零奖励方差和极端 log ratio。这些是可移植目标函数，不能证明分布式 rollout 系统或大规模推理提升。本页未核实十二种变体的全部书目对应关系。


本地 Dr. GRPO 不除以奖励标准差，并为每个响应使用相同的固定长度容量 `T_max`。省略可选 KL 和校正项时，损失为

$$
\begin{aligned}
A_i &= r_i - \operatorname{mean}_j(r_j) \\
L_{\text{Dr}} &= -\frac{1}{G \, T_{\max}} \sum_{i,t} \text{mask}_{it} \min\!\bigl(\rho_{it} A_i,\, \operatorname{clip}(\rho_{it}, 1 - \varepsilon, 1 + \varepsilon) A_i\bigr)
\end{aligned}
$$

[2607.00152](https://arxiv.org/abs/2607.00152) 是后续比较 GRPO、Dr. GRPO 与 DAPO 的分析，并非最初提出 Dr. GRPO 的论文。本地 [GMPO](https://arxiv.org/abs/2507.20673) 在几何聚合之前对 token log ratio 做悲观裁剪。

$$
\begin{aligned}
l_{it} &= \log \pi_{\text{current}} - \log \pi_{\text{old}}, \qquad c_{it} = \operatorname{clip}(l_{it}, -\varepsilon, +\varepsilon) \\
p_{it} &= \begin{cases} \min(l_{it}, c_{it}) & A_i \ge 0 \\ \max(l_{it}, c_{it}) & A_i < 0 \end{cases}, \qquad r_i = \exp\!\left(\frac{\sum_t \text{mask}_{it}\, p_{it}}{\max(1, T_i)}\right) \\
L_{\text{GMPO}} &= -\operatorname{mean}_{\text{valid}}(A_i r_i)
\end{aligned}
$$

比率边界为 `[exp(−ε), exp(ε)]`，与 GSPO 先计算响应几何均值再裁剪的顺序不同。

## 扩散与双缓存语义

`MaskedDiffusionLM` 扰动 token 并预测掩码内容，`BlockDiffusionLM` 使用块因果结构。双向去噪与自回归 next-token 训练的条件信息和似然统计不同。多轮合成训练不能用于推断预训练规模规律。

[Fast-dLLM](https://arxiv.org/abs/2505.22618) 提供选择性缓存复用的研究依据。本地 `FastDLLMDualCache` 工作在投影后的 QKV 注意力接口。先用完整 `[B,Hkv,T,D]` 张量调用 `refresh(k, v)`，再用 `cached_step(q, active_k, active_v, start=...)` 更新连续活跃区域。位置和旋转相位必须预先施加，每个注意力层单独持有缓存，模型或形状改变后需要刷新。

`mode='prefix'` 读取前缀与活跃区域，`mode='dual'` 还读取缓存后缀。双向隐状态改变后复用区域外 KV 属于近似。与同一份缓存张量相等，不代表与重新计算的完整 KV 相等。`parity_check` 测量后一种偏差，可能失败。`analytical_step_cost` 报告操作数，不代表实测加速。

## 报告要求

记录架构、优化器角色映射、学习率、衰减、精度模拟、目标归约方式、token 数与随机种子。等价 FP32 路径要求 `max_abs_diff < 1e-4`，近似路径需要单独报告误差与质量。明确区分 T0 合成诊断、分片预训练、解析系统估计和计划中的 T3 规模结果。

可用 `NMSE = sum((Q(x)−x)^2) / max(sum(x^2), ε)` 衡量归一化失真，并单独统计有限格式边界上的饱和。MX 格式共享二次幂块 scale，本地 NVFP4 则用 E4M3 与张量 scale 表示块 scale。这些模拟用于分析数值误差，不测量加速器打包、吞吐或能耗。

## ANVIL、流式更新与缩放方式

`anvil_hybrid` 将符合条件的矩阵交给本地 `Anvil`。快慢两条 EMA 从第一步开始积累，在可配置的预热后混合。混合方向除以 `frobenius_margin × ||M||_F + ε`，再经过六次 minimax 五次多项式映射。权重与慢动量同号时才执行谨慎权重衰减。[modded-nanogpt PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360) 的 ANVIL2 作者是 Deven Pietrzak。本地 FP32 实现默认预热更短，不复现该纪录的内核和调度。

`streaming_muon` 跨步缓存右子空间，交替对 `M V` 和 `Mᵀ Q` 做 QR，再构造 `U Vᵀ`。SCQR 使用带偏移的 Cholesky 分解与三角求解，分解或正交性检查失败时回退到标准 QR。默认使用满秩；截断子空间和每步一次迭代仍属于对收敛极分解的近似。[流式迭代入门](https://spaces.ac.cn/archives/11654)和 [SCQR 改进](https://spaces.ac.cn/archives/11697)给出背景，后者注明 @YouJiacheng 与 Kimi 对计算顺序优化的贡献。本地参考未实现其中全部调度优化。

对形状为 `(m, n) = (out, in)` 的 PyTorch 权重，`scale_mode='moonlight'` 使用 `0.2 sqrt(max(m,n))`，`spectral_mup` 使用 `sqrt(max(1,m/n))`。后者虽然在本地命名为 `spectral_mup`，实际保留了 KellerJordan 官方版的下限；不截断的 MuP 是 `sqrt(m/n)`。[缩放分析](https://spaces.ac.cn/archives/11772)区分了这些方式。实验应同时记录缩放模式和学习率。

[Adam 等 beta 讨论](https://spaces.ac.cn/archives/11593)提供了测试 `β1=β2` 的动机，不能据此声称它普遍最优。epsilon 可忽略时，对整个梯度序列乘同一个正数会在 Adam 的矩比值中抵消，beta 不相等也具有这个性质。随时间变化的缩放属于另一种干预，单凭 beta 相等不能推出对任意梯度调度都不变。

## Stiefel 解析映射

本地解析函数对列正交的 `W ∈ R^(n×m)` 构造 `A = (G Wᵀ − W Gᵀ)/2` 和 `Φ = msign(A) W`。当 `n > 2m` 时，对 `[G,W]` 做 reduced QR，将反对称矩阵运算缩到最多 `2m × 2m`。参见 [Stiefel 解析讨论](https://spaces.ac.cn/archives/11864)。应分别检查 `WᵀΦ + ΦᵀW` 和回缩后的正交性。本地源码明确限制其与谱最速下降的等价范围。矩形情形的 skew-sign 映射未必求解核范数对偶问题，对偶求解器仍是单独路径。

## Softcap 与适当评分目标

本地 ISRU softcap 在 `c > 0` 时为 `c z / sqrt(z²+c²)`，将 logits 限幅，其尾部导数按多项式衰减；tanh 版本为 `c tanh(z/c)`。`isru_softcap_gqa` 用于数值机制参考。

[交叉熵之外的 LM Loss](https://spaces.ac.cn/archives/11854)从学习分布与配套输出激活讨论目标选择。本地 `tinyarch_lab/losses.py` 提供球面、Rényi 和 Tsallis Fenchel–Young 目标。当 `1 < α <= 2` 时，Tsallis 使用 entmax 概率 `q`，正熵项为 `Hα(q) = (1−Σqᵢ^α)/(α(α−1))`。

$$
\begin{aligned}
L(z, y) &= \langle q, z \rangle + H_\alpha(q) - z_y \\
\nabla_z L &= q - \operatorname{one\_hot}(y)
\end{aligned}
$$

熵项符号影响目标与梯度。该目标需要配套的概率映射。应比较校准和下游质量，另行用相同方法计算验证集 NLL；不同评分规则的原始损失不能直接比较。

## Pion（保谱正交等价优化器）

`pion`（[arXiv:2605.12492](https://arxiv.org/abs/2605.12492)）对符合条件的 2D `matrix_muon` 权重构造左右反对称生成元（`m_out`、`m_in`），通过矩阵指数（`retraction="exp"`）或 Cayley 回缩（`retraction="cayley"`）执行正交等价更新，在训练全程保持权重矩阵的全部奇异值不变（强制 `weight_decay = 0.0`）。受保护的非矩阵角色（`embedding`、`lm_head`、`router`、`norm_1d`、`gate_1d`、`memory_no_wd`）仍由 AdamW 更新。
