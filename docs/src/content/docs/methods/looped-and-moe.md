---
title: Looped Depth & Mixture of Experts
description: Looped Depth & Mixture of Experts reference mechanisms, interfaces, and evidence boundaries.
---

Weight sharing reduces unique parameters; sparse routing reduces algorithmic active work. Neither guarantees a proportional decrease in executed FLOPs or network traffic. The relevant implementations are `tinyarch_lab/models/macro/looped.py`, `macro/moe.py`, and their integration in `tinyarch_lab/models/lm.py`. [Explore looped MoE designs](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=looped_moe_design_space).

## Depth recurrence and exits

$$
\begin{aligned}
h_0 &= \operatorname{Prelude}(\operatorname{embed}(\text{tokens})) \\
h_{r+1} &= \operatorname{Core}(h_r;\, \theta_{\text{shared}}, r) \\
y &= \operatorname{Coda}(h_R) \\
L_{\text{effective}} &= L_{\text{prelude}} + R \, L_{\text{core}} + L_{\text{coda}}
\end{aligned}
$$

`LoopController.execution_plan()` returns `(layer, step)` pairs. `prc` and `fixed_recursive` repeat only the core; `yoco_u` repeats the self-decoder before the shared cross-decoder. The physical module count and execution count are distinct. [PRC](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=loop_prc) is a composition pattern.

Local `ouro` learns exit weights and supports multi-exit loss. Local `huginn` supports input injection and truncated differentiation through late loops. The [Huginn paper](https://arxiv.org/abs/2502.05171) provides a recurrent-depth approach to latent reasoning. [URM](https://arxiv.org/abs/2512.14693) motivates the `loop_urm` bundle of causal ConvSwiGLU and truncated loop backpropagation. Because this bundle changes both FFN and gradient horizon, it is not an isolated test of recurrence depth. [Ouro](https://arxiv.org/abs/2510.25741) combines latent iterations with entropy-regularized learned depth allocation. The local exit implementation remains a mechanism reference, not its pretrained checkpoint.

## Routers, shared experts, and balancing

Let `s_i(x)` be router scores and `b_i` a load-balancing bias. In auxiliary-free routing the bias changes selection while the mixture weights come from the original scores.

$$
\begin{aligned}
J(x) &= \operatorname{TopK}_i\bigl(s_i(x) + b_i\bigr) \\
f(x) &= \sum_{i \in J} w_i(x) E_i(x) + \sum_j g_j(x) E_{\text{shared},j}(x)
\end{aligned}
$$

Shared experts execute independently of routed-expert top-k. A shared expert pool ties weights across layers, whereas a shared expert branch adds work to each token; the two settings are not interchangeable. Account for any shared-expert gate and the always-active branch when comparing active parameters. `LatentMoE` dispatches in a narrower projected representation and includes projection costs.

Local routing includes auxiliary loss, auxiliary-free bias, hash routing, quantile balance, causal MQB, and zero-expert top-p. The [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) provides a primary source for auxiliary-free balancing. [ReMoE](https://arxiv.org/abs/2412.14711) uses ReLU gates with adaptive sparsity regularization; its variable active set should not be described as fixed top-k.


For group-limited routing, `moe_n_groups` partitions experts and `moe_topk_groups` limits eligible groups. The reference scores each group by its top two raw logits, selects groups with stable tie-breaking, masks disallowed experts, then performs token top-k. Group selection and final normalized mixture weights are distinct; bias-assisted selection must not silently bias output weights.

## FOIL and LOOM compositions

[FOIL](https://arxiv.org/abs/2609.35751) studies flattening the expert pool and untying attention. The local `loop_foil` selects a distinct loop mode; inspect the assembled modules before interpreting a shared core as shared attention. [LOOM](https://arxiv.org/abs/2610.01153) studies deeper looped MoE. Local `loop_loom_moe` uses iteration-specific routers and normalized expert outputs. These are mechanism references, not pretrained model replicas or reproduction of the papers' scaling results.

Compare [FOIL](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=loop_foil), [LOOM](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=loop_loom_moe), and [URM](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=loop_urm). Report input injection, router sharing, expert sharing, attention sharing, residual scaling, and differentiation horizon separately. A bundled preset cannot identify the contribution of each setting.

## Triple alignment and traffic

A useful comparison records unique parameters, active parameters, effective depth, training FLOPs, cache ownership and tokens. The suite stores `params_effective = sqrt(params_total × params_active)` and a separate `triple_alignment` report. Passing a FLOPs tolerance alone does not demonstrate simultaneous alignment of these quantities. Calibration-induced FFN capacity changes remain recorded nuisance adjustments.

$$
\begin{aligned}
\text{dispatch payload / pass} &\approx N_{\text{tokens}} \times \text{top\_k} \times d_{\text{dispatch}} \times s \\
\text{round-trip payload} &\approx 2 \times \text{dispatch payload} \\
\text{recurrent payload} &\approx R \times \text{round-trip payload}
\end{aligned}
$$

These are payload estimates before topology, locality, padding, capacity overflow and collective overhead. Shared local experts need not use the same communication path. Reusing weights does not remove communication on later loops. Fixed-shape reference MoE evaluates experts and masks their outputs, so algorithmic top-k work and executed reference work can differ substantially.


Decode weight traffic has two regimes. For recurrent-core weight size `W_core` bytes and `R` passes, an ideal core that remains resident in usable L2 after its initial load needs roughly `W_core` HBM reads per decoding step. If the working set exceeds cache capacity or intervening accesses evict it, reads approach `R W_core`. Untied endpoints, expert working-set changes, KV reads and activations add further traffic.

$$
\begin{aligned}
\text{HBM weight traffic} &\approx W_{\text{endpoints}} + W_{\text{core}} \qquad\text{(resident core)} \\
\text{HBM weight traffic} &\approx W_{\text{endpoints}} + R \, W_{\text{core}} \qquad\text{(reloaded core)} \\
\text{time lower bound} &\ge \max\!\left(\frac{\text{FLOPs}}{\text{compute rate}},\; \frac{\text{HBM bytes}}{\text{bandwidth}}\right)
\end{aligned}
$$

These are analytical regimes, not measured L2 residency. Multi-request batching and expert routing change the working set; parameter sharing alone cannot choose which regime applies.

## Evidence and checks

Use [depth alignment](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=loop_depth_triple_aligned) and [balancing](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=moe_balancing) suites. Check router gradients, load histograms, finite losses, tied parameter identity, and whether exited token states remain unchanged. Dense reference execution can preserve exited states without physically skipping their compute. T0 synthetic curves diagnose mechanisms; communication equations are analytical estimates; open T3 cells are planned scaling experiments.

## K3 composition and unnormalized selected gates

The local `k3` composition follows the [K3 architecture discussion](https://spaces.ac.cn/archives/11848): KDA with periodic MLA, NoPE, LatentMoE, SiTU-GLU, bottleneck RMSNorm, Quantile Balancing (QB), and block attention residuals. SiTU-GLU bounds both intermediate branches with defaults `β1=4`, `β2=25`; bottleneck normalization is applied before the projection back to model width. Report these components separately when designing ablations. The compact preset does not reproduce K3's model size, global histogram implementation of QB, data, or checkpoint.

`moe_no_renorm` sets `moe_renorm=False`: selection starts from all-expert softmax probabilities and retains the selected values without dividing by their top-k sum. The selected mass can therefore be below one, coupling output magnitude to router confidence. The usual renormalized path forces selected weights to sum to one. These semantics follow local `macro/moe.py`. Compare gate mass, expert load, router gradients and residual RMS under an otherwise fixed model.
