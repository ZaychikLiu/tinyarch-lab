---
title: Optimizers, Precision & Training Objectives
description: Optimizers, Precision & Training Objectives reference mechanisms, interfaces, and evidence boundaries.
---

Optimizer, precision, and training objective are orthogonal to architecture. A mechanism comparison must record all three. The public interfaces live in `tinyarch_lab/optim/optimizers.py`, `optim/precision.py`, `rl/algorithms.py`, and `dlm/diffusion.py`. [Compare optimizers](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=optimizer_comparison).

## Optimizer Catalog (`41 Core + 21 Frontier`)

`build_optimizer(model, name, lr, weight_decay, group_mode)` dispatches all 62 registered optimizers (`41` core `SUPPORTED_OPTIMIZERS` summarized below, plus `21` frontier optimizers in `FRONTIER_OPTIMIZER_NAMES` such as `dion3`, `auon`, `magma`, `kl_soap`, `feature_newton_muon_cov`, and `spectral_switch_muonr`). Names describe local implementations and hybrid compositions, not a claim that every original training recipe has been reproduced.

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/residual_and_optim-light.svg" alt="Residual routing and Muon orthogonalization role split diagram (light theme)" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/residual_and_optim-dark.svg" alt="Residual routing and Muon orthogonalization role split diagram (dark theme)" />

| Family | Registered choices |
|---|---|
| Adaptive and sign | `adamw`, `cautious_adamw`, `ademamix`, `lion`, `schedule_free`, `adam_atan2` |
| Polar and matrix | `muon_hybrid`, `normuon_hybrid`, `cautious_muon`, `muon_clip`, `muonc`, `muonc_hybrid`, `contra_soft_muon`, `stiefel_muon`, `muont`, `adamt`, `muon_soda`, `transport_muon`, `muonr_hybrid`, `polar_adamw`, `polar_express_hybrid`, `newton_muon`, `anvil_hybrid`, `streaming_muon` |
| Preconditioned, Kronecker and low-rank | `soap_hybrid`, `dion_hybrid`, `mars_hybrid`, `sso_hybrid`, `galore_hybrid`, `psgd_kron`, `kl_psgd`, `feature_newton_muon`, `shampoo_hybrid` |
| Constrained and spectral | `hyperball_hybrid`, `scion_hybrid`, `echelon_hybrid`, `conic_lifting`, `spectral_sphere_muon`, `row_spectral_muon`, `muonh`, `pion` |

$$
\begin{aligned}
\text{Adam direction:}\quad & \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} \\
\text{Polar direction:}\quad & U V^\top \quad \text{where } M = U \Sigma V^\top \\
\text{Low-rank direction:}\quad & \text{project gradient} \to \text{update reduced state} \to \text{lift}
\end{aligned}
$$

Muon uses an iterative matrix map; reference alternatives may use SVD or eigendecomposition. Their compute and state costs differ. A small CPU run does not establish accelerator efficiency. Original-paper equivalence for every optimizer is not independently verified here; source docstrings state approximation boundaries, including retracted updates that differ from a paper's tangent solver.


CautiousMuon applies the [cautious-optimizer rule](https://arxiv.org/abs/2411.16085) to the computed matrix update `u`: retain coordinates where `u ⊙ g > 0`, then divide the mask by its mean (with a zero-count guard). This is a local composition with Muon, not a paper titled CautiousMuon.

$$
\begin{aligned}
\text{mask} &= \mathbf{1}[u \odot g > 0], \qquad u_{\text{cautious}} = \frac{u \odot \text{mask}}{\max(\operatorname{mean}(\text{mask}),\, 1/N)} \\
\text{AdEMAMix:}\quad u &= \frac{m_{\text{fast}} / (1 - \beta_1^t) + \alpha_t m_{\text{slow}}}{\sqrt{v / (1 - \beta_2^t)} + \varepsilon}, \qquad \alpha_t = \alpha \min\!\left(1,\, \frac{t}{\max(1, T_\alpha)}\right)
\end{aligned}
$$

[AdEMAMix](https://arxiv.org/abs/2409.03137) mixes fast and slow gradient EMAs; local slow momentum deliberately has no bias correction.

Local `MuonClip` runs the hybrid optimizer, then rescales Q/K projections when measured or conservatively bounded attention logits exceed a threshold. Projection-norm products give a Cauchy–Schwarz logit bound; transformed Q/K require measured peaks. The supplied [2605.26459](https://arxiv.org/abs/2605.26459) is **MuCon**, which instead clips singular values, `U diag(min(σ_i,τ)) Vᵀ`. Its spectral clipping operator must not be attributed to this local QK-clipping facade.

## Role protection before matrix grouping

The builder assigns `embedding`, `lm_head`, `router`, `norm_1d`, `gate_1d`, and `memory_no_wd` to protected AdamW groups. No-decay roles take priority; tied parameters are deduplicated by identity. Unclassified parameters remain on AdamW. A two-dimensional tensor is therefore not automatically eligible for a matrix optimizer.

Only eligible `matrix_muon` weights enter headwise or joint grouping. Group wrappers synchronize real weights with serialized grouped state. Verify parameter coverage, disjoint groups, tied-weight identity, and state-dict round trips before attributing a loss difference to the update rule. Optimizer comparisons use fixed architecture and token counts; update FLOPs should be disclosed separately.


`ModularLM.parameter_groups_by_role()` checks explicit `_tinyarch_role` tags before names and shapes. For Inkling, the relative-position `nn.Embedding` is protected as `embedding`; its ordinary query projection remains matrix-eligible. The two-dimensional `log_linear.scale_logits` is explicitly tagged `gate_1d`, so shape-based classification would be wrong. Decay/beta/indexer/halting projections and output gates match protected routing rules; other scalar or vector gates fall back to `gate_1d`.

## Precision is a numerical experiment

`optim/precision.py` implements quantize/dequantize simulations with FP32 format arithmetic. E4M3 models finite FP8 values; E2M1 models FP4 levels; four-over-six uses block-32 compute with optional E3M2 master rounding. These functions are not hardware low-precision kernels.

$$
\begin{aligned}
z &= \frac{x}{\text{scale}}, \qquad Q(x) = \text{scale} \times \bigl(\lfloor z \rfloor + \operatorname{Bernoulli}(z - \lfloor z \rfloor)\bigr) \\
\mathbb{E}[Q(x)] &= x \qquad (\text{positive scale, before clipping}) \\
\operatorname{RHT}(x) &= H D x, \qquad \operatorname{RHT}^{-1}(y) = D H y
\end{aligned}
$$

The randomized Hadamard transform uses deterministic signs and power-of-two padding. Keep the padded dimension until inversion; early truncation destroys orthogonality. `apply_2_4_sparsity` keeps two magnitudes per group of four and rejects incomplete groups. It validates a structured mask, not a hardware speedup. Compare quantization error, clipping, gradient behavior and end-to-end loss separately from storage estimates.


| Simulation | Scale and distortion mechanism |
|---|---|
| `fp8_tensor` / `fp8_block` | E4M3 with tensor-wide / 128-element scales; large outliers coarsen smaller values |
| MXFP8 (`mxfp8`) | E4M3, blocks of 32, power-of-two scales; scale rounding adds error |
| MXFP4 + RHT (`mxfp4_rht`) | E2M1, blocks of 32, power-of-two scales after RHT; inverse transform spreads quantization error |
| NVFP4 (`nvfp4`) | E2M1, blocks of 16, E4M3 block scales plus a tensor scale; both values and scales are quantized |

`measure_precision_distortion` quantizes eligible Linear inputs/weights without modifying parameters and reports logit parity metrics. Norms, routers, output heads and recurrent gates remain FP32 islands. Compare `||logits_q−logits_fp32||`, maximum error and distributional drift; nominal bit width alone does not order distortion across different activation distributions.

## Twelve RLVR objective references

`rl/algorithms.py` provides GRPO, DAPO, REINFORCE++, RLOO, MaxRL pass-at-k, GSPO, Dr. GRPO, GMPO, CISPO, SAPO, REINFORCE-zero, and VIMCO objective functions. Log probabilities usually have shape `(..., G, T)`, rewards `(..., G)`, and masks match log probabilities. VIMCO takes log weights and sampled log probabilities, so it is not interchangeable with every outcome-reward function.

$$
\begin{aligned}
A_i &= \frac{r_i - \operatorname{mean}(r)}{\max(\operatorname{std}(r),\, \varepsilon)}, \qquad \rho_{it} = \exp(\log \pi_{\text{current}} - \log \pi_{\text{rollout}}) \\
L_{\text{clip}} &= -\operatorname{mean}_{\text{mask}} \min\!\bigl(\rho A,\, \operatorname{clip}(\rho, 1 - \varepsilon_{\text{low}}, 1 + \varepsilon_{\text{high}}) A\bigr)
\end{aligned}
$$

This describes a clipped group-relative core, not all twelve losses. GRPO averages equally over responses; DAPO uses global valid-token averaging and asymmetric clipping. Old/reference policy quantities and advantages are detached. Validate unequal response lengths, all-masked groups, zero reward variance and extreme log ratios. These are portable objective references, not evidence of a distributed rollout system or large-scale reasoning gains. Exact bibliographic matching for all twelve variants remains outside this page's verified citations.


Local Dr. GRPO removes reward-standard-deviation whitening and uses one fixed completion capacity `T_max` for every response. Ignoring the optional KL and correction terms, its loss is:

$$
\begin{aligned}
A_i &= r_i - \operatorname{mean}_j(r_j) \\
L_{\text{Dr}} &= -\frac{1}{G \, T_{\max}} \sum_{i,t} \text{mask}_{it} \min\!\bigl(\rho_{it} A_i,\, \operatorname{clip}(\rho_{it}, 1 - \varepsilon, 1 + \varepsilon) A_i\bigr)
\end{aligned}
$$

[2607.00152](https://arxiv.org/abs/2607.00152) is a later analysis comparing GRPO, Dr. GRPO and DAPO, not the original Dr. GRPO proposal. Local [GMPO](https://arxiv.org/abs/2507.20673) instead clips token log-ratios pessimistically before geometric aggregation:

$$
\begin{aligned}
l_{it} &= \log \pi_{\text{current}} - \log \pi_{\text{old}}, \qquad c_{it} = \operatorname{clip}(l_{it}, -\varepsilon, +\varepsilon) \\
p_{it} &= \begin{cases} \min(l_{it}, c_{it}) & A_i \ge 0 \\ \max(l_{it}, c_{it}) & A_i < 0 \end{cases}, \qquad r_i = \exp\!\left(\frac{\sum_t \text{mask}_{it}\, p_{it}}{\max(1, T_i)}\right) \\
L_{\text{GMPO}} &= -\operatorname{mean}_{\text{valid}}(A_i r_i)
\end{aligned}
$$

Its ratio bounds are `[exp(−ε), exp(ε)]`. This differs from clipping a response's geometric mean after aggregation, as GSPO does.

## Diffusion and dual-cache semantics

`MaskedDiffusionLM` corrupts tokens and predicts masked content; `BlockDiffusionLM` uses a block-causal structure. Bidirectional denoising and autoregressive next-token training have different conditioning and likelihood accounting. Multi-epoch synthetic comparisons cannot be read as pretraining scaling results.

[Fast-dLLM](https://arxiv.org/abs/2505.22618) motivates selective cache reuse. Local `FastDLLMDualCache` works at the projected-QKV attention interface. Call `refresh(k, v)` with full `[B,Hkv,T,D]` tensors, then `cached_step(q, active_k, active_v, start=...)` for a contiguous active region. Positions and rotary phases must already be applied; use one cache per attention layer and refresh after shape or model changes.

`mode='prefix'` reads the prefix and active region; `mode='dual'` also reads the cached suffix. Reusing outside-region KV after bidirectional hidden states change is approximate. Equality against the same cached tensors does not imply equality against freshly computed full KV. `parity_check` measures the latter drift and can fail; `analytical_step_cost` reports operation counts, not measured speedups.

## Reporting requirements

Record architecture, optimizer role map, learning rate, decay, precision simulation, objective reduction, tokens, and random seed. Equivalent FP32 paths require `max_abs_diff < 1e-4`; approximations require their own error and quality reports. Keep T0 synthetic diagnostics, shard pretraining, analytical systems estimates, and planned T3 scaling results explicitly separate.

A useful normalized distortion statistic is `NMSE = sum((Q(x)−x)^2) / max(sum(x^2), ε)`; separately count saturation at the finite format limits. MX formats share a power-of-two block scale, while NVFP4 here quantizes block scales through E4M3 plus a tensor scale. These simulations characterize numerical error; they do not measure accelerator packing, throughput, or energy.

## ANVIL, streaming updates, and scale conventions

`anvil_hybrid` routes eligible matrices to local `Anvil`. Fast and slow EMA rails are accumulated from the first step; their blend engages after a configurable warmup. The blended direction passes through six minimax quintic maps after division by `frobenius_margin × ||M||_F + ε`. Slow-momentum sign agreement controls cautious weight decay. [modded-nanogpt PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360) documents ANVIL2 by Deven Pietrzak; this portable FP32 implementation uses a shorter default warmup and does not reproduce that record's kernels or schedule.

`streaming_muon` caches a right subspace across steps. Its local update alternates QR operations on `M V` and `Mᵀ Q`, then forms `U Vᵀ`. SCQR uses shifted Cholesky and triangular solves, with standard QR fallback when factorization or orthogonality checks fail. Full rank is the default; truncation and one streaming iteration remain approximations to a converged polar factor. See the [streaming introduction](https://spaces.ac.cn/archives/11654) and [SCQR refinements](https://spaces.ac.cn/archives/11697), which credit @YouJiacheng and Kimi for a computation-order improvement. The local reference does not implement all those scheduling optimizations.

For a PyTorch weight of shape `(m, n) = (out, in)`, local `scale_mode='moonlight'` uses `0.2 sqrt(max(m,n))`; `spectral_mup` uses `sqrt(max(1,m/n))`. Despite its local name, the latter includes the official KellerJordan floor, whereas unfloored MuP uses `sqrt(m/n)`. The [scaling analysis](https://spaces.ac.cn/archives/11772) distinguishes these conventions. Record the mode with the learning rate.

The [equal-beta Adam discussion](https://spaces.ac.cn/archives/11593) motivates testing `β1=β2`; it is not a universal optimum claim. Constant positive gradient rescaling cancels in Adam's moment ratio when epsilon is negligible, including with unequal betas. Time-varying scaling is a different intervention, so equality of betas alone does not establish invariance to arbitrary gradient schedules.

## Analytic Stiefel map

The local analytic helper forms `A = (G Wᵀ − W Gᵀ)/2` and `Φ = msign(A) W` for column-orthonormal `W ∈ R^(n×m)`. If `n > 2m`, reduced QR of `[G,W]` moves the skew matrix calculation into at most `2m × 2m`. See the [Stiefel analytic treatment](https://spaces.ac.cn/archives/11864). Check `WᵀΦ + ΦᵀW` and retraction orthogonality separately. Local source explicitly limits equivalence to spectral steepest descent: the rectangular skew-sign map need not solve the nuclear-norm dual problem; the dual solver remains a separate path.

## Softcaps and proper scoring objectives

Local ISRU softcapping is `c z / sqrt(z²+c²)` for positive cap `c`. It bounds logits with polynomial tail derivatives, while tanh softcapping uses `c tanh(z/c)`. The local `isru_softcap_gqa` preset is a numerical reference.

[Alternatives to cross-entropy](https://spaces.ac.cn/archives/11854) frame LM losses through distribution learning and the matching output activation. Local `tinyarch_lab/losses.py` provides spherical, Rényi, and Tsallis Fenchel–Young objectives. For `1 < α <= 2`, Tsallis uses entmax probabilities `q` and positive entropy `Hα(q) = (1−Σqᵢ^α)/(α(α−1))`:

$$
\begin{aligned}
L(z, y) &= \langle q, z \rangle + H_\alpha(q) - z_y \\
\nabla_z L &= q - \operatorname{one\_hot}(y)
\end{aligned}
$$

The entropy sign matters. This is a matched probability-link objective, not softmax cross-entropy with a renamed scalar. Compare calibration and downstream quality, and evaluate common held-out NLL separately; raw losses across scoring rules are not comparable.

## Pion (spectrum-preserving orthogonal-equivalence)

`pion` ([arXiv:2605.12492](https://arxiv.org/abs/2605.12492)) updates eligible 2D `matrix_muon` weights via left and right skew-symmetric generators (`m_out`, `m_in`) using either matrix exponential (`retraction="exp"`) or Cayley retraction (`retraction="cayley"`), preserving every singular value of `W` across steps (`weight_decay = 0.0`). Protected non-matrix roles (`embedding`, `lm_head`, `router`, `norm_1d`, `gate_1d`, `memory_no_wd`) remain on AdamW.
