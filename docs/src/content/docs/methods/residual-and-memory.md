---
title: Residual Paths, Normalization & Memory
description: Residual Paths, Normalization & Memory reference mechanisms, interfaces, and evidence boundaries.
---

Depth routing, numerical transforms, and external memory are separate configuration axes. Their composition can change both parameter count and activation storage. Implementations are in `tinyarch_lab/models/macro/residual.py`, `macro/memory.py`, `norms.py`, and `lm.py`. [Compare residual paths](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=residual_highways).

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/residual_and_optim-light.svg" alt="Residual Highways and Muon Orthogonalization (light theme)" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/residual_and_optim-dark.svg" alt="Residual Highways and Muon Orthogonalization (dark theme)" />

## Parallel residual streams

With `n` streams stored as rows of `X`, a hyper-connection reads a weighted stream mixture and writes through residual and post maps.

$$
\begin{aligned}
z &= p^\top X \\
X_{\text{next}} &= R X + q f(z)^\top \\
\text{mHC target:}\quad & R_{ij} \ge 0, \quad R \mathbf{1} = \mathbf{1}, \quad R^\top \mathbf{1} = \mathbf{1}
\end{aligned}
$$

[Hyper-Connections](https://arxiv.org/abs/2409.19606) motivates learned depth/width connections. Local `hc` permits unconstrained maps. `mhc` uses finite Sinkhorn iterations, so inspect row and column errors numerically rather than assuming exact doubly stochasticity. `mhc_lite` mixes cyclic permutation matrices, an exact restricted doubly stochastic family. `xhc` keeps identity residual transport and top-k post-write streams. These local variants do not establish equivalence to every paper carrying the same label. [Inspect mHC](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=mhc).

## Attention over depth and learned residual updates

Attention residuals normalize depth-source keys and softmax scores over sources, not over token positions. Full and grouped-block variants differ in how source values are collected. An embedding source, initialization, and sublayer separation all change the computation.

$$
\begin{aligned}
a_i &= \operatorname{softmax}_i\bigl(q^\top \operatorname{RMS}(h_i)\bigr), \qquad h = \sum_i a_i h_i \\
\text{DenseFormer:}\quad h &= h_{\text{latest}} + \sum_i w_i h_i \\
\text{LAuReL:}\quad h_{\text{next}} &= \alpha \odot h + W_{\text{up}} W_{\text{down}} h + f(h) \\
\text{DDL:}\quad h_{\text{next}} &= h - \beta k \bigl(k^\top h - k^\top f(h)\bigr), \qquad \|k\|_2 = 1
\end{aligned}
$$

[DenseFormer](https://arxiv.org/abs/2402.02622) motivates depth-weighted averaging. The local aggregator reconstructs hidden states from cumulative sublayer updates and initializes to the latest state. [LAuReL](https://arxiv.org/abs/2411.07501) motivates a learned low-rank residual augmentation; the equation describes this repository's parameterization. Local DDL uses beta in `(0,2)`, spanning projection and reflection behavior. Its exact paper attribution is not verified here.


`AttnRes` (`attnres`) attends to full depth sources; `Block AttnRes` (`block_attnres`) groups them before aggregation. Local `MSAR` (`msar`) first applies several causal temporal depthwise convolutions to each depth source, mixes their scales with a softmax gate, then attends over the resulting depth sources. It therefore modifies temporal preprocessing as well as depth aggregation; its costs are not interchangeable with plain AttnRes.

## Carving and causal filters

[Model Carving](https://arxiv.org/abs/2611.27962) learns scalar sublayer gates during training. The local `carving_gates` configuration and [carving preset](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=model_carving) expose this idea with a sparsity penalty. A small gate is not evidence that compute was skipped; distinguish gated reference execution from a physically compacted model.

`canon_abcd` inserts causal short-convolution filters at four configured sites. It changes token mixing around sublayers and should not be mistaken for depth attention itself. [Block attention plus Canon](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=attnres_canon_abcd) bundles multiple changes. Canon's paper identity is not verified here; rely on implementation and ablation contrasts for this local option.


In the current `LMBlock`, Canon A filters the mixer branch before normalization, B filters the mixer output before residual handling, C filters the FFN branch before normalization, and D filters the FFN output before residual handling. The branch input is saved before filtering. All four are causal short convolutions, so future-token perturbations must not change earlier outputs.

## DyT and Derf

These pointwise transforms avoid runtime mean/variance normalization statistics but still have learned parameters.

$$
\begin{aligned}
\operatorname{DyT}(x) &= \gamma \odot \tanh(\alpha x) + \beta \\
\operatorname{Derf}(x) &= \gamma \odot \operatorname{erf}(\alpha x + \text{shift}) + \beta
\end{aligned}
$$

[DyT](https://arxiv.org/abs/2503.10622) and [Derf](https://arxiv.org/abs/2512.10938) provide the primary references. `norm='dyt'` and `norm='derf'` choose these local modules. Derf evaluates its transform in FP32 and casts back. Compare gradient saturation and activation scale, not just whether outputs are finite. Changing the normalization transform is an independent intervention from changing residual routing.

## Retrieval memory and hierarchical processing

Local `EngramMemory` hashes causal n-grams into learned tables and combines retrieved vectors with hidden-state-dependent gating. Hash collisions are expected; increasing table size changes storage and collision rates. [Engram + GQA](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=engram_gqa) retains attention alongside memory. Engram's exact original citation is not verified on this page.

[Product-key memory](https://arxiv.org/abs/1907.05242) splits a query and scores Cartesian key pairs. Local `ProductKeyMemory` explicitly forms all pair scores before top-k, which is useful for correctness but does not demonstrate the paper's efficient search.

$$
\begin{aligned}
\operatorname{score}(i,j) &= \frac{q_1^\top k_i + q_2^\top k_j}{\sqrt{d_{\text{key}}}} \\
m &= \sum_{(i,j) \in \text{TopK}} \operatorname{softmax}(\text{score})_{i,j}\, V_{i,j}
\end{aligned}
$$

HNet-style local processing uses a fast prelude, gated summaries, a stride-controlled middle stack, and a coda. `hnet_chunk_stride` controls the reference schedule; fixed-stride summaries do not reproduce a complete learned tokenizer-free hierarchy. The primary source is [H-Net](https://arxiv.org/abs/2507.07955). Memory table weights carry `memory_no_wd`, preserving no-decay optimizer treatment.


The local H-Net causal chunk bypass keeps the fast stream at every token. EMA summaries `s_t = (1−p_t)s_(t−1) + p_t h_t` are sampled at indices `0, stride, ...`; token `t` reads only summary index `floor(t/stride)`. Reconstruction uses `h_fused = h_fast + p_t(h_slow − h_fast)` before the coda. Left-held summaries prevent a token from reading the future end of its chunk, and the fast stream preserves within-chunk information.

## Experiments and interpretation

Compare [residual × looped MoE](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=residual_highways_x_looped_moe) and [memory hybrids](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=cross_axis_hybrid_and_memory_loop_moe). Verify stream shapes, causal prefix behavior, gate gradients, table indexing, and FP32 equivalent-path parity below `1e-4`. Report extra depth-source activations, memory-table parameters and retrieval work. T0 synthetic mechanism results do not establish broad reasoning or language-model quality gains.

## MUDD and speedrun compositions

Local `residual='mudd'` predicts signed depth-source weights from the RMS-normalized latest state and adds their weighted sum to that state. Its zero-initialized predictor starts as an identity path. [PR #259](https://github.com/KellerJordan/modded-nanogpt/pull/259) introduces MUDDFormer connections in the last two speedrun layers; [PR #315](https://github.com/KellerJordan/modded-nanogpt/pull/315) adds MUDD-generated gates and lightweight DC. The local depth mixer does not reproduce all of those gated attention paths.

The [modded-nanogpt repository](https://github.com/KellerJordan/modded-nanogpt) records contributions including @YouJiacheng's attention and position mechanisms. Local `half_truncated_rope` rotates half the coordinate pairs and leaves the rest at zero frequency. Partial Key Offset (`key_offset=True`) shifts the trailing half of keys by one causal token. Paired-Head Attention (`paired_heads=True`) lets adjacent heads attend over both heads at each allowed token and requires an even head count.

The `nanogpt_speedrun` preset combines MUDD, Half-Truncated RoPE, ReLU², normalized Q/K/V, Smear, Backout, XSA, ISRU and value embeddings. With `value_embed_pattern='ends'`, value embeddings apply to the first/last three layers for depth at least six, or only the two endpoints in shallower models. Partial Key Offset and Paired-Head Attention are separate controls and are not enabled by that bundle. These portable compositions establish no speedrun timing or pretrained-quality result.
