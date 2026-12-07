---
title: Sparse Attention & KV Caches
description: Sparse Attention & KV Caches reference mechanisms, interfaces, and evidence boundaries.
---

Cache compression, token selection, and cross-layer sharing solve different costs. Compare them with [sparse and KV ablations](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=sparse_and_kv_families). Implementations live in `mixers/attention.py`, `mixers/sparse.py`, and `mixers/hybrid.py` under `tinyarch_lab/models/`.

## Cache representations

For batch `B`, sequence length `T`, stored KV heads `Hkv`, head width `D`, layers `L`, and bytes per element `s`, ordinary KV storage is `2 B T Hkv D L s`. GQA reduces `Hkv`; it does not reduce the number of query heads. [MLA](https://arxiv.org/abs/2405.04434) stores a compressed latent representation; [TPA](https://arxiv.org/abs/2501.06425) factorizes token-conditioned head and channel factors.

$$
\begin{aligned}
\text{MLA:}\quad & c_t = W_{\text{down}} x_t, \quad k_t = W_{\text{up},k} c_t, \quad v_t = W_{\text{up},v} c_t \\
\text{TPA:}\quad & K_t = \sum_{r=1}^{R_k} a_{t,r} b_{t,r}^\top, \qquad
\text{factor storage / token} \approx R_k(H_{\text{kv}} + D) + R_v(H_{\text{kv}} + D)
\end{aligned}
$$

These expressions omit any separately cached positional component. Count the actual tensors and ranks before claiming a reduction. Local `MLAMixer` and `TPAMixer` expose the factorization for inspection; expanding factors to full keys and values during reference attention does not prove a compressed serving path. [Inspect MLA](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=mla).


Absorbed MLA decode moves the content key up-projection into the query and delays value expansion until after attention:

$$
\begin{aligned}
q'_h &= W_{\text{up},k,h}^\top q_h \\
\operatorname{score}_{t,j,h} &= \frac{{q'_h}^\top c_j + q_{R,t,h}^\top k_{R,j}}{\sqrt{d_{\text{content}} + d_R}} \\
o_h &= W_{\text{up},v,h} \sum_j p_{t,j,h} c_j \\
\text{cache bytes per layer} &= B \, T \, (\text{kv\_lora\_rank} + d_R)\, s
\end{aligned}
$$

The RoPE key term is cached separately and shared across heads. Local absorption requires `mla_absorb_decode`, a one-token query, disabled per-head QK normalization, and no incompatible value augmentation/embedding. Unsupported combinations use explicit projections; test the absorbed and expanded paths with identical cache tensors.

## Cross-layer sharing and hybrid heads

[YOCO](https://arxiv.org/abs/2405.05254) separates self-decoding from cross-decoding, allowing later layers to reuse context. Local `yoco` and `yoco_pp` select `YOCOCrossAttentionMixer`; `yoco_pp` is a local variant label, not a verified paper identity. Sharing keys/values across layers requires compatible shapes and a deliberately chosen producer. Reusing stale hidden-state projections across decoding steps is a different approximation.

[Hymba](https://arxiv.org/abs/2411.13676) combines attention and state-space heads. The local `HymbaMixer` prepends causal meta tokens, runs GQA and Mamba-2 branches in parallel, and mixes each head with a learned sigmoid gate before projection. It demonstrates fusion semantics; production cross-layer sharing and kernel efficiency require separate validation. Compare [YOCO](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=yoco) and [KDA/MLA hybrid](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=hybrid_kda_mla_3_1).


[Universal YOCO / YOCO-U](https://arxiv.org/abs/2604.01220) restricts recursive computation to the self-decoder while retaining a shared global KV cache. The local `loop_yoco_u_moe` preset combines `loop_mode='yoco_u'` with MoE. `yoco_pp` (YOCO++) is a separate local cross-layer-context variant; the YOCO-U citation should not be relabeled as a YOCO++ paper. Cache ownership must follow the executed producer schedule, including recurrence boundaries.

## Sparse context selection

For a causal selected set `J_t ⊆ {0,…,t}`, attention reads only the chosen context mathematically.

$$
\begin{aligned}
p_{tj} &= \frac{\exp(q_t^\top k_j / \sqrt{D})}{\sum_{i \in J_t} \exp(q_t^\top k_i / \sqrt{D})} \\
y_t &= \sum_{j \in J_t} p_{tj} v_j
\end{aligned}
$$

| Mixer | Selection mechanism | What must still be charged |
|---|---|---|
| `nsa` | Compressed context, selected context, local window | Compression, branch gates, selection and retained KV |
| `moba` | Content-based block routing | Block summaries, routing and active-block reads |
| `dsa` | Lightweight learned indexer | Indexer projections/scores and selected attention |
| `seer` | Local reference selector with learned gates | Selector work and full reference score buffers |

[NSA](https://arxiv.org/abs/2502.11089) and [MoBA](https://arxiv.org/abs/2502.13189) verify the paper mechanisms. The precise DSA and Seer bibliography is not independently verified here; their rows describe repository mechanisms. Masking a dense score matrix can validate selections while still executing quadratic work. Preserve both algorithmic and executed-reference cost columns. Selecting fewer context tokens also does not automatically shrink persistent KV storage.

## State–cache crossover

Let a recurrent layer keep `H d_k d_v` scalars, and an attention layer append `2 Hkv D` scalars per token. Equal element precision gives the approximate single-layer crossover:

$$
\begin{aligned}
T_{\text{cross}} &= \frac{H \, d_k \, d_v}{2 \, H_{\text{kv}} \, D} \\
B_{\text{recurrent}} &= B \, H \, d_k \, d_v \, s \\
B_{\text{attention}} &= 2 \, B \, T \, H_{\text{kv}} \, D \, s
\end{aligned}
$$

This comparison excludes projections, temporary activations, allocator overhead, and extra momentum/slot states. Latent attention changes the denominator; shared-layer caching changes the number of cache owners; hybrid models require summing every branch. A byte crossover predicts capacity, not latency. Memory bandwidth, indexer cost and kernel launch overhead can reverse the runtime ordering.

## Validation and scope

Use causal-prefix invariance, selected-set inspection, full-selection parity against dense attention, and exact cache-byte accounting. Test chunk boundaries and producer/consumer cache alignment. The FP32 parity target is `max_abs_diff < 1e-4` for mathematically equivalent paths, not for intentionally sparse approximations. T0 synthetic suites and analytical cache models do not establish production serving throughput or paper benchmark reproduction.
