---
title: Linear Attention & State Space
description: Linear Attention & State Space reference mechanisms, interfaces, and evidence boundaries.
---

These mechanisms replace a growing token cache with recurrent state. TinyArch Lab implements explicit reference recurrences in `tinyarch_lab/models/mixers/linear.py`; selecting a paper's name does not load its checkpoint, training recipe, or optimized kernels. [Compare linear families](https://zaychikliu.github.io/tinyarch-lab/#ablations?suite=linear_families_isoflop).

<img class="theme-img-light" src="/tinyarch-lab/docs/diagrams/mixer_taxonomy-light.svg" alt="Sequence Mixer Memory and Compute Mechanics (light theme)" />
<img class="theme-img-dark" src="/tinyarch-lab/docs/diagrams/mixer_taxonomy-dark.svg" alt="Sequence Mixer Memory and Compute Mechanics (dark theme)" />

## Delta updates and forgetting

Use a key-by-value state `S ∈ R^(d_k × d_v)`, column vectors `k, q, v`, and read `y = Sᵀq`. The following equations use this orientation consistently.

$$
\begin{aligned}
\text{DeltaNet:}\quad & S_t = S_{t-1} + \beta_t k_t \bigl(v_t - S_{t-1}^\top k_t\bigr)^\top \\
\text{GDN:}\quad & \bar{S}_t = \alpha_t S_{t-1}, \qquad S_t = \bar{S}_t + \beta_t k_t \bigl(v_t - \bar{S}_t^\top k_t\bigr)^\top \\
\text{KDA:}\quad & \bar{S}_t = \operatorname{diag}(\alpha_t) S_{t-1}
\end{aligned}
$$

DeltaNet corrects the prediction at the current key. GDN adds scalar forgetting; KDA makes the forgetting vector channel dependent. A negative log-decay is accumulated before exponentiation. The local KDA implementation clamps this log-decay and requires `chunk_size <= 32`. These numerical constraints belong to this reference, not to every implementation of the paper. [Gated Delta Networks](https://arxiv.org/abs/2412.06464) motivates the combined decay and delta update; inspect [GDN](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=gdn) and [KDA](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=kda).

## GDN2 and a spectral stability condition

Local `gdn2` uses a separately projected write direction `j = k + δ`, with `||δ||₂ <= 1`, and an erase map `I − βjkᵀ`. An eigenvalue condition alone does not bound products of non-normal matrices. Local `stable_gdn2` instead normalizes `k` and `j`, uses symmetric erase, and limits writes through the decay budget.

$$
\begin{aligned}
E_t &= I - \beta_t k_t k_t^\top, \qquad \|k_t\|_2 = 1, \quad 0 \le \beta_t \le 2 \\
\|E_t\|_2 &= \max(1, |1 - \beta_t|) \le 1 \\
S_t &= E_t \alpha_t S_{t-1} + \sqrt{1 - \alpha_t^2}\, j_t u_t^\top \\
u_t &= \frac{\beta_t}{\beta_{\max}}\, v_t
\end{aligned}
$$

For zero initial state, scalar `0 <= α_t <= 1`, unit `j`, and `||u_t||₂ <= M`, the norm recurrence and Cauchy–Schwarz imply `||S_T||_F <= M sqrt(T)`. This is a conditional state-growth bound, not a bound on model logits, gradients, or training loss. The implementation caps beta at 1.95. The [Stable GDN2 paper](https://arxiv.org/abs/2611.34051) identifies asymmetric erasure as a source of instability; [inspect the preset](https://zaychikliu.github.io/tinyarch-lab/#atlas?preset=stable_gdn2).

## State-space and structured transitions

| Local mixer | Reference operation | Boundary of the reference |
|---|---|---|
| `mamba2` | Scalar decay and discretization-scaled outer-product writes | An SSD-style recurrence, not a full pretrained architecture |
| `mamba3` | Complex rotation represented in real pairs, exponential decay, trapezoidal current/previous writes | SISO parameterization; does not reproduce all paper variants |
| `rwkv7` | Diagonal decay plus a rank-one replacement correction | Portable recurrence with local projections |
| `path` | Learned Householder-style affine transition followed by an outer-product write | Mechanism label; checkpoint compatibility is not claimed |
| `cyfa` | Fractional cyclic transport of relative-age slots using real Fourier operations | Explicit reference slot state, not a fused transport kernel |

Primary sources establish [Mamba-2's state-space duality](https://arxiv.org/abs/2405.21060), [Mamba-3](https://arxiv.org/abs/2603.15569), [RWKV-7's generalized delta rule](https://arxiv.org/abs/2503.14456), and [CyFA's relative-time memory](https://arxiv.org/abs/2609.36259). [PaTH](https://arxiv.org/abs/2505.16381) uses input-dependent accumulated Householder transformations for position encoding. Local `path` isolates an affine recurrence with an additive write; it does not reproduce the full paper attention architecture.


The local Mamba-2 discretization uses `dt = softplus(raw)` and `α = exp(−exp(A_log) dt)`, multiplying the value write by `dt`. After the state read it adds a learned per-head direct term `D × v_raw` and multiplies by `silu(z)` from an independent projection. Thus its pre-normalization output is `(Sᵀq + D v_raw) ⊙ silu(z)`; omitting D, z or dt would describe a different reference.

## Fast weights and test-time learning

TTT makes the recurrent state a learner's weights, `W_t = W_(t−1) − η∇_W ℓ(W_(t−1); k_t,v_t)`. Here `ttt_linear` is a squared-error delta update. `ttt_mlp` computes both layer gradients from the same pre-update weights, updates them, then reads the current query. [TTT](https://arxiv.org/abs/2407.04620) supplies the broader learning-as-state formulation.

The local Titans branch keeps a second matrix for momentum, `m_t = μm_(t−1) + ηk_t(v_t − S_(t−1)ᵀk_t)ᵀ`, then applies decay and adds `m_t`. It does not implement every memory/attention composition from [Titans](https://arxiv.org/abs/2501.00663). LaCT reads before updating, accumulates negative-dot gradients, and changes its MLP weights only at completed chunk boundaries after orthogonalization. Local attention must be supplied by a hybrid schedule. See [Test-Time Training Done Right](https://arxiv.org/abs/2505.23884).

## FP32 recurrence, chunking, and experiments

`forward_recurrent` and `forward_chunkwise` expose the same mixer interface. States, cumulative log-decays, inner updates, and triangular solves use FP32. Affine chunk evaluation rearranges causal dependencies; non-affine memories can retain online updates inside chunks. Titans deliberately retains its full momentum recurrence. Chunk mode therefore does not imply parallel execution or a speedup.

Validate output and gradient parity separately, with FP32 output `max_abs_diff < 1e-4`, partial final chunks, long sequences, and strong decay. Fixed recurrent storage is roughly `B H d_k d_v s` bytes for one matrix state; momentum and slot variants need additional terms. T0 synthetic diagnostics measure implementation behavior. They do not establish long-context language quality or T3 throughput.


The WY/UT chunk representation solves for residual writes instead of explicitly multiplying dense transition matrices. With scalar cumulative decay `a_i = product_(t=1..i) α_t`, define `w_ij = a_i/a_j` only for `i >= j` (implemented using log differences).

$$
\begin{aligned}
L_{ij} &= \beta_i w_{ij} k_i^\top j_j \qquad (j < i;\; 0 \text{ otherwise}) \\
b_i &= \beta_i \bigl(v_i - (a_i S_{\text{in}})^\top k_i\bigr) \\
(I + L)\, r &= b \\
S_i &= a_i S_{\text{in}} + \sum_{j \le i} w_{ij} j_j r_j^\top
\end{aligned}
$$

For KDA, `w_ij` is a channel vector inside the key contraction. Stable GDN2 places independent writes in the forcing term and solves only symmetric erases through the same unit-lower-triangular system. FP32 triangular solving or differentiable forward substitution preserves causal dependence; it is not a numerical matrix inverse.

## Stable GDN2 contraction controls

`stable_gdn2_dclamp` and `stable_gdn2_jproj` retain asymmetric erase/write vectors. For a unit erase key `k`, write vector `u = βj`, and decay `λ`, the recurrent transition is `λ(I−u kᵀ)`. The `d_clamp` mode bounds its spectral norm by reducing decay; `j_proj` adjusts the write vector while retaining the parallel erase component when feasible. If that component is infeasible for the existing decay, the local implementation clips it too. This differs from the older symmetric mode. Inspect transition norms, state growth, gradients and causal-prefix parity; finite short-run loss alone does not establish long-horizon stability.
