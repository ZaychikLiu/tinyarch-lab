---
title: Verification Labs (45 Labs)
description: Complete index of 45 deterministic hypothesis-testing labs runnable individually via CLI.
---

Run all 45 labs deterministically on CPU (or target any `ID` below with `--lab`), and inspect interactive visualizations in the [Workbench Ablations & Labs view](https://zaychikliu.github.io/tinyarch-lab/#ablations?sub=labs):

```bash
python3 -m tinyarch_lab conjectures --all
python3 -m tinyarch_lab conjectures --lab <lab_id>   # run a single lab from the ID column
```

| ID | Category | Title | Verdict |
|---|---|---|---|
| [`gdn2_spectral_clamp_vs_jproj`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=gdn2_spectral_clamp_vs_jproj) | `numerics` | GDN-2 contraction controls | verified |
| [`stiefel_analytic_msign_vs_lbfgs`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=stiefel_analytic_msign_vs_lbfgs) | `optimizer` | Stiefel analytic tangent map | verified |
| [`situ_glu_vs_swiglu_alignment`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=situ_glu_vs_swiglu_alignment) | `numerics` | Aligned gated activation bounds | verified |
| [`moegate_renorm_and_scoring_rules`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=moegate_renorm_and_scoring_rules) | `routing` | Gate normalization and proper scores | verified |
| [`beta_householder_bf16_ceiling`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=beta_householder_bf16_ceiling) | `numerics` | Householder beta ceiling | verified |
| [`v_quant_mxfp8_causality_leak`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=v_quant_mxfp8_causality_leak) | `causality` | Causal V quantization | verified |
| [`expert_choice_future_leakage_vs_dlm`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=expert_choice_future_leakage_vs_dlm) | `causality` | Expert Choice causal boundary | verified |
| [`attention_key_shift_invariance`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=attention_key_shift_invariance) | `numerics` | Attention key-shift conservation | verified |
| [`rope_slash_pattern_and_drope`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=rope_slash_pattern_and_drope) | `position` | RoPE slash patterns and dynamic drop | verified |
| [`shortconv_kv_alignment_and_dynamic`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=shortconv_kv_alignment_and_dynamic) | `memory` | Short convolution alignment | verified |
| [`ttt_mlp_layer1_fight`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=ttt_mlp_layer1_fight) | `memory` | TTT first-layer adaptation | verified |
| [`lact_dot_vs_squared_loss`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=lact_dot_vs_squared_loss) | `memory` | LaCT inner objectives | verified |
| [`dlm_multiepoch_and_order_mixture`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=dlm_multiepoch_and_order_mixture) | `diffusion` | DLM epochs and order mixtures | verified |
| [`rlvr_mismatch_tis_gspo_rzero`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=rlvr_mismatch_tis_gspo_rzero) | `rl` | RLVR mismatch correction | verified |
| [`sparse_rl_lora_bf16_vanishing_sr`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=sparse_rl_lora_bf16_vanishing_sr) | `precision` | Small-update survival | verified |
| [`hyperball_angular_lr_control`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=hyperball_angular_lr_control) | `optimizer` | Angular learning-rate control | verified |
| [`muon_momentum_warmup_and_contra_soft`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=muon_momentum_warmup_and_contra_soft) | `optimizer` | Momentum and spectral schedules | verified |
| [`rht_protected_moe_combine`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=rht_protected_moe_combine) | `precision` | Hadamard expert combination | verified |
| [`neumann_flashbias_stochastic_spec_oracles`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=neumann_flashbias_stochastic_spec_oracles) | `oracles` | Algebra and decoding oracles | verified |
| [`engram_wd_phonebook_and_nc1_tracking`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=engram_wd_phonebook_and_nc1_tracking) | `memory` | Memory decay and parity tracking | verified |
| [`fp4_tail_exposure_cdf_odo_and_cancellation`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=fp4_tail_exposure_cdf_odo_and_cancellation) | `precision` | Precision tails and backward cancellation | verified |
| [`swa_expert_collapse_sink_rescue`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=swa_expert_collapse_sink_rescue) | `routing` | Window and sink routing factorial | verified |
| [`hybrid_competing_learning`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=hybrid_competing_learning) | `hybrid` | Competing local/global learning | verified |
| [`asymmetric_householder_2n_blowup`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=asymmetric_householder_2n_blowup) | `numerics` | Asymmetric recurrence blowup | verified |
| [`stable_gdn2_sqrt_t_bound`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=stable_gdn2_sqrt_t_bound) | `numerics` | Stable GDN-2 state growth | verified |
| [`model_carving_vs_batch_early_exit`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=model_carving_vs_batch_early_exit) | `depth` | Static carving and batch utilization | mechanism_demonstrated |
| [`platos_key_procrustes_transfer`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=platos_key_procrustes_transfer) | `representation` | Orthogonal feature-space transfer | verified |
| [`convextok_lp_bound_and_i32_audit`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=convextok_lp_bound_and_i32_audit) | `tokenization` | Vocabulary compression and counter width | verified |
| [`loop_moe_router_specialization_vs_collapse`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=loop_moe_router_specialization_vs_collapse) | `routing` | Loop expert specialization | verified |
| [`loop_kv_augmentation_idempotence_and_cache_oracle`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=loop_kv_augmentation_idempotence_and_cache_oracle) | `oracles` | Loop cache augmentation oracle | verified |
| [`loop_residual_conditioning_and_depth_stability`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=loop_residual_conditioning_and_depth_stability) | `depth` | Loop residual conditioning | verified |
| [`mor_moe_joint_routing_and_fragmentation`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=mor_moe_joint_routing_and_fragmentation) | `routing` | Joint depth and expert routing | verified |
| [`sparse_moe_algorithmic_vs_executed_flops_audit`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=sparse_moe_algorithmic_vs_executed_flops_audit) | `compute` | Sparse expert cost accounting | verified |
| [`mla_qknorm_absorption_and_loop_count_params_oracle`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=mla_qknorm_absorption_and_loop_count_params_oracle) | `oracles` | Latent attention and depth oracles | verified |
| [`derf_vs_dyt_and_norm_jacobian_bounds`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=derf_vs_dyt_and_norm_jacobian_bounds) | `numerics` | Normalization Jacobian bounds | verified |
| [`dr_grpo_and_gmpo_variance_stability`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=dr_grpo_and_gmpo_variance_stability) | `rl` | Policy normalization and ratio variance | verified |
| [`precond_gdn_atk_eigenstability`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=precond_gdn_atk_eigenstability) | `numerics` | ATK preconditioning and parity | verified |
| [`momentum_deltanet_and_gka_parity`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=momentum_deltanet_and_gka_parity) | `numerics` | Momentum DeltaNet and GKA Chebyshev oracle | verified |
| [`stickbreaking_parallax_and_cla_kv`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=stickbreaking_parallax_and_cla_kv) | `kv_friendly` | Stick-breaking, Parallax, and KV sharing | verified |
| [`polar_express_vs_ns_and_psgd_shampoo`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=polar_express_vs_ns_and_psgd_shampoo) | `optimizer` | Polar Express, PSGD-Kron, and Shampoo | verified |
| [`doc_packing_and_kv_quant_fidelity`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=doc_packing_and_kv_quant_fidelity) | `causality` | Packed boundary isolation and KV quantization | verified |
| [`completep_and_posttrain_invariants`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=completep_and_posttrain_invariants) | `scaling` | CompleteP scaling and post-training invariants | verified |
| [`universal_scaling_collapse_and_extrapolation`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=universal_scaling_collapse_and_extrapolation) | `scaling` | Universal scaling collapse & forecast | verified |
| [`pion_isospectral_preservation_and_descent`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=pion_isospectral_preservation_and_descent) | `optimizer` | Pion isospectral Lie-algebra descent | verified |
| [`per_role_frobenius_norm_and_router_drift`](https://zaychikliu.github.io/tinyarch-lab/#ablations?lab=per_role_frobenius_norm_and_router_drift) | `diagnostics` | Per-role Frobenius norm & router drift | verified |
