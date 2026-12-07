---
title: 假设验证实验室（45 项）
description: 可由 CLI 单独触发并复现的 45 项控制变量验证实验。
---

所有实验均可在本地 CPU 秒级确定性复现（详见[交互实验室视图](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?sub=labs)）：

```bash
python3 -m tinyarch_lab conjectures --all
python3 -m tinyarch_lab conjectures --lab <lab_id>   # 使用下表“编号”单独运行某一项实验室
```

| 编号 | 分类 | 标题 | 结论 |
|---|---|---|---|
| [`gdn2_spectral_clamp_vs_jproj`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=gdn2_spectral_clamp_vs_jproj) | 数值稳定性 | GDN-2 谱收缩与写投影控制 | 已验证 |
| [`stiefel_analytic_msign_vs_lbfgs`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=stiefel_analytic_msign_vs_lbfgs) | 优化器 | Stiefel 流形解析切空间映射 | 已验证 |
| [`situ_glu_vs_swiglu_alignment`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=situ_glu_vs_swiglu_alignment) | 数值稳定性 | 对齐门控激活上界（SiTU-GLU vs SwiGLU） | 已验证 |
| [`moegate_renorm_and_scoring_rules`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=moegate_renorm_and_scoring_rules) | 路由机制 | MoE 门控归一化与严格真评分规则 | 已验证 |
| [`beta_householder_bf16_ceiling`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=beta_householder_bf16_ceiling) | 数值稳定性 | Householder 更新 beta=2 稳定性上限 | 已验证 |
| [`v_quant_mxfp8_causality_leak`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=v_quant_mxfp8_causality_leak) | 因果隔离 | 因果 V 向量量化与未来信息泄漏 | 已验证 |
| [`expert_choice_future_leakage_vs_dlm`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=expert_choice_future_leakage_vs_dlm) | 因果隔离 | Expert Choice 路由的因果边界 | 已验证 |
| [`attention_key_shift_invariance`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=attention_key_shift_invariance) | 数值稳定性 | 注意力 Key 平移不变性与守恒 | 已验证 |
| [`rope_slash_pattern_and_drope`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=rope_slash_pattern_and_drope) | 位置编码 | RoPE 对角斜线模式与 DroPE 动态丢弃 | 已验证 |
| [`shortconv_kv_alignment_and_dynamic`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=shortconv_kv_alignment_and_dynamic) | 记忆与卷积 | 短卷积 K/V 对齐与动态滤波 | 已验证 |
| [`ttt_mlp_layer1_fight`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=ttt_mlp_layer1_fight) | 记忆与卷积 | TTT-MLP 内循环首层适应冲突 | 已验证 |
| [`lact_dot_vs_squared_loss`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=lact_dot_vs_squared_loss) | 记忆与卷积 | LaCT 快权重内循环点积与 MSE 目标 | 已验证 |
| [`dlm_multiepoch_and_order_mixture`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=dlm_multiepoch_and_order_mixture) | 扩散语言模型 | 扩散语言模型多轮训练与揭示顺序混合似然 | 已验证 |
| [`rlvr_mismatch_tis_gspo_rzero`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=rlvr_mismatch_tis_gspo_rzero) | 强化学习 | RLVR 策略分布失配重要性校正 | 已验证 |
| [`sparse_rl_lora_bf16_vanishing_sr`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=sparse_rl_lora_bf16_vanishing_sr) | 精度与量化 | BF16 随机舍入与稀疏小更新留存 | 已验证 |
| [`hyperball_angular_lr_control`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=hyperball_angular_lr_control) | 优化器 | Hyperball 与 Muon 角学习率对齐控制 | 已验证 |
| [`muon_momentum_warmup_and_contra_soft`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=muon_momentum_warmup_and_contra_soft) | 优化器 | Muon 动量预热与谱调度 | 已验证 |
| [`rht_protected_moe_combine`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=rht_protected_moe_combine) | 精度与量化 | 随机 Hadamard 变换保护 MoE 专家归约 | 已验证 |
| [`neumann_flashbias_stochastic_spec_oracles`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=neumann_flashbias_stochastic_spec_oracles) | 参考基准校验 | Neumann 求逆、FlashBias 与随机解码参考基准 | 已验证 |
| [`engram_wd_phonebook_and_nc1_tracking`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=engram_wd_phonebook_and_nc1_tracking) | 记忆与卷积 | Engram 权重衰减侵蚀与奇偶状态跟踪 | 已验证 |
| [`fp4_tail_exposure_cdf_odo_and_cancellation`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=fp4_tail_exposure_cdf_odo_and_cancellation) | 精度与量化 | FP4 尾部损失暴露与反向传播相消 | 已验证 |
| [`swa_expert_collapse_sink_rescue`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=swa_expert_collapse_sink_rescue) | 路由机制 | 滑动窗口注意力与 Sink 汇聚路由析因 | 已验证 |
| [`hybrid_competing_learning`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=hybrid_competing_learning) | 混合架构 | 混合架构局部与全局分支竞争学习 | 已验证 |
| [`asymmetric_householder_2n_blowup`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=asymmetric_householder_2n_blowup) | 数值稳定性 | 非对称秩-1 递归状态指数放大 | 已验证 |
| [`stable_gdn2_sqrt_t_bound`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=stable_gdn2_sqrt_t_bound) | 数值稳定性 | Stable GDN-2 对称擦除与 O(√T) 状态界 | 已验证 |
| [`model_carving_vs_batch_early_exit`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=model_carving_vs_batch_early_exit) | 循环与深度 | 静态模型裁剪与批量提前退出利用率 | 已演示机制 |
| [`platos_key_procrustes_transfer`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=platos_key_procrustes_transfer) | 表示与对齐 | 正交特征空间 Procrustes 迁移对齐 | 已验证 |
| [`convextok_lp_bound_and_i32_audit`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=convextok_lp_bound_and_i32_audit) | 分词审计 | 凸分词压缩下界与 int64 计数器审计 | 已验证 |
| [`loop_moe_router_specialization_vs_collapse`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=loop_moe_router_specialization_vs_collapse) | 路由机制 | 循环 MoE 跨步路由专化与坍缩 | 已验证 |
| [`loop_kv_augmentation_idempotence_and_cache_oracle`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=loop_kv_augmentation_idempotence_and_cache_oracle) | 参考基准校验 | 循环 KV 缓存增广幂等性验证 | 已验证 |
| [`loop_residual_conditioning_and_depth_stability`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=loop_residual_conditioning_and_depth_stability) | 循环与深度 | 循环深度残差条件化与梯度稳定性 | 已验证 |
| [`mor_moe_joint_routing_and_fragmentation`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=mor_moe_joint_routing_and_fragmentation) | 路由机制 | MoR-MoE 联合深度与专家路由碎片化 | 已验证 |
| [`sparse_moe_algorithmic_vs_executed_flops_audit`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=sparse_moe_algorithmic_vs_executed_flops_audit) | 算力核算 | 稀疏 MoE 算法 FLOPs 与参考执行成本核算 | 已验证 |
| [`mla_qknorm_absorption_and_loop_count_params_oracle`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=mla_qknorm_absorption_and_loop_count_params_oracle) | 参考基准校验 | MLA 权重吸收语义与循环等效参数核算 | 已验证 |
| [`derf_vs_dyt_and_norm_jacobian_bounds`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=derf_vs_dyt_and_norm_jacobian_bounds) | 数值稳定性 | 归一化层（Derf/DyT）前向与雅可比范数界 | 已验证 |
| [`dr_grpo_and_gmpo_variance_stability`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=dr_grpo_and_gmpo_variance_stability) | 强化学习 | Dr GRPO 与 GMPO 策略归一化及比值方差 | 已验证 |
| [`precond_gdn_atk_eigenstability`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=precond_gdn_atk_eigenstability) | 数值稳定性 | Precond-GDN 对角 ATK 预条件特征稳定性 | 已验证 |
| [`momentum_deltanet_and_gka_parity`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=momentum_deltanet_and_gka_parity) | 数值稳定性 | Momentum DeltaNet 与 GKA Chebyshev 岭回归一致 | 已验证 |
| [`stickbreaking_parallax_and_cla_kv`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=stickbreaking_parallax_and_cla_kv) | KV 高效 | Stick-Breaking、Parallax 与 CLA/CED KV 共享 | 已验证 |
| [`polar_express_vs_ns_and_psgd_shampoo`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=polar_express_vs_ns_and_psgd_shampoo) | 优化器 | Polar Express、PSGD-Kron 与 Shampoo 正交优化 | 已验证 |
| [`doc_packing_and_kv_quant_fidelity`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=doc_packing_and_kv_quant_fidelity) | 因果隔离 | 文档打包边界隔离与 KV 缓存量化保真度 | 已验证 |
| [`completep_and_posttrain_invariants`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=completep_and_posttrain_invariants) | 规模扩展 | CompleteP 缩放与 DPO/SimPO/树验证不变量 | 已验证 |
| [`universal_scaling_collapse_and_extrapolation`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=universal_scaling_collapse_and_extrapolation) | 规模扩展 | 通用缩放律曲线坍缩与 20% 前缀终值预测 | 已验证 |
| [`pion_isospectral_preservation_and_descent`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=pion_isospectral_preservation_and_descent) | 优化器 | Pion 等谱李代数旋转保谱与局部下降 | 已验证 |
| [`per_role_frobenius_norm_and_router_drift`](https://zaychikliu.github.io/tinyarch-lab/?lang=zh#ablations?lab=per_role_frobenius_norm_and_router_drift) | 诊断遥测 | 分角色 Frobenius 范数锚点与路由漂移隔离 | 已验证 |
