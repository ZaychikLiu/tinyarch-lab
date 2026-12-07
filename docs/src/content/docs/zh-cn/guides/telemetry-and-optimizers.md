---
title: 健康遥测与已支持的优化器
description: 已支持的受控优化器、参数角色分组与 14 项连续内部健康监测信号。
---

## 支持的优化器（tinyarch_lab/optim/optimizers.py）

`build_optimizer` 支持 **41 个注册优化器**，且全部纳入 `OPTIMIZER_COST_KEYS` 算力核算模型：

- **一阶与自适应优化器**，`adamw`、`ademamix`、`adam_atan2`、`cautious_adamw`、`lion`、`schedule_free`、`galore_hybrid`；
- **正交化、Kronecker 与矩阵几何优化器**，`muon_hybrid`、`muon_clip`、`muonc`、`muonc_hybrid`、`cautious_muon`、`normuon_hybrid`、`contra_soft_muon`、`stiefel_muon`、`muont`、`adamt`、`muon_soda`、`hyperball_hybrid`、`sso_hybrid`、`soap_hybrid`、`dion_hybrid`、`mars_hybrid`、`polar_adamw`、`polar_express_hybrid`、`newton_muon`、`scion_hybrid`、`transport_muon`、`muonr_hybrid`、`echelon_hybrid`、`anvil_hybrid`、`streaming_muon`、`psgd_kron`、`kl_psgd`、`feature_newton_muon`、`shampoo_hybrid`、`conic_lifting`、`spectral_sphere_muon`、`row_spectral_muon`、`muonh`、`pion`。

`pion` 对 2D `matrix_muon` 权重使用左右反对称生成元（`m_out`、`m_in`）并结合 `exp` 或 `cayley` 回缩执行保谱正交等价更新（强制 `weight_decay = 0.0`）。`muonh` 在矩阵与向量参数组上应用保持 Frobenius 范数的 `MuonH` / `AdamH` 更新，并保持受保护嵌入/归一化/门控参数组互斥。`model.parameter_groups_by_role()` 严格保证矩阵正交更新仅作用于 2D 隐层投影权重，而 `norm_1d`、`gate_1d` 与 `memory_no_wd` 维持零权重衰减；`apply_qk_clip` 同时兼容标准线性投影与 BitNet 参数化三值层。

`anvil_hybrid` 混合快慢动量，经过 Frobenius 裕量归一化后执行六次 minimax 五次多项式映射，并按慢动量与权重是否同号决定谨慎衰减。`streaming_muon` 缓存右子空间，使用带偏移的 Cholesky QR（SCQR），检查失败时回退到标准 QR。两者均为受保护参数角色保留 AdamW。

Stiefel 解析函数通过 QR 将高矩阵的 skew-sign 运算缩到最多 `2m × 2m`，矩形结果不保证求解谱最速下降的对偶问题。对 `(m,n)=(out,in)` 权重，Moonlight 缩放为 `0.2 sqrt(max(m,n))`；本地 `spectral_mup` 包含官方版下限，使用 `sqrt(max(1,m/n))`。Adam 的等 beta 设置需要实验判断。epsilon 可忽略时，恒定正数梯度缩放在 beta 不相等时也会抵消，随时间变化的任意缩放则需要单独分析。公式与公开来源见[优化器机制及限制](../../methods/optimizers-and-precision/)。

## 训练期健康监测指标与尖刺归因（`tinyarch_lab/optim/telemetry.py`、`tinyarch_lab/optim/internal_medicine.py`、`tinyarch_lab/diagnostics/hooks.py`）

每个测量步记录 14 项核心健康遥测信号：涵盖 `grad_norm`、`lm_head_grad_norm`、`update_to_weight_rms`、`max_attn_logit`、`attn_entropy`、`hidden_rms_max`、`absmax_to_rms`、`moe_max_vio`、`moe_load_cv`、`moe_dead_frac`、`moe_tie_ratio`、`effective_rank`、`nll_p99` 以及自动异常报警标签 `alerts`。`InternalHealthMonitor` 同时记录按参数角色拆分的 Frobenius 范数与相对初始锚点的漂移（`weight_frobenius_total`、`weight_frobenius_by_role`、`weight_frobenius_init_by_role`、`weight_frobenius_delta_by_role`，覆盖 `matrix_muon`、`lm_head`、`norm_1d`、`gate_1d`、`embedding`、`router`、`moe_router`、`q_norm_k_norm` 与 `memory_no_wd`），并由 `normalized_weight_norm_trajectories` 与 `detect_role_norm_anomalies` 自动检出偏离正常轨迹的参数角色。`SpikeForensicsTracker` 结合裁剪前梯度（`pre_clip_grad_norm` / `pre_clip_role_stats`）与稳健 MAD Z 分数对异常尖刺进行自动归因（例如 `bad_batch_data_outlier`、`attention_logit_explosion` 或良性末期权重衰减 `benign_wd_end_of_training_grad_rise`）。

当 `collect_telemetry=True` 时，`tinyarch_lab/diagnostics/hooks.py` 中的只读前向探针会在不修改任何密封模型源码、且不破坏批处理 MoE 快路径的前提下采集逐层指标（`attn_q_rms`、`attn_k_rms`、`swiglu_absmax_to_rms`、`pre_norm_absmax_to_rms`、`mhc_doubly_stochastic_err`、`mhc_negative_entry_frac`、`attnres_depth_entropy`、`loop_delta_rel`、`a_log_max`、`a_log_min`、`a_log_horizon_max` 及线性门控/衰减投影极值 `beta_max`、`decay_near_one_frac`、`decay_near_zero_frac`）。`tinyarch_lab/optim/internal_medicine.py` 进一步提供有效词表轴上分离 FP32 原生平局与 BF16 舍入碰撞的 `compute_bf16_logit_tie_stats`、非对称 RTNE 权重粘滞探针 `compute_bf16_weight_sticking`、区分均匀单纯形与高斯方阵 MP 极限的 `compute_sv_entropy_diagnostics`、参数角色步动力学 `compute_role_step_dynamics`、按曝光窗口门控持久化死专家的 `compute_moe_load_health`、`compute_linear_recurrence_health` 以及 RLVR 无放回组合 `pass^k` 与 ESS 检查（`compute_rlvr_internal_medicine`）；GNS 在无效信噪比时严谨输出 `null` 与 `signal_to_noise_valid=false`。

## 多后端实验追踪与实配存证（`tinyarch_lab/runtime/tracking.py`）

在规范 JSONL（`MetricsLogger`）与 `provenance.json` 之外，`tinyarch_lab.train` 默认使用 `trackers="jsonl"`、`wandb_mode="disabled"` 与 `swanlab_mode="disabled"`，并支持通过 `--trackers`（可选 `jsonl,csv,tensorboard,wandb,swanlab` 组合）、`--wandb-mode`、`--swanlab-mode`、`--tracker-project` 与 `--run-name` 显式开启本地/离线多后端记录：

- **实际构造存证（`run_record.json`）**：在模型与优化器实际完成构造后记录真实参数量、`param_dtypes`、`optimizer_param_groups`、`batch_global`、`tokens_per_step`、`mixed_precision_active` 及脱敏启动参数。
- **零外部依赖本地落盘**：`CsvMetricsWriter`（`metrics.csv`，断点恢复时自动按步回卷）与纯 Python TFRecord+CRC32C 帧编码的 `PureTensorBoardWriter`（`trackers/tensorboard/events.out.tfevents.*`）无需额外安装重型依赖。
- **按需启用离线 W&B 与本地 SwanLab 并容错降级**：传入 `--trackers jsonl,csv,tensorboard,wandb,swanlab --wandb-mode offline --swanlab-mode local` 后，实验目录将写至 `<run_dir>/trackers/{wandb,swanlab}`（可供外部 GCS/对象存储脚本同步）；若运行环境缺少 SDK 或本地服务受限，会安全降级并记录至 `trackers_status.json` 而不中断训练，并在主节点退出或抢占收尾时统一刷盘关闭。
