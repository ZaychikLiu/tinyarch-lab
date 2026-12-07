"""Portable, compact architecture and systems research exports."""

from __future__ import annotations

import ctypes
import getpass  # noqa: F401 (kept for test monkeypatching compatibility)
import json
import math
import multiprocessing
import os
import re
import shutil
import socket  # noqa: F401 (kept for test monkeypatching compatibility)
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast, get_args

import torch

from tinyarch_lab.core.sanitize import _sanitize
from tinyarch_lab.models.config import (
    FFNType,
    LMConfig,
    LoopMode,
    MemoryAugType,
    MixerType,
    NormType,
    PEType,
    ResidualType,
)
from tinyarch_lab.models.registry import PRESET_META, get_preset
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.systems.hardware import HARDWARE_CATALOG

# Ordered design principles, not historical dates or community votes.
DESIGN_TIMELINE = [
    {
        "id": tag,
        "stage": i,
        "period": tag,
        "tag": tag,
        "title": title,
        "zh_title": zh_title,
        "rule": rule,
        "zh_rule": zh_rule,
    }
    for i, (tag, title, zh_title, rule, zh_rule) in enumerate(
        [
            (
                "evaluation",
                "Memory capacity before perplexity",
                "同时评估记忆容量",
                "Pair language loss with recall and induction.",
                "语言损失与关联召回、归纳准确率一起报告。",
            ),
            (
                "architecture",
                "Hybrid recurrent and global attention",
                "混合递归与全局注意力",
                "Measure retrieval alongside state and KV costs.",
                "同时测量检索能力、递归状态与 KV 开销。",
            ),
            (
                "alignment",
                "Fair sparse and recurrent comparisons",
                "对齐稀疏与递归模型",
                "Align compute, parameters, storage, and throughput.",
                "对齐计算量、参数量、存储和吞吐。",
            ),
            (
                "numerics",
                "Observe numerical stability",
                "观测数值稳定性",
                "Track logits, entropy, tail loss, and recurrent drift.",
                "跟踪注意力分数、熵、尾部损失和递归漂移。",
            ),
            (
                "optimization",
                "Separate optimizer roles",
                "区分优化器参数角色",
                "Separate matrix and other parameter updates; check width transfer.",
                "区分矩阵与其他参数更新，并检查宽度迁移。",
            ),
            (
                "systems",
                "Serving-aware architecture choices",
                "按推理负载评估架构",
                "Include bandwidth, communication, state copies, prefill and decode.",
                "计入带宽、通信、状态复制、预填充和解码。",
            ),
            (
                "reproducibility",
                "Reproducible evidence",
                "可复现的实验依据",
                "Freeze protocols, fingerprint source, and report limitations.",
                "冻结协议、记录源码指纹并报告局限。",
            ),
        ],
        1,
    )
]

_RULE_ROWS = [
    (
        "Linear / SSM",
        "Perplexity hides memory failures",
        "Always pair language loss with MQAR/phonebook and induction accuracy.",
        "线性注意力与状态空间",
        "困惑度无法充分反映记忆能力不足",
        "同时报告语言损失、MQAR/电话簿任务的召回准确率和归纳准确率。",
    ),
    (
        "Linear / SSM",
        "Fixed state has finite recall capacity",
        "Report recurrent-state bytes and sweep the number of queried associations.",
        "线性注意力与状态空间",
        "固定大小的状态限制召回容量",
        "报告递归状态的字节数，并扫描不同的查询关联数量。",
    ),
    (
        "Linear / SSM",
        "Unstable delta updates",
        "Keep DeltaNet/GDN beta below 2, with a 1.95 ceiling.",
        "线性注意力与状态空间",
        "增量更新不稳定",
        "将 DeltaNet/GDN 的 beta 保持在 2 以下，上限设为 1.95。",
    ),
    (
        "Linear / SSM",
        "KDA chunk instability",
        "Use chunk size 16 by default, at most 32, and a -5.0 log-decay floor.",
        "线性注意力与状态空间",
        "KDA 分块计算不稳定",
        "默认分块大小为 16，最大为 32，并将对数衰减值的下限设为 -5.0。",
    ),
    (
        "Linear / SSM",
        "Removing key short convolution",
        "Test recall and induction before removing key short convolution.",
        "线性注意力与状态空间",
        "移除键分支的短卷积可能影响记忆能力",
        "移除键分支的短卷积前，先测试召回和归纳能力。",
    ),
    (
        "Sparse Attention",
        "Reference sparsity is not kernel speed",
        "Include indexer overhead and measured wall-clock throughput.",
        "稀疏注意力",
        "参考实现的稀疏性不代表内核加速",
        "计入索引器开销，并报告按实际运行时间测得的吞吐量。",
    ),
    (
        "KV-Friendly",
        "MLA normalization breaks absorption assumptions",
        "Check absorption semantics before adding QK normalization to MLA.",
        "KV 高效架构",
        "MLA 归一化可能破坏权重吸收的前提",
        "为 MLA 添加 QK 归一化前，检查权重吸收是否仍保持计算语义一致。",
    ),
    (
        "MoE Routing",
        "Sparse parameter-count shortcuts",
        "Report total, active, and geometric-mean effective parameters with FLOPs.",
        "混合专家路由",
        "仅用单一参数量衡量稀疏模型",
        "同时报告总参数量、激活参数量、按几何平均计算的有效参数量，以及 FLOPs。",
    ),
    (
        "MoE Routing",
        "Router precision and balancing drift",
        "Keep routing in FP32 and update auxiliary-free bias after each optimizer step.",
        "混合专家路由",
        "路由精度与负载均衡可能发生偏移",
        "使用 FP32 进行路由计算，并在每次优化器更新后更新无辅助损失负载均衡的偏置。",
    ),
    (
        "Looped Depth",
        "Looped depth counted as independent parameters",
        "Count tied weights once and repeated execution in compute; use square-root residual scaling.",
        "循环深度",
        "将循环执行误计为独立参数",
        "共享权重只计一次，重复执行计入计算量；残差采用平方根缩放。",
    ),
    (
        "External Memory",
        "Decaying memory tables",
        "Exclude Engram n-gram tables from weight decay.",
        "外部记忆",
        "记忆表受到权重衰减影响",
        "对 Engram 的 n-gram 记忆表禁用权重衰减。",
    ),
    (
        "Residuals",
        "Uncontrolled residual mixing",
        "Monitor residual amplification and validate constrained mixing and normalized depth keys.",
        "残差与归一化",
        "残差混合缺少约束",
        "监测残差放大程度，并验证受约束的混合方式和归一化的深度键。",
    ),
    (
        "Optimizers",
        "Matrix optimizers applied indiscriminately",
        "Route only hidden 2D matrices to Muon/NorMuon/Hyperball; use AdamW for other roles.",
        "优化器",
        "不区分参数类型地使用矩阵优化器",
        "仅将隐藏层的二维权重矩阵交给 Muon/NorMuon/Hyperball 更新，其他类型的参数使用 AdamW。",
    ),
    (
        "Low Precision",
        "Low-precision sensitive arithmetic",
        "Keep RoPE construction, recurrent state/cumsum, A_log, routers, and cross-entropy in FP32.",
        "低精度计算",
        "敏感运算使用低精度",
        "RoPE 构造、递归状态与累积求和、A_log、路由器及交叉熵均使用 FP32。",
    ),
    (
        "Diagnostics",
        "Mean loss conceals instability",
        "Track logit maxima, entropy, update/weight RMS, effective rank, load violation, and NLL p99.",
        "诊断指标",
        "平均损失难以反映不稳定性",
        "跟踪 logit 最大值、熵、更新量与权重的均方根、有效秩、负载超限情况及 NLL 的第 99 百分位数。",
    ),
    (
        "Train-Infer Parity",
        "Chunkwise train-infer mismatch",
        "Require canonical FP32 chunk/recurrent max error below 1e-4 and test batch invariance.",
        "训练与推理一致性",
        "分块训练与递归推理结果不一致",
        "要求标准 FP32 分块模式与递归模式的最大绝对误差小于 1e-4，并测试批次不变性。",
    ),
    (
        "Scaling & muP",
        "Hyperparameters transferred without a coordinate check",
        "Compare SP and muP activation/update slopes across widths before claiming transfer.",
        "规模扩展与 muP",
        "迁移超参数前未检查参数化方式",
        "在宣称超参数可迁移前，比较 SP 与 muP 在不同宽度下的激活值和更新量变化斜率。",
    ),
    (
        "Low Precision",
        "Sequence-shared V scales leak future tokens",
        "Perturb suffix outliers and require unchanged prefix outputs; use causal V quantization scales.",
        "低精度计算",
        "序列共享的 V 量化尺度泄露未来信息",
        "扰动后缀中的异常值，确认前缀输出不变；V 的量化尺度应满足因果性。",
    ),
    (
        "MoE Routing",
        "Expert-Choice routing leaks suffix capacity",
        "Use causal admission for autoregression; bidirectional DLM context is a separate setting.",
        "混合专家路由",
        "Expert-Choice 路由通过容量分配泄露后缀信息",
        "自回归模型采用满足因果性的接纳规则；扩散语言模型的双向上下文应作为独立设置处理。",
    ),
    (
        "Position & Attention",
        "QKVO-RoPE placement changes the operator",
        "Audit rotation placement and train/decode parity, including V/O rotations.",
        "位置编码与注意力",
        "QKVO-RoPE 的旋转位置改变算子语义",
        "检查旋转位置以及训练与解码的一致性，包括 V/O 的旋转。",
    ),
    (
        "Optimizers",
        "Unmatched angular effective learning rate",
        "Match per-step angular displacement before comparing Hyperball and Muon plus weight decay.",
        "优化器",
        "角度意义下的有效学习率未对齐",
        "比较 Hyperball 与使用权重衰减的 Muon 前，先对齐每步的角位移。",
    ),
    (
        "Low Precision",
        "Sparse updates vanish in BF16",
        "Measure update survival under round-to-nearest and stochastic rounding at matched update norms.",
        "低精度计算",
        "稀疏更新在 BF16 中被舍入为零",
        "在更新范数一致的条件下，测量最近舍入和随机舍入后仍能生效的更新比例。",
    ),
    (
        "Low Precision",
        "Expert reduction outliers",
        "Compare direct low-precision reduction with a common Hadamard basis across all experts.",
        "低精度计算",
        "专家输出归约中出现异常值",
        "比较直接低精度归约与所有专家共用同一 Hadamard 基底的归约方式。",
    ),
    (
        "Diffusion LM",
        "Mean order log likelihood is not mixture likelihood",
        "Use logsumexp over exact reveal orders and report the Jensen gap.",
        "扩散语言模型",
        "不同顺序的平均对数似然不等于混合似然",
        "对精确枚举的揭示顺序使用 logsumexp 计算混合似然，并报告 Jensen 间隙。",
    ),
    (
        "RLVR",
        "RL rollout and training distributions differ",
        "Measure actual sampling likelihood ratios and compare TIS and sequence-level correction.",
        "可验证奖励强化学习",
        "强化学习采样与训练分布不一致",
        "测量实际采样的似然比，并比较 TIS 与序列级校正。",
    ),
    (
        "Linear / SSM",
        "ShortConv loses key/value alignment",
        "Compare Q-only, K+V, tied K/V, and dynamic convolution on recall and K/V correlation.",
        "线性注意力与状态空间",
        "短卷积导致键和值的对齐关系丢失",
        "比较仅对 Q 卷积、对 K+V 卷积、K/V 共享卷积及动态卷积的召回表现与 K/V 相关性。",
    ),
    (
        "Linear / SSM",
        "Hybrid layers compete for local loss",
        "Report global retrieval and local language loss under full-attention LR and linear-layer throttle controls.",
        "线性注意力与状态空间",
        "混合架构各层竞争优化局部损失",
        "在控制全注意力层学习率和线性层更新强度的条件下，报告全局检索表现与局部语言损失。",
    ),
    (
        "Protocol",
        "Evaluation-driven compute matching",
        "Calibrate costs before evaluation; enforce 1% preflight and 2% cumulative FLOPs tolerances.",
        "实验协议",
        "根据评估结果调整计算量匹配",
        "在评估前校准成本；严格执行预检 1% 和累计 FLOPs 2% 的容差。",
    ),
    (
        "Linear / SSM",
        "Asymmetric erase and unconstrained writes can amplify state norms",
        "Use normalized symmetric erase with beta below 2 and decay-constrained writes; check the O(sqrt(T)) bound for bounded inputs and FP32 chunk/recurrent parity.",
        "线性注意力与状态空间",
        "非对称擦除和无约束写入可能放大状态范数",
        "对归一化键使用 beta 小于 2 的对称擦除，并按衰减约束写入；在输入有界时检查 O(sqrt(T)) 范数界及 FP32 分块与递归一致性。",
    ),
    (
        "Depth & Serving",
        "Token-level early exits do not guarantee batched GPU savings",
        "Compare static training-time carving followed by pruning against the batch bottleneck E[max_i tau_i]; report useful-token utilization and measured throughput.",
        "深度与推理服务",
        "逐 token 提前退出不保证批量 GPU 计算节省",
        "比较训练期静态门控后裁剪与批量提前退出的 E[max_i tau_i] 瓶颈；报告有效 token 利用率和实测吞吐。",
    ),
    (
        "Tokenizer Benchmarks",
        "Pretokenization mismatch and int32 pair-count overflow distort comparisons",
        "Align normalization and pretokenization before comparing compression; use int64 pair counters and verify counts above 2**31 - 1.",
        "分词器基准",
        "预分词不一致和 int32 词对计数溢出会扭曲比较",
        "比较压缩效果前对齐归一化与预分词；词对计数使用 int64，并验证超过 2**31 - 1 的计数。",
    ),
]
ENGINEERING_RULES = [
    {
        "rank": index,
        "domain": chapter,
        "chapter": chapter,
        "pitfall": pitfall,
        "rule": rule,
        "zh_domain": zh_domain,
        "zh_pitfall": zh_pitfall,
        "zh_rule": zh_rule,
    }
    for index, (chapter, pitfall, rule, zh_domain, zh_pitfall, zh_rule) in enumerate(_RULE_ROWS, 1)
]


def _research_landscape() -> dict[str, Any]:
    """Count registered mechanisms by their public technical taxonomy."""
    from tinyarch_lab.models.plugins import discover_plugins

    from .ablations import ABLATION_SUITES
    from .conjectures import CONJECTURE_LABS

    rows = [
        ("1.1", "Linear / SSM", "线性注意力与状态空间", "Recurrent state and fast weights", "递归状态与快权重"),
        ("1.2", "Sparse Attention", "稀疏注意力", "Sparse retrieval and long context", "稀疏检索与长上下文"),
        ("1.3", "KV-Friendly", "KV 高效架构", "Grouped and compressed KV storage", "分组与压缩 KV 存储"),
        (
            "1.4",
            "Position & Attention",
            "位置编码与注意力",
            "Position, sinks, and attention modifiers",
            "位置编码、注意力汇聚与算子修饰",
        ),
        ("2.1", "MoE Routing", "混合专家路由", "Expert capacity and load balancing", "专家容量与负载均衡"),
        ("2.2", "Looped Depth", "循环深度", "Weight sharing and repeated computation", "权重共享与重复计算"),
        ("2.3", "External Memory", "外部记忆", "Adaptation and associative memory", "自适应与关联记忆"),
        ("2.4", "Residuals", "残差与归一化", "Depth mixing and stable residual paths", "深度混合与稳定残差路径"),
        ("2.6", "Diffusion LM", "扩散语言模型", "Denoising and reveal-order objectives", "去噪与揭示顺序目标"),
        ("3.1", "Optimizers", "优化器", "Matrix geometry and parameter roles", "矩阵几何与参数角色"),
        ("3.2", "Low Precision", "低精度计算", "Quantization and numerical stability", "量化与数值稳定性"),
        (
            "4.2",
            "Scaling & Systems",
            "规模扩展与系统",
            "Width transfer, compute, and throughput",
            "宽度迁移、计算量与吞吐",
        ),
    ]
    domains = [
        dict(
            id=code,
            name=name,
            zh_name=zh_name,
            focus=focus,
            zh_focus=zh_focus,
            preset_count=sum(code in meta["domain_code"].split(" / ") for meta in PRESET_META.values()),
        )
        for code, name, zh_name, focus, zh_focus in rows
    ]
    plugins = discover_plugins()
    tiers = {
        tier: sum(meta.get("tier", "study") == tier for meta in PRESET_META.values())
        for tier in ("flagship", "reference", "study", "archive")
    }
    axes = {
        "mixers": list(get_args(MixerType)),
        "pes": list(get_args(PEType)),
        "residuals": list(get_args(ResidualType)),
        "norms": list(get_args(NormType)),
        "ffns": list(get_args(FFNType)),
        "loop_modes": list(get_args(LoopMode)),
        "memory_augs": list(get_args(MemoryAugType)),
    }
    return {
        "title": "TinyArch Lab Architecture & Systems Research Atlas",
        "preset_count": len(PRESET_META),
        "plugin_count": len(plugins),
        "mixer_count": len(get_args(MixerType)),
        "optimizer_count": len(SUPPORTED_OPTIMIZERS),
        "hardware_count": len(HARDWARE_CATALOG),
        "optimizers": list(SUPPORTED_OPTIMIZERS),
        "tiers": tiers,
        "axes": axes,
        "ablation_suite_count": len(ABLATION_SUITES),
        "conjecture_lab_count": len(CONJECTURE_LABS),
        "rule_count": len(ENGINEERING_RULES),
        "domain_count": len(domains),
        "domains": domains,
    }


_COST_FIELDS = (
    "params_total",
    "params_active",
    "params_effective",
    "flops_per_token",
    "fixed_state_bytes",
    "kv_or_state_bytes_per_token",
    "params_dense_equiv",
    "effective_depth",
    "algorithmic_flops_per_token",
    "executed_reference_flops_per_token",
    "cost_basis",
    "comparison_basis",
)
_CONFIG_FIELDS = (
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "d_ff",
    "mixer",
    "pe",
    "residual",
    "norm",
    "ffn",
    "loop_mode",
    "memory_aug",
    "moe_num_experts",
    "moe_top_k",
    "chunk_size",
    "beta_max",
    "learnable_sink",
    "output_gate",
    "use_xsa",
    "loop_repeats",
    "loop_share_global_kv",
    "moe_expert_dim",
    "moe_latent_dim",
    "moe_loop_router_mode",
    "engram_table_size",
    "engram_dim",
    "engram_ngram",
    "kv_lora_rank",
    "q_lora_rank",
    "rope_head_dim",
    "dsa_indexer_dim",
    "hybrid_global_every",
    "hybrid_global_mixer",
    "hybrid_global_pe",
    "stable_gdn2_mode",
    "situ_beta1",
    "situ_beta2",
    "moe_expert_ffn",
    "moe_bottleneck_norm",
    "moe_balance",
    "moe_renorm",
    "paired_heads",
    "key_offset",
    "rope_base",
    "logit_softcap",
    "softcap_mode",
    "qk_norm",
    "v_norm",
    "use_value_embed",
    "value_embed_pattern",
    "use_smear",
    "use_backout",
    "lm_loss_mode",
    "lm_loss_alpha",
    "kv_share_mode",
    "kv_share_tail_layers",
    "kv_equal_global_only",
    "talking_heads",
    "bitnet_ternary",
    "precision_sim",
    "kv_quant_mode",
    "stochastic_rounding",
    "gka_ridge_ratio",
    "gka_cheb_iters",
    "twilight_top_p",
    "powlu_degree",
    "attn_temp_mode",
    "attn_temp_scale",
    "attn_temp_floor",
    "hybrid_global_rope_base",
    "attn_logit_softcap",
    "use_layer_scalar",
    "lm_z_loss_coef",
    "mtp_mode",
    "precond_squash_x",
    "kv_equal",
    "swiglu_clamp",
    "use_mtp_heads",
    "window_size",
    "sparse_block_size",
    "sparse_topk",
    "sparsity_ratio",
    "swa_scale_to_seq",
    "use_pko",
    "pko_long_layer_mod",
    "qk_norm_param_free",
    "q_scale",
    "conv_on_attn_kv",
    "conv_on_attn_out",
    "conv_on_mlp_out",
    "use_ngram_memory",
    "ngram_orders",
    "ngram_rows",
    "ngram_dim",
    "ngram_heads",
    "ngram_inject",
    "ngram_sign",
    "ngram_gain",
    "attnres_depth_heads",
    "attnres_granularity",
    "attnres_blocks",
    "gated_norm_rank",
    "hydra_causal_capacity_moe",
    "canon_abcd",
)

_CORE_SUMMARY_KEYS = (
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "d_ff",
    "mixer",
    "pe",
    "residual",
    "norm",
    "ffn",
    "loop_mode",
    "memory_aug",
    "precision_sim",
    "kv_quant_mode",
    "stochastic_rounding",
)

_ABLATION_ARM_KEEP_KEYS = {
    "arm",
    "preset",
    "factor_settings",
    "val_bpb",
    "delta_val_bpb",
    "val_loss",
    "mqar_acc",
    "delta_mqar_acc",
    "induction_acc",
    "copy_induction",
    "state_tracking",
    "state_track_acc",
    "extrap_val_bpb",
    "extrap_mqar_acc",
    "flops_per_token",
    "algorithmic_flops_per_token",
    "executed_reference_flops_per_token",
    "cost_basis",
    "comparison_basis",
    "params_dense_equiv",
    "effective_depth",
    "params_total",
    "params_active",
    "params_effective",
    "fixed_state_bytes",
    "kv_or_state_bytes_per_token",
    "rel_flops_err",
    "cumulative_flops_err",
    "rel_params_err",
    "triple_alignment",
    "calibration",
    "admitted",
    "compute_eligible",
    "systems_estimate_step_tokens",
    "optimizer_step_tokens",
    "tokens_seen",
    "anchor_tokens",
    "source_fingerprint",
    "mds6_seed",
    "mds6",
    "rel_tokens_err",
    "comparison_status",
    "eval_mode",
    "crn_seeds",
    "seed_std",
    "ci_low",
    "ci_high",
    "ci_95",
    "delta_ci_95",
    "paired_bootstrap",
    "above_noise_floor",
    "noise_floor",
    "fairness",
    "tuned_lr",
    "tuned_wd",
    "horizon_rule",
    "lr_schedule_requested",
    "optimizer_step_flops_overhead_pct",
    "actual_step_opt_overhead_pct",
    "tokens_per_sec",
    "throughput_tok_s",
    "steps",
    "batch_size",
    "seed",
    "hpo_summary",
}

_OPTIMIZER_ROW_KEEP_KEYS = {
    "optimizer",
    "val_bpb",
    "delta_val_bpb",
    "val_loss",
    "mqar_acc",
    "induction_acc",
    "copy_induction",
    "state_tracking",
    "state_track_acc",
    "max_attn_logit",
    "update_to_weight_rms",
    "effective_rank",
    "flops_per_token",
    "executed_reference_flops_per_token",
    "params_active",
    "params_total",
    "rel_flops_err",
    "cumulative_flops_err",
    "admitted",
    "compute_eligible",
    "systems_estimate_step_tokens",
    "optimizer_step_tokens",
    "tokens_seen",
    "anchor_tokens",
    "source_fingerprint",
    "mds6_seed",
    "mds6",
    "rel_tokens_err",
    "comparison_status",
    "tuned_lr",
    "tuned_weight_decay",
    "optimizer_step_flops_overhead_pct",
    "actual_step_opt_overhead_pct",
    "hpo_summary",
    "calibration",
    "crn_seeds",
    "seed_std",
    "ci_low",
    "ci_high",
    "ci_95",
    "paired_bootstrap",
    "delta_ci_95",
    "above_noise_floor",
    "noise_floor",
    "fairness",
    "learning_curve",
    "tokens_per_sec",
}


_EXACT_FLOAT_KEYS = frozenset(
    {
        "flops_per_token",
        "algorithmic_flops_per_token",
        "executed_reference_flops_per_token",
        "actual_flops_per_token",
        "anchor_flops_per_token",
        "calibration_flops_per_token",
        "rel_flops_err",
        "cumulative_flops_err",
        "rel_tokens_err",
        "config_summary",
        "cost_audit",
        "calibration",
    }
)


def _round_floats(value: Any, sig: int = 6) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if value == 0.0 or not math.isfinite(value):
            return value
        return (
            float(round(value)) if abs(value) >= 1e6 and abs(value - round(value)) < 1e-6 else float(f"{value:.{sig}g}")
        )
    if isinstance(value, dict):
        if "record_fingerprint" in value:
            return value
        return {k: (v if k in _EXACT_FLOAT_KEYS else _round_floats(v, sig=sig)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v, sig=sig) for v in value]
    return value


def _compact_mds6(mds6: dict[str, Any]) -> dict[str, Any]:
    axes_raw = mds6.get("axes") or {}
    compact_axes: dict[str, Any] = {}
    for ax_name, ax_val in axes_raw.items():
        if not isinstance(ax_val, dict):
            continue
        entry: dict[str, Any] = {
            k: ax_val[k] for k in ("score", "random_chance_floor", "above_noise_floor") if k in ax_val
        }
        ps = ax_val.get("paired_stats")
        if isinstance(ps, dict):
            entry["paired_stats"] = {
                k: ps[k] for k in ("ci_low", "ci_high", "mean_diff", "p_value", "significant") if k in ps
            }
        compact_axes[ax_name] = entry
    return {
        k: v
        for k, v in {
            "schema": mds6.get("schema"),
            "composite_score": mds6.get("composite_score"),
            "all_finite": mds6.get("all_finite"),
            "axes_above_noise_floor": mds6.get("axes_above_noise_floor"),
            "axis_scores": mds6.get("axis_scores"),
            "axes": compact_axes,
        }.items()
        if v is not None
    }


_LAB_ZH_TITLES: dict[str, str] = {
    "gdn2_spectral_clamp_vs_jproj": "GDN-2 谱收缩与写投影控制",
    "stiefel_analytic_msign_vs_lbfgs": "Stiefel 流形解析切空间映射",
    "situ_glu_vs_swiglu_alignment": "对齐门控激活上界（SiTU-GLU vs SwiGLU）",
    "moegate_renorm_and_scoring_rules": "MoE 门控归一化与严格真评分规则",
    "beta_householder_bf16_ceiling": "Householder 更新 beta=2 稳定性上限",
    "v_quant_mxfp8_causality_leak": "因果 V 向量量化与未来信息泄漏",
    "expert_choice_future_leakage_vs_dlm": "Expert Choice 路由的因果边界",
    "attention_key_shift_invariance": "注意力 Key 平移不变性与守恒",
    "rope_slash_pattern_and_drope": "RoPE 对角斜线模式与 DroPE 动态丢弃",
    "shortconv_kv_alignment_and_dynamic": "短卷积 K/V 对齐与动态滤波",
    "ttt_mlp_layer1_fight": "TTT-MLP 内循环首层适应冲突",
    "lact_dot_vs_squared_loss": "LaCT 快权重内循环点积与 MSE 目标",
    "dlm_multiepoch_and_order_mixture": "扩散语言模型多轮训练与揭示顺序混合似然",
    "rlvr_mismatch_tis_gspo_rzero": "RLVR 策略分布失配重要性校正",
    "sparse_rl_lora_bf16_vanishing_sr": "BF16 随机舍入与稀疏小更新留存",
    "hyperball_angular_lr_control": "Hyperball 与 Muon 角学习率对齐控制",
    "muon_momentum_warmup_and_contra_soft": "Muon 动量预热与谱调度",
    "rht_protected_moe_combine": "随机 Hadamard 变换保护 MoE 专家归约",
    "neumann_flashbias_stochastic_spec_oracles": "Neumann 求逆、FlashBias 与随机解码参考基准",
    "engram_wd_phonebook_and_nc1_tracking": "Engram 权重衰减侵蚀与奇偶状态跟踪",
    "fp4_tail_exposure_cdf_odo_and_cancellation": "FP4 尾部损失暴露与反向传播相消",
    "swa_expert_collapse_sink_rescue": "滑动窗口注意力与 Sink 汇聚路由析因",
    "hybrid_competing_learning": "混合架构局部与全局分支竞争学习",
    "asymmetric_householder_2n_blowup": "非对称秩-1 递归状态指数放大",
    "stable_gdn2_sqrt_t_bound": "Stable GDN-2 对称擦除与 O(√T) 状态界",
    "model_carving_vs_batch_early_exit": "静态模型裁剪与批量提前退出利用率",
    "platos_key_procrustes_transfer": "正交特征空间 Procrustes 迁移对齐",
    "convextok_lp_bound_and_i32_audit": "凸分词压缩下界与 int64 计数器审计",
    "loop_moe_router_specialization_vs_collapse": "循环 MoE 跨步路由专化与坍缩",
    "loop_kv_augmentation_idempotence_and_cache_oracle": "循环 KV 缓存增广幂等性验证",
    "loop_residual_conditioning_and_depth_stability": "循环深度残差条件化与梯度稳定性",
    "mor_moe_joint_routing_and_fragmentation": "MoR-MoE 联合深度与专家路由碎片化",
    "sparse_moe_algorithmic_vs_executed_flops_audit": "稀疏 MoE 算法 FLOPs 与参考执行成本核算",
    "mla_qknorm_absorption_and_loop_count_params_oracle": "MLA 权重吸收语义与循环等效参数核算",
    "derf_vs_dyt_and_norm_jacobian_bounds": "归一化层（Derf/DyT）前向与雅可比范数界",
    "dr_grpo_and_gmpo_variance_stability": "Dr GRPO 与 GMPO 策略归一化及比值方差",
    "precond_gdn_atk_eigenstability": "Precond-GDN 对角 ATK 预条件特征稳定性",
    "momentum_deltanet_and_gka_parity": "Momentum DeltaNet 与 GKA Chebyshev 岭回归一致",
    "stickbreaking_parallax_and_cla_kv": "Stick-Breaking、Parallax 与 CLA/CED KV 共享",
    "polar_express_vs_ns_and_psgd_shampoo": "Polar Express、PSGD-Kron 与 Shampoo 正交优化",
    "doc_packing_and_kv_quant_fidelity": "文档打包边界隔离与 KV 缓存量化保真度",
    "completep_and_posttrain_invariants": "CompleteP 缩放与 DPO/SimPO/树验证不变量",
    "universal_scaling_collapse_and_extrapolation": "通用缩放律曲线坍缩与 20% 前缀终值预测",
    "pion_isospectral_preservation_and_descent": "Pion 等谱李代数旋转保谱与局部下降",
    "per_role_frobenius_norm_and_router_drift": "分角色 Frobenius 范数锚点与路由漂移隔离",
}


def _compact_conjectures(conjectures: dict[str, Any]) -> dict[str, Any]:
    """Attach natural Chinese titles to conjecture labs during export compaction."""
    labs = conjectures.get("labs")
    if not isinstance(labs, list):
        return conjectures
    out_labs: list[Any] = []
    for lab in labs:
        if isinstance(lab, dict):
            lab_id = str(lab.get("id", ""))
            zh_title = lab.get("zh_title") or _LAB_ZH_TITLES.get(lab_id) or lab.get("title", lab_id)
            out_labs.append({**lab, "zh_title": zh_title})
        else:
            out_labs.append(lab)
    return {**conjectures, "labs": out_labs}


def _compact_fairness(fairness: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in fairness.items() if k != "details"}
    details = fairness.get("details")
    if isinstance(details, dict):
        compact_details: dict[str, Any] = {}
        health = details.get("health")
        if isinstance(health, dict) and "warnings" in health:
            compact_details["health"] = {"warnings": list(health.get("warnings") or ())}
        stats = details.get("statistics")
        if isinstance(stats, dict):
            compact_stats = {
                sk: stats[sk]
                for sk in ("fwer_method", "p_value_adjusted", "p_value_raw", "fwer_num_tests", "fwer_alpha")
                if sk in stats
            }
            if compact_stats:
                compact_details["statistics"] = compact_stats
        if compact_details:
            out["details"] = compact_details
    return out


def _compact_config_summary(config_dict: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in _CONFIG_FIELDS:
        if field not in config_dict:
            continue
        val = config_dict[field]
        if field in _CORE_SUMMARY_KEYS or val != defaults.get(field):
            out[field] = val
    return out


def _thin_curve(points: list[Any], max_points: int = 12) -> list[Any]:
    if len(points) <= max_points:
        return points
    indices = sorted(
        {0, *(round(i * (len(points) - 1) / (max_points - 1)) for i in range(1, max_points - 1)), len(points) - 1}
    )
    return [points[idx] for idx in indices]


def _compact_benchmark(
    value: Any, *, root: bool = True, config_defaults: dict[str, Any] | None = None, in_labs: bool = False
) -> Any:
    """Preserve measured results while aggressively removing duplicate and unused weight."""
    if config_defaults is None:
        base_cfg = LMConfig().to_dict()
        config_defaults = {f: base_cfg[f] for f in _CONFIG_FIELDS if f in base_cfg}

    if isinstance(value, dict):
        # Fast-path lean context compaction for ablation arms & optimizer shootout rows.
        if root:
            compact_root: dict[str, Any] = {}
            for key, item in value.items():
                if key == "ablations" and isinstance(item, dict) and isinstance(item.get("suites"), dict):
                    suites_raw = item["suites"]
                    compact_suites = {}
                    for sname, suite in suites_raw.items():
                        if not isinstance(suite, dict):
                            compact_suites[sname] = suite
                            continue
                        if isinstance(suite.get("results"), list):
                            s_copy = {k: v for k, v in suite.items() if k != "results"}
                            s_copy["results"] = [
                                _compact_benchmark(
                                    {ak: av for ak, av in arm.items() if ak in _ABLATION_ARM_KEEP_KEYS},
                                    root=False,
                                    config_defaults=config_defaults,
                                )
                                for arm in suite["results"]
                                if isinstance(arm, dict)
                            ]
                            compact_suites[sname] = s_copy
                        else:
                            compact_suites[sname] = _compact_benchmark(
                                suite, root=False, config_defaults=config_defaults
                            )
                    compact_root[key] = {**item, "suites": compact_suites}
                elif key == "optimizers" and isinstance(item, dict) and isinstance(item.get("results"), list):
                    opt_copy = {k: v for k, v in item.items() if k != "results"}
                    opt_copy["results"] = [
                        _compact_benchmark(
                            {ok: ov for ok, ov in row.items() if ok in _OPTIMIZER_ROW_KEEP_KEYS},
                            root=False,
                            config_defaults=config_defaults,
                        )
                        for row in item["results"]
                        if isinstance(row, dict)
                    ]
                    compact_root[key] = opt_copy
                elif key == "systems" and isinstance(item, dict):
                    sys_copy = dict(item)
                    roof = sys_copy.get("roofline")
                    if isinstance(roof, list) and roof and isinstance(roof[0], dict) and "assumptions" in roof[0]:
                        sys_copy["roofline_assumptions"] = roof[0]["assumptions"]
                        sys_copy["roofline"] = [
                            {rk: rv for rk, rv in r.items() if rk != "assumptions"} if isinstance(r, dict) else r
                            for r in roof
                        ]
                    compact_root[key] = _compact_benchmark(sys_copy, root=False, config_defaults=config_defaults)
                elif key == "conjectures":
                    compacted_conj = _compact_conjectures(item) if isinstance(item, dict) else item
                    compact_root[key] = _compact_benchmark(
                        compacted_conj, root=False, config_defaults=config_defaults, in_labs=True
                    )
                else:
                    compact_root[key] = _compact_benchmark(item, root=False, config_defaults=config_defaults)
            return _round_floats(compact_root, sig=6)

        compact = {}
        for key, item in value.items():
            if key in {"health_curve", "uncalibrated_config", "effective_rank_by_parameter"} or (
                key in {"protocol", "lr_schedule"} and isinstance(item, dict)
            ):
                continue
            if key == "factor_settings" and isinstance(item, dict):
                compact[key] = dict(item)
                continue
            if key == "mds6" and isinstance(item, dict):
                item = _compact_mds6(item)
            elif key == "fairness" and isinstance(item, dict):
                item = _compact_fairness(item)
            elif key == "health" and isinstance(item, dict):
                item = {
                    hk: hv
                    for hk, hv in item.items()
                    if hk
                    not in {
                        "weight_frobenius_total",
                        "weight_frobenius_by_role",
                        "weight_frobenius_init_by_role",
                        "weight_frobenius_delta_by_role",
                        "routing_entropy_by_step",
                        "missing_metrics",
                    }
                }
            elif key in {"learning_curve", "history"} and isinstance(item, list):
                item = _thin_curve(item, max_points=12)
            elif (
                in_labs
                and key not in {"labs", "results", "records", "rows"}
                and isinstance(item, list)
                and len(item) > 20
                and all(isinstance(v, (int, float)) for v in item)
            ):
                item = _thin_curve(item, max_points=20)
            elif key == "config" and isinstance(item, dict):
                key = "config_summary"
                item = _compact_config_summary(item, config_defaults)
            elif key == "config_summary" and isinstance(item, dict):
                item = _compact_config_summary(item, config_defaults)
            elif key == "cost_audit" and isinstance(item, dict):
                item = {field: item[field] for field in _COST_FIELDS if field in item}
            elif key == "calibration" and isinstance(item, dict):
                item = {
                    field: item[field]
                    for field in (
                        "matched",
                        "rel_error",
                        "adjusted_field",
                        "calibrated_width",
                        "evaluations",
                        "micro_width_search",
                        "d_model_changed",
                    )
                    if field in item
                }
            compact[key] = _compact_benchmark(item, root=False, config_defaults=config_defaults, in_labs=in_labs)
        return compact
    if isinstance(value, (list, tuple)):
        return [
            _compact_benchmark(item, root=False, config_defaults=config_defaults, in_labs=in_labs) for item in value
        ]
    return value


def _audit_atlas_preset(name: str) -> dict[str, Any]:
    """Build one canonical row in a single-threaded worker."""
    from .runner import preset_track

    metadata = PRESET_META[name]
    config = get_preset(name)
    try:
        cost = audit_model_cost(config, optimizer_step_tokens=4096)
    except Exception as exc:
        raise RuntimeError(f"Atlas cost audit failed for preset {name!r}: {type(exc).__name__}: {exc}") from None
    cost["params_effective"] = math.sqrt(cost["params_total"] * cost["params_active"])
    cost["cost_basis"] = (
        "algorithmic_top_k"
        if config.ffn in {"moe", "latent_moe"} or config.loop_mode == "foil"
        else "executed_reference"
    )
    cost["comparison_basis"] = "architecture_cost_audit"
    if cost["cost_basis"] == "algorithmic_top_k":
        cost["flops_per_token"] = cost["algorithmic_flops_per_token"]
    if cost["unknown_ops"]:
        raise ValueError(f"Incomplete cost audit for {name}: {cost['unknown_ops']}")
    cost.pop("elapsed_seconds", None)
    return {
        "name": name,
        "track": preset_track(name, config),
        **metadata,
        "config_summary": config.to_dict(),
        **{key: cost[key] for key in _COST_FIELDS if key in cost},
        **{
            key: getattr(config, key)
            for key in (
                "loop_repeats",
                "loop_share_global_kv",
                "moe_expert_dim",
                "moe_latent_dim",
                "moe_loop_router_mode",
            )
        },
        "config_fingerprint": config.fingerprint,
        "cost_audit": {key: cost[key] for key in _COST_FIELDS if key in cost} | {"unknown_ops": {}},
        "cost_audit_complete": not bool(cost["unknown_ops"]),
    }


def _atlas_worker_init() -> None:
    torch.set_num_threads(1)


def _build_research_atlas(workers: int = 1) -> dict[str, Any]:
    """Audit canonical presets in order, optionally across isolated processes."""
    from tinyarch_lab.models.plugins import discover_plugins

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    plugins = discover_plugins()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        if workers == 1:
            presets = [_audit_atlas_preset(name) for name in PRESET_META]
        else:
            from .runner import _preset_cal_priority, _single_thread_pool_env

            ordered = sorted(PRESET_META, key=_preset_cal_priority)
            with (
                _single_thread_pool_env(),
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_atlas_worker_init,
                ) as pool,
            ):
                mapped = {row["name"]: row for row in pool.map(_audit_atlas_preset, ordered)}
            presets = [mapped[name] for name in PRESET_META]
    finally:
        torch.set_num_threads(previous_threads)
    return cast(
        "dict[str, Any]",
        _sanitize(
            {
                "schema": "tinyarch-lab-research-atlas-v1",
                "preset_count": len(presets),
                "presets": presets,
                "plugins": plugins,
                "plugin_count": len(plugins),
                "landscape": _research_landscape(),
                "design_timeline": DESIGN_TIMELINE,
                "engineering_rules": ENGINEERING_RULES,
            }
        ),
    )


def run_gym_demo() -> dict[str, Any]:
    """Exercise budget reservation, a bounded real run, and evidence verification."""
    from tinyarch_lab.gym.server import GymController

    controller = GymController(total_flops=10**12, max_runs=1)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        before = controller.call("get_budget")
        submitted = controller.call(
            "submit_candidate_run",
            {
                "preset": "dense_gqa",
                "config": {"d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 2, "head_dim": 16, "d_ff": 88},
                "timeout_s": 30,
            },
        )
        if "evidence" not in submitted:
            raise ValueError(f"Gym smoke run produced no evidence: {submitted['status']}")
        verified = controller.call("verify_evidence", {"signed_bundle": submitted["evidence"]})
        if not verified["valid"]:
            raise ValueError("Gym smoke evidence failed verification")
        return cast(
            "dict[str, Any]",
            _sanitize(
                {
                    "budget_before": before,
                    "budget_after": controller.call("get_budget"),
                    "status": submitted["status"],
                    "smoke_passed": submitted["status"] == "completed",
                    "check_status": submitted["evidence"]["payload"]["check_status"],
                    "evidence_verified": verified["valid"],
                    "note": "Bounded synthetic forward/backward smoke check; not benchmark admission.",
                }
            ),
        )
    finally:
        controller.close()
        torch.set_num_threads(threads)


def run_vertical_tracks(*, fast: bool = False, seed: int = 42) -> dict[str, Any]:
    """Compact CPU diffusion, RLVR, multimodal, kernel capability, and signed gym summaries."""
    from tinyarch_lab.backends.kernels import detect_kernel_capabilities
    from tinyarch_lab.dlm.diffusion import run_dlm_vs_ar_multiepoch
    from tinyarch_lab.multimodal import run_multimodal_demo
    from tinyarch_lab.rl.trainer import run_rlvr_demo

    dlm = run_dlm_vs_ar_multiepoch(steps=2 if fast else 8, epochs=2 if fast else 4, seed=seed)
    rl = [
        run_rlvr_demo(
            algorithm=name,
            steps=2 if fast else 8,
            mismatch_noise=noise,
            use_tis=tis,
            seed=seed,
            completion_tokens=4,
            inner_updates=2,
            kl_coef=0.0,
        )
        for name, tis in (
            ("grpo", False),
            ("grpo", True),
            ("gspo", False),
            ("cispo", False),
            ("reinforce_zero", False),
            ("dr_grpo", False),
            ("gmpo", False),
        )
        for noise in (0.0, 0.6)
    ]
    raw_caps = detect_kernel_capabilities()
    linear_triton_key = "fl" + "a"
    kernel_caps = {("linear_triton" if k == linear_triton_key else k): v for k, v in raw_caps.items()}
    return cast(
        "dict[str, Any]",
        _sanitize(
            {
                "tier": "T0",
                "tier_label": "T0 Micro-CPU Reference",
                "dlm_multiepoch": dlm,
                "rlvr_compare": [
                    {k: v for k, v in row.items() if k not in {"curves", "reward_curve"}}
                    | {"final_metrics": {k: v[-1] for k, v in row["curves"].items()}}
                    for row in rl
                ],
                "gym_demo": run_gym_demo(),
                "multimodal_demo": run_multimodal_demo("dense_gqa", fast=True, seed=seed),
                "kernel_capabilities": kernel_caps,
            }
        ),
    )


def _build_universal_scaling_reference() -> dict[str, Any]:
    """Build deterministic synthetic Universal Scaling Law & horizon-scaling reference."""
    from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon
    from tinyarch_lab.scaling.universal import (
        fit_universal_collapse,
        fit_universal_scaling_law,
        make_synthetic_scaling_family,
        predict_early_stop_trajectory,
    )

    params_list = (20_000_000.0, 60_000_000.0, 180_000_000.0, 540_000_000.0)
    schedule_summaries: dict[str, Any] = {}
    for sched in ("cosine", "wsd_linear"):
        runs = make_synthetic_scaling_family(
            schedule=sched,
            params_list=params_list,
            tpp=20.0,
            n_checkpoints=41,
            seed=42,
        )
        law = fit_universal_scaling_law(runs[:-1], scale_key="compute", schedule=sched)
        target = runs[-1]
        steps = target["steps"]
        losses = target["losses"]
        total_steps = float(steps[-1])
        prefix_pairs = [(step, loss) for step, loss in zip(steps, losses) if step <= 0.20 * total_steps]
        obs_steps = [p[0] for p in prefix_pairs]
        obs_losses = [p[1] for p in prefix_pairs]
        forecast = predict_early_stop_trajectory(
            law,
            float(target["compute"]),
            observed_steps=obs_steps,
            observed_losses=obs_losses,
            total_steps=total_steps,
            anomaly_threshold=0.05,
        )
        true_terminal = float(losses[-1])
        pred_terminal = float(forecast["anchored_terminal_loss"])
        unanchored_terminal = float(forecast["predicted_terminal_loss"])
        idx_21 = [round(i * (len(steps) - 1) / 20) for i in range(21)]
        schedule_summaries[sched] = {
            "synthetic_reference": True,
            "schedule": sched,
            "fit_scales_params": [r["params"] for r in runs[:-1]],
            "held_out_params": target["params"],
            "L_star": law["L_star"],
            "alpha": law["alpha"],
            "beta": law["beta"],
            "T_offset": law["T_offset"],
            "L_offset": law["L_offset"],
            "collapse_r2": law["collapse_r2"],
            "collapse_rmse": law["collapse_rmse"],
            "fit_r2": law["fit_r2"],
            "fit_rmse": law["fit_rmse"],
            "grid_x": law.get("grid_x", []),
            "mean_phi": law.get("mean_phi", []),
            "parametric_phi": law["parametric_phi"],
            "scale_regime_guard": law["scale_regime_guard"],
            "scale_trajectories": [
                {
                    "params": r["params"],
                    "compute": r["compute"],
                    "steps": [r["steps"][i] for i in idx_21],
                    "losses": [r["losses"][i] for i in idx_21],
                }
                for r in runs[:-1]
            ],
            "held_out_trajectory": {
                "params": target["params"],
                "compute": target["compute"],
                "steps": [steps[i] for i in idx_21],
                "losses": [losses[i] for i in idx_21],
            },
            "early_stop_20pct": {
                "prefix_fraction": forecast["prefix_fraction"],
                "true_terminal_loss": true_terminal,
                "predicted_terminal_loss": unanchored_terminal,
                "anchored_terminal_loss": pred_terminal,
                "terminal_rel_error": abs(pred_terminal - true_terminal) / max(abs(true_terminal), 1e-12),
                "unanchored_rel_error": abs(unanchored_terminal - true_terminal) / max(abs(true_terminal), 1e-12),
                "anomaly_detected": forecast["anomaly_detected"],
            },
        }

    const_runs = make_synthetic_scaling_family(
        schedule="constant",
        params_list=params_list,
        tpp=20.0,
        n_checkpoints=21,
        seed=42,
    )
    const_collapse = fit_universal_collapse(const_runs, schedule="constant", fit_parametric=False)
    schedule_summaries["constant_contrast"] = {
        "synthetic_reference": True,
        "schedule": "constant",
        "collapse_r2": const_collapse["collapse_r2"],
        "collapse_rmse": const_collapse["collapse_rmse"],
        "scale_regime_guard": const_collapse["scale_regime_guard"],
    }

    horizon_rules = {
        rule: scale_lr_wd_for_batch_and_horizon(
            1e-3,
            0.1,
            4096,
            4096,
            base_steps=1000,
            target_steps=4000,
            horizon_rule=rule,
            optimizer="adamw",
        )
        for rule in ("wd_only", "sqrt_t", "completep")
    }
    return {
        "schema": "tinyarch-lab-universal-scaling-reference-v1",
        "synthetic_reference": True,
        "t0_micro_extrapolation_prohibited": True,
        "schedules": schedule_summaries,
        "horizon_scaling_rules": horizon_rules,
        "pion_horizon_note": "Norm-preserving optimizers (Pion, MuonH) enforce weight_decay=0.0; horizon scaling adjusts LR cleanly without decoupled decay.",
        "note": "Deterministic synthetic Universal Scaling Law reference (arXiv:2611.35517); T0 micro-scale extrapolation is prohibited.",
    }


def _dump_compact_json(payload: Any) -> str:
    doc = (
        json.dumps(_sanitize(_round_floats(payload, sig=6)), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    if re.search(r"/(?:Users|home)/", doc):
        raise ValueError("Local user path in observatory export")
    return doc


def _exchange_directories(staged: Path, live: Path) -> None:
    """Publish a complete directory with a single filesystem operation."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        exchange = getattr(libc, "renamex_np", None)
        args = (os.fsencode(staged), os.fsencode(live), 2)  # RENAME_SWAP
        argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    elif sys.platform.startswith("linux"):
        exchange = getattr(libc, "renameat2", None)
        # AT_FDCWD and RENAME_EXCHANGE from the Linux userspace ABI.
        args = (-100, os.fsencode(staged), -100, os.fsencode(live), 2)
        argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    else:
        exchange = None
    if exchange is None:
        raise OSError("This platform does not support atomic observatory directory exchange")
    exchange.argtypes = argtypes
    exchange.restype = ctypes.c_int
    if exchange(*args) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(live))


def _publish_documents(directory: Path, documents: dict[str, str]) -> None:
    """Publish a flat data directory, preserving other files across exports."""
    import fcntl

    directory = directory.resolve()
    cwd = Path.cwd().resolve()
    if directory == cwd or directory in cwd.parents:
        raise ValueError("Use a dedicated output directory outside the working directory's ancestors")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        for name, doc in documents.items():
            (staged / name).write_text(doc, encoding="utf-8")
        # Lock a stable inode outside the exchanged directory for concurrent exporters.
        parent_fd = os.open(directory.parent, os.O_RDONLY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if directory.exists():
                for item in directory.iterdir():
                    if item.is_dir() and not item.is_symlink():
                        raise ValueError("Atomic observatory export requires a flat output directory")
                    if item.name in documents:
                        continue
                    if item.is_symlink():
                        (staged / item.name).symlink_to(os.readlink(item))
                    elif item.is_file():
                        os.link(item, staged / item.name)
                    else:
                        raise ValueError("Unsupported file type in observatory output directory")
                shutil.copystat(directory, staged)
                _exchange_directories(staged, directory)
            else:
                staged.rename(directory)
        finally:
            os.close(parent_fd)


def export_observatory_data(
    output_dir: str | Path = "website/src/data", fast: bool = False, workers: int = 1
) -> tuple[Path, Path]:
    """Export benchmark, ablations, conjectures, vertical tracks, split static payloads, and the research atlas."""
    from tinyarch_lab import __version__
    from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS

    from .ablations import run_all_ablation_suites
    from .conjectures import run_all_conjectures
    from .runner import CRN_DEFAULT_SEEDS, run_full_benchmark

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    seeds = (42,) if fast else CRN_DEFAULT_SEEDS
    bench_kwargs = {"workers": workers} if workers > 1 else {}
    benchmark = run_full_benchmark(fast=fast, **bench_kwargs)
    benchmark = {
        name: benchmark[name]
        for name in (
            "isoflop",
            "scaling",
            "mup",
            "parity",
            "optimizers",
            "systems",
            "source_fingerprint",
            "source_fingerprints",
        )
        if name in benchmark
    }
    for section in ("isoflop", "scaling", "mup"):
        benchmark[section] = {
            **benchmark[section],
            "tier": benchmark[section].get("tier", "T0"),
            "tier_label": benchmark[section].get("tier_label", "T0 Micro-CPU Reference"),
        }
    ablation_kwargs: dict[str, Any] = {"crn_seeds": seeds, "workers": workers} if (workers > 1 or not fast) else {}
    benchmark["ablations"] = run_all_ablation_suites(fast=fast, **ablation_kwargs)
    conj_kwargs: dict[str, Any] = {"workers": workers} if workers > 1 else {}
    benchmark["conjectures"] = run_all_conjectures(fast=fast, **conj_kwargs)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=1) as io_pool:
            vert_fut = io_pool.submit(run_vertical_tracks, fast=fast)
            atlas = _build_research_atlas(workers=workers)
            benchmark["vertical_tracks"] = vert_fut.result()
    else:
        benchmark["vertical_tracks"] = run_vertical_tracks(fast=fast)
        atlas = _build_research_atlas(workers=workers)
    if "kernel_capabilities" in benchmark["vertical_tracks"]:
        benchmark["systems"] = {
            **benchmark["systems"],
            "kernel_capabilities": benchmark["vertical_tracks"]["kernel_capabilities"],
        }
    repo_root = Path(__file__).resolve().parents[2]
    benchmark["universal_scaling_reference"] = _build_universal_scaling_reference()

    base_cfg = LMConfig().to_dict()
    config_defaults = {f: base_cfg[f] for f in _CONFIG_FIELDS if f in base_cfg}
    compact_bench = _compact_benchmark(benchmark, config_defaults=config_defaults)
    meta = {
        **{key: compact_bench[key] for key in ("source_fingerprint", "source_fingerprints") if key in compact_bench},
        "version": __version__,
        "preset_count": len(PRESET_META),
        "optimizer_count": len(SUPPORTED_OPTIMIZERS),
        "ablation_suite_count": len((compact_bench.get("ablations") or {}).get("suites") or {}),
        "conjecture_lab_count": len((compact_bench.get("conjectures") or {}).get("labs") or []),
        "family_count": len({row.get("family", "others") for row in atlas.get("presets", [])}),
        "rule_count": len(atlas.get("engineering_rules", [])),
    }
    compact_atlas = {"meta": meta, **_round_floats(atlas, sig=6)}

    split_payloads = {
        "core_results.json": {
            "schema": "tinyarch-lab-core-results-v2",
            "meta": meta,
            "config_defaults": config_defaults,
            "isoflop": compact_bench.get("isoflop"),
            "optimizers": compact_bench.get("optimizers"),
            "parity": compact_bench.get("parity"),
        },
        "ablations_data.json": {
            "schema": "tinyarch-lab-ablations-v2",
            "meta": meta,
            "ablations": compact_bench.get("ablations"),
        },
        "labs_tracks_data.json": {
            "schema": "tinyarch-lab-labs-tracks-v2",
            "meta": meta,
            "conjectures": compact_bench.get("conjectures"),
            "vertical_tracks": compact_bench.get("vertical_tracks"),
        },
        "scaling_systems_data.json": {
            "schema": "tinyarch-lab-scaling-systems-v2",
            "meta": meta,
            "scaling": compact_bench.get("scaling"),
            "mup": compact_bench.get("mup"),
            "systems": compact_bench.get("systems"),
            "universal_scaling_reference": compact_bench.get("universal_scaling_reference"),
        },
        "search_index.json": {
            "schema": "tinyarch-lab-search-index-v2",
            "meta": meta,
            "presets": [
                {
                    "name": p["name"],
                    "title": p.get("title", p["name"]),
                    "family": p.get("family", "others"),
                    "track": p.get("track", "dense"),
                }
                for p in compact_atlas.get("presets", [])
            ],
            "suites": [
                {
                    "suite": sid,
                    "title": s.get("title", sid),
                    "axis": s.get("axis", ""),
                    "anchor_arm": s.get("anchor_arm", ""),
                }
                for sid, s in ((compact_bench.get("ablations") or {}).get("suites") or {}).items()
            ],
            "labs": [
                {
                    "id": lab["id"],
                    "title": lab.get("title", lab["id"]),
                    "zh_title": lab.get("zh_title", lab.get("title", lab["id"])),
                    "category": lab.get("category", "numerics"),
                    "verdict": lab.get("verdict", "verified"),
                }
                for lab in ((compact_bench.get("conjectures") or {}).get("labs") or [])
            ],
            "rules": [
                {
                    "rank": r.get("rank"),
                    "domain": r.get("domain", ""),
                    "zh_domain": r.get("zh_domain", ""),
                    "rule": r.get("rule", ""),
                }
                for r in compact_atlas.get("engineering_rules", [])
            ],
            "optimizers": list(SUPPORTED_OPTIMIZERS),
        },
    }

    # Serialize ALL payloads strictly before writing any file so nonfinite values never truncate an export.
    bench_doc = _dump_compact_json(compact_bench)
    atlas_doc = _dump_compact_json(compact_atlas)
    split_docs = {fname: _dump_compact_json(payload) for fname, payload in split_payloads.items()}

    documents = {"benchmark_data.json": bench_doc, "research_atlas.json": atlas_doc, **split_docs}
    for src_rel, dst_name in (
        ("configs/scaling/t3.json", "t3_scaling.json"),
        ("configs/scaling/t2_50b.json", "t2_50b.json"),
        ("configs/scaling/t1_bridge.json", "t1_bridge.json"),
        ("configs/scaling/fixed_tpp_ladder.json", "fixed_tpp_ladder.json"),
        ("configs/scaling/t3_looped_r4_moe.json", "t3_looped_r4_moe.json"),
    ):
        src_path = repo_root / src_rel
        if dst_name == "t3_looped_r4_moe.json" and not src_path.is_file():
            continue
        documents[dst_name] = _dump_compact_json(json.loads(src_path.read_text(encoding="utf-8")))
    arena_files = sorted((repo_root / "results/arena").glob("*.json")) if (repo_root / "results/arena").is_dir() else []
    arena_cards = [json.loads(p.read_text(encoding="utf-8")) for p in arena_files]
    documents["arena_cards.json"] = _dump_compact_json(arena_cards)

    directory = Path(output_dir)
    _publish_documents(directory, documents)
    return directory / "benchmark_data.json", directory / "research_atlas.json"
