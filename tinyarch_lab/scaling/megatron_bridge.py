"""Megatron-Core recipe bridge and parallelism validation for LMConfig architectures.

Translates frozen TinyArch Lab configurations into Megatron-Core ``TransformerConfig``
parameters and CLI launch arguments without requiring ``megatron.core`` at import
time. Non-standard linear, sparse, residual, or recurrent-depth axes are explicitly
tagged under ``requires_custom_layer_spec`` rather than silently dropped.
"""

from __future__ import annotations

from typing import Any

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.mixers.attention import effective_swa_window

_NATIVE_MIXERS = frozenset({"mha", "gqa", "mqa", "mla", "swa"})
_NATIVE_NORMS = frozenset({"rmsnorm", "layernorm", "zero_centered_rmsnorm"})
_NATIVE_FFNS = frozenset({"swiglu", "relu2", "geglu", "silu", "gelu", "moe"})
_NATIVE_MOE_EXPERT_FFNS = frozenset({"swiglu", "relu2"})
_NATIVE_RESIDUALS = frozenset({"prenorm"})
_NATIVE_PES = frozenset({"rope", "partial_rope", "nope"})


def validate_megatron_compatibility(config: LMConfig) -> dict[str, Any]:
    """Classify an ``LMConfig`` into native Megatron-Core vs custom-layer-spec axes."""
    config.validate()
    custom_hooks: list[str] = []
    notes: list[str] = []

    resolved_mixers = config.resolved_layer_mixers()
    resolved_pes = config.resolved_layer_pes()
    if config.mixer not in _NATIVE_MIXERS:
        custom_hooks.append(f"mixer:{config.mixer}")
        notes.append(f"Mixer {config.mixer!r} requires a custom TransformerLayerSpec SelfAttention/Recurrent module.")
    for mixer in sorted(set(resolved_mixers)):
        if mixer not in _NATIVE_MIXERS and f"mixer:{mixer}" not in custom_hooks:
            custom_hooks.append(f"mixer:{mixer}")
            notes.append(f"Layer mixer {mixer!r} requires a custom TransformerLayerSpec module.")
    if len(set(resolved_mixers)) > 1 or len(set(resolved_pes)) > 1:
        custom_hooks.append("hybrid_layer_schedule")
        notes.append("Heterogeneous layer mixer/PE schedule requires per-layer TransformerLayerSpec routing.")
    if config.norm not in _NATIVE_NORMS:
        custom_hooks.append(f"norm:{config.norm}")
    if config.ffn not in _NATIVE_FFNS:
        custom_hooks.append(f"ffn:{config.ffn}")
    elif config.ffn == "moe":
        if config.moe_expert_ffn not in _NATIVE_MOE_EXPERT_FFNS:
            custom_hooks.append(f"moe_expert_ffn:{config.moe_expert_ffn}")
        if config.moe_balance not in ("aux_loss", "aux_free"):
            custom_hooks.append(f"moe_balance:{config.moe_balance}")
        if config.moe_shared_pool:
            custom_hooks.append("moe_shared_pool")
        if config.moe_shared_gate:
            custom_hooks.append("moe_shared_gate")
    if config.residual not in _NATIVE_RESIDUALS:
        custom_hooks.append(f"residual:{config.residual}")
        notes.append(f"Residual topology {config.residual!r} requires custom cross-layer skip hooks.")
    for pe in sorted(set(resolved_pes)):
        if pe not in _NATIVE_PES and f"pe:{pe}" not in custom_hooks:
            custom_hooks.append(f"pe:{pe}")
    if "yarn" in resolved_pes:
        notes.append(f"Custom YaRN rotary frequency correction must apply yarn_scale={config.yarn_scale:g}.")
    if config.loop_mode != "none":
        custom_hooks.append(f"loop:{config.loop_mode}")
        notes.append(
            f"Looped recurrence ({config.loop_mode}, repeats={config.loop_repeats}) needs a looped forward wrapper."
        )
    if config.memory_aug != "none":
        custom_hooks.append(f"memory:{config.memory_aug}")
    if getattr(config, "use_mtp_heads", 0):
        custom_hooks.append(f"mtp:{getattr(config, 'mtp_mode', 'parallel_linear')}")
    if config.kv_share_mode != "none" or getattr(config, "kv_share_tail_layers", 0) > 0:
        custom_hooks.append(f"kv_share:{config.kv_share_mode}")
    if config.kv_equal or config.kv_equal_global_only or config.kv_mirror:
        custom_hooks.append("kv_tying")
    for flag in (
        "key_norm_only",
        "v_norm",
        "learnable_sink",
        "use_xsa",
        "use_softdelta",
        "use_diff_attn_v2",
        "canon_abcd",
        "talking_heads",
        "paired_heads",
        "key_offset",
        "use_value_embed",
        "use_smear",
        "use_backout",
        "use_sps_stream",
        "use_cplm_head",
        "use_hnet_chunk",
        "weight_sparsity_2_4",
        "bitnet_ternary",
    ):
        if getattr(config, flag, False):
            custom_hooks.append(flag)
    if config.output_gate != "none":
        custom_hooks.append(f"output_gate:{config.output_gate}")

    return {
        "schema": "tinyarch-lab-megatron-compat-v1",
        "preset": config.name,
        "config_fingerprint": config.fingerprint,
        "mode": "native_core" if not custom_hooks else "requires_custom_layer_spec",
        "native_compatible": not custom_hooks,
        "custom_hooks": custom_hooks,
        "notes": notes,
    }


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def export_megatron_recipe(
    config: LMConfig,
    *,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    cp: int = 1,
    global_batch_tokens: int = 1_048_576,
    seq_len: int | None = None,
    bf16: bool = True,
    sequence_parallel: bool = True,
    recompute_granularity: str = "selective",
) -> dict[str, Any]:
    """Generate a validated Megatron-Core ``TransformerConfig`` and ``pretrain_gpt.py`` CLI recipe."""
    config.validate()
    tp = _positive_int(tp, "tp")
    pp = _positive_int(pp, "pp")
    ep = _positive_int(ep, "ep")
    cp = _positive_int(cp, "cp")
    global_batch_tokens = _positive_int(global_batch_tokens, "global_batch_tokens")
    eff_seq = config.seq_len if seq_len is None else _positive_int(seq_len, "seq_len")

    if recompute_granularity not in ("selective", "full", "none"):
        raise ValueError("recompute_granularity must be 'selective', 'full', or 'none'")

    eff_kv_heads = config.n_heads if config.mixer == "mha" else (1 if config.mixer == "mqa" else config.n_kv_heads)
    if config.n_heads % tp != 0:
        raise ValueError(f"n_heads ({config.n_heads}) must be divisible by tp ({tp})")
    if config.mixer != "mla":
        if eff_kv_heads >= tp and eff_kv_heads % tp != 0:
            raise ValueError(f"n_kv_heads ({eff_kv_heads}) must be divisible by tp ({tp})")
        if tp > eff_kv_heads and tp % eff_kv_heads != 0:
            raise ValueError(f"tp ({tp}) must be divisible by n_kv_heads ({eff_kv_heads}) when replicating KV heads")
    if config.n_layers % pp != 0:
        raise ValueError(f"n_layers ({config.n_layers}) must be divisible by pp ({pp})")
    is_moe = config.ffn in ("moe", "latent_moe")
    if is_moe and config.moe_num_experts % ep != 0:
        raise ValueError(f"moe_num_experts ({config.moe_num_experts}) must be divisible by ep ({ep})")
    if not is_moe and ep != 1:
        raise ValueError(f"ep={ep} requested for non-MoE architecture {config.name!r}")
    if cp > 1 and eff_seq % (2 * cp) != 0:
        raise ValueError(f"seq_len ({eff_seq}) must be divisible by 2 * cp ({2 * cp}) for Context Parallelism")
    if global_batch_tokens % eff_seq != 0:
        raise ValueError(f"global_batch_tokens ({global_batch_tokens}) must be divisible by seq_len ({eff_seq})")

    global_batch_size = global_batch_tokens // eff_seq
    norm_name = "RMSNorm" if "rms" in config.norm else "LayerNorm"
    pos_type = "none" if config.pe == "nope" else "rope"
    effective_ffn = config.moe_expert_ffn if is_moe else config.ffn
    activation_name = (
        "relu_squared" if effective_ffn == "relu2" else ("gegelu" if effective_ffn == "geglu" else "swiglu")
    )
    use_qk_norm = bool(config.qk_norm and not config.key_norm_only and config.mixer != "mla")

    transformer_config: dict[str, Any] = {
        "num_layers": config.n_layers,
        "hidden_size": config.d_model,
        "ffn_hidden_size": config.d_ff,
        "num_attention_heads": config.n_heads,
        "num_query_groups": eff_kv_heads,
        "kv_channels": config.head_dim,
        "seq_length": eff_seq,
        "normalization": norm_name,
        "layernorm_epsilon": config.norm_eps,
        "layernorm_zero_centered_gamma": config.norm == "zero_centered_rmsnorm",
        "activation_func": activation_name,
        "add_bias_linear": False,
        "untie_embeddings_and_output_weights": not config.tie_embeddings,
        "qk_layernorm": use_qk_norm,
        "position_embedding_type": pos_type,
        "rotary_base": float(config.rope_base),
        "rotary_percent": float(config.partial_rope_ratio) if config.pe == "partial_rope" else 1.0,
        "bf16": bool(bf16),
        "tensor_model_parallel_size": tp,
        "pipeline_model_parallel_size": pp,
        "expert_model_parallel_size": ep,
        "context_parallel_size": cp,
        "sequence_parallel": bool(sequence_parallel and tp > 1),
        "recompute_granularity": None if recompute_granularity == "none" else recompute_granularity,
    }
    if config.mixer == "mla":
        qk_nope = int(getattr(config, "mla_qk_nope_dim", 0) or config.head_dim)
        qk_rope = 0 if config.pe == "nope" else int(config.rope_head_dim)
        v_head = int(getattr(config, "mla_v_head_dim", 0) or config.head_dim)
        transformer_config["multi_latent_attention"] = True
        transformer_config["kv_lora_rank"] = int(config.kv_lora_rank)
        transformer_config["q_lora_rank"] = int(config.q_lora_rank)
        transformer_config["qk_nope_head_dim"] = qk_nope
        transformer_config["qk_pos_emb_head_dim"] = qk_rope
        transformer_config["v_head_dim"] = v_head
    if config.mixer == "swa":
        left_context = effective_swa_window(config, eff_seq) - 1
        transformer_config["window_size"] = (left_context, 0)
    if is_moe:
        moe_ffn_hidden = int(config.moe_expert_dim or config.d_ff)
        moe_balance_type = "none" if config.moe_balance == "aux_free" else "aux_loss"
        transformer_config["num_moe_experts"] = int(config.moe_num_experts)
        transformer_config["moe_router_topk"] = int(config.moe_top_k)
        transformer_config["moe_router_load_balancing_type"] = moe_balance_type
        transformer_config["moe_router_enable_expert_bias"] = config.moe_balance == "aux_free"
        if config.moe_balance == "aux_free":
            transformer_config["moe_router_score_function"] = "sigmoid"
            transformer_config["moe_router_bias_update_rate"] = config.moe_bias_lr
        elif config.moe_balance == "aux_loss":
            transformer_config["moe_router_score_function"] = "softmax"
            transformer_config["moe_aux_loss_coeff"] = config.moe_aux_loss_coef
            transformer_config["moe_z_loss_coeff"] = config.moe_z_loss_coef
        transformer_config["moe_ffn_hidden_size"] = moe_ffn_hidden
        if config.moe_num_shared > 0:
            transformer_config["moe_shared_expert_intermediate_size"] = int(config.moe_num_shared * moe_ffn_hidden)
        if config.moe_dense_prefix_layers > 0:
            dense_prefix = min(config.moe_dense_prefix_layers, config.n_layers)
            transformer_config["moe_layer_freq"] = [0] * dense_prefix + [1] * (config.n_layers - dense_prefix)

    cli_args: list[str] = [
        f"--num-layers {config.n_layers}",
        f"--hidden-size {config.d_model}",
        f"--ffn-hidden-size {config.d_ff}",
        f"--num-attention-heads {config.n_heads}",
        (
            f"--group-query-attention --num-query-groups {eff_kv_heads}"
            if config.mixer != "mla" and eff_kv_heads != config.n_heads
            else ""
        ),
        f"--kv-channels {config.head_dim}",
        f"--seq-length {eff_seq}",
        f"--max-position-embeddings {eff_seq}",
        f"--global-batch-size {global_batch_size}",
        f"--normalization {norm_name}",
        f"--norm-epsilon {config.norm_eps:g}",
        "--apply-layernorm-1p" if transformer_config["layernorm_zero_centered_gamma"] else "",
        f"--window-size {left_context},0" if config.mixer == "swa" else "",
        "--swiglu" if activation_name == "swiglu" else "",
        "--squared-relu" if activation_name == "relu_squared" else "",
        "--disable-bias-linear",
        "--untie-embeddings-and-output-weights" if not config.tie_embeddings else "",
        "--qk-layernorm" if use_qk_norm else "",
        f"--position-embedding-type {pos_type}",
        f"--rotary-base {config.rope_base:g}" if pos_type == "rope" else "",
        f"--rotary-percent {config.partial_rope_ratio:g}" if config.pe == "partial_rope" else "",
        "--bf16" if bf16 else "",
        f"--tensor-model-parallel-size {tp}",
        f"--pipeline-model-parallel-size {pp}",
        f"--expert-model-parallel-size {ep}" if ep > 1 else "",
        f"--context-parallel-size {cp}" if cp > 1 else "",
        "--sequence-parallel" if (sequence_parallel and tp > 1) else "",
        f"--recompute-granularity {recompute_granularity}" if recompute_granularity != "none" else "",
        (
            f"--multi-latent-attention --kv-lora-rank {config.kv_lora_rank} "
            f"--q-lora-rank {config.q_lora_rank} "
            f"--qk-head-dim {transformer_config['qk_nope_head_dim']} "
            f"--qk-pos-emb-head-dim {transformer_config['qk_pos_emb_head_dim']} "
            f"--v-head-dim {transformer_config['v_head_dim']}"
            if config.mixer == "mla"
            else ""
        ),
        (
            f"--num-experts {config.moe_num_experts} --moe-router-topk {config.moe_top_k} "
            f"--moe-ffn-hidden-size {transformer_config['moe_ffn_hidden_size']} "
            f"--moe-router-load-balancing-type {transformer_config['moe_router_load_balancing_type']}"
            if is_moe
            else ""
        ),
        (
            f"--moe-shared-expert-intermediate-size {transformer_config['moe_shared_expert_intermediate_size']}"
            if is_moe and config.moe_num_shared > 0
            else ""
        ),
    ]
    if is_moe:
        for key in (
            "moe_router_score_function",
            "moe_router_bias_update_rate",
            "moe_aux_loss_coeff",
            "moe_z_loss_coeff",
        ):
            if key in transformer_config:
                flag = key.replace("_", "-")
                cli_args.append(f"--{flag} {transformer_config[key]}")
        if transformer_config["moe_router_enable_expert_bias"]:
            cli_args.append("--moe-router-enable-expert-bias")
        if "moe_layer_freq" in transformer_config:
            freq = ",".join(str(layer) for layer in transformer_config["moe_layer_freq"])
            cli_args.append(f"--moe-layer-freq '[{freq}]'")
    cli_args = [flag for flag in cli_args if flag]

    return {
        "schema": "tinyarch-lab-megatron-recipe-v1",
        "preset": config.name,
        "config_fingerprint": config.fingerprint,
        "compatibility": validate_megatron_compatibility(config),
        "global_batch_size": global_batch_size,
        "global_batch_tokens": global_batch_tokens,
        "transformer_config": transformer_config,
        "cli_args": cli_args,
    }
