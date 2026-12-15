"""Canonical 5-axis composable configuration contract for TinyArch Lab.

Every architecture, optimizer, precision, scaling, and systems calculation in
TinyArch Lab binds to a frozen, canonicalized ``LMConfig`` with a deterministic SHA-256
fingerprint (using canonical scoped fields & protocol fingerprinting,
generalized across all five LLM research axes).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

FamilyName = Literal[
    "baseline",
    "linear",
    "sparse",
    "kv_friendly",
    "hybrid",
    "residual",
    "moe",
    "looped",
    "memory",
    "others",
]

MixerType = Literal[
    # Dense & KV-friendly attention
    "deltaformer",
    "hymba",
    "tpa",
    "mha",
    "gqa",
    "mqa",
    "swa",
    "chunk_attn",
    "mla",
    "gva",
    "yoco",
    "yoco_pp",
    "fox",
    "inkling_rel",
    "wall_attn",
    "multimax",
    "lfm2_conv",
    "hysparse2",
    "cumulant_sparse",
    # Linear, SSM & Delta-rule family
    "retnet",
    "gla",
    "deltanet",
    "gdn",
    "kda",
    "gdn2",
    "stable_gdn2",
    "efla",
    "m2rnn",
    "hla2",
    "mamba2",
    "mamba3",
    "rwkv7",
    "hgrn2",
    "deltaproduct",
    "path",
    "mesanet",
    "log_linear",
    "elu_linear",
    "elu_norm",
    "elu_qknorm",
    "gsa",
    # Sparse & adaptive attention
    "nsa",
    "moba",
    "dsa",
    "qsa",
    "seer",
    # Fast-weight / TTT mixers
    "ttt_linear",
    "ttt_mlp",
    "titans",
    "lact",
    "fix",
    "mom",
    "comba",
    "rodimus",
    "ham",
    "cobs",
    "entmax_attn",
    "gau_relu2",
    "row_l2_attn",
    "mova",
    "kv_mirror",
    "cyfa",
    "gsa2",
    "kla",
    "eda",
    "lightning",
    "nha",
    "csa2",
    "ksa",
    "orthros",
    "maglev",
    "mlstm",
    "abc",
    "based",
    "rebased",
    "simple_gla",
    "lightnet",
    "hgrn",
    "mamba1",
    "rwkv6",
    "precond_gdn",
    "precond_kda",
    "momentum_deltanet",
    "gka",
    "raven",
    "gated_oja",
    "stickbreaking_attn",
    "parallax",
    "cat_attn",
    "dosa",
    "infllm_v2",
    "twilight",
]

PEType = Literal[
    "rope",
    "partial_rope",
    "yarn",
    "nope",
    "fope",
    "alibi",
    "grape",
    "drope",
    "rope_2d",
    "half_truncated_rope",
    "pope",
    "rirope",
    "hca_anchor",
    "repo",
    "selective_rope",
]
NormType = Literal[
    "rmsnorm",
    "zero_centered_rmsnorm",
    "gated_norm",
    "gatednorm",
    "dyt",
    "dyisru",
    "layernorm",
    "param_free_rmsnorm",
    "seednorm",
    "avnorm",
    "derf",
    "siamese_norm",
    "group_rmsnorm",
]
ResidualType = Literal[
    "denseformer",
    "laurel",
    "mudd",
    "prenorm",
    "postnorm",
    "deepnorm",
    "perinorm",
    "value_residual",
    "hc",
    "mhc",
    "mhc_lite",
    "go_mhc",
    "ihc",
    "simple_hc",
    "xhc",
    "loom_hc",
    "ldm",
    "temporal_residual",
    "attnres",
    "block_attnres",
    "moda",
    "msar",
    "dual_stream_norm",
    "ngpt",
    "post_ln_revival",
    "unet_skip",
    "mhar",
    "lr_attnres",
    "whitematter",
    "sandwich",
    "ddl",
]
FFNType = Literal["situ_glu", "swiglu", "conv_swiglu", "relu2", "powlu", "moe", "latent_moe"]
RouterBalanceType = Literal[
    "relu_routing",
    "aux_loss",
    "aux_free",
    "quantile",
    "dynamic_quantile",
    "mqb",
    "hash",
    "expert_choice",
    "zero_expert_top_p",
]
LoopMode = Literal[
    "none",
    "abcabc",
    "aabbcc",
    "prc",
    "ouro",
    "mor",
    "deeploop",
    "shift1_fbt",
    "ut_act",
    "loopformer",
    "circle",
    "benice",
    "molt_r",
    "molt_kv",
    "u_molt",
    "loopres",
    "alf",
    "yoco_u",
    "plt",
    "discoloop",
    "foil",
    "huginn",
    "fixed_recursive",
    "fbt_shortcut",
    "deq",
]
MemoryAugType = Literal["none", "engram", "xgram", "memory_attn", "pkm", "ple_stem", "cartridge", "oe"]
LinearExecMode = Literal["chunkwise", "recurrent"]


@dataclass(frozen=True)
class LMConfig:
    """Composable configuration covering Axis 1–5 model structure & execution."""

    # Identity
    name: str = "dense_gqa"
    family: str = "baseline"
    description: str = ""
    plugin: str | None = None

    # Core dimensions
    vocab_size: int = 256
    seq_len: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 4
    head_dim: int = 32
    d_ff: int = 352  # SwiGLU hidden width (~2.75 * d_model, multiple of 16)
    tie_embeddings: bool = True

    # Axis 1A: Token Mixer & Hybrid Layout
    mixer: str = "gqa"
    layer_mixers: tuple[str, ...] = ()
    hybrid_global_every: int = 0
    hybrid_global_mixer: str = "gqa"
    hybrid_global_pe: str = "nope"

    # Linear / SSM / Delta-Rule specific options
    linear_exec_mode: str = "chunkwise"  # "chunkwise" or "recurrent"
    chunk_size: int = 16
    use_short_conv: bool = True
    conv_kernel_size: int = 4
    conv_on_q: bool = False  # Short convolution on keys and values; queries disabled by default
    conv_on_k: bool = True
    conv_on_v: bool = True
    beta_max: float = 1.95  # beta->2 explodes in BF16; 1.95 safe ceiling
    kda_log_decay_floor: float = -5.0  # Safe-gate floor for C=16 FP32 range
    deltaproduct_householder: int = 2  # Multi-step Householder product degree (NC1 state tracking)
    gsa_num_slots: int = 32  # Gated Slot Attention slots
    replay_ssm: bool = False  # ReplaySSM input-buffer caching mode

    # Sparse & Window Attention options
    window_size: int = 32
    sparse_block_size: int = 16
    sparse_topk: int = 32
    sparsity_ratio: float | None = None
    dsa_indexer_heads: int = 4
    dsa_indexer_dim: int = 16
    qsa_pool_size: int = 4  # QSA pooled key compression ratio
    dsa_share_indexer: bool = False  # IndexCache cross-layer indexer reuse

    # KV-Friendly Attention options
    tpa_rank: int = 4
    hymba_meta_tokens: int = 2
    kv_lora_rank: int = 32
    q_lora_rank: int = 64
    rope_head_dim: int = 16
    mla_absorb_decode: bool = True
    mla_qk_norm: bool = False
    use_value_embed: bool = False  # ResFormer / nanochat value embeddings

    # Axis 1B: Positional Encoding & Attention Modifiers
    pe: str = "rope"
    rope_base: float = 10000.0
    partial_rope_ratio: float = 0.5
    yarn_scale: float = 1.0
    drope_drop_step: int = -1  # >= 0 drops RoPE mid-training (Sakana DroPE)
    qk_norm: bool = True
    key_norm_only: bool = False
    v_norm: bool = False
    learnable_sink: bool = False  # GPT-OSS Softmax-1 exact LSE-gate equivalence
    output_gate: str = "none"  # "none" | "headwise" | "elementwise"
    use_xsa: bool = False  # Exclusive Self-Attention projection removal
    use_softdelta: bool = False  # Shifted branch-2 differential attention
    use_diff_attn_v2: bool = False  # Differential Transformer V2
    canon_abcd: bool = False  # Canon layers A-D causal shortconv taps
    logit_softcap: float = 0.0  # 0 disables; e.g. 30.0 or 15.0

    # Axis 2A: Residual & Normalization
    norm: str = "rmsnorm"
    norm_eps: float = 1e-6
    residual: str = "prenorm"
    carving_gates: bool = False
    carving_l1_coef: float = 1e-3
    hc_streams: int = 4  # N streams for HC / mHC / mHC-lite / go-mHC / iHC / SimpleHC / xHC
    xhc_active_streams: int = 2  # Active streams updated per layer in xHC
    mhc_sinkhorn_iters: int = 10
    attnres_blocks: int = 4  # Block-AttnRes block count
    swiglu_clamp: float = 0.0  # >0 clamps SwiGLU pre-down_proj (GPT-OSS: 7.0)

    # Axis 2B: Channel Mixer & MoE
    ffn: str = "swiglu"
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_shared_gate: bool = False
    moe_n_groups: int = 1
    moe_topk_groups: int = 1
    moe_num_shared: int = 1
    moe_expert_dim: int = 128
    moe_latent_dim: int = 64  # for latent_moe
    moe_dense_prefix_layers: int = 0
    moe_balance: str = "aux_free"
    moe_aux_loss_coef: float = 0.01
    moe_z_loss_coef: float = 1e-3
    moe_bias_lr: float = 1e-2
    moe_routed_scaling_factor: float = 1.0
    moe_top_p: float = 0.65  # For zero_expert_top_p dynamic routing
    moe_shared_pool: bool = False  # MoUE cross-layer shared expert pool

    # Axis 2C: Depth Recurrence / Looped Transformer
    use_hnet_chunk: bool = False
    hnet_chunk_stride: int = 2
    loop_mode: str = "none"
    moe_loop_router_mode: Literal["shared", "per_step", "step_conditioned"] = "shared"
    moe_post_norm: bool = False
    loop_iter_adaln: bool = False
    ouro_exit_mode: Literal["softmax", "survival"] = "softmax"
    mtp_loss_weight: float = 0.3
    loop_repeats: int = 1
    loop_truncate_bptt: int = 0
    loop_prelude_layers: int = 1
    loop_coda_layers: int = 1
    loop_input_injection: bool = True
    loop_share_global_kv: bool = False  # Never share SWA KV
    act_threshold: float = 0.9  # UT-ACT halting mass threshold

    # Axis 2D: External Memory / TTT Augmentation & Head Efficiency
    memory_aug: str = "none"
    engram_table_size: int = 2048
    engram_ngram: int = 2
    engram_dim: int = 64
    pkm_num_keys: int = 32  # Product Key Memory sqrt(slots) per sub-key table
    ttt_lr: float = 0.05
    ttt_mlp_layer1_lr_scale: float = 1.0  # Setting 0.0 avoids competing updates between two layers
    titans_momentum: float = 0.9
    titans_decay: float = 0.05
    use_cplm_head: bool = False  # Copy-Paste LM head blend
    use_mtp_heads: int = 0  # Multi-Token Prediction auxiliary heads
    weight_sparsity_2_4: bool = False  # 2:4 structured weight sparsity mask

    # Axis 3–5: Numerical Precision, Initialization & Backend Dispatch
    precision_sim: str = "fp32"
    kv_quant_mode: str = "none"
    stochastic_rounding: bool = False
    mup_enabled: bool = False
    mup_base_width: int = 128
    init_std: float = 0.02
    dropout: float = 0.0
    backend: str = "reference"  # reference | mps | cuda_flash_attn | cuda_linear_triton | tpu_xla

    # Optional architecture ablations; defaults retain the original execution.
    conv_tie_kv: bool = False
    use_dynamic_short_conv: bool = False
    use_qkvo_rope: bool = False
    diff_attn_v2_mode: str = "published"
    use_smear: bool = False
    use_backout: bool = False
    zero_init_residual: bool = False
    use_sps_stream: bool = False
    attnres_include_embed: bool = True
    attnres_init_mode: str = "zero"
    attnres_separate_sublayers: bool = True
    loop_untie_attnres_queries: bool = False
    moe_expert_choice_causal: bool = False
    moe_expert_ffn: Literal["swiglu", "relu2", "conv_swiglu", "situ_glu"] = "swiglu"
    moe_num_zero_experts: int = 1
    mom_num_memories: int = 4
    mom_top_k: int = 2
    entmax_alpha: float = 1.5
    ham_surprise_threshold: float = 0.5
    cartridge_len: int = 8
    window_pattern: str = "L"
    use_resid_x0_lambdas: bool = False
    sparse_detach_indexer: bool = True
    mla_qk_nope_dim: int = 0
    mla_v_head_dim: int = 0
    kv_equal: bool = False
    kv_mirror: bool = False
    inkling_d_rel: int = 16
    inkling_rel_extent: int = 2048
    inkling_scale_by_sqrt_d: bool = False
    simplehc_group: int = 4
    msar_block_size_layers: int = 3
    residual_combine: str = "mean"
    huginn_mean: float = 3.0
    huginn_sigma: float = 0.5
    huginn_backprop_loops: int = 2
    ouro_entropy_weight: float = 0.01
    act_ponder_weight: float = 0.01
    circle_max_steps: int = 0
    loopformer_mod_bound: float = 0.5

    softcap_mode: Literal["tanh", "isru"] = "tanh"
    lm_loss_mode: Literal["cross_entropy", "spherical", "renyi", "tsallis_fy", "brier"] = "cross_entropy"
    lm_loss_alpha: float = 1.5
    stable_gdn2_mode: Literal["symmetric", "d_clamp", "j_proj", "ellipsoid"] = "symmetric"
    key_offset: bool = False
    paired_heads: bool = False
    value_embed_pattern: Literal["all", "ends"] = "all"
    situ_beta1: float = 4.0
    situ_beta2: float = 25.0
    moe_bottleneck_norm: bool = False
    moe_renorm: bool = True

    kv_share_mode: Literal["none", "cla", "ced"] = "none"
    talking_heads: bool = False
    bitnet_ternary: bool = False
    precond_squash_x: float = 1.5
    gka_ridge_ratio: float = 0.02
    gka_cheb_iters: int = 8
    twilight_top_p: float = 0.9
    powlu_degree: int = 3

    attn_temp_mode: Literal["none", "irope", "ssmax", "yarn_mscale"] = "none"
    attn_temp_scale: float = 0.1
    attn_temp_floor: float = 8192.0
    hybrid_global_rope_base: float = 0.0
    attn_logit_softcap: float | None = None
    kv_equal_global_only: bool = False
    kv_share_tail_layers: int = 0
    use_layer_scalar: bool = False
    lm_z_loss_coef: float = 0.0
    mtp_mode: Literal["parallel_linear", "sequential_block", "top_soft"] = "parallel_linear"

    # PKO, ShortConv, N-gram memory, Canon-Depth, Hydra & GatedNorm bottleneck extensions
    use_pko: bool = False
    pko_long_layer_mod: int = 4
    qk_norm_param_free: bool = False
    q_scale: float = 1.0
    conv_on_attn_kv: bool = False
    conv_on_attn_out: bool = False
    conv_on_mlp_out: bool = False
    use_ngram_memory: bool = False
    ngram_orders: tuple[int, ...] = (2, 3)
    ngram_rows: int = 4096
    ngram_dim: int = 16
    ngram_heads: int = 2
    ngram_inject: Literal["embed", "source", "none"] = "embed"
    ngram_sign: bool = False
    ngram_gain: float = 1.0
    attnres_depth_heads: int = 1
    attnres_granularity: Literal["sublayer", "layer"] = "sublayer"
    attn_head_gate_zero_init: bool = False
    canon_write: bool = False
    canon_embed: bool = False
    canon_readout: bool = False
    canon_ve: bool = False
    hydra_causal_capacity_moe: bool = False
    gated_norm_rank: int = 64
    swa_scale_to_seq: bool = False

    # Dec 2026 Frontier extensions (omitted from to_dict when at defaults to preserve existing fingerprints)
    loop_core_input: Literal["prelude", "embedding"] = "prelude"
    loop_block_coarsen: int = 0
    loop_final_mixture_branches: int = 1
    loopres_window: int = 0
    loop_terminal_kv_share: bool = False
    alf_feedback: bool = False
    ar_continuous_hidden: bool = False
    attnres_qkv_split: bool = False
    loom_streams: int = 0
    loom_drop_qkv_proj: bool = False
    dynamic_sink: bool = False
    continuous_softmax: bool = False
    attn_beta_max_scale: float = 1.0
    stable_ce_cancellation_fix: bool = False
    moe_router_gate_up_concat: bool = False
    moe_gate_norm_mode: Literal["none", "pre_softmax", "post_topk", "sigmoid_norm"] = "none"
    moe_multihead_latent_heads: int = 0
    moe_mqb_histogram_bins: int = 0
    dsa_indexer_activation: Literal["relu", "linear"] = "relu"
    norm_group_size: int = 64
    recurrent_state_quant: Literal["none", "int8", "int4"] = "none"
    top_soft_order_k: int = 0
    linear_qk_norm: str = "default"
    linear_out_norm: str = "default"
    linear_expand_v: float = 1.0
    titans_persistent_tokens: int = 0
    titans_variant: str = "memory"
    rwkv7_full_gates: bool = False
    hnet_dynamic_boundary: bool = False
    attnres_scale_sqrt_d: bool = False
    loop_untie_norm1: bool = True
    loop_untie_norm2: bool = False
    loop_untie_target: Literal["attn", "ffn_down", "none"] = "attn"

    def resolved_layer_mixers(self) -> tuple[str, ...]:
        """Return the concrete mixer type for each transformer layer."""
        if self.layer_mixers:
            if len(self.layer_mixers) != self.n_layers:
                raise ValueError(f"layer_mixers len {len(self.layer_mixers)} != n_layers {self.n_layers}")
            return tuple(self.layer_mixers)
        if self.hybrid_global_every > 0:
            mixers: list[str] = []
            for idx in range(self.n_layers):
                if (idx + 1) % self.hybrid_global_every == 0:
                    mixers.append(self.hybrid_global_mixer)
                else:
                    mixers.append(self.mixer)
            return tuple(mixers)
        if self.window_pattern != "L":
            global_mixer = self.hybrid_global_mixer if self.mixer == "swa" else self.mixer
            pattern = self.window_pattern
            return tuple("swa" if pattern[idx % len(pattern)] == "S" else global_mixer for idx in range(self.n_layers))
        return tuple(self.mixer for _ in range(self.n_layers))

    def resolved_layer_pes(self) -> tuple[str, ...]:
        """Return positional encoding per layer (supports Hybrid global NoPE)."""
        mixers = self.resolved_layer_mixers()
        if self.hybrid_global_every > 0:
            return tuple(
                self.hybrid_global_pe if (i + 1) % self.hybrid_global_every == 0 else self.pe
                for i in range(len(mixers))
            )
        return tuple(self.pe for _ in mixers)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this configuration to a JSON-compatible dictionary."""
        d = asdict(self)
        d["layer_mixers"] = list(self.layer_mixers)
        d["ngram_orders"] = list(self.ngram_orders)
        if d.get("sparsity_ratio") is None:
            d.pop("sparsity_ratio", None)
        if not d.get("plugin"):
            keep_empty_plugin = False
            if self.name:
                from .plugins import discover_plugins

                keep_empty_plugin = self.name in discover_plugins()
            if not keep_empty_plugin:
                d.pop("plugin", None)
        elif d["plugin"] == self.name:
            d.pop("plugin", None)
        _default_omitted = {
            "loop_core_input": "prelude",
            "loop_block_coarsen": 0,
            "loop_final_mixture_branches": 1,
            "loopres_window": 0,
            "loop_terminal_kv_share": False,
            "alf_feedback": False,
            "ar_continuous_hidden": False,
            "attnres_qkv_split": False,
            "loom_streams": 0,
            "loom_drop_qkv_proj": False,
            "dynamic_sink": False,
            "continuous_softmax": False,
            "attn_beta_max_scale": 1.0,
            "stable_ce_cancellation_fix": False,
            "moe_router_gate_up_concat": False,
            "moe_gate_norm_mode": "none",
            "moe_multihead_latent_heads": 0,
            "moe_mqb_histogram_bins": 0,
            "dsa_indexer_activation": "relu",
            "norm_group_size": 64,
            "recurrent_state_quant": "none",
            "top_soft_order_k": 0,
            "linear_qk_norm": "default",
            "linear_out_norm": "default",
            "linear_expand_v": 1.0,
            "titans_persistent_tokens": 0,
            "titans_variant": "memory",
            "rwkv7_full_gates": False,
            "hnet_dynamic_boundary": False,
            "attnres_scale_sqrt_d": False,
            "loop_untie_norm1": True,
            "loop_untie_norm2": False,
            "loop_untie_target": "attn",
        }
        for _k, _def_val in _default_omitted.items():
            if d.get(_k) == _def_val:
                d.pop(_k, None)
        return d

    def canonical_json(self) -> str:
        """Return deterministic compact JSON representation of this config."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def fingerprint(self) -> str:
        """Return the 16-character SHA-256 hex digest of `canonical_json()`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LMConfig:
        """Reconstruct an `LMConfig` (or `PluginConfig`) from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected a mapping for {cls.__name__}.from_dict, got {type(data).__name__}")
        d = dict(data)
        if cls is LMConfig and "plugin_options" in d:
            from .plugins import PluginConfig

            return PluginConfig.from_dict(d)
        if "plugin" not in d:
            name = d.get("name")
            if isinstance(name, str) and name:
                from .plugins import discover_plugins

                if name in discover_plugins():
                    d["plugin"] = name
                else:
                    from .registry import PRESETS

                    if name in PRESETS:
                        d["plugin"] = ""
        if "layer_mixers" in d and isinstance(d["layer_mixers"], list):
            d["layer_mixers"] = tuple(d["layer_mixers"])
        if "ngram_orders" in d and isinstance(d["ngram_orders"], list):
            d["ngram_orders"] = tuple(d["ngram_orders"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(d.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown LMConfig fields: {sorted(unknown)}")
        return cls(**d)

    def with_updates(self, **kwargs: Any) -> LMConfig:
        """Return a copy of this frozen configuration with updated fields."""
        return replace(self, **kwargs)

    def validate(self) -> None:
        """Validate configuration invariants and raise `ValueError` on invalid settings."""
        if self.plugin is not None and not isinstance(self.plugin, str):
            raise ValueError("plugin must be a string or None")
        if self.softcap_mode not in ("tanh", "isru"):
            raise ValueError("Unknown softcap_mode")
        if self.lm_loss_mode not in ("cross_entropy", "spherical", "renyi", "tsallis_fy", "brier"):
            raise ValueError("Unknown lm_loss_mode")
        if self.lm_loss_mode == "spherical" and not self.lm_loss_alpha > 1.0:
            raise ValueError("spherical requires lm_loss_alpha > 1")
        if self.lm_loss_mode == "tsallis_fy" and not 1.0 < self.lm_loss_alpha <= 2.0:
            raise ValueError("tsallis_fy requires 1 < lm_loss_alpha <= 2")
        if self.lm_loss_mode == "renyi" and not 0.0 < self.lm_loss_alpha < 1.0:
            raise ValueError("renyi requires 0 < lm_loss_alpha < 1")
        if self.stable_gdn2_mode not in ("symmetric", "d_clamp", "j_proj", "ellipsoid"):
            raise ValueError("Unknown stable_gdn2_mode")
        if self.value_embed_pattern not in ("all", "ends"):
            raise ValueError("Unknown value_embed_pattern")
        if not (self.situ_beta1 > 0 and self.situ_beta2 > 0):
            raise ValueError("situ_beta1 and situ_beta2 must be positive")
        if self.paired_heads and self.n_heads % 2 != 0:
            raise ValueError("paired_heads requires even n_heads")
        if self.d_model % self.n_heads != 0 and self.mixer not in ("mla", "yoco", "yoco_pp"):
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        mixers = self.resolved_layer_mixers()
        if "kda" in mixers and self.chunk_size > 32:
            raise ValueError("KDA chunk_size should be <= 32 (16 recommended for FP32 range safety)")
        if (self.pe == "pope" or "pope" in self.resolved_layer_pes()) and (self.head_dim < 2 or self.head_dim % 2 != 0):
            raise ValueError("PoPE requires head_dim >= 2 and even head_dim")
        if self.kv_share_mode in ("cla", "ced") and self.n_layers < 2:
            raise ValueError("cla and ced kv_share_mode require n_layers >= 2")
        if not 0 < self.beta_max <= 1.95:
            raise ValueError("beta_max must stay in (0, 1.95] to avoid BF16 Householder reflection blow-up")
        if (
            self.loop_mode in ("prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt")
            and (self.loop_prelude_layers + self.loop_coda_layers) >= self.n_layers
        ):
            raise ValueError("P-R-C loop requires n_layers > loop_prelude_layers + loop_coda_layers")
        if self.loop_core_input not in ("prelude", "embedding"):
            raise ValueError("Unknown loop_core_input")
        if self.loop_block_coarsen < 0 or self.loop_final_mixture_branches < 1 or self.loopres_window < 0:
            raise ValueError("Invalid loop extension bounds")
        if self.loom_streams < 0:
            raise ValueError("loom_streams must be >= 0")
        if not (math.isfinite(self.attn_beta_max_scale) and self.attn_beta_max_scale >= 1.0):
            raise ValueError("attn_beta_max_scale must be finite >= 1.0")
        if self.moe_gate_norm_mode not in ("none", "pre_softmax", "post_topk", "sigmoid_norm"):
            raise ValueError("Unknown moe_gate_norm_mode")
        if self.moe_multihead_latent_heads < 0 or self.moe_mqb_histogram_bins < 0:
            raise ValueError("Invalid MoE extension bounds")
        if self.dsa_indexer_activation not in ("relu", "linear"):
            raise ValueError("Unknown dsa_indexer_activation")
        if self.norm_group_size < 1:
            raise ValueError("norm_group_size must be >= 1")
        if self.recurrent_state_quant not in ("none", "int8", "int4"):
            raise ValueError("Unknown recurrent_state_quant")
        if self.top_soft_order_k < 0:
            raise ValueError("top_soft_order_k must be >= 0")
        if self.linear_qk_norm not in ("default", "l2", "rmsnorm", "none"):
            raise ValueError("Unknown linear_qk_norm")
        if self.linear_out_norm not in ("default", "head_rmsnorm", "group_rmsnorm", "none"):
            raise ValueError("Unknown linear_out_norm")
        if not (math.isfinite(self.linear_expand_v) and self.linear_expand_v > 0):
            raise ValueError("linear_expand_v must be finite and > 0")
        if isinstance(self.titans_persistent_tokens, bool) or self.titans_persistent_tokens < 0:
            raise ValueError("titans_persistent_tokens must be >= 0")
        if self.titans_variant not in ("memory", "mac", "mag", "mal"):
            raise ValueError("Unknown titans_variant")
        if self.loop_mode == "foil" and self.moe_dense_prefix_layers >= self.n_layers:
            raise ValueError("Expert recurrence requires at least one expert layer")
        if self.moe_loop_router_mode not in ("shared", "per_step", "step_conditioned"):
            raise ValueError("Unknown loop router mode")
        if self.ouro_exit_mode not in ("softmax", "survival") or self.mtp_loss_weight < 0:
            raise ValueError("Invalid auxiliary objective configuration")
        if self.simplehc_group < 1 or self.msar_block_size_layers < 1:
            raise ValueError("Residual grouping sizes must be positive")
        if self.moe_num_zero_experts < 0 or not 0 < self.moe_top_p <= 1:
            raise ValueError("Invalid zero-expert nucleus routing configuration")
        if self.huginn_backprop_loops < 0 or self.huginn_mean <= 0 or self.huginn_sigma < 0:
            raise ValueError("Invalid Huginn recurrence configuration")
        if self.moe_expert_ffn not in ("swiglu", "relu2", "conv_swiglu", "situ_glu"):
            raise ValueError("moe_expert_ffn must be swiglu, relu2, conv_swiglu, or situ_glu")
        if self.attnres_init_mode not in ("zero", "prev_focus"):
            raise ValueError("Unknown attnres_init_mode")
        if self.residual_combine not in ("mean", "sum"):
            raise ValueError("residual_combine must be mean or sum")
        if not 0 < self.act_threshold <= 1:
            raise ValueError("act_threshold must be in (0, 1]")
        if self.moe_n_groups < 1 or not 1 <= self.moe_topk_groups <= self.moe_n_groups:
            raise ValueError("MoE group counts must satisfy 1 <= topk_groups <= n_groups")
        if self.moe_n_groups > 1 and self.ffn in ("moe", "latent_moe"):
            if self.moe_num_experts % self.moe_n_groups:
                raise ValueError("moe_num_experts must be divisible by moe_n_groups")
            if self.moe_top_k > self.moe_topk_groups * (self.moe_num_experts // self.moe_n_groups):
                raise ValueError("Selected groups must contain at least moe_top_k experts")
            if self.moe_balance in ("hash", "expert_choice", "zero_expert_top_p", "relu_routing"):
                raise ValueError("Group-limited routing requires a top-k router")
        if self.tpa_rank < 1 or self.hymba_meta_tokens < 0 or self.hnet_chunk_stride < 1:
            raise ValueError("Invalid tensor rank, meta-token count, or chunk stride")
        if self.use_hnet_chunk and self.n_layers >= 3 and self.loop_mode != "none":
            raise ValueError("Hierarchical chunking currently requires loop_mode=none")
        if self.kv_share_mode not in ("none", "cla", "ced"):
            raise ValueError("kv_share_mode must be none, cla, or ced")
        if not 1.0 <= self.precond_squash_x <= 2.0:
            raise ValueError("precond_squash_x must be in [1.0, 2.0]")
        if not (math.isfinite(self.gka_ridge_ratio) and self.gka_ridge_ratio > 0):
            raise ValueError("gka_ridge_ratio must be finite and positive")
        if self.gka_cheb_iters < 1:
            raise ValueError("gka_cheb_iters must be >= 1")
        if not 0 < self.twilight_top_p <= 1.0:
            raise ValueError("twilight_top_p must be in (0, 1.0]")
        if self.powlu_degree < 2:
            raise ValueError("powlu_degree must be >= 2")
        if self.attn_temp_mode not in ("none", "irope", "ssmax", "yarn_mscale"):
            raise ValueError("Unknown attn_temp_mode")
        if not (math.isfinite(self.attn_temp_scale) and self.attn_temp_scale >= 0):
            raise ValueError("attn_temp_scale must be finite and >= 0")
        if not (math.isfinite(self.attn_temp_floor) and self.attn_temp_floor > 0):
            raise ValueError("attn_temp_floor must be finite and > 0")
        if not (math.isfinite(self.hybrid_global_rope_base) and self.hybrid_global_rope_base >= 0):
            raise ValueError("hybrid_global_rope_base must be finite and >= 0")
        if self.attn_logit_softcap is not None and not (
            math.isfinite(self.attn_logit_softcap) and self.attn_logit_softcap >= 0
        ):
            raise ValueError("attn_logit_softcap must be None or finite >= 0")
        if self.kv_share_tail_layers < 0:
            raise ValueError("kv_share_tail_layers must be >= 0")
        if not (math.isfinite(self.lm_z_loss_coef) and self.lm_z_loss_coef >= 0):
            raise ValueError("lm_z_loss_coef must be finite and >= 0")
        if self.mtp_mode not in ("parallel_linear", "sequential_block", "top_soft"):
            raise ValueError("Unknown mtp_mode")
        if self.ffn in ("moe", "latent_moe") and (isinstance(self.moe_num_experts, bool) or self.moe_num_experts < 1):
            raise ValueError("moe_num_experts must be >= 1 for MoE")
        if isinstance(self.moe_num_experts, bool) or self.moe_num_experts < 0:
            raise ValueError("moe_num_experts must be >= 0")
        if isinstance(self.pko_long_layer_mod, bool) or self.pko_long_layer_mod < 1:
            raise ValueError("pko_long_layer_mod must be >= 1")
        if not (math.isfinite(self.q_scale) and self.q_scale > 0):
            raise ValueError("q_scale must be finite and positive")
        if self.ngram_inject not in ("embed", "source", "none"):
            raise ValueError("Unknown ngram_inject")
        if not self.ngram_orders or any(
            isinstance(o, bool) or not isinstance(o, int) or o < 1 for o in self.ngram_orders
        ):
            raise ValueError("ngram_orders must be a non-empty tuple of positive integers")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (self.ngram_rows, self.ngram_dim, self.ngram_heads)
        ):
            raise ValueError("ngram_rows, ngram_dim, and ngram_heads must be positive integers")
        if not math.isfinite(self.ngram_gain):
            raise ValueError("ngram_gain must be finite")
        if (
            isinstance(self.attnres_depth_heads, bool)
            or self.attnres_depth_heads < 1
            or self.d_model % self.attnres_depth_heads != 0
        ):
            raise ValueError("attnres_depth_heads must be a positive integer dividing d_model")
        if self.attnres_granularity not in ("sublayer", "layer"):
            raise ValueError("Unknown attnres_granularity")
        if isinstance(self.gated_norm_rank, bool) or self.gated_norm_rank < 1:
            raise ValueError("gated_norm_rank must be a positive integer")
        if isinstance(self.mhc_sinkhorn_iters, bool) or self.mhc_sinkhorn_iters < 1:
            raise ValueError("mhc_sinkhorn_iters must be a positive integer")
        positive_dims = (
            ("vocab_size", self.vocab_size),
            ("seq_len", self.seq_len),
            ("d_model", self.d_model),
            ("n_layers", self.n_layers),
            ("n_heads", self.n_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("d_ff", self.d_ff),
            ("conv_kernel_size", self.conv_kernel_size),
            ("sparse_block_size", self.sparse_block_size),
            ("sparse_topk", self.sparse_topk),
            ("window_size", self.window_size),
            ("moe_expert_dim", self.moe_expert_dim),
            ("moe_latent_dim", self.moe_latent_dim),
            ("kv_lora_rank", self.kv_lora_rank),
            ("q_lora_rank", self.q_lora_rank),
            ("engram_table_size", self.engram_table_size),
            ("engram_dim", self.engram_dim),
            ("mup_base_width", self.mup_base_width),
        )
        for field_name, val in positive_dims:
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.rope_head_dim < 0:
            raise ValueError("rope_head_dim must be >= 0")
        if self.sparsity_ratio is not None and not (
            math.isfinite(self.sparsity_ratio) and 0.0 < float(self.sparsity_ratio) <= 1.0
        ):
            raise ValueError("sparsity_ratio must be None or in (0, 1]")
        if (
            not isinstance(self.window_pattern, str)
            or not self.window_pattern
            or not set(self.window_pattern) <= {"S", "L"}
        ):
            raise ValueError("window_pattern must be a non-empty string of 'S' and 'L'")
        if self.window_pattern != "L" and (self.layer_mixers or self.hybrid_global_every > 0):
            raise ValueError("window_pattern cannot be combined with explicit layer_mixers or hybrid_global_every")
        valid_precisions = {
            "fp32",
            "bf16",
            "fp16",
            "fp8_tensor",
            "fp8_block",
            "mxfp8",
            "mxfp4_rht",
            "nvfp4",
            "four_over_six",
        }
        if self.precision_sim not in valid_precisions:
            raise ValueError(f"Unknown precision_sim: {self.precision_sim}")
        valid_kv_quants = {"none", "fp8_e4m3", "k_smooth_fp8", "kivi_int4", "kivi_int2", "qjl_1bit", "turboquant_3bit"}
        if self.kv_quant_mode not in valid_kv_quants:
            raise ValueError(f"Unknown kv_quant_mode: {self.kv_quant_mode}")
        if self.stochastic_rounding and self.precision_sim == "fp32":
            raise ValueError("stochastic_rounding requires precision_sim != 'fp32'")
        if self.replay_ssm:
            from .mixers.linear import LINEAR_MIXER_TYPES

            if not any(m in LINEAR_MIXER_TYPES or m in ("lfm2_conv", "hymba") for m in mixers):
                raise ValueError("replay_ssm requires a recurrent/SSM mixer")
        if self.kv_mirror:
            from .mixers.attention import _NON_STD_KV_MIXERS
            from .mixers.linear import LINEAR_MIXER_TYPES
            from .mixers.sparse import SPARSE_MIXER_TYPES

            if not any(
                m == "kv_mirror"
                or (m not in _NON_STD_KV_MIXERS and m not in LINEAR_MIXER_TYPES and m not in SPARSE_MIXER_TYPES)
                for m in mixers
            ):
                raise ValueError("kv_mirror requires at least one attention mixer supporting KV mirroring")
