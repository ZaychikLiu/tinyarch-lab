"""Small, reproducible architecture presets for local comparisons.

These configurations demonstrate mechanisms, not published checkpoint recipes.
An empty ``arxiv_id`` means that no single paper is asserted for that composition.
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import LMConfig

if TYPE_CHECKING:
    from .lm import ModularLM


PRESETS: dict[str, LMConfig] = {}
PRESET_META: dict[str, dict[str, str]] = {}


ALLOWED_TIERS = ("flagship", "reference", "study", "archive")
_BUILTIN_METHODS_ROOT = Path(__file__).resolve().parents[1] / "methods"


def _register(
    name: str,
    family: str,
    title: str,
    tagline: str,
    chapter: str,
    mechanism: str,
    caveat: str,
    arxiv_id: str = "",
    public_url: str = "",
    tier: str = "study",
    **options: Any,
) -> None:
    if tier not in ALLOWED_TIERS:
        raise ValueError(f"Invalid preset tier {tier!r}; expected one of {ALLOWED_TIERS}")
    is_builtin_plugin = (_BUILTIN_METHODS_ROOT / name / "method.json").is_file()
    plugin = options.pop("plugin", name if is_builtin_plugin else "")
    config = LMConfig(
        name=name,
        family=family,
        description=tagline,
        plugin=plugin,
        n_kv_heads=options.pop("n_kv_heads", 2),
        **options,
    )
    config.validate()
    PRESETS[name] = config
    PRESET_META[name] = {
        "family": family,
        "title": title,
        "tagline": tagline,
        "domain_code": chapter,
        "arxiv_id": arxiv_id,
        "key_mechanism": mechanism,
        "design_caveat": caveat,
        "tier": tier,
    }
    if public_url:
        PRESET_META[name]["public_url"] = public_url


_register(
    "dense_gqa",
    "baseline",
    "Dense GQA",
    "A compact grouped-query baseline.",
    "1.3",
    "Two KV heads serve four query heads.",
    "Grouping reduces KV storage, not the quadratic attention map.",
    "2305.13245",
)
_register(
    "dense_mha",
    "baseline",
    "Dense MHA",
    "A full multi-head attention baseline.",
    "1.4",
    "Independent keys and values for each attention head.",
    "Quadratic attention remains the reference cost.",
    "1706.03762",
    mixer="mha",
    n_kv_heads=4,
)

_register(
    "gdn",
    "linear",
    "Gated DeltaNet",
    "Gated delta-rule recurrent memory.",
    "1.1",
    "Decay plus delta updates replace a growing KV cache.",
    "Keep beta below 2 and use short convolution on keys.",
    "2412.06464",
    mixer="gdn",
    pe="nope",
)
_register(
    "kda",
    "linear",
    "Kimi Delta Attention",
    "Channel-dependent recurrent decay.",
    "1.1",
    "Fine-grained decay controls a delta-rule memory.",
    "Use small chunks and a safe log-decay floor.",
    mixer="kda",
    pe="nope",
)
_register(
    "deltanet",
    "linear",
    "DeltaNet",
    "Associative memory with delta updates.",
    "1.1",
    "Prediction-error updates overwrite redundant key associations.",
    "State size is fixed; exact arbitrary token retrieval is not guaranteed.",
    mixer="deltanet",
    pe="nope",
)
_register(
    "gla",
    "linear",
    "Gated Linear Attention",
    "Data-dependent forgetting in linear attention.",
    "1.1",
    "Gates control recurrent state retention.",
    "Recurrent and chunkwise paths should agree numerically.",
    "2312.06635",
    mixer="gla",
    pe="nope",
)
_register(
    "mamba2",
    "linear",
    "Mamba-2",
    "State-space token mixing.",
    "1.1",
    "Structured state-space recurrence with input-dependent controls.",
    "This micro implementation is not a fused production kernel.",
    "2405.21060",
    mixer="mamba2",
    pe="nope",
)

_register(
    "dsa",
    "sparse",
    "DeepSeek Sparse Attention",
    "A lightweight indexer selects token context.",
    "1.2",
    "Indexed top-k token selection precedes attention.",
    "Indexer overhead can dominate at short sequence lengths.",
    mixer="dsa",
)
_register(
    "nsa",
    "sparse",
    "Native Sparse Attention",
    "Compression, selection, and local context.",
    "1.2",
    "Combines block-level context selection with a local window.",
    "A dense reference mask does not demonstrate sparse-kernel speedups.",
    "2502.11089",
    mixer="nsa",
)
_register(
    "moba",
    "sparse",
    "Mixture of Block Attention",
    "Content-based block routing.",
    "1.2",
    "Queries attend to selected causal context blocks.",
    "Block size and selection overhead matter for realized efficiency.",
    "2502.13189",
    mixer="moba",
)

_register(
    "mla",
    "kv_friendly",
    "Multi-head Latent Attention",
    "Compress the persistent KV representation.",
    "1.3",
    "Low-rank latent KV projections with decoupled rotary dimensions.",
    "Do not add QK normalization to MLA without checking absorption semantics.",
    "2405.04434",
    mixer="mla",
    qk_norm=False,
)
_register(
    "yoco",
    "kv_friendly",
    "YOCO",
    "Cache once across the decoder midpoint.",
    "1.3",
    "A self-decoder supplies shared KV to the cross-decoder.",
    "Cross-decoder layers must consume the midpoint cache causally.",
    "2405.05254",
    mixer="yoco",
)
_register(
    "yoco_pp",
    "kv_friendly",
    "YOCO++",
    "Shared cross-layer decoder context.",
    "1.3",
    "A shared KV boundary separates self and cross decoding.",
    "Treat this as a mechanism demonstration, not a checkpoint reproduction.",
    mixer="yoco_pp",
)

_register(
    "hybrid_kda_mla_3_1",
    "hybrid",
    "KDA + MLA (3:1)",
    "Three recurrent layers followed by latent attention.",
    "1.1 / 1.3",
    "Periodic global attention supplements recurrent memory.",
    "The global layer uses NoPE and disables MLA QK normalization.",
    mixer="kda",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="mla",
    hybrid_global_pe="nope",
    qk_norm=False,
)
_register(
    "hybrid_gdn_full_3_1",
    "hybrid",
    "GDN + Full Attention (3:1)",
    "Three delta layers followed by global attention.",
    "1.1 / 1.4",
    "Full attention periodically restores token-addressable context.",
    "The global layer still incurs sequence-dependent KV storage.",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="nope",
)

_register(
    "hc",
    "residual",
    "Hyper-Connections",
    "Learned interactions between parallel residual streams.",
    "2.4",
    "Dynamic and static pre, post, and residual routing matrices.",
    "Unconstrained stream mixing can amplify hidden-state magnitudes.",
    "2409.19606",
    residual="hc",
)
_register(
    "mhc",
    "residual",
    "Manifold Hyper-Connections",
    "Doubly stochastic residual stream mixing.",
    "2.4",
    "Sinkhorn projects residual routing onto the Birkhoff polytope.",
    "Finite Sinkhorn iterations approximate the row/column constraints.",
    residual="mhc",
)
_register(
    "attnres",
    "residual",
    "Attention Residuals",
    "Learned attention over depth.",
    "2.4",
    "Each sublayer queries RMS-normalized depth keys.",
    "Queries start near zero; normalize keys before the depth dot product.",
    residual="attnres",
)
_register(
    "block_attnres",
    "residual",
    "Block Attention Residuals",
    "Attend over grouped depth sources.",
    "2.4",
    "Block aggregation reduces the number of depth-attention sources.",
    "Keep the current block causal and RMS-normalize all depth keys.",
    residual="block_attnres",
)

_register(
    "moe_aux_free",
    "moe",
    "Auxiliary-free MoE",
    "Fine-grained experts with unbiased output weights.",
    "2.1",
    "Top-k selection uses balancing bias; combination uses unbiased scores.",
    "Run router arithmetic in FP32 and update balancing bias after the training step.",
    "2412.19437",
    ffn="moe",
    moe_balance="aux_free",
)
_register(
    "latent_moe",
    "moe",
    "Latent MoE",
    "Dispatch experts in a narrower latent space.",
    "2.1",
    "Down-project before expert routing and up-project the combined result.",
    "Latent compression changes the expert capacity; compare active parameters.",
    ffn="latent_moe",
    moe_balance="aux_loss",
)
_register(
    "moe_hash",
    "moe",
    "Hash-routed MoE",
    "Deterministic token-ID expert selection.",
    "2.1",
    "A static token-to-expert mapping replaces learned top-k selection.",
    "Hash routing requires token IDs and may reflect vocabulary frequency imbalance.",
    ffn="moe",
    moe_balance="hash",
)

_register(
    "loop_prc",
    "looped",
    "Prelude–Recurrent–Coda",
    "Repeat a tied core between untied endpoints.",
    "2.2",
    "One prelude layer, a two-layer recurrent core, and one coda layer.",
    "Repeated compute does not add independent parameters.",
    loop_mode="prc",
    loop_repeats=3,
)
_register(
    "loop_ouro",
    "looped",
    "Ouro Multi-exit",
    "Learn a distribution over recurrent exits.",
    "2.2",
    "Per-step halting weights combine all exit losses.",
    "Training must supervise all exits and include the halting entropy term.",
    loop_mode="ouro",
    loop_repeats=3,
)
_register(
    "loop_mor",
    "looped",
    "Mixture of Recursions",
    "Route individual tokens through repeated depth.",
    "2.2",
    "A lightweight halting router controls token recursion.",
    "Masked reference execution does not imply sparse-kernel compute savings.",
    loop_mode="mor",
    loop_repeats=3,
)
_register(
    "loop_deeploop",
    "looped",
    "DeepLoop",
    "Scaled residuals stabilize a tied repeated stack.",
    "2.2",
    "Residual branches scale as 1 / sqrt(2 R).",
    "Use the square-root exponent rather than a fourth-root scale.",
    loop_mode="deeploop",
    loop_repeats=3,
)

_register(
    "engram_gqa",
    "memory",
    "Engram + GQA",
    "Hashed local language memory beside attention.",
    "2.3",
    "Multi-head n-gram lookup with contextual gating and causal convolution.",
    "N-gram table parameters must be excluded from weight decay.",
    memory_aug="engram",
)
_register(
    "memory_attn_gqa",
    "memory",
    "Memory Attention + GQA",
    "Augment values with token-indexed memory.",
    "2.3",
    "RMS-normalized token memory is projected into KV value space.",
    "Exclude memory tables from weight decay and preserve causal attention.",
    memory_aug="memory_attn",
)


# These are compact mechanism studies, not copies of upstream training budgets.
# Cost audits trace each configuration; calibration to an anchor is a separate step.
_EXACT_TITLES = {
    "ttt_linear": "TTT-Linear",
    "ttt_mlp": "TTT-MLP",
    "mom_sse": "MoM-SSE",
    "kda_no_ve": "KDA (no VE)",
    "mha_no_ve": "MHA (no VE)",
    "kv_mirror": "KV Mirror",
    "kv_equal_gqa": "KV-Equal GQA",
    "moba_moe": "MoBA-MoE",
    "yoco_swa": "YOCO-SWA",
    "ham_lola": "HAM-LoLA",
    "log_linear": "Log-Linear",
    "lr_attnres": "LR-AttnRes",
    "mhc_lite": "mHC-Lite",
    "go_mhc": "go-mHC",
    "smear_backout_gqa": "Smear + Backout GQA",
    "m2rnn_gdn_hybrid": "M2RNN + GDN Hybrid",
    "hybrid_rwkv7_gqa_3_1": "RWKV-7 + GQA (3:1)",
    "hybrid_mamba3_mla_3_1": "Mamba-3 + MLA (3:1)",
    "olmicro_gdn_4_1": "OLMicro GDN (4:1)",
    "gdn_hybrid": "GDN Hybrid (3:1)",
    "kda_hybrid": "KDA Hybrid (3:1)",
    "stable_gdn2_dclamp": "Stable GDN-2 (d-clamp)",
    "stable_gdn2_jproj": "Stable GDN-2 (j-proj)",
    "half_trunc_rope_gqa": "Half-Truncated RoPE GQA",
    "qwen3_next_hybrid": "Qwen3-Next Hybrid",
    "deepseek_v3_group_moe": "DeepSeek-V3 Group MoE",
    "moe_post_topk_norm": "MoE Post-Top-K Norm",
    "top_soft_gqa": "TOP-Soft GQA",
    "mh_latent_moe": "MH-Latent MoE",
    "ple_stem_gqa": "PLE-Stem GQA",
    "loop_ut_act": "Loop UT-ACT",
    "loop_shift1_fbt": "Loop Shift-1 FBT",
    "unet_skip": "U-Net Skip",
    "param_free_rms_gqa": "Param-Free RMS GQA",
}


def _display_title(name: str) -> str:
    """Render study identifiers as readable, distinct display titles."""
    if name in _EXACT_TITLES:
        return _EXACT_TITLES[name]
    words = {
        "gqa": "GQA",
        "mla": "MLA",
        "moe": "MoE",
        "mtp": "MTP",
        "gdn": "GDN",
        "gdn2": "GDN-2",
        "kda": "KDA",
        "dsa": "DSA",
        "nsa": "NSA",
        "mha": "MHA",
        "mqa": "MQA",
        "swa": "SWA",
        "rwkv7": "RWKV-7",
        "mlstm": "mLSTM",
        "hymba": "Hymba",
        "attnres": "AttnRes",
        "mhc": "mHC",
        "hc": "HC",
        "qk": "QK",
        "qknorm": "QK Norm",
        "nope": "NoPE",
        "ffn": "FFN",
        "tpa": "TPA",
        "pkm": "PKM",
        "oe": "OE",
        "fope": "FoPE",
        "yarn": "YaRN",
        "alibi": "ALiBi",
        "rope": "RoPE",
        "csa2": "CSA-2",
        "ksa": "KSA",
        "nha": "NHA",
        "cyfa": "CyFA",
        "gsa2": "GSA-2",
        "kla": "KLA",
        "eda": "EDA",
        "ddl": "DDL",
        "dyt": "DyT",
        "derf": "Derf",
        "hnet": "H-Net",
        "remoe": "ReMoE",
        "denseformer": "DenseFormer",
        "laurel": "LAuReL",
        "retnet": "RetNet",
        "elu": "ELU",
        "gsa": "GSA",
        "hgrn2": "HGRN2",
        "mamba2": "Mamba-2",
        "mamba3": "Mamba-3",
        "deltanet": "DeltaNet",
        "deltaproduct": "DeltaProduct",
        "path": "PaTH",
        "mesanet": "MesaNet",
        "lact": "LaCT",
        "qsa": "QSA",
        "cobs": "COBS",
        "gva": "GVA",
        "fox": "FoX",
        "fix": "FiX",
        "lfm2": "LFM2",
        "hysparse2": "HySparse2",
        "gau": "GAU",
        "relu2": "ReLU2",
        "mova": "MoVA",
        "kv": "KV",
        "sssl": "SSSL",
        "ve": "VE",
        "moba": "MoBA",
        "simplehc": "SimpleHC",
        "msar": "MSAR",
        "xhc": "xHC",
        "mhar": "MHAR",
        "moda": "MoDA",
        "ngpt": "nGPT",
        "whitematter": "WhiteMatter",
        "abcd": "ABCD",
        "xsa": "XSA",
        "mqb": "MQB",
        "t3": "T3",
        "r4": "r=4",
        "plt": "PLT",
        "discoloop": "DiscoLoop",
        "foil": "FOIL",
        "xgram": "XGram",
        "grape": "GRAPE",
        "drope": "DroPE",
        "rope2d": "RoPE-2D",
        "cplm": "CPLM",
        "sps": "SPS",
        "prc": "PRC",
        "adaln": "AdaLN",
        "ouro": "Ouro",
        "mor": "MoR",
        "urm": "URM",
        "yoco": "YOCO",
        "u": "U",
        "maglev": "MAGLEV",
        "qwen3": "Qwen3",
        "minimax": "MiniMax",
        "deepnorm": "DeepNorm",
        "perinorm": "PeriNorm",
        "avnorm": "AVNorm",
        "seednorm": "SeedNorm",
        "rmsnorm": "RMSNorm",
        "situ": "SiTU",
        "glu": "GLU",
        "mudd": "MUDD",
        "isru": "ISRU",
        "fy": "FY",
        "molt": "MoLT",
        "ar": "AR",
        "ldm": "LDM",
        "rirope": "RI-RoPE",
        "repo": "RePO",
        "hca": "HCA",
        "dyisru": "DyISRU",
        "looptitan": "LoopTitan",
        "multimax": "MultiMax",
        "swiglu": "SwiGLU",
        "deltaformer": "DeltaFormer",
    }
    return " ".join(words.get(word, word.capitalize()) for word in name.split("_"))


def _study(name: str, family: str, mechanism: str, **options: Any) -> None:
    chapters = {
        "linear": "1.1",
        "sparse": "1.2",
        "kv_friendly": "1.3",
        "baseline": "1.4",
        "others": "1.4",
        "hybrid": "1.1 / 1.2",
        "residual": "2.4",
        "moe": "2.1",
        "looped": "2.2",
        "memory": "2.3",
    }
    _register(
        name,
        family,
        _display_title(name),
        mechanism,
        chapters[family],
        mechanism,
        "Reference mechanism study; calibrate cost before comparing quality.",
        **options,
    )


_study(
    "dense_full",
    "baseline",
    "Full causal multi-head attention with value embeddings.",
    mixer="mha",
    n_kv_heads=4,
    use_value_embed=True,
)
_study(
    "dense_sssl",
    "others",
    "Three sliding-window layers followed by full attention.",
    mixer="swa",
    hybrid_global_every=4,
    hybrid_global_pe="rope",
    use_value_embed=True,
)
_study("mha_no_ve", "baseline", "Full multi-head attention without value embeddings.", mixer="mha", n_kv_heads=4)
_study("dense_mqa", "kv_friendly", "A single KV head shared by every query head.", mixer="mqa", n_kv_heads=1)
for _name, _pe, _norm in (("mla_nope", "nope", False), ("mla_qknorm", "rope", True), ("mla_nope_qknorm", "nope", True)):
    _study(
        _name,
        "kv_friendly",
        "Latent KV attention with an explicit positional/QK-norm ablation.",
        mixer="mla",
        pe=_pe,
        qk_norm=_norm,
        mla_qk_norm=_norm,
        mla_absorb_decode=not _norm,
        rope_head_dim=0 if _pe == "nope" else 16,
    )

for _name in (
    "retnet",
    "elu_linear",
    "elu_norm",
    "elu_qknorm",
    "gsa",
    "rwkv7",
    "hgrn2",
    "mamba3",
    "deltaproduct",
    "path",
    "mesanet",
    "log_linear",
    "gdn2",
    "mom_sse",
    "comba",
    "rodimus",
    "ham_lola",
    "ttt_linear",
    "ttt_mlp",
    "titans",
    "lact",
):
    _study(
        _name,
        "linear",
        f"{_name} causal recurrent token mixing.",
        mixer={"mom_sse": "mom", "ham_lola": "ham"}.get(_name, _name),
        pe="nope",
    )
_study(
    "kda_no_ve", "linear", "KDA without token-indexed value embeddings.", mixer="kda", pe="nope", use_value_embed=False
)
_study("gsa_qknorm", "linear", "Gated slot attention with QK normalization.", mixer="gsa", pe="nope", qk_norm=True)
for _name in ("qsa", "seer", "cobs_sparse"):
    _study(_name, "sparse", f"{_name} causal context selection.", mixer="cobs" if _name == "cobs_sparse" else _name)
for _name in (
    "swa",
    "gva",
    "fox",
    "fix",
    "wall_attn",
    "multimax",
    "lfm2_conv",
    "hysparse2",
    "entmax_attn",
    "gau_relu2",
    "row_l2_attn",
    "mova",
    "kv_mirror",
):
    _study(
        _name,
        "kv_friendly" if _name in ("gva", "mova", "kv_mirror") else "others",
        f"{_name} attention mechanism ablation.",
        mixer=_name,
    )
_study("diff_attn_v2_gqa", "others", "Differential attention V2 with grouped KV heads.", use_diff_attn_v2=True)

_study(
    "deltanet_hybrid",
    "hybrid",
    "Delta recurrence interleaved with exact global attention.",
    mixer="deltanet",
    pe="nope",
    hybrid_global_every=4,
)
_study(
    "gdn_hybrid_swa",
    "hybrid",
    "Alternating gated delta recurrence and sliding-window attention.",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=2,
    hybrid_global_mixer="swa",
    hybrid_global_pe="rope",
)
_study(
    "qsa_hybrid",
    "hybrid",
    "Three gated delta layers followed by pooled sparse retrieval.",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="qsa",
)
_study(
    "moba_hybrid",
    "hybrid",
    "Block-routed attention followed by a full attention layer.",
    mixer="moba",
    hybrid_global_every=4,
    hybrid_global_pe="rope",
)
for _name, _base in (("gdn_hybrid", "hybrid_gdn_full_3_1"), ("kda_hybrid", "hybrid_kda_mla_3_1")):
    PRESETS[_name] = PRESETS[_base].with_updates(name=_name)
    PRESET_META[_name] = {**PRESET_META[_base], "title": _display_title(_name)}

_study("residual_standard", "residual", "Standard pre-normalized residual addition.", residual="prenorm")
for _name, _residual in (
    ("simplehc", "simple_hc"),
    ("msar", "msar"),
    ("mhc_lite", "mhc_lite"),
    ("go_mhc", "go_mhc"),
    ("xhc", "xhc"),
    ("mhar", "mhar"),
    ("lr_attnres", "lr_attnres"),
    ("moda", "moda"),
    ("ngpt", "ngpt"),
    ("unet_skip", "unet_skip"),
    ("whitematter", "whitematter"),
):
    _study(_name, "residual", f"{_name} depth information routing.", residual=_residual)
for _name in ("attnres_canon_abcd", "attnres_full_canon_abcd"):
    _study(
        _name,
        "residual",
        (
            "Grouped block attention over depth with causal Canon A/B/C/D filters."
            if _name == "attnres_canon_abcd"
            else "Full attention over depth with causal Canon A/B/C/D filters."
        ),
        residual="block_attnres" if _name == "attnres_canon_abcd" else "attnres",
        canon_abcd=True,
        ffn="relu2",
    )
_study("gated_attention", "others", "Elementwise gating of attention output.", output_gate="elementwise")
_study("gated_attention_headwise", "others", "One attention output gate per head.", output_gate="headwise")
_study(
    "inkling_rel",
    "others",
    "Query-dependent learned relative positional attention.",
    mixer="inkling_rel",
    pe="nope",
    inkling_d_rel=16,
    inkling_rel_extent=2048,
)
_study("xsa", "others", "Remove the self-value projection in FP32.", use_xsa=True)

for _name, _balance in (("moe_quantile", "quantile"), ("moe_mqb", "mqb"), ("moe_zero_top_p", "zero_expert_top_p")):
    _study(_name, "moe", f"Sparse expert dispatch with {_balance} balancing.", ffn="moe", moe_balance=_balance)
_study("moe_shared_pool", "moe", "Experts shared between transformer layers.", ffn="moe", moe_shared_pool=True)
_study(
    "t3_moe_relu2",
    "moe",
    "Compact T3-style MoE shell with a dense first layer.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
)
_study(
    "t3_hybrid_kda_dsa_moe",
    "hybrid",
    "Three KDA layers and one DSA layer over an expert FFN.",
    mixer="kda",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="dsa",
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
)
_study(
    "t3_looped_moe",
    "looped",
    "Shared expert core repeated between independent endpoints.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
    loop_mode="prc",
    loop_repeats=2,
)
for _name, _mode in (
    ("loop_fixed_recursive", "fixed_recursive"),
    ("loop_huginn", "huginn"),
    ("loop_ut_act", "ut_act"),
    ("loop_loopformer", "loopformer"),
    ("loop_circle", "circle"),
    ("loop_plt", "plt"),
    ("loop_discoloop", "discoloop"),
    ("loop_foil", "foil"),
    ("loop_shift1_fbt", "shift1_fbt"),
):
    _study(
        _name,
        "looped",
        f"Tied depth with {_mode} recurrence.",
        loop_mode=_mode,
        loop_repeats=3,
        ffn="moe" if _mode == "foil" else "swiglu",
    )
for _name, _memory in (
    ("xgram_gqa", "xgram"),
    ("pkm_gqa", "pkm"),
    ("ple_stem_gqa", "ple_stem"),
    ("cartridge_gqa", "cartridge"),
):
    _study(_name, "memory", f"Grouped-query attention with {_memory} external memory.", memory_aug=_memory)
for _name, _pe in (("grape_gqa", "grape"), ("drope_gqa", "drope"), ("rope2d_gqa", "rope_2d")):
    _study(_name, "others", f"Grouped-query attention with {_pe} positions.", pe=_pe)
_study("cplm_gqa", "memory", "Copy-paste language model output head.", use_cplm_head=True)
_study(
    "smear_backout_gqa", "memory", "Causal input smear and learned output backout.", use_smear=True, use_backout=True
)
_study("sps_gqa", "memory", "Separate prediction stream with grouped-query attention.", use_sps_stream=True)


_register(
    "stable_gdn2",
    "linear",
    "Stable Gated DeltaNet-2",
    "Symmetric erase with decay-constrained recurrent writes.",
    "1.1",
    "Normalized symmetric erase and bounded writes control recurrent state growth.",
    "The square-root growth bound assumes bounded input writes; verify FP32 chunk/recurrent parity.",
    "2611.34051",
    mixer="stable_gdn2",
    pe="nope",
)
_register(
    "model_carving",
    "residual",
    "Model Carving",
    "Learn static sublayer gates with a sparsity penalty.",
    "2.4",
    "Clamped mixer and FFN gates expose removable sublayers during training.",
    "Soft gates alone do not save runtime FLOPs; prune selected sublayers before deployment.",
    "2611.27962",
    carving_gates=True,
)
_register(
    "model_carving_attnres",
    "residual",
    "Model Carving + Block AttnRes",
    "Static sublayer gates with grouped depth attention.",
    "2.4",
    "Combine clamped sublayer gates with attention over grouped depth sources.",
    "Measure quality after pruning and retain the depth-source semantics.",
    "2611.27962",
    residual="block_attnres",
    carving_gates=True,
)
_register(
    "loop_urm",
    "looped",
    "Universal Reasoning Model",
    "Causal ConvSwiGLU with truncated loop backpropagation.",
    "2.2",
    "Repeat a tied core four times and backpropagate through the final two iterations.",
    "Truncation reduces gradient history, not the number of forward loop executions.",
    "2512.14693",
    ffn="conv_swiglu",
    loop_mode="fixed_recursive",
    loop_repeats=4,
    loop_truncate_bptt=2,
)


_study("loop_prc_moe", "looped", "Sparse experts in a tied recurrent core.", ffn="moe", loop_mode="prc", loop_repeats=3)
_study(
    "loop_loom_moe",
    "looped",
    "Iteration-specific routers with normalized expert outputs.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    moe_loop_router_mode="per_step",
    moe_post_norm=True,
)
_study(
    "loop_iter_adaln_moe",
    "looped",
    "Iteration-conditioned normalization with sparse experts.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    loop_iter_adaln=True,
)
_study(
    "loop_latent_moe",
    "looped",
    "Recurrent expert dispatch in a compressed latent space.",
    ffn="latent_moe",
    loop_mode="prc",
    loop_repeats=3,
)
_study(
    "loop_shared_pool_moe",
    "looped",
    "A shared expert pool across recurrent layers.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    moe_shared_pool=True,
)
_study(
    "loop_hybrid_kda_mla_moe",
    "looped",
    "Recurrent and latent attention with a shared global cache.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    layer_mixers=("gqa", "kda", "mla", "gqa"),
    pe="nope",
    loop_share_global_kv=True,
    qk_norm=False,
)
_study(
    "loop_attnres_moe",
    "looped",
    "Iteration-specific depth attention with sparse experts.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    residual="block_attnres",
    loop_untie_attnres_queries=True,
)
_study(
    "loop_mhc_moe",
    "looped",
    "Recurrent sparse experts with manifold residual routing.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    residual="mhc",
)
_study(
    "loop_engram_moe",
    "looped",
    "Recurrent sparse experts with hashed n-gram memory.",
    ffn="moe",
    loop_mode="prc",
    loop_repeats=3,
    memory_aug="engram",
)
_study("engram_moe", "moe", "Sparse experts augmented with hashed n-gram memory.", ffn="moe", memory_aug="engram")
_study(
    "loop_ouro_moe",
    "looped",
    "Multi-exit supervision of recurrent sparse experts.",
    ffn="moe",
    loop_mode="ouro",
    loop_repeats=3,
)
_study(
    "loop_mor_moe",
    "looped",
    "Token-wise adaptive recursion through sparse experts.",
    ffn="moe",
    loop_mode="mor",
    loop_repeats=3,
)
_study(
    "loop_urm_moe",
    "looped",
    "Convolutional experts with truncated recurrent backpropagation.",
    ffn="moe",
    moe_expert_ffn="conv_swiglu",
    loop_mode="fixed_recursive",
    loop_repeats=4,
    loop_truncate_bptt=2,
)
_study(
    "loop_yoco_u_moe",
    "looped",
    "Repeated self decoding with one shared cross-decoder cache.",
    ffn="moe",
    mixer="yoco",
    loop_mode="yoco_u",
    loop_repeats=3,
)


# Additional portable mechanism studies; compositions assert no single paper.
_study("csa2", "sparse", "CSA2 causal attention reference.", mixer="csa2")
_study("ksa", "sparse", "KSA causal attention reference.", mixer="ksa")
_study("maglev", "sparse", "MAGLEV causal attention reference.", mixer="maglev")
_study("nha", "sparse", "NHA causal attention reference.", mixer="nha")
_study(
    "nsa_mla",
    "sparse",
    "NSA context selection with QK normalization; latent KV compression is not implemented in this composition.",
    mixer="nsa",
    qk_norm=True,
)
_study(
    "dsa_moe",
    "sparse",
    "Sparse context selection with auxiliary-free expert routing.",
    mixer="dsa",
    ffn="moe",
    moe_balance="aux_free",
)
_study(
    "moba_moe",
    "sparse",
    "Sparse context selection with auxiliary-free expert routing.",
    mixer="moba",
    ffn="moe",
    moe_balance="aux_free",
)
_study(
    "remoe",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="relu_routing",
)
_study(
    "deepseek_v3_group_moe",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    moe_num_experts=8,
    moe_top_k=2,
    moe_n_groups=4,
    moe_topk_groups=2,
    moe_num_shared=1,
)
_study(
    "qwen3_moe_gated_shared",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    moe_num_shared=1,
    moe_shared_gate=True,
)
_study(
    "moe_expert_choice",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="expert_choice",
    moe_expert_choice_causal=True,
)
_study(
    "moe_conv_swiglu",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    moe_expert_ffn="conv_swiglu",
)
_study(
    "moe_mtp",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    use_mtp_heads=True,
)
_study(
    "moe_fine_grained",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    moe_num_experts=16,
    moe_top_k=4,
)
_study(
    "moe_attnres",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    residual="block_attnres",
)
_study(
    "moe_mhc",
    "moe",
    "Compact expert-routing mechanism study; not a published checkpoint recipe.",
    ffn="moe",
    moe_balance="aux_free",
    residual="mhc",
)
_study("hymba", "hybrid", "Parallel attention and state-space heads with causal prefix meta tokens.", mixer="hymba")
_study(
    "qwen3_next_hybrid",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
    ffn="moe",
    moe_balance="aux_free",
    moe_num_shared=1,
    moe_shared_gate=True,
    output_gate="elementwise",
)
_study(
    "minimax_lightning_hybrid",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="lightning",
    pe="nope",
    hybrid_global_every=8,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=8,
    ffn="moe",
    moe_balance="aux_free",
)
_study(
    "jamba_mamba2_hybrid",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="mamba2",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
    ffn="moe",
    moe_balance="aux_free",
)
_study(
    "zamba_hybrid",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="mamba2",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
)
_study(
    "hybrid_rwkv7_gqa_3_1",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="rwkv7",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
)
_study(
    "hybrid_mamba3_mla_3_1",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="mamba3",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="mla",
    hybrid_global_pe="rope",
    n_layers=4,
    qk_norm=False,
)
_study(
    "hybrid_titans_swa",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="titans",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="swa",
    hybrid_global_pe="rope",
    n_layers=4,
)
_study(
    "hybrid_gdn2_dsa_moe",
    "hybrid",
    "Periodic attention supplements recurrent token mixing; a mechanism study rather than checkpoint reproduction.",
    mixer="gdn2",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="dsa",
    hybrid_global_pe="rope",
    n_layers=4,
    ffn="moe",
    moe_balance="aux_free",
)
_study(
    "tpa",
    "kv_friendly",
    "Contextual low-rank head and feature factors reconstruct attention keys and values.",
    mixer="tpa",
)
_study(
    "mla_absorb",
    "kv_friendly",
    "Latent attention with absorbed content keys for single-token decode.",
    mixer="mla",
    mla_absorb_decode=True,
    mla_qk_norm=False,
    qk_norm=False,
)
_study("kv_equal_gqa", "kv_friendly", "Grouped-query attention with tied key/value projections.", kv_equal=True)
_study("orthros", "kv_friendly", "Orthros attention reference.", mixer="orthros")
_study(
    "yoco_swa",
    "kv_friendly",
    "One sliding-window layer precedes the YOCO self-decoder cache boundary and shared cross-decoder.",
    mixer="yoco",
    layer_mixers=("swa", "yoco", "yoco", "yoco"),
)
_study(
    "tpa_moe",
    "kv_friendly",
    "Tensor-product attention with auxiliary-free expert routing.",
    mixer="tpa",
    ffn="moe",
    moe_balance="aux_free",
)
_study("hnet_chunk_gqa", "memory", "Causal chunked processing around grouped-query attention.", use_hnet_chunk=True)
_study("oe_gqa", "memory", "Over-encoding memory with grouped-query attention.", memory_aug="oe")
_study(
    "engram_mla",
    "memory",
    "Hashed n-gram memory with latent attention.",
    mixer="mla",
    memory_aug="engram",
    qk_norm=False,
)
_study(
    "pkm_moe",
    "memory",
    "Product-key memory with auxiliary-free expert routing.",
    memory_aug="pkm",
    ffn="moe",
    moe_balance="aux_free",
)
_study("lightning", "linear", "LIGHTNING causal recurrent token mixing reference.", mixer="lightning", pe="nope")
_study("mlstm", "linear", "MLSTM causal recurrent token mixing reference.", mixer="mlstm", pe="nope")
_study("cyfa", "linear", "CYFA causal recurrent token mixing reference.", mixer="cyfa", pe="nope")
_study("gsa2", "linear", "GSA2 causal recurrent token mixing reference.", mixer="gsa2", pe="nope")
_study("kla", "linear", "KLA causal recurrent token mixing reference.", mixer="kla", pe="nope")
_study("eda", "linear", "EDA causal recurrent token mixing reference.", mixer="eda", pe="nope")
_study("deltaformer", "linear", "DELTAFORMER causal recurrent token mixing reference.", mixer="deltaformer", pe="nope")
_study(
    "denseformer_gqa",
    "residual",
    "Grouped-query attention with an explicit residual-path study.",
    residual="denseformer",
)
_study("laurel_gqa", "residual", "Grouped-query attention with an explicit residual-path study.", residual="laurel")
_study("ddl_gqa", "residual", "Grouped-query attention with an explicit residual-path study.", residual="ddl")
_study(
    "value_residual_gqa",
    "residual",
    "Grouped-query attention with an explicit residual-path study.",
    residual="value_residual",
)
_study("perinorm_gqa", "residual", "Grouped-query attention with an explicit residual-path study.", residual="perinorm")
_study("deepnorm_gqa", "residual", "Grouped-query attention with an explicit residual-path study.", residual="deepnorm")
_study("sandwich_gqa", "residual", "Grouped-query attention with an explicit residual-path study.", residual="sandwich")
_study("dyt_gqa", "others", "Grouped-query attention with an explicit normalization study.", norm="dyt")
_study("derf_gqa", "others", "Grouped-query attention with an explicit normalization study.", norm="derf")
_study(
    "param_free_rms_gqa",
    "others",
    "Grouped-query attention with an explicit normalization study.",
    norm="param_free_rmsnorm",
)
_study("seednorm_gqa", "others", "Grouped-query attention with an explicit normalization study.", norm="seednorm")
_study("avnorm_gqa", "others", "Grouped-query attention with an explicit normalization study.", norm="avnorm")
_study("fope_gqa", "others", "Grouped-query attention with an explicit positional encoding study.", pe="fope")
_study("yarn_gqa", "others", "Grouped-query attention with an explicit positional encoding study.", pe="yarn")
_study("alibi_gqa", "others", "Grouped-query attention with an explicit positional encoding study.", pe="alibi")
_study(
    "partial_rope_gqa",
    "others",
    "Grouped-query attention with an explicit positional encoding study.",
    pe="partial_rope",
)

# Public arXiv mechanism references verified against their title and abstract.
# These citations identify inspiration, not an exact checkpoint reproduction.
for _name, _arxiv in {
    "dyt_gqa": "2503.10622",
    "derf_gqa": "2512.10938",
    "hymba": "2411.13676",
    "tpa": "2501.06425",
    "hnet_chunk_gqa": "2507.07955",
    "remoe": "2412.14711",
    "denseformer_gqa": "2402.02622",
    "laurel_gqa": "2411.07501",
    "mamba3": "2603.15569",
    "rwkv7": "2503.14456",
    "titans": "2501.00663",
    "deltanet": "2406.06484",
    "path": "2505.16381",
    "retnet": "2307.08621",
    "loop_ouro": "2510.25741",
    "loop_huginn": "2502.05171",
    "loop_foil": "2609.35751",
    "loop_loom_moe": "2610.01153",
    "loop_yoco_u_moe": "2604.01220",
    "cyfa": "2609.36259",
    "partial_rope_gqa": "2104.09864",
    "yarn_gqa": "2309.00071",
    "alibi_gqa": "2108.12409",
}.items():
    PRESET_META[_name]["arxiv_id"] = _arxiv
    PRESET_META[_name]["design_caveat"] += (
        " The citation identifies mechanism inspiration; this compact study does not reproduce the paper checkpoint or training recipe."
    )

PRESET_META["partial_rope_gqa"]["design_caveat"] += (
    " RoFormer is cited for rotary embeddings, not for this partial-dimension ablation."
)
PRESET_META["loop_yoco_u_moe"]["design_caveat"] += (
    " The expert FFN is a local composition beyond the cited YOCO-U mechanism."
)


_register(
    "k3",
    "hybrid",
    "K3",
    "KDA and MLA with bounded latent experts.",
    "1.1 / 1.3 / 2.1 / 2.4",
    "Three KDA layers per MLA layer, SiTU-GLU latent experts and block attention residuals.",
    "Compact mechanism composition, not a published checkpoint reproduction.",
    public_url="https://spaces.ac.cn/archives/11848",
    mixer="kda",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="mla",
    hybrid_global_pe="nope",
    n_layers=4,
    qk_norm=False,
    ffn="latent_moe",
    moe_expert_ffn="situ_glu",
    moe_bottleneck_norm=True,
    moe_balance="quantile",
    residual="block_attnres",
)
_study(
    "situ_glu_gqa",
    "others",
    "Bounded SiTU-GLU feed-forward activations with grouped-query attention.",
    ffn="situ_glu",
    situ_beta1=4.0,
    situ_beta2=25.0,
    public_url="https://spaces.ac.cn/archives/11848",
)
_study(
    "stable_gdn2_dclamp",
    "linear",
    "Asymmetric delta updates with a spectral decay clamp.",
    mixer="stable_gdn2",
    stable_gdn2_mode="d_clamp",
    pe="nope",
    public_url="https://spaces.ac.cn/archives/11945",
)
_study(
    "stable_gdn2_jproj",
    "linear",
    "Asymmetric delta updates with erasure-preserving j projection.",
    mixer="stable_gdn2",
    stable_gdn2_mode="j_proj",
    pe="nope",
    public_url="https://spaces.ac.cn/archives/11945",
)
_study(
    "mudd_gqa",
    "residual",
    "Multiway dynamic dense skip connections with grouped-query attention.",
    residual="mudd",
    arxiv_id="2502.12170",
    public_url="https://github.com/KellerJordan/modded-nanogpt/pull/259",
)
_study(
    "paired_head_gqa",
    "others",
    "Paired query heads and key offsets with grouped-query attention.",
    paired_heads=True,
    key_offset=True,
    public_url="https://github.com/KellerJordan/modded-nanogpt/pull/191",
)
_study(
    "half_trunc_rope_gqa",
    "others",
    "Half-truncated rotary positions with grouped-query attention.",
    pe="half_truncated_rope",
    rope_base=1024.0,
    public_url="https://x.com/YouJiacheng/status/1868938024731787640",
)
_study(
    "isru_softcap_gqa",
    "others",
    "Inverse-square-root softcapping of language-model logits.",
    logit_softcap=15.0,
    softcap_mode="isru",
    public_url="https://x.com/YouJiacheng/status/1912570883878842527",
)
_register(
    "nanogpt_speedrun",
    "residual",
    "NanoGPT Speedrun Synthesis",
    "A compact synthesis of public speedrun mechanisms.",
    "1.4 / 2.4",
    "Half-truncated RoPE, ReLU squared, normalized Q/K/V, value embeddings, Smear, Backout, XSA and MUDD.",
    "Portable synthesis only; no reproduction of the speedrun hardware, training recipe or timing.",
    public_url="https://github.com/KellerJordan/modded-nanogpt",
    pe="half_truncated_rope",
    rope_base=1024.0,
    ffn="relu2",
    qk_norm=True,
    v_norm=True,
    use_value_embed=True,
    value_embed_pattern="ends",
    use_smear=True,
    use_backout=True,
    use_xsa=True,
    logit_softcap=15.0,
    softcap_mode="isru",
    residual="mudd",
)
_study(
    "moe_no_renorm",
    "moe",
    "Top-k softmax gates retain their selected probability mass.",
    ffn="moe",
    moe_balance="aux_loss",
    moe_renorm=False,
    public_url="https://spaces.ac.cn/archives/11782",
)
_study(
    "tsallis_fy_gqa",
    "others",
    "Tsallis Fenchel-Young language loss with alpha 1.5.",
    lm_loss_mode="tsallis_fy",
    lm_loss_alpha=1.5,
    public_url="https://spaces.ac.cn/archives/11854",
)

# Standalone / reference architectures.
_register(
    "abc",
    "linear",
    "ABC",
    "Attention with bounded-memory control slots.",
    "1.1",
    "Two-pass log-normalized slot writes compress causal key-value history.",
    "Fixed slot count bounds associative capacity; not a tuned checkpoint recipe.",
    tier="reference",
    mixer="abc",
    pe="nope",
)
_register(
    "based",
    "linear",
    "Based",
    "Second-order Taylor polynomial linear attention.",
    "1.1",
    "Causal degree-2 feature map with normalized denominator over finite state.",
    "Feature-map expansion scales quadratically with projected feature dimension.",
    tier="reference",
    mixer="based",
    pe="nope",
)
_register(
    "rebased",
    "linear",
    "ReBased",
    "Normalized squared polynomial linear attention.",
    "1.1",
    "Learned RMS-scaled quadratic feature maps without exponential softmax.",
    "Denominator normalization assumes nonnegative feature products.",
    tier="reference",
    mixer="rebased",
    pe="nope",
)
_register(
    "simple_gla",
    "linear",
    "Simple GLA",
    "Scalar-gate linear attention recurrence.",
    "1.1",
    "Softplus scalar forget gate per head simplifies gated linear attention.",
    "Scalar per-head decay is coarser than channelwise GLA gates.",
    tier="reference",
    mixer="simple_gla",
    pe="nope",
)
_register(
    "lightnet",
    "linear",
    "LightNet",
    "Multiplicative log-cumsum-exp gated linear recurrence.",
    "1.1",
    "Log-cumsum-exp decay weights combine multiplicative forgetting with output gating.",
    "Reference recurrence only; verify numerical range under long sequences.",
    tier="reference",
    mixer="lightnet",
    pe="nope",
)
_register(
    "hgrn",
    "linear",
    "HGRN",
    "Hierarchical gated vector recurrent network.",
    "1.1",
    "Layer-dependent forget-gate lower bounds retain longer context in upper layers.",
    "Vector recurrent state trades matrix associative capacity for linear state width.",
    tier="reference",
    mixer="hgrn",
    pe="nope",
)
_register(
    "mamba1",
    "linear",
    "Mamba-1",
    "Selective diagonal state-space recurrence.",
    "1.1",
    "Input-dependent step size and B/C projections drive a diagonal state scan.",
    "Reference loop execution does not reflect fused hardware scan throughput.",
    tier="reference",
    mixer="mamba1",
    pe="nope",
)
_register(
    "rwkv6",
    "linear",
    "RWKV-6 Finch",
    "Token-shifted LoRA decay with bonus retention.",
    "1.1",
    "Data-dependent LoRA time-decay and token shift mix adjacent token features.",
    "Compact mechanism reference, not an upstream checkpoint reproduction.",
    tier="reference",
    mixer="rwkv6",
    pe="nope",
)
_register(
    "samba",
    "hybrid",
    "Samba",
    "Alternating Mamba-2 and sliding-window attention.",
    "1.1 / 1.4",
    "Interleaves state-space recurrence with local sliding-window attention.",
    "Sliding windows still bound local attention span without a full global layer.",
    tier="reference",
    mixer="mamba2",
    pe="nope",
    hybrid_global_every=2,
    hybrid_global_mixer="swa",
    hybrid_global_pe="rope",
    n_layers=4,
)
_register(
    "precond_gdn",
    "linear",
    "Precond-GDN",
    "Diagonal ATK-preconditioned gated delta recurrence.",
    "1.1",
    "Squashed adaptive second-moment key preconditioning stabilizes delta writes.",
    "Preconditioner squashing parameter bounds step amplification on ill-conditioned keys.",
    tier="flagship",
    mixer="precond_gdn",
    pe="nope",
)
_register(
    "precond_kda",
    "linear",
    "Precond-KDA",
    "ATK-preconditioned Kimi Delta Attention.",
    "1.1",
    "Combines channelwise log-decay delta updates with diagonal ATK key preconditioning.",
    "Keep chunk_size <= 16 to maintain FP32 decay accumulation headroom.",
    tier="reference",
    mixer="precond_kda",
    pe="nope",
)
_register(
    "momentum_deltanet",
    "linear",
    "Momentum DeltaNet",
    "Dual-state momentum delta-rule recurrence.",
    "1.1",
    "Accumulates prediction errors in a momentum matrix before updating state.",
    "Dual matrix state (S, M) doubles persistent recurrent state bytes.",
    arxiv_id="2605.05838",
    tier="flagship",
    mixer="momentum_deltanet",
    pe="nope",
)
_register(
    "gka",
    "linear",
    "GKA",
    "Gated KalmaNet with Chebyshev ridge solver.",
    "1.1",
    "Maintains Gram and key-value states and solves regularized retrieval via Chebyshev steps.",
    "Chebyshev accuracy depends on iteration count and ridge ratio.",
    tier="flagship",
    mixer="gka",
    pe="nope",
)
_register(
    "stickbreaking_attn",
    "others",
    "Stick-Breaking Attention",
    "Cumulative stick-breaking causal weights without softmax.",
    "1.4",
    "Sequential retention probabilities replace softmax normalization and position bias.",
    "Reference implementation materializes dense score products for exact verification.",
    tier="flagship",
    mixer="stickbreaking_attn",
    pe="nope",
)
_register(
    "bitnet_158",
    "others",
    "BitNet b1.58",
    "Ternary straight-through linear weights with GQA.",
    "3.2",
    "Absmean ternary weight quantization applied to hidden 2D linear projections.",
    "Reference STE simulation uses FP32 storage and does not emulate packed ternary kernels.",
    tier="reference",
    bitnet_ternary=True,
)
_register(
    "parallax",
    "others",
    "Parallax",
    "Residual-query second-order softmax correction.",
    "1.4",
    "Combines primary softmax output with a normalized residual-query covariance correction.",
    "Adds a parallel residual query projection over standard GQA.",
    arxiv_id="2605.29157",
    tier="flagship",
    mixer="parallax",
)
_register(
    "raven",
    "linear",
    "Raven",
    "Top-k slot-routed gated linear recurrence.",
    "1.1",
    "Sparse top-k slot routing gates per-slot forgetting and retrieval.",
    "Dual slot state (K, V) scales with slot count and head dimension.",
    tier="reference",
    mixer="raven",
    pe="nope",
)
_register(
    "cat_attn",
    "sparse",
    "CAT Attention",
    "Compressed past chunks concatenated with local attention.",
    "1.2",
    "Attends jointly to projected past chunk summaries and exact in-chunk causal tokens.",
    "Dense masked reference does not demonstrate block-sparse kernel speedups.",
    arxiv_id="2511.05313",
    tier="flagship",
    mixer="cat_attn",
)

# Mechanism-study architectures.
_register(
    "gated_mla",
    "kv_friendly",
    "Gated MLA",
    "Latent attention with elementwise output gating.",
    "1.3 / 1.4",
    "Pairs absorbed MLA latent KV compression with an elementwise sigmoid output gate.",
    "Retains mla_qk_norm=False so single-token decode absorption stays active.",
    tier="flagship",
    mixer="mla",
    qk_norm=False,
    mla_qk_norm=False,
    output_gate="elementwise",
)
_register(
    "cla_gqa",
    "kv_friendly",
    "CLA + GQA",
    "Cross-layer attention KV sharing across odd layers.",
    "1.3",
    "Odd decoder layers reuse the preceding even layer's projected KV cache.",
    "Halves KV cache per token at the cost of cross-layer key-value tying.",
    tier="flagship",
    kv_share_mode="cla",
)
_register(
    "ced_gqa",
    "kv_friendly",
    "CED + GQA",
    "Cross-layer KV sharing across the upper decoder half.",
    "1.3",
    "Upper half layers share the midpoint layer's cached keys and values.",
    "Requires at least two layers; reduces upper-half KV capacity.",
    tier="study",
    kv_share_mode="ced",
)
_register(
    "dosa",
    "sparse",
    "DOSA",
    "Dedicated low-dimensional block-selection indexer.",
    "1.2",
    "Projects compact indexer queries and keys to select causal context blocks.",
    "Reference mask materializes full scores; calibrate indexer width before quality runs.",
    tier="study",
    mixer="dosa",
)
_register(
    "infllm_v2",
    "sparse",
    "InfLLM-v2",
    "Attention sinks, sliding window, and top-k blocks.",
    "1.2",
    "Combines initial sink tokens, local window, and coarse block selection.",
    "Dense reference mask verifies causal routing without sparse kernel acceleration.",
    tier="study",
    mixer="infllm_v2",
)
_register(
    "twilight_sparse",
    "sparse",
    "Twilight Sparse",
    "Adaptive top-p nucleus pruning over attention.",
    "1.2",
    "Prunes low-probability tail keys per query with a guaranteed local token floor.",
    "Post-softmax nucleus pruning is a behavioral reference, not a pre-softmax speedup.",
    tier="study",
    mixer="twilight",
)
_register(
    "pope_gqa",
    "others",
    "PoPE + GQA",
    "Polar coordinate positional attention with GQA.",
    "1.4",
    "Decouples softplus magnitudes from rotary phase shifts with learned bias.",
    "Requires even head_dim >= 2; adds phase-bias parameters per rotary pair.",
    arxiv_id="2509.10534",
    tier="study",
    pe="pope",
)
_register(
    "talking_heads_gqa",
    "others",
    "Talking-Heads + GQA",
    "Pre- and post-softmax linear head mixing.",
    "1.4",
    "Learns cross-head mixing matrices on attention logits and softmax weights.",
    "Disables the fused SDPA fast path when talking-heads projections are active.",
    tier="study",
    talking_heads=True,
)
_register(
    "gated_oja",
    "linear",
    "Gated Oja",
    "Normalized gated Oja Hebbian linear recurrence.",
    "1.1",
    "Updates key-value associative state along normalized value residuals.",
    "Hebbian error aligns along value vectors rather than key-orthogonal projections.",
    tier="study",
    mixer="gated_oja",
    pe="nope",
)
_register(
    "gatednorm_gqa",
    "others",
    "GatedNorm + GQA",
    "Sigmoid-gated RMS normalization with GQA.",
    "1.4",
    "Applies a learned input-dependent sigmoid gate on top of RMSNorm outputs.",
    "Adds a d_model x d_model gate projection at every normalization site.",
    tier="study",
    norm="gated_norm",
)
_register(
    "powlu_gqa",
    "others",
    "PowLU + GQA",
    "Polynomial ReLU-gated feed-forward network with GQA.",
    "1.4",
    "Replaces SiLU gating with a learned bounded-input polynomial activation.",
    "Polynomial coefficients are initialized near linear-to-cubic decay and clipped at 8.0.",
    tier="flagship",
    ffn="powlu",
)

# Frontier architectural compositions.
_register(
    "llama4_irope",
    "hybrid",
    "Llama-4 iRoPE",
    "Interleaved chunked RoPE attention and NoPE global temperature scaling.",
    "1.2 / 1.4",
    "Three chunked RoPE layers per NoPE global GQA layer with log-floor temperature scaling.",
    "Compact mechanism composition, not a Llama-4 checkpoint reproduction.",
    tier="flagship",
    mixer="chunk_attn",
    pe="rope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="nope",
    n_layers=4,
    attn_temp_mode="irope",
    qk_norm=True,
)
_register(
    "gemma4_hybrid",
    "hybrid",
    "Gemma-4 Hybrid",
    "Sliding-window attention with global tied-KV RoPE and layer scalars.",
    "1.3 / 1.4",
    "SWA local layers paired with 1M-base global GQA, global KV tying, softcap 30, and layer scalars.",
    "Compact mechanism composition, not a Gemma-4 checkpoint reproduction.",
    tier="flagship",
    mixer="swa",
    pe="rope",
    hybrid_global_every=4,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
    hybrid_global_rope_base=1000000.0,
    kv_equal_global_only=True,
    attn_logit_softcap=30.0,
    use_layer_scalar=True,
)
_register(
    "gpt_oss_swa",
    "hybrid",
    "GPT-OSS SWA MoE",
    "Alternating SWA and GQA with learnable sinks and clamped MoE.",
    "1.4 / 2.1",
    "Alternating SWA/GQA layers with Softmax-1 sinks, SwiGLU clamp 7.0, and aux-free MoE.",
    "Compact mechanism composition, not a pretrained checkpoint reproduction.",
    tier="flagship",
    mixer="swa",
    pe="rope",
    hybrid_global_every=2,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="rope",
    n_layers=4,
    learnable_sink=True,
    swiglu_clamp=7.0,
    ffn="moe",
    moe_balance="aux_free",
)

# v0.6.0 architectural additions and recipes.
_register(
    "hydra",
    "residual",
    "Hydra",
    "Full AttnRes with Canon A-D, depth N-gram hash memory, and Canon-D/MoE FFN.",
    "2.4 / 2.3",
    "Combines Full AttnRes, Canon A-D taps, [2,3]-gram depth-source memory, and dense Canon-D or causal-capacity MoE FFN.",
    "Dense Canon-D default calibrates against dense anchors; set moe_num_experts >= 2 for causal-capacity MoE.",
    tier="flagship",
    residual="attnres",
    canon_abcd=True,
    ffn="relu2",
    moe_num_experts=0,
    hydra_causal_capacity_moe=True,
    use_ngram_memory=True,
    ngram_orders=(2, 3),
    ngram_inject="source",
    ngram_heads=2,
    ngram_dim=16,
)
_register(
    "canon_depth_lab",
    "residual",
    "Gated AttnRes-Canon",
    "Full AttnRes with Canon A-D, zero-init headwise attention gates, and multi-head depth reads.",
    "2.4",
    "Combines Full AttnRes multi-head depth queries, Canon A-D causal convolutions, and zero-init per-head sigmoid output gates.",
    "Multi-head depth queries require attnres_depth_heads to divide d_model.",
    tier="study",
    residual="attnres",
    canon_abcd=True,
    ffn="relu2",
    output_gate="headwise",
    attn_head_gate_zero_init=True,
    attnres_depth_heads=2,
    attnres_granularity="sublayer",
)
_register(
    "ngram_canon_attnres",
    "residual",
    "N-gram Canon AttnRes",
    "Signed bigram hash memory into embedding with Full AttnRes and full Canon sites.",
    "2.4 / 2.3",
    "Signed bigram hash memory injected into b0 alongside Full AttnRes, Canon A-D, embed/write/readout/VE taps, and logit softcap 15.",
    "Requires causal depthwise convolution history across embedding, residual, and value-embedding taps.",
    tier="study",
    residual="attnres",
    canon_abcd=True,
    ffn="relu2",
    use_ngram_memory=True,
    ngram_orders=(2,),
    ngram_sign=True,
    ngram_gain=0.1,
    ngram_inject="embed",
    ngram_heads=2,
    ngram_dim=16,
    canon_write=True,
    canon_embed=True,
    canon_readout=True,
    canon_ve=True,
    use_value_embed=True,
    logit_softcap=15.0,
)
_register(
    "sconv_out",
    "others",
    "Static ShortConv Out",
    "Zero-initialized causal depthwise ShortConv on K, V, attention output, and MLP output.",
    "1.4",
    "Residual causal depthwise ShortConvolution (k=4, zero-init) on K, V, attention output, and MLP output.",
    "Adds causal short-convolution buffers at attention and FFN boundaries.",
    tier="study",
    conv_kernel_size=4,
    conv_on_attn_kv=True,
    conv_on_k=True,
    conv_on_v=True,
    conv_on_attn_out=True,
    conv_on_mlp_out=True,
    use_dynamic_short_conv=False,
)
_register(
    "sconv_dynamic_out",
    "others",
    "Dynamic-KV ShortConv Out",
    "Head-shared dynamic lag taps on K/V plus static ShortConv on attention and MLP outputs.",
    "1.4",
    "Static ShortConv plus zero-initialized head-shared input-conditioned FP32 lag taps on K/V and static ShortConv on outputs.",
    "Dynamic lag taps require conv state caching during incremental decode.",
    tier="flagship",
    conv_kernel_size=4,
    conv_on_attn_kv=True,
    conv_on_k=True,
    conv_on_v=True,
    conv_on_attn_out=True,
    conv_on_mlp_out=True,
    use_dynamic_short_conv=True,
)
_register(
    "ihc",
    "residual",
    "Identity Hyper-Connections",
    "Hy4 identity hyper-connections over four parallel residual streams.",
    "2.4",
    "Flat RMSNormed S-stream projection with scale 0.01, read bias -log(S-1), additive identity propagation, and learned final read merge.",
    "Four residual streams increase activation bandwidth relative to single-stream prenorm.",
    tier="flagship",
    residual="ihc",
    hc_streams=4,
)
_register(
    "gdn_hybrid_swa512",
    "hybrid",
    "GDN + SWA-512 (1:1)",
    "Alternating GDN and finite sliding-window attention with sub-context window scaling.",
    "1.1 / 1.4",
    "1:1 alternating GDN (NoPE) and finite Sliding-Window Attention (RoPE, window_size=512 scaled at sub-context).",
    "Sub-context window scaling preserves key truncation at micro sequence lengths.",
    tier="flagship",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=2,
    hybrid_global_mixer="swa",
    hybrid_global_pe="rope",
    window_size=512,
    swa_scale_to_seq=True,
)
_register(
    "gdn_hybrid_1_1",
    "hybrid",
    "GDN + MHA (1:1)",
    "Alternating GDN and full causal multi-head attention.",
    "1.1 / 1.4",
    "1:1 alternating GDN (NoPE) and full causal MHA (RoPE).",
    "Full MHA layers incur ungrouped KV storage across every even block.",
    tier="study",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=2,
    hybrid_global_mixer="mha",
    hybrid_global_pe="rope",
    n_kv_heads=4,
)
_register(
    "pko_gqa",
    "others",
    "PKO + Half-RoPE GQA",
    "Grouped-query attention with Previous-Key Offset on long layers, Half-RoPE, and QK RMSNorm.",
    "1.4",
    "Shifts the RoPE-free half of keys backward by one token on long layers with non-parametric QK RMSNorm.",
    "PKO layers require previous-token key state during incremental decoding.",
    tier="study",
    mixer="gqa",
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    use_pko=True,
    pko_long_layer_mod=4,
)
_register(
    "grug_moe",
    "moe",
    "Grug MoE",
    "GatedNorm, PKO, Half-RoPE, QK RMSNorm (q_scale=1.3), XSA, headwise gate, and quantile SwiGLU MoE.",
    "2.1 / 1.4",
    "Low-rank GatedNorm, PKO + Half-RoPE + QK RMSNorm + XSA + headwise gate + quantile top-k SwiGLU MoE with shared expert.",
    "Compact recipe reference, not a large-scale checkpoint reproduction.",
    tier="flagship",
    norm="gatednorm",
    gated_norm_rank=64,
    use_pko=True,
    pko_long_layer_mod=4,
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    q_scale=1.3,
    use_xsa=True,
    output_gate="headwise",
    ffn="moe",
    moe_balance="quantile",
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_ffn="swiglu",
    moe_num_shared=1,
    residual="prenorm",
)
_register(
    "grug_moe_hc",
    "moe",
    "Grug MoE + HC",
    "Grug MoE recipe paired with unconstrained Hyper-Connections.",
    "2.1 / 2.4",
    "Grug MoE attention and quantile SwiGLU experts over 4-stream Hyper-Connections.",
    "Unconstrained HC matrices can amplify stream norms across depth.",
    tier="study",
    norm="gatednorm",
    gated_norm_rank=64,
    use_pko=True,
    pko_long_layer_mod=4,
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    q_scale=1.3,
    use_xsa=True,
    output_gate="headwise",
    ffn="moe",
    moe_balance="quantile",
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_ffn="swiglu",
    moe_num_shared=1,
    residual="hc",
    hc_streams=4,
)
_register(
    "grug_moe_mhc",
    "moe",
    "Grug MoE + mHC",
    "Grug MoE recipe paired with 20-step Sinkhorn Manifold Hyper-Connections.",
    "2.1 / 2.4",
    "Grug MoE paired with doubly stochastic mHC routing (mhc_sinkhorn_iters=20).",
    "20 Sinkhorn iterations add minor routing compute per residual sublayer.",
    tier="flagship",
    norm="gatednorm",
    gated_norm_rank=64,
    use_pko=True,
    pko_long_layer_mod=4,
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    q_scale=1.3,
    use_xsa=True,
    output_gate="headwise",
    ffn="moe",
    moe_balance="quantile",
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_ffn="swiglu",
    moe_num_shared=1,
    residual="mhc",
    hc_streams=4,
    mhc_sinkhorn_iters=20,
)
_register(
    "grug_moe_simplehc",
    "moe",
    "Grug MoE + SimpleHC",
    "Grug MoE recipe paired with SimpleHC shared stream gates.",
    "2.1 / 2.4",
    "Grug MoE paired with SimpleHC fixed-identity streams and shared sublayer gates.",
    "Shared stream gates reduce routing parameters across sublayers.",
    tier="study",
    norm="gatednorm",
    gated_norm_rank=64,
    use_pko=True,
    pko_long_layer_mod=4,
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    q_scale=1.3,
    use_xsa=True,
    output_gate="headwise",
    ffn="moe",
    moe_balance="quantile",
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_ffn="swiglu",
    moe_num_shared=1,
    residual="simple_hc",
    hc_streams=4,
)
_register(
    "grug_moe_ihc",
    "moe",
    "Grug MoE + iHC",
    "Grug MoE recipe paired with Hy4 Identity Hyper-Connections.",
    "2.1 / 2.4",
    "Grug MoE paired with Hy4 flat-RMSNormed iHC stream read/write gating and learned final merge.",
    "Compact recipe reference over 4 identity streams.",
    tier="flagship",
    norm="gatednorm",
    gated_norm_rank=64,
    use_pko=True,
    pko_long_layer_mod=4,
    pe="partial_rope",
    partial_rope_ratio=0.5,
    qk_norm=True,
    qk_norm_param_free=True,
    q_scale=1.3,
    use_xsa=True,
    output_gate="headwise",
    ffn="moe",
    moe_balance="quantile",
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_ffn="swiglu",
    moe_num_shared=1,
    residual="ihc",
    hc_streams=4,
)

# Dec 2026 Frontier Presets
_study(
    "t3_looped_r4_moe",
    "looped",
    "Looped r=4 sparse-expert core repeated between prelude and coda.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
    loop_mode="prc",
    loop_repeats=4,
)
_study(
    "t3_looped_r4_shell_moe",
    "looped",
    "Looped r=4 sparse-expert core paired with Block-AttnRes untied shell.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
    loop_mode="prc",
    loop_repeats=4,
    residual="block_attnres",
    loop_untie_attnres_queries=True,
)
_study(
    "t3_looped_r4_embed_moe",
    "looped",
    "Looped r=4 sparse-expert core injected with token embeddings each iteration.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
    loop_mode="prc",
    loop_repeats=4,
    loop_core_input="embedding",
)
_study(
    "looptitan_base",
    "looped",
    "Non-looped matched-depth sparse-expert reference baseline.",
    mixer="mha",
    n_kv_heads=4,
    ffn="moe",
    moe_expert_ffn="relu2",
    moe_dense_prefix_layers=1,
)
_register(
    "molt_r",
    "looped",
    "MoLT-R",
    "Mixture-of-Loops Attention readout with residual state retention.",
    "2.2",
    "Weighted cross-loop memory attention aggregates core states while carrying residual forward.",
    "Increases loop-boundary memory footprint proportional to loop_repeats.",
    loop_mode="molt_r",
    loop_repeats=3,
)
_register(
    "molt_kv",
    "looped",
    "MoLT-KV",
    "Clean-restart KV memory shifted strictly to prior tokens across loops.",
    "2.2",
    "Prefix memory shifts by >= 1 token to preserve strict causality alongside clean restarts.",
    "Early tokens within shift horizon see zero-padded prefix memory.",
    loop_mode="molt_kv",
    loop_repeats=3,
    loop_core_input="embedding",
)
_register(
    "u_molt",
    "looped",
    "U-MoLT",
    "Core trajectory aggregation readout across the coda stage.",
    "2.2",
    "Accumulates recurrent core states for attention-weighted coda readout.",
    "Requires at least one prelude and coda layer outside the core.",
    loop_mode="u_molt",
    loop_repeats=3,
)
_study(
    "molt_kv_coarsened",
    "looped",
    "Coarsened MoLT-KV with block shift = 4 for structured prefix memory.",
    loop_mode="molt_kv",
    loop_repeats=3,
    loop_core_input="embedding",
    loop_block_coarsen=4,
)
_study(
    "final_loop_mixture",
    "looped",
    "Multi-branch final core pass merged via learned per-token gating.",
    loop_mode="prc",
    loop_repeats=3,
    loop_final_mixture_branches=2,
)
_register(
    "loopres_gqa",
    "looped",
    "LoopRes",
    "Attention residuals across a sliding window of recurrent loop passes.",
    "2.2 / 2.4",
    "Learned depth queries attend over recent loop hidden states.",
    "Sliding window bounds cross-loop memory while capping long-horizon loop access.",
    loop_mode="loopres",
    loop_repeats=3,
    loopres_window=2,
)
_register(
    "alf_gqa",
    "looped",
    "ALF Feedback",
    "Attentive Layer Feedback across causal shifted sublayer outputs.",
    "2.2 / 2.4",
    "Combines current state with RMS-keyed t-1 depth outputs from same/higher sublayers.",
    "First token relies on fallback self-state because t-1 prefix is masked.",
    loop_mode="alf",
    loop_repeats=3,
    alf_feedback=True,
)
_study(
    "varloop_terminal_kv",
    "looped",
    "Promote terminal-loop KV/conv caches into 1-pass decode slots.",
    loop_mode="prc",
    loop_repeats=3,
    loop_terminal_kv_share=True,
)
_study(
    "ar_continuous_gqa",
    "looped",
    "Continuous hidden residual bridge across next-token steps.",
    ar_continuous_hidden=True,
)
_study(
    "top_soft_gqa",
    "looped",
    "Token Order Prediction soft future-order auxiliary loss over MTP heads.",
    use_mtp_heads=2,
    mtp_mode="top_soft",
    top_soft_order_k=2,
)

_register(
    "qkv_split_attnres",
    "residual",
    "QKV-Split AttnRes",
    "Separate depth-residual sources for attention Q, K, and V.",
    "2.4",
    "Block attention over depth computes distinct k_in and v_in projections alongside query stream.",
    "Adds three depth aggregators per layer over single-stream Block-AttnRes.",
    residual="block_attnres",
    attnres_qkv_split=True,
)
_study("dynamic_sink_gqa", "others", "Input-projected per-head dynamic softmax attention sinks.", dynamic_sink=True)
_study(
    "continuous_softmax_gqa",
    "others",
    "Causally corrected continuous second-difference softmax weighting.",
    continuous_softmax=True,
)
_register(
    "loomformer",
    "residual",
    "Loomformer",
    "Hyper-connection matrix memory routing with optional QKV identity projection.",
    "2.4",
    "Parallel stream matrix memory updates along depth without extra QKV dense maps.",
    "Dropping QKV projections couples mixer dimensions tightly to residual stream count.",
    residual="loom_hc",
    hc_streams=4,
    loom_streams=4,
    loom_drop_qkv_proj=True,
)
_study("ldm_gqa", "residual", "Linear Depth Memory maintaining a recurrent matrix across depth layers.", residual="ldm")
_study(
    "temporal_residual_gqa",
    "residual",
    "Causal shifted two-stream temporal residual mixing.",
    residual="temporal_residual",
)
_study(
    "olmicro_gdn_4_1",
    "hybrid",
    "Four GDN recurrent layers paired with one global GQA layer using NoPE.",
    mixer="gdn",
    pe="nope",
    hybrid_global_every=5,
    hybrid_global_mixer="gqa",
    hybrid_global_pe="nope",
)

_register(
    "efla",
    "linear",
    "EFLA",
    "Exact continuous-time ODE delta update without forced L2 key norm.",
    "1.1",
    "Computes exact continuous step factor (1 - exp(-eta ||k||^2)) / ||k||^2.",
    "Unnormalized key magnitudes require careful eta parameterization for stability.",
    mixer="efla",
    pe="nope",
)
_study(
    "stable_gdn2_ellipsoid",
    "linear",
    "Ellipsoid metric-whitened Stable GDN-2 state update.",
    mixer="stable_gdn2",
    pe="nope",
    stable_gdn2_mode="ellipsoid",
)
_register(
    "m2rnn",
    "linear",
    "M2RNN",
    "Matrix-to-Matrix gated hyperbolic recurrent state update.",
    "1.1",
    "Tanh-bounded state transition with data-dependent gates and delta memory writes.",
    "Nonlinear state transition prevents associative scan and runs recurrently.",
    mixer="m2rnn",
    pe="nope",
)
_study(
    "m2rnn_gdn_hybrid",
    "hybrid",
    "Periodic GDN mixing combined with M2RNN recurrent layers.",
    mixer="m2rnn",
    pe="nope",
    hybrid_global_every=4,
    hybrid_global_mixer="gdn",
    hybrid_global_pe="nope",
)
_register(
    "hla2",
    "linear",
    "HLA-2",
    "Second-order two-hop linear attention.",
    "1.1",
    "Applies linear attention first to compress K/Q->V and second to read Q/K->Z.",
    "Doubles associative read depth per layer relative to single-hop linear attention.",
    mixer="hla2",
    pe="nope",
)
_register(
    "cumulant_sparse",
    "sparse",
    "Cumulant Sparse",
    "Cumulant-selected top-k causal sparse attention.",
    "1.2",
    "Computes prefix cumulant importance scores to mask attention sparsely.",
    "Mask selection remains simulated over dense scores without custom sparse kernels.",
    mixer="cumulant_sparse",
)
_study(
    "dsa_linear_indexer",
    "sparse",
    "DeepSeek Sparse Attention with linear indexer scoring (no ReLU clamp).",
    mixer="dsa",
    dsa_indexer_activation="linear",
)
_study("rirope_gqa", "others", "Rotation-invariant imaginary+real RoPE formulation.", pe="rirope")
_study("repo_gqa", "others", "Causal content-reweighted positional phase assignment.", pe="repo")
_study(
    "selective_rope_gqa", "others", "Headwise frequency gating on rotary positional embeddings.", pe="selective_rope"
)
_study("hca_anchor_gqa", "others", "HCA anchor rotation positional encoding.", pe="hca_anchor")
_study("dyisru_gqa", "others", "Dynamic bounded inverse-square-root normalization.", norm="dyisru")
_study(
    "siamese_norm_gqa", "others", "Siamese paired dual-branch normalization with symmetric RMS.", norm="siamese_norm"
)
_study(
    "group_rmsnorm_gqa",
    "others",
    "Groupwise RMSNorm with configurable channel groups.",
    norm="group_rmsnorm",
    norm_group_size=16,
)
_study(
    "moe_gate_up_router",
    "moe",
    "Router features concatenate token hidden state with gate_up projections.",
    ffn="moe",
    moe_router_gate_up_concat=True,
)
_study(
    "moe_post_topk_norm",
    "moe",
    "Normalize sparse MoE expert weights after top-k selection.",
    ffn="moe",
    moe_gate_norm_mode="post_topk",
)
_study(
    "moe_dynamic_quantile",
    "moe",
    "Dynamic quantile-thresholded top-k MoE balance.",
    ffn="moe",
    moe_balance="dynamic_quantile",
)
_study(
    "mh_latent_moe",
    "moe",
    "Multi-head subspace batched-GEMM experts inside LatentMoE.",
    ffn="latent_moe",
    moe_multihead_latent_heads=2,
)
_study("brier_gqa", "others", "Multi-class FP32 Brier score calibration objective.", lm_loss_mode="brier")


_FLAGSHIP_PRESETS = frozenset(
    {
        "dense_gqa",
        "dense_mha",
        "gdn",
        "kda",
        "mamba2",
        "stable_gdn2",
        "precond_gdn",
        "momentum_deltanet",
        "gka",
        "dsa",
        "nsa",
        "moba",
        "cat_attn",
        "mla",
        "yoco",
        "tpa",
        "gated_mla",
        "cla_gqa",
        "hybrid_kda_mla_3_1",
        "hybrid_gdn_full_3_1",
        "qwen3_next_hybrid",
        "k3",
        "gemma4_hybrid",
        "gpt_oss_swa",
        "mhc",
        "block_attnres",
        "mudd_gqa",
        "nanogpt_speedrun",
        "hydra",
        "ihc",
        "gdn_hybrid_swa512",
        "sconv_dynamic_out",
        "grug_moe",
        "grug_moe_mhc",
        "grug_moe_ihc",
        "moe_aux_free",
        "latent_moe",
        "remoe",
        "loop_prc",
        "loop_prc_moe",
        "loop_urm",
        "engram_gqa",
        "stickbreaking_attn",
        "parallax",
        "powlu_gqa",
        "gated_attention",
        "molt_r",
        "molt_kv",
        "u_molt",
        "qkv_split_attnres",
        "efla",
        "m2rnn",
        "hla2",
    }
)
_REFERENCE_PRESETS = frozenset(
    {
        "dense_full",
        "deltanet",
        "gla",
        "retnet",
        "hgrn2",
        "mamba3",
        "deltaproduct",
        "path",
        "mesanet",
        "log_linear",
        "gdn2",
        "mom_sse",
        "comba",
        "rodimus",
        "ham_lola",
        "ttt_linear",
        "ttt_mlp",
        "titans",
        "lact",
        "gsa",
        "lightning",
        "mlstm",
        "cyfa",
        "gsa2",
        "kla",
        "eda",
        "deltaformer",
        "abc",
        "based",
        "rebased",
        "simple_gla",
        "lightnet",
        "hgrn",
        "mamba1",
        "rwkv6",
        "rwkv7",
        "precond_kda",
        "raven",
        "qsa",
        "seer",
        "cobs_sparse",
        "csa2",
        "ksa",
        "maglev",
        "nha",
        "yoco_pp",
        "gva",
        "mova",
        "kv_mirror",
        "orthros",
        "hymba",
        "samba",
        "jamba_mamba2_hybrid",
        "zamba_hybrid",
        "minimax_lightning_hybrid",
        "llama4_irope",
        "hc",
        "attnres",
        "residual_standard",
        "ngpt",
        "laurel_gqa",
        "denseformer_gqa",
        "moe_hash",
        "deepseek_v3_group_moe",
        "qwen3_moe_gated_shared",
        "loop_ouro",
        "loop_mor",
        "loop_deeploop",
        "loop_huginn",
        "loop_circle",
        "loop_plt",
        "loop_discoloop",
        "loop_foil",
        "loop_loopformer",
        "loopres_gqa",
        "alf_gqa",
        "loomformer",
        "cumulant_sparse",
        "hnet_chunk_gqa",
        "memory_attn_gqa",
        "pkm_gqa",
        "xgram_gqa",
        "ple_stem_gqa",
        "cartridge_gqa",
        "cplm_gqa",
        "oe_gqa",
        "swa",
        "fox",
        "fix",
        "wall_attn",
        "multimax",
        "lfm2_conv",
        "hysparse2",
        "inkling_rel",
        "xsa",
        "bitnet_158",
    }
)
_ARCHIVE_PRESETS = frozenset(
    {
        "mha_no_ve",
        "elu_linear",
        "elu_norm",
        "elu_qknorm",
        "dense_mqa",
        "deepnorm_gqa",
        "sandwich_gqa",
        "unet_skip",
        "value_residual_gqa",
        "loop_fixed_recursive",
        "loop_ut_act",
        "loop_shift1_fbt",
        "alibi_gqa",
        "partial_rope_gqa",
        "entmax_attn",
        "gau_relu2",
        "row_l2_attn",
    }
)

_PROXY_STUB_PRESETS = frozenset(
    {
        "zamba_hybrid",
        "lfm2_conv",
        "hnet_chunk_gqa",
        "titans",
        "rwkv7",
        "drope_gqa",
        "yarn_gqa",
        "llama4_irope",
        "mhc_lite",
        "nsa_mla",
        "bitnet_158",
        "pope_gqa",
    }
)
_ALIAS_PRESETS = frozenset(
    {
        "residual_standard",
        "mha_no_ve",
        "kda_no_ve",
        "mla_absorb",
        "kda_hybrid",
        "gdn_hybrid",
        "gsa_qknorm",
    }
)
assert not (_FLAGSHIP_PRESETS & _PROXY_STUB_PRESETS)

# Concise technical differentiators for PRESET_META only (LMConfig.description is
# left unchanged so canonical config fingerprints remain identical).
_PRESET_META_MECHANISM_OVERRIDES: dict[str, str] = {
    # Linear / SSM / Fast-Weight
    "retnet": "Multi-scale exponential retention decay across heads without softmax.",
    "elu_linear": "Causal ELU+1 kernel linear attention with cumulative denominator normalization.",
    "elu_norm": "Causal ELU+1 kernel linear attention using output normalization without denominator division.",
    "elu_qknorm": "ELU+1 kernel linear attention with learnable per-head temperature and QK RMSNorm.",
    "gsa": "Gated slot attention compressing keys and values into softmax-assigned memory slots.",
    "rwkv7": "Vector-gated Householder-like state transition with dynamic removal and replacement keys.",
    "hgrn2": "Hierarchical gated linear recurrence with state expansion and lower-bounded forget gates.",
    "mamba3": "Complex-plane rotary state transitions with trapezoidal-like input mixing.",
    "deltaproduct": "Rank-k Householder product state updates for deeper NC1 state tracking.",
    "path": "Single-step Householder key reflection transition before associative KV writes.",
    "mesanet": "Exact causal regularized least-squares solve over accumulated Gram and KV matrices.",
    "log_linear": "Hierarchical dyadic carry blocks read with learned per-scale sigmoid weights.",
    "gdn2": "Gated DeltaNet-2 with input-conditioned decay and stabilized delta state updates.",
    "mom_sse": "Mixture-of-Memories routing top-k sparse delta memory banks per head.",
    "comba": "Gated delta recurrence with scalar output-feedback correction and decay.",
    "rodimus": "Dual-timescale gated semantic value smoothing coupled with decayed state compression.",
    "ham_lola": "Surprise-gated exact softmax recall fallback over high-error tokens with linear state.",
    "ttt_linear": "Online test-time gradient descent updating a linear fast-weight key-value matrix.",
    "ttt_mlp": "Online test-time gradient descent updating a two-layer fast-weight MLP per token.",
    "titans": "Momentum-accelerated test-time associative memory with learned decay and surprise updates.",
    "lact": "Chunk-level Muon-orthogonalized gradient updates on a two-layer fast-weight MLP.",
    "lightning": "Fixed-slope per-head exponential decay linear attention without data-dependent gates.",
    "mlstm": "Matrix-memory LSTM with exponential input/forget gates and stabilized log-denominator.",
    "cyfa": "Real Fourier fractional cyclic slot transport across odd-sized clock memory banks.",
    "gsa2": "Normalized Oja key-slot updates paired with delta-rule value slots.",
    "kla": "Kalman-gain linear attention tracking diagonal key covariance and measurement noise.",
    "eda": "Decoupled write-key delta updates separating erase keys from normalized write vectors.",
    "deltaformer": "Softmax-normalized query/key feature maps inside a gated delta-rule matrix recurrence.",
    # Sparse
    "qsa": "Pooled block-mean key summaries routed top-k per query over causal blocks.",
    "seer": "Learned block router distilled via KL from causal pooled-key attention scores.",
    "cobs_sparse": "Cumulant-based block sparse routing using causal prefix mean and second-moment bounds.",
    "csa2": "Dual-branch local sliding-window attention blended with top-k compressed block summaries.",
    "ksa": "Local sliding-window attention blended with softmax over all completed block means.",
    "maglev": "Local sliding-window attention paired with block summaries strictly outside the local window.",
    "nha": "Dual-branch local window and causal softmax-normalized slot-memory summaries.",
    "dsa_moe": "DeepSeek Sparse Attention indexer paired with aux-free sparse MoE.",
    "moba_moe": "Mixture of Block Attention paired with aux-free sparse MoE.",
    # Attention / KV-Friendly
    "swa": "Causal sliding-window attention restricting context to the most recent window tokens.",
    "gva": "Grouped value attention deriving keys from normalized values via a learned head transform.",
    "fox": "Forgetting Transformer adding causal cumulative log-sigmoid decay biases to attention logits.",
    "fix": "Fine-grained per-element log-sigmoid decay gates applied across value channels.",
    "wall_attn": "Per-element cumulative forgetting gates applied inside causal query-key dot products.",
    "multimax": "Piecewise-linear three-slope score rescaling before causal softmax attention.",
    "lfm2_conv": "Gated causal depthwise short-convolution block replacing dot-product attention.",
    "hysparse2": "Hybrid sparse attention sharing compressed/full KV context with local window refinement.",
    "entmax_attn": "Sparse alpha-entmax attention normalization replacing dense softmax probabilities.",
    "gau_relu2": "Squared-ReLU attention normalized by sequence length with SiLU output gating.",
    "row_l2_attn": "L2 row-normalized signed attention score weights instead of softmax.",
    "mova": "Mixture-of-Value-Experts routing top-k token value projections before grouped attention.",
    "kv_mirror": "Mirrored cross-layer key-value projection sharing preceding block hidden inputs.",
    "orthros": "Temporal-shifted KV attention reading only the preceding token hidden state for keys/values.",
    "mla_nope": "Multi-head Latent Attention omitting decoupled RoPE dimensions (pure NoPE).",
    "mla_qknorm": "Multi-head Latent Attention with per-head QK normalization on materialized keys.",
    "mla_nope_qknorm": "NoPE Multi-head Latent Attention with per-head QK normalization.",
    # Residual
    "simplehc": "Identity-residual multi-stream hyper-connections with shared block-level softmax/sigmoid gates.",
    "msar": "Multi-scale causal depthwise-pooled residual history queried via depth attention.",
    "mhc_lite": "Exact doubly stochastic cyclic-permutation mixture over parallel residual streams.",
    "go_mhc": "Skew-symmetric Cayley orthogonal residual stream mixing matrix.",
    "xhc": "Fixed-identity multi-stream residual updating only top-k active streams per sublayer.",
    "mhar": "Per-head depth attention queries aggregating RMS-normalized layer update sources.",
    "lr_attnres": "Low-rank projected depth keys for memory-efficient attention over residual history.",
    "moda": "Four-branch learned depth-attention mixture gated dynamically by current hidden state.",
    "ngpt": "Hyperspherical normalized Transformer interpolating unit-norm states with learned eigen-LRs.",
    "unet_skip": "Symmetric encoder-to-decoder U-Net skip bridges gated across matched depth pairs.",
    "whitematter": "Soft-compressed depth source bank queried by learned block-level depth weights.",
    "denseformer_gqa": "Dense Weighted Averaging adding learned linear skip weights across all prior layer outputs.",
    "laurel_gqa": "Learned augmented residual combining scaled identity with a low-rank residual bottleneck.",
    "ddl_gqa": "Delta-rule depth update projecting and reflecting residual states along a learned direction.",
    "value_residual_gqa": "Cross-layer value residual blending each layer's V with first-layer V0.",
    "perinorm_gqa": "Peri-LN applying RMSNorm both before and after each attention and FFN branch.",
    "deepnorm_gqa": "Post-LN with DeepNorm residual scaling alpha=(2L)^0.25 for deep stability.",
    "sandwich_gqa": "Sandwich-Norm placing LayerNorm on FFN/attention branch outputs inside pre-norm blocks.",
    # MoE & Hybrids
    "remoe": "ReLU-routed sparse experts with L1-regularized continuous gate sparsity.",
    "deepseek_v3_group_moe": "Group-limited top-k aux-free MoE (8 experts, 4 groups) with a shared expert.",
    "qwen3_moe_gated_shared": "Aux-free sparse MoE paired with a sigmoid-gated always-active shared expert.",
    "moe_expert_choice": "Causal expert-choice top-k routing balancing token load by construction.",
    "moe_conv_swiglu": "Aux-free sparse MoE using causal depthwise-convolved ConvSwiGLU experts.",
    "moe_mtp": "Aux-free sparse MoE paired with multi-token prediction auxiliary heads.",
    "moe_fine_grained": "Fine-grained aux-free MoE routing top-4 of 16 narrower experts per token.",
    "moe_attnres": "Aux-free sparse MoE stacked with Block Attention Residuals over depth.",
    "moe_mhc": "Aux-free sparse MoE paired with doubly stochastic Manifold Hyper-Connections.",
    "moe_quantile": "Quantile-thresholded sparse expert routing without auxiliary load-balancing loss.",
    "moe_mqb": "Histogram-calibrated quantile-balanced sparse expert routing.",
    "moe_zero_top_p": "Dynamic top-p routing with learnable zero-compute skip experts.",
    "qwen3_next_hybrid": "3:1 GDN/GQA hybrid with gated shared-expert MoE and elementwise attention output gate.",
    "minimax_lightning_hybrid": "7:1 Lightning-attention and GQA hybrid over aux-free sparse MoE layers.",
    "jamba_mamba2_hybrid": "3:1 Mamba-2 and GQA hybrid over aux-free sparse MoE layers.",
    "zamba_hybrid": "3:1 Mamba-2 and GQA hybrid with dense SwiGLU feed-forward blocks.",
    "hybrid_rwkv7_gqa_3_1": "Three RWKV-7 recurrent layers interleaved per global RoPE GQA layer.",
    "hybrid_mamba3_mla_3_1": "Three Mamba-3 complex-rotary SSM layers interleaved per MLA latent layer.",
    "hybrid_titans_swa": "Three Titans momentum-memory layers interleaved per sliding-window attention layer.",
    "hybrid_gdn2_dsa_moe": "Three GDN-2 layers per DeepSeek Sparse Attention layer over aux-free MoE.",
    "gdn_hybrid": "Three Gated DeltaNet layers interleaved per global attention layer (3:1 alias).",
    "kda_hybrid": "Three Kimi Delta Attention layers interleaved per MLA latent layer (3:1 alias).",
    # Norms & PEs
    "dyt_gqa": "Dynamic Tanh elementwise activation replacing RMSNorm layers with GQA.",
    "derf_gqa": "Learned error-function (erf) transform replacing RMSNorm layers with GQA.",
    "param_free_rms_gqa": "Parameter-free RMSNorm without learnable channel scale weights.",
    "seednorm_gqa": "SeedNorm RMS scaling combining a scalar residual gain with channelwise weights.",
    "avnorm_gqa": "Adaptive variance RMS normalization with learned positive scale and affine shift.",
    "fope_gqa": "Fourier Position Embedding mixing harmonic frequency bases inside rotary attention.",
    "yarn_gqa": "YaRN frequency-ramped RoPE scaling for extended-context interpolation.",
    "alibi_gqa": "Linear causal distance bias (ALiBi) added to attention logits without rotary embeddings.",
    "partial_rope_gqa": "Partial RoPE rotating half of head dimensions while leaving the remaining half unrotated.",
    "grape_gqa": "Ordered rank-two Rodrigues rotations in learned overlapping planes (GRAPE).",
    "drope_gqa": "Rotary embeddings designed to drop to identity mid-training (DroPE).",
    "rope2d_gqa": "Disjoint 2D row/column rotary coordinate rotations for structured token grids.",
    # Looped & Memory
    "loop_fixed_recursive": "Tied core stack repeated 3 times without step embeddings or gradient truncation.",
    "loop_huginn": "Random-depth recurrent stack with bounded tanh updates and truncated BPTT.",
    "loop_ut_act": "Universal-Transformer ACT dynamically halting tokens via cumulative ponder mass.",
    "loop_loopformer": "LoopFormer conditioning step transitions via tanh-bounded step-embedding modulation.",
    "loop_circle": "Cyclic layer-order ring recurrence with delta-magnitude halting gates.",
    "loop_plt": "Recurrent stack sharing cached global KV states across loop passes.",
    "loop_discoloop": "Discrete shortlist token-embedding bottleneck inserted between recurrent passes.",
    "loop_foil": "Tied recurrent stack paired with MoE layers executed under algorithmic FOIL accounting.",
    "loop_shift1_fbt": "Single-pass feedback Transformer adding t-1 top-layer states into embeddings.",
    "xgram_gqa": "Independently gated causal n-gram lookup tables for orders 1..N beside GQA.",
    "pkm_gqa": "Product-Key Memory performing top-k Cartesian key-table lookup beside GQA.",
    "ple_stem_gqa": "Shared token embedding stem with per-layer learned projections added to block inputs.",
    "cartridge_gqa": "Trainable static prefix cartridge tokens prepended to GQA key-value context.",
}

for _preset_name, _meta in PRESET_META.items():
    if _preset_name in _PRESET_META_MECHANISM_OVERRIDES:
        _blurb = _PRESET_META_MECHANISM_OVERRIDES[_preset_name]
        _meta["tagline"] = _blurb
        _meta["key_mechanism"] = _blurb
    if _preset_name in _FLAGSHIP_PRESETS:
        _meta["tier"] = "flagship"
    elif _preset_name in _REFERENCE_PRESETS:
        _meta["tier"] = "reference"
    elif _preset_name in _ARCHIVE_PRESETS:
        _meta["tier"] = "archive"
    else:
        _meta["tier"] = "study"
    if _preset_name in _PROXY_STUB_PRESETS:
        _meta["fidelity_tier"] = "proxy_stub"
    elif _preset_name in _ALIAS_PRESETS:
        _meta["fidelity_tier"] = "alias"
    else:
        _meta["fidelity_tier"] = "faithful_core"


def _is_builtin_plugin(spec: dict[str, Any]) -> bool:
    builtin_root = (Path(__file__).resolve().parents[1] / "methods").resolve()
    return Path(spec["path"]).resolve().is_relative_to(builtin_root)


def get_preset(name: str, /, **overrides: Any) -> LMConfig:
    """Return a frozen configuration with validated caller overrides."""
    from .plugins import apply_plugin, discover_plugins

    discovered = discover_plugins()
    if name not in PRESETS:
        if name in discovered:
            return apply_plugin(LMConfig(), name, **overrides)
        all_names = list_presets()
        matches = difflib.get_close_matches(name, all_names, n=5)
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        raise KeyError(f"Unknown preset {name!r}.{hint} Run 'tinyarch-lab list' to see all {len(all_names)} presets.")
    if name in discovered:
        if not _is_builtin_plugin(discovered[name]):
            raise ValueError(f"External plugin cannot override built-in preset: {name}")
        return apply_plugin(PRESETS[name], name, **overrides)
    overrides.setdefault("plugin", "")
    config = PRESETS[name].with_updates(**overrides)
    config.validate()
    return config


def build_model(config_or_name: LMConfig | str, **overrides: Any) -> ModularLM:
    """Construct a model from either a registered name or an explicit config."""
    from .lm import ModularLM

    if isinstance(config_or_name, str):
        config = get_preset(config_or_name, **overrides)
    elif isinstance(config_or_name, LMConfig):
        config = config_or_name.with_updates(**overrides)
        config.validate()
    else:
        raise TypeError("config_or_name must be an LMConfig or preset name")
    from .plugins import build_plugin_model, discover_plugins

    discovered = discover_plugins()
    plugin_key = config.name if config.plugin is None else config.plugin
    if config.plugin and config.plugin not in discovered:
        raise KeyError(f"Unknown plugin {config.plugin!r}")
    if plugin_key in discovered:
        if plugin_key in PRESETS and not _is_builtin_plugin(discovered[plugin_key]):
            raise ValueError(f"External plugin cannot override built-in preset: {plugin_key}")
        return build_plugin_model(plugin_key, config=config)
    return ModularLM(config)


def list_presets(family: str | None = None) -> list[str]:
    """List preset names in stable alphabetical order, optionally by family."""
    from .plugins import discover_plugins

    names = {name for name, config in PRESETS.items() if family is None or config.family == family}
    names.update(name for name, spec in discover_plugins().items() if family is None or spec["family"] == family)
    return sorted(names)
