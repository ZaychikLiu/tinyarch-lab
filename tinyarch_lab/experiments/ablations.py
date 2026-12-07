"""Cost-calibrated, paired micro ablations of composable model mechanisms.

Each ordinary suite varies one categorical mechanism; compound levels such as
Smear+Backout are explicitly bundles, not estimates of their individual effects.
T0-v2 runs non-repeating single-epoch batches, unweighted evaluation probes
(``eval_mode="unweighted_bpb_probe"``), matched WSD-SH LR tuning for optimizer
comparisons, multi-seed CRN uncertainty bounds, MDS-6 diagnostics, and
FairnessLedger checks. Calibration prevents tiny micro-FFN collapses when wider
grids match and discloses all adjusted fields.
"""

from __future__ import annotations

import heapq
import math
import multiprocessing
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from typing import Any, Literal, cast

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.protocol.calibrate import calibrate_triple_aligned
from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
from tinyarch_lab.protocol.fairness import apply_holm_bonferroni_to_ledgers, detect_config_confounders

from .fair_sweep import aggregate_seed_health, evaluate_run_fairness, run_multiseed_crn, select_anchored_lr
from .runner import (
    _ORIG_CALIBRATE_TO_ANCHOR,
    CRN_DEFAULT_SEEDS,
    _calibrate_micro_config,
    _config,
    _cpu_run,
    _fast_calibrate_width,
    _json_value,
    _resolve_comparison_status,
    _select_disjoint_hpo_seed,
    _single_thread_pool_env,
    _train,
    _triple_alignment,
    make_multitask_dataset,
)


def _suite(title, axis, description, base, arms, source, **extra):
    return dict(
        title=title,
        axis=axis,
        description=description,
        anchor_arm=next(iter(arms)),
        source_provenance=source,
        base=base,
        arms=arms,
        **extra,
    )


_LM_CONFIG_FIELDS = frozenset(LMConfig.__dataclass_fields__)
_NON_CONFIG_ARM_KEYS = frozenset(
    {
        "optimizer",
        "preset",
        "lr_schedule",
        "horizon_rule",
        "horizon_mult",
        "repeat_epochs",
    }
)


ABLATION_SUITES: dict[str, dict[str, Any]] = {
    "short_conv_placement": _suite(
        "GDN short convolution",
        "short_convolution",
        "Vary convolution placement or operator on the same GDN shell.",
        dict(mixer="gdn", pe="nope", use_short_conv=True, conv_on_q=False, conv_on_k=False, conv_on_v=False),
        {
            "None": {},
            "Q-only": dict(conv_on_q=True),
            "K-only": dict(conv_on_k=True),
            "K+V": dict(conv_on_k=True, conv_on_v=True),
            "Tied-KV": dict(conv_on_k=True, conv_on_v=True, conv_tie_kv=True),
            "Q+K+V": dict(conv_on_q=True, conv_on_k=True, conv_on_v=True),
            "Dynamic-Conv": dict(conv_on_k=True, conv_on_v=True, use_dynamic_short_conv=True),
        },
        "Short-convolution placement ablation across Q/K/V projections",
    ),
    "hybrid_ratio": _suite(
        "GDN / GQA layer ratio",
        "layer_mixers",
        "Eight fixed layers make 7:1 exact; all layers use NoPE.",
        dict(n_layers=8, pe="nope", hybrid_global_pe="nope"),
        {
            "Pure GDN": dict(layer_mixers=("gdn",) * 8),
            "7:1": dict(layer_mixers=("gdn",) * 7 + ("gqa",)),
            "3:1": dict(layer_mixers=(("gdn",) * 3 + ("gqa",)) * 2),
            "1:1": dict(layer_mixers=("gdn", "gqa") * 4),
            "Pure GQA": dict(layer_mixers=("gqa",) * 8),
        },
        "Inter-layer recurrent/full attention ratio study",
    ),
    "attention_modifiers": _suite(
        "Attention modifier packages",
        "attention_modifier",
        "One modifier package at a time; +Smear+Backout and +PairedHead+KeyOffset are bundled joint packages over Dense GQA (qk_norm=False).",
        dict(qk_norm=False, n_heads=4),
        {
            "Dense GQA": {},
            "+QK-Norm": dict(qk_norm=True),
            "+LearnableSink": dict(learnable_sink=True),
            "+HeadwiseGate": dict(output_gate="headwise"),
            "+XSA": dict(use_xsa=True),
            "+DiffAttnV2": dict(use_diff_attn_v2=True),
            "+CanonABCD": dict(canon_abcd=True),
            "+Smear+Backout": dict(use_smear=True, use_backout=True),
            "+PairedHead+KeyOffset": dict(paired_heads=True, key_offset=True),
            "+ISRU-Softcap": dict(logit_softcap=15.0, softcap_mode="isru"),
        },
        "Composable attention modifier mechanisms",
    ),
    "residual_highways": _suite(
        "Residual highways",
        "residual",
        "Fixed dense shell and normalization; vary the depth-routing mechanism.",
        {},
        {
            **{
                title: dict(residual=value)
                for title, value in (
                    ("PreNorm", "prenorm"),
                    ("PeriNorm", "perinorm"),
                    ("HC", "hc"),
                    ("mHC", "mhc"),
                    ("mHC-lite", "mhc_lite"),
                    ("SimpleHC", "simple_hc"),
                    ("AttnRes", "attnres"),
                    ("Block-AttnRes", "block_attnres"),
                    ("MHAR", "mhar"),
                    ("nGPT", "ngpt"),
                    ("MUDD", "mudd"),
                )
            },
            "Model Carving": dict(carving_gates=True),
        },
        "Residual highway mechanisms across depth",
    ),
    "attnres_2x2x2_factorial": _suite(
        "AttnRes 2 × 2 × 2 factorial",
        "attnres_factorial",
        "Eight cells and twelve single-factor edges; anchor deltas alone are not causal main effects.",
        dict(residual="attnres"),
        {
            f"embed={embed},init={init},separate={separate}": dict(
                attnres_include_embed=embed,
                attnres_init_mode=init,
                attnres_separate_sublayers=separate,
            )
            for embed, init, separate in product((True, False), ("zero", "prev_focus"), (True, False))
        },
        "2x2x2 AttnRes architectural factorial (embedding, init, sublayer separation)",
    ),
    "moe_balancing": _suite(
        "MoE balancing and sharing",
        "moe_routing_policy",
        "Fixed expert inventory; Shared-Pool toggles sharing against Aux-Loss.",
        dict(ffn="moe", moe_balance="aux_loss"),
        {
            "Aux-Loss": {},
            "Loss-Free Bias": dict(moe_balance="aux_free"),
            "Quantile Balance": dict(moe_balance="quantile"),
            "Causal MQB": dict(moe_balance="mqb"),
            "Hash": dict(moe_balance="hash"),
            "Zero-Expert Top-P": dict(moe_balance="zero_expert_top_p"),
            "Shared-Pool": dict(moe_shared_pool=True),
            "No-ReNorm Softmax": dict(moe_balance="aux_loss", moe_renorm=False),
        },
        "MoE routing and load-balancing policies",
    ),
    "loop_depth_triple_aligned": _suite(
        "Loop depth and SMELT gaps",
        "loop_mode",
        "Two repeats per arm except URM (four, final two differentiated); loop_mode=none executes once. URM is a bundled intervention. Report parameter/cache gaps.",
        dict(loop_repeats=2, huginn_mean=2.0, huginn_sigma=0.0),
        {
            **{
                title: dict(loop_mode=value)
                for title, value in (
                    ("Dense (1x)", "none"),
                    ("ABCABC (2x)", "abcabc"),
                    ("Huginn (2x)", "huginn"),
                    ("Ouro Multi-Exit", "ouro"),
                    ("DeepLoop", "deeploop"),
                    ("UT-ACT", "ut_act"),
                    ("PLT", "plt"),
                    ("DiscoLoop", "discoloop"),
                )
            },
            "Untied Depth-Matched Dense (6 layers)": dict(n_layers=6, loop_mode="none"),
            "URM (ConvSwiGLU+TBPTL)": dict(
                ffn="conv_swiglu",
                loop_mode="fixed_recursive",
                loop_repeats=4,
                loop_truncate_bptt=2,
            ),
        },
        "Looped-depth mechanism and SMELT alignment study",
    ),
    "optimizer_comparison": _suite(
        "Optimizer comparison",
        "optimizer",
        "Optimizer-inclusive IsoFLOP comparison with matched seed, batches, token budget, and WSD-SH LR tuning; FFN capacity and bounded model-width changes are recorded nuisance adjustments.",
        {},
        {
            title: dict(optimizer=value)
            for title, value in (
                ("AdamW", "adamw"),
                ("Muon", "muon_hybrid"),
                ("NorMuon", "normuon_hybrid"),
                ("Contra→Soft-Muon", "contra_soft_muon"),
                ("Hyperball", "hyperball_hybrid"),
                ("MuonH", "muonh"),
                ("SSO", "sso_hybrid"),
                ("SOAP", "soap_hybrid"),
                ("Dion", "dion_hybrid"),
                ("MARS", "mars_hybrid"),
                ("PolarAdamW", "polar_adamw"),
                ("Scion", "scion_hybrid"),
                ("Adam-atan2", "adam_atan2"),
                ("ANVIL", "anvil_hybrid"),
                ("Streaming-Muon", "streaming_muon"),
                ("Cautious AdamW", "cautious_adamw"),
                ("GaLore", "galore_hybrid"),
                ("Lion", "lion"),
                ("Schedule-Free", "schedule_free"),
                ("Transport-Muon", "transport_muon"),
                ("MuonR", "muonr_hybrid"),
                ("Echelon", "echelon_hybrid"),
                ("MuonClip", "muon_clip"),
                ("Cautious Muon", "cautious_muon"),
                ("AdEMAMix", "ademamix"),
                ("PSGD-Kron", "psgd_kron"),
                ("Shampoo", "shampoo_hybrid"),
                ("Polar-Express", "polar_express_hybrid"),
                ("Newton-Muon", "newton_muon"),
                ("Pion", "pion"),
                ("MuonC", "muonc"),
                ("MuonC-Hybrid", "muonc_hybrid"),
                ("Stiefel-Muon", "stiefel_muon"),
                ("MuonT", "muont"),
                ("AdamT", "adamt"),
                ("Muon-SODA", "muon_soda"),
                ("KL-PSGD", "kl_psgd"),
                ("Feature-Newton-Muon", "feature_newton_muon"),
                ("Conic-Lifting", "conic_lifting"),
                ("Spectral-Sphere-Muon", "spectral_sphere_muon"),
                ("Row-Spectral-Muon", "row_spectral_muon"),
            )
        },
        "Optimizer geometry comparison with cost-calibrated Dense GQA capacity",
    ),
    "linear_families_isoflop": _suite(
        "Linear mixer families",
        "mixer_mechanism",
        "Common NoPE shell; QKVO-RoPE is an explicit DeltaNet variant.",
        dict(pe="nope"),
        {
            title: dict(mixer=mixer, **options)
            for title, mixer, options in (
                ("GDN", "gdn", {}),
                ("Stable GDN-2", "stable_gdn2", {}),
                ("KDA", "kda", {}),
                ("DeltaNet", "deltanet", {}),
                ("Stable GDN-2 (D-Clamp)", "stable_gdn2", dict(stable_gdn2_mode="d_clamp")),
                ("Stable GDN-2 (j-Proj)", "stable_gdn2", dict(stable_gdn2_mode="j_proj")),
                ("DeltaNet+QKVO-RoPE", "deltanet", dict(use_qkvo_rope=True)),
                ("GLA", "gla", {}),
                ("Mamba-2", "mamba2", {}),
                ("Mamba-3", "mamba3", {}),
                ("RWKV-7", "rwkv7", {}),
                ("HGRN2", "hgrn2", {}),
                ("DeltaProduct", "deltaproduct", {}),
                ("MoM/SSE", "mom", {}),
                ("Comba", "comba", {}),
                ("GSA2", "gsa2", {}),
                ("ELU-QKNorm", "elu_qknorm", {}),
                ("TTT-MLP", "ttt_mlp", {}),
                ("LaCT", "lact", {}),
            )
        },
        "Linear and fast-weight recurrent mixer mechanisms",
    ),
    "sparse_and_kv_families": _suite(
        "Sparse and KV mixer families",
        "mixer_mechanism",
        "Common NoPE shell and disabled QK norm permit valid MLA comparison; IndexCache toggles DSA sharing.",
        dict(pe="nope", qk_norm=False, mla_qk_norm=False),
        {
            title: dict(mixer=mixer, **options)
            for title, mixer, options in (
                ("GQA", "gqa", {}),
                ("MLA", "mla", {}),
                ("YOCO", "yoco", {}),
                ("HySparse2", "hysparse2", {}),
                ("DSA", "dsa", {}),
                ("IndexCache", "dsa", dict(dsa_share_indexer=True)),
                ("NSA", "nsa", {}),
                ("MoBA", "moba", {}),
                ("QSA", "qsa", {}),
                ("Seer", "seer", {}),
                ("COBS", "cobs", {}),
                ("WallAttn", "wall_attn", {}),
                ("FoX", "fox", {}),
                ("Entmax", "entmax_attn", {}),
            )
        },
        "Sparse and KV-compressed attention mechanisms",
    ),
    # A common larger compute budget makes integer expert-width calibration
    # resolvable at the same 1.5% tolerance, before observing any training loss.
    "loop_moe_2x2_factorial": _suite(
        "Sparse experts × recurrent depth",
        "loop_moe_factorial",
        "Dense/MoE × one pass/PRC two repeats, with untied six-layer controls. Width calibration is a recorded nuisance adjustment.",
        dict(d_ff=512, loop_repeats=2, moe_expert_dim=64),
        {
            "Dense (1x)": {},
            "MoE (1x)": dict(ffn="moe"),
            "Dense PRC (2x)": dict(loop_mode="prc"),
            "MoE PRC (2x)": dict(ffn="moe", loop_mode="prc"),
            "Untied Depth-Matched Dense": dict(n_layers=6),
            "Untied Depth-Matched MoE": dict(n_layers=6, ffn="moe"),
        },
        "Factorial sparse-expert and recurrent-depth mechanism controls",
    ),
    "looped_moe_design_space": _suite(
        "Looped expert design space",
        "loop_moe_design",
        "Paired recurrent expert packages; bundled router, normalization and depth changes are explicitly descriptive.",
        dict(ffn="moe", loop_mode="prc", loop_repeats=2, moe_expert_dim=64),
        {
            "PRC-MoE (Shared Router)": {},
            "LOOM (Per-Step Router + PostNorm)": dict(moe_loop_router_mode="per_step", moe_post_norm=True),
            "Step-Conditioned Router": dict(moe_loop_router_mode="step_conditioned"),
            "LoopMoE (IterAdaLN)": dict(loop_iter_adaln=True),
            "FOIL": dict(loop_mode="foil"),
            "Shared-Pool PRC-MoE": dict(moe_shared_pool=True),
            "LatentMoE-PRC": dict(ffn="latent_moe"),
            "Ouro-MoE": dict(loop_mode="ouro"),
            "MoR-MoE": dict(loop_mode="mor"),
            "YOCO-U-MoE": dict(loop_mode="yoco_u"),
        },
        "Recurrent sparse-expert routing, normalization and sharing mechanisms",
    ),
    "residual_highways_x_looped_moe": _suite(
        "Residual highways over recurrent experts",
        "loop_moe_residual",
        "Fixed PRC sparse-expert core; residual routing or the declared Canon convolution package varies.",
        dict(ffn="moe", loop_mode="prc", loop_repeats=2, moe_expert_dim=64),
        {
            "PreNorm": {},
            "DeepLoop": dict(loop_mode="deeploop"),
            "mHC": dict(residual="mhc"),
            "mHC-lite": dict(residual="mhc_lite"),
            "SimpleHC": dict(residual="simple_hc"),
            "Block-AttnRes (Tied Q)": dict(residual="block_attnres"),
            "Block-AttnRes (Untied Q)": dict(residual="block_attnres", loop_untie_attnres_queries=True),
            "MSAR": dict(residual="msar"),
            "Canon ABCD": dict(canon_abcd=True),
        },
        "Residual conditioning and recurrent expert depth study",
    ),
    "cross_axis_hybrid_and_memory_loop_moe": _suite(
        "Hybrid mixers and memory over recurrent experts",
        "loop_moe_cross_axis",
        "Declared mixer/memory packages over a PRC expert core; Engram one-pass control isolates recurrence.",
        dict(
            ffn="moe",
            loop_mode="prc",
            loop_repeats=2,
            moe_expert_dim=64,
            pe="nope",
            qk_norm=False,
            mla_qk_norm=False,
        ),
        {
            "GQA PRC-MoE": {},
            "+SharedKV": dict(loop_share_global_kv=True),
            "KDA+MLA PRC-MoE (+SharedKV)": dict(layer_mixers=("kda", "kda", "kda", "mla"), loop_share_global_kv=True),
            "GDN+DSA PRC-MoE": dict(layer_mixers=("gdn", "gdn", "gdn", "dsa")),
            "Engram + MoE (1x)": dict(memory_aug="engram", loop_mode="none"),
            "Engram + PRC-MoE": dict(memory_aug="engram"),
            "Over-Embedding + PRC-MoE": dict(memory_aug="oe"),
            "PRC-MoE + HeadwiseGate + XSA": dict(output_gate="headwise", use_xsa=True),
        },
        "Cross-axis hybrid attention, recurrent experts and external memory controls",
    ),
    "moe_residual_240tpp": _suite(
        "MoE residual routing (T0-v2 micro-proxy; 240-TPP on cluster)",
        "moe_residual",
        "Compares PreNorm, HC, mHC, SimpleHC, and iHC residual streams over the Grug MoE architecture under matched algorithmic MoE compute at T0-v2 micro scale (240-TPP targets live on T2/T3 cluster).",
        dict(moe_expert_dim=64, d_ff=128),
        {
            preset: dict(preset=preset)
            for preset in ("grug_moe", "grug_moe_hc", "grug_moe_mhc", "grug_moe_simplehc", "grug_moe_ihc")
        },
        "MoE residual routing comparison on algorithmic micro MoE track",
    ),
    "canon_shortconv_ablation": _suite(
        "Canon depth and ShortConv ablation",
        "canon_shortconv",
        "Compares Dense GQA, AttnRes, Canon-ABCD depth variants, N-gram Canon AttnRes, Hydra, and output-side ShortConv placements; note that Canon/Hydra presets bundle ffn='relu2' (and N-gram memory, gating, or softcap packages) against SwiGLU baselines.",
        {},
        {
            preset: dict(preset=preset)
            for preset in (
                "dense_gqa",
                "attnres",
                "attnres_full_canon_abcd",
                "canon_depth_lab",
                "ngram_canon_attnres",
                "hydra",
                "sconv_out",
                "sconv_dynamic_out",
            )
        },
        "Canon depth routing, N-gram memory, Hydra, and output ShortConv ablation",
    ),
    "pe_longctx_ablation": _suite(
        "Positional encodings & extrapolation",
        "pe",
        "Controlled positional encoding ablation over a shared GQA + QK-Norm shell with 2x context-length extrapolation evaluation.",
        dict(mixer="gqa", qk_norm=True),
        {
            "RoPE": dict(pe="rope"),
            "NoPE": dict(pe="nope"),
            "Partial-RoPE": dict(pe="partial_rope"),
            "YaRN": dict(pe="yarn", yarn_scale=1.0),
            "FoPE": dict(pe="fope"),
            "ALiBi": dict(pe="alibi"),
            "DRoPE": dict(pe="drope", drope_drop_step=18),
            "Half-Trunc-RoPE": dict(pe="half_truncated_rope"),
            "PoPE": dict(pe="pope"),
        },
        "Positional encoding and long-context extrapolation mechanism study",
    ),
    "norm_ffn_ablation": _suite(
        "Normalization & FFN activations",
        "norm_ffn",
        "Controlled comparison of normalization layers (including weight-decayed Zero-Centered RMSNorm) and gated/polynomial FFN activations.",
        dict(norm="rmsnorm", ffn="swiglu"),
        {
            "RMSNorm+SwiGLU": {},
            "LayerNorm+SwiGLU": dict(norm="layernorm"),
            "Zero-Centered RMSNorm": dict(norm="zero_centered_rmsnorm"),
            "DyT": dict(norm="dyt"),
            "Derf": dict(norm="derf"),
            "Param-Free RMSNorm": dict(norm="param_free_rmsnorm"),
            "ReLU2 FFN": dict(ffn="relu2"),
            "SiTU-GLU": dict(ffn="situ_glu"),
            "PowLU FFN": dict(ffn="powlu"),
            "ConvSwiGLU": dict(ffn="conv_swiglu"),
        },
        "Normalization and FFN activation ablation under calibrated FLOPs",
    ),
    "precision_kv_quant_ablation": _suite(
        "Precision & KV-cache quantization",
        "precision_kv",
        "Simulated low-precision Linear STE, stochastic rounding, BitNet-1.58, causal KV-cache quantization (FP8/KIVI-4/KIVI-2), and CLA KV sharing over GQA.",
        dict(mixer="gqa"),
        {
            "FP32": dict(precision_sim="fp32"),
            "BF16": dict(precision_sim="bf16"),
            "FP8-Block": dict(precision_sim="fp8_block"),
            "MXFP8": dict(precision_sim="mxfp8"),
            "MXFP4+RHT": dict(precision_sim="mxfp4_rht"),
            "NVFP4": dict(precision_sim="nvfp4"),
            "NVFP4+SR": dict(precision_sim="nvfp4", stochastic_rounding=True),
            "FourOverSix": dict(precision_sim="four_over_six"),
            "BitNet-1.58": dict(bitnet_ternary=True),
            "CLA KV-Share": dict(kv_share_mode="cla"),
            "KV-FP8": dict(kv_quant_mode="fp8_e4m3"),
            "KV-KIVI-4bit": dict(kv_quant_mode="kivi_int4"),
            "KV-KIVI-2bit": dict(kv_quant_mode="kivi_int2"),
        },
        "Simulated precision, ternary quantization, KV-cache compression, and cross-layer KV sharing study",
    ),
    "optimizer_pion_horizon_ablation": _suite(
        "Iso-spectral & horizon schedules",
        "optimizer",
        "Optimizer comparison crossing AdamW, Muon, MuonH, Pion, Hyperball, Polar-Express, and MuonR with cosine, WSD-linear, constant, and live 2x-horizon wd_only vs sqrt_t scaling; MuonH (cosine) sets tie_embeddings=False (untied input/output embeddings) and 2x-horizon arms run under comparison_basis='horizon_scaling'.",
        {},
        {
            "AdamW (cosine)": dict(optimizer="adamw", lr_schedule="cosine"),
            "Muon (cosine)": dict(optimizer="muon_hybrid", lr_schedule="cosine"),
            "Muon (WSD-linear)": dict(optimizer="muon_hybrid", lr_schedule="wsd_linear"),
            "Muon (constant)": dict(optimizer="muon_hybrid", lr_schedule="constant"),
            "MuonH (cosine)": dict(optimizer="muonh", lr_schedule="cosine", tie_embeddings=False),
            "Pion (msign, cosine)": dict(optimizer="pion", lr_schedule="cosine"),
            "Pion (msign, WSD-linear)": dict(optimizer="pion", lr_schedule="wsd_linear"),
            "Hyperball (cosine)": dict(optimizer="hyperball_hybrid", lr_schedule="cosine"),
            "Polar-Express (cosine)": dict(optimizer="polar_express_hybrid", lr_schedule="cosine"),
            "MuonR (cosine)": dict(optimizer="muonr_hybrid", lr_schedule="cosine"),
            "AdamW (WSD-linear, 1x)": dict(optimizer="adamw", lr_schedule="wsd_linear"),
            "AdamW (WSD-linear, 2x, wd_only)": dict(
                optimizer="adamw", lr_schedule="wsd_linear", horizon_rule="wd_only", horizon_mult=2
            ),
            "AdamW (WSD-linear, 2x, sqrt_t)": dict(
                optimizer="adamw", lr_schedule="wsd_linear", horizon_rule="sqrt_t", horizon_mult=2
            ),
            "Muon (WSD-linear, 2x, sqrt_t)": dict(
                optimizer="muon_hybrid", lr_schedule="wsd_linear", horizon_rule="sqrt_t", horizon_mult=2
            ),
        },
        "Iso-spectral Pion (arXiv:2605.12492) and Theorem 1 horizon scaling ablation",
    ),
    "looped_r4_and_looptitan_ablation": _suite(
        "Looped r=4 scaling vs non-looped baseline",
        "loop_moe_r4",
        "Matched micro sparse-expert shell comparing 1x non-looped control against r=2/r=4 PRC recurrence, embedding injection, and untied Block-AttnRes queries.",
        dict(ffn="moe", moe_expert_ffn="relu2", moe_dense_prefix_layers=1, moe_expert_dim=64),
        {
            "Non-Looped Baseline": dict(loop_mode="none"),
            "PRC r=2": dict(loop_mode="prc", loop_repeats=2),
            "PRC r=4": dict(loop_mode="prc", loop_repeats=4),
            "PRC r=4 (Embed Injection)": dict(loop_mode="prc", loop_repeats=4, loop_core_input="embedding"),
            "PRC r=4 + Block-AttnRes (Untied)": dict(
                loop_mode="prc", loop_repeats=4, residual="block_attnres", loop_untie_attnres_queries=True
            ),
        },
        "Looped r=4 recurrence, embedding core injection, and shell routing ablation",
    ),
    "molt_alf_and_loop_branching_ablation": _suite(
        "MoLT, LoopRes, ALF & terminal loop branching",
        "loop_molt_alf",
        "Fixed two-pass recurrent shell comparing cross-loop attention readout (MoLT-R/MoLT-KV/U-MoLT), multi-branch terminal core mixture, sliding-window LoopRes, and ALF.",
        dict(loop_repeats=2),
        {
            "PRC (Standard)": dict(loop_mode="prc"),
            "MoLT-R": dict(loop_mode="molt_r"),
            "MoLT-KV": dict(loop_mode="molt_kv", loop_core_input="embedding"),
            "U-MoLT": dict(loop_mode="u_molt"),
            "Final-Loop Mixture (2x)": dict(loop_mode="prc", loop_final_mixture_branches=2),
            "LoopRes": dict(loop_mode="loopres", loopres_window=2),
            "ALF Feedback": dict(loop_mode="alf", alf_feedback=True),
        },
        "Cross-loop attention readout, strict-prefix restart, and feedback depth ablation",
    ),
    "loom_olmicro_and_sparse_frontier_ablation": _suite(
        "Depth routing, continuous ODE & sparse frontier",
        "mixer_depth_frontier",
        "Shared NoPE shell comparing QKV-split Block-AttnRes, Loomformer hyper-connections, Linear Depth Memory, Temporal Residuals, EFLA, Ellipsoid GDN-2, M2RNN, HLA-2, and Cumulant Sparse.",
        dict(pe="nope"),
        {
            "Dense GQA": dict(mixer="gqa"),
            "Block-AttnRes (QKV-Split)": dict(mixer="gqa", residual="block_attnres", attnres_qkv_split=True),
            "Loomformer": dict(mixer="gqa", residual="loom_hc", hc_streams=4, loom_streams=4, loom_drop_qkv_proj=True),
            "LDM": dict(mixer="gqa", residual="ldm"),
            "Temporal Residual": dict(mixer="gqa", residual="temporal_residual"),
            "EFLA": dict(mixer="efla"),
            "Stable GDN-2 (Ellipsoid)": dict(mixer="stable_gdn2", stable_gdn2_mode="ellipsoid"),
            "M2RNN": dict(mixer="m2rnn"),
            "HLA-2": dict(mixer="hla2"),
            "Cumulant Sparse": dict(mixer="cumulant_sparse"),
        },
        "Frontier depth-routing, continuous-time linear ODE, and sparse attention ablation",
    ),
    "air_muonc_and_relu2_geometry_ablation": _suite(
        "Cautious/geometric optimizers & horizon schedules",
        "optimizer",
        "IsoFLOP optimizer & LR schedule ablation covering AIR, scheduleless decay, MuonC, StiefelMuon, Toner, Muon-SODA, KL-PSGD, FeatureNewtonMuon, ConicLifting, SpectralSphere, and RowSpectralMuon.",
        {},
        {
            "AdamW (AIR)": dict(optimizer="adamw", lr_schedule="air"),
            "AdamW (Scheduleless)": dict(optimizer="adamw", lr_schedule="scheduleless"),
            "MuonC": dict(optimizer="muonc"),
            "MuonC-Hybrid": dict(optimizer="muonc_hybrid"),
            "Stiefel-Muon": dict(optimizer="stiefel_muon"),
            "MuonT": dict(optimizer="muont"),
            "AdamT": dict(optimizer="adamt"),
            "Muon-SODA": dict(optimizer="muon_soda"),
            "KL-PSGD": dict(optimizer="kl_psgd"),
            "Feature-Newton-Muon": dict(optimizer="feature_newton_muon"),
            "Conic-Lifting": dict(optimizer="conic_lifting"),
            "Spectral-Sphere-Muon": dict(optimizer="spectral_sphere_muon"),
            "Row-Spectral-Muon": dict(optimizer="row_spectral_muon"),
        },
        "Cautious/manifold optimizer geometry and horizon-free schedule ablation",
    ),
}


EXTENDED_ABLATION_SUITES: dict[str, dict[str, Any]] = {
    "horizon_tpp_and_repeat_ablation": _suite(
        "Horizon TPP & multi-epoch repeat scaling",
        "horizon_scaling",
        "Tests multi-horizon schedules (1x, 2x, 4x) with wd_only, sqrt_t, and completep scaling alongside multi-epoch token repetition.",
        {},
        {
            "1x Horizon (1-epoch)": dict(
                lr_schedule="wsd_linear", horizon_rule="wd_only", horizon_mult=1, repeat_epochs=1
            ),
            "2x Horizon (wd_only)": dict(lr_schedule="wsd_linear", horizon_rule="wd_only", horizon_mult=2),
            "2x Horizon (sqrt_t)": dict(lr_schedule="wsd_linear", horizon_rule="sqrt_t", horizon_mult=2),
            "2x Horizon (completep)": dict(lr_schedule="wsd_linear", horizon_rule="completep", horizon_mult=2),
            "4x Horizon (completep)": dict(lr_schedule="wsd_linear", horizon_rule="completep", horizon_mult=4),
            "2x Repeat (2 epochs)": dict(
                lr_schedule="wsd_linear", horizon_rule="completep", horizon_mult=2, repeat_epochs=2
            ),
            "4x Repeat (4 epochs)": dict(
                lr_schedule="wsd_linear", horizon_rule="completep", horizon_mult=4, repeat_epochs=4
            ),
        },
        "Horizon LR/WD scaling (completep) and multi-epoch data repetition ablation",
    ),
    "linear_state_size_and_norm_ablation": _suite(
        "Linear mixer state geometry & internal norms",
        "linear_state_norm",
        "Iso-state head_dim x n_heads trade-offs alongside linear value expansion and QK/output normalization controls.",
        dict(mixer="gdn", pe="nope"),
        {
            "GDN (4h x 8d)": dict(n_heads=4, n_kv_heads=2, head_dim=8),
            "GDN (2h x 16d)": dict(n_heads=2, n_kv_heads=2, head_dim=16),
            "GDN (8h x 4d)": dict(n_heads=8, n_kv_heads=2, head_dim=4),
            "KDA (4h x 8d)": dict(mixer="kda", n_heads=4, n_kv_heads=2, head_dim=8),
            "KDA (2h x 16d)": dict(mixer="kda", n_heads=2, n_kv_heads=2, head_dim=16),
            "GDN + Expand-V (2x)": dict(n_heads=4, n_kv_heads=2, head_dim=8, linear_expand_v=2.0),
            "GDN + Linear QK-Norm (None)": dict(n_heads=4, n_kv_heads=2, head_dim=8, linear_qk_norm="none"),
            "GDN + Linear QK-Norm (L2)": dict(n_heads=4, n_kv_heads=2, head_dim=8, linear_qk_norm="l2"),
            "GDN + Linear Out-Norm (Head)": dict(n_heads=4, n_kv_heads=2, head_dim=8, linear_out_norm="head_rmsnorm"),
            "GDN + Linear Out-Norm (Group)": dict(n_heads=4, n_kv_heads=2, head_dim=8, linear_out_norm="group_rmsnorm"),
        },
        "Linear recurrent state-size factorization and normalization ablation",
    ),
    "hybrid_ratio_and_placement_ablation": _suite(
        "Hybrid ratio, placement, PE split & SWA window",
        "hybrid_placement",
        "12-layer hybrid shell crossing 5:1, 4:1 (hybrid_global_every=5), and 3:1 ratios, GQA/MLA/DSA global mixers, PE splits, and SSSL/LSSS/LSSL SWA window schedules.",
        dict(n_layers=12, mixer="gdn", pe="nope", hybrid_global_pe="nope"),
        {
            "Pure GDN": dict(layer_mixers=("gdn",) * 12),
            "5:1 (GDN:GQA)": dict(layer_mixers=(("gdn",) * 5 + ("gqa",)) * 2),
            "4:1 (every=5, GQA)": dict(hybrid_global_every=5, hybrid_global_mixer="gqa"),
            "3:1 (GDN:GQA)": dict(layer_mixers=(("gdn",) * 3 + ("gqa",)) * 3),
            "3:1 (GDN:MLA)": dict(layer_mixers=(("gdn",) * 3 + ("mla",)) * 3),
            "3:1 (GDN:DSA)": dict(layer_mixers=(("gdn",) * 3 + ("dsa",)) * 3),
            "4:1 (Local-NoPE / Global-RoPE)": dict(
                hybrid_global_every=5, hybrid_global_mixer="gqa", pe="nope", hybrid_global_pe="rope"
            ),
            "4:1 (Local-RoPE / Global-NoPE)": dict(
                hybrid_global_every=5, hybrid_global_mixer="gqa", pe="rope", hybrid_global_pe="nope"
            ),
            "SWA-GQA (SSSL, w=8)": dict(mixer="gqa", window_pattern="SSSL", window_size=8),
            "SWA-GQA (LSSS, w=8)": dict(mixer="gqa", window_pattern="LSSS", window_size=8),
            "SWA-GQA (LSSL, w=8)": dict(mixer="gqa", window_pattern="LSSL", window_size=8),
            "SWA-GQA (SSSL, w=16)": dict(mixer="gqa", window_pattern="SSSL", window_size=16),
        },
        "Hybrid layer ratio, global mixer selection, PE split, and SWA window placement study",
    ),
    "sparse_indexer_and_budget_ablation": _suite(
        "Sparse indexer design & pruning budgets",
        "sparse_indexer",
        "Compares DSA indexer activation, head count, IndexCache sharing, gradient detachment, DOSA, CAT-Attn, InfLLM-v2, and Twilight top-p budgets.",
        dict(mixer="dsa", sparse_block_size=4, sparse_topk=4),
        {
            "DSA (ReLU, h=4)": dict(mixer="dsa", dsa_indexer_activation="relu", dsa_indexer_heads=4),
            "DSA (Linear Indexer)": dict(mixer="dsa", dsa_indexer_activation="linear", dsa_indexer_heads=4),
            "DSA (h=2)": dict(mixer="dsa", dsa_indexer_heads=2),
            "DSA (IndexCache Share)": dict(mixer="dsa", dsa_share_indexer=True),
            "DSA (Attached Indexer)": dict(mixer="dsa", sparse_detach_indexer=False),
            "DOSA": dict(mixer="dosa"),
            "CAT-Attn": dict(mixer="cat_attn"),
            "InfLLM-v2": dict(mixer="infllm_v2"),
            "Twilight (top_p=0.9)": dict(mixer="twilight", twilight_top_p=0.9),
            "Twilight (top_p=0.5)": dict(mixer="twilight", twilight_top_p=0.5),
        },
        "Sparse block-selection indexer mechanics and budget ablation",
    ),
    "loop_structure_and_optimizer_ablation": _suite(
        "Loop structure, router unbundling & LoopTitan optimizer",
        "loop_structure",
        "Unbundles Prelude/Core/Coda split, input injection, terminal KV sharing, block coarsening, PreNorm Per-Step Router vs LOOM, and LoopTitan-Base x AdamW/Muon under strict triple alignment.",
        dict(
            n_layers=6,
            ffn="moe",
            moe_expert_dim=64,
            loop_mode="prc",
            loop_repeats=2,
            loop_prelude_layers=1,
            loop_coda_layers=1,
        ),
        {
            "PRC (1-4-1, Shared Router)": {},
            "PRC (2-2-2 Split)": dict(loop_prelude_layers=2, loop_coda_layers=2),
            "PRC (No Input Injection)": dict(loop_input_injection=False),
            "PRC (Terminal KV Share)": dict(loop_terminal_kv_share=True),
            "PRC (Block Coarsen=2)": dict(loop_block_coarsen=2),
            "PreNorm Per-Step Router": dict(moe_loop_router_mode="per_step", moe_post_norm=False),
            "LOOM (Per-Step + PostNorm)": dict(moe_loop_router_mode="per_step", moe_post_norm=True),
            "LoopTitan-Base (Muon)": dict(
                preset="looptitan_base", loop_mode="none", loop_repeats=1, optimizer="muon_hybrid"
            ),
            "LoopTitan-Base (AdamW)": dict(
                preset="looptitan_base", loop_mode="none", loop_repeats=1, optimizer="adamw"
            ),
        },
        "Recurrent P-R-C structure, unbundled router normalization, and optimizer pairing study",
        strict_triple_alignment=True,
    ),
    "depth_scaling_and_residual_ablation": _suite(
        "Depth scaling, residual streams & unbundled modifiers",
        "depth_residual",
        "Crosses 4L/8L depth scaling with PreNorm, PeriNorm, Post-LN Revival, DeepNorm, ValueResidual, mHC, iHC, Block-AttnRes, and unbundled single-factor attention modifiers.",
        dict(n_layers=4, qk_norm=False, n_heads=4),
        {
            "PreNorm (4L)": dict(residual="prenorm", n_layers=4),
            "PreNorm (8L)": dict(residual="prenorm", n_layers=8),
            "PeriNorm (4L)": dict(residual="perinorm", n_layers=4),
            "Post-LN Revival (4L)": dict(residual="post_ln_revival", n_layers=4),
            "DeepNorm (4L)": dict(residual="deepnorm", n_layers=4),
            "ValueResidual (4L)": dict(residual="value_residual", n_layers=4),
            "mHC (4L)": dict(residual="mhc", n_layers=4),
            "iHC (4L)": dict(residual="ihc", n_layers=4),
            "Block-AttnRes (4L)": dict(residual="block_attnres", n_layers=4),
            "Block-AttnRes (8L)": dict(residual="block_attnres", n_layers=8),
            "+Smear": dict(use_smear=True),
            "+Backout": dict(use_backout=True),
            "+KeyNormOnly": dict(key_norm_only=True),
            "+VNorm": dict(v_norm=True),
            "+DynamicSink": dict(dynamic_sink=True),
            "+HeadwiseGate+LearnableSink": dict(output_gate="headwise", learnable_sink=True),
            "+x0_lambdas": dict(use_resid_x0_lambdas=True),
        },
        "Depth scaling, residual topology, and unbundled attention modifier study",
    ),
}

ALL_ABLATION_SUITES: dict[str, dict[str, Any]] = {**ABLATION_SUITES, **EXTENDED_ABLATION_SUITES}


def get_ablation_suite(name: str) -> dict[str, Any]:
    """Return the ablation suite specification by name across core and extended suites."""
    if name not in ALL_ABLATION_SUITES:
        raise KeyError(f"Unknown ablation suite {name!r}; choose from {tuple(ALL_ABLATION_SUITES)}")
    return ALL_ABLATION_SUITES[name]


def list_ablation_suites(include_extended: bool = False) -> list[str]:
    """Return registered ablation suite names (optionally including extended suites)."""
    return list(ALL_ABLATION_SUITES if include_extended else ABLATION_SUITES)


def _fast_triple_aligned(
    config: LMConfig,
    anchor_audit: dict[str, Any],
    *,
    optimizer_step_tokens: int,
    step: int,
    min_mult: float,
    max_mult: float = 16.0,
    cost_mode: str = "executed",
    optimizer: str = "muon_hybrid",
    ref_dff_slope: float | None = None,
) -> tuple[LMConfig, dict[str, Any]]:
    import tinyarch_lab.protocol.calibrate as _cal_mod

    if _cal_mod.calibrate_to_anchor is not _ORIG_CALIBRATE_TO_ANCHOR or config.loop_mode == "foil":
        return calibrate_triple_aligned(
            config,
            anchor_audit,
            optimizer_step_tokens=optimizer_step_tokens,
            tolerance=0.015,
            step=step,
            min_mult=min_mult,
            max_mult=max_mult,
            optimizer=optimizer,
            cost_mode=cast("Literal['executed', 'algorithmic']", cost_mode),
        )
    anchor_cost = float(
        anchor_audit["algorithmic_flops_per_token" if cost_mode == "algorithmic" else "flops_per_token"]
    )
    calibrated, cal_info = _fast_calibrate_width(
        config,
        anchor_cost,
        optimizer_step_tokens=optimizer_step_tokens,
        tolerance=0.015,
        optimizer=optimizer,
        cost_mode=cost_mode,
        min_mult=min_mult,
        max_mult=max_mult,
        step=step,
        ref_dff_slope=ref_dff_slope,
    )
    cand_audit = cal_info["audit"]
    anchor_active = max(1, int(anchor_audit.get("params_active", anchor_audit.get("params_total", 1))))
    cand_active = int(cand_audit.get("params_active", cand_audit.get("params_total", 0)))
    anchor_cache = int(anchor_audit.get("kv_or_state_bytes_per_token", 0)) * int(
        anchor_audit.get("seq_len", config.seq_len)
    ) + int(anchor_audit.get("fixed_state_bytes", 0))
    cand_cache = int(cand_audit.get("kv_or_state_bytes_per_token", 0)) * int(
        cand_audit.get("seq_len", calibrated.seq_len)
    ) + int(cand_audit.get("fixed_state_bytes", 0))
    param_ratio = cand_active / anchor_active
    cache_ratio = cand_cache / max(1, anchor_cache)
    alignment = {
        "flops_rel_err": cal_info["rel_error"],
        "active_param_ratio": param_ratio,
        "cache_bytes_ratio": cache_ratio,
        "triple_aligned": cal_info["matched"] and abs(param_ratio - 1.0) <= 0.15 and cache_ratio <= 1.25,
        "cost_basis": cal_info["cost_basis"],
        "params_dense_equiv": cand_audit.get("params_dense_equiv"),
        "effective_depth": cand_audit.get("effective_depth"),
        "dense_equiv_param_ratio": (
            cand_audit["params_dense_equiv"] / max(1, anchor_audit["params_dense_equiv"])
            if cand_audit.get("params_dense_equiv") is not None and anchor_audit.get("params_dense_equiv") is not None
            else None
        ),
    }
    return calibrated, {**cal_info, "triple_alignment": alignment}


def _calibrate_ablation_arm(
    config: LMConfig,
    anchor_audit: dict[str, Any],
    anchor_cost: float,
    step_tokens: int,
    cost_mode: str,
    optimizer_suite: bool,
    arm_optimizer: str,
    ref_dff_slope: float | None = None,
) -> tuple[LMConfig, dict[str, Any]]:
    from .runner import _width_shell

    if optimizer_suite:
        calibrated, calibration = _calibrate_micro_config(
            config,
            anchor_cost,
            optimizer_step_tokens=step_tokens,
            tolerance=0.015,
            optimizer=arm_optimizer,
            cost_mode=cost_mode,
            ref_dff_slope=ref_dff_slope,
        )
        cal_aud = audit_model_cost(calibrated, optimizer_step_tokens=4096)
        calibration["systems_estimate_step_tokens"] = 4096
        opt_cost_key = OPTIMIZER_COST_KEYS.get(arm_optimizer, arm_optimizer)
        adamw_fpt = float(
            cal_aud["flops_per_token_by_optimizer"].get(OPTIMIZER_COST_KEYS["adamw"], cal_aud["flops_per_token"])
        )
        opt_fpt = float(cal_aud["flops_per_token_by_optimizer"].get(opt_cost_key, cal_aud["flops_per_token"]))
        calibration["optimizer_step_flops_overhead_pct"] = ((opt_fpt - adamw_fpt) / max(adamw_fpt, 1e-12)) * 100.0
        actual_aud = calibration["audit"]
        actual_adamw_fpt = float(
            actual_aud["flops_per_token_by_optimizer"].get(OPTIMIZER_COST_KEYS["adamw"], actual_aud["flops_per_token"])
        )
        actual_opt_fpt = float(
            actual_aud["flops_per_token_by_optimizer"].get(opt_cost_key, actual_aud["flops_per_token"])
        )
        calibration["actual_step_opt_overhead_pct"] = (
            (actual_opt_fpt - actual_adamw_fpt) / max(actual_adamw_fpt, 1e-12)
        ) * 100.0
        calibration["triple_alignment"] = _triple_alignment(
            calibration["audit"],
            anchor_audit,
            calibration["matched"],
        )
        return calibrated, calibration

    is_moe_like = cost_mode == "algorithmic" or config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil"
    # Prevent micro d_ff collapse (e.g. Dynamic-Conv / GSA2) by trying >= 0.5*d_model first.
    # Use step=4 first on dense/linear arms for faster convergence and 4-aligned FFN widths.
    min_mult_hi = 0.25 if is_moe_like else 0.5
    primary_step = 1 if is_moe_like else 4
    base_slope = None if is_moe_like else ref_dff_slope
    calibrated, calibration = _fast_triple_aligned(
        config,
        anchor_audit,
        optimizer_step_tokens=step_tokens,
        step=primary_step,
        min_mult=min_mult_hi,
        max_mult=16.0,
        cost_mode=cost_mode,
        optimizer=arm_optimizer,
        ref_dff_slope=base_slope,
    )
    if not calibration["matched"] and not is_moe_like and config.d_model - 2 * config.n_heads >= 16:
        new_w = config.d_model - 2 * config.n_heads
        narrow = _width_shell(config, new_w)
        n_slope = base_slope * (new_w / config.d_model) if base_slope else None
        ncfg, ncal = _fast_triple_aligned(
            narrow,
            anchor_audit,
            optimizer_step_tokens=step_tokens,
            step=primary_step,
            min_mult=0.5,
            max_mult=16.0,
            cost_mode=cost_mode,
            optimizer=arm_optimizer,
            ref_dff_slope=n_slope,
        )
        if ncal["matched"] and ncfg.d_ff >= max(12, ncfg.d_model // 2):
            return ncfg, ncal
    if not calibration["matched"] and primary_step != 1:
        step1_cfg, step1_cal = _fast_triple_aligned(
            config,
            anchor_audit,
            optimizer_step_tokens=step_tokens,
            step=1,
            min_mult=min_mult_hi,
            max_mult=16.0,
            cost_mode=cost_mode,
            optimizer=arm_optimizer,
            ref_dff_slope=base_slope,
        )
        if step1_cal["matched"] or step1_cal["rel_error"] < calibration["rel_error"]:
            calibrated, calibration = step1_cfg, step1_cal
        if not calibration["matched"] and config.d_model - 2 * config.n_heads >= 16:
            new_w = config.d_model - 2 * config.n_heads
            narrow = _width_shell(config, new_w)
            n_slope = base_slope * (new_w / config.d_model) if base_slope else None
            ncfg, ncal = _fast_triple_aligned(
                narrow,
                anchor_audit,
                optimizer_step_tokens=step_tokens,
                step=1,
                min_mult=0.5,
                max_mult=16.0,
                cost_mode=cost_mode,
                optimizer=arm_optimizer,
                ref_dff_slope=n_slope,
            )
            if ncal["matched"] and ncfg.d_ff >= max(12, ncfg.d_model // 2):
                return ncfg, ncal
    if not calibration["matched"]:
        fb_cfg, fb_cal = _fast_triple_aligned(
            config,
            anchor_audit,
            optimizer_step_tokens=step_tokens,
            step=1,
            min_mult=0.03125,
            max_mult=16.0,
            cost_mode=cost_mode,
            optimizer=arm_optimizer,
            ref_dff_slope=base_slope,
        )
        if fb_cal["matched"] or fb_cal["rel_error"] < calibration["rel_error"]:
            return fb_cfg, fb_cal
    return calibrated, calibration


_ARM_SLOW_KEYWORDS = (
    "Mamba-3",
    "RWKV-7",
    "DeltaProduct",
    "TTT-MLP",
    "LaCT",
    "GSA2",
    "Ouro",
    "MoR",
    "YOCO-U",
    "FOIL",
    "Canon ABCD",
    "grug_moe_mhc",
    "grug_moe",
)


def _ablation_task_priority(suite_name: str, arm_name: str) -> tuple[int, str, str]:
    for idx, tok in enumerate(_ARM_SLOW_KEYWORDS):
        if tok in arm_name:
            return (idx, suite_name, arm_name)
    if suite_name == "optimizer_comparison":
        return (20, suite_name, arm_name)
    if "moe" in suite_name:
        return (30, suite_name, arm_name)
    if suite_name in ("linear_families_isoflop", "loop_depth_triple_aligned"):
        return (40, suite_name, arm_name)
    return (80, suite_name, arm_name)


def _ablation_calibrate_worker(args: tuple[Any, ...]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    suite_name, arm_name, cfg_dict, anchor_audit, anchor_cost, step_tokens, cost_mode, optimizer_suite, arm_opt = args[
        :9
    ]
    ref_slope = args[9] if len(args) > 9 else None
    with _cpu_run(42):
        cfg = LMConfig(**cfg_dict)
        calibrated, calibration = _calibrate_ablation_arm(
            cfg,
            anchor_audit,
            anchor_cost,
            step_tokens,
            cost_mode,
            optimizer_suite,
            arm_opt,
            ref_dff_slope=ref_slope,
        )
        return suite_name, arm_name, calibrated.to_dict(), calibration


def _ablation_arm_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        suite_name,
        arm_name,
        config_dict,
        data_by_seed,
        optimizer,
        steps,
        batch_size,
        seeds_slice,
        primary_seed,
        fast,
        optimizer_suite,
        anchor_cost,
        mds6_trials,
        *extra,
    ) = args
    arm_lr_schedule = extra[0] if len(extra) > 0 else "wsd"
    horizon_rule = extra[1] if len(extra) > 1 else "wd_only"
    horizon_mult = int(extra[2]) if len(extra) > 2 else 1
    hpo_seed_arg = int(extra[3]) if len(extra) > 3 and extra[3] is not None else None
    per_arm_hpo = bool(extra[4]) if len(extra) > 4 else False
    repeat_epochs = int(extra[5]) if len(extra) > 5 else 1
    train_lr_schedule = arm_lr_schedule
    if train_lr_schedule not in (
        "constant",
        "cosine",
        "wsd",
        "wsd_linear",
        "air",
        "variational_wn",
        "reciprocal_wd",
        "adam_elr",
        "scheduleless",
    ):
        raise ValueError(f"Unsupported ablation lr_schedule {arm_lr_schedule!r}")
    with _cpu_run(seeds_slice[0]):
        cfg = LMConfig(**config_dict)
        tuned_lr = 4e-3
        tuned_wd = 0.01
        hpo_summary: dict[str, Any] | None = None

        run_hpo = per_arm_hpo or (optimizer_suite and not fast and steps >= 12)
        if run_hpo:
            step_flops = float(anchor_cost) * batch_size * cfg.seq_len
            lr_grid: tuple[float, ...]
            if optimizer_suite and not fast and steps >= 12:
                lr_grid = (1.5e-3, 4.0e-3, 1.0e-2, 2.5e-2, 5.0e-2, 1.0e-1, 2.0e-1)
                rungs = sorted({max(4, steps // 4), max(8, steps // 2), steps})
            elif fast or steps < 12:
                lr_grid = (2.0e-3, 4.0e-3)
                rungs = [steps]
            else:
                lr_grid = (1.5e-3, 4.0e-3, 1.0e-2)
                rungs = sorted({max(2, steps // 2), steps})
            hpo_seed = hpo_seed_arg if hpo_seed_arg is not None else _select_disjoint_hpo_seed(seeds_slice)
            if hpo_seed not in data_by_seed:
                data_by_seed = dict(data_by_seed)
                hpo_ds = make_multitask_dataset(
                    vocab_size=cfg.vocab_size,
                    seq_len=cfg.seq_len,
                    n_train=max(96, steps * batch_size),
                    n_val=24,
                    seed=hpo_seed,
                )
                hpo_ds["metadata"]["probe_loss_weight"] = 1.0
                hpo_ds["metadata"]["eval_mode"] = "unweighted_bpb_probe"
                hpo_ds["metadata"]["data_policy"] = "single_epoch_non_repeating_stream"
                data_by_seed[hpo_seed] = hpo_ds

            def _trial(lr_val: float, wd_val: float, trial_steps: int, trial_seed: int) -> dict[str, Any]:
                trial_min_lr = (
                    lr_val
                    if train_lr_schedule == "constant"
                    else (0.0 if train_lr_schedule in ("wsd_linear", "scheduleless") else lr_val * 0.1)
                )
                trial_collect = tuple(sorted({1, max(1, trial_steps // 2), trial_steps}))
                return _train(
                    cfg,
                    data_by_seed[trial_seed],
                    optimizer,
                    trial_steps,
                    batch_size,
                    trial_seed,
                    lr_schedule=train_lr_schedule,
                    lr=lr_val,
                    min_lr=trial_min_lr,
                    weight_decay=wd_val,
                    collect_steps=trial_collect,
                    probe_loss_weight=1.0,
                )

            hpo = select_anchored_lr(
                _trial,
                lr_grid=lr_grid,
                wd_grid=(0.01,),
                total_steps=steps,
                rungs=rungs,
                eta=2,
                seed=hpo_seed,
                step_flops=step_flops,
            )
            tuned_lr = hpo["best_lr"]
            tuned_wd = hpo["best_weight_decay"]
            hpo_summary = {
                "hpo_schedule": hpo["hpo_schedule"],
                "hpo_seed": hpo_seed,
                "trials_evaluated": hpo["trials_evaluated"],
                "total_hpo_steps": hpo["total_hpo_steps"],
                "total_hpo_flops": hpo["total_hpo_flops"],
                "wsd_sh_matched": hpo["wsd_sh_matched"],
            }

        eff_steps = steps if (fast or horizon_mult <= 1) else steps * horizon_mult
        eff_batch = batch_size
        scaled_beta2: float | None = None
        if horizon_rule != "wd_only" or eff_steps != steps or eff_batch != batch_size:
            from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon

            sched_opt = (
                optimizer if optimizer in {"adamw", "muon", "muon_hybrid", "muonh", "pion", "sgd"} else "muon_hybrid"
            )
            scaled = scale_lr_wd_for_batch_and_horizon(
                tuned_lr,
                tuned_wd,
                batch_size * cfg.seq_len,
                eff_batch * cfg.seq_len,
                base_steps=steps,
                target_steps=eff_steps,
                optimizer=sched_opt,
                horizon_rule=horizon_rule,
            )
            tuned_lr = scaled["lr"]
            tuned_wd = scaled["weight_decay"]
            scaled_beta2 = scaled.get("beta2")

        betas = (0.9, float(scaled_beta2)) if scaled_beta2 is not None else (0.9, 0.95)
        min_lr = (
            tuned_lr
            if train_lr_schedule == "constant"
            else (0.0 if train_lr_schedule in ("wsd_linear", "scheduleless") else tuned_lr * 0.1)
        )
        multi_collect = (
            sorted({1, max(1, eff_steps // 3), max(1, (2 * eff_steps) // 3), eff_steps})
            if eff_steps >= 10
            else (eff_steps,)
        )
        seed_runs: list[dict[str, Any]] = []
        for s_val in seeds_slice:
            is_primary = s_val == primary_seed
            extrap_val_split = None
            if suite_name == "pe_longctx_ablation" and not fast:
                ext_ds = make_multitask_dataset(
                    vocab_size=cfg.vocab_size, seq_len=cfg.seq_len * 2, n_train=4, n_val=24, seed=s_val + 707
                )
                extrap_val_split = ext_ds["val"]
            arm_data = data_by_seed[s_val]
            if repeat_epochs > 1:
                import torch

                train_split = arm_data["train"]
                n_total = len(train_split["input_ids"])
                unique_n = max(1, n_total // repeat_epochs)
                reps = (n_total + unique_n - 1) // unique_n
                arm_data = {
                    **arm_data,
                    "train": {
                        k: (
                            v[:unique_n].repeat(reps, *([1] * (v.ndim - 1)))[:n_total]
                            if isinstance(v, torch.Tensor)
                            else v
                        )
                        for k, v in train_split.items()
                    },
                }
            run = _train(
                cfg,
                arm_data,
                optimizer,
                eff_steps,
                eff_batch,
                s_val,
                state_tracking=not fast,
                preflight_tolerance=0.015,
                lr_schedule=train_lr_schedule,
                lr=tuned_lr,
                min_lr=min_lr,
                weight_decay=tuned_wd,
                betas=betas,
                collect_steps=multi_collect,
                probe_loss_weight=1.0,
                collect_mds6=is_primary,
                mds6_trials=mds6_trials,
                mds6_bootstrap=200,
                extrap_val=extrap_val_split,
            )
            seed_runs.append(run)
        return {
            "suite": suite_name,
            "arm": arm_name,
            "seed_runs": seed_runs,
            "eff_steps": eff_steps,
            "eff_batch": eff_batch,
            "horizon_mult": horizon_mult,
            "repeat_epochs": repeat_epochs,
            "tuned_lr": tuned_lr,
            "tuned_wd": tuned_wd,
            "lr_schedule": arm_lr_schedule,
            "horizon_rule": horizon_rule,
            "hpo_summary": hpo_summary,
        }


def _pool_map(fn, items: list[Any], workers: int, pool: ProcessPoolExecutor | None = None) -> list[Any]:
    if pool is not None and len(items) > 1:
        return list(pool.map(fn, items))
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    ctx = multiprocessing.get_context("spawn")
    with (
        _single_thread_pool_env(),
        ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=ctx) as local_pool,
    ):
        return list(local_pool.map(fn, items))


_PENDING_WORKER5_FIELDS = frozenset({"linear_expand_v", "linear_qk_norm", "linear_out_norm"})


def _prepare_suite_plan(
    suite_name: str,
    *,
    fast: bool,
    steps: int | None,
    batch_size: int,
    seq_len: int,
    width: int,
    seed: int,
    crn_seeds: Any,
    strict_triple_alignment: bool | None = None,
    per_arm_hpo: bool = False,
) -> dict[str, Any]:
    if suite_name not in ALL_ABLATION_SUITES:
        raise KeyError(f"Unknown ablation suite {suite_name!r}; choose from {tuple(ALL_ABLATION_SUITES)}")
    if width < 16 or width % 4:
        raise ValueError("width must be >=16 and divisible by four")
    if fast:
        batch_size, seq_len = 2, 32
    steps = (3 if fast else 36) if steps is None else steps
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    vocab_size = 32
    seeds_used = (
        list(crn_seeds) if crn_seeds is not None else ([seed] if (fast or steps < 10) else list(CRN_DEFAULT_SEEDS))
    )
    if not seeds_used:
        seeds_used = [seed]
    mds6_trials = 4 if fast else 5

    spec = ALL_ABLATION_SUITES[suite_name]
    raw_base_kwargs = dict(spec["base"])
    pending_fields_by_arm: dict[str, list[str]] = {}
    base_kwargs = {
        k: v for k, v in raw_base_kwargs.items() if not (k in _PENDING_WORKER5_FIELDS and k not in _LM_CONFIG_FIELDS)
    }
    if suite_name in (
        "sparse_and_kv_families",
        "sparse_indexer_and_budget_ablation",
        "hybrid_ratio_and_placement_ablation",
    ):
        base_kwargs.setdefault("sparse_block_size", max(4, min(8, seq_len // 8)))
        base_kwargs.setdefault("sparse_topk", max(4, min(16, seq_len // 4)))
        base_kwargs.setdefault("window_size", max(4, min(16, seq_len // 4)))
    base = _config("dense_gqa", seq_len, width, vocab_size=vocab_size).with_updates(**base_kwargs)
    configs: dict[str, LMConfig] = {}
    for name, options in spec["arms"].items():
        preset_name = options.get("preset")
        arm_base = (
            _config(preset_name, seq_len, width, vocab_size=vocab_size).with_updates(**base_kwargs)
            if preset_name
            else base
        )
        updates: dict[str, Any] = {}
        pending_for_arm: list[str] = []
        for k, v in options.items():
            if k in _NON_CONFIG_ARM_KEYS:
                continue
            if k in _PENDING_WORKER5_FIELDS and k not in _LM_CONFIG_FIELDS:
                pending_for_arm.append(k)
                continue
            updates[k] = v
        if pending_for_arm:
            pending_fields_by_arm[name] = pending_for_arm
        if suite_name == "pe_longctx_ablation" and updates.get("pe") == "drope":
            updates["drope_drop_step"] = max(1, steps // 2)
        if "window_size" in updates:
            updates["window_size"] = max(2, min(int(updates["window_size"]), seq_len))
        if "sparse_topk" in updates:
            updates["sparse_topk"] = max(2, min(int(updates["sparse_topk"]), seq_len))
        configs[name] = arm_base.with_updates(**updates)

    step_tokens = batch_size * seq_len
    optimizer_suite = (
        suite_name in ("optimizer_comparison", "optimizer_pion_horizon_ablation") or spec.get("axis") == "optimizer"
    )
    algorithmic = any(c.ffn in ("moe", "latent_moe") or c.loop_mode == "foil" for c in configs.values())
    cost_mode = "algorithmic" if algorithmic else "executed"
    cost_key = "algorithmic_flops_per_token" if algorithmic else "flops_per_token"
    anchor_cfg = configs[spec["anchor_arm"]]
    anchor_audit = audit_model_cost(anchor_cfg, optimizer_step_tokens=step_tokens)
    if anchor_audit.get("unknown_ops"):
        raise ValueError(f"Cost trace has unknown operations: {sorted(anchor_audit['unknown_ops'])}")
    if not math.isfinite(anchor_audit["flops_per_token"]) or anchor_audit["flops_per_token"] <= 0:
        raise ValueError("invalid audited anchor cost")

    anchor_optimizer = spec["arms"][spec["anchor_arm"]].get("optimizer", "muon_hybrid")
    anchor_cost = (
        anchor_audit["flops_per_token_by_optimizer"][OPTIMIZER_COST_KEYS[anchor_optimizer]]
        if optimizer_suite
        else anchor_audit[cost_key]
    )
    ref_dff_slope: float | None = None
    if not optimizer_suite and not algorithmic and anchor_cfg.ffn == "swiglu":
        anchor_p1 = audit_model_cost(
            anchor_cfg.with_updates(d_ff=anchor_cfg.d_ff + 1), optimizer_step_tokens=step_tokens
        )
        ref_dff_slope = float(anchor_p1["flops_per_token"] - anchor_cost)
    if optimizer_suite:
        anchor_audit = dict(anchor_audit)
        anchor_key = OPTIMIZER_COST_KEYS[anchor_optimizer]
        anchor_audit["optimizer"] = anchor_optimizer
        anchor_audit["optimizer_flops"] = anchor_audit["optimizer_flops_by_name"][anchor_key]
        anchor_audit["theory_flops"] = (
            anchor_audit["forward_flops"] + anchor_audit["backward_flops"] + anchor_audit["optimizer_flops"]
        )
        anchor_audit["flops_per_token"] = anchor_cost
        anchor_audit["executed_reference_flops_per_token"] = anchor_cost
        anchor_audit["algorithmic_flops_per_token"] = anchor_audit["algorithmic_flops_per_token_by_optimizer"][
            anchor_key
        ]

    cal_map: dict[str, tuple[LMConfig, dict[str, Any]]] = {}
    cal_tasks: list[tuple[Any, ...]] = []
    for name, config in configs.items():
        if name == spec["anchor_arm"]:
            calibration = dict(
                matched=True,
                rel_error=0.0,
                tolerance=0.015,
                anchor_flops_per_token=anchor_cost,
                adjusted_field="moe_expert_dim" if config.ffn in ("moe", "latent_moe") else "d_ff",
                evaluations=0,
                audit=anchor_audit,
                reasons=[],
                triple_alignment=dict(
                    flops_rel_err=0.0,
                    active_param_ratio=1.0,
                    cache_bytes_ratio=1.0,
                    triple_aligned=True,
                ),
            )
            field = calibration["adjusted_field"]
            calibration["original_width"] = calibration["calibrated_width"] = getattr(config, field)
            cal_map[name] = (config, calibration)
        else:
            arm_opt = spec["arms"][name].get("optimizer", "muon_hybrid")
            cal_tasks.append(
                (
                    suite_name,
                    name,
                    config.to_dict(),
                    anchor_audit,
                    anchor_cost,
                    step_tokens,
                    cost_mode,
                    optimizer_suite,
                    arm_opt,
                    ref_dff_slope,
                )
            )

    eff_strict_triple = bool(
        spec.get("strict_triple_alignment", False) if strict_triple_alignment is None else strict_triple_alignment
    )
    eff_per_arm_hpo = bool(per_arm_hpo or spec.get("per_arm_hpo", False))
    hpo_seed = _select_disjoint_hpo_seed(seeds_used)
    return {
        "suite_name": suite_name,
        "spec": spec,
        "configs": configs,
        "fast": fast,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "width": width,
        "vocab_size": vocab_size,
        "seeds_used": seeds_used,
        "hpo_seed": hpo_seed,
        "mds6_trials": mds6_trials,
        "algorithmic": algorithmic,
        "cost_mode": cost_mode,
        "cost_key": cost_key,
        "anchor_audit": anchor_audit,
        "optimizer_suite": optimizer_suite,
        "strict_triple_alignment": eff_strict_triple,
        "per_arm_hpo": eff_per_arm_hpo,
        "pending_fields_by_arm": pending_fields_by_arm,
        "cal_map": cal_map,
        "cal_tasks": cal_tasks,
    }


def _prepare_suite_datasets(plan: dict[str, Any]) -> dict[int, dict[str, Any]]:
    steps = plan["steps"]
    batch_size = plan["batch_size"]
    seq_len = plan["seq_len"]
    vocab_size = plan["vocab_size"]
    seeds_used = plan["seeds_used"]
    max_horizon_mult = max(
        (int(opts.get("horizon_mult", 1)) for opts in plan["spec"]["arms"].values()),
        default=1,
    )
    eff_max_steps = steps if plan["fast"] else steps * max_horizon_mult
    n_train = max(96, eff_max_steps * batch_size)
    data_by_seed: dict[int, dict[str, Any]] = {}
    hpo_seed = plan.get("hpo_seed") or _select_disjoint_hpo_seed(seeds_used)
    need_hpo = bool(plan.get("optimizer_suite") or plan.get("per_arm_hpo"))
    all_seeds = list(dict.fromkeys([*seeds_used, *([hpo_seed] if need_hpo else [])]))
    for s_val in all_seeds:
        ds = make_multitask_dataset(vocab_size=vocab_size, seq_len=seq_len, n_train=n_train, n_val=24, seed=s_val)
        ds["metadata"]["probe_loss_weight"] = 1.0
        ds["metadata"]["eval_mode"] = "unweighted_bpb_probe"
        ds["metadata"]["data_policy"] = "single_epoch_non_repeating_stream"
        data_by_seed[s_val] = ds
    return data_by_seed


def _arm_train_tasks(
    plan: dict[str, Any],
    arm_name: str,
    calibrated: LMConfig,
    calibration: dict[str, Any],
    data_by_seed: dict[int, dict[str, Any]],
) -> list[tuple[Any, ...]]:
    suite_name = plan["suite_name"]
    spec = plan["spec"]
    seeds_used = plan["seeds_used"]
    primary_seed = seeds_used[0]
    arm_opts = spec["arms"][arm_name]
    optimizer = arm_opts.get("optimizer", "muon_hybrid")
    arm_lr_schedule = arm_opts.get("lr_schedule", "wsd")
    horizon_rule = arm_opts.get("horizon_rule", "wd_only")
    horizon_mult = int(arm_opts.get("horizon_mult", 1))
    repeat_epochs = int(arm_opts.get("repeat_epochs", 1))
    per_arm_hpo = bool(plan.get("per_arm_hpo", False))
    cost_key = plan["cost_key"]
    anchor_cost = calibration["audit"][cost_key]
    hpo_seed = plan.get("hpo_seed") or _select_disjoint_hpo_seed(seeds_used)
    cfg_dict = calibrated.to_dict()
    if plan["optimizer_suite"] or per_arm_hpo or len(seeds_used) <= 1:
        return [
            (
                suite_name,
                arm_name,
                cfg_dict,
                data_by_seed,
                optimizer,
                plan["steps"],
                plan["batch_size"],
                list(seeds_used),
                primary_seed,
                plan["fast"],
                plan["optimizer_suite"],
                anchor_cost,
                plan["mds6_trials"],
                arm_lr_schedule,
                horizon_rule,
                horizon_mult,
                hpo_seed,
                per_arm_hpo,
                repeat_epochs,
            )
        ]
    return [
        (
            suite_name,
            arm_name,
            cfg_dict,
            {s_val: data_by_seed[s_val]},
            optimizer,
            plan["steps"],
            plan["batch_size"],
            [s_val],
            primary_seed,
            plan["fast"],
            plan["optimizer_suite"],
            anchor_cost,
            plan["mds6_trials"],
            arm_lr_schedule,
            horizon_rule,
            horizon_mult,
            hpo_seed,
            per_arm_hpo,
            repeat_epochs,
        )
        for s_val in seeds_used
    ]


def _build_train_tasks_for_plan(
    plan: dict[str, Any],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], dict[int, dict[str, Any]]]:
    configs = plan["configs"]
    cal_map = plan["cal_map"]
    algorithmic = plan["algorithmic"]
    data_by_seed = _prepare_suite_datasets(plan)

    candidates = []
    train_tasks: list[tuple[Any, ...]] = []
    for name, config in configs.items():
        calibrated, calibration = cal_map[name]
        calibration["cost_basis"] = "algorithmic_top_k" if algorithmic else "executed_reference"
        candidates.append((name, config, calibrated, calibration))
        train_tasks.extend(_arm_train_tasks(plan, name, calibrated, calibration, data_by_seed))

    return candidates, train_tasks, data_by_seed


def _assemble_suite_result(
    plan: dict[str, Any],
    candidates: list[tuple[Any, ...]],
    data_by_seed: dict[int, dict[str, Any]],
    by_arm: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    suite_name = plan["suite_name"]
    spec = plan["spec"]
    seeds_used = plan["seeds_used"]
    vocab_size = plan["vocab_size"]
    seq_len = plan["seq_len"]
    steps = plan["steps"]
    batch_size = plan["batch_size"]
    width = plan["width"]
    algorithmic = plan["algorithmic"]
    cost_key = plan["cost_key"]
    anchor_audit = plan["anchor_audit"]

    seed_order = {int(s): idx for idx, s in enumerate(seeds_used)}
    anchor_payload = by_arm[spec["anchor_arm"]]
    anchor_runs = sorted(anchor_payload["seed_runs"], key=lambda r: seed_order.get(int(r.get("seed", 0)), 0))
    anchor_hpo = anchor_payload["hpo_summary"]
    anchor_tokens = int(anchor_runs[0]["tokens_seen"])
    if anchor_tokens <= 0:
        raise ValueError("The anchor must record a positive training token count")
    anchor_cost = float(anchor_audit[cost_key])
    anchor_cfg = plan["configs"][spec["anchor_arm"]]
    strict_triple = bool(plan.get("strict_triple_alignment", False))
    require_hpo = bool(plan.get("per_arm_hpo", False))
    max_rel_params_err = 0.15 if strict_triple else None
    anchor_base_samples: list[float] = []
    for ar in anchor_runs:
        if ar.get("val_bpb_samples"):
            anchor_base_samples.extend(float(x) for x in ar["val_bpb_samples"])
        else:
            anchor_base_samples.append(float(ar["val_bpb"]))

    rows_by_arm: dict[str, dict[str, Any]] = {}
    anchor_protocol_valid = True
    anchor_above_noise_floor = True
    eval_order = sorted(range(len(candidates)), key=lambda i: 0 if candidates[i][0] == spec["anchor_arm"] else 1)
    for idx in eval_order:
        name, original, config, calibration = candidates[idx]
        arm_payload = by_arm[name]
        seed_runs = sorted(arm_payload["seed_runs"], key=lambda r: seed_order.get(int(r.get("seed", 0)), 0))

        def _lookup_seed(s: int, _runs: list[dict[str, Any]] = seed_runs) -> dict[str, Any]:
            return next(r for r in _runs if r["seed"] == s)

        crn = run_multiseed_crn(
            _lookup_seed,
            seeds=seeds_used,
            baseline_runs=anchor_runs,
            metric_key="val_bpb",
            random_chance_floor=math.log2(vocab_size),
            lower_is_better=True,
            n_resamples=250,
        )
        rep = dict(crn["representative_run"])
        rep.pop("val_bpb_samples", None)
        rep["val_bpb"] = crn["mean"]
        primary_run = next((r for r in seed_runs if "mds6" in r), seed_runs[0])
        if "mds6" not in rep and "mds6" in primary_run:
            rep["mds6"] = primary_run["mds6"]
            rep["mds6_seed"] = primary_run["seed"]
        if len(rep.get("learning_curve", [])) < len(primary_run.get("learning_curve", [])):
            rep["learning_curve"] = primary_run["learning_curve"]
        for m_key in (
            "val_loss",
            "mqar_acc",
            "induction_acc",
            "copy_induction",
            "state_tracking",
            "state_track_acc",
            "extrap_val_bpb",
            "extrap_mqar_acc",
        ):
            vals = [float(r[m_key]) for r in seed_runs if m_key in r]
            if vals:
                rep[m_key] = sum(vals) / len(vals)

        audit = calibration["audit"]
        error = calibration["rel_error"]
        arm_tokens = int(rep["tokens_seen"])
        rel_tokens_err = abs(arm_tokens / anchor_tokens - 1.0)
        cumulative_error = abs((float(audit[cost_key]) * arm_tokens) / (anchor_cost * anchor_tokens) - 1.0)
        rel_params_err = abs(audit["params_active"] / anchor_audit["params_active"] - 1.0)
        hpo_sum = arm_payload["hpo_summary"]
        is_anchor_arm = name == spec["anchor_arm"]
        seed_health = aggregate_seed_health(seed_runs)
        declared_axes = {k for k in spec["arms"][name] if k not in _NON_CONFIG_ARM_KEYS}
        if calibration.get("adjusted_field"):
            declared_axes.add(str(calibration["adjusted_field"]))
        confounder_report = detect_config_confounders(
            anchor_cfg,
            config,
            declared_axes=declared_axes,
        )
        tpp = float(arm_tokens) / max(1, audit["params_active"])
        total_tpp = float(arm_tokens) / max(1, audit["params_total"])
        fair_eval = evaluate_run_fairness(
            None,
            rel_flops_err=error,
            cumulative_flops_err=cumulative_error,
            rel_tokens_err=rel_tokens_err,
            rel_params_err=rel_params_err,
            cache_bytes_ratio=calibration["triple_alignment"]["cache_bytes_ratio"],
            anchor_protocol_valid=True if is_anchor_arm else anchor_protocol_valid,
            anchor_above_noise_floor=True if is_anchor_arm else anchor_above_noise_floor,
            losses=seed_health["losses"] or [rep["val_loss"]],
            final_loss=rep["val_loss"],
            max_grad_norm=seed_health["max_grad_norm"],
            grad_norm_threshold=100.0,
            health_report=rep["health"],
            health_curve=seed_health["health_entries"],
            candidate_scores=crn["sample_scores"],
            baseline_scores=anchor_base_samples if len(anchor_base_samples) == len(crn["sample_scores"]) else None,
            paired_bootstrap=crn["paired_bootstrap"],
            random_chance_floor=math.log2(vocab_size),
            cluster_ids=crn["cluster_ids"],
            lower_is_better=True,
            lr_tuned=bool(hpo_sum is not None),
            anchor_lr_tuned=bool(anchor_hpo is not None),
            candidate_hpo_trials=hpo_sum["trials_evaluated"] if hpo_sum else 1,
            anchor_hpo_trials=anchor_hpo["trials_evaluated"] if anchor_hpo else 1,
            candidate_hpo_flops=hpo_sum["total_hpo_flops"] if hpo_sum else None,
            anchor_hpo_flops=anchor_hpo["total_hpo_flops"] if anchor_hpo else None,
            wsd_sh_matched=(bool(hpo_sum.get("wsd_sh_matched", True)) if hpo_sum is not None else None),
            hpo_budget_matched=True,
            hpo_schedule=hpo_sum["hpo_schedule"] if hpo_sum else "shared_fixed_lr",
            eval_mode="unweighted_bpb_probe",
            probe_loss_weight_eval=1.0,
            is_anchor=is_anchor_arm,
            max_rel_flops_err=0.015,
            max_rel_params_err=max_rel_params_err,
            strict_triple_alignment=strict_triple,
            require_per_arm_hpo=require_hpo,
            confounder_report=confounder_report,
            seed=seeds_used[0],
        )
        if is_anchor_arm:
            anchor_protocol_valid = bool(fair_eval["fairness"]["protocol_valid"])
            anchor_above_noise_floor = (
                bool(fair_eval["fairness"]["above_noise_floor"]) if len(seeds_used) >= 2 else True
            )

        cost_ok = bool(calibration["matched"] and error <= 0.015 and cumulative_error <= 0.02)
        admitted = bool(cost_ok and len(seeds_used) >= 2 and fair_eval["fairness"]["admitted"])
        row = {
            **rep,
            "arm": name,
            "factor_settings": spec["arms"][name],
            "uncalibrated_config": original.to_dict(),
            "calibration": calibration,
            "admitted": admitted,
            "compute_eligible": cost_ok,
            "anchor_tokens": anchor_tokens,
            "optimizer_step_tokens": batch_size * seq_len,
            "rel_flops_err": error,
            "cumulative_flops_err": cumulative_error,
            "rel_tokens_err": rel_tokens_err,
            "triple_alignment": calibration["triple_alignment"],
            "flops_per_token": audit[cost_key],
            "algorithmic_flops_per_token": audit["algorithmic_flops_per_token"],
            "executed_reference_flops_per_token": audit["executed_reference_flops_per_token"],
            "cost_basis": "algorithmic_top_k" if algorithmic else "executed_reference",
            "comparison_basis": (
                "horizon_scaling"
                if (
                    arm_payload.get("horizon_mult", 1) != anchor_payload.get("horizon_mult", 1)
                    or arm_payload.get("eff_steps", steps) != anchor_payload.get("eff_steps", steps)
                )
                else "iso_flops"
            ),
            "params_dense_equiv": audit["params_dense_equiv"],
            "effective_depth": audit["effective_depth"],
            "params_total": audit["params_total"],
            "params_active": audit["params_active"],
            "params_active_non_embedding": audit.get("params_active_non_embedding"),
            "params_effective": math.sqrt(audit["params_total"] * audit["params_active"]),
            "tpp": tpp,
            "total_tpp": total_tpp,
            "confounder_report": confounder_report,
            "pending_config_fields": plan.get("pending_fields_by_arm", {}).get(name, []),
            "fixed_state_bytes": audit["fixed_state_bytes"],
            "kv_or_state_bytes_per_token": audit["kv_or_state_bytes_per_token"] + audit["fixed_state_bytes"] / seq_len,
            "comparison_status": _resolve_comparison_status(
                admitted, cost_ok, fair_eval["fairness"], len(seeds_used) >= 2
            ),
            "eval_mode": "unweighted_bpb_probe",
            "crn_seeds": seeds_used,
            "seed_std": crn["metric_seed_stds"] if len(seeds_used) > 1 else 0.0,
            "ci_low": crn["ci_low"],
            "ci_high": crn["ci_high"],
            "ci_95": crn["ci_95"],
            "paired_bootstrap": crn["paired_ci"],
            "delta_ci_95": (
                {
                    "ci_low": crn["paired_ci"]["ci_low"],
                    "ci_high": crn["paired_ci"]["ci_high"],
                    "std_error": crn["paired_ci"]["std_error"],
                }
                if crn["paired_ci"] is not None
                else None
            ),
            "above_noise_floor": crn["above_noise_floor"],
            "noise_floor": crn["noise_floor"],
            "fairness": fair_eval["fairness"],
            "horizon_rule": arm_payload.get("horizon_rule", "wd_only"),
            "lr_schedule_requested": arm_payload.get("lr_schedule", "wsd"),
        }
        if "optimizer_step_flops_overhead_pct" in calibration:
            row["systems_estimate_step_tokens"] = calibration["systems_estimate_step_tokens"]
            row["optimizer_step_flops_overhead_pct"] = calibration["optimizer_step_flops_overhead_pct"]
        if "actual_step_opt_overhead_pct" in calibration:
            row["actual_step_opt_overhead_pct"] = calibration["actual_step_opt_overhead_pct"]
        if hpo_sum is not None:
            row["tuned_lr"] = arm_payload["tuned_lr"]
            row["tuned_wd"] = arm_payload["tuned_wd"]
            row["hpo_summary"] = hpo_sum
        rows_by_arm[name] = row

    results = [rows_by_arm[name] for name, *_ in candidates]
    apply_holm_bonferroni_to_ledgers([row["fairness"] for row in results])
    for row in results:
        cal = row["calibration"]
        cost_ok = bool(cal["matched"] and row["rel_flops_err"] <= 0.015 and row["cumulative_flops_err"] <= 0.02)
        row["admitted"] = bool(cost_ok and len(seeds_used) >= 2 and row["fairness"]["admitted"])
        row["comparison_status"] = _resolve_comparison_status(
            row["admitted"], cost_ok, row["fairness"], len(seeds_used) >= 2
        )

    anchor = next(row for row in results if row["arm"] == spec["anchor_arm"])
    for row in results:
        row["delta_val_bpb"] = row["val_bpb"] - anchor["val_bpb"]
        row["delta_mqar_acc"] = row["mqar_acc"] - anchor["mqar_acc"]

    contrasts = []
    if suite_name == "attnres_2x2x2_factorial":
        for i, left in enumerate(results):
            for right in results[i + 1 :]:
                changed = [
                    key
                    for key in left["factor_settings"]
                    if left["factor_settings"][key] != right["factor_settings"][key]
                ]
                if len(changed) == 1:
                    contrasts.append(
                        dict(
                            factor=changed[0],
                            reference_arm=left["arm"],
                            arm=right["arm"],
                            delta_val_bpb=right["val_bpb"] - left["val_bpb"],
                            delta_mqar_acc=right["mqar_acc"] - left["mqar_acc"],
                            admitted=left["admitted"] and right["admitted"],
                        )
                    )
    interaction = None
    if suite_name == "loop_moe_2x2_factorial":
        cells = {row["arm"]: row for row in results}
        interaction = (cells["MoE PRC (2x)"]["val_bpb"] - cells["MoE (1x)"]["val_bpb"]) - (
            cells["Dense PRC (2x)"]["val_bpb"] - cells["Dense (1x)"]["val_bpb"]
        )
    return {
        "suite": suite_name,
        **{k: spec[k] for k in ("title", "axis", "description", "anchor_arm", "source_provenance")},
        "results": results,
        "single_factor_contrasts": contrasts,
        "delta_interaction": interaction,
        "comparison_basis": "iso_flops",
        "eval_mode": "unweighted_bpb_probe",
        "crn_seeds": seeds_used,
        "dataset": data_by_seed[seeds_used[0]]["metadata"],
        "seed": seeds_used[0],
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "width": width,
        "preflight_tolerance": 0.015,
        "cumulative_tolerance": 0.02,
        "scope": "T0-v2 synthetic mechanism study; calibration width changes are recorded nuisance adjustments",
    }


def _merge_arm_items(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, dict[str, Any]] = {}
    for item in items:
        arm = item["arm"]
        if arm not in by_arm:
            by_arm[arm] = {
                "suite": item["suite"],
                "arm": arm,
                "seed_runs": list(item["seed_runs"]),
                "eff_steps": item.get("eff_steps", 0),
                "eff_batch": item.get("eff_batch", 0),
                "horizon_mult": item.get("horizon_mult", 1),
                "tuned_lr": item["tuned_lr"],
                "tuned_wd": item["tuned_wd"],
                "lr_schedule": item.get("lr_schedule", "wsd"),
                "horizon_rule": item.get("horizon_rule", "wd_only"),
                "hpo_summary": item["hpo_summary"],
            }
        else:
            by_arm[arm]["seed_runs"].extend(item["seed_runs"])
    for payload in by_arm.values():
        payload["seed_runs"].sort(key=lambda r: int(r.get("seed", 0)))
    return by_arm


def _run_suite(
    suite_name,
    *,
    fast,
    steps,
    batch_size,
    seq_len,
    width,
    seed,
    crn_seeds=None,
    workers: int | None = None,
    pool: ProcessPoolExecutor | None = None,
    strict_triple_alignment: bool | None = None,
    per_arm_hpo: bool = False,
) -> dict[str, Any]:
    plan = _prepare_suite_plan(
        suite_name,
        fast=fast,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        width=width,
        seed=seed,
        crn_seeds=crn_seeds,
        strict_triple_alignment=strict_triple_alignment,
        per_arm_hpo=per_arm_hpo,
    )
    eff_workers = (
        workers
        if workers is not None
        else (
            1
            if os.environ.get("PYTEST_XDIST_WORKER")
            else (min(6, os.cpu_count() or 1) if len(plan["configs"]) >= 8 and pool is None else 1)
        )
    )
    if pool is None and eff_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with (
            _single_thread_pool_env(),
            ProcessPoolExecutor(
                max_workers=min(eff_workers, max(len(plan["configs"]) * len(plan["seeds_used"]), 2)),
                mp_context=ctx,
            ) as own_pool,
        ):
            if plan["cal_tasks"]:
                for _, arm_name, cfg_dict, cal in _pool_map(
                    _ablation_calibrate_worker, plan["cal_tasks"], eff_workers, own_pool
                ):
                    plan["cal_map"][arm_name] = (LMConfig(**cfg_dict), cal)
            candidates, train_tasks, data_by_seed = _build_train_tasks_for_plan(plan)
            trained_items = _pool_map(_ablation_arm_worker, train_tasks, eff_workers, own_pool)
    else:
        if plan["cal_tasks"]:
            for _, arm_name, cfg_dict, cal in _pool_map(
                _ablation_calibrate_worker, plan["cal_tasks"], eff_workers, pool
            ):
                plan["cal_map"][arm_name] = (LMConfig(**cfg_dict), cal)
        candidates, train_tasks, data_by_seed = _build_train_tasks_for_plan(plan)
        trained_items = _pool_map(_ablation_arm_worker, train_tasks, eff_workers, pool)

    by_arm = _merge_arm_items(trained_items)
    return cast("dict[str, Any]", _json_value(_assemble_suite_result(plan, candidates, data_by_seed, by_arm)))


def run_ablation_suite(
    suite_name: str,
    *,
    fast: bool = False,
    steps: int | None = None,
    batch_size: int = 4,
    seq_len: int = 64,
    width: int = 32,
    seed: int = 42,
    crn_seeds=None,
    workers: int | None = None,
    strict_triple_alignment: bool | None = None,
    per_arm_hpo: bool = False,
) -> dict:
    """Train all arms on identical synthetic data and report paired anchor deltas."""
    with _cpu_run(seed):
        started = time.perf_counter()
        result = _run_suite(
            suite_name,
            fast=fast,
            steps=steps,
            batch_size=batch_size,
            seq_len=seq_len,
            width=width,
            seed=seed,
            crn_seeds=crn_seeds,
            workers=workers,
            strict_triple_alignment=strict_triple_alignment,
            per_arm_hpo=per_arm_hpo,
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        return result


def run_all_ablation_suites(
    *,
    fast: bool = False,
    seed: int = 42,
    crn_seeds=None,
    workers: int = 1,
    include_extended: bool = False,
) -> dict:
    """Run all ablation suites with pipelined parallel calibration/training and T0-v2 ledgers."""
    suite_map = ALL_ABLATION_SUITES if include_extended else ABLATION_SUITES
    with _cpu_run(seed):
        started = time.perf_counter()
        plans = {
            name: _prepare_suite_plan(
                name,
                fast=fast,
                steps=None,
                batch_size=4,
                seq_len=64,
                width=32,
                seed=seed,
                crn_seeds=crn_seeds,
            )
            for name in suite_map
        }
        datasets_by_suite = {s_name: _prepare_suite_datasets(plan) for s_name, plan in plans.items()}
        all_cal_tasks = sorted(
            (task for plan in plans.values() for task in plan["cal_tasks"]),
            key=lambda task: _ablation_task_priority(task[0], task[1]),
        )

        all_trained: list[dict[str, Any]] = []
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")
            ready_heap: list[tuple[tuple[int, str, str], int, str, tuple[Any, ...]]] = []
            seq_id = 0
            for task in all_cal_tasks:
                heapq.heappush(ready_heap, (_ablation_task_priority(task[0], task[1]), seq_id, "cal", task))
                seq_id += 1
            for s_name, plan in plans.items():
                for arm_name, (cal_cfg, cal_rep) in plan["cal_map"].items():
                    cal_rep["cost_basis"] = "algorithmic_top_k" if plan["algorithmic"] else "executed_reference"
                    for task in _arm_train_tasks(plan, arm_name, cal_cfg, cal_rep, datasets_by_suite[s_name]):
                        heapq.heappush(ready_heap, (_ablation_task_priority(s_name, arm_name), seq_id, "train", task))
                        seq_id += 1
            inflight_limit = workers + 2
            pending_cal: set[Any] = set()
            pending_train: set[Any] = set()
            with _single_thread_pool_env(), ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                while ready_heap or pending_cal or pending_train:
                    while ready_heap and (len(pending_cal) + len(pending_train)) < inflight_limit:
                        _, _, kind, payload = heapq.heappop(ready_heap)
                        if kind == "cal":
                            pending_cal.add(pool.submit(_ablation_calibrate_worker, payload))
                        else:
                            pending_train.add(pool.submit(_ablation_arm_worker, payload))
                    done, _ = wait(pending_cal | pending_train, return_when=FIRST_COMPLETED)
                    for fut in done:
                        if fut in pending_cal:
                            pending_cal.remove(fut)
                            s_name, arm_name, cfg_dict, cal_rep = fut.result()
                            plan = plans[s_name]
                            cal_cfg = LMConfig(**cfg_dict)
                            cal_rep["cost_basis"] = "algorithmic_top_k" if plan["algorithmic"] else "executed_reference"
                            plan["cal_map"][arm_name] = (cal_cfg, cal_rep)
                            for task in _arm_train_tasks(plan, arm_name, cal_cfg, cal_rep, datasets_by_suite[s_name]):
                                heapq.heappush(
                                    ready_heap, (_ablation_task_priority(s_name, arm_name), seq_id, "train", task)
                                )
                                seq_id += 1
                        else:
                            pending_train.remove(fut)
                            all_trained.append(fut.result())
        else:
            if all_cal_tasks:
                for s_name, arm_name, cfg_dict, cal in _pool_map(_ablation_calibrate_worker, all_cal_tasks, 1):
                    plans[s_name]["cal_map"][arm_name] = (LMConfig(**cfg_dict), cal)
            all_train_tasks: list[tuple[Any, ...]] = []
            for s_name, plan in plans.items():
                for arm_name in plan["configs"]:
                    cal_cfg, cal_rep = plan["cal_map"][arm_name]
                    cal_rep["cost_basis"] = "algorithmic_top_k" if plan["algorithmic"] else "executed_reference"
                    all_train_tasks.extend(
                        _arm_train_tasks(plan, arm_name, cal_cfg, cal_rep, datasets_by_suite[s_name])
                    )
            all_trained = _pool_map(_ablation_arm_worker, all_train_tasks, 1)

        by_suite_items: dict[str, list[dict[str, Any]]] = {name: [] for name in suite_map}
        for item in all_trained:
            by_suite_items[item["suite"]].append(item)

        suites = {}
        for s_name, plan in plans.items():
            candidates = [
                (arm_name, orig_cfg, plan["cal_map"][arm_name][0], plan["cal_map"][arm_name][1])
                for arm_name, orig_cfg in plan["configs"].items()
            ]
            by_arm = _merge_arm_items(by_suite_items[s_name])
            suites[s_name] = _assemble_suite_result(plan, candidates, datasets_by_suite[s_name], by_arm)
        return cast(
            "dict[str, Any]",
            _json_value(
                {
                    "suites": suites,
                    "suite_count": len(suites),
                    "fast": fast,
                    "seed": seed,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            ),
        )
