"""CPU-only analytical inference rooflines, not measured kernel benchmarks.

Decimal GB/TB and dense (non-sparse) advertised Tensor Core throughput are used.
The efficiency and SFU ratios below are explicit illustrative assumptions; actual
crossovers depend on kernels, model dimensions, precision, and batch size.
"""

from __future__ import annotations

import math
from typing import Any

from .hardware import HARDWARE_CATALOG
from .kv_cache import (
    LINEAR_ARCHITECTURES,
    WINDOW_ARCHITECTURES,
    ArchMemoryProfile,
    _single_layer_cache,
    compute_cache_bytes,
)

# Illustrative end-to-end kernel efficiencies; not hardware specifications.
_FULL_EFFICIENCY = 0.65
_LINEAR_EFFICIENCY = 0.52
_SFU_TO_BF16_RATIO = 0.001


def _layer_counts(arch: str, layers: int) -> tuple[float, float, float]:
    """Return full, linear, and sliding-window layer counts."""
    if arch in LINEAR_ARCHITECTURES:
        return 0, layers, 0
    if arch in {"hybrid_3_1_gdn_full", "hybrid_3_1_kda_mla"}:
        return layers // 4, layers - layers // 4, 0
    if arch == "hybrid_5_1_swa_full":
        return layers // 6, 0, layers - layers // 6
    if arch in WINDOW_ARCHITECTURES:
        return 0, 0, layers
    if arch == "hymba":
        return layers / 2, layers / 2, 0
    if arch == "hysparse2":
        return layers / 2, 0, layers / 2
    if arch in {"yoco", "yoco_u"}:
        return layers - layers // 2, layers // 2, 0
    return layers, 0, 0


def analyze_roofline(
    hw_id: str,
    arch: str,
    params_active_b: float,
    params_total_b: float,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    precision: str = "bf16",
    kv_lora_rank: int = 512,
    rope_head_dim: int = 64,
    *,
    params_unique_active_b: float | None = None,
    params_compute_active_b: float | None = None,
    loop_repeats: int = 1,
    num_experts: int = 1,
    top_k: int = 1,
    expert_fraction: float = 0.0,
    tpa_rank: int = 2,
    memory_profile: ArchMemoryProfile | None = None,
    fa4_emulated_exp: bool = False,
    loop_mode: str = "none",
    loop_prelude_layers: int = 1,
    loop_coda_layers: int = 1,
) -> dict[str, Any]:
    """Estimate prefill/decode FLOPs, traffic and latency on one accelerator.

    ``params_active_b`` remains the default compute-active parameter count.
    Unique active weights control the L2 residency check (`unique_weights <= l2_cache_mb * 1e6`).
    When resident in L2, loop-shared weights are read from HBM once (using the
    multi-pass ``expert_union`` over ``batch_size * loop_repeats``); otherwise,
    weights stream from HBM per pass using the per-pass ``expert_union`` over
    ``batch_size`` scaled by the effective pass count (``loop_repeats`` for full
    looping, or lower-half-only repeats for ``yoco_u``).
    Decimal units (1e9 bytes/GB, 1e12 ops/TFLOP, 1e6 bytes/MB) are used throughout.
    Prefill uses causal attention and no quadratic attention-matrix HBM writes
    (FlashAttention assumption). Decode reads KV once and reads/writes FP32
    recurrent state (2x bytes), plus ``4 * executed_layers * d_model * weight_bytes``
    activation IO per token. Quantization/dequantization and launch overhead are omitted.
    """
    for name, value in (
        ("params_active_b", params_active_b),
        ("params_total_b", params_total_b),
        ("weight_bytes", weight_bytes),
        ("kv_bytes", kv_bytes),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (
        ("n_layers", n_layers),
        ("n_heads", n_heads),
        ("n_kv_heads", n_kv_heads),
        ("head_dim", head_dim),
        ("seq_len", seq_len),
        ("batch_size", batch_size),
        ("kv_lora_rank", kv_lora_rank),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(rope_head_dim, int) or rope_head_dim < 0:
        raise ValueError("rope_head_dim must be a nonnegative integer")
    if n_heads % n_kv_heads:
        raise ValueError("KV heads must divide query heads")
    for name, value in (("loop_repeats", loop_repeats), ("num_experts", num_experts), ("top_k", top_k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if top_k > num_experts or not 0 <= expert_fraction <= 1:
        raise ValueError("Invalid expert routing proportions")
    unique = min(params_active_b, params_total_b) if params_unique_active_b is None else params_unique_active_b
    if not math.isfinite(unique) or unique <= 0 or unique > params_total_b:
        raise ValueError("Unique active parameters must be positive and fit total parameters")
    hw = HARDWARE_CATALOG[hw_id]
    peaks = {"bf16": hw.bf16_tflops, "fp16": hw.bf16_tflops, "fp8": hw.fp8_tflops, "fp4": hw.fp4_tflops}
    if precision not in peaks or not peaks[precision]:
        raise ValueError(f"Unsupported precision {precision!r} for {hw_id}")
    profile = memory_profile or ArchMemoryProfile(
        arch_name=arch,
        n_layers=n_layers,
        loop_repeats=loop_repeats,
        cache_repeats=loop_repeats,
        d_model=n_heads * head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        rope_head_dim=rope_head_dim,
        window_size=4096,
        kv_bytes_per_elem=kv_bytes,
        tpa_rank=tpa_rank,
        loop_mode=loop_mode,
        loop_prelude_layers=loop_prelude_layers,
        loop_coda_layers=loop_coda_layers,
    )
    cache = compute_cache_bytes(profile, seq_len, batch_size)
    count_arch = "hybrid_3_1_kda_mla" if arch == "Hybrid KDA+MLA Looped-MoE" else arch
    if profile.layer_mixers:
        n_mix = len(profile.layer_mixers)
        indexed_mixers = list(enumerate(profile.layer_mixers))
        if loop_mode == "prc" and n_mix > loop_prelude_layers + loop_coda_layers:
            pre, coda = loop_prelude_layers, loop_coda_layers
            exec_mixers = (
                indexed_mixers[:pre]
                + indexed_mixers[pre : n_mix - coda] * loop_repeats
                + indexed_mixers[n_mix - coda :]
            )
        else:
            exec_mixers = indexed_mixers * loop_repeats
        full = linear = window = mla_full = 0.0
        for orig_idx, kind in exec_mixers:
            if kind in {"yoco", "yoco_u"}:
                if orig_idx >= n_mix // 2:
                    full += 1.0
                else:
                    linear += 1.0
                continue
            f_i, l_i, w_i = _layer_counts("gva_kv" if kind == "gva" else kind, 1)
            full += f_i
            linear += l_i
            window += w_i
            if kind == "mla":
                mla_full += 1.0
    else:
        full, linear, window = _layer_counts(count_arch, n_layers)
        if count_arch.startswith("hybrid_") and profile.hybrid_global_every:
            full = n_layers // profile.hybrid_global_every
            linear, window = (0, n_layers - full) if count_arch == "hybrid_5_1_swa_full" else (n_layers - full, 0)
        if arch == "yoco_u":
            # YOCO-U loops only the lower recurrent half; the upper cross-attention half runs once.
            linear *= loop_repeats
        elif loop_mode == "prc" and n_layers > loop_prelude_layers + loop_coda_layers:
            core_mult = (
                loop_prelude_layers
                + loop_coda_layers
                + (n_layers - loop_prelude_layers - loop_coda_layers) * loop_repeats
            ) / n_layers
            full, linear, window = (v * core_mult for v in (full, linear, window))
        else:
            full, linear, window = (v * loop_repeats for v in (full, linear, window))
        mla_full = full if count_arch in {"mla", "hybrid_3_1_kda_mla"} else 0.0
    executed_layers = full + linear + window
    pass_multiplier = executed_layers / n_layers
    if params_compute_active_b is not None:
        compute = params_compute_active_b
    elif params_unique_active_b is not None and params_active_b > params_unique_active_b:
        compute = params_active_b
    else:
        compute = params_active_b * pass_multiplier
    if not math.isfinite(compute) or compute <= 0:
        raise ValueError("Compute active parameters must be finite and positive")
    s, b, h, d = seq_len, batch_size, n_heads, head_dim
    w = min(s, profile.window_size)
    # Sum min(position, window) over positions 1..S.
    window_pairs = w * (w + 1) / 2 + (s - w) * w
    causal_pairs = s * (s + 1) / 2
    prefill_attn = (
        4 * b * h * d * (full * causal_pairs + window * window_pairs)
        + 2 * b * h * rope_head_dim * mla_full * causal_pairs
    )
    prefill_linear = 8 * b * linear * h * d * d * s
    dense_prefill = 2 * compute * 1e9 * b * s
    prefill_flops = dense_prefill + prefill_attn + prefill_linear
    # Absorbed MLA QK uses (kv_lora_rank + rope_head_dim) and PV uses kv_lora_rank only:
    # 2 * (R + D_r) + 2 * R = 4 * (R + 0.5 * D_r).
    non_mla_full = full - mla_full
    mla_decode_dim = kv_lora_rank + 0.5 * rope_head_dim
    decode_attn = 4 * b * h * (non_mla_full * d * s + mla_full * mla_decode_dim * s + window * d * w)
    decode_flops = 2 * compute * 1e9 * b + decode_attn + 8 * b * linear * h * d * d
    expert_union = num_experts * (1 - (1 - top_k / num_experts) ** (batch_size * loop_repeats))
    per_pass_expert_union = num_experts * (1 - (1 - top_k / num_experts) ** batch_size)
    if expert_fraction > 0:
        shared = params_total_b * (1.0 - expert_fraction)
        routed_total = params_total_b * expert_fraction
        touched = min(params_total_b, max(unique, shared + routed_total * expert_union / num_experts))
        per_pass_touched = min(params_total_b, max(unique, shared + routed_total * per_pass_expert_union / num_experts))
    else:
        touched = unique
        per_pass_touched = unique
    unique_weights = touched * 1e9 * weight_bytes
    per_pass_weights = per_pass_touched * 1e9 * weight_bytes
    l2_resident = unique_weights <= hw.l2_cache_mb * 1e6
    # L2-resident weights are fetched once; larger working sets stream per executed pass.
    weights = unique_weights if l2_resident else per_pass_weights * pass_multiplier
    state_traffic = 2 * cache["recurrent_state_bytes"]
    kv_traffic = cache["kv_bytes"]
    is_yoco = arch in {"yoco", "yoco_u"}
    shared_kv_loop = arch in {"Looped-MoE (Shared KV)", "Hybrid KDA+MLA Looped-MoE"} or (
        profile.share_loop_kv
        and not is_yoco
        and arch
        not in {
            "swa",
            "chunk_attn",
            "Looped-Dense",
            "Looped-MoE (Unshared KV)",
            "LatentMoE-Loop",
        }
    )
    kv_l2_resident = (
        (is_yoco or (shared_kv_loop and loop_repeats > 1))
        and hw.l2_cache_mb > 0
        and unique_weights + cache["total_bytes"] <= hw.l2_cache_mb * 1e6
    )
    if is_yoco and not kv_l2_resident:
        # Separate caches per loop already include their repetition in storage.
        cache_copies = profile.cache_repeats if arch == "yoco" and not profile.share_loop_kv else 1
        kv_traffic *= full / cache_copies
    elif shared_kv_loop and loop_repeats > 1 and not kv_l2_resident:
        if profile.layer_mixers:
            n_mix = len(profile.layer_mixers)
            is_prc = loop_mode == "prc" and n_mix > loop_prelude_layers + loop_coda_layers
            shared_kv_bytes = 0.0
            for idx, kind in enumerate(profile.layer_mixers):
                if kind not in WINDOW_ARCHITECTURES:
                    in_core = (loop_prelude_layers <= idx < n_mix - loop_coda_layers) if is_prc else True
                    if in_core:
                        kv_l, _, _ = _single_layer_cache(kind, profile, s, False, layer_idx=idx, n_layers=n_layers)
                        shared_kv_bytes += kv_l * b
            kv_traffic = cache["kv_bytes"] + shared_kv_bytes * (loop_repeats - 1)
        elif arch == "hybrid_5_1_swa_full":
            every = profile.hybrid_global_every or 6
            global_layers = n_layers // every
            global_kv = global_layers * 2.0 * n_heads * head_dim * kv_bytes * s * b
            is_prc = loop_mode == "prc" and n_layers > loop_prelude_layers + loop_coda_layers
            eff_repeats = (
                (
                    loop_prelude_layers
                    + loop_coda_layers
                    + (n_layers - loop_prelude_layers - loop_coda_layers) * loop_repeats
                )
                / n_layers
                if is_prc
                else float(loop_repeats)
            )
            kv_traffic = cache["kv_bytes"] + global_kv * max(0.0, eff_repeats - 1.0)
        else:
            is_prc = loop_mode == "prc" and n_layers > loop_prelude_layers + loop_coda_layers
            eff_repeats = (
                (
                    loop_prelude_layers
                    + loop_coda_layers
                    + (n_layers - loop_prelude_layers - loop_coda_layers) * loop_repeats
                )
                / n_layers
                if is_prc
                else float(loop_repeats)
            )
            kv_traffic *= eff_repeats
    # New-token writes are counted separately from the cached prefix read.
    cache_write = compute_cache_bytes(profile, 1, b)["kv_bytes"]
    decode_activation_io = 4 * b * executed_layers * profile.d_model * weight_bytes
    decode_traffic = weights + kv_traffic + cache_write + state_traffic + decode_activation_io
    # Linear chunkwise states stay on-chip; final state and residual IO counted.
    activation_io = 4 * b * s * executed_layers * profile.d_model * weight_bytes
    prefill_traffic = weights + cache["total_bytes"] + activation_io
    efficiency = (_FULL_EFFICIENCY * (full + window) + _LINEAR_EFFICIENCY * linear) / executed_layers
    peak = peaks[precision] * efficiency * 1e12
    bw = hw.hbm_bw_tb_s * 1e12
    sfu_tflops = getattr(hw, "sfu_tflops", None)
    if sfu_tflops is not None:
        if not math.isfinite(sfu_tflops) or sfu_tflops <= 0:
            raise ValueError("Hardware sfu_tflops must be finite and positive")
        sfu_rate = sfu_tflops * 1e12
    else:
        sfu_rate = hw.bf16_tflops * 1e12 * _SFU_TO_BF16_RATIO
    attn_pairs_prefill = full * causal_pairs + window * window_pairs
    attn_pairs_decode = full * s + window * w
    if fa4_emulated_exp:
        # FlashAttention-4 FMA polynomial exp2 emulation offloads O(S^2) exp from SFU
        # onto vector/FMA units, leaving only O(S) row reciprocals on SFU.
        prefill_sfu_ops = b * h * (full * s + window * s) + 4 * b * linear * h * d * s
        decode_sfu_ops = b * h * (full + window) + 4 * b * linear * h * d
        fma_rate = hw.bf16_tflops * 1e12 * 0.06
        prefill_fma_ops = 8 * b * h * attn_pairs_prefill
        decode_fma_ops = 8 * b * h * attn_pairs_decode
    else:
        prefill_sfu_ops = 5 * b * h * attn_pairs_prefill + 4 * b * linear * h * d * s
        decode_sfu_ops = 5 * b * h * attn_pairs_decode + 4 * b * linear * h * d
        fma_rate = 1.0
        prefill_fma_ops = 0.0
        decode_fma_ops = 0.0

    def stage(
        flops: float, traffic: float, sfu: float, cache_io: float, extra_fma_ops: float = 0.0
    ) -> tuple[float, str]:
        compute_s = flops / peak + (extra_fma_ops / fma_rate if extra_fma_ops else 0.0)
        memory_s, sfu_s = traffic / bw, sfu / sfu_rate
        if sfu_s > max(compute_s, memory_s):
            bottleneck = "SFU"
        elif compute_s >= memory_s:
            bottleneck = "Tensor Core"
        else:
            bottleneck = "KV/State HBM" if cache_io > weights else "Weights HBM"
        return max(compute_s, memory_s, sfu_s), bottleneck

    prefill_s, prefill_bottleneck = stage(
        prefill_flops, prefill_traffic, prefill_sfu_ops, prefill_traffic - weights, prefill_fma_ops
    )
    decode_s, decode_bottleneck = stage(
        decode_flops, decode_traffic, decode_sfu_ops, kv_traffic + state_traffic + cache_write, decode_fma_ops
    )
    ratio = n_heads / n_kv_heads
    resident_bytes = params_total_b * 1e9 * weight_bytes + cache["total_bytes"]
    warnings = []
    if resident_bytes > hw.memory_gb * 1e9:
        warnings.append(
            "Weights and cache exceed single-device HBM; latency is a hypothetical roofline requiring sharding/offload."
        )
    if arch == "gqa" and ratio < 8:
        warnings.append("GQA group ratio < 8: Tensor Core decode reuse may be insufficient (kernel-dependent).")
    return {
        "hw_id": hw_id,
        "arch": arch,
        "precision": precision,
        "prefill_ai": prefill_flops / prefill_traffic,
        "prefill_tflops": prefill_flops / prefill_s / 1e12,
        "ttft_ms": prefill_s * 1000,
        "prefill_bottleneck": prefill_bottleneck,
        "decode_ai": decode_flops / decode_traffic,
        "decode_tflops": decode_flops / decode_s / 1e12,
        "tpot_ms": decode_s * 1000,
        "tps_per_user": 1 / decode_s,
        "agg_tps": b / decode_s,
        "decode_bottleneck": decode_bottleneck,
        "gqa_group_ratio": ratio,
        "gqa_tensor_core_eligible": ratio >= 8,
        "prefill_flops": prefill_flops,
        "decode_flops": decode_flops,
        "prefill_hbm_bytes": prefill_traffic,
        "decode_hbm_bytes": decode_traffic,
        "params_unique_active_b": unique,
        "params_compute_active_b": compute,
        "expert_union": expert_union,
        "loop_weight_regime": "L2" if l2_resident else "HBM",
        "kv_l2_resident": kv_l2_resident,
        "decode_activation_io_bytes": decode_activation_io,
        "unique_weight_read_bytes": unique_weights,
        "weight_read_bytes": weights,
        "kv_read_bytes": kv_traffic,
        "state_read_write_bytes": state_traffic,
        "fits_in_hbm": resident_bytes <= hw.memory_gb * 1e9,
        "warnings": warnings,
        "assumptions": {
            "full_kernel_efficiency": _FULL_EFFICIENCY,
            "linear_kernel_efficiency": _LINEAR_EFFICIENCY,
            "sfu_ops_per_bf16_flop": (sfu_rate / 1e12) / hw.bf16_tflops,
            "sfu_tflops": sfu_rate / 1e12,
            "fa4_emulated_exp": bool(fa4_emulated_exp),
            "window_size": profile.window_size,
            "latencies_are_estimates": True,
            "l2_residency": "unique_weights <= hw.l2_cache_mb * 1e6 caches loop weights; otherwise per-pass weights stream per executed pass",
            "byte_accounting": "Decimal bytes: weights + KV reads/writes + 2x FP32 recurrent state + 4*executed_layers*d_model*weight_bytes activation IO/token",
            "prefill": "causal FlashAttention; linear chunkwise state retained on chip",
        },
    }


def linear_vs_full_crossover(
    hw_id: str = "h100_sxm",
    seq_lens: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072),
) -> list[dict]:
    """Illustrative 7B prefill crossover near 8K–16K, not an empirical claim.

    Both models have identical active parameter counts. The crossover follows
    the FLOPs, SFU ceiling, and documented kernel efficiencies, rather
    than an imposed sequence-length switch. Returned decode costs may cross at
    a different length since recurrent state traffic is constant in context.
    """
    rows = []
    for length in seq_lens:
        full = analyze_roofline(hw_id, "gqa", 7, 7, 32, 32, 8, 128, length)
        linear = analyze_roofline(hw_id, "gdn", 7, 7, 32, 32, 8, 128, length)
        rows.append(
            {
                "seq_len": length,
                "full_ttft_ms": full["ttft_ms"],
                "linear_ttft_ms": linear["ttft_ms"],
                "full_tpot_ms": full["tpot_ms"],
                "linear_tpot_ms": linear["tpot_ms"],
                "prefill_speedup": full["ttft_ms"] / linear["ttft_ms"],
                "decode_speedup": full["tpot_ms"] / linear["tpot_ms"],
                "linear_prefill_faster": linear["ttft_ms"] < full["ttft_ms"],
                "calibration": "illustrative 65% full / 52% linear kernel efficiency; not measured",
            }
        )
    return rows


def _layer_kv_proj_params(kind: str, d: int, h: int, k: int, hd: int, config, tpa_rank: int) -> int:
    if kind == "mha" or kind in LINEAR_ARCHITECTURES:
        return 2 * d * h * hd
    if kind == "mqa":
        return 2 * d * hd
    if kind == "tpa":
        return 2 * d * tpa_rank * (h + hd)
    if kind == "mla":
        return int(d * (config.kv_lora_rank + config.rope_head_dim) + 2 * config.kv_lora_rank * h * hd)
    return 2 * d * k * hd


def analyze_lm_config_systems(
    config,
    hardware_id="h100_sxm",
    *,
    batch_size=1,
    seq_len=None,
    precision="bf16",
    kv_precision: str | None = None,
    fa4_emulated_exp: bool = False,
) -> dict[str, Any]:
    """Bridge configuration dimensions to analytical roofline/cache estimates.

    Parameter counts approximate projection and FFN matrices plus embeddings;
    norms, biases, auxiliary heads and architecture-specific gates are excluded.
    This does not instantiate a model or claim measured kernel performance.
    Loops use fixed maximum depth, with uniformly repeated physical layers.
    """
    sizes = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "fp4": 0.5}
    kv_sizes = {**sizes, "int8": 1.0, "int4": 0.5}
    if precision not in sizes:
        raise ValueError(f"Unsupported precision {precision!r}")
    kv_prec = precision if kv_precision is None else kv_precision
    if kv_prec not in kv_sizes:
        raise ValueError(f"Unsupported kv_precision {kv_prec!r}")
    kv_elem_bytes = kv_sizes[kv_prec]
    length = config.seq_len if seq_len is None else seq_len
    if config.loop_mode == "none":
        repeats = 1
    elif config.loop_mode == "circle" and getattr(config, "circle_max_steps", 0) > 0:
        repeats = config.circle_max_steps
    elif config.loop_mode == "shift1_fbt":
        repeats = 1
    else:
        repeats = config.loop_repeats
    arch = "gva_kv" if config.mixer == "gva" else config.mixer
    every = getattr(config, "hybrid_global_every", 0)
    explicit_mixers = getattr(config, "layer_mixers", ())
    window_pattern = getattr(config, "window_pattern", "L")
    hybrids = {
        ("gdn", "gqa"): "hybrid_3_1_gdn_full",
        ("kda", "mla"): "hybrid_3_1_kda_mla",
        ("swa", "mha"): "hybrid_5_1_swa_full",
    }
    layer_mixers: tuple[str, ...] = ()
    if config.loop_mode == "yoco_u":
        arch = "yoco_u"
    elif explicit_mixers or window_pattern != "L" or every:
        layer_mixers = config.resolved_layer_mixers()
        if every and not explicit_mixers and window_pattern == "L":
            global_mixer = getattr(config, "hybrid_global_mixer", "gqa")
            if (arch, global_mixer) in hybrids:
                arch = hybrids[arch, global_mixer]
    pre = getattr(config, "loop_prelude_layers", 1)
    coda = getattr(config, "loop_coda_layers", 1)
    tpa_rank = getattr(config, "tpa_rank", 2)
    profile = ArchMemoryProfile(
        arch_name=arch,
        n_layers=config.n_layers,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_kv_heads=config.n_kv_heads,
        head_dim=config.head_dim,
        kv_lora_rank=config.kv_lora_rank,
        rope_head_dim=config.rope_head_dim,
        window_size=config.window_size,
        hybrid_global_every=every,
        kv_bytes_per_elem=kv_elem_bytes,
        tpa_rank=tpa_rank,
        loop_repeats=repeats,
        cache_repeats=repeats,
        share_loop_kv=(config.loop_share_global_kv or config.loop_mode == "plt") and arch not in WINDOW_ARCHITECTURES,
        layer_mixers=layer_mixers,
        loop_mode=config.loop_mode,
        loop_prelude_layers=pre,
        loop_coda_layers=coda,
    )
    cache = compute_cache_bytes(profile, length, batch_size)
    d, h, k, hd = config.d_model, config.n_heads, config.n_kv_heads, config.head_dim
    # Q/O projections plus the selected K/V projection representation.
    q_out = 2 * d * h * hd
    moe = config.ffn in {"moe", "latent_moe"}
    experts, top_k = (config.moe_num_experts, config.moe_top_k) if moe else (1, 1)
    if experts < 1 or not 1 <= top_k <= experts:
        raise ValueError("Invalid expert routing proportions")
    dense_prefix = (
        min(config.n_layers, max(0, int(getattr(config, "moe_dense_prefix_layers", 0)))) if moe else config.n_layers
    )
    expert_ffn = getattr(config, "moe_expert_ffn", "swiglu") if moe else config.ffn
    multiplier = 2 if expert_ffn in {"gelu", "relu", "relu2"} else 3
    expert_width = getattr(config, "moe_expert_dim", config.d_ff) if moe else config.d_ff
    expert_in_dim = getattr(config, "moe_latent_dim", d) if config.ffn == "latent_moe" else d
    expert = multiplier * expert_in_dim * expert_width
    latent_proj = (2 * d * expert_in_dim) if (config.ffn == "latent_moe" and expert_in_dim != d) else 0
    shared = (getattr(config, "moe_num_shared", 0) * expert + d * experts + latent_proj) if moe else 0
    dense_mult = 2 if config.ffn in {"gelu", "relu", "relu2"} else 3
    dense_ffn_params = dense_mult * d * config.d_ff
    embeddings = config.vocab_size * d * (1 if config.tie_embeddings else 2)
    layer_kinds = layer_mixers if layer_mixers else (arch,) * config.n_layers
    layer_total: list[int] = []
    layer_active: list[int] = []
    layer_routed: list[int] = []
    for idx, kind in enumerate(layer_kinds):
        attn_i = q_out + _layer_kv_proj_params(kind, d, h, k, hd, config, tpa_rank)
        is_moe_i = moe and idx >= dense_prefix
        ffn_total_i = (shared + expert * experts) if is_moe_i else dense_ffn_params
        ffn_active_i = (shared + expert * top_k) if is_moe_i else dense_ffn_params
        layer_total.append(attn_i + ffn_total_i)
        layer_active.append(attn_i + ffn_active_i)
        layer_routed.append((expert * experts) if is_moe_i else 0)
    total = embeddings + sum(layer_total)
    active = embeddings + sum(layer_active)
    total_routed = sum(layer_routed)
    if config.loop_mode == "yoco_u":
        mid = config.n_layers // 2
        exec_indices = list(range(mid)) * repeats + list(range(mid, config.n_layers))
    elif config.loop_mode == "prc" and config.n_layers > pre + coda:
        exec_indices = (
            list(range(pre))
            + list(range(pre, config.n_layers - coda)) * repeats
            + list(range(config.n_layers - coda, config.n_layers))
        )
    else:
        exec_indices = list(range(config.n_layers)) * repeats
    compute = embeddings + sum(layer_active[idx] for idx in exec_indices)
    has_moe_layers = total_routed > 0
    result = analyze_roofline(
        hardware_id,
        arch,
        active / 1e9,
        total / 1e9,
        config.n_layers,
        h,
        k,
        hd,
        length,
        batch_size=batch_size,
        precision=precision,
        weight_bytes=sizes[precision],
        kv_bytes=kv_elem_bytes,
        kv_lora_rank=config.kv_lora_rank,
        rope_head_dim=config.rope_head_dim,
        params_unique_active_b=active / 1e9,
        params_compute_active_b=compute / 1e9,
        loop_repeats=repeats,
        num_experts=experts if has_moe_layers else 1,
        top_k=top_k if has_moe_layers else 1,
        expert_fraction=(total_routed / total) if has_moe_layers else 0.0,
        tpa_rank=profile.tpa_rank,
        memory_profile=profile,
        fa4_emulated_exp=fa4_emulated_exp,
        loop_mode=config.loop_mode,
        loop_prelude_layers=pre,
        loop_coda_layers=coda,
    )
    result["cache"] = {key: value for key, value in cache.items() if not callable(value)}
    result["kv_precision"] = kv_prec
    result["params_total_b"] = total / 1e9
    result["assumptions"]["parameter_count"] = (
        "Analytical matrix estimate; excludes norms, biases and auxiliary modules"
    )
    result["assumptions"]["loop_depth"] = "All physical layers repeated at fixed maximum depth"
    return result
