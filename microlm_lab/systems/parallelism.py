"""Transparent analytical training planner; decimal GB and ideal link bandwidths."""

from __future__ import annotations

import math
from typing import Any

from .hardware import HARDWARE_CATALOG


def plan_3d_parallelism(
    params_total_b: float,
    params_active_b: float,
    n_layers: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    seq_len: int,
    global_batch_tokens: int,
    n_gpus: int,
    gpus_per_node: int = 8,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    cp: int = 1,
    cp_mode: str = "ring",
    optimizer: str = "muon_hybrid",
    activation_checkpointing: bool = True,
    dualpipe: bool = False,
    hw_id: str = "h100_sxm",
    *,
    top_k: int = 2,
    vocab_size: int = 32768,
) -> dict[str, Any]:
    """Plan TP/PP/EP/CP with residual ranks used for FSDP data parallelism.

    Exact byte arithmetic is conditional on the reported model assumptions:
    BF16 weights/grads, FP32 master weights, Adam moments, 90% 2D matrices for
    Muon, and 20% shared weights for MoE. Intra-node collectives use half the
    bidirectional aggregate interconnect bandwidth (unidirectional throughput);
    collectives spanning beyond ``gpus_per_node`` use ``hw.rdma_bw_gb_s``.
    """
    for name, value in (("params_total_b", params_total_b), ("params_active_b", params_active_b)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if params_active_b > params_total_b:
        raise ValueError("params_active_b cannot exceed params_total_b")
    values = locals().copy()
    for name in (
        "n_layers",
        "d_model",
        "n_heads",
        "n_kv_heads",
        "seq_len",
        "global_batch_tokens",
        "n_gpus",
        "gpus_per_node",
        "tp",
        "pp",
        "ep",
        "cp",
        "top_k",
        "vocab_size",
    ):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if n_gpus % (tp * pp * ep * cp):
        raise ValueError("n_gpus must be divisible by tp * pp * ep * cp")
    if n_heads % n_kv_heads or d_model % n_heads or n_heads % tp:
        raise ValueError("Require heads divisible by KV heads and TP, and d_model divisible by heads")
    if n_layers % pp:
        raise ValueError("n_layers must be divisible by pp")
    if global_batch_tokens % seq_len:
        raise ValueError("global_batch_tokens must contain whole sequences")
    if cp_mode not in ("ring", "ulysses"):
        raise ValueError("cp_mode must be ring or ulysses")
    if optimizer not in ("muon_hybrid", "adamw", "adam", "sgd"):
        raise ValueError("optimizer must be muon_hybrid, adamw, adam, or sgd")
    hw = HARDWARE_CATALOG[hw_id]
    dp = n_gpus // (tp * pp * ep * cp)
    sequences = global_batch_tokens // seq_len
    if sequences % (dp * ep):
        raise ValueError("global batch sequences must be divisible by DP times EP")
    microbatches = sequences // (dp * ep)
    warnings: list[str] = []
    if cp_mode == "ulysses" and (cp > n_kv_heads or n_kv_heads % cp):
        warnings.append("Ulysses requires CP <= n_kv_heads and n_kv_heads divisible by CP")
    if ("nvl72" in hw_id or hw.scale_up_domain >= 72) and n_gpus <= hw.scale_up_domain and pp > 1:
        warnings.append("PP unnecessary inside NVL72/scale-up domain; prefer topology-local sharding")
    is_moe = params_active_b < params_total_b
    if is_moe and tp > 1:
        warnings.append("Never TP-shard small MoE experts; expert size is unspecified, check before using TP")
    if not is_moe and ep > 1:
        warnings.append("EP offers no weight sharding for a dense model")
    effective_domain = min(hw.scale_up_domain, n_gpus) if hw.scale_up_domain else gpus_per_node
    if tp > effective_domain:
        warnings.append("TP crosses nodes over RDMA; throughput limited by rdma_bw_gb_s")
    if microbatches < pp:
        warnings.append("Too few microbatches to fill the pipeline")
    if seq_len % cp:
        warnings.append("Sequence length is not divisible by CP; padding is required")
    shared_fraction = 0.2 if is_moe else 1.0
    partitioned_b = params_total_b * (shared_fraction + (1 - shared_fraction) / ep) / (tp * pp)
    # FSDP shards persistent tensors over DP; CP ranks replicate model state.
    local_b = partitioned_b / dp
    weights = 2 * local_b
    grads = 2 * local_b
    moment_bytes = {"adamw": 8.0, "adam": 8.0, "muon_hybrid": 4.4, "sgd": 0.0}[optimizer]
    optim = (4 + moment_bytes) * local_b
    layers = n_layers // pp
    live_microbatches = min(pp, microbatches) * (2 if dualpipe else 1)
    local_tokens = math.ceil(seq_len / cp)
    # One sequence per microbatch; sequence-parallel activation storage over TP,
    # plus FP32 logits and grad_logits on the active microbatch.
    saved_factor = 2.0 if activation_checkpointing else 16.0
    layer_activations = saved_factor * 2 * local_tokens * d_model * layers * live_microbatches / tp / 1e9
    logits_activations = 8.0 * local_tokens * vocab_size / tp / 1e9
    activations = layer_activations + logits_activations
    # FSDP all-gathers one layer's BF16 weights while persistent shards remain live.
    transient = (2 * partitioned_b / layers) * (1 - 1 / dp)
    total = weights + grads + optim + activations + transient
    # Unidirectional intra-node collective bandwidth is half bidirectional aggregate BW.
    intra_bw_gb_s = (hw.interconnect_bw_gb_s / 2.0) if hw.interconnect_bw_gb_s else (hw.hbm_bw_tb_s * 1000.0)
    rdma_bw_gb_s = hw.rdma_bw_gb_s
    multi_node = n_gpus > effective_domain
    tp_bw = rdma_bw_gb_s if (multi_node and tp > effective_domain) else intra_bw_gb_s
    cp_bw = rdma_bw_gb_s if (multi_node and tp * cp > effective_domain) else intra_bw_gb_s
    ep_bw = rdma_bw_gb_s if (multi_node and tp * cp * ep > effective_domain) else intra_bw_gb_s
    pp_bw = rdma_bw_gb_s if (multi_node and tp * cp * ep * pp > effective_domain) else intra_bw_gb_s
    fsdp_bw = rdma_bw_gb_s if (multi_node and dp > 1) else intra_bw_gb_s

    def comm_ms(byte_count: float, bw_gb_s: float) -> float:
        return byte_count / (bw_gb_s * 1e9) * 1000.0

    # EP ranks own disjoint token shards before expert dispatch. TP and CP
    # collectives operate on these local tokens, not the entire EP group.
    local_step_tokens = global_batch_tokens / (dp * ep * cp)
    hidden_bytes = local_step_tokens * d_model * 2
    # 4 Ring AllReduces per layer (2 fwd + 2 bwd), each transferring 2*(tp-1)/tp * hidden_bytes.
    tp_comm = comm_ms(8 * layers * hidden_bytes * (tp - 1) / tp, tp_bw) if tp > 1 else 0.0
    if cp <= 1:
        cp_comm = 0.0
    elif cp_mode == "ring":
        # Ring attention communicates only K and V shards across (cp - 1) hops.
        cp_comm = comm_ms(4 * layers * hidden_bytes * (n_kv_heads / n_heads) * (cp - 1), cp_bw)
    else:
        # Ulysses executes AllToAll on Q/O (full heads) and K/V (replicated if cp > n_kv_heads).
        kv_comm_ratio = max(n_kv_heads, min(cp, n_heads)) / n_heads
        cp_comm = comm_ms(4 * layers * hidden_bytes * (1.0 + kv_comm_ratio) * (cp - 1) / cp, cp_bw)
    # MoE All-to-All dispatches and combines top_k routed activations in both fwd and bwd.
    ep_comm = comm_ms(4 * top_k * layers * hidden_bytes * (ep - 1) / ep, ep_bw) if (is_moe and ep > 1) else 0.0
    # Pipeline P2P sends forward activations and backward gradients across one stage boundary per GPU.
    pp_comm = comm_ms(2 * (hidden_bytes / tp), pp_bw) if pp > 1 else 0.0
    shared_part_b = params_total_b * shared_fraction / (tp * pp)
    dp_fsdp_comm = comm_ms(6 * partitioned_b * 1e9 * (dp - 1) / dp, fsdp_bw) if dp > 1 else 0.0
    ep_shared_comm = comm_ms(4 * (shared_part_b / dp) * 1e9 * (ep - 1) / ep, ep_bw) if ep > 1 else 0.0
    fsdp_comm = dp_fsdp_comm + ep_shared_comm
    bubble = (pp - 1) / (microbatches + pp - 1)
    if dualpipe:
        bubble *= 0.5
    train_flops = 6 * params_active_b * 1e9 * global_batch_tokens
    ideal_ms = train_flops / (n_gpus * hw.bf16_tflops * 1e12) * 1000
    # Explicit 55% compute utilisation and 50% communication overlap estimates.
    compute_ms = ideal_ms * (4 / 3 if activation_checkpointing else 1) / 0.55
    comm = tp_comm + cp_comm + ep_comm + pp_comm + fsdp_comm
    step = compute_ms / (1 - bubble) + 0.5 * comm
    return {
        "weights_gb": weights,
        "grads_gb": grads,
        "optim_gb": optim,
        "activations_gb": activations,
        "logits_activations_gb": logits_activations,
        "fsdp_transient_gb": transient,
        "total_gb": total,
        "fits_in_hbm": total <= hw.memory_gb,
        "tp_sp_comm_ms": tp_comm,
        "pp_bubble_frac": bubble,
        "pp_comm_ms": pp_comm,
        "ep_alltoall_ms": ep_comm,
        "cp_comm_ms": cp_comm,
        "fsdp_comm_ms": fsdp_comm,
        "mfu": ideal_ms / step,
        "step_time_ms": step,
        "dp": dp,
        "microbatches": microbatches,
        "local_step_tokens": local_step_tokens,
        "intra_bw_gb_s": intra_bw_gb_s,
        "rdma_bw_gb_s": rdma_bw_gb_s,
        "warnings": warnings,
        "assumptions": {
            "memory_unit": "decimal GB",
            "weights_bytes": 2,
            "grads_bytes": 2,
            "master_weights_bytes": 4,
            "optimizer_moment_bytes_per_param": moment_bytes,
            "muon_2d_fraction": 0.9,
            "moe_shared_fraction": shared_fraction,
            "top_k": top_k,
            "vocab_size": vocab_size,
            "ring_allreduce_factor": 2,
            "logits_grad_logits_bytes_per_token": 8,
            "intra_node_unidirectional_bw_gb_s": intra_bw_gb_s,
            "rdma_bw_gb_s": rdma_bw_gb_s,
            "microbatch_sequences": 1,
            "compute_utilization": 0.55,
            "communication_overlap": 0.5,
            "dualpipe_bubble_multiplier": 0.5 if dualpipe else 1.0,
            "scope": "Estimated activations/runtime; excludes allocator, kernels, and expert routing buffers",
        },
    }


def _pos_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def compare_cp_strategies(
    seq_len: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    cp_degree: int,
    hw_id: str = "h100_sxm",
    arch: str = "gqa",
    ulysses_deg: int | None = None,
    zigzag: bool = True,
) -> dict[str, Any]:
    """Compare context-parallelism strategies for one layer (fwd+bwd analytical estimate).

    Covers ``ring``, ``zigzag_ring``, ``ulysses``, ``usp_2d``, and ``lasp2_linear``.
    """
    for name, val in (
        ("seq_len", seq_len),
        ("n_heads", n_heads),
        ("n_kv_heads", n_kv_heads),
        ("head_dim", head_dim),
        ("cp_degree", cp_degree),
    ):
        _pos_int(name, val)
    if n_heads % n_kv_heads:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    supported_arches = {"gqa", "mha", "mqa", "mla", "linear", "gdn", "kda"}
    if arch not in supported_arches:
        raise ValueError(f"arch must be one of {sorted(supported_arches)}")
    hw = HARDWARE_CATALOG[hw_id]
    is_linear = arch in {"linear", "gdn", "kda"}
    eff_kv_heads = n_heads if arch == "mha" else (1 if arch == "mqa" else n_kv_heads)
    if ulysses_deg is not None:
        _pos_int("ulysses_deg", ulysses_deg)
        if cp_degree % ulysses_deg:
            raise ValueError("cp_degree must be divisible by ulysses_deg")
        u_deg = ulysses_deg
    else:
        # Prefer largest divisor of cp_degree fitting in n_heads and scale_up_domain.
        u_deg = 1
        for cand in range(min(cp_degree, n_heads, hw.scale_up_domain), 0, -1):
            if cp_degree % cand == 0 and n_heads % cand == 0:
                u_deg = cand
                break
    r_deg = cp_degree // u_deg

    scale_up_bw = ((hw.interconnect_bw_gb_s / 2.0) if hw.interconnect_bw_gb_s else (hw.hbm_bw_tb_s * 1000.0)) * 1e9
    rdma_bw = hw.rdma_bw_gb_s * 1e9

    def bw_for_degree(deg: int) -> float:
        return scale_up_bw if deg <= hw.scale_up_domain else rdma_bw

    local_seq = math.ceil(seq_len / cp_degree)
    d_model = n_heads * head_dim
    # Per-rank ideal forward+backward attention or linear-scan FLOPs (one layer, batch=1).
    if is_linear:
        ideal_flops = 3.0 * 8.0 * n_heads * (head_dim**2) * seq_len / cp_degree
        eff = 0.52
    else:
        causal_pairs = seq_len * (seq_len + 1) / 2.0
        ideal_flops = 3.0 * 4.0 * n_heads * head_dim * causal_pairs / cp_degree
        eff = 0.65
    ideal_compute_ms = ideal_flops / (hw.bf16_tflops * 1e12 * eff) * 1000.0

    q_shard_bytes = local_seq * d_model * 2.0
    kv_shard_bytes = local_seq * eff_kv_heads * head_dim * 2.0
    if arch == "mla":
        # Compressed latent KV cache footprint approximation (~1/4 of MHA width).
        kv_shard_bytes = local_seq * max(head_dim, d_model // 8) * 2.0

    strategies: dict[str, dict[str, Any]] = {}

    # 1 & 2. Ring and Zigzag Ring
    ring_bw = bw_for_degree(cp_degree)
    ring_comm_bytes = 4.0 * kv_shard_bytes * (cp_degree - 1)
    ring_comm_ms = ring_comm_bytes / ring_bw * 1000.0
    for name, use_zigzag in (("ring", False), ("zigzag_ring", True)):
        imbalance = 1.0 if (use_zigzag or is_linear) else (2.0 * cp_degree - 1.0) / cp_degree
        comp_ms = ideal_compute_ms * imbalance
        total_ms = max(comp_ms, ring_comm_ms)
        warnings = []
        if is_linear:
            warnings.append("Token-ring attention schedule does not exploit O(1) linear-state prefix scan")
        if cp_degree > hw.scale_up_domain:
            warnings.append("Ring spans across scale_up_domain over RDMA")
        strategies[name] = {
            "compute_ms": comp_ms,
            "comm_ms": ring_comm_ms,
            "total_ms": total_ms,
            "comm_bytes": ring_comm_bytes,
            "load_imbalance_factor": imbalance,
            "feasible": not is_linear,
            "warnings": warnings,
            "ring_deg": cp_degree,
            "ulysses_deg": 1,
            "kv_replication_factor": 1.0,
        }

    # 3. Ulysses
    ul_feasible = (not is_linear) and (n_heads % cp_degree == 0)
    kv_rep = float(math.ceil(cp_degree / eff_kv_heads)) if cp_degree > eff_kv_heads else 1.0
    ul_comm_bytes = 4.0 * (q_shard_bytes + kv_shard_bytes * kv_rep) * (cp_degree - 1) / cp_degree
    ul_bw = bw_for_degree(cp_degree)
    ul_comm_ms = ul_comm_bytes / ul_bw * 1000.0
    ul_warnings = []
    if is_linear:
        ul_warnings.append("Ulysses head-AllToAll is not required for head-independent linear state scans")
    if n_heads % cp_degree != 0:
        ul_warnings.append(f"n_heads ({n_heads}) is not divisible by cp_degree ({cp_degree})")
    if cp_degree > eff_kv_heads:
        ul_warnings.append(
            f"CP ({cp_degree}) > effective KV heads ({eff_kv_heads}); requires {kv_rep:.0f}x KV replication"
        )
    if cp_degree > hw.scale_up_domain:
        ul_warnings.append("Ulysses AllToAll crosses scale_up_domain over RDMA")
    strategies["ulysses"] = {
        "compute_ms": ideal_compute_ms,
        "comm_ms": ul_comm_ms,
        "total_ms": ideal_compute_ms + ul_comm_ms,
        "comm_bytes": ul_comm_bytes,
        "load_imbalance_factor": 1.0,
        "feasible": ul_feasible,
        "warnings": ul_warnings,
        "ring_deg": 1,
        "ulysses_deg": cp_degree,
        "kv_replication_factor": kv_rep,
    }

    # 4. USP 2D (Ulysses inner x Ring outer)
    usp_feasible = (not is_linear) and (n_heads % u_deg == 0)
    usp_kv_rep = float(math.ceil(u_deg / eff_kv_heads)) if u_deg > eff_kv_heads else 1.0
    usp_ul_bytes = 4.0 * (q_shard_bytes + kv_shard_bytes * usp_kv_rep) * (u_deg - 1) / u_deg if u_deg > 1 else 0.0
    usp_ring_bytes = 4.0 * (kv_shard_bytes * usp_kv_rep) * (r_deg - 1) if r_deg > 1 else 0.0
    usp_ul_ms = usp_ul_bytes / bw_for_degree(u_deg) * 1000.0 if u_deg > 1 else 0.0
    usp_ring_ms = usp_ring_bytes / bw_for_degree(cp_degree) * 1000.0 if r_deg > 1 else 0.0
    usp_imbalance = 1.0 if (zigzag or is_linear) else (2.0 * r_deg - 1.0) / r_deg
    usp_comp_ms = ideal_compute_ms * usp_imbalance
    usp_warnings = []
    if is_linear:
        usp_warnings.append("USP-2D targets softmax attention; linear mixers prefer LASP-2 state exchange")
    if n_heads % u_deg != 0:
        usp_warnings.append(f"n_heads ({n_heads}) is not divisible by ulysses_deg ({u_deg})")
    if u_deg > eff_kv_heads:
        usp_warnings.append(
            f"ulysses_deg ({u_deg}) > effective KV heads ({eff_kv_heads}); requires {usp_kv_rep:.0f}x KV replication"
        )
    strategies["usp_2d"] = {
        "compute_ms": usp_comp_ms,
        "comm_ms": usp_ul_ms + usp_ring_ms,
        "total_ms": max(usp_comp_ms, usp_ring_ms) + usp_ul_ms,
        "comm_bytes": usp_ul_bytes + usp_ring_bytes,
        "load_imbalance_factor": usp_imbalance,
        "feasible": usp_feasible,
        "warnings": usp_warnings,
        "ring_deg": r_deg,
        "ulysses_deg": u_deg,
        "kv_replication_factor": usp_kv_rep,
    }

    # 5. LASP-2 Linear (O(H * d^2) prefix-state exchange, sequence-length independent)
    state_bytes = 4.0 * n_heads * (head_dim**2)
    lasp_comm_bytes = 2.0 * state_bytes * (cp_degree - 1)
    lasp_bw = bw_for_degree(cp_degree)
    lasp_comm_ms = lasp_comm_bytes / lasp_bw * 1000.0
    lasp_warnings = [] if is_linear else ["LASP-2 state exchange requires linear/recurrent/SSM mixers"]
    strategies["lasp2_linear"] = {
        "compute_ms": ideal_compute_ms,
        "comm_ms": lasp_comm_ms,
        "total_ms": ideal_compute_ms + lasp_comm_ms,
        "comm_bytes": lasp_comm_bytes,
        "load_imbalance_factor": 1.0,
        "feasible": is_linear,
        "warnings": lasp_warnings,
        "ring_deg": cp_degree,
        "ulysses_deg": 1,
        "kv_replication_factor": 1.0,
    }

    feasible_names = [k for k, v in strategies.items() if v["feasible"]]
    pool = feasible_names if feasible_names else list(strategies)
    best_strategy = min(pool, key=lambda k: strategies[k]["total_ms"])
    return {
        "hw_id": hw_id,
        "arch": arch,
        "seq_len": seq_len,
        "cp_degree": cp_degree,
        "strategies": strategies,
        "best_strategy": best_strategy,
        "assumptions": {
            "scope": "Single-layer fwd+bwd analytical CP roofline (BF16 activations, FP32 linear state)",
            "scale_up_domain": hw.scale_up_domain,
            "scale_up_bw_gb_s": scale_up_bw / 1e9,
            "rdma_bw_gb_s": hw.rdma_bw_gb_s,
            "zigzag": bool(zigzag),
        },
    }


def analyze_ep_alltoall_roofline(
    hw_id: str,
    ep: int,
    batch_tokens: int,
    d_model: int,
    num_experts: int,
    top_k: int,
    expert_ffn_dim: int,
    node_limit: int = 4,
    skew_factor: float = 1.25,
    dispatch_bytes: float = 1.0,
    overlap_mode: str = "deepep_two_batch",
) -> dict[str, Any]:
    """DeepEP-style MoE Expert-Parallel All-to-All dispatch/combine roofline."""
    for name, val in (
        ("ep", ep),
        ("batch_tokens", batch_tokens),
        ("d_model", d_model),
        ("num_experts", num_experts),
        ("top_k", top_k),
        ("expert_ffn_dim", expert_ffn_dim),
        ("node_limit", node_limit),
    ):
        _pos_int(name, val)
    if top_k > num_experts:
        raise ValueError("top_k cannot exceed num_experts")
    if ep > num_experts or num_experts % ep:
        raise ValueError("num_experts must be >= ep and divisible by ep")
    if not math.isfinite(skew_factor) or skew_factor < 1.0:
        raise ValueError("skew_factor must be finite and >= 1.0")
    if not math.isfinite(dispatch_bytes) or dispatch_bytes <= 0.0:
        raise ValueError("dispatch_bytes must be finite and positive")
    if overlap_mode not in {"none", "single_batch", "deepep_two_batch"}:
        raise ValueError("overlap_mode must be 'none', 'single_batch', or 'deepep_two_batch'")
    hw = HARDWARE_CATALOG[hw_id]

    remote_frac = (ep - 1) / ep
    # Dispatch (e.g. FP8 = 1 byte) + Combine (BF16 = 2 bytes), scaled by load skew.
    dispatch_comm_bytes = batch_tokens * top_k * remote_frac * skew_factor * d_model * dispatch_bytes
    combine_comm_bytes = batch_tokens * top_k * remote_frac * skew_factor * d_model * 2.0
    total_comm_bytes = dispatch_comm_bytes + combine_comm_bytes

    num_nodes = math.ceil(ep / hw.scale_up_domain)
    scale_up_bw = ((hw.interconnect_bw_gb_s / 2.0) if hw.interconnect_bw_gb_s else (hw.hbm_bw_tb_s * 1000.0)) * 1e9
    rdma_bw = hw.rdma_bw_gb_s * 1e9

    if num_nodes == 1:
        inter_node_comm_bytes = 0.0
        intra_node_comm_bytes = total_comm_bytes
    else:
        # Node-limited routing caps unique remote destination nodes per token at min(top_k, node_limit).
        inter_routes = min(top_k, node_limit, num_nodes) * ((num_nodes - 1.0) / num_nodes)
        inter_node_comm_bytes = batch_tokens * inter_routes * skew_factor * d_model * (dispatch_bytes + 2.0)
        intra_node_comm_bytes = total_comm_bytes

    intra_s = intra_node_comm_bytes / scale_up_bw
    inter_s = inter_node_comm_bytes / rdma_bw if inter_node_comm_bytes > 0 else 0.0
    comm_s = max(intra_s, inter_s) if overlap_mode == "deepep_two_batch" else (intra_s + inter_s)
    comm_ms = comm_s * 1000.0

    # SwiGLU expert FFN: 3 GEMMs (gate, up, down) per routed activation.
    compute_flops = 6.0 * batch_tokens * top_k * skew_factor * d_model * expert_ffn_dim
    peak_tflops = hw.fp8_tflops if (dispatch_bytes <= 1.0 and hw.fp8_tflops > 0) else hw.bf16_tflops
    compute_s = compute_flops / (peak_tflops * 1e12 * 0.55)
    compute_ms = compute_s * 1000.0

    if overlap_mode == "none":
        total_ms = compute_ms + comm_ms
    elif overlap_mode == "single_batch":
        total_ms = compute_ms + 0.7 * comm_ms
    else:
        total_ms = max(compute_ms, comm_ms)
    exposed_comm_ms = max(0.0, total_ms - compute_ms)
    if exposed_comm_ms > 0:
        bottleneck = "RDMA_AllToAll" if inter_s >= intra_s and inter_s > 0 else "ScaleUp_AllToAll"
    else:
        bottleneck = "Compute"

    return {
        "hw_id": hw_id,
        "ep": ep,
        "num_nodes": num_nodes,
        "fits_in_scale_up_domain": ep <= hw.scale_up_domain,
        "overlap_mode": overlap_mode,
        "dispatch_bytes": dispatch_comm_bytes,
        "combine_bytes": combine_comm_bytes,
        "total_comm_bytes": total_comm_bytes,
        "intra_node_comm_bytes": intra_node_comm_bytes,
        "inter_node_comm_bytes": inter_node_comm_bytes,
        "compute_ms": compute_ms,
        "comm_ms": comm_ms,
        "exposed_comm_ms": exposed_comm_ms,
        "total_ms": total_ms,
        "comm_to_compute_ratio": comm_ms / max(compute_ms, 1e-12),
        "overlap_efficiency": 1.0 - (exposed_comm_ms / comm_ms) if comm_ms > 0 else 1.0,
        "bottleneck": bottleneck,
        "assumptions": {
            "node_limit": node_limit,
            "skew_factor": skew_factor,
            "dispatch_bytes_per_elem": dispatch_bytes,
            "combine_bytes_per_elem": 2.0,
            "scale_up_domain": hw.scale_up_domain,
            "scale_up_bw_gb_s": scale_up_bw / 1e9,
            "rdma_bw_gb_s": hw.rdma_bw_gb_s,
            "compute_efficiency": 0.55,
        },
    }
