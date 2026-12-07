"""CPU-only serving estimates. Latencies are analytical, not measured benchmarks."""

from __future__ import annotations

import math
from typing import Any, TypedDict

from .hardware import HARDWARE_CATALOG


class _BaseRooflineKwargs(TypedDict):
    hw_id: str
    arch: str
    params_active_b: float
    params_total_b: float
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int


class _ColocatedReq(TypedDict):
    id: int
    arrival: float
    prefill_done: int
    decode_done: int
    first_token_ms: float | None
    finish_ms: float | None
    tpot_steps: list[float]


class _DisaggReq(TypedDict):
    id: int
    arrival: float
    first_token_ms: float
    decode_ready: float
    decode_done: int
    finish_ms: float | None
    tpot_steps: list[float]


def _positive_int(name: str, value: int | float, *, zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer")


def simulate_speculative_decoding(
    alpha: float,
    gamma: int,
    batch_size: int,
    hw_id: str = "h100_sxm",
    is_moe: bool = False,
    moe_top_k: int = 8,
    moe_experts: int = 64,
    *,
    mode: str = "standard",
    draft_tree_width: int | None = None,
    async_overlap: bool = False,
) -> dict[str, Any]:
    """Expected accepted tokens and roofline speedup under independent acceptance.

    Draft is assumed to cost 10% of a target decode per proposed token. Target
    verification amortizes a weight read, but pays for all B*(gamma+1) tokens.
    Expert-union estimates assume independent uniform routing, not measured load.
    EAGLE-3 mode uses training-time-test multi-layer feature fusion conceptually;
    width w assumes acceptance 1-(1-alpha)**w and gamma*w verified draft nodes.
    When ``async_overlap`` is True (SSD-style asynchronous speculation), draft
    execution overlaps with target verification so step cost is max(verify, draft).
    """
    # EAGLE-3 (arXiv:2503.01840) fuses multiple target-layer features.
    # Width models a bounded tree frontier: independent candidate acceptance
    # is an illustrative assumption, not a measured acceptance improvement.
    if mode not in {"standard", "eagle3"}:
        raise ValueError("mode must be standard or eagle3")
    if draft_tree_width is None:
        draft_tree_width = 4 if mode == "eagle3" else 1
    _positive_int("draft_tree_width", draft_tree_width)
    if mode == "standard" and draft_tree_width != 1:
        raise ValueError("draft_tree_width requires eagle3 mode")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _positive_int("gamma", gamma, zero=True)
    _positive_int("batch_size", batch_size)
    _positive_int("moe_top_k", moe_top_k)
    _positive_int("moe_experts", moe_experts)
    if moe_top_k > moe_experts:
        raise ValueError("moe_top_k cannot exceed moe_experts")
    hw = HARDWARE_CATALOG[hw_id]
    branch_alpha = alpha
    if mode == "eagle3" and 0 < alpha < 1:
        alpha = -math.expm1(draft_tree_width * math.log1p(-alpha))
    proposed = gamma * draft_tree_width
    tau = (
        float(gamma + 1) if alpha == 1 else (-math.expm1((gamma + 1) * math.log(alpha)) / (1 - alpha) if alpha else 1.0)
    )

    def union(tokens: int) -> float:
        return (
            float(moe_experts)
            if moe_top_k == moe_experts
            else -moe_experts * math.expm1(tokens * math.log1p(-moe_top_k / moe_experts))
        )

    baseline_union = union(batch_size)
    verify_union = union(batch_size * (proposed + 1))
    inflation = verify_union / baseline_union if is_moe else 1.0
    # BF16 dense AI is approximately B FLOP/byte; normalise to one weight read.
    base_compute = batch_size / hw.ridge_bf16
    baseline_cost = max(1.0, base_compute)
    verify_cost = max(inflation, base_compute * (proposed + 1))
    draft_cost = 0.1 * proposed * baseline_cost
    if async_overlap:
        step_cost = max(verify_cost, draft_cost)
        exposed_draft = max(0.0, draft_cost - verify_cost)
    else:
        step_cost = verify_cost + draft_cost
        exposed_draft = draft_cost
    relative_cost = step_cost / baseline_cost
    result: dict[str, Any] = {
        "tau": tau,
        "expected_tokens": tau,
        "acceptance_rate": float(alpha),
        "draft_overhead": draft_cost / baseline_cost,
        "exposed_draft_overhead": exposed_draft / baseline_cost,
        "verification_overhead": verify_cost / baseline_cost,
        "expert_union": verify_union if is_moe else 0.0,
        "baseline_expert_union": baseline_union if is_moe else 0.0,
        "expert_union_inflation": inflation,
        "relative_step_cost": relative_cost,
        "speedup": tau / relative_cost,
        "async_overlap": bool(async_overlap),
        "tokens_per_target_call": tau,
        "draft_cost_fraction": 0.1,
    }
    if mode == "eagle3":
        result.update(
            mode=mode,
            draft_tree_width=draft_tree_width,
            branch_acceptance_rate=branch_alpha,
            proposed_tokens=proposed,
            assumptions="Multi-layer feature reuse draft head; independent candidates at each bounded-width frontier; 10% draft cost per node; no measured calibration",
            reference="arXiv:2503.01840",
        )
    return result


def simulate_pd_disaggregation(
    input_len: int,
    output_len: int,
    prefix_hit_rate: float,
    turns: int,
    hw_id: str = "h100_sxm",
    arch: str = "gqa",
    interconnect_gb_s: float = 400.0,
    *,
    mode: str | None = None,
) -> dict[str, Any]:
    """Compare serial per-session latency for a fixed 8B, 32-layer reference model.

    Each turn adds input_len new prompt tokens and retains prior input/output.
    Prefix hits save recomputation of cached history, not the new prompt. PD
    transfers uncached surviving context plus newly written KV and full updated
    recurrent state; hits mean destination-resident KV.
    DCP uses two decode devices and pays a per-token reduction. These are explicit
    workload assumptions; aggregate cluster throughput is not inferred here.
    Default mode returns the original three strategies. Selecting afd also adds
    a serial attention/FFN split with activation transfers and resident KV.
    """
    from .kv_cache import ArchMemoryProfile, compute_cache_bytes
    from .roofline import analyze_roofline

    for name, value in (("input_len", input_len), ("output_len", output_len), ("turns", turns)):
        _positive_int(name, value)
    if not math.isfinite(prefix_hit_rate) or not 0 <= prefix_hit_rate <= 1:
        raise ValueError("prefix_hit_rate must be in [0, 1]")
    if not math.isfinite(interconnect_gb_s) or interconnect_gb_s <= 0:
        raise ValueError("interconnect_gb_s must be positive")
    if mode not in {None, "colocated_chunked_prefill", "pd_disaggregation", "dcp", "afd"}:
        raise ValueError("Unknown serving mode")
    HARDWARE_CATALOG[hw_id]
    profile = ArchMemoryProfile(
        arch_name=arch,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        kv_lora_rank=512,
        rope_head_dim=64,
        window_size=4096,
        hybrid_global_every=0,
    )
    rows = []
    totals = {"colocated_chunked_prefill": 0.0, "pd_disaggregation": 0.0, "dcp": 0.0}
    if mode == "afd":
        totals["afd"] = 0.0
    total_transfer = 0.0
    for turn in range(turns):
        history = turn * (input_len + output_len)
        context = history + input_len
        prefill_tokens = max(1, math.ceil(input_len + history * (1 - prefix_hit_rate)))
        base: _BaseRooflineKwargs = {
            "hw_id": hw_id,
            "arch": arch,
            "params_active_b": 8.0,
            "params_total_b": 8.0,
            "n_layers": 32,
            "n_heads": 32,
            "n_kv_heads": 8,
            "head_dim": 128,
        }
        prefill = analyze_roofline(**base, seq_len=context)["ttft_ms"] * prefill_tokens / context
        decode = analyze_roofline(**base, seq_len=context + output_len // 2)["tpot_ms"]
        full_cache = compute_cache_bytes(profile, context)
        new_cache = compute_cache_bytes(profile, input_len)
        # Only surviving historical KV is reusable. For windowed layers, new
        # tokens overwrite min(input_len, window_size) slots even after saturation.
        # This subtraction works layerwise for full/window/hybrid/shared caches.
        reusable_kv = max(0.0, full_cache["kv_bytes"] - new_cache["kv_bytes"])
        transfer = full_cache["kv_bytes"] - prefix_hit_rate * reusable_kv + full_cache["recurrent_state_bytes"]
        transfer_ms = transfer / (interconnect_gb_s * 1e9) * 1e3
        # Chunk scheduling interference is an explicit 10% reference assumption.
        colocated = prefill * 1.1 + output_len * decode
        pd = prefill + transfer_ms + output_len * decode
        # Only attention/context work parallelises; projection/weight work remains.
        no_context = analyze_roofline(**base, seq_len=1)["tpot_ms"]
        context_part = max(0.0, decode - no_context)
        reduction_ms = 2 * 32 * 4096 * 2 / (interconnect_gb_s * 1e9) * 1e3
        dcp_decode = no_context + context_part / 2 + reduction_ms
        dcp = prefill + transfer_ms + output_len * dcp_decode
        for key, value in zip(("colocated_chunked_prefill", "pd_disaggregation", "dcp"), (colocated, pd, dcp)):
            totals[key] += value
        total_transfer += transfer
        rows.append(
            {
                "turn": turn + 1,
                "context_tokens": context,
                "prefill_tokens": prefill_tokens,
                "kv_transfer_bytes": transfer,
                "kv_transfer_ms": transfer_ms,
                "prefill_ms": prefill,
                "decode_tpot_ms": decode,
                "dcp_tpot_ms": dcp_decode,
                "colocated_chunked_prefill_ms": colocated,
                "pd_disaggregation_ms": pd,
                "dcp_ms": dcp,
            }
        )
        if mode == "afd":
            # Attention and FFN execute serially on two devices. KV stays with
            # attention; each layer sends BF16 hidden states out and back.
            activation_transfer = 2 * 32 * 4096 * 2 * (prefill_tokens + output_len)
            activation_ms = activation_transfer / (interconnect_gb_s * 1e9) * 1e3
            afd = prefill + output_len * decode + activation_ms
            totals["afd"] += afd
            rows[-1].update(
                afd_ms=afd, afd_activation_transfer_bytes=activation_transfer, afd_activation_transfer_ms=activation_ms
            )
    strategies = {
        name: {
            "total_latency_ms": value,
            "output_tps": turns * output_len * 1000 / value,
            "device_count": 1 if name == "colocated_chunked_prefill" else (3 if name == "dcp" else 2),
        }
        for name, value in totals.items()
    }
    assumptions: list[str] = [
        "8B BF16 reference model, 32 layers, 32 query / 8 KV heads",
        "Prefix hits refer to prior history resident at both prefill and decode",
        "Colocated chunk interference factor 1.10; DCP degree 2",
        "Serial session latency; unequal device counts, no queueing or overlap model",
    ]
    result: dict[str, Any] = {
        "strategies": strategies,
        "turns": rows,
        "io_ratio": input_len / output_len,
        "total_kv_transfer_bytes": total_transfer,
        "total_kv_transfer_gb": total_transfer / 1e9,
        "total_kv_transfer_ms": total_transfer / (interconnect_gb_s * 1e9) * 1e3,
        "best_latency_strategy": min(totals, key=lambda k: totals[k]),
        "assumptions": assumptions,
    }

    if mode is not None:
        result["mode"] = mode
        result["selected_strategy"] = strategies[mode]
    if mode == "afd":
        assumptions.append(
            "AFD: serial attention/FFN stages on two devices; unchanged aggregate compute cost; two BF16 hidden-state transfers per layer; KV remains on attention device"
        )
        result["total_afd_activation_transfer_bytes"] = sum(row["afd_activation_transfer_bytes"] for row in rows)
    return result


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def simulate_chunked_goodput(
    arrival_rate_rps: float = 4.0,
    prompt_len: int = 2048,
    output_len: int = 256,
    chunk_size: int = 512,
    ttft_slo_ms: float = 500.0,
    tpot_slo_ms: float = 50.0,
    hw_id: str = "h100_sxm",
    arch: str = "gqa",
    *,
    num_requests: int = 32,
    pd_disagg: bool = False,
    prefill_workers: int = 1,
    decode_workers: int = 1,
    params_active_b: float = 8.0,
    params_total_b: float = 8.0,
    n_layers: int = 32,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    interconnect_gb_s: float = 400.0,
) -> dict[str, Any]:
    """Discrete-step Sarathi-Serve chunked prefill & DistServe P/D SLO goodput simulator.

    In colocated mode (``pd_disagg=False``), each step executes up to ``chunk_size``
    prefill tokens piggybacked with all active decode tokens, amortizing weight reads.
    Large ``chunk_size`` causes generation stalls that violate ``tpot_slo_ms``;
    ``pd_disagg=True`` separates prefill and decode workers across ``interconnect_gb_s``.
    """
    from .kv_cache import ArchMemoryProfile, compute_cache_bytes
    from .roofline import _FULL_EFFICIENCY, _LINEAR_EFFICIENCY, _SFU_TO_BF16_RATIO, _layer_counts

    for name, val in (
        ("arrival_rate_rps", arrival_rate_rps),
        ("ttft_slo_ms", ttft_slo_ms),
        ("tpot_slo_ms", tpot_slo_ms),
        ("params_active_b", params_active_b),
        ("params_total_b", params_total_b),
        ("interconnect_gb_s", interconnect_gb_s),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if params_active_b > params_total_b:
        raise ValueError("params_active_b cannot exceed params_total_b")
    for name, val in (
        ("prompt_len", prompt_len),
        ("output_len", output_len),
        ("chunk_size", chunk_size),
        ("num_requests", num_requests),
        ("prefill_workers", prefill_workers),
        ("decode_workers", decode_workers),
        ("n_layers", n_layers),
        ("n_heads", n_heads),
        ("n_kv_heads", n_kv_heads),
        ("head_dim", head_dim),
    ):
        _positive_int(name, val)
    if n_heads % n_kv_heads:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    hw = HARDWARE_CATALOG[hw_id]

    profile = ArchMemoryProfile(
        arch_name=arch,
        n_layers=n_layers,
        d_model=n_heads * head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=512,
        rope_head_dim=64,
        window_size=4096,
    )
    one_tok_cache = compute_cache_bytes(profile, 1)
    kv_per_tok = float(one_tok_cache["kv_bytes"])
    state_per_req = float(one_tok_cache["recurrent_state_bytes"])
    cache_w = float(compute_cache_bytes(profile, profile.window_size)["kv_bytes"])
    cache_w1 = float(compute_cache_bytes(profile, profile.window_size + 1)["kv_bytes"])
    unbounded_kv_per_tok = max(0.0, cache_w1 - cache_w)
    windowed_kv_per_tok = max(0.0, kv_per_tok - unbounded_kv_per_tok)

    def kv_bytes_for_ctx(ctx: float) -> float:
        return unbounded_kv_per_tok * ctx + windowed_kv_per_tok * min(ctx, float(profile.window_size))

    full, linear, window = _layer_counts(arch, n_layers)
    eff = (_FULL_EFFICIENCY * (full + window) + _LINEAR_EFFICIENCY * linear) / n_layers
    peak = hw.bf16_tflops * 1e12 * eff
    bw = hw.hbm_bw_tb_s * 1e12
    sfu_tflops = getattr(hw, "sfu_tflops", None)
    sfu_rate = (sfu_tflops if sfu_tflops is not None else hw.bf16_tflops * _SFU_TO_BF16_RATIO) * 1e12
    weights_bytes = params_active_b * 1e9 * 2.0

    def step_ms(prefill_toks: int, prefill_ctx: float, decode_toks: int, decode_ctx: float) -> float:
        total_toks = prefill_toks + decode_toks
        if total_toks == 0:
            return 0.0
        w_pref = min(prefill_ctx, profile.window_size)
        w_dec = min(decode_ctx, profile.window_size)
        flops = (
            2.0 * params_active_b * 1e9 * total_toks
            + 4.0
            * n_heads
            * head_dim
            * (
                full * (prefill_toks * prefill_ctx + decode_toks * decode_ctx)
                + window * (prefill_toks * w_pref + decode_toks * w_dec)
            )
            + 8.0 * linear * n_heads * (head_dim**2) * total_toks
        )
        sfu = (
            5.0
            * n_heads
            * (
                full * (prefill_toks * prefill_ctx + decode_toks * decode_ctx)
                + window * (prefill_toks * w_pref + decode_toks * w_dec)
            )
            + 4.0 * linear * n_heads * head_dim * total_toks
        )
        # FlashAttention reads prior cached prefix KV once per step (capped by SWA window),
        # writes current chunk KV once, and reads decode context KV (also SWA-capped).
        prior_ctx = max(0.0, prefill_ctx - 0.5 * prefill_toks)
        prefill_kv_io = kv_bytes_for_ctx(prior_ctx) + kv_bytes_for_ctx(float(prefill_toks)) if prefill_toks > 0 else 0.0
        decode_kv_io = decode_toks * (kv_bytes_for_ctx(decode_ctx) + kv_per_tok) if decode_toks > 0 else 0.0
        kv_io = prefill_kv_io + decode_kv_io
        state_io = 2.0 * state_per_req * ((1 if prefill_toks > 0 else 0) + decode_toks)
        act_io = 4.0 * total_toks * n_layers * (n_heads * head_dim) * 2.0
        traffic = weights_bytes + kv_io + state_io + act_io
        return max(flops / peak, traffic / bw, sfu / sfu_rate) * 1000.0

    arrivals = [i * (1000.0 / arrival_rate_rps) for i in range(num_requests)]
    ttfts: list[float] = []
    mean_tpots: list[float] = []
    p99_tpots: list[float] = []
    finish_times: list[float] = []
    batch_sizes: list[int] = []
    total_steps = 0

    if not pd_disagg:
        clock = 0.0
        next_idx = 0
        prefill_q: list[_ColocatedReq] = []
        decode_active: list[_ColocatedReq] = []
        reqs: list[_ColocatedReq] = [
            {
                "id": i,
                "arrival": arrivals[i],
                "prefill_done": 0,
                "decode_done": 0,
                "first_token_ms": None,
                "finish_ms": None,
                "tpot_steps": [],
            }
            for i in range(num_requests)
        ]
        completed = 0
        while completed < num_requests:
            while next_idx < num_requests and arrivals[next_idx] <= clock + 1e-12:
                prefill_q.append(reqs[next_idx])
                next_idx += 1
            if not prefill_q and not decode_active:
                clock = arrivals[next_idx]
                while next_idx < num_requests and arrivals[next_idx] <= clock + 1e-12:
                    prefill_q.append(reqs[next_idx])
                    next_idx += 1
            c_toks = 0
            p_ctx = 0.0
            active_prefill = prefill_q[0] if prefill_q else None
            if active_prefill is not None:
                c_toks = min(chunk_size, prompt_len - active_prefill["prefill_done"])
                p_ctx = active_prefill["prefill_done"] + 0.5 * c_toks
            b_dec = len(decode_active)
            d_ctx = sum(prompt_len + r["decode_done"] for r in decode_active) / b_dec if b_dec else 0.0
            dt = step_ms(c_toks, p_ctx, b_dec, d_ctx)
            clock += dt
            total_steps += 1
            batch_sizes.append(c_toks + b_dec)
            still_decoding: list[_ColocatedReq] = []
            for r in decode_active:
                r["tpot_steps"].append(dt)
                r["decode_done"] += 1
                if r["decode_done"] >= output_len:
                    r["finish_ms"] = clock
                    completed += 1
                else:
                    still_decoding.append(r)
            decode_active = still_decoding
            if active_prefill is not None:
                active_prefill["prefill_done"] += c_toks
                if active_prefill["prefill_done"] >= prompt_len:
                    active_prefill["first_token_ms"] = clock
                    active_prefill["decode_done"] = 1
                    prefill_q.pop(0)
                    if output_len <= 1:
                        active_prefill["finish_ms"] = clock
                        completed += 1
                    else:
                        decode_active.append(active_prefill)
        for req in reqs:
            assert req["first_token_ms"] is not None and req["finish_ms"] is not None
            ttfts.append(req["first_token_ms"] - req["arrival"])
            mean_tpots.append(sum(req["tpot_steps"]) / len(req["tpot_steps"]) if req["tpot_steps"] else 0.0)
            p99_tpots.append(_quantile(req["tpot_steps"], 0.99) if req["tpot_steps"] else 0.0)
            finish_times.append(req["finish_ms"])
    else:
        prompt_cache = compute_cache_bytes(profile, prompt_len)
        transfer_bytes = prompt_cache["kv_bytes"] + prompt_cache["recurrent_state_bytes"]
        transfer_ms = transfer_bytes / (interconnect_gb_s * 1e9) * 1000.0
        prefill_free = [0.0] * prefill_workers
        decode_buckets: list[list[_DisaggReq]] = [[] for _ in range(decode_workers)]
        disagg_reqs: list[_DisaggReq] = []
        for i in range(num_requests):
            w_idx = min(range(prefill_workers), key=lambda idx: prefill_free[idx])
            t_start = max(arrivals[i], prefill_free[w_idx])
            done = 0
            t_cur = t_start
            while done < prompt_len:
                c_toks = min(chunk_size, prompt_len - done)
                dt = step_ms(c_toks, done + 0.5 * c_toks, 0, 0.0)
                t_cur += dt
                total_steps += 1
                batch_sizes.append(c_toks)
                done += c_toks
            prefill_free[w_idx] = t_cur
            disagg_req: _DisaggReq = {
                "id": i,
                "arrival": arrivals[i],
                "first_token_ms": t_cur,
                "decode_ready": t_cur + transfer_ms,
                "decode_done": 1,
                "finish_ms": t_cur if output_len <= 1 else None,
                "tpot_steps": [],
            }
            disagg_reqs.append(disagg_req)
            if output_len > 1:
                decode_buckets[i % decode_workers].append(disagg_req)
        for bucket in decode_buckets:
            if not bucket:
                continue
            bucket.sort(key=lambda r: r["decode_ready"])
            clock = 0.0
            idx = 0
            active: list[_DisaggReq] = []
            while idx < len(bucket) or active:
                while idx < len(bucket) and bucket[idx]["decode_ready"] <= clock + 1e-12:
                    active.append(bucket[idx])
                    idx += 1
                if not active:
                    clock = bucket[idx]["decode_ready"]
                    while idx < len(bucket) and bucket[idx]["decode_ready"] <= clock + 1e-12:
                        active.append(bucket[idx])
                        idx += 1
                b_dec = len(active)
                d_ctx = sum(prompt_len + r["decode_done"] for r in active) / b_dec
                dt = step_ms(0, 0.0, b_dec, d_ctx)
                clock += dt
                total_steps += 1
                batch_sizes.append(b_dec)
                still: list[_DisaggReq] = []
                for active_req in active:
                    step_lat = dt + (transfer_ms if active_req["decode_done"] == 1 else 0.0)
                    active_req["tpot_steps"].append(step_lat)
                    active_req["decode_done"] += 1
                    if active_req["decode_done"] >= output_len:
                        active_req["finish_ms"] = clock
                    else:
                        still.append(active_req)
                active = still
        for d_req in disagg_reqs:
            assert d_req["finish_ms"] is not None
            ttfts.append(d_req["first_token_ms"] - d_req["arrival"])
            mean_tpots.append(sum(d_req["tpot_steps"]) / len(d_req["tpot_steps"]) if d_req["tpot_steps"] else 0.0)
            p99_tpots.append(_quantile(d_req["tpot_steps"], 0.99) if d_req["tpot_steps"] else 0.0)
            finish_times.append(d_req["finish_ms"])

    elapsed_s = max((max(finish_times) - min(arrivals)) / 1000.0, 1e-9)
    ttft_pass = [t <= ttft_slo_ms for t in ttfts]
    tpot_pass = [t <= tpot_slo_ms for t in p99_tpots]
    both_pass = [a and b for a, b in zip(ttft_pass, tpot_pass)]
    good_count = sum(both_pass)
    total_workers = (prefill_workers + decode_workers) if pd_disagg else 1
    goodput_rps = good_count / elapsed_s
    return {
        "mode": "pd_disaggregated" if pd_disagg else "sarathi_chunked",
        "hw_id": hw_id,
        "arch": arch,
        "arrival_rate_rps": float(arrival_rate_rps),
        "chunk_size": chunk_size,
        "num_requests": num_requests,
        "total_workers": total_workers,
        "slo_compliant_requests": good_count,
        "slo_attainment": good_count / num_requests,
        "ttft_attainment": sum(ttft_pass) / num_requests,
        "tpot_attainment": sum(tpot_pass) / num_requests,
        "goodput_rps": goodput_rps,
        "goodput_rps_per_gpu": goodput_rps / total_workers,
        "throughput_rps": num_requests / elapsed_s,
        "output_tps": (num_requests * output_len) / elapsed_s,
        "ttft_p50_ms": _quantile(ttfts, 0.50),
        "ttft_p99_ms": _quantile(ttfts, 0.99),
        "tpot_p50_ms": _quantile(mean_tpots, 0.50),
        "tpot_p99_ms": _quantile(p99_tpots, 0.99),
        "mean_batch_tokens": sum(batch_sizes) / max(1, len(batch_sizes)),
        "total_steps": total_steps,
        "assumptions": [
            f"Deterministic arrivals at {arrival_rate_rps} req/s, prompt={prompt_len}, output={output_len}",
            "SLO compliance requires per-request TTFT <= ttft_slo_ms and p99 step TPOT <= tpot_slo_ms",
            "Colocated Sarathi-Serve piggybacks all active decode tokens with <= chunk_size prefill tokens",
        ],
    }
