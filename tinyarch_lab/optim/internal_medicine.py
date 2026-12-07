"""Local, detached numerical diagnostics for precision, spectra and optimizer steps."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor


def _local_tensor(tensor: Tensor) -> Tensor:
    """Read only the local shard and detach it from autograd."""
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    return local.detach()


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    value = numerator / denominator
    return value if math.isfinite(value) else None


@torch.no_grad()
def compute_bf16_logit_tie_stats(
    logits: Tensor,
    *,
    targets: Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Compare top-two ties before and after round-to-nearest BF16 conversion."""
    source = _local_tensor(logits)
    observable = source.dtype != torch.bfloat16
    x = source.float()
    if x.ndim == 0:
        x = x.reshape(1)
    positions = math.prod(x.shape[:-1])
    rows = x.reshape(positions, x.shape[-1])
    eligible = torch.ones(positions, dtype=torch.bool, device=x.device)
    mismatch = False
    if targets is not None:
        labels = _local_tensor(targets).reshape(-1)
        mismatch = labels.numel() != positions
        if not mismatch:
            eligible = labels.to(x.device) != ignore_index
    finite = rows.isfinite().all(dim=-1)
    mask = eligible & finite
    valid = int(mask.sum()) if x.shape[-1] >= 2 and not mismatch else 0
    fp32_ties = bf16_ties = 0
    if valid and x.shape[-1] >= 2:
        # Rounding is monotone. Rounding just the two largest values preserves
        # their order and gives the same tie decision as rounding the full row.
        top = rows[mask].topk(2, dim=-1).values
        rounded = top.to(torch.bfloat16)
        fp32_ties = int((top[:, 0] == top[:, 1]).sum())
        bf16_ties = int((rounded[:, 0] == rounded[:, 1]).sum())
    created = bf16_ties - fp32_ties
    return {
        "source_dtype": str(source.dtype),
        "valid_positions": valid,
        "target_shape_mismatch": mismatch,
        "ignored_positions": int((~eligible).sum()),
        "nonfinite_positions": int((eligible & ~finite).sum()),
        "tied_fp32_positions": fp32_ties if observable else None,
        "tied_bf16_positions": bf16_ties,
        "rounding_created_positions": created if observable else None,
        "fp32_tie_rate": _ratio(fp32_ties, valid) if observable else None,
        "bf16_tie_rate": _ratio(bf16_ties, valid),
        "bf16_rounding_created_tie_rate": _ratio(created, valid) if observable else None,
    }


def _reduce_parameter_terms(terms: dict[str, float], tensor: Tensor) -> dict[str, float]:
    """Sum disjoint shards and average replicated copies across their mesh axes."""
    if not torch.distributed.is_initialized():
        return terms
    placements = getattr(tensor, "placements", None)
    mesh = getattr(tensor, "device_mesh", None)
    if placements is None:
        groups = [(None, not hasattr(tensor, "to_local"))]
    else:
        groups = [
            (mesh.get_group(i) if mesh is not None else None, placement.is_replicate())
            for i, placement in enumerate(placements)
        ]
    for group, replicated in groups:
        device = _local_tensor(tensor).device
        if device.type != "cpu" and torch.distributed.get_backend(group) != "nccl":
            device = torch.device("cpu")
        packed = torch.tensor(list(terms.values()), device=device, dtype=torch.float64)
        torch.distributed.all_reduce(packed, group=group)
        if replicated:
            packed /= torch.distributed.get_world_size(group)
        terms = dict(zip(terms, packed.tolist()))
    return terms


@torch.no_grad()
def compute_bf16_weight_sticking(
    weights_before: Mapping[str, Tensor] | Tensor,
    weights_after: Mapping[str, Tensor] | Tensor | None = None,
    *,
    updates: Mapping[str, Tensor] | Tensor | None = None,
    working_dtype: torch.dtype = torch.bfloat16,
    lr: float | None = None,
) -> dict[str, Any]:
    """Measure nonzero updates that vanish when rounded to ``working_dtype``.

    Supports FP32 before/after snapshots (including DTensor shards), single
    tensors or name-keyed mappings, and BF16 weights paired with FP32 updates
    (via ``updates=...`` or an FP32 ``weights_after``), reporting
    ``observable=True`` whenever rounding behavior is observable.
    """
    if not working_dtype.is_floating_point:
        raise ValueError("working_dtype must be floating point")
    if lr is not None and (isinstance(lr, bool) or not math.isfinite(lr)):
        raise ValueError("lr must be finite")

    if isinstance(weights_before, Tensor):
        before_map: Mapping[str, Tensor] = {"weight": weights_before}
        after_map: Mapping[str, Tensor] | None = (
            {"weight": weights_after} if isinstance(weights_after, Tensor) else weights_after
        )
        updates_map: Mapping[str, Tensor] | None = {"weight": updates} if isinstance(updates, Tensor) else updates
    else:
        before_map = weights_before
        after_map = weights_after if isinstance(weights_after, Mapping) else None
        updates_map = updates if isinstance(updates, Mapping) else None

    if updates_map is None and after_map is None:
        raise ValueError("Provide either weights_after or updates")

    total = valid = changed = stuck = mismatch = unobservable = observable_changed = 0
    observable_tensors = 0
    dtypes: set[str] = set()
    ref_map = updates_map if updates_map is not None else after_map
    assert ref_map is not None
    for name in sorted(before_map.keys() & ref_map.keys()):
        before_t = before_map[name]
        old = _local_tensor(before_t).to(device="cpu")
        dtypes.add(str(old.dtype))
        if updates_map is not None:
            upd_t = updates_map[name]
            upd = _local_tensor(upd_t).to(device="cpu")
            if upd.shape != old.shape:
                mismatch += 1
                continue
            delta = (-float(lr) * upd.float()) if lr is not None else upd.float()
            new_fp32 = old.float() + delta
            finite = old.isfinite() & new_fp32.isfinite()
            upd_mask = finite & (delta != 0)
            stuck_mask = upd_mask & (old.to(working_dtype) == new_fp32.to(working_dtype))
            observable = True
            reduce_ref = before_t if hasattr(before_t, "to_local") else upd_t
        else:
            assert after_map is not None
            after_t = after_map[name]
            new = _local_tensor(after_t).to(device="cpu")
            dtypes.add(str(new.dtype))
            if old.shape != new.shape:
                mismatch += 1
                continue
            observable = (old.dtype != working_dtype and new.dtype != working_dtype) or (
                old.dtype == working_dtype and new.dtype != working_dtype
            )
            finite = old.isfinite() & new.isfinite()
            upd_mask = finite & (old != new)
            stuck_mask = upd_mask & (old.to(working_dtype) == new.to(working_dtype))
            reduce_ref = before_t if hasattr(before_t, "to_local") else after_t

        terms = dict(
            total=old.numel(),
            valid=int(finite.sum()),
            changed=int(upd_mask.sum()),
            stuck=int(stuck_mask.sum()),
        )
        terms = _reduce_parameter_terms(terms, reduce_ref)
        v_cnt = int(terms["valid"])
        c_cnt = int(terms["changed"])
        s_cnt = int(terms["stuck"])
        total += int(terms["total"])
        valid += v_cnt
        changed += c_cnt
        if observable:
            observable_tensors += 1
            stuck += s_cnt
            observable_changed += c_cnt
        else:
            unobservable += v_cnt

    zero = valid - changed
    is_observable = bool(observable_tensors > 0 and unobservable < valid) if valid else bool(observable_tensors > 0)
    return {
        "source_dtype": next(iter(dtypes)) if len(dtypes) == 1 else "mixed" if dtypes else None,
        "working_dtype": str(working_dtype),
        "observable": is_observable,
        "total_elements": total,
        "valid_elements": valid,
        "nonfinite_elements": total - valid,
        "zero_update_elements": zero,
        "nonzero_update_elements": changed,
        "stuck_elements": None if unobservable == valid and valid else stuck,
        "unobservable_elements": unobservable,
        "observable_nonzero_update_elements": observable_changed,
        "zero_update_fraction": _ratio(zero, total),
        "stuck_update_fraction": _ratio(stuck, observable_changed),
        "unmatched_tensors": len(before_map.keys() ^ ref_map.keys()) + mismatch,
    }


@torch.no_grad()
def compute_sv_entropy_diagnostics(
    matrix: Tensor,
    *,
    reference: str = "gaussian_square_mp",
    use_squared: bool = False,
) -> dict[str, Any]:
    """Compute exact local FP32 singular values and reference-adjusted entropy gaps."""
    if reference == "uniform_simplex":
        h_offset, h2_offset = 0.4227843350984671, math.log(2)
    elif reference == "gaussian_square_mp":
        h_offset, h2_offset = (0.5, math.log(2)) if use_squared else (0.21686, 0.32780)
    else:
        raise ValueError(f"unknown entropy reference {reference!r}")
    x = _local_tensor(matrix).to(device="cpu", dtype=torch.float64)
    if x.ndim < 2:
        raise ValueError("matrix must have at least two dimensions")
    x = x.flatten(start_dim=1)
    small, large = sorted(x.shape)
    invalid = int((~x.isfinite()).sum())
    out = dict.fromkeys(
        (
            "sv_entropy_shannon",
            "sv_entropy_renyi2",
            "unsquared_effective_rank",
            "effective_rank",
            "stable_rank",
            "spectral_norm",
            "condition_number",
            "sv_entropy_gap",
            "renyi2_entropy_gap",
            "row_l2_max",
            "exact_zero_row_fraction",
            "exact_zero_col_fraction",
            "sigma_mp_sq",
            "mp_lambda_minus",
            "mp_lambda_plus",
            "fraction_above_mp_edge",
        )
    )
    out.update(
        reference=reference,
        use_squared=use_squared,
        nonfinite_elements=invalid,
        q_aspect=_ratio(large, small),
        svd_failed=False,
        reference_gap_shannon=h_offset,
        reference_gap_renyi2=h2_offset,
    )
    placements = getattr(matrix, "placements", ())
    if hasattr(matrix, "to_local") and (not placements or any(p.is_shard() for p in placements)):
        out["sharded_matrix"] = True
        return out
    if not small or invalid:
        return out
    scale = float(x.abs().max()) or 1.0
    scaled = x / scale
    out.update(
        row_l2_max=_scalar(scaled.norm(dim=1).max() * scale),
        exact_zero_row_fraction=float((x == 0).all(dim=1).double().mean()),
        exact_zero_col_fraction=float((x == 0).all(dim=0).double().mean()),
    )
    try:
        s = torch.linalg.svdvals(scaled.float()).double()
    except torch.linalg.LinAlgError:
        out["svd_failed"] = True
        return out
    if not bool(s.isfinite().all()):
        out["svd_failed"] = True
        return out
    squared = s.square()
    weights = squared if use_squared else s
    mass = float(weights.sum())
    if mass:
        p = weights[weights > 0] / mass
        h = float(-(p * p.log()).sum())
        h2 = -math.log(float(p.square().sum()))
    else:
        h = h2 = 0.0
    singular_probs = s[s > 0] / s.sum()
    unsquared_rank = math.exp(float(-(singular_probs * singular_probs.log()).sum())) if mass else 0.0
    sigma_sq = float(squared.mean())
    inv_sqrt_q = math.sqrt(small / large)
    lower = sigma_sq * (1 - inv_sqrt_q) ** 2
    upper = sigma_sq * (1 + inv_sqrt_q) ** 2
    out.update(
        unsquared_effective_rank=unsquared_rank,
        sv_entropy_shannon=h,
        sv_entropy_renyi2=h2,
        effective_rank=math.exp(h) if mass else 0.0,
        stable_rank=_ratio(float(squared.sum()), float(squared[0])) if mass else 0.0,
        spectral_norm=_scalar(s[0] * scale),
        condition_number=float(s[0] / s[-1]) if s[-1] > s[0] * large * torch.finfo(torch.float32).eps else None,
        sv_entropy_gap=math.log(small) - h - h_offset,
        renyi2_entropy_gap=math.log(small) - h2 - h2_offset,
        sigma_mp_sq=_ratio(sigma_sq * scale * scale, 1),
        mp_lambda_minus=_ratio(lower * scale * scale, 1),
        mp_lambda_plus=_ratio(upper * scale * scale, 1),
        fraction_above_mp_edge=float((squared > upper).double().mean()),
    )
    return out


_SPECIAL_ROLES = {"embed", "embedding", "lm_head", "norm_1d", "q_norm_k_norm", "moe_router", "router", "gate_1d"}


def _step_terms(before: Tensor, after: Tensor, state: Mapping[str, Any]) -> dict[str, float]:
    old = _local_tensor(before).to(device="cpu", dtype=torch.float64)
    new = _local_tensor(after).to(device="cpu", dtype=torch.float64)
    finite = old.isfinite() & new.isfinite()
    # Mask both snapshots identically so norms and the dot product share coordinates.
    a, b = old[finite], new[finite]
    terms = {
        "count": a.numel(),
        "invalid": old.numel() - a.numel(),
        "before_sq": float(a.square().sum()),
        "after_sq": float(b.square().sum()),
        "delta_sq": float((b - a).square().sum()),
        "dot": float((a * b).sum()),
        "m_sq": 0.0,
        "v_sum": 0.0,
        "moment_count": 0,
        "invalid_moments": 0,
    }
    m, v = state.get("exp_avg"), state.get("exp_avg_sq")
    if isinstance(m, Tensor) and isinstance(v, Tensor):
        m = _local_tensor(m).to(device="cpu", dtype=torch.float64)
        v = _local_tensor(v).to(device="cpu", dtype=torch.float64)
        if m.shape == old.shape and v.shape == old.shape:
            valid = finite & m.isfinite() & v.isfinite() & (v >= 0)
            terms.update(
                m_sq=float(m[valid].square().sum()),
                v_sum=float(v[valid].sum()),
                moment_count=int(valid.sum()),
                invalid_moments=int((finite & ~valid).sum()),
            )
    return terms


def _role_result(terms: dict[str, float], lr: float | None) -> dict[str, Any]:
    n = int(terms.get("count", 0))
    nm = int(terms.get("moment_count", 0))
    before_sq, after_sq = terms.get("before_sq", 0.0), terms.get("after_sq", 0.0)
    delta_sq = terms.get("delta_sq", 0.0)

    def rms(total: float, count: int) -> float | None:
        mean = _ratio(total, count)
        return math.sqrt(mean) if mean is not None else None

    weight_rms = rms(before_sq, n)
    update_rms = rms(delta_sq, n)
    cosine = _ratio(terms.get("dot", 0.0), math.sqrt(before_sq) * math.sqrt(after_sq))
    angle = None if cosine is None else math.acos(max(-1.0, min(1.0, cosine)))
    if angle is not None and delta_sq == 0:
        angle = 0.0
    m_rms = rms(terms.get("m_sq", 0.0), nm)
    sqrt_v_rms = rms(terms.get("v_sum", 0.0), nm)
    return {
        "numel": n + int(terms.get("invalid", 0)),
        "valid_elements": n,
        "nonfinite_elements": int(terms.get("invalid", 0)),
        "weight_rms": weight_rms,
        "update_rms": update_rms,
        "relative_step_u": _ratio(math.sqrt(delta_sq), math.sqrt(before_sq)),
        "analytic_elr": _ratio(lr, before_sq) if lr is not None else None,
        "rotation_angle_rad": angle,
        "m_rms": m_rms,
        "sqrt_v_rms": sqrt_v_rms,
        "m_to_sqrt_v_ratio": _ratio(m_rms, sqrt_v_rms) if m_rms is not None and sqrt_v_rms is not None else None,
        "moment_elements": nm,
        "invalid_moment_elements": int(terms.get("invalid_moments", 0)),
    }


def _optimizer_moments(optimizer: Any) -> dict:
    """Map optimizer state keyed by proxy parameters back to original matrix rows."""
    states: dict[Any, Any] = {}
    for child in getattr(optimizer, "optimizers", [optimizer]):
        states.update(getattr(child, "state", {}))
        if not hasattr(child, "layout") or not hasattr(child, "optimizer"):
            continue
        slices: dict[tuple[Tensor, str], list[tuple[int, int, Tensor]]] = {}
        for proxy, parts in child.layout:
            state = child.optimizer.state.get(proxy, {})
            offset = 0
            for param, start, end in parts:
                width = end - start
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = state.get(key)
                    if isinstance(moment, Tensor) and moment.shape == proxy.shape:
                        block = _local_tensor(moment[offset : offset + width]).cpu()
                        slices.setdefault((param, key), []).append((start, end, block))
                offset += width
        for (param, key), pieces in slices.items():
            pieces.sort(key=lambda piece: piece[0])
            if (
                pieces[0][0] == 0
                and pieces[-1][1] == param.shape[0]
                and all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
            ):
                states.setdefault(param, {})[key] = torch.cat([piece[2] for piece in pieces])
    return states


@torch.no_grad()
def compute_role_step_dynamics(
    weights_before: dict[str, Tensor],
    weights_after: dict[str, Tensor],
    *,
    lr: float | None,
    role_map: dict[str, list[tuple[str, Tensor]]],
    optimizer: Any = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate coordinate-level sums before computing per-role norms and angles."""
    # Snapshots are often detached clones. Only the live role map preserves
    # parameter identity across tied aliases and keys into optimizer.state.
    live = dict(weights_after)
    by_id: dict[int, set[str]] = {}
    for role, items in role_map.items():
        for name, param in items:
            live[name] = param
            by_id.setdefault(id(param), set()).add(role)
    groups = {
        "total",
        "matrix",
        "non_matrix",
        "embed",
        "lm_head",
        "norm_1d",
        "q_norm_k_norm",
        "moe_router",
        "gate_1d",
    } | set(role_map)
    sums: dict[str, dict[str, float]] = {role: {} for role in sorted(groups)}
    states = _optimizer_moments(optimizer)
    seen = set()
    for name, new in weights_after.items():
        old = weights_before.get(name)
        param = live[name]
        if old is None or id(param) in seen or _local_tensor(old).shape != _local_tensor(new).shape:
            continue
        seen.add(id(param))
        membership = by_id.get(id(param), set()).copy()
        if "embedding" in membership:
            membership.add("embed")
        if "router" in membership:
            membership.add("moe_router")
        membership.discard("matrix")
        non_matrix = new.ndim < 2 or bool(membership & (_SPECIAL_ROLES | {"non_matrix"}))
        membership.update(("total", "non_matrix" if non_matrix else "matrix"))
        terms = _reduce_parameter_terms(_step_terms(old, new, states.get(param, {})), param)
        for role in membership:
            totals = sums[role]
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.0) + value
    return {role: _role_result(totals, lr) for role, totals in sums.items()}


def _cpu_double(value: Tensor | Sequence[float]) -> Tensor:
    if isinstance(value, Tensor):
        return _local_tensor(value.detach()).to(device="cpu", dtype=torch.float64)
    return torch.as_tensor(value, dtype=torch.float64, device="cpu")


def _scalar(value: Tensor) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def compute_moe_load_health(
    expert_counts: Tensor | Sequence[float],
    *,
    num_experts: int | None = None,
    cumulative_counts: Tensor | Sequence[float] | None = None,
    min_exposure_per_expert: float = 5.0,
) -> dict[str, Any]:
    """Measure routing imbalance and distinguish idle experts from persistent inactivity."""
    counts = _cpu_double(expert_counts).reshape(-1)
    experts = counts.numel()
    cum = counts if cumulative_counts is None else _cpu_double(cumulative_counts).reshape(-1)
    valid = bool(torch.isfinite(counts).all() and (counts >= 0).all())
    valid = valid and (num_experts is None or num_experts == experts)
    valid_cum = (
        valid and cum.numel() == experts and experts > 0 and bool(torch.isfinite(cum).all() and (cum >= 0).all())
    )
    total = _scalar(cum.sum()) if valid_cum else None
    sufficient = (
        total is not None
        and math.isfinite(min_exposure_per_expert)
        and min_exposure_per_expert >= 0
        and total >= min_exposure_per_expert * experts
    )
    report = {
        "moe_counts_valid": valid,
        "total_assignments": total,
        "moe_max_vio": None,
        "moe_min_vio": None,
        "moe_load_cv": None,
        "moe_load_gini": None,
        "moe_routing_entropy": None,
        "moe_normalized_entropy": None,
        "moe_microbatch_idle_frac": float((counts == 0).double().mean()) if valid and experts else None,
        "moe_exposure_sufficient": sufficient,
        "moe_persistent_dead_frac": float((cum == 0).double().mean()) if sufficient else None,
    }
    if not valid or not experts or counts.max() == 0:
        return report
    scaled = counts / counts.max()
    probs = scaled / scaled.sum()
    positive = probs[probs > 0]
    entropy = -float((positive * positive.log()).sum())
    # Sorted ranks compute the pairwise absolute differences in O(E log E).
    ranks = torch.arange(1, experts + 1, dtype=torch.float64)
    gini = float(((2 * ranks - experts - 1) * probs.sort().values).sum()) / experts
    report.update(
        moe_max_vio=float(probs.max() * experts - 1),
        moe_min_vio=float(1 - probs.min() * experts),
        moe_load_cv=float(scaled.std(unbiased=False) / scaled.mean()),
        moe_load_gini=max(gini, 0.0),
        moe_routing_entropy=entropy,
        moe_normalized_entropy=entropy / math.log(experts) if experts > 1 else None,
    )
    return report


def _estimate_a_log_horizon(a_log_min: float, dt_bias: float = -6.9) -> float:
    """Estimate maximum decay horizon (in tokens) for K3-style exp(-exp(A_log) * softplus(dt_bias))."""
    dt = math.log1p(math.exp(dt_bias))
    rate = math.exp(max(min(float(a_log_min), 20.0), -20.0)) * dt
    return 1.0 / max(-math.expm1(-rate), 1e-12)


def compute_linear_recurrence_health(
    *,
    state: Tensor | None = None,
    decay: Tensor | None = None,
    log_decay: Tensor | None = None,
    beta: Tensor | None = None,
    a_log: Tensor | None = None,
    chunk_size: int = 16,
) -> dict[str, Any]:
    """Summarize finite local state, gates and decay observations."""
    report: dict[str, Any] = {}
    finite = {}
    for name, value in (("state", state), ("decay", decay), ("log_decay", log_decay), ("beta", beta), ("a_log", a_log)):
        values = _local_tensor(value).cpu().reshape(-1) if value is not None else torch.empty(0)
        if values.dtype != torch.float64:
            values = values.float()
        mask = torch.isfinite(values)
        report[name + "_nonfinite_count"] = int((~mask).sum())
        finite[name] = values[mask]

    x, d, b = finite["state"].double(), finite["decay"], finite["beta"]
    state_absmax = float(x.abs().max()) if x.numel() else None
    # Normalize first so squaring a large finite state cannot overflow the RMS.
    scaled_norm = float((x / state_absmax).norm()) if state_absmax else 0.0
    fro = scaled_norm * state_absmax if state_absmax is not None else None
    largest = _scalar(finite["a_log"].max()) if finite["a_log"].numel() else None
    smallest = _scalar(finite["a_log"].min()) if finite["a_log"].numel() else None
    horizon = _estimate_a_log_horizon(smallest) if smallest is not None else None
    report.update(
        state_fro=fro if fro is not None and math.isfinite(fro) else None,
        state_fro_overflow=fro is not None and not math.isfinite(fro),
        state_rms=min(1.0, scaled_norm / math.sqrt(x.numel())) * state_absmax if state_absmax is not None else None,
        state_absmax=state_absmax,
        decay_mean=_scalar(d.double().mean()) if d.numel() else None,
        decay_near_one_frac=float((d > 0.999).double().mean()) if d.numel() else None,
        decay_near_zero_frac=float((d < 1e-4).double().mean()) if d.numel() else None,
        beta_mean=_scalar(b.double().mean()) if b.numel() else None,
        beta_max=_scalar(b.max()) if b.numel() else None,
        beta_near_limit_frac=float((b >= 1.95).double().mean()) if b.numel() else None,
        a_log_max=largest,
        a_log_min=smallest,
        a_log_horizon_max=horizon,
        kda_safe_gate_overflow_risk=bool(
            finite["log_decay"].numel() and finite["log_decay"].min() * chunk_size < -80.0
        ),
    )
    return report


def compute_rlvr_internal_medicine(
    logp_train: Tensor,
    logp_rollout: Tensor,
    rewards: Tensor,
    *,
    completion_mask: Tensor | None = None,
    group_size: int | None = None,
    k_eval: int | None = None,
    truncated_flags: Tensor | None = None,
    repetition_flags: Tensor | None = None,
    router_match_mask: Tensor | None = None,
) -> dict[str, Any]:
    """Compare aligned completion log probabilities and measure grouped reward outcomes."""
    train, rollout = _cpu_double(logp_train), _cpu_double(logp_rollout)
    aligned = train.shape == rollout.shape and train.ndim in (1, 2)
    if completion_mask is not None:
        aligned = aligned and completion_mask.shape == train.shape
    valid = torch.zeros_like(train, dtype=torch.bool)
    if aligned:
        valid = torch.isfinite(train) & torch.isfinite(rollout)
        if completion_mask is not None:
            mask = _cpu_double(completion_mask)
            valid &= torch.isfinite(mask) & (mask != 0)
    train = train[valid]
    rollout = rollout[valid] if aligned else rollout.reshape(-1)[:0]
    n = train.numel()
    report: dict[str, Any] = dict.fromkeys(
        (
            "importance_ess",
            "importance_ess_ratio",
            "importance_ratio_mean",
            "importance_ratio_p95",
            "importance_ratio_max",
            "rollout_train_kl",
            "rollout_train_kl_k3",
            "max_prob_diff",
            "ppl_ratio",
            "zero_variance_group_fraction",
            "pass_at_k",
            "pass_pow_k",
        )
    )
    report.update(valid_completion_tokens=n, logp_shapes_aligned=aligned)
    if n:
        delta = train - rollout
        centered = delta - delta.max()
        log_sum = torch.logsumexp(centered, dim=0)
        ess = (2 * log_sum - (2 * centered).logsumexp(0)).exp().clamp(1, n)
        ratio = delta.exp()
        report.update(
            importance_ess=_scalar(ess),
            importance_ess_ratio=_scalar(ess / n),
            importance_ratio_mean=_scalar((log_sum + delta.max() - math.log(n)).exp()),
            importance_ratio_p95=_scalar(ratio.quantile(0.95)),
            importance_ratio_max=_scalar(ratio.max()),
            rollout_train_kl=_scalar(-delta.mean()),
            rollout_train_kl_k3=_scalar((delta.expm1() - delta).mean()),
            max_prob_diff=_scalar((rollout.exp() - train.exp()).abs().max()),
            ppl_ratio=_scalar((-delta.mean()).exp()),
        )
    report["logp_metrics_finite"] = bool(
        n
        and all(
            report[key] is not None
            for key in (
                "rollout_train_kl",
                "rollout_train_kl_k3",
                "max_prob_diff",
                "ppl_ratio",
            )
        )
    )

    reward = _cpu_double(rewards)
    finite_rewards = reward[torch.isfinite(reward)]
    report["reward_nonfinite_count"] = reward.numel() - finite_rewards.numel()
    report["reward_std"] = _scalar(finite_rewards.std(unbiased=False)) if finite_rewards.numel() else None
    width = reward.shape[-1] if reward.ndim == 2 else group_size
    if isinstance(width, int) and width > 0 and reward.numel() and reward.numel() % width == 0:
        groups = reward.reshape(-1, width)
        groups = groups[torch.isfinite(groups).all(-1)]
        if len(groups):
            report["zero_variance_group_fraction"] = float((groups == groups[:, :1]).all(-1).double().mean())
            if isinstance(k_eval, int) and 1 <= k_eval <= width and bool(((groups == 0) | (groups == 1)).all()):
                denom = math.comb(width, k_eval)
                successes = groups.sum(-1).long().tolist()
                report["pass_at_k"] = sum((denom - math.comb(width - c, k_eval)) / denom for c in successes) / len(
                    successes
                )
                report["pass_pow_k"] = sum(math.comb(c, k_eval) / denom for c in successes) / len(successes)
    for key, flags in (
        ("truncation_rate", truncated_flags),
        ("repetition_rate", repetition_flags),
        ("router_replay_agreement", router_match_mask),
    ):
        report[key] = None
        if flags is not None:
            values = _cpu_double(flags)
            if key == "router_replay_agreement" and values.shape == valid.shape:
                values = values[valid]
            values = values[torch.isfinite(values)]
            if values.numel():
                report[key] = float((values != 0).double().mean())
    return report
