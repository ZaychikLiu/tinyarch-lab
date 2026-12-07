"""Width/depth parameterization and measured coordinate checks.

The readout is untied: a shared embedding/readout cannot simultaneously have
O(1) embedding initialization and O(1/width) readout initialization. Depth
scaling acts on residual outputs, preserving the existing recurrence policy.
Coordinate checks report measured slopes, never manufacture a passing verdict.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from ..models.registry import build_model, get_preset
from ..optim.optimizers import (
    KLPSGD,
    SOAP,
    SSO,
    SUPPORTED_OPTIMIZERS,
    Anvil,
    ConicLiftingOptimizer,
    Dion,
    Echelon,
    FeatureNewtonMuon,
    GaLoreOptimizer,
    HybridOptimizer,
    HyperballOptimizer,
    Muon,
    MuonC,
    MuonH,
    MuonR,
    MuonSODA,
    NewtonMuon,
    Pion,
    PolarAdamW,
    PSGDKron,
    RowSpectralMuon,
    ScheduledMuon,
    ScheduleFreeAdamW,
    Scion,
    Shampoo,
    SpectralSphereMuon,
    StiefelMuon,
    StreamingMuon,
    Toner,
    TransportMuon,
    build_optimizer,
)
from ..optim.parity import check_chunk_vs_recurrent_parity

_MATRIX_ONLY_OPTIMIZERS = (
    Muon,
    MuonC,
    Anvil,
    StreamingMuon,
    HyperballOptimizer,
    PSGDKron,
    Shampoo,
    NewtonMuon,
    SOAP,
    Dion,
    SSO,
    GaLoreOptimizer,
    ScheduledMuon,
    TransportMuon,
    MuonR,
    MuonH,
    Pion,
    PolarAdamW,
    Scion,
    Echelon,
    StiefelMuon,
    Toner,
    MuonSODA,
    KLPSGD,
    FeatureNewtonMuon,
    ConicLiftingOptimizer,
    SpectralSphereMuon,
    RowSpectralMuon,
)
_PRE_SCALED_SPECTRAL_OPTIMIZERS = (
    Muon,
    MuonC,
    Anvil,
    StreamingMuon,
    PSGDKron,
    Shampoo,
    NewtonMuon,
    RowSpectralMuon,
    MuonSODA,
    FeatureNewtonMuon,
    KLPSGD,
    Toner,
)
_UNIT_SPECTRAL_REFERENCE_OPTIMIZERS = (
    ScheduledMuon,
    TransportMuon,
    Dion,
    Echelon,
    PolarAdamW,
    SSO,
    ConicLiftingOptimizer,
)
_DIRECT_SPECTRAL_REFERENCE_OPTIMIZERS = (Scion, MuonR, MuonH, Pion, HyperballOptimizer, StiefelMuon, SpectralSphereMuon)


def _apply_parameterized_mup(
    model: nn.Module,
    *,
    base_width: int,
    base_depth: int,
    base_lr: float,
    optimizer_name: str,
    weight_decay: float,
    alpha_depth: float,
    base_eps: float | None,
    initialize_experts: Callable[[], None] | None = None,
) -> tuple[nn.Module, Optimizer]:
    if (
        not all(math.isfinite(v) for v in (base_width, base_depth, base_lr, weight_decay, alpha_depth))
        or isinstance(base_width, bool)
        or isinstance(base_depth, bool)
        or base_width <= 0
        or base_depth < 1
        or base_lr <= 0
        or weight_decay < 0
        or not 0.5 <= alpha_depth <= 1.0
    ):
        raise ValueError("Invalid muP/CompleteP hyperparameters")
    if base_eps is not None and (not math.isfinite(base_eps) or base_eps <= 0):
        raise ValueError("base_eps must be finite and positive")
    supported = SUPPORTED_OPTIMIZERS
    if optimizer_name not in supported:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    width, depth = model.config.d_model, model.config.n_layers
    if model.lm_head.weight is model.token_embedding.weight:
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config = model.config.with_updates(tie_embeddings=False, mup_enabled=True, mup_base_width=base_width)
    roles = model.parameter_groups_by_role()
    with torch.no_grad():
        for p in roles["embedding"]:
            nn.init.normal_(p, std=0.25)
        for p in roles["matrix_muon"]:
            if p.ndim == 2:
                nn.init.normal_(p, std=p.shape[1] ** -0.5)
        for p in roles["lm_head"]:
            nn.init.normal_(p, std=math.sqrt(base_width) / width)
    if not hasattr(model.loop, "_mup_original_residual_scale"):
        model.loop._mup_original_residual_scale = model.loop.residual_scale
    depth_ratio = depth / base_depth
    res_mult = (base_depth / depth) ** alpha_depth
    model.loop.residual_scale = model.loop._mup_original_residual_scale * res_mult
    if initialize_experts is not None:
        initialize_experts()
    optimizer = build_optimizer(
        model, name=optimizer_name, lr=base_lr, weight_decay=weight_decay, scale_mode="spectral_mup"
    )
    role_by_id = {id(p): role for role, params in roles.items() for p in params}
    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    # Convolution kernels are not hidden 2D linear matrices; keep them on AdamW.
    if isinstance(optimizer, HybridOptimizer):
        nonmatrix = []
        for child in list(children):
            if isinstance(child, _MATRIX_ONLY_OPTIMIZERS) and not isinstance(child, MuonH):
                for group in child.param_groups:
                    moved = [p for p in group["params"] if p.ndim != 2]
                    nonmatrix.extend(moved)
                    for p in moved:
                        child.state.pop(p, None)
                    group["params"] = [p for p in group["params"] if p.ndim == 2]
        if nonmatrix:
            children.append(torch.optim.AdamW(nonmatrix, lr=base_lr, weight_decay=weight_decay))
    depth_lr_mult = depth_ratio ** (alpha_depth - 1.0) if base_eps is not None else 1.0
    # Separate shapes because spectral scaling depends on both matrix dimensions.
    for child in children:
        groups = []
        for original in child.param_groups:
            for p in original["params"]:
                role = role_by_id.get(id(p), original.get("role", "unclassified"))
                group = {**original, "params": [p], "role": role}
                lr, decay = base_lr, original["weight_decay"]
                if (role in {"norm_1d", "gate_1d", "memory_no_wd"} or p.ndim < 2) and not getattr(
                    p, "_tinyarch_allow_wd", False
                ):
                    decay = 0.0
                    if base_eps is not None and role in {"norm_1d", "gate_1d", "router"}:
                        lr *= depth_lr_mult
                elif role in {"norm_1d", "norm_1d_wd"} and getattr(p, "_tinyarch_allow_wd", False):
                    if base_eps is not None:
                        lr *= depth_lr_mult
                elif role in {"matrix_muon", "lm_head", "router"}:
                    # 2D router/gate projections have width fan-in and scale LR as 1/width under Adam.
                    lr *= base_width / width
                    if role in {"matrix_muon", "router"}:
                        lr *= depth_lr_mult
                    decay *= math.sqrt(width / base_width)
                if isinstance(child, _PRE_SCALED_SPECTRAL_OPTIMIZERS) and group.get("mode") != "adam":
                    ratio = p.shape[0] / p.reshape(p.shape[0], -1).shape[1]
                    # These optimizers already multiply by sqrt(max(1, ratio)) under spectral_mup.
                    lr = base_lr * depth_lr_mult * math.sqrt(ratio / max(1.0, ratio))
                    decay = original["weight_decay"]
                elif isinstance(child, _UNIT_SPECTRAL_REFERENCE_OPTIMIZERS):
                    ratio = p.shape[0] / p.reshape(p.shape[0], -1).shape[1]
                    # Unit spectral-norm references need the full sqrt(out/in) width-transfer factor.
                    lr = base_lr * depth_lr_mult * math.sqrt(ratio)
                    decay = original["weight_decay"]
                elif isinstance(child, _DIRECT_SPECTRAL_REFERENCE_OPTIMIZERS):
                    if not isinstance(child, MuonH) or original.get("group_type") == "muonh":
                        # Scion applies sqrt(out/in) internally; MuonR/Pion/Hyperball/MuonH matrix groups keep O(1) LR.
                        lr = base_lr * depth_lr_mult
                        decay = 0.0
                    elif original.get("group_type") == "adamh":
                        # _hyperball_step scales updates by R = ||W_head||_F ~ 1/width via initialization.
                        lr = base_lr
                        decay = 0.0
                _NON_ADAM_EPS_OPTIMIZERS = (
                    Pion,
                    StreamingMuon,
                    Shampoo,
                    PSGDKron,
                    HyperballOptimizer,
                    SSO,
                    Anvil,
                    Muon,
                    MuonR,
                )
                if (
                    base_eps is not None
                    and "eps" in group
                    and not isinstance(child, _NON_ADAM_EPS_OPTIMIZERS)
                    and not (isinstance(child, MuonH) and original.get("group_type") == "muonh")
                ):
                    if role == "matrix_muon":
                        group["eps"] = max(1e-12, base_eps * res_mult * (base_width / width))
                    elif role in {"norm_1d", "norm_1d_wd", "gate_1d", "router"}:
                        group["eps"] = max(1e-12, base_eps * res_mult)
                    else:
                        group["eps"] = base_eps
                group.update(lr=lr, weight_decay=decay)
                groups.append(group)
        child.param_groups[:] = groups
    return model, optimizer


def apply_mup_scaling(
    model: nn.Module,
    base_width: int = 128,
    base_lr: float = 1e-3,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.01,
) -> tuple[nn.Module, Optimizer]:
    """Reinitialize a ModularLM and construct role-safe width-scaled groups.

    This MUST precede training. Tied readouts are explicitly untied. Router and
    gate initializers are retained, since zero gates carry architectural meaning.
    The returned hybrid optimizers expose the repository's optimizer facade.
    """
    return _apply_parameterized_mup(
        model,
        base_width=base_width,
        base_depth=1,
        base_lr=base_lr,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        alpha_depth=0.5,
        base_eps=None,
    )


def apply_completep_scaling(
    model: nn.Module,
    base_width: int = 128,
    base_depth: int = 1,
    base_lr: float = 1e-3,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.01,
    *,
    alpha_depth: float = 1.0,
    base_eps: float = 1e-8,
) -> tuple[nn.Module, Optimizer]:
    """Reinitialize a ModularLM under CompleteP width+depth scaling (arXiv:2505.01618).

    Scales residual branches by ``(base_depth / depth) ** alpha_depth`` (default 1/L),
    block-internal learning rates by ``(depth / base_depth) ** (alpha_depth - 1)``,
    and AdamW ``eps`` inside residual blocks to prevent underflow-dominated steps.
    For checkpoint restoration, apply the same scaling arguments to the freshly
    constructed model before loading model and optimizer state. The residual
    multiplier is a Python attribute, so a weights-only restore cannot recover it.
    """
    return _apply_parameterized_mup(
        model,
        base_width=base_width,
        base_depth=base_depth,
        base_lr=base_lr,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        alpha_depth=alpha_depth,
        base_eps=base_eps,
    )


def _slope(widths: tuple[int, ...], values: list[float]) -> float | None:
    if any(v <= 0 for v in values):
        return None
    x, y = [math.log(w) for w in widths], [math.log(v) for v in values]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def run_coordinate_check(
    preset: str = "dense_gqa",
    widths: tuple[int, ...] = (64, 128, 256, 512),
    steps: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare SP and μP on identical deterministic tokens and probe inputs.

    Activations are captured BEFORE final normalization; measuring normalized
    activations would trivially make every width look stable. Slopes are ordinary
    least-squares log(metric) versus log(width), with zero differences undefined.
    """
    from ..models.mixers.linear import LINEAR_MIXER_TYPES

    if steps < 1 or len(widths) < 2 or len(set(widths)) != len(widths):
        raise ValueError("Require positive steps and at least two distinct widths")
    if any(w < 16 or w % 8 for w in widths):
        raise ValueError("Widths must be multiples of 8 and at least 16")
    base = get_preset(preset)
    metrics = ("act_rms", "delta_h_rms", "logit_rms", "final_loss")
    results: dict[str, Any] = {}
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator().manual_seed(seed)
            tokens = torch.randint(base.vocab_size, (steps + 1, 2, 33), generator=generator)
            # A predictable transition makes feature learning observable at tiny budgets.
            for t in range(1, 33):
                tokens[:, :, t] = (tokens[:, :, t - 1] + 1) % base.vocab_size
            for scheme in ("SP", "muP"):
                rows = []
                for width in widths:
                    torch.manual_seed(seed)
                    config = base.with_updates(
                        d_model=width,
                        n_heads=4,
                        n_kv_heads=base.n_kv_heads,
                        head_dim=width // 4,
                        d_ff=max(16, round(2.75 * width / 16) * 16),
                        seq_len=32,
                        tie_embeddings=False,
                        dropout=0.0,
                        kv_lora_rank=max(8, width // 4),
                        q_lora_rank=max(8, width // 2),
                        rope_head_dim=min(16, width // 4),
                        mup_enabled=False,
                    )
                    model = build_model(config)
                    if scheme == "muP":
                        model, optimizer = apply_mup_scaling(model)
                    else:
                        with torch.no_grad():
                            nn.init.normal_(model.token_embedding.weight, std=0.25)
                            nn.init.normal_(model.lm_head.weight, std=width**-0.5)
                            for p in model.parameter_groups_by_role()["matrix_muon"]:
                                if p.ndim == 2:
                                    nn.init.normal_(p, std=p.shape[1] ** -0.5)
                        optimizer = build_optimizer(model, name="adamw", lr=1e-3)
                        for group in optimizer.param_groups:
                            if group.get("role") in {"norm_1d", "gate_1d", "memory_no_wd"}:
                                group["weight_decay"] = 0.0
                    applicable = bool(
                        set(LINEAR_MIXER_TYPES).intersection(config.resolved_layer_mixers())
                    ) or config.family in {"linear", "hybrid"}
                    parity: dict[str, Any] = {"skipped": True, "reason": "No linear/recurrent mixer configured"}
                    if applicable:
                        parity = check_chunk_vs_recurrent_parity(model, tokens[-1, :, :-1])
                        error = float(parity["max_abs_diff"])
                        if not parity["finite"] or not math.isfinite(error) or error >= 1e-4:
                            raise FloatingPointError(
                                f"FP32 parity failed before coordinate training: {scheme}, "
                                f"width={width}, max_abs_diff={error}"
                            )
                        parity["passed"] = True
                        parity["threshold"] = 1e-4
                    captured: list[Tensor] = []
                    handle = model.final_norm.register_forward_pre_hook(
                        lambda module, args, _cap=captured: _cap.append(args[0].detach().clone())
                    )
                    probe = tokens[-1]
                    try:
                        model.eval()
                        with torch.no_grad():
                            model(probe[:, :-1])
                            initial = captured[-1]
                        captured.clear()
                        handle.remove()
                        model.train()
                        for step in range(steps):
                            batch = tokens[step]
                            optimizer.zero_grad(set_to_none=True)
                            output = model(batch[:, :-1], batch[:, 1:])
                            output["loss"].backward()
                            optimizer.step()
                            model.update_moe_biases()
                        handle = model.final_norm.register_forward_pre_hook(
                            lambda module, args, _cap=captured: _cap.append(args[0].detach().clone())
                        )
                        model.eval()
                        with torch.no_grad():
                            output = model(probe[:, :-1], probe[:, 1:])
                            hidden = captured[-1]
                            row: dict[str, Any] = {
                                "width": width,
                                "config_fingerprint": model.config.fingerprint,
                                "parity_preflight": parity,
                                "act_rms": float(hidden.float().square().mean().sqrt()),
                                "delta_h_rms": float((hidden - initial).float().square().mean().sqrt()),
                                "logit_rms": float(output["logits"].float().square().mean().sqrt()),
                                "final_loss": float(output["ce_loss"]),
                            }
                            if not all(math.isfinite(float(row[key])) for key in metrics):
                                raise FloatingPointError(f"Nonfinite coordinate check: {scheme}, width={width}")
                            rows.append(row)
                    finally:
                        handle.remove()
                results[scheme] = {
                    "widths": rows,
                    "slopes": {metric: _slope(widths, [float(row[metric]) for row in rows]) for metric in metrics},
                }
    finally:
        torch.set_num_threads(old_threads)
    comparisons = {}
    for metric in metrics:
        sp, mup = results["SP"]["slopes"][metric], results["muP"]["slopes"][metric]
        comparisons[metric] = {
            "mup_flatter": None if sp is None or mup is None else abs(mup) < abs(sp),
            "mup_near_constant": None if mup is None else abs(mup) < 0.25,
        }
    return {
        "preset": preset,
        "steps": steps,
        "seed": seed,
        "base_width": 128,
        "parameterizations": results,
        "comparison": comparisons,
        "measurement": "pre-final-norm hidden on a fixed held-out probe; untied readout",
        "scope": "Small synthetic diagnostic; slope checks are empirical, not guarantees.",
    }


def verify_hp_transfer_grid(
    preset: str = "dense_gqa",
    widths: tuple[int, ...] = (64, 128, 256),
    depths: tuple[int, ...] = (2,),
    lrs: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2),
    *,
    parameterization: str = "mup",
    optimizer_name: str = "adamw",
    steps: int = 8,
    seed: int = 42,
    base_width: int | None = None,
    base_depth: int | None = None,
    alpha_depth: float = 1.0,
) -> dict[str, Any]:
    """Sweep base learning rates across width x depth scales to verify HP transfer."""
    scheme = parameterization.lower()
    if scheme not in {"sp", "mup", "completep"}:
        raise ValueError("parameterization must be 'sp', 'mup', or 'completep'")
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    if isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not widths or any(isinstance(w, bool) or w < 16 or w % 8 for w in widths):
        raise ValueError("widths must be nonempty multiples of 8 >= 16")
    if not depths or any(isinstance(d, bool) or d < 1 for d in depths):
        raise ValueError("depths must be nonempty positive integers")
    if len(set(widths)) != len(widths) or len(set(depths)) != len(depths):
        raise ValueError("Grid widths and depths must be distinct within each axis")
    if len(widths) * len(depths) < 2:
        raise ValueError("At least two (depth, width) cells are required to test transfer")
    if (
        len(lrs) < 2
        or len(set(lrs)) != len(lrs)
        or any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in lrs)
    ):
        raise ValueError("lrs must contain at least two distinct positive finite learning rates")

    b_width = widths[0] if base_width is None else base_width
    b_depth = depths[0] if base_depth is None else base_depth
    if isinstance(b_width, bool) or b_width <= 0 or isinstance(b_depth, bool) or b_depth < 1:
        raise ValueError("base_width and base_depth must be positive integers")
    base = get_preset(preset)
    n_kv_heads = (
        base.n_kv_heads if base.n_kv_heads <= 4 and 4 % base.n_kv_heads == 0 else (4 if base.mixer == "mha" else 2)
    )
    grid_rows: list[dict[str, Any]] = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator().manual_seed(seed)
            tokens = torch.randint(base.vocab_size, (steps + 1, 2, 33), generator=generator)
            for t in range(1, 33):
                tokens[:, :, t] = (tokens[:, :, t - 1] + 1) % base.vocab_size
            probe = tokens[-1]
            for depth in depths:
                for width in widths:
                    config = base.with_updates(
                        d_model=width,
                        n_layers=depth,
                        n_heads=4,
                        n_kv_heads=n_kv_heads,
                        head_dim=width // 4,
                        d_ff=max(16, round(2.75 * width / 16) * 16),
                        seq_len=32,
                        tie_embeddings=False,
                        dropout=0.0,
                        kv_lora_rank=max(8, width // 4),
                        q_lora_rank=max(8, width // 2),
                        rope_head_dim=min(16, width // 4),
                        mup_enabled=False,
                    )
                    lr_results: list[dict[str, Any]] = []
                    for lr in lrs:
                        torch.manual_seed(seed)
                        model = build_model(config)
                        if scheme == "completep":
                            model, optimizer = apply_completep_scaling(
                                model,
                                base_width=b_width,
                                base_depth=b_depth,
                                base_lr=lr,
                                optimizer_name=optimizer_name,
                                alpha_depth=alpha_depth,
                            )
                        elif scheme == "mup":
                            model, optimizer = apply_mup_scaling(
                                model,
                                base_width=b_width,
                                base_lr=lr,
                                optimizer_name=optimizer_name,
                            )
                        else:
                            with torch.no_grad():
                                nn.init.normal_(model.token_embedding.weight, std=0.25)
                                nn.init.normal_(model.lm_head.weight, std=width**-0.5)
                                for p in model.parameter_groups_by_role()["matrix_muon"]:
                                    if p.ndim == 2:
                                        nn.init.normal_(p, std=p.shape[1] ** -0.5)
                            optimizer = build_optimizer(model, name=optimizer_name, lr=lr)
                        model.train()
                        for step_idx in range(steps):
                            batch = tokens[step_idx]
                            optimizer.zero_grad(set_to_none=True)
                            out = model(batch[:, :-1], batch[:, 1:])
                            out["loss"].backward()
                            optimizer.step()
                            model.update_moe_biases()
                        for child in optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]:
                            if isinstance(child, ScheduleFreeAdamW):
                                child.eval()
                        model.eval()
                        with torch.no_grad():
                            eval_out = model(probe[:, :-1], probe[:, 1:])
                            final_loss = float(eval_out["ce_loss"])
                        finite = math.isfinite(final_loss)
                        lr_results.append({"lr": float(lr), "final_loss": final_loss, "finite": finite})
                    finite_rows = [r for r in lr_results if r["finite"]]
                    best = min(finite_rows, key=lambda r: r["final_loss"]) if finite_rows else None
                    grid_rows.append(
                        {
                            "depth": depth,
                            "width": width,
                            "results": lr_results,
                            "best_lr": None if best is None else best["lr"],
                            "best_loss": None if best is None else best["final_loss"],
                        }
                    )
    finally:
        torch.set_num_threads(old_threads)

    best_lrs = [row["best_lr"] for row in grid_rows]
    all_finite = all(lr is not None for lr in best_lrs)
    exact_lr_transfer = all_finite and len(set(best_lrs)) == 1
    if all_finite:
        ref_lr = best_lrs[0]
        max_log2_lr_shift = max(abs(math.log2(lr / ref_lr)) for lr in best_lrs)
    else:
        max_log2_lr_shift = float("inf")
    ordered_lrs = sorted(set(float(x) for x in lrs))
    max_step = max((math.log2(b / a) for a, b in zip(ordered_lrs, ordered_lrs[1:])), default=0.0)
    within_one_grid_step = all_finite and max_log2_lr_shift <= max_step + 1e-9
    return {
        "preset": preset,
        "parameterization": scheme,
        "optimizer": optimizer_name,
        "widths": tuple(widths),
        "depths": tuple(depths),
        "lrs": tuple(float(x) for x in lrs),
        "base_width": b_width,
        "base_depth": b_depth,
        "steps": steps,
        "grid": grid_rows,
        "best_lrs": best_lrs,
        "exact_lr_transfer": exact_lr_transfer,
        "within_one_grid_step": within_one_grid_step,
        "max_log2_lr_shift": max_log2_lr_shift,
        "transfer_passed": within_one_grid_step,
        "measurement": "held-out probe cross-entropy after fixed steps per (depth, width, lr)",
        "scope": "Small synthetic diagnostic; empirical LR optimum stability check.",
    }


def apply_moe_mup(
    model: nn.Module,
    base_width: int = 128,
    base_lr: float = 1e-3,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.01,
    *,
    base_depth: int = 1,
    base_num_experts: int | None = None,
    base_top_k: int | None = None,
    base_expert_dim: int | None = None,
    alpha_depth: float = 0.5,
    base_eps: float | None = None,
    router_lr_scale: float = 1.0,
) -> tuple[nn.Module, Optimizer]:
    """Apply MoE muP width, expert-dim, and routing-sparsity scaling (arXiv:2508.09752).

    Preserves ``_apply_parameterized_mup`` for dense/backbone parameters and adds
    distinct initialization and LR transfer for routers, routed experts, and
    shared experts based on ``moe_num_experts``, ``moe_top_k``, and ``moe_expert_dim``.
    """
    for name, val in (("router_lr_scale", router_lr_scale),):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for opt_name, opt_val in (
        ("base_num_experts", base_num_experts),
        ("base_top_k", base_top_k),
        ("base_expert_dim", base_expert_dim),
    ):
        if opt_val is not None and (isinstance(opt_val, bool) or not isinstance(opt_val, int) or opt_val < 1):
            raise ValueError(f"{opt_name} must be a positive integer when provided")

    width, depth = int(model.config.d_model), int(model.config.n_layers)
    num_experts = max(1, int(getattr(model.config, "moe_num_experts", 1)))
    top_k = max(1, int(getattr(model.config, "moe_top_k", 1)))
    expert_dim = max(1, int(getattr(model.config, "moe_expert_dim", model.config.d_ff)))

    b_experts = num_experts if base_num_experts is None else int(base_num_experts)
    b_topk = top_k if base_top_k is None else int(base_top_k)
    b_edim = expert_dim if base_expert_dim is None else int(base_expert_dim)
    if b_topk > b_experts:
        raise ValueError("base_top_k cannot exceed base_num_experts")

    param_names = {id(p): pname for pname, p in model.named_parameters()}
    roles = model.parameter_groups_by_role()
    role_by_id = {id(p): role for role, params in roles.items() for p in params}

    router_ids: set[int] = set()
    routed_expert_ids: set[int] = set()
    shared_expert_ids: set[int] = set()
    for pid, pname in param_names.items():
        if (
            role_by_id.get(pid) == "router"
            or ".router." in pname
            or ".step_routers." in pname
            or ".shared_gate." in pname
            or pname.endswith("step_offsets")
        ):
            router_ids.add(pid)
        elif ".experts." in pname:
            routed_expert_ids.add(pid)
        elif ".shared_experts." in pname:
            shared_expert_ids.add(pid)

    @torch.no_grad()
    def initialize_experts():
        for p in model.parameters():
            pid = id(p)
            if pid in router_ids:
                if p.ndim == 2:
                    nn.init.normal_(p, std=math.sqrt(base_width) / width)
            elif pid in routed_expert_ids or pid in shared_expert_ids:
                if p.ndim == 2:
                    nn.init.normal_(p, std=p.shape[1] ** -0.5)

    model, optimizer = _apply_parameterized_mup(
        model,
        base_width=base_width,
        base_depth=base_depth,
        base_lr=base_lr,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        alpha_depth=alpha_depth,
        base_eps=base_eps,
        initialize_experts=initialize_experts,
    )

    depth_lr_mult = (depth / base_depth) ** (alpha_depth - 1.0) if base_eps is not None else 1.0
    sparsity_ratio = (num_experts / top_k) / (b_experts / b_topk)
    routed_sparsity_mult = math.sqrt(sparsity_ratio)
    router_expert_mult = math.sqrt(b_experts / num_experts)

    spectral_classes = (
        _PRE_SCALED_SPECTRAL_OPTIMIZERS + _UNIT_SPECTRAL_REFERENCE_OPTIMIZERS + _DIRECT_SPECTRAL_REFERENCE_OPTIMIZERS
    )
    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    for child in children:
        is_spectral = isinstance(child, spectral_classes)
        for group in child.param_groups:
            if not group["params"]:
                continue
            p = group["params"][0]
            pid = id(p)
            pname = param_names.get(pid, "")
            is_muonh_adamh = isinstance(child, MuonH) and group.get("group_type") == "adamh"
            treat_as_adam = (not is_spectral) or is_muonh_adamh or group.get("mode") == "adam"

            if pid in router_ids:
                group["moe_role"] = "router"
                if treat_as_adam and p.ndim == 2:
                    group["lr"] = (
                        base_lr * (base_width / width) * depth_lr_mult * float(router_lr_scale) * router_expert_mult
                    )
            elif pid in routed_expert_ids:
                group["moe_role"] = "routed_expert"
                if p.ndim == 2:
                    if treat_as_adam:
                        fan_in = int(p.shape[1])
                        is_down = ".w_down." in pname or (fan_in == expert_dim and expert_dim != width)
                        b_fan_in = b_edim if is_down else base_width
                        group["lr"] = base_lr * (b_fan_in / fan_in) * depth_lr_mult * routed_sparsity_mult
                    else:
                        group["lr"] = float(group["lr"]) * routed_sparsity_mult
            elif pid in shared_expert_ids:
                group["moe_role"] = "shared_expert"
                if p.ndim == 2 and treat_as_adam:
                    fan_in = int(p.shape[1])
                    is_down = ".w_down." in pname or (fan_in == expert_dim and expert_dim != width)
                    b_fan_in = b_edim if is_down else base_width
                    group["lr"] = base_lr * (b_fan_in / fan_in) * depth_lr_mult
            else:
                group.setdefault("moe_role", group.get("role", "backbone"))

    return model, optimizer


def check_spectral_condition_mup(
    model: nn.Module,
    optimizer: Optimizer | None = None,
    *,
    base_width: int = 128,
    base_depth: int = 1,
    alpha_depth: float = 1.0,
    block_transforms: int = 2,
    probe_tokens: Tensor | None = None,
    tol: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Diagnose width-depth Spectral Condition muP invariants (arXiv:2603.00541).

    Checks that hidden 2D matrices satisfy ``||W||_2 = Theta(sqrt(n_out / n_in))``,
    residual scaling matches ``(base_depth / depth) ** alpha_depth``, and (when
    ``optimizer`` is supplied) runs a non-mutating 1-step probe on a deep copy to
    verify per-step update spectral norms ``||Delta W||_2`` follow width/depth scaling.
    """
    if isinstance(base_width, bool) or base_width <= 0:
        raise ValueError("base_width must be a positive integer")
    if isinstance(base_depth, bool) or base_depth < 1:
        raise ValueError("base_depth must be >= 1")
    if isinstance(alpha_depth, bool) or not math.isfinite(alpha_depth) or not 0.5 <= alpha_depth <= 1.0:
        raise ValueError("alpha_depth must lie in [0.5, 1.0]")
    if isinstance(block_transforms, bool) or block_transforms < 1:
        raise ValueError("block_transforms must be >= 1")
    if isinstance(tol, bool) or not math.isfinite(tol) or tol <= 1.0:
        raise ValueError("tol must be > 1.0")

    width, depth = int(model.config.d_model), int(model.config.n_layers)
    roles = model.parameter_groups_by_role()
    param_names = {id(p): pname for pname, p in model.named_parameters()}

    layer_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for p in roles["matrix_muon"]:
            if p.ndim != 2:
                continue
            n_out, n_in = int(p.shape[0]), int(p.shape[1])
            spec_norm = float(torch.linalg.matrix_norm(p.detach().float(), ord=2).item())
            expected_scale = math.sqrt(n_out / n_in)
            # Random init std 1/sqrt(n_in) has Marchenko-Pastur edge 1 + sqrt(n_out / n_in).
            mp_expected = 1.0 + expected_scale
            layer_rows.append(
                {
                    "name": param_names.get(id(p), "matrix_muon"),
                    "shape": (n_out, n_in),
                    "spectral_norm": spec_norm,
                    "expected_spectral_scale": expected_scale,
                    "mp_reference_norm": mp_expected,
                    "spectral_ratio": spec_norm / max(expected_scale, 1e-12),
                    "mp_ratio": spec_norm / max(mp_expected, 1e-12),
                }
            )

    if not layer_rows:
        raise ValueError("Model contains no 2D matrix_muon weights to diagnose")

    ratios = [row["spectral_ratio"] for row in layer_rows]
    mp_ratios = [row["mp_ratio"] for row in layer_rows]
    max_ratio = max(ratios)
    min_ratio = min(ratios)
    max_mp_ratio = max(mp_ratios)
    min_mp_ratio = min(mp_ratios)
    weight_condition_passed = (min_mp_ratio >= 1.0 / tol) and (max_mp_ratio <= tol)

    head_norms = [
        float(torch.linalg.matrix_norm(p.detach().float(), ord=2).item()) for p in roles["lm_head"] if p.ndim == 2
    ]

    expected_res_mult = (base_depth / depth) ** alpha_depth
    orig_res = getattr(model.loop, "_mup_original_residual_scale", model.loop.residual_scale)
    actual_res = float(model.loop.residual_scale)
    actual_res_mult = actual_res / orig_res if orig_res not in (0.0, None) else actual_res
    residual_scale_ok = math.isclose(actual_res_mult, expected_res_mult, rel_tol=1e-5, abs_tol=1e-8)

    update_rows: list[dict[str, Any]] = []
    update_condition_passed: bool | None = None
    if optimizer is not None:
        # Copy together so proxy layouts and optimizer state share the copied parameters.
        model_copy, opt_copy = copy.deepcopy((model, optimizer))
        before_weights = {
            pname: p_copy.detach().clone() for pname, p_copy in model_copy.named_parameters() if p_copy.ndim == 2
        }
        if probe_tokens is None:
            gen = torch.Generator().manual_seed(seed)
            seq = min(16, int(model_copy.config.seq_len))
            probe_tokens = torch.randint(int(model_copy.config.vocab_size), (2, seq + 1), generator=gen)
        if probe_tokens.ndim != 2 or probe_tokens.shape[1] < 2:
            raise ValueError("probe_tokens must have shape [batch, seq >= 2]")

        model_copy.train()
        opt_copy.zero_grad(set_to_none=True)
        out = model_copy(probe_tokens[:, :-1], probe_tokens[:, 1:])
        out["loss"].backward()
        opt_copy.step()

        copy_role_ids = {id(p) for p in model_copy.parameter_groups_by_role()["matrix_muon"] if p.ndim == 2}
        norm_updates: list[float] = []
        with torch.no_grad():
            for pname, p_copy in model_copy.named_parameters():
                if id(p_copy) not in copy_role_ids:
                    continue
                delta = (p_copy.detach() - before_weights[pname]).float()
                upd_norm = float(torch.linalg.matrix_norm(delta, ord=2).item())
                n_out, n_in = int(p_copy.shape[0]), int(p_copy.shape[1])
                expected_scale = math.sqrt(n_out / n_in)
                normed = upd_norm / max(expected_scale, 1e-12)
                norm_updates.append(normed)
                update_rows.append(
                    {
                        "name": pname,
                        "shape": (n_out, n_in),
                        "update_spectral_norm": upd_norm,
                        "normalized_update_norm": normed,
                    }
                )
        mean_normed_upd = sum(norm_updates) / max(1, len(norm_updates))
        update_condition_passed = (
            all(math.isfinite(u) for u in norm_updates)
            and mean_normed_upd > 0.0
            and max(norm_updates) <= tol * max(mean_normed_upd, 1e-12)
        )

    recommended_alpha = 1.0 if block_transforms >= 2 else 0.5
    k_regime = "k>=2 (CompleteP)" if block_transforms >= 2 else "k=1 (standard-depth)"
    passed = bool(
        weight_condition_passed and residual_scale_ok and (update_condition_passed is None or update_condition_passed)
    )
    return {
        "width": width,
        "depth": depth,
        "base_width": int(base_width),
        "base_depth": int(base_depth),
        "alpha_depth": float(alpha_depth),
        "block_transforms": int(block_transforms),
        "k_regime": k_regime,
        "recommended_alpha_depth": recommended_alpha,
        "depth_lr_multiplier": (depth / base_depth) ** (alpha_depth - 1.0),
        "residual_scale": actual_res,
        "residual_scale_multiplier": actual_res_mult,
        "expected_residual_scale_multiplier": expected_res_mult,
        "residual_scale_ok": residual_scale_ok,
        "lm_head_spectral_norms": head_norms,
        "layer_diagnostics": layer_rows,
        "update_diagnostics": update_rows,
        "max_spectral_ratio": max_ratio,
        "min_spectral_ratio": min_ratio,
        "max_mp_ratio": max_mp_ratio,
        "min_mp_ratio": min_mp_ratio,
        "weight_condition_passed": weight_condition_passed,
        "update_condition_passed": update_condition_passed,
        "passed": passed,
    }
