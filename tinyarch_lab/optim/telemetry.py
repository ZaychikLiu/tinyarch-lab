"""Internal health diagnostics; unavailable observations are reported as None."""

from __future__ import annotations

import json
import math
import statistics
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import Tensor

from ..losses import (
    _StableDistillCE as _StableDistillCE,
)
from ..losses import (
    accumulate_varlen_token_loss as accumulate_varlen_token_loss,
)
from ..losses import (
    differentiable_lse_aux_loss as differentiable_lse_aux_loss,
)
from ..losses import (
    stable_distill_ce_loss as stable_distill_ce_loss,
)
from .internal_medicine import (
    compute_bf16_logit_tie_stats,
    compute_bf16_weight_sticking,
    compute_moe_load_health,
    compute_role_step_dynamics,
    compute_sv_entropy_diagnostics,
)


def detect_softmax_collapse_and_cancellation(
    logits: Tensor, targets: Tensor, teacher_logits: Tensor | None = None
) -> dict[str, float | None]:
    """Diagnose FP32 cross-entropy backward (arXiv:2610.31642).

    ``zero_grad_ratio`` counts zero target-logit gradients, the defining
    collapse symptom. Cancellation is the maximum error of actual soft-target
    CE backward against a FP64 reference, NOT simply student minus teacher
    probabilities (which hides the equal-logit cancellation bug). Inputs and
    their gradients are untouched; targets use the last vocabulary axis.
    """
    if logits.ndim < 1 or logits.numel() == 0 or logits.shape[-1] < 2:
        raise ValueError("logits need a nonempty vocabulary axis of size >= 2")
    if targets.shape != logits.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("targets must be int64 with logits' leading shape")
    if not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must be finite floating point values")
    if bool(((targets < 0) | (targets >= logits.shape[-1])).any()):
        raise ValueError("targets must be valid vocabulary indices")
    if teacher_logits is not None and (
        teacher_logits.shape != logits.shape
        or not teacher_logits.is_floating_point()
        or not bool(torch.isfinite(teacher_logits).all())
    ):
        raise ValueError("teacher_logits must be finite and match logits")
    with torch.inference_mode(False), torch.enable_grad():
        student = logits.detach().float().clone().reshape(-1, logits.shape[-1]).requires_grad_(True)
        labels = targets.detach().to(student.device).clone().reshape(-1)
        loss = torch.nn.functional.cross_entropy(student, labels, reduction="sum")
        (gradient,) = torch.autograd.grad(loss, student)
        target_gradient = gradient.gather(-1, labels[:, None])
        result = {
            "zero_grad_ratio": float((target_gradient == 0).float().mean()),
            "all_zero_grad_ratio": float((gradient == 0).float().mean()),
            "gradient_sum_residual": float(gradient.sum(-1).abs().max()),
            "cancellation_residual": None,
            "distillation_grad_max_abs": None,
        }
        if teacher_logits is not None:
            teacher = teacher_logits.detach().to(device=student.device, dtype=torch.float32).clone().reshape_as(student)
            soft_loss = torch.nn.functional.cross_entropy(student, teacher.softmax(-1), reduction="sum")
            (soft_gradient,) = torch.autograd.grad(soft_loss, student)
            reference = student.detach().cpu().double().softmax(-1) - teacher.cpu().double().softmax(-1)
            result["cancellation_residual"] = float((soft_gradient.detach().cpu().double() - reference).abs().max())
            result["distillation_grad_max_abs"] = float(soft_gradient.abs().max())
    return result


@torch.no_grad()
def compute_effective_rank(weight: Tensor) -> float:
    """Entropy rank from singular *values*, not squared singular values."""
    if weight.ndim < 2:
        raise ValueError("effective rank requires a matrix")
    return float(compute_sv_entropy_diagnostics(weight)["effective_rank"])


@torch.no_grad()
def compute_singular_value_entropy(weight: Tensor, *, squared: bool = True) -> float:
    """Shannon entropy of normalized (squared) singular values (kexue.fm/11767)."""
    if not isinstance(weight, Tensor) or weight.ndim < 2 or weight.numel() == 0:
        raise ValueError("compute_singular_value_entropy requires a nonempty >=2D tensor")
    if not weight.is_floating_point():
        raise TypeError("compute_singular_value_entropy requires a floating-point tensor")
    return float(compute_sv_entropy_diagnostics(weight, use_squared=squared)["sv_entropy_shannon"])


@torch.no_grad()
def sv_entropy_gap(weight: Tensor, *, squared: bool = True, reference: str = "uniform_simplex") -> float:
    """Return the reference-adjusted gap. The legacy public default uses uniform-simplex weights."""
    if not isinstance(weight, Tensor) or weight.ndim < 2 or weight.numel() == 0:
        raise ValueError("sv_entropy_gap requires a nonempty >=2D tensor")
    return float(compute_sv_entropy_diagnostics(weight, reference=reference, use_squared=squared)["sv_entropy_gap"])


compute_sv_entropy_gap = sv_entropy_gap


@torch.no_grad()
def compute_effective_learning_rate(model_or_weight: Any, lr: float) -> float:
    """Effective learning rate ELR = lr / ||W||_F^2 (kexue.fm/11985)."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and nonnegative")
    if isinstance(model_or_weight, Tensor):
        w = _local_tensor(model_or_weight.detach())
        weight_sq = float(w.float().square().sum())
    else:
        seen: set[int] = set()
        items: list[tuple[str, Tensor]] = []
        for name, p in model_or_weight.named_parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                items.append((name, p))
        if not items:
            for name, p in model_or_weight.named_parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    items.append((name, p))
        fnorm = _frobenius_norm(items)
        weight_sq = fnorm * fnorm
    return float(lr) / max(weight_sq, 1e-30)


@torch.no_grad()
def bf16_tie_argmax_rate(logits: Tensor, targets: Tensor | None = None) -> float | None:
    """Fraction of valid vocabulary rows with more than one BF16 argmax."""
    tie_rate = compute_bf16_logit_tie_stats(logits, targets=targets)["bf16_tie_rate"]
    return None if tie_rate is None else float(tie_rate)


@torch.no_grad()
def rcos_similarity(x: Tensor, y: Tensor, *, dim: int = -1) -> float:
    """Rank-order scale-invariant cosine similarity along ``dim`` (kexue.fm/11818)."""
    if not isinstance(x, Tensor) or not isinstance(y, Tensor):
        raise TypeError("rcos_similarity requires Tensor inputs")
    if not x.is_floating_point() or not y.is_floating_point():
        raise TypeError("rcos_similarity requires floating-point tensors")
    if x.shape != y.shape or x.ndim < 1 or x.numel() == 0:
        raise ValueError("x and y must be nonempty tensors of matching shape")
    if dim < -x.ndim or dim >= x.ndim:
        raise ValueError("dim out of bounds")
    xf = x.detach().float().movedim(dim, -1)
    yf = y.detach().float().movedim(dim, -1)
    if xf.shape[-1] < 2:
        raise ValueError("rcos_similarity requires dimension length >= 2")
    n_rows = xf.numel() // xf.shape[-1]
    xv = xf.reshape(n_rows, xf.shape[-1]).contiguous()
    yv = yf.reshape(n_rows, yf.shape[-1]).contiguous()

    def _centered_ranks(v: Tensor) -> Tensor:
        v_sorted, _ = v.sort(dim=-1)
        left = torch.searchsorted(v_sorted, v, right=False)
        right = torch.searchsorted(v_sorted, v, right=True) - 1
        ranks = 0.5 * (left + right).float()
        return ranks - ranks.mean(dim=-1, keepdim=True)

    rx = _centered_ranks(xv)
    ry = _centered_ranks(yv)
    nx = rx.norm(dim=-1)
    ny = ry.norm(dim=-1)
    valid = (nx > 0) & (ny > 0)
    cos = torch.where(valid, (rx * ry).sum(dim=-1) / (nx * ny).clamp_min(1e-12), torch.zeros_like(nx))
    return float(cos.mean())


def _json_value(value):
    if isinstance(value, Tensor):
        return _json_value(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


_SCALAR_OBSERVATIONS = (
    "linear_state_norm",
    "linear_state_rms",
    "linear_state_absmax",
    "linear_beta_mean",
    "linear_beta_max",
    "linear_decay_mean",
    "linear_decay_near_one_frac",
    "linear_decay_near_zero_frac",
    "a_log_max",
    "a_log_min",
    "a_log_horizon_max",
    "selected_fraction",
    "qk_norm_rms",
    "attn_q_rms",
    "attn_k_rms",
    "attn_lse_max",
    "attn_sink_mass",
    "swiglu_absmax_to_rms",
    "pre_norm_absmax_to_rms",
    "branch_to_residual_rms",
    "mhc_doubly_stochastic_err",
    "mhc_negative_entry_frac",
    "attnres_depth_entropy",
    "loop_delta_rel",
    "moe_router_bias_absmax",
)
_LINEAR_ALIASES = {
    "linear_state_norm": "state_norm",
    "linear_state_rms": "state_rms",
    "linear_state_absmax": "state_absmax",
    "linear_beta_mean": "beta_mean",
    "linear_beta_max": "beta_max",
    "linear_decay_mean": "mean_decay_gate",
    "linear_decay_near_one_frac": "decay_near_one_frac",
    "linear_decay_near_zero_frac": "decay_near_zero_frac",
}


_EXPERT_COUNT_KEYS = ("expert_counts", "moe_expert_counts", "expert_load", "expert_loads", "moe_load", "moe_loads")


def _expert_count_rows(outputs, path=()):
    if isinstance(outputs, Mapping):
        named = outputs.get("expert_counts_by_router")
        if isinstance(named, Mapping):
            for router, counts in named.items():
                yield ("router", str(router)), counts
            return
        for key in _EXPERT_COUNT_KEYS:
            if key in outputs:
                counts = outputs[key]
                if isinstance(counts, Mapping):
                    for router, vector in counts.items():
                        yield ("router", str(router)), vector
                else:
                    router = outputs.get("router_id", outputs.get("layer_idx"))
                    identity = ("router", str(router)) if router is not None else path
                    yield identity, counts
                return
        for key, value in outputs.items():
            if key not in _EXPERT_COUNT_KEYS and isinstance(value, (Mapping, list, tuple)):
                yield from _expert_count_rows(value, (*path, key))
    elif isinstance(outputs, (list, tuple)):
        for index, value in enumerate(outputs):
            yield from _expert_count_rows(value, (*path, index))


def _observations(value, result=None):
    result = {} if result is None else result
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "extended_monitors":
                continue
            if isinstance(item, (Tensor, int, float)):
                result.setdefault(key, []).append(item)
            elif isinstance(item, (list, tuple)):
                if key in _EXPERT_COUNT_KEYS and all(isinstance(x, (int, float)) for x in item):
                    result.setdefault(key, []).append(item)
                    continue
                for entry in item:
                    if isinstance(entry, (Tensor, int, float)):
                        result.setdefault(key, []).append(entry)
                    else:
                        _observations(entry, result)
            elif isinstance(item, dict):
                if key == "routing_entropy_by_step":
                    result.setdefault(key, []).append(item)
                else:
                    _observations(item, result)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _observations(item, result)
    return result


def _values(observations, *names):
    values = []
    for name in names:
        for value in observations.get(name, []):
            tensor = value.detach().float() if isinstance(value, Tensor) else torch.tensor(float(value))
            if tensor.numel():
                values.append(tensor.reshape(-1).cpu())
    return torch.cat(values) if values else None


def _reduce(observations, names, method="max"):
    values = _values(observations, *names)
    if values is None:
        return None
    return float(getattr(values, method)())


def _local_tensor(t: Tensor) -> Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _is_dtensor_sharded(t: Tensor) -> bool:
    if not hasattr(t, "to_local"):
        return False
    placements = getattr(t, "placements", None)
    return any(type(pl).__name__ == "Shard" for pl in placements) if placements is not None else True


def _distributed_reduction_device(local_device: torch.device | None) -> torch.device:
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and (local_device is None or local_device.type == "cpu")
        and torch.cuda.is_available()
    ):
        try:
            if torch.distributed.get_backend() == "nccl":
                return torch.device("cuda", torch.cuda.current_device())
        except (ValueError, RuntimeError):
            pass
    return local_device if local_device is not None else torch.device("cpu")


def _all_reduce_sum(value: float, dist_device: torch.device | None) -> float:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        dev = _distributed_reduction_device(dist_device)
        buf = torch.tensor(float(value), dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
        return float(buf.item())
    return float(value)


def _frobenius_norm(items: Sequence[tuple[str, Tensor]]) -> float:
    sharded_sq = 0.0
    local_sq = 0.0
    has_sharded = False
    dist_device: torch.device | None = None
    for _, p in items:
        t = p.detach()
        if hasattr(t, "to_local"):
            is_sharded = _is_dtensor_sharded(t)
            pl = t.to_local().float()
            val = float(pl.square().sum())
            if is_sharded:
                has_sharded = True
                dist_device = pl.device
                sharded_sq += val
            else:
                local_sq += val
        else:
            local_sq += float(t.float().square().sum())
    if has_sharded:
        sharded_sq = _all_reduce_sum(sharded_sq, dist_device)
    return math.sqrt(sharded_sq + local_sq)


def _is_moe_router_param(name: str, param: Tensor) -> bool:
    low = name.lower()
    if getattr(param, "_tinyarch_role", None) == "router":
        return True
    if "router" in low:
        return True
    return (".moe." in low or low.startswith("moe.")) and ".gate." in low


def _all_reduce_max(value: float, dist_device: torch.device | None) -> float:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        dev = _distributed_reduction_device(dist_device)
        buf = torch.tensor(float(value), dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.MAX)
        return float(buf.item())
    return float(value)


def _optimizer_moments(optimizer: Any) -> dict[Any, dict[str, Tensor]]:
    """Map optimizer state (AdamW, Muon, Anvil, AdEMAMix, grouped proxies) to parameters."""
    moment_keys = (
        "exp_avg",
        "exp_avg_sq",
        "exp_avg_slow",
        "momentum_buffer",
        "fast",
        "slow",
        "row_second_moment",
    )
    states: dict[Any, dict[str, Tensor]] = {}
    for child in getattr(optimizer, "optimizers", [optimizer]):
        for param, entry in getattr(child, "state", {}).items():
            if isinstance(entry, Mapping):
                copied = {k: v for k, v in entry.items() if k in moment_keys and isinstance(v, Tensor)}
                if copied:
                    states.setdefault(param, {}).update(copied)
        if not hasattr(child, "layout") or not hasattr(child, "optimizer"):
            continue
        slices: dict[tuple[Any, str], list[tuple[int, int, Tensor]]] = {}
        for proxy, parts in child.layout:
            state = child.optimizer.state.get(proxy, {})
            offset = 0
            for param, start, end in parts:
                width = end - start
                for key in moment_keys:
                    moment = state.get(key)
                    if isinstance(moment, Tensor) and moment.ndim >= 1 and moment.shape[0] == proxy.shape[0]:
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


def _compute_norm_gamma_absmax(model, role_map: Mapping[str, Sequence[tuple[str, Tensor]]]) -> float | None:
    """Compute max |gamma| across norm layers (accounting for ZeroCenteredRMSNorm's 1 + w)."""
    from tinyarch_lab.models.norms import AVNorm, DyT, RMSNorm, SeedNorm, ZeroCenteredRMSNorm

    seen_ids: set[int] = set()
    local_max: float | None = None
    sharded_max: float | None = None
    sharded_dev: torch.device | None = None

    def _record(tensor: Tensor, *, zero_centered: bool = False) -> None:
        nonlocal local_max, sharded_max, sharded_dev
        t_det = tensor.detach()
        sharded = _is_dtensor_sharded(t_det)
        loc = _local_tensor(t_det).float()
        if not loc.numel():
            return
        vals = (1.0 + loc) if zero_centered else loc
        m = float(vals.abs().max())
        if sharded:
            sharded_dev = loc.device
            sharded_max = m if sharded_max is None else max(sharded_max, m)
        else:
            local_max = m if local_max is None else max(local_max, m)

    for _, mod in model.named_modules():
        if isinstance(mod, ZeroCenteredRMSNorm) and getattr(mod, "weight", None) is not None:
            seen_ids.add(id(mod.weight))
            _record(mod.weight, zero_centered=True)
        elif (
            isinstance(mod, (RMSNorm, SeedNorm, DyT, AVNorm, torch.nn.LayerNorm))
            and getattr(mod, "weight", None) is not None
        ):
            seen_ids.add(id(mod.weight))
            _record(mod.weight, zero_centered=False)

    for role in ("norm_1d", "q_norm_k_norm"):
        for name, p in role_map.get(role, ()):
            if id(p) in seen_ids or name.endswith(".bias") or name == "bias":
                continue
            seen_ids.add(id(p))
            _record(p, zero_centered=False)

    if sharded_max is not None:
        sharded_max = _all_reduce_max(sharded_max, sharded_dev)
        return sharded_max if local_max is None else max(local_max, sharded_max)
    return local_max


def _compute_hybrid_attn_vs_linear_grad_rms_ratio(model) -> float | None:
    """Compute attn_grad_rms / linear_grad_rms when both mixer families have gradients."""
    from tinyarch_lab.models.mixers.attention import MLAMixer, StandardAttentionMixer, TPAMixer
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
    from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer

    attn_types = (StandardAttentionMixer, SparseAttentionMixer, MLAMixer, TPAMixer)
    attn_sq = attn_sh_sq = 0.0
    attn_n = attn_sh_n = 0
    lin_sq = lin_sh_sq = 0.0
    lin_n = lin_sh_n = 0
    attn_dev: torch.device | None = None
    lin_dev: torch.device | None = None
    seen_attn: set[int] = set()
    seen_lin: set[int] = set()

    for mod in model.modules():
        if isinstance(mod, attn_types):
            for p in mod.parameters():
                if id(p) in seen_attn or p.grad is None:
                    continue
                seen_attn.add(id(p))
                g_det = p.grad.detach()
                sharded = _is_dtensor_sharded(g_det) or _is_dtensor_sharded(p.detach())
                g = _local_tensor(g_det)
                if g.is_sparse:
                    g = g.coalesce().values()
                sq = float(g.float().square().sum())
                n = g.numel()
                if sharded:
                    attn_dev = g.device
                    attn_sh_sq += sq
                    attn_sh_n += n
                else:
                    attn_sq += sq
                    attn_n += n
        elif isinstance(mod, LinearAttentionMixer):
            for p in mod.parameters():
                if id(p) in seen_lin or p.grad is None:
                    continue
                seen_lin.add(id(p))
                g_det = p.grad.detach()
                sharded = _is_dtensor_sharded(g_det) or _is_dtensor_sharded(p.detach())
                g = _local_tensor(g_det)
                if g.is_sparse:
                    g = g.coalesce().values()
                sq = float(g.float().square().sum())
                n = g.numel()
                if sharded:
                    lin_dev = g.device
                    lin_sh_sq += sq
                    lin_sh_n += n
                else:
                    lin_sq += sq
                    lin_n += n

    if attn_sh_n:
        attn_sq += _all_reduce_sum(attn_sh_sq, attn_dev)
        attn_n += int(round(_all_reduce_sum(float(attn_sh_n), attn_dev)))
    if lin_sh_n:
        lin_sq += _all_reduce_sum(lin_sh_sq, lin_dev)
        lin_n += int(round(_all_reduce_sum(float(lin_sh_n), lin_dev)))
    if not attn_n or not lin_n:
        return None
    lin_rms = math.sqrt(lin_sq / lin_n)
    if lin_rms <= 0.0 or not math.isfinite(lin_rms):
        return None
    attn_rms = math.sqrt(attn_sq / attn_n)
    return attn_rms / lin_rms


class InternalHealthMonitor:
    """Snapshot before stepping, then collect gradients and post-step diagnostics.

    Scalar telemetry may be nested by layer in ``outputs``. Thresholds are
    diagnostic heuristics rather than universal mathematical failure bounds.
    """

    def __init__(self):
        self._moe_counts_by_router: dict[str, Tensor] = {}
        self._weights: dict[str, Tensor] = {}
        self._init_role_norms: dict[str, float] | None = None
        self._tied_lm_head: bool = False

    def state_dict(self) -> dict[str, Any]:
        """Serialize persistent monitor anchors for checkpointing."""
        return {
            "init_role_norms": dict(self._init_role_norms) if self._init_role_norms is not None else None,
            "tied_lm_head": bool(self._tied_lm_head),
            "moe_cumulative_counts": (
                torch.cat([self._moe_counts_by_router[key] for key in sorted(self._moe_counts_by_router)]).tolist()
                if self._moe_counts_by_router
                else None
            ),
            "moe_counts_by_router": {k: v.tolist() for k, v in self._moe_counts_by_router.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore persistent monitor anchors from a checkpoint state dict."""
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")
        raw_norms = state.get("init_role_norms")
        if raw_norms is None:
            self._init_role_norms = None
        elif isinstance(raw_norms, Mapping):
            restored: dict[str, float] = {}
            for k, v in raw_norms.items():
                val = float(v) if v is not None else math.nan
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid role norm anchor for {k!r}: {v!r}")
                restored[str(k)] = val
            self._init_role_norms = restored
        else:
            raise ValueError("init_role_norms must be a mapping or None")
        saved = state.get("moe_counts_by_router")
        if saved is None:
            flat = state.get("moe_cumulative_counts")
            saved = {} if flat is None else {"[]": flat}
        if not isinstance(saved, Mapping):
            raise ValueError("Invalid cumulative expert counts")
        restored_counts = {}
        for key, value in saved.items():
            counts = torch.as_tensor(value, dtype=torch.float64, device="cpu")
            if counts.ndim != 1 or not bool(counts.isfinite().all()) or bool((counts < 0).any()):
                raise ValueError("Invalid cumulative expert counts")
            restored_counts[str(key)] = counts.clone()
        self._moe_counts_by_router = restored_counts
        self._tied_lm_head = bool(state.get("tied_lm_head", False))

    def _role_param_map(self, model) -> dict[str, list[tuple[str, Tensor]]]:
        from tinyarch_lab.optim.optimizers import _infer_roles_from_named_parameters

        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        id_to_name = {id(p): name for name, p in named}
        raw_roles = (
            model.parameter_groups_by_role()
            if hasattr(model, "parameter_groups_by_role")
            else _infer_roles_from_named_parameters(model)
        )
        role_map: dict[str, list[tuple[str, Tensor]]] = {}
        assigned_ids: set[int] = set()
        for role, params in raw_roles.items():
            seen_role: set[int] = set()
            items: list[tuple[str, Tensor]] = []
            for idx, p in enumerate(params):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid in seen_role:
                    continue
                seen_role.add(pid)
                assigned_ids.add(pid)
                items.append((id_to_name.get(pid, f"{role}_{idx}"), p))
            if items:
                role_map[role] = items

        # Expose lm_head explicitly even when tie_embeddings=True shares token_embedding.weight,
        # while keeping total deduplicated by id(p).
        lm_head_mod = getattr(model, "lm_head", None)
        tok_emb_mod = getattr(model, "token_embedding", None)
        tied = False
        if isinstance(lm_head_mod, torch.nn.Module):
            lm_w = getattr(lm_head_mod, "weight", None)
            tok_w = getattr(tok_emb_mod, "weight", None) if isinstance(tok_emb_mod, torch.nn.Module) else None
            if lm_w is not None and tok_w is not None and lm_w is tok_w:
                tied = True
            head_items = [
                (f"lm_head.{n}" if n else "lm_head", p) for n, p in lm_head_mod.named_parameters() if p.requires_grad
            ]
            if head_items:
                emb_ids = {id(p) for _, p in role_map.get("embedding", ())}
                if any(id(p) in emb_ids for _, p in head_items):
                    tied = True
                if "lm_head" not in role_map or not role_map["lm_head"]:
                    role_map["lm_head"] = head_items
        self._tied_lm_head = tied

        qknorm_items: list[tuple[str, Tensor]] = []
        moe_router_items: list[tuple[str, Tensor]] = []
        total_items: list[tuple[str, Tensor]] = []
        seen_total: set[int] = set()
        seen_qknorm: set[int] = set()
        seen_router: set[int] = set()
        for name, p in named:
            pid = id(p)
            if pid not in seen_total:
                seen_total.add(pid)
                total_items.append((name, p))
            low = name.lower()
            if pid not in seen_qknorm and ("q_norm" in low or "k_norm" in low):
                seen_qknorm.add(pid)
                qknorm_items.append((name, p))
            if pid not in seen_router and _is_moe_router_param(name, p):
                seen_router.add(pid)
                moe_router_items.append((name, p))
        for items in role_map.values():
            for name, p in items:
                pid = id(p)
                if pid not in seen_total:
                    seen_total.add(pid)
                    total_items.append((name, p))
                low = name.lower()
                if pid not in seen_qknorm and ("q_norm" in low or "k_norm" in low):
                    seen_qknorm.add(pid)
                    qknorm_items.append((name, p))
                if pid not in seen_router and _is_moe_router_param(name, p):
                    seen_router.add(pid)
                    moe_router_items.append((name, p))
        if qknorm_items:
            role_map["q_norm_k_norm"] = qknorm_items
        if moe_router_items:
            role_map["moe_router"] = moe_router_items
        if total_items:
            role_map["total"] = total_items
        return role_map

    @torch.no_grad()
    def record_initial_anchors(self, model) -> dict[str, float]:
        """Compute and cache initial per-role Frobenius norms ||W_r(0)||_F."""
        role_map = self._role_param_map(model)
        anchors = {role: _frobenius_norm(items) for role, items in role_map.items()}
        self._init_role_norms = {role: value for role, value in anchors.items() if math.isfinite(value)}
        return dict(self._init_role_norms)

    @torch.no_grad()
    def snapshot_weights(self, model):
        if self._init_role_norms is None:
            self.record_initial_anchors(model)
        self._weights = {
            name: _local_tensor(p.detach()).to("cpu", copy=True)
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def _moe_load_metrics(self, outputs, model, *, distributed_sync: bool = True) -> dict[str, Any]:
        """Pool repeated observations of a router, retaining distinct expert index spaces."""
        groups = {}
        for identity, raw in _expert_count_rows(outputs):
            key = json.dumps(identity)
            values = _local_tensor(raw.detach()) if isinstance(raw, Tensor) else raw
            counts = torch.as_tensor(values, device="cpu", dtype=torch.float64).reshape(-1)
            if not counts.numel():
                continue
            if not bool(counts.isfinite().all()) or bool((counts < 0).any()):
                return {"moe_counts_valid": False}
            if not identity:
                # DiagnosticsHookSession concatenates observed MoEFFNs in model
                # order. A shorter vector cannot identify which modules ran.
                from tinyarch_lab.models.macro.moe import MoEFFN

                routers = [(name, mod.num_experts) for name, mod in model.named_modules() if isinstance(mod, MoEFFN)]
                if routers:
                    if counts.numel() != sum(width for _, width in routers):
                        return {
                            "moe_router_identity_available": False,
                            "moe_exposure_sufficient": False,
                            "moe_persistent_dead_frac": None,
                        }
                    for (name, _), part in zip(routers, counts.split([width for _, width in routers])):
                        groups[json.dumps(("router", name))] = part.clone()
                    continue
            if key in groups and counts.shape != groups[key].shape:
                return {"moe_counts_valid": False}
            groups[key] = groups[key] + counts if key in groups else counts.clone()
        if not groups:
            return {}
        if distributed_sync and torch.distributed.is_available() and torch.distributed.is_initialized():
            dev = _distributed_reduction_device(None)
            for key in sorted(groups):
                buf = groups[key].to(device=dev, dtype=torch.float64)
                torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
                groups[key] = buf.cpu()
                if not bool(groups[key].isfinite().all()) or bool((groups[key] < 0).any()):
                    return {"moe_counts_valid": False}
        updated = self._moe_counts_by_router.copy()
        for key, counts in groups.items():
            previous = updated.get(key)
            updated[key] = previous + counts if previous is not None and previous.shape == counts.shape else counts
            if not bool(updated[key].isfinite().all()):
                return {"moe_counts_valid": False}
        self._moe_counts_by_router = updated
        # Only report on routers observed in this sample. Retain anchors for
        # temporarily inactive routers until they reappear.
        order = sorted(groups)
        metrics = compute_moe_load_health(
            torch.cat([groups[k] for k in order]), cumulative_counts=torch.cat([updated[k] for k in order])
        )
        metrics["moe_dead_frac"] = metrics["moe_microbatch_idle_frac"]
        return metrics

    @torch.no_grad()
    def collect_step(
        self,
        model,
        outputs,
        step,
        compute_svd=False,
        *,
        pre_clip_grad_norm: float | None = None,
        loss: float | None = None,
        lr: float | None = None,
        targets: Tensor | None = None,
        teacher_logits: Tensor | None = None,
        optimizer: Any = None,
        pre_clip_role_stats: Mapping[str, Any] | None = None,
        distributed_sync: bool = True,
    ) -> dict[str, Any]:
        if self._init_role_norms is None:
            self.record_initial_anchors(model)
        role_map = self._role_param_map(model)
        current_by_role = {role: _frobenius_norm(items) for role, items in role_map.items()}
        init_by_role = dict(self._init_role_norms or {})
        delta_by_role = {
            role: norm - init_by_role[role] if role in init_by_role else None for role, norm in current_by_role.items()
        }
        observations = _observations(outputs)
        grad_sq, head_sq, delta_sq, weight_sq = 0.0, 0.0, 0.0, 0.0
        sh_grad_sq, sh_head_sq, sh_delta_sq, sh_weight_sq = 0.0, 0.0, 0.0, 0.0
        has_sharded = False
        sharded_dev: torch.device | None = None
        updated = False
        params = dict(model.named_parameters())
        head_ids = {id(p) for p in getattr(model, "lm_head", torch.nn.Identity()).parameters()}
        nonfinite = False
        grad_elements = nonzero_grads = sh_grad_elements = sh_nonzero_grads = 0
        for name, p in params.items():
            p_det = p.detach()
            sharded_p = _is_dtensor_sharded(p_det)
            pl = _local_tensor(p_det)
            if sharded_p:
                has_sharded = True
                sharded_dev = pl.device
            if p.grad is not None:
                g_det = p.grad.detach()
                sharded_g = _is_dtensor_sharded(g_det) or sharded_p
                g = _local_tensor(g_det)
                grad_numel = g.numel()
                if g.is_sparse:
                    g = g.coalesce().values()
                nonzero = int(torch.count_nonzero(g))
                if sharded_g:
                    sh_grad_elements += grad_numel
                    sh_nonzero_grads += nonzero
                else:
                    grad_elements += grad_numel
                    nonzero_grads += nonzero
                sq = float(g.float().square().sum())
                if sharded_g:
                    has_sharded = True
                    sharded_dev = g.device
                    sh_grad_sq += sq
                    if "lm_head" in name or id(p) in head_ids:
                        sh_head_sq += sq
                else:
                    grad_sq += sq
                    if "lm_head" in name or id(p) in head_ids:
                        head_sq += sq
                nonfinite |= not math.isfinite(sq)
            if name in self._weights:
                before = self._weights[name]
                dsq = float((pl.to(device="cpu", dtype=torch.float32) - before.float()).square().sum())
                wsq = float(before.float().square().sum())
                if sharded_p:
                    sh_delta_sq += dsq
                    sh_weight_sq += wsq
                else:
                    delta_sq += dsq
                    weight_sq += wsq
                updated = True
            nonfinite |= not bool(torch.isfinite(pl).all())
        if has_sharded:
            grad_elements += int(_all_reduce_sum(sh_grad_elements, sharded_dev))
            nonzero_grads += int(_all_reduce_sum(sh_nonzero_grads, sharded_dev))
            grad_sq += _all_reduce_sum(sh_grad_sq, sharded_dev)
            head_sq += _all_reduce_sum(sh_head_sq, sharded_dev)
            delta_sq += _all_reduce_sum(sh_delta_sq, sharded_dev)
            weight_sq += _all_reduce_sum(sh_weight_sq, sharded_dev)
        result = {
            "step": int(step),
            "grad_norm": math.sqrt(grad_sq),
            "post_clip_grad_norm": math.sqrt(grad_sq),
            "exact_zero_grad_frac": (grad_elements - nonzero_grads) / grad_elements if grad_elements else None,
            "lm_head_grad_norm": math.sqrt(head_sq),
            "update_to_weight_rms": math.sqrt(delta_sq / max(weight_sq, 1e-30)) if updated else None,
            "max_attn_logit": _reduce(
                observations, ("max_attn_logit", "max_attn_logits", "attn_logit_max", "max_logit")
            ),
            "attn_entropy": _reduce(observations, ("attn_entropy", "attention_entropy"), "mean"),
            "hidden_rms_max": _reduce(observations, ("hidden_rms_max", "hidden_rms")),
            "absmax_to_rms": _reduce(observations, ("absmax_to_rms", "hidden_absmax_to_rms")),
            "moe_max_vio": _reduce(observations, ("moe_max_vio", "max_vio")),
            "moe_load_cv": _reduce(observations, ("moe_load_cv", "load_cv")),
            "moe_dead_frac": _reduce(observations, ("moe_dead_frac", "dead_frac", "dead_expert_frac")),
            "moe_tie_ratio": _reduce(observations, ("moe_tie_ratio", "tie_ratio")),
            "cross_loop_jaccard": _reduce(observations, ("cross_loop_jaccard",), "mean"),
            "routing_entropy_by_step": observations.get("routing_entropy_by_step", []),
            "weight_frobenius_total": float(current_by_role.get("total", 0.0)),
            "weight_frobenius_by_role": current_by_role,
            "weight_frobenius_init_by_role": init_by_role,
            "weight_frobenius_delta_by_role": delta_by_role,
            "tied_lm_head": bool(self._tied_lm_head),
            "effective_rank": None,
            "sv_entropy_gap": None,
            "effective_learning_rate": None,
            "nll_p50": None,
            "nll_p95": None,
            "nll_p99": None,
            "nll_p99_9": None,
            "ce_gt_20_frac": None,
            "softmax_collapse_risk": None,
            "softmax_cancellation_residual": None,
            "softmax_cancellation_risk": None,
            "logit_mean": None,
            "softcap_saturation_frac": None,
            "norm_gamma_absmax": _compute_norm_gamma_absmax(model, role_map),
            "hybrid_attn_vs_linear_grad_rms_ratio": _compute_hybrid_attn_vs_linear_grad_rms_ratio(model),
            "moe_margin_p01": None,
            "alerts": [],
        }
        lr_val = lr if lr is not None else _reduce(observations, ("lr", "learning_rate"))
        if updated:
            after = {name: params[name].detach() for name in self._weights if name in params}
            sticking = compute_bf16_weight_sticking(self._weights, after)
            result["bf16_weight_sticking"] = sticking["stuck_update_fraction"]
            result["bf16_weight_source_dtype"] = sticking["source_dtype"]
            result["role_step_dynamics"] = compute_role_step_dynamics(
                self._weights,
                after,
                lr=lr_val,
                role_map=role_map,
                optimizer=optimizer,
            )
        if optimizer is not None:
            opt_states = _optimizer_moments(optimizer)
            buf_names = ("momentum_buffer", "exp_avg_slow", "fast", "slow", "row_second_moment")
            buf_sums: dict[str, tuple[float, int]] = {}
            for _param, entry in opt_states.items():
                for bname in buf_names:
                    bt = entry.get(bname)
                    if isinstance(bt, Tensor) and bt.numel():
                        loc = _local_tensor(bt.detach()).float()
                        if not bool(torch.isfinite(loc).all()):
                            nonfinite = True
                        prev_sq, prev_n = buf_sums.get(bname, (0.0, 0))
                        buf_sums[bname] = (prev_sq + float(loc.square().sum()), prev_n + loc.numel())
            if buf_sums:
                buf_rms = {bname: math.sqrt(sq / n) for bname, (sq, n) in buf_sums.items() if n > 0}
                result["optimizer_buffer_rms"] = buf_rms
                if "momentum_buffer" in buf_rms:
                    result["momentum_buffer_rms"] = buf_rms["momentum_buffer"]
                if "exp_avg_slow" in buf_rms:
                    result["exp_avg_slow_rms"] = buf_rms["exp_avg_slow"]
                if "fast" in buf_rms:
                    result["anvil_fast_rms"] = buf_rms["fast"]
                if "slow" in buf_rms:
                    result["anvil_slow_rms"] = buf_rms["slow"]
            if "role_step_dynamics" in result:
                # Match compute_role_step_dynamics membership including synthesized "matrix", "non_matrix", "total".
                from tinyarch_lab.optim.internal_medicine import _SPECIAL_ROLES

                by_id: dict[int, set[str]] = {}
                for role, items in role_map.items():
                    for _, p in items:
                        by_id.setdefault(id(p), set()).add(role)
                role_buf_sums: dict[str, dict[str, tuple[float, int]]] = {}
                seen_params: set[int] = set()
                for name, p in params.items():
                    if id(p) in seen_params or name not in self._weights:
                        continue
                    seen_params.add(id(p))
                    entry = opt_states.get(p, {})
                    if not entry:
                        continue
                    membership = by_id.get(id(p), set()).copy()
                    if "embedding" in membership:
                        membership.add("embed")
                    if "router" in membership:
                        membership.add("moe_router")
                    membership.discard("matrix")
                    non_matrix = p.ndim < 2 or bool(membership & (_SPECIAL_ROLES | {"non_matrix"}))
                    membership.update(("total", "non_matrix" if non_matrix else "matrix"))
                    for bname in ("momentum_buffer", "exp_avg_slow", "fast", "slow"):
                        bt = entry.get(bname)
                        if isinstance(bt, Tensor) and bt.numel():
                            loc = _local_tensor(bt.detach()).float()
                            sq = float(loc.square().sum())
                            cnt = loc.numel()
                            for role in membership:
                                if role in result["role_step_dynamics"]:
                                    r_map = role_buf_sums.setdefault(role, {})
                                    prev_sq, prev_n = r_map.get(bname, (0.0, 0))
                                    r_map[bname] = (prev_sq + sq, prev_n + cnt)
                for role, r_bufs in role_buf_sums.items():
                    role_entry = result["role_step_dynamics"][role]
                    for bname, (sq, n) in r_bufs.items():
                        if n > 0:
                            role_entry[f"{bname}_rms"] = math.sqrt(sq / n)
                    if role_entry.get("m_rms") is None:
                        if "momentum_buffer" in r_bufs and r_bufs["momentum_buffer"][1] > 0:
                            role_entry["m_rms"] = math.sqrt(r_bufs["momentum_buffer"][0] / r_bufs["momentum_buffer"][1])
                            role_entry["moment_elements"] = r_bufs["momentum_buffer"][1]
                        elif "fast" in r_bufs and r_bufs["fast"][1] > 0:
                            role_entry["m_rms"] = math.sqrt(r_bufs["fast"][0] / r_bufs["fast"][1])
                            role_entry["moment_elements"] = r_bufs["fast"][1]
        if pre_clip_role_stats is not None:
            result["pre_clip_role_stats"] = pre_clip_role_stats
            stats = [pre_clip_role_stats["total"]] if "total" in pre_clip_role_stats else pre_clip_role_stats.values()
            counted = [entry for entry in stats if entry.get("exact_zero_grad_frac") is not None]
            size = sum(entry.get("numel", 0) for entry in counted)
            if size:
                result["exact_zero_grad_frac"] = (
                    sum(entry["exact_zero_grad_frac"] * entry["numel"] for entry in counted) / size
                )
        for key in _SCALAR_OBSERVATIONS:
            source = key if key in observations else _LINEAR_ALIASES.get(key, key)
            reduction = "min" if key.endswith("_min") else "mean" if key.endswith(("_mean", "_frac")) else "max"
            metric = _reduce(observations, (source,), reduction)
            if metric is not None:
                result[key] = metric
        pairs = _reduce(observations, ("cross_loop_jaccard_valid_pairs", "cross_loop_valid_pairs"))
        if pairs == 0:
            result["cross_loop_jaccard"] = None
        if lr_val is not None and math.isfinite(lr_val) and lr_val >= 0.0:
            total_norm = float(current_by_role.get("total", 0.0))
            result["effective_learning_rate"] = float(lr_val) / max(total_norm * total_norm, 1e-30)
        if pre_clip_grad_norm is not None:
            result["pre_clip_grad_norm"] = float(pre_clip_grad_norm)
        if loss is not None:
            result["loss"] = float(loss)
        attn_tie = _reduce(observations, ("attn_tie_max_frac",), "mean")
        if attn_tie is not None:
            result["attn_tie_max_frac"] = float(attn_tie)
        # Pre-normalization/residual observations expose outliers that a later
        # normalization can hide. Keep per-observation ratios before reducing.
        activation_names = (
            "pre_norm",
            "pre_norm_activations",
            "prenorm_activations",
            "pre_norm_hidden_states",
            "residual",
            "residual_activations",
            "residual_stream",
            "residual_states",
        )
        activation_ratios = []
        for name in activation_names:
            for value in observations.get(name, []):
                if isinstance(value, Tensor) and value.numel():
                    activation = value.detach().float()
                    rms = activation.square().mean().sqrt().clamp_min(1e-30)
                    activation_ratios.append(float(activation.abs().max() / rms))
        if activation_ratios:
            reported = result["absmax_to_rms"]
            result["absmax_to_rms"] = max(activation_ratios + ([] if reported is None else [reported]))
        hidden = _values(observations, "hidden_states", "hidden", "last_hidden_state")
        if hidden is not None:
            rms = float(hidden.square().mean().sqrt())
            if result["hidden_rms_max"] is None:
                result["hidden_rms_max"] = rms
            if result["absmax_to_rms"] is None:
                result["absmax_to_rms"] = float(hidden.abs().max()) / max(rms, 1e-30)
        # Sum counts across observations so each valid token has equal weight,
        # regardless of microbatch size. Each helper call sees the vocabulary axis.
        valid = observable_valid = ties_fp32 = ties_bf16 = ties_created = 0
        logit_dtypes = set()
        logit_sq = logit_absmax = logit_sum = 0.0
        logit_numel = logit_sat_count = 0
        cfg = getattr(model, "config", getattr(model, "cfg", None))
        logit_softcap = float(getattr(cfg, "logit_softcap", 0.0) or 0.0)
        eff_targets = (
            targets if targets is not None else (outputs.get("targets") if isinstance(outputs, Mapping) else None)
        )
        eff_teacher = (
            teacher_logits
            if teacher_logits is not None
            else (outputs.get("teacher_logits") if isinstance(outputs, Mapping) else None)
        )
        collapse_risks: list[float] = []
        cancel_risks: list[float] = []
        for scores in observations.get("logits", ()):
            if not isinstance(scores, Tensor) or not scores.ndim:
                continue
            stats = compute_bf16_logit_tie_stats(scores, targets=eff_targets)
            nonfinite |= bool(stats["nonfinite_positions"])
            valid += stats["valid_positions"]
            logit_dtypes.add(stats["source_dtype"])
            if stats["rounding_created_positions"] is not None:
                observable_valid += stats["valid_positions"]
                ties_fp32 += stats["tied_fp32_positions"]
                ties_created += stats["rounding_created_positions"]
            ties_bf16 += stats["tied_bf16_positions"]
            if scores.numel():
                values = _local_tensor(scores.detach()).float()
                finite_mask = torch.isfinite(values)
                finite_vals = values[finite_mask]
                if finite_vals.numel():
                    logit_sum += float(finite_vals.sum())
                    logit_numel += finite_vals.numel()
                    if logit_softcap > 0.0:
                        logit_sat_count += int((finite_vals.abs() >= 0.95 * logit_softcap).sum())
                    if result["absmax_to_rms"] is None:
                        logit_sq += float(finite_vals.square().sum())
                        logit_absmax = max(logit_absmax, float(finite_vals.abs().max()))
                if scores.shape[-1] >= 2 and bool(finite_mask.all()):
                    flat_s = _local_tensor(scores.detach()).reshape(-1, scores.shape[-1])
                    flat_teacher = None
                    if (
                        isinstance(eff_teacher, Tensor)
                        and eff_teacher.shape == scores.shape
                        and bool(torch.isfinite(eff_teacher).all())
                    ):
                        flat_teacher = _local_tensor(eff_teacher.detach()).reshape(-1, scores.shape[-1])
                    if isinstance(eff_targets, Tensor) and eff_targets.shape == scores.shape[:-1]:
                        flat_t_all = (
                            _local_tensor(eff_targets.detach()).to(device=flat_s.device, dtype=torch.long).reshape(-1)
                        )
                        valid_t = (flat_t_all >= 0) & (flat_t_all < scores.shape[-1])
                        if bool(valid_t.any()):
                            flat_s = flat_s[valid_t]
                            flat_t = flat_t_all[valid_t]
                            if flat_teacher is not None:
                                flat_teacher = flat_teacher[valid_t]
                        else:
                            flat_s = flat_s[:0]
                            flat_t = flat_t_all[:0]
                    else:
                        flat_t = flat_s.argmax(-1)
                    if flat_s.numel():
                        c_stats = detect_softmax_collapse_and_cancellation(flat_s, flat_t, teacher_logits=flat_teacher)
                        if c_stats["zero_grad_ratio"] is not None:
                            collapse_risks.append(float(c_stats["zero_grad_ratio"]))
                        if c_stats["cancellation_residual"] is not None:
                            cancel_risks.append(float(c_stats["cancellation_residual"]))
        if logit_numel:
            result["logit_mean"] = logit_sum / logit_numel
            if logit_softcap > 0.0:
                result["softcap_saturation_frac"] = logit_sat_count / logit_numel
            if result["absmax_to_rms"] is None:
                result["absmax_to_rms"] = logit_absmax / max(math.sqrt(logit_sq / logit_numel), 1e-30)
                result["absmax_to_rms_source"] = "logits"
        if collapse_risks:
            result["softmax_collapse_risk"] = max(collapse_risks)
        if cancel_risks:
            result["softmax_cancellation_residual"] = max(cancel_risks)
        if collapse_risks or cancel_risks:
            result["softmax_cancellation_risk"] = bool(
                (result.get("softmax_collapse_risk") or 0.0) > 0.01
                or (result.get("softmax_cancellation_residual") or 0.0) > 1e-4
            )
        result.update(
            bf16_logit_source_dtype=next(iter(logit_dtypes))
            if len(logit_dtypes) == 1
            else "mixed"
            if logit_dtypes
            else None,
            fp32_tie_argmax_rate=ties_fp32 / observable_valid if observable_valid else None,
            bf16_tie_argmax_rate=ties_bf16 / valid if valid else None,
            bf16_rounding_created_tie_rate=ties_created / observable_valid if observable_valid else None,
            bf16_tie_valid_positions=valid,
        )
        for key, value in self._moe_load_metrics(outputs, model, distributed_sync=distributed_sync).items():
            result[key] = value
        nonfinite |= result.get("moe_counts_valid") is False
        if result.get("moe_exposure_sufficient") and (result.get("moe_persistent_dead_frac") or 0) > 0.2:
            result["alerts"].append("persistent_dead_experts")
        direct_margin_p01 = _reduce(observations, ("moe_margin_p01",), "min")
        if direct_margin_p01 is not None:
            result["moe_margin_p01"] = direct_margin_p01
        else:
            margin_vals = _values(observations, "router_margins", "moe_margins", "moe_router_margins")
            if margin_vals is not None and margin_vals.numel():
                result["moe_margin_p01"] = float(torch.quantile(margin_vals, 0.01))
            else:
                margin_parts = []
                moe_mods = [m for m in model.modules() if hasattr(m, "top_k") and hasattr(m, "num_experts")]
                if moe_mods:
                    top_k_cfg = int(getattr(moe_mods[0], "top_k", 1) or 1)
                elif getattr(cfg, "ffn", "") in ("moe", "latent_moe"):
                    top_k_cfg = int(getattr(cfg, "moe_top_k", 1) or 1)
                else:
                    top_k_cfg = 1
                for rl_key in ("router_logits", "moe_router_logits", "router_scores", "moe_scores"):
                    for rl in observations.get(rl_key, ()):
                        if isinstance(rl, Tensor) and rl.ndim >= 2 and rl.shape[-1] >= 2:
                            rl_f = _local_tensor(rl.detach()).float()
                            k_idx = min(max(1, top_k_cfg), rl_f.shape[-1] - 1)
                            sorted_rl = rl_f.sort(dim=-1, descending=True).values
                            margin_parts.append((sorted_rl[..., k_idx - 1] - sorted_rl[..., k_idx]).reshape(-1))
                if margin_parts:
                    all_margins = torch.cat(margin_parts)
                    if all_margins.numel():
                        result["moe_margin_p01"] = float(torch.quantile(all_margins, 0.01))
        nll = _values(observations, "nll", "token_nll", "per_token_loss", "nll_per_token")
        if nll is not None:
            result["nll_p50"] = float(torch.quantile(nll, 0.50))
            result["nll_p95"] = float(torch.quantile(nll, 0.95))
            result["nll_p99"] = float(torch.quantile(nll, 0.99))
            result["nll_p99_9"] = float(torch.quantile(nll, 0.999))
            result["ce_gt_20_frac"] = float((nll > 20.0).float().mean())
        else:
            result["nll_p99"] = _reduce(observations, ("nll_p99",))
        if compute_svd:
            matrices = {
                name: _local_tensor(p)
                for name, p in params.items()
                if p.ndim >= 2 and p.numel() and not _is_dtensor_sharded(p)
            }
            ranks = {}
            sv_gaps = {}
            for name, matrix in matrices.items():
                spectrum = compute_sv_entropy_diagnostics(matrix, use_squared=True)
                if spectrum["unsquared_effective_rank"] is not None:
                    ranks[name] = spectrum["unsquared_effective_rank"]
                    sv_gaps[name] = spectrum["sv_entropy_gap"]
            result["effective_rank"] = sum(ranks.values()) / len(ranks) if ranks else None
            result["effective_rank_by_parameter"] = ranks
            result["sv_entropy_gap"] = sum(sv_gaps.values()) / len(sv_gaps) if sv_gaps else None
            result["sv_entropy_gap_by_parameter"] = sv_gaps
            from tinyarch_lab.models.macro.residual import HyperConnectionRouter

            intentional_zero = {
                id(mod.dynamic.weight)
                for mod in model.modules()
                if isinstance(mod, HyperConnectionRouter) and getattr(mod, "dynamic", None) is not None
            }
            intentional_zero.update(
                id(parameter) for name, parameter in params.items() if name.endswith("depth_queries")
            )
            if any(
                rank < 1.5 and min(params[name].shape) > 2 and id(params[name]) not in intentional_zero
                for name, rank in ranks.items()
            ):
                result["alerts"].append("rank_collapse")
        thresholds = {
            "grad_norm": (1e3, "gradient_explosion"),
            "update_to_weight_rms": (0.1, "excessive_effective_learning_rate"),
            "max_attn_logit": (100, "attention_logit_explosion"),
            "hidden_rms_max": (100, "hidden_state_explosion"),
            "absmax_to_rms": (100, "activation_outliers"),
            "moe_max_vio": (1, "moe_load_imbalance"),
            "moe_load_cv": (1, "moe_load_variation"),
            "moe_tie_ratio": (0.1, "router_ties"),
            "nll_p99": (50, "loss_tail_spike"),
        }
        for key, (threshold, alert) in thresholds.items():
            value = result[key]
            if value is not None and value > threshold:
                result["alerts"].append(alert)
        if result["attn_entropy"] is not None and result["attn_entropy"] < 0.01:
            result["alerts"].append("attention_entropy_collapse")
        state_norm = result.get("linear_state_norm")
        beta_max = result.get("linear_beta_max", result.get("linear_beta_mean"))
        if state_norm is not None and state_norm > 1e6:
            result["alerts"].append("linear_attention_state_explosion")
        if beta_max is not None and beta_max >= 1.95:
            result["alerts"].append("delta_rule_beta_near_two")
        core_hook_reductions = {
            "effective_beta_k_sq_max": "max",
            "beta_near_limit_frac": "mean",
            "kda_preclamp_min_log_decay": "min",
            "mola_loop_entropy": "mean",
            "mola_recency_mass": "mean",
            "loopres_window_entropy": "mean",
            "alf_depth_entropy": "mean",
            "final_loop_branch_entropy": "mean",
            "final_loop_max_branch_weight": "max",
        }
        for key, reduction in core_hook_reductions.items():
            if result.get(key) is None:
                metric = _reduce(observations, (key,), reduction)
                if metric is not None:
                    result[key] = metric
        for flag in ("kda_safe_gate_overflow_risk", "state_fro_overflow"):
            if result.get(flag) is None:
                if isinstance(outputs, Mapping) and isinstance(outputs.get(flag), bool):
                    result[flag] = outputs[flag]
                elif flag in observations:
                    bools = [v for v in observations[flag] if isinstance(v, bool)]
                    if bools:
                        result[flag] = any(bools)
        ext_monitors = outputs.get("extended_monitors") if isinstance(outputs, Mapping) else None
        if isinstance(ext_monitors, Mapping):
            for key, value in ext_monitors.items():
                existing = result.get(key)
                if existing is None or existing == [] or existing == {}:
                    result[key] = value
        nonfinite |= any(isinstance(v, float) and not math.isfinite(v) for v in result.values())
        nonfinite |= any(v is not None and not math.isfinite(v) for v in (state_norm, beta_max))
        if nonfinite:
            result["alerts"].append("nonfinite_weights_gradients_or_telemetry")
        normalized = cast("dict[str, Any]", _json_value(result))
        normalized["missing_metrics"] = [key for key, value in normalized.items() if value is None]
        self._weights.clear()
        return normalized

    def collect_rlvr_step(self, rlvr_metrics: Mapping[str, Any], step: int) -> dict[str, Any]:
        """Normalize RLVR rollout/trainer diagnostics for a step and emit health alerts."""
        if not isinstance(rlvr_metrics, Mapping):
            raise TypeError("rlvr_metrics must be a mapping")
        result: dict[str, Any] = {"step": int(step), "alerts": []}
        nonfinite = False
        for key, val in rlvr_metrics.items():
            k = str(key)
            if isinstance(val, Tensor):
                loc = _local_tensor(val)
                if loc.numel() == 1:
                    scalar = float(loc.item())
                    nonfinite |= not math.isfinite(scalar)
                    result[k] = scalar if math.isfinite(scalar) else None
                else:
                    result[k] = _json_value(loc)
            elif isinstance(val, bool):
                result[k] = bool(val)
            elif isinstance(val, (int, float)):
                fval = float(val) if isinstance(val, float) else val
                if isinstance(fval, float) and not math.isfinite(fval):
                    nonfinite = True
                    result[k] = None
                else:
                    result[k] = fval
            else:
                result[k] = _json_value(val)

        kl = result.get("rollout_train_kl")
        p95 = result.get("importance_ratio_p95")
        ess_ratio = result.get("importance_ess_ratio")
        if (
            (isinstance(kl, (int, float)) and kl > 0.1)
            or (isinstance(p95, (int, float)) and p95 > 5.0)
            or (isinstance(ess_ratio, (int, float)) and ess_ratio < 0.1)
        ):
            result["alerts"].append("rlvr_off_policy_drift")

        zv_frac = result.get("zero_variance_group_fraction")
        if isinstance(zv_frac, (int, float)) and zv_frac > 0.8:
            result["alerts"].append("rlvr_zero_variance_collapse")

        if result.get("router_replay_applicable") is True:
            rra = result.get("router_replay_agreement")
            if isinstance(rra, (int, float)) and rra < 0.8:
                result["alerts"].append("rlvr_router_replay_mismatch")

        trunc = result.get("truncation_rate")
        if isinstance(trunc, (int, float)) and trunc > 0.5:
            result["alerts"].append("rlvr_high_truncation")

        rep = result.get("repetition_rate")
        if isinstance(rep, (int, float)) and rep > 0.3:
            result["alerts"].append("rlvr_repetition_collapse")

        if nonfinite:
            result["alerts"].append("nonfinite_rlvr_metrics")
        result = _json_value(result)
        result["missing_metrics"] = [key for key, value in result.items() if value is None]
        return result


def _extract_role_norm_series(
    history: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, list[float]], dict[str, float]]:
    roles: list[str] = []
    seen_roles: set[str] = set()
    for entry in history:
        by_role = entry.get("weight_frobenius_by_role")
        if isinstance(by_role, Mapping):
            for role in by_role:
                rname = str(role)
                if rname not in seen_roles:
                    seen_roles.add(rname)
                    roles.append(rname)

    role_series: dict[str, list[float]] = {}
    role_inits: dict[str, float] = {}
    for role in roles:
        series: list[float] = []
        init_val: float | None = None
        last_val: float | None = None
        for entry in history:
            init_map = entry.get("weight_frobenius_init_by_role")
            if init_val is None and isinstance(init_map, Mapping) and role in init_map:
                init_val = float(init_map[role]) if init_map[role] is not None else math.nan
            by_role = entry.get("weight_frobenius_by_role")
            if isinstance(by_role, Mapping) and role in by_role:
                val = float(by_role[role]) if by_role[role] is not None else math.nan
                last_val = val
                series.append(val)
            elif last_val is not None:
                series.append(last_val)
            elif init_val is not None:
                series.append(init_val)
        if not series:
            continue
        role_series[role] = series
        role_inits[role] = series[0] if init_val is None else init_val
    return roles, role_series, role_inits


def _is_norm_invariant(series: Sequence[float], init_val: float) -> bool:
    if not series or not math.isfinite(init_val):
        return False
    end_val = series[-1]
    if not all(math.isfinite(v) for v in series):
        return False
    end_tol = max(1e-6, 1e-3 * max(abs(init_val), 1.0))
    flat_tol = 5e-3 * max(abs(init_val), 1e-6)
    max_dev = max(abs(v - init_val) for v in series)
    return abs(end_val - init_val) <= end_tol and max_dev <= flat_tol


def normalized_weight_norm_trajectories(history: Sequence[Mapping[str, Any]]) -> dict[str, list[float | None]]:
    """Compute (M_r(t) - M_r(0)) / (M_r(T) - M_r(0)) for each role in telemetry history."""
    if not history:
        return {}
    roles, role_series, role_inits = _extract_role_norm_series(history)
    trajectories: dict[str, list[float | None]] = {}
    for role in roles:
        series = role_series.get(role)
        if not series:
            continue
        m0 = role_inits[role]
        mt = series[-1]
        denom = mt - m0
        if not math.isfinite(m0) or not all(math.isfinite(v) for v in series):
            trajectories[role] = [None] * len(series)
        elif _is_norm_invariant(series, m0) or abs(denom) <= 1e-12:
            trajectories[role] = [0.0] * len(series)
        else:
            trajectories[role] = [float((v - m0) / denom) for v in series]
    return trajectories


def detect_role_norm_anomalies(
    history: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.25,
    spike_thresh: float = 0.5,
    max_rel_growth: float = 10.0,
    min_rel_floor: float = 0.25,
) -> dict[str, Any]:
    """Detect norm-trajectory shape divergence, mid-training spikes, explosions, and collapses.

    Norm-preserving roles whose norms remain flat within tolerance around their
    initial anchors are marked ``status="invariant"`` and are not flagged for
    shape deviation against growing roles.
    """
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if isinstance(spike_thresh, bool) or not math.isfinite(spike_thresh) or spike_thresh <= 0:
        raise ValueError("spike_thresh must be finite and positive")
    if isinstance(max_rel_growth, bool) or not math.isfinite(max_rel_growth) or max_rel_growth <= 1.0:
        raise ValueError("max_rel_growth must be finite and > 1.0")
    if isinstance(min_rel_floor, bool) or not math.isfinite(min_rel_floor) or not 0.0 <= min_rel_floor < 1.0:
        raise ValueError("min_rel_floor must lie in [0.0, 1.0)")

    roles, role_series, role_inits = _extract_role_norm_series(history)
    trajectories = normalized_weight_norm_trajectories(history)
    ref = trajectories.get("total")
    deviations: dict[str, float | None] = {}
    anomalous_roles: list[str] = []
    invariant_roles: list[str] = []
    role_statuses: dict[str, str] = {}
    failure_modes: dict[str, list[str]] = {}
    n_steps = len(ref) if ref else 0

    total_series = role_series.get("total")
    total_finite = bool(
        total_series and math.isfinite(role_inits["total"]) and all(math.isfinite(v) for v in total_series)
    )

    for role in roles:
        series = role_series.get(role)
        traj = trajectories.get(role)
        if not series or traj is None:
            continue
        if not math.isfinite(role_inits[role]) or not all(math.isfinite(v) for v in series):
            failure_modes[role] = ["nonfinite_norm"]
            role_statuses[role] = "anomalous"
            if role != "total":
                deviations[role] = None
            anomalous_roles.append(role)
            continue
        if ref is None or len(traj) != n_steps:
            continue
        m0 = role_inits[role]
        mt = series[-1]
        if _is_norm_invariant(series, m0):
            invariant_roles.append(role)
            role_statuses[role] = "invariant"
            if role != "total":
                deviations[role] = 0.0
            continue

        reasons: list[str] = []
        base = max(abs(m0), 1e-6)
        max_abs_dev = max(abs(v - m0) for v in series)
        end_abs_diff = abs(mt - m0)
        near_zero_endpoint = end_abs_diff <= max(1e-6, 1e-3 * max(abs(m0), 1.0))
        if abs(m0) > 1e-6:
            if (max_abs_dev / base) > spike_thresh and (near_zero_endpoint or max_abs_dev > 1.5 * end_abs_diff):
                reasons.append("mid_training_reversion_spike")
            if (max(series) / base) > max_rel_growth:
                reasons.append("relative_magnitude_explosion")
            if (mt / abs(m0)) < min_rel_floor:
                reasons.append("monotone_norm_collapse")
        else:
            if max(abs(v) for v in series) > 1e3:
                reasons.append("relative_magnitude_explosion")

        if role != "total" and total_finite:
            rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(traj, ref) if a is not None and b is not None) / n_steps)
            deviations[role] = float(rms)
            if rms > threshold:
                reasons.append("trajectory_shape_deviation")
        elif role != "total":
            deviations[role] = 0.0

        if reasons:
            failure_modes[role] = reasons
            role_statuses[role] = "anomalous"
            if role != "total":
                anomalous_roles.append(role)
        else:
            role_statuses[role] = "healthy"

    return {
        "deviations": deviations,
        "anomalous_roles": anomalous_roles,
        "invariant_roles": invariant_roles,
        "role_statuses": role_statuses,
        "failure_modes": failure_modes,
        "threshold": float(threshold),
    }


def check_attention_key_shift_invariance(
    q: Tensor, k: Tensor, v: Tensor, shift_vec: Tensor, dtype=torch.bfloat16
) -> dict[str, float]:
    """Measure K-shift forward and gradient invariance in FP32 and ``dtype``.

    Uses noncausal scaled attention and a squared-output scalar objective.
    Low-precision operands are rounded before FP32 reductions. Inputs and
    their existing gradients are unchanged, including inside no_grad contexts.
    """
    if min(q.ndim, k.ndim, v.ndim) < 2 or q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible attention dimensions")
    shift = torch.as_tensor(shift_vec, device=k.device)
    if shift.shape != (k.shape[-1],):
        raise ValueError("shift_vec must have the key feature width")
    result = {}
    with torch.inference_mode(False), torch.enable_grad():
        for label, precision in (("fp32", torch.float32), ("low_precision", dtype)):
            outputs, gradients = [], []
            for shifted in (False, True):
                key = (
                    (k.detach().float() + (shift.float() if shifted else 0))
                    .to(precision)
                    .float()
                    .clone()
                    .requires_grad_(True)
                )
                query = q.detach().to(precision).float().clone()
                value = v.detach().to(precision).float().clone()
                output = (query @ key.mT / math.sqrt(q.shape[-1])).softmax(-1) @ value
                (grad,) = torch.autograd.grad(output.square().sum(), key)
                outputs.append(output.detach())
                gradients.append(grad.detach())
            result[label + "_forward_max_abs_diff"] = float((outputs[0] - outputs[1]).abs().max())
            result[label + "_key_grad_sum_max_abs"] = max(float(g.sum(-2).abs().max()) for g in gradients)
            result[label + "_gradient_max_abs_diff"] = float((gradients[0] - gradients[1]).abs().max())
    return result


def _mad_zscore(history: deque[float], value: float) -> float | None:
    if len(history) < 3 or not math.isfinite(value):
        return None
    med = statistics.median(history)
    mad = statistics.median(abs(x - med) for x in history)
    scale = max(1.4826 * mad, abs(med) * 1e-4, 1e-8)
    return (value - med) / scale


def _role_groups(model) -> dict[str, list[Tensor]]:
    if hasattr(model, "parameter_groups_by_role"):
        return {k: list(v) for k, v in model.parameter_groups_by_role().items() if v}
    groups: dict[str, list[Tensor]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lm_head" in name:
            role = "lm_head"
        elif "embed" in name:
            role = "embedding"
        elif "norm" in name:
            role = "norm_1d"
        elif "router" in name or "gate" in name:
            role = "router" if p.ndim == 2 else "gate_1d"
        elif p.ndim == 2:
            role = "matrix_muon"
        else:
            role = "norm_1d"
        groups.setdefault(role, []).append(p)
    return groups


class SpikeForensicsTracker:
    """Rolling EMA/MAD spike detector and per-role root-cause classifier.

    Tracks per-role ``w_rms``, ``g_rms``, and ``gw_prod = mean(w * g)`` to distinguish
    ``nonfinite_corruption``, ``attention_logit_explosion``,
    ``activation_outlier_cascade``, ``benign_wd_end_of_training_grad_rise``,
    and ``bad_batch_data_outlier``.
    """

    def __init__(
        self,
        *,
        window_size: int = 50,
        ema_beta: float = 0.9,
        mad_z_thresh: float = 5.0,
        min_history: int = 5,
        attn_logit_thresh: float = 80.0,
        absmax_thresh: float = 50.0,
    ):
        if isinstance(window_size, bool) or window_size < 3:
            raise ValueError("window_size must be an integer >= 3")
        if isinstance(min_history, bool) or min_history < 3:
            raise ValueError("min_history must be an integer >= 3")
        if not math.isfinite(ema_beta) or not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must lie in [0, 1)")
        if not math.isfinite(mad_z_thresh) or mad_z_thresh <= 0:
            raise ValueError("mad_z_thresh must be positive")
        self.window_size = window_size
        self.ema_beta = ema_beta
        self.mad_z_thresh = mad_z_thresh
        self.min_history = min_history
        self.attn_logit_thresh = attn_logit_thresh
        self.absmax_thresh = absmax_thresh
        self._loss_hist: deque[float] = deque(maxlen=window_size)
        self._grad_hist: deque[float] = deque(maxlen=window_size)
        self._attn_hist: deque[float] = deque(maxlen=window_size)
        self._absmax_hist: deque[float] = deque(maxlen=window_size)
        self._loss_ema: float | None = None
        self._grad_ema: float | None = None
        self._max_lr_seen: float | None = None
        self._initial_role_w_rms: dict[str, float] = {}

    @torch.no_grad()
    def observe_step(
        self,
        model,
        step: int,
        loss: float | Tensor,
        *,
        outputs: dict[str, Any] | None = None,
        lr: float | None = None,
        max_lr: float | None = None,
        weight_decay: float | None = None,
        max_attn_logit: float | None = None,
        absmax_to_rms: float | None = None,
        pre_clip_grad_norm: float | None = None,
        pre_clip_role_stats: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        loss_val = float(loss.detach()) if isinstance(loss, Tensor) else float(loss)
        observations = _observations(outputs) if outputs is not None else {}
        if max_attn_logit is None:
            max_attn_logit = _reduce(observations, ("max_attn_logit", "max_attn_logits", "attn_logit_max", "max_logit"))
        if absmax_to_rms is None:
            absmax_to_rms = _reduce(observations, ("absmax_to_rms", "hidden_absmax_to_rms"))
        if absmax_to_rms is None and outputs is not None:
            act_names = (
                "pre_norm",
                "pre_norm_activations",
                "prenorm_activations",
                "pre_norm_hidden_states",
                "residual",
                "residual_activations",
                "residual_stream",
                "residual_states",
            )
            act_ratios = []
            for aname in act_names:
                for val in observations.get(aname, []):
                    if isinstance(val, Tensor) and val.numel():
                        act = val.detach().float()
                        act_rms = act.square().mean().sqrt().clamp_min(1e-30)
                        act_ratios.append(float(act.abs().max() / act_rms))
            if act_ratios:
                absmax_to_rms = max(act_ratios)
            else:
                hidden = _values(observations, "hidden_states", "hidden", "last_hidden_state", "logits")
                if hidden is not None:
                    rms = float(hidden.square().mean().sqrt())
                    absmax_to_rms = float(hidden.abs().max()) / max(rms, 1e-30)

        nonfinite = not math.isfinite(loss_val)
        if max_attn_logit is not None and not math.isfinite(max_attn_logit):
            nonfinite = True
        if absmax_to_rms is not None and not math.isfinite(absmax_to_rms):
            nonfinite = True

        roles = _role_groups(model)
        per_role: dict[str, dict[str, float | int | None]] = {}
        total_grad_sq = 0.0
        for role, params in roles.items():
            w_sq = 0.0
            g_sq = 0.0
            gw_sum = 0.0
            numel = 0
            sh_w_sq = 0.0
            sh_g_sq = 0.0
            sh_gw_sum = 0.0
            sh_numel = 0
            has_sharded = False
            sharded_dev: torch.device | None = None
            has_grad = False
            for p in params:
                p_det = p.detach()
                sharded_p = _is_dtensor_sharded(p_det)
                pf = _local_tensor(p_det).float()
                if not bool(torch.isfinite(pf).all()):
                    nonfinite = True
                pw_sq = float(pf.square().sum())
                p_numel = pf.numel()
                if sharded_p:
                    has_sharded = True
                    sharded_dev = pf.device
                    sh_w_sq += pw_sq
                    sh_numel += p_numel
                else:
                    w_sq += pw_sq
                    numel += p_numel
                if p.grad is not None:
                    has_grad = True
                    g_det = p.grad.detach()
                    sharded_g = _is_dtensor_sharded(g_det) or sharded_p
                    g = _local_tensor(g_det)
                    if g.is_sparse:
                        g = g.coalesce()
                        gf = g.values().float()
                        indexed_weights = pf[tuple(g.indices().unbind(0))]
                        pgw = float((indexed_weights * gf).sum())
                    else:
                        gf = g.float()
                        pgw = float((pf * gf).sum())
                    if not bool(torch.isfinite(gf).all()):
                        nonfinite = True
                    pg_sq = float(gf.square().sum())
                    if sharded_g:
                        has_sharded = True
                        sharded_dev = gf.device
                        sh_g_sq += pg_sq
                        sh_gw_sum += pgw
                    else:
                        g_sq += pg_sq
                        gw_sum += pgw
            if has_sharded:
                w_sq += _all_reduce_sum(sh_w_sq, sharded_dev)
                g_sq += _all_reduce_sum(sh_g_sq, sharded_dev)
                gw_sum += _all_reduce_sum(sh_gw_sum, sharded_dev)
                numel += int(round(_all_reduce_sum(float(sh_numel), sharded_dev)))
            total_grad_sq += g_sq
            w_rms = math.sqrt(w_sq / max(1, numel)) if numel else 0.0
            g_rms = math.sqrt(g_sq / max(1, numel)) if (has_grad and numel) else None
            gw_prod = (gw_sum / max(1, numel)) if has_grad and numel else None
            if pre_clip_role_stats is not None and role in pre_clip_role_stats:
                stats = pre_clip_role_stats[role]
                g_rms = stats.get("g_rms", g_rms)
                gw_prod = stats.get("gw_prod", gw_prod)
                nonfinite |= any(v is not None and not math.isfinite(v) for v in (g_rms, gw_prod))
            if role not in self._initial_role_w_rms and math.isfinite(w_rms):
                self._initial_role_w_rms[role] = w_rms
            per_role[role] = {
                "w_rms": w_rms,
                "g_rms": g_rms,
                "gw_prod": gw_prod,
                "numel": numel,
            }

        grad_norm = math.sqrt(total_grad_sq) if math.isfinite(total_grad_sq) else float("nan")
        post_clip_grad_norm = grad_norm
        if pre_clip_grad_norm is not None:
            grad_norm = float(pre_clip_grad_norm)
        if not math.isfinite(grad_norm):
            nonfinite = True

        if lr is not None and math.isfinite(lr) and lr > 0:
            self._max_lr_seen = lr if self._max_lr_seen is None else max(self._max_lr_seen, lr)
        ref_max_lr = max_lr if max_lr is not None else self._max_lr_seen

        loss_z = _mad_zscore(self._loss_hist, loss_val) if len(self._loss_hist) >= self.min_history else None
        grad_z = _mad_zscore(self._grad_hist, grad_norm) if len(self._grad_hist) >= self.min_history else None
        attn_z = (
            _mad_zscore(self._attn_hist, max_attn_logit)
            if max_attn_logit is not None and len(self._attn_hist) >= self.min_history
            else None
        )
        absmax_z = (
            _mad_zscore(self._absmax_hist, absmax_to_rms)
            if absmax_to_rms is not None and len(self._absmax_hist) >= self.min_history
            else None
        )

        loss_spike = (loss_z is not None and loss_z >= self.mad_z_thresh) or (
            self._loss_ema is not None
            and math.isfinite(loss_val)
            and loss_val > max(1.5 * self._loss_ema, self._loss_ema + 0.5)
        )
        grad_spike = (grad_z is not None and grad_z >= self.mad_z_thresh) or (
            self._grad_ema is not None and math.isfinite(grad_norm) and grad_norm > 1.8 * self._grad_ema
        )
        grad_rise = grad_spike or (
            (grad_z is not None and grad_z >= 2.5)
            or (self._grad_ema is not None and math.isfinite(grad_norm) and grad_norm > 1.25 * self._grad_ema)
        )
        attn_exploded = (
            max_attn_logit is not None
            and math.isfinite(max_attn_logit)
            and (
                max_attn_logit > self.attn_logit_thresh
                or (attn_z is not None and attn_z >= self.mad_z_thresh and max_attn_logit > 25.0)
            )
        )
        activation_exploded = (
            absmax_to_rms is not None
            and math.isfinite(absmax_to_rms)
            and (
                absmax_to_rms > self.absmax_thresh
                or (absmax_z is not None and absmax_z >= self.mad_z_thresh and absmax_to_rms > 15.0)
            )
        )
        lr_decayed = lr is not None and ref_max_lr is not None and ref_max_lr > 0 and (lr / ref_max_lr) <= 0.4
        matrix_shrunk = any(
            role in self._initial_role_w_rms
            and (w_rms_val := per_role[role]["w_rms"]) is not None
            and w_rms_val < self._initial_role_w_rms[role] * 0.98
            for role in ("matrix_muon",)
            if role in per_role
        )
        if weight_decay is None:
            weight_decay = _reduce(observations, ("weight_decay",))
        benign_wd_rise = (
            not nonfinite
            and not attn_exploded
            and not activation_exploded
            and not loss_spike
            and weight_decay is not None
            and math.isfinite(weight_decay)
            and weight_decay > 0
            and self._grad_ema is not None
            and grad_norm <= 2 * self._grad_ema
            and grad_rise
            and (lr_decayed or matrix_shrunk)
        )

        candidates: list[str] = []
        if nonfinite:
            candidates.append("nonfinite_corruption")
        if attn_exploded:
            candidates.append("attention_logit_explosion")
        if activation_exploded:
            candidates.append("activation_outlier_cascade")
        if benign_wd_rise:
            candidates.append("benign_wd_end_of_training_grad_rise")
        if (loss_spike or grad_spike) and not (nonfinite or attn_exploded or activation_exploded or benign_wd_rise):
            candidates.append("bad_batch_data_outlier")

        root_cause = candidates[0] if candidates else "healthy"
        spike_detected = root_cause in {
            "nonfinite_corruption",
            "attention_logit_explosion",
            "activation_outlier_cascade",
            "bad_batch_data_outlier",
        }
        benign = root_cause == "benign_wd_end_of_training_grad_rise"

        recommendations: list[str] = []
        if root_cause == "nonfinite_corruption":
            recommendations.append("Rollback to last finite checkpoint; inspect precision/overflow.")
        elif root_cause == "attention_logit_explosion":
            recommendations.append("Enable QK-Norm, MuonClip/QK-Clip, or logit softcapping.")
        elif root_cause == "activation_outlier_cascade":
            recommendations.append("Inspect pre-norm residuals, SwiGLU clamp, or RHT/quantization scale.")
        elif root_cause == "benign_wd_end_of_training_grad_rise":
            recommendations.append(
                "No action needed: expected grad-norm rise under LR decay + weight decay without loss spike."
            )
        elif root_cause == "bad_batch_data_outlier":
            recommendations.append("Skip or replay batch; inspect token NLL tail for corrupted document.")

        # Update rolling baselines only when state is finite and not a catastrophic loss spike.
        if not nonfinite and not spike_detected:
            self._loss_hist.append(loss_val)
            self._grad_hist.append(grad_norm)
            self._loss_ema = (
                loss_val
                if self._loss_ema is None
                else self.ema_beta * self._loss_ema + (1.0 - self.ema_beta) * loss_val
            )
            self._grad_ema = (
                grad_norm
                if self._grad_ema is None
                else self.ema_beta * self._grad_ema + (1.0 - self.ema_beta) * grad_norm
            )
            if max_attn_logit is not None:
                self._attn_hist.append(max_attn_logit)
            if absmax_to_rms is not None:
                self._absmax_hist.append(absmax_to_rms)

        return cast(
            "dict[str, Any]",
            _json_value(
                {
                    "step": int(step),
                    "loss": loss_val,
                    "post_clip_grad_norm": post_clip_grad_norm,
                    "weight_decay": weight_decay,
                    "grad_norm": grad_norm,
                    "lr": lr,
                    "loss_ema": self._loss_ema,
                    "grad_ema": self._grad_ema,
                    "loss_mad_z": loss_z,
                    "grad_mad_z": grad_z,
                    "max_attn_logit": max_attn_logit,
                    "absmax_to_rms": absmax_to_rms,
                    "per_role": per_role,
                    "spike_detected": spike_detected,
                    "benign": benign,
                    "root_cause": root_cause,
                    "candidates": candidates,
                    "recommendations": recommendations,
                }
            ),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-safe rolling baseline and history state for checkpointing."""
        return {
            "version": 1,
            "window_size": self.window_size,
            "ema_beta": self.ema_beta,
            "mad_z_thresh": self.mad_z_thresh,
            "min_history": self.min_history,
            "attn_logit_thresh": self.attn_logit_thresh,
            "absmax_thresh": self.absmax_thresh,
            "loss_hist": list(self._loss_hist),
            "grad_hist": list(self._grad_hist),
            "attn_hist": list(self._attn_hist),
            "absmax_hist": list(self._absmax_hist),
            "loss_ema": self._loss_ema,
            "grad_ema": self._grad_ema,
            "max_lr_seen": self._max_lr_seen,
            "initial_role_w_rms": dict(self._initial_role_w_rms),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore rolling baselines, histories, and initial role RMS references."""
        if not isinstance(state, dict):
            raise ValueError("SpikeForensicsTracker state must be a mapping")
        self._loss_hist = deque((float(x) for x in state.get("loss_hist", ())), maxlen=self.window_size)
        self._grad_hist = deque((float(x) for x in state.get("grad_hist", ())), maxlen=self.window_size)
        self._attn_hist = deque((float(x) for x in state.get("attn_hist", ())), maxlen=self.window_size)
        self._absmax_hist = deque((float(x) for x in state.get("absmax_hist", ())), maxlen=self.window_size)
        loss_ema = state.get("loss_ema")
        grad_ema = state.get("grad_ema")
        max_lr_seen = state.get("max_lr_seen")
        self._loss_ema = None if loss_ema is None else float(loss_ema)
        self._grad_ema = None if grad_ema is None else float(grad_ema)
        self._max_lr_seen = None if max_lr_seen is None else float(max_lr_seen)
        init_rms = state.get("initial_role_w_rms", {})
        if not isinstance(init_rms, dict):
            raise ValueError("initial_role_w_rms must be a mapping")
        self._initial_role_w_rms = {str(k): float(v) for k, v in init_rms.items()}
