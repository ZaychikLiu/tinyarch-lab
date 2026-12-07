"""Specialist monitor for numerical precision, logit saturation, softmax collapse, and RLVR health."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn

from tinyarch_lab.models.lm import ModularBlock
from tinyarch_lab.optim.internal_medicine import compute_rlvr_internal_medicine
from tinyarch_lab.optim.precision import _blocks, _e4m3, fast_hadamard_transform, quantize_dequantize
from tinyarch_lab.optim.telemetry import detect_softmax_collapse_and_cancellation

from .base import SpecialistMonitor, is_observable, to_strict_json

_FORMAT_LIMITS: dict[str, float] = {
    "fp32": float(torch.finfo(torch.bfloat16).max),
    "bf16": float(torch.finfo(torch.bfloat16).max),
    "fp16": float(torch.finfo(torch.float16).max),
    "fp8_tensor": 448.0,
    "fp8_block": 448.0,
    "mxfp8": 448.0,
    "mxfp4_rht": 6.0,
    "nvfp4": 6.0,
    "four_over_six": 6.0,
}
_SCALED_FORMATS = frozenset({"fp8_tensor", "fp8_block", "mxfp8", "mxfp4_rht", "nvfp4", "four_over_six"})


def _scaled_exceedance(x_safe: Tensor, finite: Tensor, mode: str) -> float:
    """Compute post-scale representable-range exceedance rate for scaled formats."""
    tiny = torch.finfo(torch.float32).tiny
    y = x_safe.reshape(1) if x_safe.ndim == 0 else x_safe
    fin = finite.reshape(1) if finite.ndim == 0 else finite
    limit = _FORMAT_LIMITS[mode]
    if mode == "fp8_tensor":
        peak = y.abs().max()
        scale = (peak / limit).clamp_min(tiny)
        max_repr = limit * scale * (1.0 + 1e-6)
        return float((y.abs() > max_repr)[fin].float().mean().item())
    if mode == "mxfp4_rht":
        y_rht = fast_hadamard_transform(y)
        blocks, width = _blocks(y_rht, 32)
        raw_scale = (blocks.abs().amax(-1, keepdim=True) / limit).clamp_min(tiny)
        scale = torch.pow(2.0, torch.ceil(torch.log2(raw_scale)).clamp(-127, 127))
        max_repr = (limit * scale).expand_as(blocks).flatten(-2)[..., :width].reshape_as(y_rht) * (1.0 + 1e-6)
        return float((y_rht.abs() > max_repr).float().mean().item())
    size = {"fp8_block": 128, "mxfp8": 32, "nvfp4": 16, "four_over_six": 32}[mode]
    blocks, width = _blocks(y, size)
    raw_scale = (blocks.abs().amax(-1, keepdim=True) / limit).clamp_min(tiny)
    if mode in ("mxfp8", "four_over_six"):
        scale = torch.pow(2.0, torch.ceil(torch.log2(raw_scale)).clamp(-127, 127))
        tol = 1.0 + 1e-6
    elif mode == "nvfp4":
        tensor_scale = (raw_scale.max() / 448.0).clamp_min(tiny)
        scale = (_e4m3(raw_scale / tensor_scale) * tensor_scale).clamp_min(tiny)
        # Allow E4M3 scale half-ULP (~6.25%) rounding without triggering false positives.
        tol = 1.1
    else:  # fp8_block
        scale = raw_scale
        tol = 1.0 + 1e-6
    max_repr = (limit * scale).expand_as(blocks).flatten(-2)[..., :width].reshape_as(y) * tol
    return float((y.abs() > max_repr)[fin].float().mean().item())


class PrecisionAndRLVRMonitor(SpecialistMonitor):
    """Monitors quantization exceedance/underflow, logit softcap/softmax collapse, and RLVR health."""

    name = "precision_rlvr"

    def __init__(self, *, quant_mode: str | None = None) -> None:
        self._explicit_quant_mode = quant_mode
        self._quant_mode: str = quant_mode or "bf16"
        self._logit_softcap: float = 0.0

        self._quant_exceedances: list[float] = []
        self._quant_endpoints: list[float] = []
        self._quant_underflows: list[float] = []

        self._logit_means: list[float] = []
        self._softcap_sats: list[float] = []
        self._zero_grad_ratios: list[float] = []
        self._cancellation_residuals: list[float] = []
        self._softmax_cancellation_risk: bool | None = None

        self._rlvr_snapshots: list[dict[str, Any]] = []
        self._baseline_entropy: float | None = None

    def reset(self) -> None:
        self._quant_exceedances.clear()
        self._quant_endpoints.clear()
        self._quant_underflows.clear()
        self._logit_means.clear()
        self._softcap_sats.clear()
        self._zero_grad_ratios.clear()
        self._cancellation_residuals.clear()
        self._softmax_cancellation_risk = None
        self._rlvr_snapshots.clear()
        self._baseline_entropy = None

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        cfg = getattr(model, "config", None)
        if self._explicit_quant_mode is not None:
            self._quant_mode = self._explicit_quant_mode
        elif cfg is not None:
            psim = getattr(cfg, "precision_sim", "fp32")
            self._quant_mode = psim if psim != "fp32" else "bf16"
        self._logit_softcap = float(getattr(cfg, "logit_softcap", 0.0) or 0.0) if cfg is not None else 0.0

        register_hook(model, self._on_model)
        for module in model.modules():
            if included is not None and module not in included:
                continue
            if batched_experts is not None and module in batched_experts:
                continue
            if isinstance(module, ModularBlock):
                register_hook(module, self._on_block)

    @torch.no_grad()
    def observe_tensor(self, tensor: Tensor, *, mode: str | None = None) -> None:
        """Record quantization exceedance, endpoint saturation, and underflow-to-zero rates."""
        if not is_observable(tensor) or not tensor.is_floating_point():
            return
        eff_mode = mode or self._quant_mode
        if eff_mode not in _FORMAT_LIMITS:
            eff_mode = "bf16"
        x = tensor.detach().float()
        finite = torch.isfinite(x)
        if not bool(finite.any()):
            return
        x_safe = torch.where(finite, x, torch.zeros_like(x))
        limit = _FORMAT_LIMITS[eff_mode]
        q_mode = "bf16" if eff_mode == "fp32" else eff_mode
        qdq = quantize_dequantize(x_safe, q_mode).float()
        nonzero = finite & (x_safe != 0)
        if bool(nonzero.any()):
            underflow = float(((qdq == 0) & nonzero).float().sum().item() / nonzero.float().sum().clamp_min(1).item())
        else:
            underflow = 0.0
        self._quant_underflows.append(underflow)

        xf = x_safe[finite]
        if q_mode in _SCALED_FORMATS:
            self._quant_exceedances.append(_scaled_exceedance(x_safe, finite, q_mode))
            peak = float(xf.abs().max().item())
            if peak > 0.0:
                thresh = (440.0 / 448.0 if limit == 448.0 else 5.5 / 6.0) * peak
                endpoint = float((xf.abs() >= thresh).float().mean().item())
            else:
                endpoint = 0.0
        else:
            self._quant_exceedances.append(float((xf.abs() > limit).float().mean().item()))
            endpoint = float((xf.abs() >= 0.99 * limit).float().mean().item())
        self._quant_endpoints.append(endpoint)

    def observe_logits(
        self,
        logits: Tensor,
        *,
        targets: Tensor | None = None,
        teacher_logits: Tensor | None = None,
        softcap: float | None = None,
    ) -> None:
        """Record logit mean, softcap saturation, and optional softmax collapse/cancellation."""
        if not is_observable(logits):
            return
        lf = logits.detach().float()
        finite_mask = torch.isfinite(lf)
        if bool(finite_mask.any()):
            self._logit_means.append(float(lf[finite_mask].mean().item()))
        cap = self._logit_softcap if softcap is None else float(softcap)
        if cap > 0.0 and bool(finite_mask.any()):
            sat = float((lf[finite_mask].abs() >= 0.95 * cap).float().mean().item())
            self._softcap_sats.append(sat)
        elif cap <= 0.0:
            self._softcap_sats.append(0.0)

        if (
            targets is not None
            and is_observable(targets)
            and logits.shape[:-1] == targets.shape
            and logits.shape[-1] >= 2
        ):
            flat_logits = lf.reshape(-1, lf.shape[-1])
            flat_targets = targets.detach().to(torch.long).reshape(-1)
            valid = (flat_targets >= 0) & (flat_targets < lf.shape[-1]) & torch.isfinite(flat_logits).all(dim=-1)
            if bool(valid.any()):
                v_logits = flat_logits[valid]
                v_targets = flat_targets[valid]
                v_teacher = (
                    teacher_logits.detach().float().reshape(-1, lf.shape[-1])[valid]
                    if teacher_logits is not None and is_observable(teacher_logits)
                    else None
                )
                diag = detect_softmax_collapse_and_cancellation(v_logits, v_targets, teacher_logits=v_teacher)
                z_ratio = float(diag["zero_grad_ratio"] or 0.0)
                self._zero_grad_ratios.append(z_ratio)
                c_res = diag.get("cancellation_residual")
                if c_res is not None:
                    self._cancellation_residuals.append(float(c_res))
                risk = bool(z_ratio > 0.01 or (c_res is not None and float(c_res) > 1e-4))
                self._softmax_cancellation_risk = (
                    risk if self._softmax_cancellation_risk is None else bool(self._softmax_cancellation_risk or risk)
                )

    def _on_block(
        self,
        module: ModularBlock,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        out = output[0] if isinstance(output, tuple) else output
        if is_observable(out):
            self.observe_tensor(out)

    def _on_model(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if isinstance(output, Mapping) and is_observable(output.get("logits")):
            targets = kwargs.get("targets") if kwargs else None
            if targets is None and len(args) > 1 and isinstance(args[1], Tensor):
                targets = args[1]
            self.observe_logits(output["logits"], targets=targets)

    def ingest_rlvr_snapshot(
        self,
        snapshot: Mapping[str, Any] | None = None,
        *,
        logp_train: Tensor | None = None,
        logp_rollout: Tensor | None = None,
        rewards: Tensor | None = None,
        completion_mask: Tensor | None = None,
        group_size: int | None = None,
        k_eval: int | None = None,
        router_match_mask: Tensor | None = None,
        router_replay_applicable: bool | None = None,
        staleness: Tensor | Sequence[float] | None = None,
        avg_staleness: float | None = None,
        max_staleness: float | None = None,
        policy_entropy: float | None = None,
        ref_entropy: float | None = None,
        entropy_drift: float | None = None,
    ) -> dict[str, Any]:
        """Ingest RLVR rollout/training telemetry from a snapshot dict or raw tensors."""
        record: dict[str, Any] = {}
        if snapshot is not None:
            for k in (
                "rlvr_ess_ratio",
                "importance_ess_ratio",
                "rlvr_router_replay_agreement",
                "router_replay_agreement",
                "router_replay_applicable",
                "rlvr_avg_staleness",
                "rlvr_max_staleness",
                "rlvr_entropy_drift",
                "rlvr_all_pass_group_frac",
                "rlvr_all_fail_group_frac",
            ):
                if k in snapshot and snapshot[k] is not None:
                    record[k] = snapshot[k]
            if (
                "importance_ess_ratio" not in record
                and "importance_ess" in snapshot
                and snapshot.get("valid_completion_tokens")
            ):
                denom = float(snapshot["valid_completion_tokens"])
                if denom > 0 and snapshot["importance_ess"] is not None:
                    record["importance_ess_ratio"] = float(snapshot["importance_ess"]) / denom
            if "policy_entropy" in snapshot and snapshot["policy_entropy"] is not None:
                policy_entropy = float(snapshot["policy_entropy"])

        if logp_train is not None and logp_rollout is not None and rewards is not None:
            stats = compute_rlvr_internal_medicine(
                logp_train,
                logp_rollout,
                rewards,
                completion_mask=completion_mask,
                group_size=group_size,
                k_eval=k_eval,
                router_match_mask=router_match_mask,
            )
            if stats.get("importance_ess_ratio") is not None:
                record["importance_ess_ratio"] = stats["importance_ess_ratio"]
            if stats.get("router_replay_agreement") is not None:
                record["router_replay_agreement"] = stats["router_replay_agreement"]
                if router_replay_applicable is None:
                    router_replay_applicable = True

        if rewards is not None:
            r = rewards.detach().float().cpu()
            width = r.shape[-1] if r.ndim == 2 else group_size
            if isinstance(width, int) and width > 0 and r.numel() > 0 and r.numel() % width == 0:
                groups = r.reshape(-1, width)
                finite_groups = groups[torch.isfinite(groups).all(dim=-1)]
                if len(finite_groups) > 0:
                    all_pass = (finite_groups >= 1.0).all(dim=-1).float().mean().item()
                    all_fail = (finite_groups <= 0.0).all(dim=-1).float().mean().item()
                    record["rlvr_all_pass_group_frac"] = float(all_pass)
                    record["rlvr_all_fail_group_frac"] = float(all_fail)

        if "importance_ess_ratio" in record and "rlvr_ess_ratio" not in record:
            record["rlvr_ess_ratio"] = record["importance_ess_ratio"]
        elif "rlvr_ess_ratio" in record and "importance_ess_ratio" not in record:
            record["importance_ess_ratio"] = record["rlvr_ess_ratio"]

        if "router_replay_agreement" in record and "rlvr_router_replay_agreement" not in record:
            record["rlvr_router_replay_agreement"] = record["router_replay_agreement"]
        elif "rlvr_router_replay_agreement" in record and "router_replay_agreement" not in record:
            record["router_replay_agreement"] = record["rlvr_router_replay_agreement"]

        if router_replay_applicable is not None:
            record["router_replay_applicable"] = bool(router_replay_applicable)

        if staleness is not None:
            st = torch.as_tensor(staleness, dtype=torch.float32).reshape(-1)
            st = st[torch.isfinite(st)]
            if st.numel() > 0:
                record["rlvr_avg_staleness"] = float(st.mean().item())
                record["rlvr_max_staleness"] = float(st.max().item())
        if avg_staleness is not None:
            record["rlvr_avg_staleness"] = float(avg_staleness)
        if max_staleness is not None:
            record["rlvr_max_staleness"] = float(max_staleness)
        elif "rlvr_avg_staleness" in record and "rlvr_max_staleness" not in record:
            record["rlvr_max_staleness"] = float(record["rlvr_avg_staleness"])

        if entropy_drift is not None:
            record["rlvr_entropy_drift"] = float(entropy_drift)
        elif policy_entropy is not None:
            if ref_entropy is not None:
                record["rlvr_entropy_drift"] = float(policy_entropy) - float(ref_entropy)
            else:
                if self._baseline_entropy is None:
                    self._baseline_entropy = float(policy_entropy)
                record["rlvr_entropy_drift"] = float(policy_entropy) - self._baseline_entropy

        self._rlvr_snapshots.append(record)
        return cast(dict[str, Any], to_strict_json(record))

    def summarize(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        if self._quant_exceedances:
            summary["quant_exceedance_frac"] = max(self._quant_exceedances)
            summary["quant_endpoint_frac"] = max(self._quant_endpoints)
            summary["quant_underflow_to_zero_frac"] = sum(self._quant_underflows) / len(self._quant_underflows)
        if self._logit_means:
            summary["logit_mean"] = sum(self._logit_means) / len(self._logit_means)
        if self._softcap_sats:
            summary["softcap_saturation_frac"] = max(self._softcap_sats)
        if self._zero_grad_ratios:
            summary["softmax_zero_grad_ratio"] = max(self._zero_grad_ratios)
        if self._cancellation_residuals:
            summary["softmax_cancellation_residual"] = max(self._cancellation_residuals)
        if self._softmax_cancellation_risk is not None:
            summary["softmax_cancellation_risk"] = bool(self._softmax_cancellation_risk)

        if self._rlvr_snapshots:
            last = self._rlvr_snapshots[-1]
            ess_vals = [s["rlvr_ess_ratio"] for s in self._rlvr_snapshots if s.get("rlvr_ess_ratio") is not None]
            if ess_vals:
                summary["rlvr_ess_ratio"] = min(ess_vals)
                summary["importance_ess_ratio"] = min(ess_vals)
            rr_vals = [
                s["rlvr_router_replay_agreement"]
                for s in self._rlvr_snapshots
                if s.get("rlvr_router_replay_agreement") is not None
            ]
            if rr_vals:
                summary["rlvr_router_replay_agreement"] = min(rr_vals)
                summary["router_replay_agreement"] = min(rr_vals)
            if "router_replay_applicable" in last:
                summary["router_replay_applicable"] = bool(last["router_replay_applicable"])
            avg_st = [s["rlvr_avg_staleness"] for s in self._rlvr_snapshots if s.get("rlvr_avg_staleness") is not None]
            max_st = [s["rlvr_max_staleness"] for s in self._rlvr_snapshots if s.get("rlvr_max_staleness") is not None]
            if avg_st:
                summary["rlvr_avg_staleness"] = sum(avg_st) / len(avg_st)
            if max_st:
                summary["rlvr_max_staleness"] = max(max_st)
            ed_vals = [s["rlvr_entropy_drift"] for s in self._rlvr_snapshots if s.get("rlvr_entropy_drift") is not None]
            if ed_vals:
                summary["rlvr_entropy_drift"] = ed_vals[-1]
            ap_vals = [
                s["rlvr_all_pass_group_frac"]
                for s in self._rlvr_snapshots
                if s.get("rlvr_all_pass_group_frac") is not None
            ]
            af_vals = [
                s["rlvr_all_fail_group_frac"]
                for s in self._rlvr_snapshots
                if s.get("rlvr_all_fail_group_frac") is not None
            ]
            if ap_vals:
                summary["rlvr_all_pass_group_frac"] = sum(ap_vals) / len(ap_vals)
            if af_vals:
                summary["rlvr_all_fail_group_frac"] = sum(af_vals) / len(af_vals)

        return cast(dict[str, Any], to_strict_json(summary))
