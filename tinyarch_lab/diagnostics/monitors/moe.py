"""Specialist read-only monitor for Mixture-of-Experts routing and expert health."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.optim.internal_medicine import compute_moe_load_health

from .base import SpecialistMonitor, is_observable, safe_scalar, tensor_rms, to_strict_json


class MoEMonitor(SpecialistMonitor):
    """Inspects MoEFFN routers read-only without hooking batched expert linears."""

    name = "moe"

    def __init__(self) -> None:
        self._routers: list[MoEFFN] = []
        self._margins: list[Tensor] = []
        self._logit_absmax: float | None = None
        self._z_losses: list[float] = []
        self._routed_to_shared_ratios: list[float] = []
        self._zero_skip_fracs: list[float] = []

        # Bias velocity / oscillation tracking across optimization steps.
        self._prev_bias: dict[tuple[int, int], Tensor] = {}
        self._prev_bias_delta: dict[tuple[int, int], Tensor] = {}
        self._seen_bias_in_forward: set[tuple[int, int]] = set()
        self._bias_velocities: list[float] = []
        self._bias_flips: list[float] = []

        # Per-forward cross-loop tracking, flushed on begin_forward/summarize.
        self._current_forward: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        self._step_entropies: dict[int, list[float]] = defaultdict(list)
        self._step_ginis: dict[int, list[float]] = defaultdict(list)
        self._jaccard_matrices: list[list[list[float]]] = []
        self._logit_drifts: list[float] = []

    def reset(self, *, preserve_bias_history: bool = False) -> None:
        self._margins.clear()
        self._logit_absmax = None
        self._z_losses.clear()
        self._routed_to_shared_ratios.clear()
        self._zero_skip_fracs.clear()
        if not preserve_bias_history:
            self._prev_bias.clear()
            self._prev_bias_delta.clear()
        self._seen_bias_in_forward.clear()
        self._bias_velocities.clear()
        self._bias_flips.clear()
        self._current_forward.clear()
        self._step_entropies.clear()
        self._step_ginis.clear()
        self._jaccard_matrices.clear()
        self._logit_drifts.clear()

    def _flush_current_forward(self) -> None:
        if not self._current_forward:
            return
        for step_map in self._current_forward.values():
            steps = sorted(step_map)
            for s in steps:
                entry = step_map[s]
                if entry["entropy"] is not None:
                    self._step_entropies[s].append(entry["entropy"])
                if entry["gini"] is not None:
                    self._step_ginis[s].append(entry["gini"])
            if len(steps) >= 2:
                r = len(steps)
                mat: list[list[float]] = [[0.0] * r for _ in range(r)]
                for i, si in enumerate(steps):
                    ai = step_map[si]["assignments"]
                    for j in range(i, r):
                        aj = step_map[steps[j]]["assignments"]
                        if ai is not None and aj is not None and ai.shape == aj.shape:
                            inter = (ai & aj).sum(-1).float()
                            union = (ai | aj).sum(-1).clamp_min(1).float()
                            val = float((inter / union).mean().item())
                        else:
                            val = 1.0 if i == j else 0.0
                        mat[i][j] = val
                        mat[j][i] = val
                self._jaccard_matrices.append(mat)
                for idx in range(1, r):
                    l_prev = step_map[steps[idx - 1]]["logits"]
                    l_curr = step_map[steps[idx]]["logits"]
                    if l_prev is not None and l_curr is not None and l_prev.shape == l_curr.shape:
                        denom = float(l_prev.norm().item()) + 1e-12
                        drift = float((l_curr - l_prev).norm().item()) / denom
                        self._logit_drifts.append(drift)
        self._current_forward.clear()

    def begin_forward(self) -> None:
        self._flush_current_forward()
        self._seen_bias_in_forward.clear()

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        self._routers.clear()
        for module in model.modules():
            if included is not None and module not in included:
                continue
            if batched_experts is not None and module in batched_experts:
                continue
            if isinstance(module, MoEFFN):
                self._routers.append(module)
                register_hook(module, self._on_moe)

    @staticmethod
    def _compute_router_logits(module: MoEFFN, x: Tensor, step: int) -> Tensor | None:
        flat = x.reshape(-1, x.shape[-1]).float()
        slot = min(step, module.router_steps - 1)
        h_sub = int(getattr(module, "multihead_latent_heads", 0))
        if getattr(module, "router_gate_up_concat", False):
            if module.router_summary_gate is None or module.router_summary_up is None:
                return None
            summary = F.silu(F.linear(flat, module.router_summary_gate.weight.float())) * F.linear(
                flat, module.router_summary_up.weight.float()
            )
            router_in = torch.cat((flat, summary), dim=-1)
        else:
            router_in = flat
        if h_sub > 0:
            sub_w = (
                module.step_sub_routers[slot - 1].float()
                if module.router_mode == "per_step" and slot > 0 and len(module.step_sub_routers) >= slot
                else module.sub_routers
            )
            if sub_w is None:
                return None
            logits = torch.einsum("tr,her->the", router_in, sub_w.float())
        else:
            router = (
                module.step_routers[slot - 1]
                if module.router_mode == "per_step" and slot > 0 and len(module.step_routers) >= slot
                else module.router
            )
            if router is None:
                return None
            logits = F.linear(router_in, router.weight.float())
        step_offsets = getattr(module, "step_offsets", None)
        if step_offsets is not None:
            logits = logits + step_offsets[slot].float()
        gate_norm_mode = getattr(module.config, "moe_gate_norm_mode", "none")
        if gate_norm_mode == "pre_softmax" and logits.shape[-1] > 1:
            logits = (logits - logits.mean(-1, keepdim=True)) * torch.rsqrt(
                logits.var(-1, unbiased=False, keepdim=True) + 1e-6
            )
        return logits

    def _on_moe(
        self,
        module: MoEFFN,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not args or not is_observable(args[0]):
            return
        out_tensor = output[0] if isinstance(output, tuple) else output
        if not is_observable(out_tensor):
            return
        x: Tensor = args[0]
        step = int(kwargs.get("step", 0))
        active_mask = kwargs.get("active_mask")
        slot = min(step, module.router_steps - 1)
        telemetry = getattr(module, "last_telemetry", {}) or {}

        logits = self._compute_router_logits(module, x, step)
        if logits is not None and is_observable(logits):
            if active_mask is not None and is_observable(active_mask):
                mask = active_mask.reshape(-1).bool()
                active_logits = logits[mask] if logits.shape[0] == mask.shape[0] else logits
            else:
                active_logits = logits
            if active_logits.numel() > 0:
                absmax = float(active_logits.abs().max().item())
                self._logit_absmax = absmax if self._logit_absmax is None else max(self._logit_absmax, absmax)
                z_proxy = float(torch.logsumexp(active_logits, dim=-1).square().mean().item())
                self._z_losses.append(z_proxy)
                if active_logits.shape[-1] >= 2:
                    sorted_vals = active_logits.sort(dim=-1, descending=True).values
                    k = min(int(module.top_k), active_logits.shape[-1] - 1)
                    margin = (sorted_vals[..., k - 1] - sorted_vals[..., k]).reshape(-1)
                else:
                    margin = torch.zeros(active_logits[..., 0].numel(), device=active_logits.device)
                self._margins.append(margin.detach().cpu())

        # Aux-free / quantile bias velocity & oscillation tracking (once per forward per slot).
        bias = module.bias if slot == 0 else module.step_bias[slot - 1]
        bias_key = (id(module), slot)
        if is_observable(bias) and bias_key not in self._seen_bias_in_forward:
            self._seen_bias_in_forward.add(bias_key)
            b_curr = bias.detach().float().cpu().clone()
            if bias_key in self._prev_bias:
                delta = b_curr - self._prev_bias[bias_key]
                self._bias_velocities.append(float(delta.abs().max().item()))
                if bias_key in self._prev_bias_delta:
                    prev_delta = self._prev_bias_delta[bias_key]
                    if prev_delta.shape == delta.shape and delta.numel() > 0:
                        moved = (delta != 0) & (prev_delta != 0)
                        if bool(moved.any()):
                            self._bias_flips.append(
                                float(((delta[moved] * prev_delta[moved]) < 0).float().mean().item())
                            )
                if bias_key not in self._prev_bias_delta or bool((delta != 0).any()):
                    self._prev_bias_delta[bias_key] = delta
            self._prev_bias[bias_key] = b_curr

        # Routed vs shared RMS ratio (read-only over shared_experts without hooking expert linears).
        if len(module.shared_experts) > 0:
            flat = x.reshape(-1, x.shape[-1])
            latent = module.in_proj(flat)
            shared_sum = None
            for shared_exp in module.shared_experts:
                s_out, _ = shared_exp(latent.reshape(*x.shape[:-1], -1), active_mask=active_mask)
                s_out = s_out.reshape_as(latent)
                if module.shared_gate is not None:
                    s_out = s_out * module.shared_gate(flat).sigmoid().to(s_out.dtype)
                shared_sum = s_out if shared_sum is None else (shared_sum + s_out)
            if shared_sum is not None:
                shared_proj = module.out_proj(module.bottleneck_norm(shared_sum)).reshape_as(out_tensor)
                shared_rms = tensor_rms(shared_proj)
                routed_rms = tensor_rms(out_tensor.float() - shared_proj.float())
                self._routed_to_shared_ratios.append(routed_rms / max(shared_rms, 1e-12))

        # Zero-expert / skip fraction.
        dispatch = getattr(module, "last_dispatch", None)
        if "moe_zero_expert_frac" in telemetry:
            val = safe_scalar(telemetry["moe_zero_expert_frac"])
            if val is not None:
                self._zero_skip_fracs.append(val)
        elif "moe_zero_token_frac" in telemetry:
            val = safe_scalar(telemetry["moe_zero_token_frac"])
            if val is not None:
                self._zero_skip_fracs.append(val)
        elif is_observable(dispatch) and module.num_zero_experts > 0:
            skip = float(dispatch[..., module.num_experts :].sum(-1).mean().item())
            self._zero_skip_fracs.append(skip)
        elif is_observable(dispatch):
            self._zero_skip_fracs.append(0.0)

        # Cross-loop MoE audit for this forward pass.
        if step not in self._current_forward[id(module)]:
            assignments = (dispatch.detach() > 0).cpu() if is_observable(dispatch) else None
            entropy_val: float | None = None
            if "routing_entropy" in telemetry:
                entropy_val = safe_scalar(telemetry["routing_entropy"])
            elif logits is not None and is_observable(logits):
                probs = logits.softmax(-1)
                entropy_val = float((-(probs * probs.clamp_min(1e-20).log()).sum(-1)).mean().item())
            gini_val: float | None = None
            if is_observable(dispatch):
                h_sub = int(getattr(module, "multihead_latent_heads", 0))
                counts = (dispatch[..., : module.num_experts] > 0).sum(dim=(0, 1) if h_sub > 0 else 0)
                gini_val = compute_moe_load_health(counts)["moe_load_gini"]
            self._current_forward[id(module)][step] = {
                "assignments": assignments,
                "entropy": entropy_val,
                "gini": gini_val,
                "logits": logits.detach().cpu() if logits is not None and is_observable(logits) else None,
            }

    @torch.no_grad()
    def _expert_weight_cos_stats(self) -> tuple[float | None, float | None]:
        cos_means: list[float] = []
        cos_maxs: list[float] = []
        for router in self._routers:
            if router.num_experts < 2:
                continue
            h_sub = max(1, int(getattr(router, "multihead_latent_heads", 0)))
            experts_per_group = router.num_experts
            for h_idx in range(h_sub):
                vecs: list[Tensor] = []
                for e_idx in range(experts_per_group):
                    expert = router.experts[h_idx * experts_per_group + e_idx]
                    parts = [p.detach().float().reshape(-1) for p in expert.parameters() if is_observable(p)]
                    if not parts:
                        continue
                    vec = torch.cat(parts)
                    norm = vec.norm()
                    if norm > 0:
                        vecs.append(vec / norm)
                if len(vecs) < 2:
                    continue
                mat = torch.stack(vecs, dim=0)
                gram = mat @ mat.T
                mask = ~torch.eye(len(vecs), dtype=torch.bool, device=gram.device)
                off_diag = gram[mask]
                if off_diag.numel() > 0:
                    cos_means.append(float(off_diag.mean().item()))
                    cos_maxs.append(float(off_diag.max().item()))
        if not cos_means:
            return None, None
        return sum(cos_means) / len(cos_means), max(cos_maxs)

    def summarize(self) -> dict[str, Any]:
        self._flush_current_forward()
        summary: dict[str, Any] = {}
        if self._margins:
            all_margins = torch.cat(self._margins).float()
            if all_margins.numel() > 0:
                summary["moe_margin_p01"] = float(torch.quantile(all_margins, 0.01).item())
                summary["moe_margin_p10"] = float(torch.quantile(all_margins, 0.10).item())
        if self._logit_absmax is not None:
            summary["moe_router_logit_absmax"] = self._logit_absmax
        if self._z_losses:
            summary["moe_router_z_loss_proxy"] = sum(self._z_losses) / len(self._z_losses)
        if self._bias_velocities:
            summary["moe_bias_velocity"] = max(self._bias_velocities)
        if self._bias_flips:
            summary["moe_bias_flip_frac"] = sum(self._bias_flips) / len(self._bias_flips)

        cos_mean, cos_max = self._expert_weight_cos_stats()
        if cos_mean is not None:
            summary["moe_expert_weight_cos_mean"] = cos_mean
            summary["moe_expert_weight_cos_max"] = cos_max
        if self._routed_to_shared_ratios:
            summary["moe_routed_to_shared_rms_ratio"] = sum(self._routed_to_shared_ratios) / len(
                self._routed_to_shared_ratios
            )
        if self._zero_skip_fracs:
            summary["moe_zero_expert_skip_frac"] = sum(self._zero_skip_fracs) / len(self._zero_skip_fracs)

        if self._step_entropies:
            summary["routing_entropy_by_step"] = {
                str(step): sum(vals) / len(vals) for step, vals in sorted(self._step_entropies.items())
            }
        if self._step_ginis:
            summary["moe_load_gini_by_step"] = {
                str(step): sum(vals) / len(vals) for step, vals in sorted(self._step_ginis.items())
            }
        if self._jaccard_matrices:
            r0 = len(self._jaccard_matrices[0])
            compatible = [m for m in self._jaccard_matrices if len(m) == r0]
            avg_mat = [[sum(m[i][j] for m in compatible) / len(compatible) for j in range(r0)] for i in range(r0)]
            summary["moe_cross_loop_jaccard_matrix"] = avg_mat
        if self._logit_drifts:
            summary["moe_cross_loop_logit_drift"] = sum(self._logit_drifts) / len(self._logit_drifts)
        return cast(dict[str, Any], to_strict_json(summary))
