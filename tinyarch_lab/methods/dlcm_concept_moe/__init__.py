"""DLCM / ConceptMoE: adaptive boundary token-to-concept pooling + ConceptMoE + causal dechunking."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import DenseFFN, MoEFFN


def _layout(config):
    n_layers = config.n_layers
    c_req = config.option("concept_layers")
    if n_layers >= 3:
        c_layers = max(1, min(c_req, n_layers - 2))
        n_pre = (n_layers - c_layers) // 2
    else:
        c_layers = 1
        n_pre = 0
    return n_pre, c_layers


def config_overrides(config):
    return {
        "residual": "prenorm",
        "loop_mode": "none",
        "moe_num_experts": config.option("moe_experts"),
        "moe_top_k": config.option("moe_top_k"),
    }


def check(config):
    if config.residual != "prenorm" or config.loop_mode != "none":
        raise ValueError("dlcm_concept_moe requires residual='prenorm' and loop_mode='none'")
    thresh = config.option("boundary_threshold")
    if not math.isfinite(thresh) or not 0.0 < thresh < 1.0:
        raise ValueError("boundary_threshold must lie in (0, 1)")
    for k in ("concept_layers", "moe_experts", "moe_top_k"):
        v = config.option(k)
        if type(v) is not int or v < 1:
            raise ValueError(f"{k} must be a positive integer")
    if config.option("moe_top_k") > config.option("moe_experts"):
        raise ValueError("moe_top_k cannot exceed moe_experts")
    bl = config.option("boundary_loss_coef")
    if not math.isfinite(bl) or bl < 0:
        raise ValueError("boundary_loss_coef must be finite and nonnegative")


def ffn(config, layer_idx):
    n_pre, c_layers = _layout(config)
    if n_pre <= layer_idx < n_pre + c_layers:
        return MoEFFN(config.with_updates(ffn="moe"), layer_idx)
    return DenseFFN(config, canon_d=bool(config.canon_abcd))


class DLCMConceptMoELM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.boundary_gate = nn.Linear(config.d_model, 1)
        for p in self.boundary_gate.parameters():
            p._tinyarch_role = "router"
        self.boundary_threshold = float(config.option("boundary_threshold"))
        self.boundary_loss_coef = float(config.option("boundary_loss_coef"))
        self.n_pre, self.c_layers = _layout(config)

    def _stack(
        self,
        embedded: Tensor,
        ids: Tensor,
        v_aug: Tensor | None,
        exec_mode: str | None,
        collect: bool,
        single_pass: bool = False,
        layer_indices: range | None = None,
        initial_bridges: dict[int, Tensor] | None = None,
        apply_backout: bool = True,
        extra_sources: list[Tensor] | None = None,
        terminal_kv_cache: Any = None,
        active_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        if layer_indices is not None or len(self.blocks) < 2:
            return super()._stack(
                embedded,
                ids,
                v_aug,
                exec_mode,
                collect,
                single_pass=single_pass,
                layer_indices=layer_indices,
                initial_bridges=initial_bridges,
                apply_backout=apply_backout,
                extra_sources=extra_sources,
                terminal_kv_cache=terminal_kv_cache,
                active_mask=active_mask,
            )
        pre_end = self.n_pre
        mid_end = pre_end + self.c_layers
        if pre_end > 0:
            prelude = super()._stack(
                embedded,
                ids,
                v_aug,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(0, pre_end),
                apply_backout=False,
            )
            fast = prelude["hidden"]
            pre_aux = prelude["aux"]
            pre_states, pre_rms, pre_tel = prelude["states"], prelude["rms"], prelude["telemetry"]
        else:
            fast = embedded
            pre_aux = fast.new_zeros((), dtype=torch.float32)
            pre_states, pre_rms, pre_tel = [], [], {}

        p = self.boundary_gate(fast).float().sigmoid()
        b_hard = (p > self.boundary_threshold).to(p.dtype)
        b_hard = torch.cat((torch.ones_like(b_hard[:, :1]), b_hard[:, 1:]), dim=1)
        b_ste = torch.cat((b_hard[:, :1], b_hard[:, 1:] + p[:, 1:] - p[:, 1:].detach()), dim=1)

        seg_sum = torch.zeros_like(fast[:, 0], dtype=torch.float32)
        seg_count = fast.new_zeros((fast.shape[0], 1), dtype=torch.float32)
        pooled = []
        for t in range(fast.shape[1]):
            seg_sum = seg_sum + fast[:, t].float()
            seg_count = seg_count + 1.0
            pooled.append((seg_sum / seg_count.clamp_min(1.0)).to(fast.dtype))
            keep = 1.0 - b_ste[:, t]
            seg_sum = keep * seg_sum
            seg_count = keep * seg_count
        seg_pool = torch.stack(pooled, dim=1)
        seg_id = b_hard.squeeze(-1).long().cumsum(dim=1) - 1

        concept_embeds = torch.zeros_like(fast)
        concept_embeds.scatter_add_(1, seg_id.unsqueeze(-1).expand_as(fast), (b_hard * seg_pool.float()).to(fast.dtype))
        concept_ids = torch.zeros_like(ids)
        concept_ids.scatter_add_(1, seg_id, ids * b_hard.squeeze(-1).long())
        concept_active = torch.arange(fast.shape[1], device=fast.device).unsqueeze(0) <= seg_id[:, -1:]

        concept_res = super()._stack(
            concept_embeds,
            concept_ids,
            None,
            exec_mode,
            collect,
            single_pass=True,
            layer_indices=range(pre_end, mid_end),
            apply_backout=False,
            active_mask=concept_active,
        )
        slow = concept_res["hidden"].gather(1, seg_id.unsqueeze(-1).expand_as(fast))

        # Causal dechunking interpolation from concept stream back to token stream.
        z_list = []
        z_prev = slow[:, 0].float()
        z_list.append(z_prev.to(fast.dtype))
        for t in range(1, fast.shape[1]):
            alpha_t = p[:, t]
            z_prev = alpha_t * slow[:, t].float() + (1.0 - alpha_t) * z_prev
            z_list.append(z_prev.to(fast.dtype))
        z_slow = torch.stack(z_list, dim=1)
        fused = fast + p.to(fast.dtype) * (z_slow - fast)

        if mid_end < len(self.blocks):
            coda = super()._stack(
                fused,
                ids,
                v_aug,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(mid_end, len(self.blocks)),
                apply_backout=apply_backout,
            )
            hidden = coda["hidden"]
            coda_aux = coda["aux"]
            coda_states, coda_rms, coda_tel = coda["states"], coda["rms"], coda["telemetry"]
            midpoint = coda["midpoint"]
        else:
            hidden = fused
            coda_aux = fast.new_zeros((), dtype=torch.float32)
            coda_states, coda_rms, coda_tel = [], [], {}
            midpoint = None

        b_aux = fast.new_zeros((), dtype=torch.float32)
        if self.boundary_loss_coef > 0 and p.shape[1] > 1:
            b_aux = self.boundary_loss_coef * (p[:, 1:].mean() - 0.5).square()

        return {
            "hidden": hidden,
            "aux": pre_aux + concept_res["aux"] + coda_aux + b_aux,
            "states": pre_states + concept_res["states"] + coda_states,
            "midpoint": midpoint,
            "rms": pre_rms + concept_res["rms"] + coda_rms,
            "telemetry": {**pre_tel, **concept_res["telemetry"], **coda_tel},
            "exits": [],
            "halts": [],
        }


def init(model):
    freeze_unused_shell(model)


model = DLCMConceptMoELM
