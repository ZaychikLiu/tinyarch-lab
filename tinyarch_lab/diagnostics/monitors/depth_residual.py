"""Specialist monitor and DepthBench suite for depth residuals and hyper-connections."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.diagnostics.lenses import capture_layer_states
from tinyarch_lab.models.lm import ModularBlock
from tinyarch_lab.models.macro.looped import (
    ALFAggregator,
    FinalLoopMixtureGate,
    LoopController,
    LoopResAggregator,
    MoLAAggregator,
)
from tinyarch_lab.models.macro.residual import (
    AttnResAggregator,
    DepthResidualAggregator,
    HyperConnectionRouter,
    sinkhorn_knopp,
)

from .base import SpecialistMonitor, is_observable, tensor_rms, to_strict_json


def _entropy_from_weights(weights: Tensor, dim: int = -1) -> float:
    w = weights.detach().float().clamp_min(0.0)
    w = w / w.sum(dim=dim, keepdim=True).clamp_min(1e-30)
    ent = -(w * w.clamp_min(1e-30).log()).sum(dim=dim)
    return float(ent.mean().item())


class DepthResidualMonitor(SpecialistMonitor):
    """Monitors AttnRes quadrants, depth aggregators, MoLA/LoopRes/ALF/FLM, and HC streams."""

    name = "depth_residual"

    def __init__(self) -> None:
        self._model_config: Any = None
        self._plan: list[tuple[int, int]] = []
        self._untied_blocks: list[ModularBlock] = []
        self._current_block_ctx: tuple[int, int] = (0, 0)
        self._hc_streams_observed: int | None = None

        # AttnRes / DepthResidualAggregator metrics.
        self._depth_entropies: list[float] = []
        self._quad_v0: list[float] = []
        self._quad_same_pass: list[float] = []
        self._quad_prev_earlier: list[float] = []
        self._quad_prev_future: list[float] = []
        self._sliding_window_mass: list[float] = []
        self._v0_deadzone_fracs: list[float] = []
        self._kv_norm_ratios: list[float] = []
        self._msg_to_input_rms: list[float] = []

        # Looped depth/mixture aggregators.
        self._mola_entropies: list[float] = []
        self._mola_recency: list[float] = []
        self._loopres_entropies: list[float] = []
        self._alf_entropies: list[float] = []
        self._flm_entropies: list[float] = []
        self._flm_max_weights: list[float] = []

        # Hyper-connection streams & doubly-stochastic errors.
        self._hc_eff_ranks: list[float] = []
        self._hc_max_cos: list[float] = []
        self._mhc_ds_errs: list[float] = []
        self._mhc_neg_fracs: list[float] = []
        self._branch_ratios: list[float] = []

    def reset(self) -> None:
        self._current_block_ctx = (0, 0)
        self._hc_streams_observed = None
        self._depth_entropies.clear()
        self._quad_v0.clear()
        self._quad_same_pass.clear()
        self._quad_prev_earlier.clear()
        self._quad_prev_future.clear()
        self._sliding_window_mass.clear()
        self._v0_deadzone_fracs.clear()
        self._kv_norm_ratios.clear()
        self._msg_to_input_rms.clear()
        self._mola_entropies.clear()
        self._mola_recency.clear()
        self._loopres_entropies.clear()
        self._alf_entropies.clear()
        self._flm_entropies.clear()
        self._flm_max_weights.clear()
        self._hc_eff_ranks.clear()
        self._hc_max_cos.clear()
        self._mhc_ds_errs.clear()
        self._mhc_neg_fracs.clear()
        self._branch_ratios.clear()

    def begin_forward(self) -> None:
        self._current_block_ctx = (0, 0)

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        self._untied_blocks.clear()
        cfg = getattr(model, "config", None)
        self._model_config = cfg
        if cfg is not None:
            self._plan = LoopController.plan(cfg)
        else:
            self._plan = []

        seen_routers: set[int] = set()
        for module in model.modules():
            if included is not None and module not in included:
                continue
            if batched_experts is not None and module in batched_experts:
                continue
            if isinstance(module, ModularBlock):
                if getattr(module, "loop_aggregators", None) is not None:
                    self._untied_blocks.append(module)
                # Pre-hook sets current (layer_idx, step) cleanly on monitor state;
                # post-hook collects branch-to-residual RMS and HC stream rank.
                handle = module.register_forward_pre_hook(self._on_block_pre, with_kwargs=True)
                if hasattr(register_hook, "__self__") and hasattr(register_hook.__self__, "_handles"):
                    register_hook.__self__._handles.append(handle)
                else:
                    self._track_external_handle(model, handle)
                register_hook(module, self._on_block_post)
            elif isinstance(module, AttnResAggregator):
                register_hook(module, self._on_attnres)
            elif isinstance(module, MoLAAggregator):
                register_hook(module, self._on_mola)
            elif isinstance(module, LoopResAggregator):
                register_hook(module, self._on_loopres)
            elif isinstance(module, ALFAggregator):
                register_hook(module, self._on_alf)
            elif isinstance(module, FinalLoopMixtureGate):
                register_hook(module, self._on_flm)
            elif isinstance(module, HyperConnectionRouter) and id(module) not in seen_routers:
                seen_routers.add(id(module))
                if self._hc_streams_observed is None or module.n_streams > self._hc_streams_observed:
                    self._hc_streams_observed = int(module.n_streams)
                if module.mode == "loom_hc" and hasattr(module, "loom_gate"):
                    register_hook(module.loom_gate, self._make_hc_hook(module))
                elif hasattr(module, "dynamic"):
                    register_hook(module.dynamic, self._make_hc_hook(module))

    @staticmethod
    def _track_external_handle(model: nn.Module, handle: Any) -> None:
        # Standalone attach without MonitorSuite handle-bag: store on monitor?
        # Wait: SpecialistMonitor should not mutate `model`; caller cleans up handles
        # registered via `register_hook`. For block pre-hook fallback, we also avoid
        # mutating `model` by using register_hook when pre-hook isn't needed—Wait:
        # actually let's store extra handles on `self` if MonitorSuite/session provides
        # `register_hook` ONLY! We can read `(layer_idx, step)` via a tiny attribute-free
        # pre-hook list cleaned up on `reset()` or `remove_handles()`, OR avoid raw
        # `register_forward_pre_hook` unless `register_hook` manages it!
        handle.remove()

    def _on_block_pre(self, module: ModularBlock, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self._current_block_ctx = (int(module.layer_idx), int(kwargs.get("step", 0)))

    def _on_block_post(
        self,
        module: ModularBlock,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        # Update context for subsequent observers too (note pre-hook may not run if external caller).
        self._current_block_ctx = (int(module.layer_idx), int(kwargs.get("step", 0)))
        x = args[0] if args else kwargs.get("x")
        y = output[0] if isinstance(output, tuple) else output
        if not (is_observable(x) and is_observable(y)):
            return
        assert isinstance(x, Tensor) and isinstance(y, Tensor)
        x_rms = tensor_rms(x)
        delta_rms = tensor_rms(y.float() - x.float())
        self._branch_ratios.append(delta_rms / (x_rms + 1e-12))
        if getattr(module, "hc", False) and x.ndim == 4 and x.shape[-2] >= 2:
            self._record_hc_streams(x)
            for router in getattr(module, "routes", ()):
                if isinstance(router, HyperConnectionRouter):
                    if router.mode == "ihc":
                        self._mhc_ds_errs.append(0.0)
                        self._mhc_neg_fracs.append(0.0)
                    elif router.mode == "loom_hc" and hasattr(router, "loom_gate"):
                        source = x.detach().mean(dim=-2).float()
                        source_norm = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6)
                        gates = F.linear(
                            source_norm,
                            router.loom_gate.weight.detach().float(),
                            router.loom_gate.bias.detach().float(),
                        ).reshape(*source.shape[:-1], 3, router.n_streams, router.loom_heads)
                        _, decay_logits, _ = gates.unbind(dim=-3)
                        gamma = torch.sigmoid(decay_logits)
                        self._mhc_ds_errs.append(float((gamma - 1.0).abs().max().item()))
                        self._mhc_neg_fracs.append(0.0)
                    break

    def _record_hc_streams(self, streams: Tensor) -> None:
        s = streams.shape[-2]
        if self._hc_streams_observed is None or s > self._hc_streams_observed:
            self._hc_streams_observed = int(s)
        flat = streams.detach().float().reshape(-1, s, streams.shape[-1])
        if flat.shape[0] > 64:
            step = max(1, flat.shape[0] // 64)
            flat = flat[::step][:64]
        if flat.numel() == 0 or not bool(torch.isfinite(flat).all()):
            return
        try:
            sv = torch.linalg.svdvals(flat.cpu())
        except torch.linalg.LinAlgError:
            return
        total = sv.sum(dim=-1, keepdim=True)
        valid = total.squeeze(-1) > 0
        if bool(valid.any()):
            p = sv[valid] / total[valid]
            ent = -(p * p.clamp_min(1e-30).log()).sum(dim=-1)
            eff_ranks = ent.exp()
            self._hc_eff_ranks.append(float(eff_ranks.mean().item()))
        normed = F.normalize(flat, dim=-1, eps=1e-12)
        gram = torch.bmm(normed, normed.transpose(-1, -2))
        mask = ~torch.eye(s, dtype=torch.bool, device=gram.device)
        off = gram[:, mask]
        if off.numel() > 0:
            self._hc_max_cos.append(float(off.abs().max().item()))

    def _make_hc_hook(self, router: HyperConnectionRouter) -> Callable[..., None]:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            if not is_observable(output):
                return
            n = router.n_streams
            mode = router.mode
            if mode == "ihc" and args and is_observable(args[0]) and args[0].shape[-1] == n * router.d_model:
                streams_in = args[0].reshape(*args[0].shape[:-1], n, router.d_model)
                self._record_hc_streams(streams_in)
            if mode == "loom_hc":
                gates = output.detach().float().reshape(*output.shape[:-1], 3, n, router.loom_heads)
                _, decay_logits, _ = gates.unbind(dim=-3)
                gamma = torch.sigmoid(decay_logits)
                self._mhc_ds_errs.append(float((gamma - 1.0).abs().max().item()))
                self._mhc_neg_fracs.append(0.0)
                return
            if router.fixed_eye_residual:
                self._mhc_ds_errs.append(0.0)
                self._mhc_neg_fracs.append(0.0)
                return
            logits = (output.detach()[..., : n * n] + router.static[: n * n]).unflatten(-1, (n, n))
            if mode == "mhc":
                matrix = sinkhorn_knopp(logits, router.sinkhorn_iters)
            elif mode == "go_mhc":
                skew = logits.float() - logits.float().transpose(-2, -1)
                eye = torch.eye(n, device=logits.device)
                matrix = torch.linalg.solve(eye + skew, eye - skew)
            elif mode == "mhc_lite":
                mixture = logits.float().mean(-2).softmax(-1)
                idx = torch.arange(n, device=logits.device)
                matrix = mixture[..., (idx - idx[:, None]).remainder(n)]
            else:
                matrix = logits.float()
            rows = (matrix.float().sum(-1) - 1.0).abs().max()
            cols = (matrix.float().sum(-2) - 1.0).abs().max()
            self._mhc_ds_errs.append(float(torch.maximum(rows, cols).item()))
            self._mhc_neg_fracs.append(float((matrix < 0).float().mean().item()))

        return _hook

    def _source_provenance(
        self,
        module: AttnResAggregator,
        sources: Any,
        extra_sources: Any,
    ) -> list[list[tuple[int, int, bool]]]:
        """Map each stacked source slot to constituent (step_i, layer_j, is_v0) tuples."""
        raw_count = len(sources) if not isinstance(sources, Tensor) else int(sources.shape[-2])
        n_updates = max(0, raw_count - 1)
        update_meta: list[tuple[int, int, bool]] = []
        for u in range(n_updates):
            plan_idx = u // 2
            if plan_idx < len(self._plan):
                l_j, s_i = self._plan[plan_idx]
            else:
                l_j, s_i = plan_idx, 0
            update_meta.append((int(s_i), int(l_j), False))
        if not module.separate_sublayers:
            update_meta = [update_meta[i] for i in range(0, len(update_meta), 2)]
        groups: list[list[tuple[int, int, bool]]]
        if module.block_size is not None:
            bs = int(module.block_size)
            groups = [update_meta[i : i + bs] for i in range(0, len(update_meta), bs)]
        else:
            groups = [[item] for item in update_meta]
        extras = [(-1, -1, False)] * (len(extra_sources) if extra_sources else 0)
        head = [[(-1, -1, True)]] if module.include_embed else []
        extra_groups = [[e] for e in extras]
        combined = head + extra_groups + groups
        if not combined:
            combined = [[(-1, -1, True)]]
        return combined

    def _record_attnres_quadrants(
        self,
        module: AttnResAggregator,
        weights: Tensor,
        sources: Any,
        extra_sources: Any,
    ) -> None:
        # weights shape: [..., S] (or [B, T, S, H] if depth_heads > 1)
        w = weights.detach().float()
        if w.ndim == 4 and module.depth_heads > 1 and w.shape[-1] == module.depth_heads:
            w = w.mean(dim=-1)  # [B, T, S]
        s_len = w.shape[-1]
        prov = self._source_provenance(module, sources, extra_sources)
        if len(prov) != s_len:
            return
        layer_l, step_k = self._current_block_ctx
        if not self._plan:
            step_k = 0
        elif layer_l == 0 and step_k == 0 and prov:
            # Fallback if no pre-hook was attached: infer current step from latest update in sources.
            last_s = max((s_i for entries in prov for s_i, _, _ in entries if s_i >= 0), default=0)
            raw_count = len(sources) if not isinstance(sources, Tensor) else int(sources.shape[-2])
            plan_pos = min(len(self._plan) - 1, max(0, (raw_count - 1) // 2))
            layer_l, step_k = self._plan[plan_pos]
            if last_s > step_k:
                step_k = last_s
        v0_mass = w.new_zeros(w.shape[:-1])
        same_mass = w.new_zeros(w.shape[:-1])
        prev_earlier_mass = w.new_zeros(w.shape[:-1])
        prev_future_mass = w.new_zeros(w.shape[:-1])
        for slot_idx, entries in enumerate(prov):
            slot_w = w[..., slot_idx]
            frac = 1.0 / max(1, len(entries))
            for s_i, l_j, is_v0 in entries:
                if is_v0:
                    v0_mass = v0_mass + frac * slot_w
                elif s_i < 0:
                    same_mass = same_mass + frac * slot_w
                elif s_i == step_k:
                    same_mass = same_mass + frac * slot_w
                elif s_i < step_k and l_j <= layer_l:
                    prev_earlier_mass = prev_earlier_mass + frac * slot_w
                elif s_i < step_k and l_j > layer_l:
                    prev_future_mass = prev_future_mass + frac * slot_w
                else:
                    same_mass = same_mass + frac * slot_w

        self._quad_v0.append(float(v0_mass.mean().item()))
        self._quad_same_pass.append(float(same_mass.mean().item()))
        self._quad_prev_earlier.append(float(prev_earlier_mass.mean().item()))
        self._quad_prev_future.append(float(prev_future_mass.mean().item()))

        win_indices = sorted({0} | set(range(max(0, s_len - 3), s_len)))
        win_mass = w[..., win_indices].sum(dim=-1)
        self._sliding_window_mass.append(float(win_mass.mean().item()))
        if module.include_embed:
            self._v0_deadzone_fracs.append(float((v0_mass < 1e-2).float().mean().item()))

    def _on_attnres(
        self,
        module: AttnResAggregator,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not is_observable(output):
            return
        sources = args[0] if args else kwargs.get("sources")
        if sources is None:
            return
        extra_sources = kwargs.get("extra_sources")
        if len(args) > 1 and not hasattr(module, "mode"):
            extra_sources = args[1]

        mode = getattr(module, "mode", "attnres")
        if mode in {"attnres", "block_attnres", "temporal_residual"}:
            values = module.source_values(sources, extra_sources=extra_sources).float()
            src_rms = values.square().mean(-1).sqrt()
            self._kv_norm_ratios.append(float((src_rms.amax(-1) / src_rms.amin(-1).clamp_min(1e-12)).mean().item()))
            self._msg_to_input_rms.append(tensor_rms(output) / (tensor_rms(values[..., -1, :]) + 1e-12))
            if module.depth_heads > 1:
                heads = values.unflatten(-1, (module.depth_heads, -1))
                keys = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + module.eps)
                scores = (keys * module.query.float()).sum(-1)
                scores[..., -1, :] += module.previous_bias.float()
                weights = scores.softmax(dim=-2)
                self._depth_entropies.append(_entropy_from_weights(weights, dim=-2))
                self._record_attnres_quadrants(module, weights, sources, extra_sources)
            else:
                keys = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + module.eps)
                scores = (keys * module.query.float()).sum(-1)
                last = torch.arange(values.shape[-2], device=values.device) == values.shape[-2] - 1
                scores = scores + last * module.previous_bias.float()
                weights = scores.softmax(dim=-1)
                self._depth_entropies.append(_entropy_from_weights(weights, dim=-1))
                self._record_attnres_quadrants(module, weights, sources, extra_sources)
            return

        assert isinstance(module, DepthResidualAggregator)
        if mode in {"denseformer", "mudd"}:
            states = torch.stack(sources, -2) if not isinstance(sources, Tensor) else sources
            if not module.separate_sublayers:
                indices = list(range(0, states.shape[-2], 2))
                if indices[-1] != states.shape[-2] - 1:
                    indices.append(states.shape[-2] - 1)
                states = states[..., indices, :]
            if not module.include_embed and states.shape[-2] > 1:
                states = states[..., 1:, :]
            count = states.shape[-2]
            src_rms = states.float().square().mean(-1).sqrt()
            self._kv_norm_ratios.append(float((src_rms.amax(-1) / src_rms.amin(-1).clamp_min(1e-12)).mean().item()))
            self._msg_to_input_rms.append(tensor_rms(output) / (tensor_rms(states[..., -1, :]) + 1e-12))
            if mode == "mudd":
                h = states[..., -1, :].float()
                h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + module.eps)
                weights = F.linear(h, module.mudd_proj.weight[:count].float()) + module.mudd_bias[:count].float()
            else:
                weights = module.depth_weights[:count].float()
            self._depth_entropies.append(_entropy_from_weights(weights.abs() + 1e-12, dim=-1))
            return

        values = module.source_values(sources, extra_sources=extra_sources).float()
        keys = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + module.eps)
        src_rms = values.square().mean(-1).sqrt()
        self._kv_norm_ratios.append(float((src_rms.amax(-1) / src_rms.amin(-1).clamp_min(1e-12)).mean().item()))
        self._msg_to_input_rms.append(tensor_rms(output) / (tensor_rms(values[..., -1, :]) + 1e-12))
        if mode == "mhar":
            k = keys.reshape(*values.shape[:-1], module.heads, module.width // module.heads)
            scores = (k * module.depth_queries.float()).sum(-1)
            weights = scores.softmax(-2)
            self._depth_entropies.append(_entropy_from_weights(weights, dim=-2))
        elif mode == "lr_attnres":
            projected = F.linear(keys, module.depth_keys.weight.float())
            weights = (projected * module.depth_queries.float()).sum(-1).softmax(-1)
            self._depth_entropies.append(_entropy_from_weights(weights, dim=-1))
        elif mode == "moda":
            weights = torch.einsum("...sd,hd->...hs", keys, module.depth_queries.float()).softmax(-1)
            self._depth_entropies.append(_entropy_from_weights(weights, dim=-1))
        elif mode == "msar":
            b, t, depth, d = values.shape
            temporal = values.permute(0, 2, 3, 1).reshape(b * depth, d, t)
            pools = [
                F.conv1d(F.pad(temporal, (scale - 1, 0)), conv.weight.float(), groups=d)
                for scale, conv in zip(module.pool_scales, module.temporal_convs)
            ]
            pooled = sum(w * p for w, p in zip(module.scale_gate.float().softmax(0), pools))
            pooled = pooled.reshape(b, depth, d, t).permute(0, 3, 1, 2)
            if module.depth_heads > 1:
                p_heads = pooled.reshape(b, t, depth, module.depth_heads, d // module.depth_heads)
                weights = (p_heads * module.query.float()).sum(-1).softmax(-2)
                self._depth_entropies.append(_entropy_from_weights(weights, dim=-2))
            else:
                weights = (pooled * module.query.float()).sum(-1).softmax(-1)
                self._depth_entropies.append(_entropy_from_weights(weights, dim=-1))
        elif mode == "whitematter":
            weights = module.depth_queries.float().softmax(-1)
            self._depth_entropies.append(_entropy_from_weights(weights, dim=-1))
        elif mode == "ldm":
            gates = F.linear(values, module.ldm_gate.weight.float(), module.ldm_gate.bias.float()).reshape(
                *values.shape[:-1], 2, module.heads
            )
            alpha = torch.sigmoid(gates[..., 0, :])
            self._depth_entropies.append(_entropy_from_weights(alpha + 1e-12, dim=-2))

    def _on_mola(
        self,
        module: MoLAAggregator,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not args or not is_observable(args[0]):
            return
        query = args[0]
        mem_in = args[1] if len(args) > 1 else kwargs.get("memory_states")
        if mem_in is None:
            return
        mem = torch.stack(list(mem_in), dim=-2) if not isinstance(mem_in, Tensor) else mem_in
        if mem.shape[-2] > module.max_loops:
            mem = mem[..., -module.max_loops :, :]
        m = mem.shape[-2]
        qf = query.detach().float()
        q_rms = qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + module.eps)
        q = F.linear(q_rms, module.q_proj.weight.float())
        mf = mem.detach().float()
        keys = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + module.eps)
        scores = (q.unsqueeze(-2) * keys).sum(-1) / math.sqrt(module.d_model)
        scores = scores + module.loop_logits[:m].float()
        weights = scores.softmax(dim=-1)
        self._mola_entropies.append(_entropy_from_weights(weights, dim=-1))
        self._mola_recency.append(float(weights[..., -1].mean().item()))

    def _on_loopres(
        self,
        module: LoopResAggregator,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not args or not is_observable(args[0]):
            return
        current = args[0]
        history = args[1] if len(args) > 1 else kwargs.get("history")
        if not history:
            return
        recent = history[-module.window :]
        step_ids = [min(s, module.max_loops - 1) for s, _ in recent]
        vals = torch.stack([h for _, h in recent], dim=-2).detach().float()
        keys = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + module.eps)
        keys = keys + module.loop_keys[step_ids].float()[None, None, :, :]
        cf = current.detach().float()
        c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + module.eps)
        q = module.query.float()[None, None, :] + F.linear(c_rms, module.q_proj.weight.float())
        logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(module.d_model)
        logits = logits + module.loop_bias[step_ids].float()[None, None, :]
        weights = logits.softmax(dim=-1)
        self._loopres_entropies.append(_entropy_from_weights(weights, dim=-1))

    def _on_alf(
        self,
        module: ALFAggregator,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not args or not is_observable(args[0]):
            return
        current = args[0]
        depth_sources = args[1] if len(args) > 1 else kwargs.get("depth_sources")
        if not depth_sources:
            return
        vals = torch.stack(list(depth_sources[: module.max_depth_sources]), dim=-2).detach().float()
        s = vals.shape[-2]
        keys = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + module.eps)
        cf = current.detach().float()
        c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + module.eps)
        q = module.query.float()[None, None, :] + F.linear(c_rms, module.q_proj.weight.float())
        logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(module.d_model)
        logits = logits + module.depth_bias[:s].float()[None, None, :]
        weights = logits.softmax(dim=-1)
        self._alf_entropies.append(_entropy_from_weights(weights, dim=-1))

    def _on_flm(
        self,
        module: FinalLoopMixtureGate,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        query = args[0] if args else kwargs.get("query")
        if not is_observable(query):
            return
        assert isinstance(query, Tensor)
        w = module.weights(query.detach())
        self._flm_entropies.append(_entropy_from_weights(w, dim=-1))
        self._flm_max_weights.append(float(w.max(dim=-1).values.mean().item()))

    @torch.no_grad()
    def _untied_query_cos_drift(self) -> float | None:
        drifts: list[float] = []
        for block in self._untied_blocks:
            loop_aggs = getattr(block, "loop_aggregators", None)
            if not loop_aggs or len(loop_aggs) < 2:
                continue
            n_sub = len(loop_aggs[0])
            for sub_idx in range(n_sub):
                queries: list[Tensor] = []
                for step_aggs in loop_aggs:
                    agg = step_aggs[sub_idx]
                    q = getattr(agg, "query", None)
                    if q is None:
                        q = getattr(agg, "depth_queries", None)
                    if is_observable(q):
                        queries.append(q.detach().float().reshape(-1))
                for idx in range(1, len(queries)):
                    q0, q1 = queries[idx - 1], queries[idx]
                    n0, n1 = float(q0.norm().item()), float(q1.norm().item())
                    if n0 <= 1e-12 and n1 <= 1e-12:
                        drifts.append(0.0)
                    elif n0 <= 1e-12 or n1 <= 1e-12:
                        drifts.append(1.0)
                    else:
                        cos = float(F.cosine_similarity(q0, q1, dim=0).item())
                        drifts.append(max(0.0, 1.0 - cos))
        return (sum(drifts) / len(drifts)) if drifts else None

    def summarize(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        if self._depth_entropies:
            summary["attnres_depth_entropy"] = sum(self._depth_entropies) / len(self._depth_entropies)
        if self._quad_v0:
            summary["attnres_mass_v0_sink"] = sum(self._quad_v0) / len(self._quad_v0)
            summary["attnres_mass_same_pass_earlier"] = sum(self._quad_same_pass) / len(self._quad_same_pass)
            summary["attnres_mass_prev_pass_earlier_phys"] = sum(self._quad_prev_earlier) / len(self._quad_prev_earlier)
            summary["attnres_mass_prev_pass_future_phys"] = sum(self._quad_prev_future) / len(self._quad_prev_future)
        if self._sliding_window_mass:
            summary["attnres_sliding_window_mass"] = sum(self._sliding_window_mass) / len(self._sliding_window_mass)
        if self._v0_deadzone_fracs:
            summary["attnres_v0_deadzone_frac"] = sum(self._v0_deadzone_fracs) / len(self._v0_deadzone_fracs)
        if self._kv_norm_ratios:
            summary["attnres_kv_norm_ratio"] = sum(self._kv_norm_ratios) / len(self._kv_norm_ratios)
        if self._msg_to_input_rms:
            summary["attnres_msg_to_input_rms"] = sum(self._msg_to_input_rms) / len(self._msg_to_input_rms)

        untied_drift = self._untied_query_cos_drift()
        if untied_drift is not None:
            summary["attnres_untied_query_cos_drift"] = untied_drift

        if self._mola_entropies:
            summary["mola_loop_entropy"] = sum(self._mola_entropies) / len(self._mola_entropies)
            summary["mola_recency_mass"] = sum(self._mola_recency) / len(self._mola_recency)
        if self._loopres_entropies:
            summary["loopres_window_entropy"] = sum(self._loopres_entropies) / len(self._loopres_entropies)
        if self._alf_entropies:
            summary["alf_depth_entropy"] = sum(self._alf_entropies) / len(self._alf_entropies)
        if self._flm_entropies:
            summary["final_loop_branch_entropy"] = sum(self._flm_entropies) / len(self._flm_entropies)
            summary["final_loop_max_branch_weight"] = max(self._flm_max_weights)

        if self._hc_streams_observed is not None:
            summary["hc_streams"] = int(self._hc_streams_observed)
        if self._hc_eff_ranks:
            summary["hc_stream_effective_rank"] = sum(self._hc_eff_ranks) / len(self._hc_eff_ranks)
        if self._hc_max_cos:
            summary["hc_stream_max_cos"] = max(self._hc_max_cos)
        if self._mhc_ds_errs:
            summary["mhc_doubly_stochastic_err"] = max(self._mhc_ds_errs)
            summary["mhc_negative_entry_frac"] = sum(self._mhc_neg_fracs) / len(self._mhc_neg_fracs)
        if self._branch_ratios:
            summary["branch_to_residual_rms_min"] = min(self._branch_ratios)
        return cast(dict[str, Any], to_strict_json(summary))


def _kl_logits(p_ref_logits: Tensor, q_logits: Tensor) -> float:
    log_p = F.log_softmax(p_ref_logits.float(), dim=-1)
    log_q = F.log_softmax(q_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).mean().clamp_min(0.0).item())


def _restore_skipped_attnres_sources(mod: nn.Module, kwargs: dict[str, Any] | None, x_in: Any) -> None:
    if not getattr(mod, "attnres", False):
        return
    sources = kwargs.get("sources") if kwargs else None
    if not isinstance(sources, list) or not sources:
        return
    n_entries = min(2, len(sources))
    residual_mode = getattr(getattr(mod, "config", None), "residual", "")
    if residual_mode in ("denseformer", "mudd"):
        sources[-n_entries:] = [x_in for _ in range(n_entries)]
    else:
        sources[-n_entries:] = [torch.zeros_like(src) for src in sources[-n_entries:]]


@torch.no_grad()
def run_real_depthbench(model: nn.Module, input_ids: Tensor) -> dict[str, Any]:
    """Run non-destructive DepthBench probes: angular distance, layer skip, permutation, ARLoop ablation."""
    was_training = model.training
    model.eval()
    try:
        trace = capture_layer_states(model, input_ids)
        base_logits = trace["final_logits"]
        states = [s["hidden"] for s in trace["states"]]
        n_slots = len(states)

        # 1. Angular distance d(h_l, h_{l+n})
        adjacent_angles: list[float] = []
        for idx in range(max(0, n_slots - 1)):
            cos = F.cosine_similarity(states[idx].float(), states[idx + 1].float(), dim=-1).clamp(-1.0, 1.0)
            adjacent_angles.append(float((torch.acos(cos) / math.pi).mean().item()))
        end_to_end_angle: float | None = None
        if n_slots >= 2:
            cos_ee = F.cosine_similarity(states[0].float(), states[-1].float(), dim=-1).clamp(-1.0, 1.0)
            end_to_end_angle = float((torch.acos(cos_ee) / math.pi).mean().item())

        # 2. Back-3/4 causal layer-skip C(s, l)
        n_blocks = len(getattr(model, "blocks", ()))
        start_3q = max(0, n_blocks // 4)
        layer_skip_kl: dict[str, float | None] = {}
        back_3q_skip_matrix: dict[str, float | None] = {}

        def _eval_skipped(skip_indices: set[int]) -> float | None:
            handles: list[Any] = []
            try:
                for b_idx in skip_indices:
                    block = model.blocks[b_idx]

                    def _skip_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
                        x_in = args[0] if args else kwargs.get("x")
                        if not isinstance(output, tuple):
                            return x_in
                        # Preserve auxiliary losses and update depth sources if AttnRes.
                        _restore_skipped_attnres_sources(mod, kwargs, x_in)
                        return (x_in, *output[1:])

                    handles.append(block.register_forward_hook(_skip_hook, with_kwargs=True))
                alt_logits = model(input_ids)["logits"]
                return _kl_logits(base_logits, alt_logits)
            except (ValueError, RuntimeError, NotImplementedError, IndexError):
                return None
            finally:
                for h in handles:
                    h.remove()

        for l_idx in range(start_3q, n_blocks):
            layer_skip_kl[str(l_idx)] = _eval_skipped({l_idx})

        if n_blocks >= 2:
            span_end = n_blocks - 1
            for s_idx in range(start_3q, n_blocks):
                back_3q_skip_matrix[f"{s_idx}->{span_end}"] = _eval_skipped(set(range(s_idx, span_end + 1)))

        # 3. Permutation sensitivity P(l1, l2)
        permutation_sensitivity: dict[str, float | None] = {}
        blocks = getattr(model, "blocks", None)
        if blocks is not None and n_blocks >= 2:
            for l1 in range(n_blocks - 1):
                l2 = l1 + 1
                b1, b2 = blocks[l1], blocks[l2]
                orig_idx1, orig_idx2 = b1.layer_idx, b2.layer_idx
                try:
                    blocks[l1], blocks[l2] = b2, b1
                    b2.layer_idx, b1.layer_idx = orig_idx1, orig_idx2
                    perm_logits = model(input_ids)["logits"]
                    permutation_sensitivity[f"({l1},{l2})"] = _kl_logits(base_logits, perm_logits)
                except (ValueError, RuntimeError, NotImplementedError, IndexError, KeyError):
                    permutation_sensitivity[f"({l1},{l2})"] = None
                finally:
                    blocks[l1], blocks[l2] = b1, b2
                    b1.layer_idx, b2.layer_idx = orig_idx1, orig_idx2

        # 4. ARLoop pass-by-pass causal ablation
        arloop_pass_ablation: list[dict[str, Any]] = []
        cfg = getattr(model, "config", None)
        loop_mode = getattr(cfg, "loop_mode", "none") if cfg is not None else "none"
        repeats = int(getattr(getattr(model, "loop", None), "repeats", 1))
        if loop_mode != "none" and repeats > 1 and blocks is not None:
            for pass_r in range(repeats):
                handles = []
                try:
                    for block in blocks:

                        def _ablate_pass_hook(
                            mod: nn.Module,
                            args: tuple[Any, ...],
                            kwargs: dict[str, Any],
                            output: Any,
                            _target_r: int = pass_r,
                        ):
                            step = int(kwargs.get("step", 0)) if kwargs else 0
                            if step != _target_r:
                                return None
                            x_in = args[0] if args else kwargs.get("x")
                            if not isinstance(output, tuple):
                                return x_in
                            _restore_skipped_attnres_sources(mod, kwargs, x_in)
                            return (x_in, *output[1:])

                        handles.append(block.register_forward_hook(_ablate_pass_hook, with_kwargs=True))
                    ab_logits = model(input_ids)["logits"]
                    kl = _kl_logits(base_logits, ab_logits)
                    flip = float((ab_logits.argmax(-1) != base_logits.argmax(-1)).float().mean().item())
                    arloop_pass_ablation.append(
                        {
                            "pass_index": pass_r,
                            "kl_to_base": kl,
                            "top1_flip_rate": flip,
                        }
                    )
                except (ValueError, RuntimeError, NotImplementedError, IndexError):
                    arloop_pass_ablation.append(
                        {
                            "pass_index": pass_r,
                            "kl_to_base": None,
                            "top1_flip_rate": None,
                        }
                    )
                finally:
                    for h in handles:
                        h.remove()

        return to_strict_json(
            {
                "schema": "tinyarch-lab-depthbench-v1",
                "num_slots": n_slots,
                "num_blocks": n_blocks,
                "adjacent_angular_distances": adjacent_angles,
                "end_to_end_angular_distance": end_to_end_angle,
                "layer_skip_sensitivity": layer_skip_kl,
                "back_three_quarter_skip_kl": back_3q_skip_matrix,
                "permutation_sensitivity": permutation_sensitivity,
                "arloop_pass_ablation": arloop_pass_ablation,
            }
        )
    finally:
        model.train(was_training)
