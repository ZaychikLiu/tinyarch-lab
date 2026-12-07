"""Read-only forward observations for the modular language model."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, TypeGuard

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.models.lm import ModularBlock
from tinyarch_lab.models.macro.looped import (
    ALFAggregator,
    FinalLoopMixtureGate,
    LoopController,
    LoopResAggregator,
    MoLAAggregator,
)
from tinyarch_lab.models.macro.moe import DenseFFN, MoEFFN, _is_backward_recompute
from tinyarch_lab.models.macro.residual import (
    AttnResAggregator,
    DepthResidualAggregator,
    HyperConnectionRouter,
    sinkhorn_knopp,
)
from tinyarch_lab.models.mixers.attention import MLAMixer, StandardAttentionMixer, TPAMixer, _is_fake
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer
from tinyarch_lab.optim.internal_medicine import _estimate_a_log_horizon

if TYPE_CHECKING:
    from .monitors.suite import MonitorSuite


def _observable(value: Any) -> TypeGuard[Tensor]:
    return isinstance(value, Tensor) and not _is_fake(value) and value.numel() > 0


def _rms(value):
    return value.float().square().mean().sqrt()


def _exposed(module, extras, metrics, *names):
    for name in names:
        for value in (extras.get(name), metrics.get(name), getattr(module, "last_" + name, None)):
            if isinstance(value, (float, int)) or _observable(value):
                return value
    return None


class DiagnosticsHookSession:
    """Collect forward statistics across microbatches inside a context manager.

    Observations are local to the process. Expert counts accumulate per physical
    router, then concatenate in registration order so distinct experts stay distinct.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_layers: int | None = None,
        include_extended_monitors: bool = False,
        extended_suite: MonitorSuite | None = None,
    ) -> None:
        if max_layers is not None and (not isinstance(max_layers, int) or max_layers < 0):
            raise ValueError("max_layers must be a nonnegative integer or None")
        self.model = model
        self.max_layers = max_layers
        self.include_extended_monitors = bool(include_extended_monitors)
        self._provided_extended_suite = extended_suite
        self._handles: list[Any] = []
        self._module_callbacks: dict[nn.Module, list[Any]] = {}
        self._values: defaultdict[str, list[Tensor | float | int]] = defaultdict(list)
        self._flags: dict[str, bool] = {}
        self._counts: dict[MoEFFN, Tensor] = {}
        self._routers: dict[MoEFFN, str] = {}
        self._previous: dict[tuple[nn.Module, tuple[str, int]], tuple[int, Tensor]] = {}
        self._stream_calls: dict[tuple[nn.Module, str], tuple[int, int]] = {}
        self._loop_steps: dict[ModularBlock, set[int]] = {}
        self._moe_prev_assignments: dict[MoEFFN, Tensor] = {}
        self._moe_step_entropies: dict[MoEFFN, dict[int, float]] = {}
        self._extended_suite: MonitorSuite | None = None
        self._active = False
        self._in_hook = False

    def __enter__(self) -> DiagnosticsHookSession:
        if self._active:
            raise RuntimeError("diagnostics session already active")
        self._active = True
        self._in_hook = False
        try:
            modules = list(self.model.modules())
            blocks = [module for module in modules if isinstance(module, ModularBlock)]
            if self.max_layers is not None:
                if blocks:
                    included = {child for block in blocks[: self.max_layers] for child in block.modules()}
                    modules = [module for module in modules if module in included]
                elif self.max_layers == 0:
                    modules = []
            from .monitors import MonitorSuite, find_batched_experts

            # An ordinary routed expert can execute via batched matrix products.
            # Hooks on its plain linears would themselves disable that fast path.
            included = set(modules)
            self._routers = {
                module: name
                for name, module in self.model.named_modules()
                if module in included and isinstance(module, MoEFFN)
            }
            batched_experts = find_batched_experts(self._routers)
            plans: dict[int, defaultdict[int, list[int]]] = {}
            for module in modules:
                if isinstance(module, ModularBlock) and module.config.loop_mode != "none":
                    config_id = id(module.config)
                    if config_id not in plans:
                        steps_map: defaultdict[int, list[int]] = defaultdict(list)
                        for layer, step in LoopController.plan(module.config):
                            steps_map[layer].append(step)
                        plans[config_id] = steps_map
                    steps = plans[config_id][module.layer_idx]
                    if len(steps) > 1:
                        self._loop_steps[module] = set(steps[:-1])
                if module not in batched_experts:
                    self._attach(module)
            if self.include_extended_monitors:
                suite = (
                    self._provided_extended_suite
                    if self._provided_extended_suite is not None
                    else MonitorSuite(self.model)
                )
                suite_included = (included | {self.model}) if self.max_layers is not None else None
                suite.attach_with_sets(self._hook, included=suite_included, batched_experts=batched_experts)
                self._extended_suite = suite
            if (self._loop_steps or self._routers or self._extended_suite is not None) and not isinstance(
                self.model, ModularBlock
            ):
                self._handles.append(self.model.register_forward_pre_hook(self._begin_forward))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._module_callbacks.clear()
        self._previous.clear()
        self._stream_calls.clear()
        self._loop_steps.clear()
        self._moe_prev_assignments.clear()
        self._moe_step_entropies.clear()
        self._in_hook = False
        self._active = False

    def _begin_forward(self, module, args):
        self._previous.clear()
        self._stream_calls.clear()
        self._moe_prev_assignments.clear()
        self._moe_step_entropies.clear()
        if self._extended_suite is not None:
            for monitor in self._extended_suite.monitors.values():
                monitor.begin_forward()

    def _hook(self, module, callback):
        callbacks = self._module_callbacks.get(module)
        if callbacks is None:
            callbacks = []
            self._module_callbacks[module] = callbacks

            @torch.no_grad()
            def observe(mod, args, kwargs, output):
                if self._in_hook or output is None or _is_backward_recompute():
                    return
                self._in_hook = True
                try:
                    for cb in callbacks:
                        cb(mod, args, kwargs, output)
                finally:
                    self._in_hook = False

            self._handles.append(module.register_forward_hook(observe, with_kwargs=True))
        callbacks.append(callback)

    def _attach(self, module):
        if isinstance(module, ModularBlock):
            self._hook(module, self._block)
        elif isinstance(module, DenseFFN):
            self._hook(module.w_down, self._ffn_hidden)
        elif isinstance(module, MoEFFN):
            self._hook(module, self._moe)
        elif isinstance(module, (StandardAttentionMixer, SparseAttentionMixer, MLAMixer, TPAMixer)):
            self._hook(module, self._attention)
            for name in ("q", "k"):
                proj = getattr(module, f"{name}_proj", None)
                if proj is not None:
                    self._hook(proj, partial(self._projection, f"attn_{name}_rms"))
        elif isinstance(module, LinearAttentionMixer):
            self._hook(module, self._linear)
            if not self.include_extended_monitors:
                if module.beta_proj is not None and module.mixer_type != "ttt_linear":
                    self._hook(module.beta_proj, partial(self._beta, module))
                if module.decay_proj is not None:
                    self._hook(module.decay_proj, partial(self._decay, module))
        elif not self.include_extended_monitors:
            if isinstance(module, HyperConnectionRouter):
                # Router.read calls the projection directly, bypassing router.__call__.
                if module.mode == "loom_hc" and hasattr(module, "loom_gate"):
                    self._hook(module.loom_gate, partial(self._mhc, module))
                elif hasattr(module, "dynamic"):
                    self._hook(module.dynamic, partial(self._mhc, module))
            elif isinstance(module, AttnResAggregator):
                self._hook(module, self._depth)
            elif isinstance(module, MoLAAggregator):
                self._hook(module, self._mola)
            elif isinstance(module, LoopResAggregator):
                self._hook(module, self._loopres)
            elif isinstance(module, ALFAggregator):
                self._hook(module, self._alf)
            elif isinstance(module, FinalLoopMixtureGate):
                self._hook(module, self._flm)

    def _add(self, name, value):
        if _observable(value) and value.numel() == 1:
            self._values[name].append(value.detach().reshape(()).clone())
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            self._values[name].append(value)

    def _telemetry(self, module, extras):
        metrics = {**getattr(module, "last_telemetry", {}), **extras.get("telemetry", {})}
        for name, value in metrics.items():
            if name == "routing_entropy_by_step" and isinstance(value, dict):
                for step_k, step_val in sorted(value.items()):
                    self._add(f"routing_entropy_step_{step_k}", step_val)
            elif name != "expert_counts":
                self._add(name, value)
        return metrics

    def _block(self, module, args, kwargs, output):
        x = args[0] if args else kwargs.get("x")
        y = output[0]
        if not (_observable(x) and _observable(y)):
            return
        rms = _rms(x)
        self._add("input_rms", rms)
        self._add("output_rms", _rms(y))
        self._add("pre_norm_absmax_to_rms", x.abs().max().float() / rms.clamp_min(1e-30))
        self._add("branch_to_residual_rms", _rms(y.float() - x.float()) / (rms + 1e-12))
        if not self.include_extended_monitors and getattr(module, "hc", False) and x.ndim == 4:
            for router in getattr(module, "routes", ()):
                if isinstance(router, HyperConnectionRouter):
                    if router.mode == "ihc":
                        self._add("mhc_doubly_stochastic_err", 0.0)
                        self._add("mhc_negative_entry_frac", 0.0)
                    elif router.mode == "loom_hc" and hasattr(router, "loom_gate"):
                        source = x.mean(dim=-2).float()
                        source_norm = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6)
                        gates = F.linear(
                            source_norm,
                            router.loom_gate.weight.float(),
                            router.loom_gate.bias.float(),
                        ).reshape(*source.shape[:-1], 3, router.n_streams, router.loom_heads)
                        _, decay_logits, _ = gates.unbind(dim=-3)
                        gamma = torch.sigmoid(decay_logits)
                        self._add("mhc_doubly_stochastic_err", (gamma - 1.0).abs().max())
                        self._add("mhc_negative_entry_frac", 0.0)
                    break
        step = kwargs.get("step")
        if module not in self._loop_steps or step is None:
            return
        # SPS prediction calls bypass _exec_block (and its alf_agg argument).
        # Final-mixture branches call _exec_block in stable order at each step.
        stream = kwargs.get("stream_tag", "main" if "alf_agg" in kwargs else "direct")
        call_key = (module, stream)
        last_step, ordinal = self._stream_calls.get(call_key, (None, 0))
        ordinal = ordinal + 1 if last_step == step else 0
        self._stream_calls[call_key] = (step, ordinal)
        stream_tag = (stream, ordinal)
        key = (module, stream_tag)
        previous_step, previous = self._previous.pop(key, (None, None))
        if previous is not None and previous_step == step - 1 and previous.shape == y.shape:
            delta = _rms(y.float() - previous.float())
            self._add("loop_delta_rel", delta / (_rms(previous) + 1e-12))
        if step in self._loop_steps[module]:
            self._previous[key] = (step, y.detach())

    def _projection(self, name, module, args, kwargs, output):
        if _observable(output):
            self._add(name, _rms(output))

    def _ffn_hidden(self, module, args, kwargs, output):
        h = args[0] if args else kwargs.get("input")
        if _observable(h):
            magnitudes = h.float().abs()
            self._add("swiglu_absmax_to_rms", magnitudes.max() / _rms(h).clamp_min(1e-30))
            channel_mean = magnitudes.reshape(-1, h.shape[-1]).mean(0)
            self._add("ffn_dead_channel_frac", (channel_mean < 1e-6).float().mean())

    def _moe(self, module, args, kwargs, output):
        if not _observable(output[0]):
            return
        metrics = self._telemetry(module, {})
        counts = metrics.get("expert_counts")
        dispatch = getattr(module, "last_dispatch", None)
        if not _observable(counts) and _observable(dispatch):
            counts = dispatch[..., : module.num_experts].ne(0).sum(0)
        if _observable(counts):
            counts = counts.detach().reshape(-1)
            self._counts[module] = self._counts[module] + counts if module in self._counts else counts.clone()
        step = int(kwargs.get("step", 0))
        if getattr(module.config, "loop_mode", "none") != "none":
            if "routing_entropy" in metrics:
                ent_map = self._moe_step_entropies.setdefault(module, {})
                ent_map[step] = float(metrics["routing_entropy"])
            if _observable(dispatch):
                chosen = dispatch.detach() > 0
                prev = self._moe_prev_assignments.get(module)
                if step > 0 and prev is not None and prev.shape == chosen.shape and "cross_loop_jaccard" not in metrics:
                    inter = (chosen & prev).sum(-1).float()
                    union = (chosen | prev).sum(-1).clamp_min(1)
                    self._add("cross_loop_jaccard", (inter / union).mean())
                self._moe_prev_assignments[module] = chosen
        slot = min(step, module.router_steps - 1)
        bias = module.bias if slot == 0 else module.step_bias[slot - 1]
        if _observable(bias):
            self._add("moe_router_bias_absmax", bias.abs().max())

    def _attention(self, module, args, kwargs, output):
        if not _observable(output[0]):
            return
        extras = output[2]
        metrics = self._telemetry(module, extras)
        for field, key, reduction in (("lse", "attn_lse_max", torch.amax), ("sink_mass", "attn_sink_mass", torch.mean)):
            if key not in metrics:
                value = _exposed(module, extras, metrics, key, field)
                if value is None and field == "sink_mass":
                    probs = _exposed(module, extras, metrics, "attn_probs", "probs")
                    if _observable(probs) and probs.ndim >= 2:
                        value = probs[..., 0]
                if _observable(value):
                    self._add(key, reduction(value.float()))
                elif isinstance(value, (float, int)):
                    self._add(key, value)

    def _linear(self, module, args, kwargs, output):
        if not _observable(output[0]):
            return
        extras = output[2]
        self._telemetry(module, extras)
        if _observable(module.A_log):
            maximum = module.A_log.float().max()
            minimum = module.A_log.float().min()
            self._add("a_log_max", maximum)
            self._add("a_log_min", minimum)
        state = extras.get("final_state")
        if _observable(state):
            self._add("state_rms", _rms(state))
            self._add("state_absmax", state.abs().max())

    def _beta(self, mixer, module, args, kwargs, output):
        if not _observable(output):
            return
        kind = mixer.mixer_type
        if kind == "efla":
            eta = F.softplus(output.float()).transpose(1, 2).unsqueeze(-1)
            k_sq = 1.0
            if args and _observable(args[0]) and mixer.k_proj is not None:
                x_in = args[0]
                b, t, _ = x_in.shape
                k = (
                    mixer._project(mixer.k_proj, x_in)
                    .float()
                    .reshape(b, t, mixer.n_heads, mixer.head_dim)
                    .transpose(1, 2)
                )
                k_sq = k.square().sum(dim=-1, keepdim=True)
            eff = -torch.expm1(-eta * k_sq)
            self._add("effective_beta_k_sq_max", eff.max())
            self._add("beta_near_limit_frac", 0.0)
            return
        scale = mixer.config.beta_max
        if kind in {"gdn2", "gated_oja"}:
            scale = 1.0
        elif kind == "momentum_deltanet":
            scale = min(scale, 1.5)
        self._add("beta_max", output.float().max().sigmoid() * scale)
        beta_vals = output.float().sigmoid() * scale
        self._add("beta_near_limit_frac", (beta_vals >= 1.95).float().mean())
        k_sq_val: Tensor | float = 1.0
        if (
            kind in {"elu_linear", "elu_norm", "elu_qknorm", "gsa"}
            and args
            and _observable(args[0])
            and mixer.k_proj is not None
        ):
            x_in = args[0]
            b, t, _ = x_in.shape
            k = mixer._project(mixer.k_proj, x_in).float().reshape(b, t, mixer.n_heads, mixer.head_dim).transpose(1, 2)
            if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
                if kind == "elu_qknorm":
                    k = mixer._rms(k) * mixer.log_temperature.float().exp()
                k = F.elu(k) + 1.0
            elif kind == "gsa" and mixer.config.qk_norm:
                k = mixer._rms(k)
            k_sq_val = k.square().sum(dim=-1).transpose(1, 2)
        self._add("effective_beta_k_sq_max", (beta_vals * k_sq_val).max())

    def _decay(self, mixer, module, args, kwargs, output):
        if not _observable(output):
            return
        kind = mixer.mixer_type
        # These recurrences derive the final gate from additional inputs.
        if kind in {"lightnet", "mamba1"} or (kind == "stable_gdn2" and mixer.config.stable_gdn2_mode == "d_clamp"):
            return
        raw = output.float().unflatten(-1, (mixer.n_heads, mixer.decay_channels))
        log_decay = -torch.nn.functional.softplus(raw)
        if mixer.A_log is not None:
            log_decay = log_decay * mixer.A_log.float().exp()
        preclamp_min = log_decay.min()
        self._add("kda_preclamp_min_log_decay", preclamp_min)
        risk = bool(float(preclamp_min.item()) * mixer.config.chunk_size < -80.0)
        self._flags["kda_safe_gate_overflow_risk"] = self._flags.get("kda_safe_gate_overflow_risk", False) or risk
        if kind in {"kda", "precond_kda"}:
            log_decay = log_decay.clamp_min(mixer.config.kda_log_decay_floor)
        decay = log_decay.exp()
        if kind == "hgrn":
            floor = 1 - math.exp(-mixer.layer_idx / max(1, mixer.config.n_layers))
            decay = floor + (1 - floor) * raw.sigmoid()
        elif kind == "hgrn2":
            floor = mixer.layer_idx / max(1, mixer.config.n_layers) * mixer.lower_bound.float().sigmoid()
            decay = floor + (1 - floor) * decay
        self._add("decay_near_one_frac", (decay > 0.999).float().mean())
        self._add("decay_near_zero_frac", (decay < 1e-4).float().mean())

    def _mhc(self, router, module, args, kwargs, output):
        if not _observable(output):
            return
        n = router.n_streams
        if router.mode == "loom_hc":
            gates = output.float().reshape(*output.shape[:-1], 3, n, router.loom_heads)
            _, decay_logits, _ = gates.unbind(dim=-3)
            gamma = torch.sigmoid(decay_logits)
            self._add("mhc_doubly_stochastic_err", (gamma - 1.0).abs().max())
            self._add("mhc_negative_entry_frac", 0.0)
            return
        if router.fixed_eye_residual:
            self._add("mhc_doubly_stochastic_err", 0.0)
            self._add("mhc_negative_entry_frac", 0.0)
            return
        logits = (output[..., : n * n] + router.static[: n * n]).unflatten(-1, (n, n))
        if router.mode == "mhc":
            matrix = sinkhorn_knopp(logits, router.sinkhorn_iters)
        elif router.mode == "go_mhc":
            skew = logits.float() - logits.float().transpose(-2, -1)
            eye = torch.eye(n, device=logits.device)
            matrix = torch.linalg.solve(eye + skew, eye - skew).to(output.dtype)
        elif router.mode == "mhc_lite":
            mixture = logits.float().mean(-2).softmax(-1)
            idx = torch.arange(n, device=logits.device)
            matrix = mixture[..., (idx - idx[:, None]).remainder(n)].to(logits.dtype)
        else:
            matrix = logits.float()
        rows = (matrix.float().sum(-1) - 1).abs().max()
        cols = (matrix.float().sum(-2) - 1).abs().max()
        self._add("mhc_doubly_stochastic_err", torch.maximum(rows, cols))
        self._add("mhc_negative_entry_frac", (matrix < 0).float().mean())

    def _depth(self, module, args, kwargs, output):
        if not _observable(output):
            return
        sources = args[0] if args else kwargs["sources"]
        extra_sources = kwargs.get("extra_sources")
        if len(args) > 1 and not hasattr(module, "mode"):
            extra_sources = args[1]
        mode = getattr(module, "mode", "attnres")
        if mode in {"attnres", "block_attnres", "temporal_residual"}:
            values = module.source_values(sources, extra_sources).float()
            heads = values.unflatten(-1, (module.depth_heads, -1))
            keys = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + module.eps)
            scores = (keys * module.query.float()).sum(-1)
            scores[..., -1, :] += module.previous_bias.float()
            log_weights = scores.log_softmax(-2)
            self._add("attnres_depth_entropy", -(log_weights.exp() * log_weights).sum(-2).mean())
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
            if mode == "mudd":
                h = states[..., -1, :].float()
                h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + module.eps)
                weights = F.linear(h, module.mudd_proj.weight[:count].float()) + module.mudd_bias[:count].float()
            else:
                weights = module.depth_weights[:count].float()
            probs = weights.abs() + 1e-12
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-30)
            self._add("attnres_depth_entropy", -(probs * probs.clamp_min(1e-30).log()).sum(-1).mean())
            return
        values = module.source_values(sources, extra_sources).float()
        keys = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + module.eps)
        if mode == "mhar":
            k = keys.reshape(*values.shape[:-1], module.heads, module.width // module.heads)
            log_w = (k * module.depth_queries.float()).sum(-1).log_softmax(-2)
            self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-2).mean())
        elif mode == "lr_attnres":
            proj = F.linear(keys, module.depth_keys.weight.float())
            log_w = (proj * module.depth_queries.float()).sum(-1).log_softmax(-1)
            self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-1).mean())
        elif mode == "moda":
            log_w = torch.einsum("...sd,hd->...hs", keys, module.depth_queries.float()).log_softmax(-1)
            self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-1).mean())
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
                log_w = (p_heads * module.query.float()).sum(-1).log_softmax(-2)
                self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-2).mean())
            else:
                log_w = (pooled * module.query.float()).sum(-1).log_softmax(-1)
                self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-1).mean())
        elif mode == "whitematter":
            log_w = module.depth_queries.float().log_softmax(-1)
            self._add("attnres_depth_entropy", -(log_w.exp() * log_w).sum(-1).mean())
        elif mode == "ldm":
            gates = F.linear(values, module.ldm_gate.weight.float(), module.ldm_gate.bias.float()).reshape(
                *values.shape[:-1], 2, module.heads
            )
            alpha = torch.sigmoid(gates[..., 0, :])
            probs = alpha / alpha.sum(-2, keepdim=True).clamp_min(1e-30)
            self._add("attnres_depth_entropy", -(probs * probs.clamp_min(1e-30).log()).sum(-2).mean())

    def _mola(self, module, args, kwargs, output):
        if not args or not _observable(args[0]):
            return
        query = args[0]
        mem_in = args[1] if len(args) > 1 else kwargs.get("memory_states")
        if mem_in is None:
            return
        mem = torch.stack(list(mem_in), dim=-2) if not isinstance(mem_in, Tensor) else mem_in
        if mem.shape[-2] > module.max_loops:
            mem = mem[..., -module.max_loops :, :]
        m = mem.shape[-2]
        qf = query.float()
        q_rms = qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + module.eps)
        q = F.linear(q_rms, module.q_proj.weight.float())
        mf = mem.float()
        keys = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + module.eps)
        scores = (q.unsqueeze(-2) * keys).sum(-1) / math.sqrt(module.d_model) + module.loop_logits[:m].float()
        weights = scores.softmax(dim=-1)
        self._add("mola_loop_entropy", -(weights * weights.clamp_min(1e-30).log()).sum(-1).mean())
        self._add("mola_recency_mass", weights[..., -1].mean())

    def _loopres(self, module, args, kwargs, output):
        if not args or not _observable(args[0]):
            return
        current = args[0]
        history = args[1] if len(args) > 1 else kwargs.get("history")
        if not history:
            return
        recent = history[-module.window :]
        step_ids = [min(s, module.max_loops - 1) for s, _ in recent]
        vals = torch.stack([h for _, h in recent], dim=-2).float()
        keys = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + module.eps)
        keys = keys + module.loop_keys[step_ids].float()[None, None, :, :]
        cf = current.float()
        c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + module.eps)
        q = module.query.float()[None, None, :] + F.linear(c_rms, module.q_proj.weight.float())
        logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(module.d_model)
        logits = logits + module.loop_bias[step_ids].float()[None, None, :]
        weights = logits.softmax(dim=-1)
        self._add("loopres_window_entropy", -(weights * weights.clamp_min(1e-30).log()).sum(-1).mean())

    def _alf(self, module, args, kwargs, output):
        if not args or not _observable(args[0]):
            return
        current = args[0]
        depth_sources = args[1] if len(args) > 1 else kwargs.get("depth_sources")
        if not depth_sources:
            return
        vals = torch.stack(list(depth_sources[: module.max_depth_sources]), dim=-2).float()
        s = vals.shape[-2]
        keys = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + module.eps)
        cf = current.float()
        c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + module.eps)
        q = module.query.float()[None, None, :] + F.linear(c_rms, module.q_proj.weight.float())
        logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(module.d_model)
        logits = logits + module.depth_bias[:s].float()[None, None, :]
        weights = logits.softmax(dim=-1)
        self._add("alf_depth_entropy", -(weights * weights.clamp_min(1e-30).log()).sum(-1).mean())

    def _flm(self, module, args, kwargs, output):
        query = args[0] if args else kwargs.get("query")
        if not _observable(query):
            return
        w = module.weights(query)
        self._add("final_loop_branch_entropy", -(w * w.clamp_min(1e-30).log()).sum(-1).mean())
        self._add("final_loop_max_branch_weight", w.max(dim=-1).values.mean())

    def summarize(self) -> dict[str, Any]:
        """Return scalar histories and the accumulated, detached expert count vector."""
        result: dict[str, Any] = {name: [float(value) for value in values] for name, values in self._values.items()}
        for name, flag in self._flags.items():
            result[name] = bool(flag)
        if "a_log_min" in result:
            result["a_log_horizon_max"] = [_estimate_a_log_horizon(x) for x in result["a_log_min"]]
        if self._counts:
            by_router = {
                name: self._counts[router].cpu() for router, name in self._routers.items() if router in self._counts
            }
            result["expert_counts_by_router"] = by_router
            result["expert_counts"] = torch.cat(list(by_router.values()))
        if self._extended_suite is not None:
            ext = self._extended_suite.summarize()
            result["extended_monitors"] = ext
            for key, value in ext.items():
                if key not in result:
                    result[key] = value
        return result

    def merge_outputs(self, last_outputs: Mapping[str, Any]) -> dict[str, Any]:
        """Combine all sampled forwards with unobserved fields from the final microbatch."""
        summary = self.summarize()
        telemetry = last_outputs.get("telemetry", {})

        def unique_fields(fields):
            return {
                key: unique_fields(value) if isinstance(value, dict) else value
                for key, value in fields.items()
                if key not in summary
            }

        return {**last_outputs, "telemetry": unique_fields(telemetry), **summary}
