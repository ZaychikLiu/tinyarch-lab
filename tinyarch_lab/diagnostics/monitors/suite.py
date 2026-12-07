"""MonitorSuite orchestrator and batched-expert exclusion helper."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, cast

import torch
from torch import nn

from tinyarch_lab.diagnostics.rules import evaluate_health
from tinyarch_lab.models.lm import ModularBlock
from tinyarch_lab.models.macro.moe import DenseFFN, MoEFFN, _is_backward_recompute, _is_plain_linear

from .base import SpecialistMonitor, to_strict_json
from .depth_residual import DepthResidualMonitor
from .loop import LoopMonitor
from .mixers import LinearAndAttentionMonitor
from .moe import MoEMonitor
from .precision_rlvr import PrecisionAndRLVRMonitor

MONITOR_REGISTRY: dict[str, type[SpecialistMonitor]] = {
    "moe": MoEMonitor,
    "loop": LoopMonitor,
    "depth_residual": DepthResidualMonitor,
    "mixers": LinearAndAttentionMonitor,
    "precision_rlvr": PrecisionAndRLVRMonitor,
}


def find_batched_experts(modules: Iterable[nn.Module]) -> set[nn.Module]:
    """Return routed DenseFFN experts executed via batched matmuls (must not be hooked)."""
    return {
        expert
        for router in modules
        if isinstance(router, MoEFFN) and router.num_experts > 1
        for expert in router.experts
        if isinstance(expert, DenseFFN)
        and expert.kind in {"swiglu", "relu2", "situ_glu"}
        and expert.conv is None
        and expert.canon_d is None
        and expert.mlp_out_conv is None
        and _is_plain_linear(expert.w_up)
        and _is_plain_linear(expert.w_down)
        and (expert.w_gate is None or _is_plain_linear(expert.w_gate))
    }


class MonitorSuite:
    """Context manager attaching one or more specialist read-only monitors to a model."""

    def __init__(
        self,
        model: nn.Module,
        components: Iterable[str | SpecialistMonitor] | None = None,
        *,
        max_layers: int | None = None,
    ) -> None:
        if max_layers is not None and (not isinstance(max_layers, int) or max_layers < 0):
            raise ValueError("max_layers must be a nonnegative integer or None")
        self.model = model
        self.max_layers = max_layers
        self.monitors: dict[str, SpecialistMonitor] = {}
        self._handles: list[Any] = []
        self._module_callbacks: dict[nn.Module, list[Callable[..., Any]]] = {}
        self._active = False
        self._in_hook = False

        selected: list[str | SpecialistMonitor] = list(MONITOR_REGISTRY) if components is None else list(components)
        for item in selected:
            if isinstance(item, SpecialistMonitor):
                self.monitors[item.name] = item
            elif isinstance(item, str):
                if item not in MONITOR_REGISTRY:
                    raise ValueError(f"Unknown monitor component {item!r}; expected one of {sorted(MONITOR_REGISTRY)}")
                self.monitors[item] = MONITOR_REGISTRY[item]()
            else:
                raise TypeError(f"Monitor component must be str or SpecialistMonitor, got {type(item).__name__}")

    def get(self, name: str) -> SpecialistMonitor:
        if name not in self.monitors:
            raise KeyError(f"Monitor component {name!r} is not active in this suite")
        return self.monitors[name]

    def reset(self, *, preserve_bias_history: bool = False) -> None:
        """Reset accumulated per-step observations across all configured monitors."""
        for monitor in self.monitors.values():
            if preserve_bias_history and isinstance(monitor, MoEMonitor):
                monitor.reset(preserve_bias_history=True)
            else:
                monitor.reset()

    def _register_hook(self, module: nn.Module, callback: Callable[..., Any]) -> Any:
        callbacks = self._module_callbacks.get(module)
        if callbacks is None:
            callbacks = []
            self._module_callbacks[module] = callbacks

            @torch.no_grad()
            def observe(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
                if self._in_hook or output is None or _is_backward_recompute():
                    return
                self._in_hook = True
                try:
                    for cb in callbacks:
                        cb(mod, args, kwargs, output)
                finally:
                    self._in_hook = False

            handle = module.register_forward_hook(observe, with_kwargs=True)
            self._handles.append(handle)
        callbacks.append(callback)
        return self._handles[-1]

    def _begin_forward(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        for monitor in self.monitors.values():
            monitor.begin_forward()

    def attach_with_sets(
        self,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        """Attach all configured monitors using an externally managed hook registrar."""
        for monitor in self.monitors.values():
            monitor.attach(
                self.model,
                register_hook,
                included=included,
                batched_experts=batched_experts,
            )

    def _compute_scope(self) -> tuple[set[nn.Module] | None, set[nn.Module]]:
        modules = list(self.model.modules())
        blocks = [m for m in modules if isinstance(m, ModularBlock)]
        included: set[nn.Module] | None = None
        if self.max_layers is not None:
            if blocks:
                included = {child for block in blocks[: self.max_layers] for child in block.modules()}
                included.add(self.model)
                modules = [m for m in modules if m in included]
            elif self.max_layers == 0:
                included = set()
                modules = []
        mod_set = set(modules)
        batched_experts = find_batched_experts(mod_set)
        return included, batched_experts

    def __enter__(self) -> MonitorSuite:
        if self._active:
            raise RuntimeError("MonitorSuite already active")
        self._active = True
        self._in_hook = False
        try:
            included, batched_experts = self._compute_scope()
            self._handles.append(self.model.register_forward_pre_hook(self._begin_forward))
            self.attach_with_sets(
                self._register_hook,
                included=included,
                batched_experts=batched_experts,
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._module_callbacks.clear()
        self._in_hook = False
        self._active = False

    def summarize(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for monitor in self.monitors.values():
            part = monitor.summarize()
            merged.update(part)
        return cast(dict[str, Any], to_strict_json(merged))

    def evaluate(
        self,
        policy: str = "default",
        *,
        step: int = 0,
        capabilities: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        summary = self.summarize()
        return evaluate_health([{"step": int(step), **summary}], policy=policy, capabilities=capabilities)
