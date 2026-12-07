"""Execution schedules and differentiable exit helpers for tied depth."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._utils import safe_autocast_disabled
from ..config import LMConfig

LOOP_MODES = frozenset(
    {
        "none",
        "abcabc",
        "aabbcc",
        "prc",
        "ouro",
        "mor",
        "deeploop",
        "shift1_fbt",
        "fixed_recursive",
        "ut_act",
        "loopformer",
        "circle",
        "benice",
        "plt",
        "discoloop",
        "foil",
        "huginn",
        "fbt_shortcut",
        "deq",
        "yoco_u",
        "molt_r",
        "molt_kv",
        "u_molt",
        "loopres",
        "alf",
    }
)
PRC_LOOP_MODES = frozenset({"prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt"})


def shift_prefix_memory(tensor: Tensor, shift: int) -> Tensor:
    """Shift [B, T, ...] right by ``shift`` tokens with zero-padding for t < shift."""
    if shift <= 0:
        return tensor
    t = tensor.shape[1]
    pad_dims = (0, 0) * (tensor.ndim - 2) + (shift, 0)
    return F.pad(tensor, pad_dims)[:, :t]


class MoLAAggregator(nn.Module):
    """Mixture-of-Loops Attention over cross-loop hidden/KV memory states (arXiv:2611.34923)."""

    def __init__(self, d_model: int, max_loops: int, eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        if d_model < 1 or max_loops < 1:
            raise ValueError("MoLAAggregator dimensions must be positive")
        self.d_model = d_model
        self.max_loops = max_loops
        self.eps = eps
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=init_std)
        self.q_proj.weight._tinyarch_role = "router"
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=init_std)
        self.out_proj.weight._tinyarch_role = "router"
        self.loop_logits = nn.Parameter(torch.zeros(max_loops))
        self.loop_logits._tinyarch_role = "gate_1d"

    def forward(self, query: Tensor, memory_states: list[Tensor] | Tensor, *, causal_shift: int = 0) -> Tensor:
        mem = torch.stack(list(memory_states), dim=-2) if not isinstance(memory_states, Tensor) else memory_states
        if mem.shape[-2] > self.max_loops:
            mem = mem[..., -self.max_loops :, :]
        if causal_shift > 0:
            mem = shift_prefix_memory(mem, causal_shift)
        m = mem.shape[-2]
        with safe_autocast_disabled(query.device.type):
            qf = query.float()
            q_rms = qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + self.eps)
            q = F.linear(q_rms, self.q_proj.weight.float())
            mf = mem.float()
            keys = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + self.eps)
            scores = (q.unsqueeze(-2) * keys).sum(-1) / math.sqrt(self.d_model)
            scores = scores + self.loop_logits[:m].float()
            weights = scores.softmax(dim=-1)
            agg = (weights.unsqueeze(-1) * mf).sum(dim=-2)
            out = F.linear(agg, self.out_proj.weight.float())
        return out.to(query.dtype)


class FinalLoopMixtureGate(nn.Module):
    """Per-token mixture gate over parallel final-loop core branches (arXiv:2612.04683)."""

    def __init__(self, d_model: int, branches: int, init_std: float = 0.02) -> None:
        super().__init__()
        if d_model < 1 or branches < 2:
            raise ValueError("FinalLoopMixtureGate requires d_model >= 1 and branches >= 2")
        self.d_model = d_model
        self.branches = branches
        self.offset_projs = nn.ModuleList(nn.Linear(d_model, d_model, bias=False) for _ in range(branches - 1))
        for proj in self.offset_projs:
            nn.init.normal_(proj.weight, std=init_std)
        self.gate = nn.Linear(d_model, branches, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.gate.weight._tinyarch_role = "router"
        self.gate.bias._tinyarch_role = "router"

    def make_branches(self, h: Tensor) -> list[Tensor]:
        return [h] + [h + proj(h) for proj in self.offset_projs]

    def weights(self, query: Tensor) -> Tensor:
        with safe_autocast_disabled(query.device.type):
            logits = F.linear(query.float(), self.gate.weight.float(), self.gate.bias.float())
            return logits.softmax(dim=-1)

    def forward(self, query: Tensor, branch_outputs: list[Tensor]) -> Tensor:
        if len(branch_outputs) != self.branches:
            raise ValueError(f"Expected {self.branches} branch outputs, got {len(branch_outputs)}")
        w = self.weights(query).to(branch_outputs[0].dtype)
        branch_dim = w.ndim - 1
        stacked = torch.stack(branch_outputs, dim=branch_dim)
        while w.ndim < stacked.ndim:
            w = w.unsqueeze(-1)
        return (w * stacked).sum(dim=branch_dim)


class LoopResAggregator(nn.Module):
    """Sliding-window attention over recent loop outputs with trainable loop-aware keys."""

    def __init__(self, d_model: int, max_loops: int, window: int, eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        if d_model < 1 or max_loops < 1 or window < 1:
            raise ValueError("LoopResAggregator dimensions must be positive")
        self.d_model = d_model
        self.max_loops = max_loops
        self.window = window
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(d_model))
        self.query._tinyarch_role = "gate_1d"
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=init_std)
        self.q_proj.weight._tinyarch_role = "router"
        self.loop_keys = nn.Parameter(torch.randn(max_loops, d_model) * init_std)
        self.loop_keys._tinyarch_role = "router"
        self.loop_bias = nn.Parameter(torch.zeros(max_loops))
        self.loop_bias._tinyarch_role = "gate_1d"

    def forward(self, current: Tensor, history: list[tuple[int, Tensor]]) -> Tensor:
        recent = history[-self.window :]
        if not recent:
            return current
        step_ids = [min(s, self.max_loops - 1) for s, _ in recent]
        vals = torch.stack([h for _, h in recent], dim=-2)
        with safe_autocast_disabled(current.device.type):
            vf = vals.float()
            keys = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + self.eps)
            keys = keys + self.loop_keys[step_ids].float()[None, None, :, :]
            cf = current.float()
            c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + self.eps)
            q = self.query.float()[None, None, :] + F.linear(c_rms, self.q_proj.weight.float())
            logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(self.d_model)
            logits = logits + self.loop_bias[step_ids].float()[None, None, :]
            weights = logits.softmax(dim=-1).to(vals.dtype)
        return (weights.unsqueeze(-1) * vals).sum(dim=-2)


class ALFAggregator(nn.Module):
    """Causal shifted t-1 sublayer depth attention with RMS-normalized keys (arXiv:2611.31154)."""

    def __init__(self, d_model: int, max_depth_sources: int, eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        if d_model < 1 or max_depth_sources < 1:
            raise ValueError("ALFAggregator dimensions must be positive")
        self.d_model = d_model
        self.max_depth_sources = max_depth_sources
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(d_model))
        self.query._tinyarch_role = "gate_1d"
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=init_std)
        self.q_proj.weight._tinyarch_role = "router"
        self.depth_bias = nn.Parameter(torch.zeros(max_depth_sources))
        self.depth_bias._tinyarch_role = "gate_1d"

    def forward(self, current: Tensor, depth_sources: list[Tensor]) -> Tensor:
        if not depth_sources:
            return torch.zeros_like(current)
        shifted = [shift_prefix_memory(src, 1) for src in depth_sources[: self.max_depth_sources]]
        vals = torch.stack(shifted, dim=-2)
        s = vals.shape[-2]
        with safe_autocast_disabled(current.device.type):
            vf = vals.float()
            keys = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + self.eps)
            cf = current.float()
            c_rms = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + self.eps)
            q = self.query.float()[None, None, :] + F.linear(c_rms, self.q_proj.weight.float())
            logits = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(self.d_model)
            logits = logits + self.depth_bias[:s].float()[None, None, :]
            weights = logits.softmax(dim=-1).to(vals.dtype)
        return (weights.unsqueeze(-1) * vals).sum(dim=-2)


class DeltaDepthHalter(nn.Module):
    """Token-local halting hazard inferred from the change over a ring turn."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, 1)
        self.proj.weight._tinyarch_role = "router"
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, previous: Tensor, current: Tensor) -> Tensor:
        delta = (current.float() - previous.float()).abs()
        with safe_autocast_disabled(current.device.type):
            return F.linear(delta, self.proj.weight.float(), self.proj.bias.float()).squeeze(-1)


class LoopController(nn.Module):
    """Separate recurrence policy from transformer block implementation.

    ``step_input`` is called once at each full-stack/core pass boundary (not
    before every block). ``execution_plan`` keeps prelude and coda untied.
    """

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.config = config
        self.mode = config.loop_mode
        self.repeats = (
            (config.circle_max_steps or config.loop_repeats) if self.mode == "circle" else config.loop_repeats
        )
        if self.repeats < 1:
            raise ValueError("loop_repeats must be positive")
        if self.mode not in LOOP_MODES:
            raise ValueError(f"Unknown loop mode: {self.mode}")
        if self.mode in PRC_LOOP_MODES:
            if config.loop_prelude_layers + config.loop_coda_layers >= config.n_layers:
                raise ValueError("Recursive core requires layers between prelude and coda")
            config.validate()
        self.residual_scale = 1 / math.sqrt(2 * self.repeats) if self.mode == "deeploop" else 1.0
        self.step_embeddings = (
            nn.Embedding(self.repeats, config.d_model) if self.mode not in {"none", "fixed_recursive", "deq"} else None
        )
        if self.step_embeddings is not None:
            nn.init.normal_(self.step_embeddings.weight, std=config.init_std)
        self.halt = nn.Linear(config.d_model, 1) if self.mode in {"ouro", "mor", "ut_act", "benice"} else None
        if self.halt is not None:
            nn.init.zeros_(self.halt.weight)
            nn.init.constant_(self.halt.bias, -1.0 if self.mode == "mor" else 0.0)
            self.halt.weight._tinyarch_role = "router"
            self.halt.bias._tinyarch_role = "router"
        self.W_fb = (
            nn.Linear(config.d_model, config.d_model, bias=False)
            if self.mode in {"shift1_fbt", "fbt_shortcut"}
            else None
        )
        if self.W_fb is not None:
            nn.init.zeros_(self.W_fb.weight)

        self.iter_adaln = nn.Embedding(self.repeats, 2 * config.d_model) if config.loop_iter_adaln else None
        if self.iter_adaln is not None:
            nn.init.zeros_(self.iter_adaln.weight)

        self.delta_halter = DeltaDepthHalter(config.d_model) if self.mode == "circle" else None
        self.loop_condition = (
            nn.Linear(config.d_model, config.d_model, bias=False) if self.mode == "loopformer" else None
        )
        self.shortcut_gate = nn.Parameter(torch.zeros(config.d_model)) if self.mode == "fbt_shortcut" else None

    def execution_plan(self) -> list[tuple[int, int]]:
        return self.plan(self.config)

    @staticmethod
    def plan(config: LMConfig) -> list[tuple[int, int]]:
        mode = config.loop_mode
        n = config.n_layers
        repeats = (config.circle_max_steps or config.loop_repeats) if mode == "circle" else config.loop_repeats
        if mode in {"none", "shift1_fbt"}:
            return [(layer, 0) for layer in range(n)]
        if mode == "yoco_u":
            mid = n // 2
            return [(layer, step) for step in range(repeats) for layer in range(mid)] + [
                (layer, repeats - 1) for layer in range(mid, n)
            ]
        if mode == "aabbcc":
            return [(layer, step) for layer in range(n) for step in range(repeats)]
        if mode in PRC_LOOP_MODES:
            pre, end = config.loop_prelude_layers, n - config.loop_coda_layers
            return (
                [(layer, 0) for layer in range(pre)]
                + [(layer, step) for step in range(repeats) for layer in range(pre, end)]
                + [(layer, repeats - 1) for layer in range(end, n)]
            )
        if mode == "circle":
            return [((layer + step) % n, step) for step in range(repeats) for layer in range(n)]
        return [(layer, step) for step in range(repeats) for layer in range(n)]

    def step_input(self, x: Tensor, embedded: Tensor, step: int) -> Tensor:
        if step < 0 or step >= self.repeats:
            raise ValueError("Recursion step outside configured range")
        if (
            self.mode == "huginn"
            and self.training
            and self.repeats > self.config.huginn_backprop_loops
            and step > 0
            and step == self.repeats - self.config.huginn_backprop_loops
        ):
            x = x.detach()
        if self.mode == "fbt_shortcut" and step > 0 and self.shortcut_gate is not None:
            x = self.feedback(embedded, x) + self.shortcut_gate.sigmoid().to(x.dtype) * x
        if self.mode == "loopformer" and self.loop_condition is not None and self.step_embeddings is not None:
            condition = self.loop_condition(self.step_embeddings.weight[step]).to(x.dtype)
            x = x * (1 + self.config.loopformer_mod_bound * condition.tanh())
        should_inject = (
            self.config.loop_input_injection
            and step > 0
            and (
                self.mode in {"prc", "molt_r", "u_molt"}
                or (
                    self.mode == "fixed_recursive"
                    and (
                        (self.config.loop_truncate_bptt > 0 and self.config.loop_prelude_layers > 0)
                        or self.config.loop_core_input == "embedding"
                    )
                )
                or (self.mode in {"loopres", "alf"} and self.config.loop_core_input == "embedding")
            )
        )
        if should_inject:
            x = x + embedded
        if self.step_embeddings is not None and self.mode not in ("shift1_fbt", "loopformer"):
            x = x + self.step_embeddings.weight[step].to(x.dtype)
        if self.iter_adaln is not None:
            scale, shift = self.iter_adaln.weight[step].to(x.dtype).chunk(2)
            x = F.layer_norm(x, (self.config.d_model,), eps=self.config.norm_eps) * (1 + scale) + shift
        return x

    def halting_logits(self, x: Tensor) -> Tensor:
        if self.halt is None:
            return x.new_zeros(x.shape[:-1])
        with safe_autocast_disabled(x.device.type):
            return F.linear(x.float(), self.halt.weight.float(), self.halt.bias.float()).squeeze(-1)

    def feedback(self, x: Tensor, top: Tensor) -> Tensor:
        """Shift top-layer states right, never letting position t see top[t]."""
        if self.W_fb is None:
            return x
        shifted = torch.cat((torch.zeros_like(top[:, :1]), top[:, :-1]), dim=1)
        return x + self.W_fb(shifted)

    def exit_weights(self, logits: list[Tensor]) -> Tensor:
        """Normalized per-token distribution over all Ouro exits (..., R)."""
        if not logits:
            raise ValueError("At least one exit is required")
        return torch.stack(logits, dim=-1).float().softmax(-1)

    def exit_distribution(self, logits: list[Tensor]) -> Tensor:
        """Survival-hazard exits; the last exit consumes all remaining mass."""
        if not logits:
            raise ValueError("At least one exit is required")
        hazard = torch.stack(logits, -1).float().sigmoid()
        hazard = torch.cat((hazard[..., :-1], torch.ones_like(hazard[..., -1:])), -1)
        survival = torch.cat((torch.ones_like(hazard[..., :1]), (1 - hazard[..., :-1]).cumprod(-1)), -1)
        return survival * hazard

    def reembed(self, x: Tensor, embedding_weight: Tensor) -> Tensor:
        """Soft discrete bottleneck over a small token shortlist, position-local."""
        if self.mode != "discoloop":
            return x
        with safe_autocast_disabled(x.device.type):
            logits = F.linear(x.float(), embedding_weight.float()) / math.sqrt(x.shape[-1])
            values, indices = logits.topk(min(4, embedding_weight.shape[0]), dim=-1)
            tokens = F.embedding(indices, embedding_weight.float())
            return (tokens * values.softmax(-1).unsqueeze(-1)).sum(-2).to(x.dtype)

    def complete_step(
        self, previous: Tensor, current: Tensor, step: int, state: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Finish one full recurrence, preserving exited token states.

        The caller owns ``state`` for one forward pass. ACT returns the weighted
        running state and stores ``recurrence`` for the next unrolled step.
        """
        state = {} if state is None else state
        aux = current.new_zeros((), dtype=torch.float32)
        if self.mode == "huginn":
            if "steps" not in state:
                if self.training:
                    noise = torch.randn((*current.shape[:-2], 1, 1), device=current.device)
                    steps = (self.config.huginn_mean * (self.config.huginn_sigma * noise).exp()).round()
                else:
                    steps = current.new_full((*current.shape[:-2], 1, 1), self.config.huginn_mean)
                state["steps"] = steps.clamp(1, self.repeats)
            bounded = previous + (current - previous).tanh()
            current = torch.where(step < state["steps"], bounded, previous)
        elif self.mode in {"ut_act", "circle", "benice"}:
            mass = state.get("mass", torch.zeros_like(current[..., 0], dtype=torch.float32))
            if self.mode == "circle" and self.delta_halter is not None:
                probability = self.delta_halter(previous, current).sigmoid()
            else:
                probability = self.halting_logits(current).float().sigmoid()
            active = mass < self.config.act_threshold
            final = step == self.repeats - 1
            remainder = 1 - mass
            take_remainder = (mass + probability >= self.config.act_threshold) | final
            weight = torch.where(take_remainder, remainder, probability) * active
            state["mass"] = mass + weight
            accumulated = state.get("accumulated", torch.zeros_like(current))
            accumulated = accumulated + weight.to(current.dtype).unsqueeze(-1) * current
            state["accumulated"] = accumulated
            state["recurrence"] = torch.where(active.unsqueeze(-1), current, previous)
            if self.mode == "ut_act":
                aux = self.config.act_ponder_weight * (active.float() + weight * take_remainder).mean()
            elif self.mode == "benice":
                # Penalize unnecessary depth in proportion to update magnitude.
                aux = (
                    self.config.act_ponder_weight
                    * (weight * (current.float() - previous.float()).square().mean(-1)).mean()
                )
            current = accumulated + (1 - state["mass"]).to(current.dtype).unsqueeze(-1) * current
        elif self.mode == "deq":
            current = previous.lerp(current, 0.5)
        return current, aux, state

    def solve_fixed_point(self, function: Callable[[Tensor], Tensor], initial: Tensor) -> Tensor:
        """Damped fixed-point solve and one-term Neumann adjoint correction.

        Forward iterations do not retain a graph. Two differentiable evaluations
        produce the approximation dL/dtheta = g (I + J) df/dtheta.
        """
        with torch.no_grad():
            fixed = initial
            for _ in range(self.repeats):
                fixed = fixed.lerp(function(fixed), 0.5)
        if not torch.is_grad_enabled():
            return fixed
        first = function(fixed.detach())
        second = function(first)
        # Preserve the solver value while retaining the two-step gradient.
        return fixed + second - second.detach()

    def multi_exit_loss(
        self, losses: list[Tensor], logits: list[Tensor], entropy_coef: float = 0.01
    ) -> tuple[Tensor, Tensor]:
        """Weighted token CE and negative entropy regularizer over every exit."""
        if len(losses) != len(logits):
            raise ValueError("Every exit must supply a loss and a halting logit")
        weights = (
            self.exit_distribution(logits) if self.config.ouro_exit_mode == "survival" else self.exit_weights(logits)
        )
        weighted = (torch.stack(losses, -1).float() * weights).sum(-1).mean()
        negative_entropy = (weights * weights.clamp_min(1e-8).log()).sum(-1).mean()
        return weighted, entropy_coef * negative_entropy

    def recursion_mask(self, x: Tensor, active: Tensor | None = None) -> Tensor:
        """Monotone token continuation mask, with straight-through gradients.

        In dense reference execution callers retain exited token states using
        this mask; sparse kernels may skip their computation entirely.
        """
        probability = 1 - self.halting_logits(x).float().sigmoid()
        hard = (probability > 0.5).to(probability.dtype)
        continuation = hard + probability - probability.detach() if self.training else hard
        if active is not None:
            continuation = continuation * active
        return continuation.to(x.dtype)
