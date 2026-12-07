"""Reference feed-forward layers and FP32, tensor-only expert routing."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._utils import safe_autocast_disabled
from ..config import LMConfig
from ..norms import RMSNorm


def _is_backward_recompute() -> bool:
    if torch.compiler.is_compiling():
        return False
    get_task = getattr(torch._C, "_current_graph_task_id", None)
    return get_task is not None and get_task() != -1


class ResidualShortConv1d(nn.Module):
    """Zero-initialized residual causal depthwise 1D convolution on B,T,D tensors."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        if min(dim, kernel_size) < 1:
            raise ValueError("ShortConv dimensions must be positive")
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))
        self.weight._tinyarch_role = "gate_1d"

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def forward(self, x: Tensor, active_mask: Tensor | None = None) -> Tensor:
        if active_mask is not None:
            mask = active_mask.to(x.dtype)
            while mask.ndim < x.ndim:
                mask = mask.unsqueeze(-1)
            x_in = x * mask
        else:
            mask = None
            x_in = x
        y = F.conv1d(
            F.pad(x_in.transpose(1, 2), (self.kernel_size - 1, 0)),
            self.weight.to(x.dtype),
            groups=self.dim,
        ).transpose(1, 2)
        if mask is not None:
            y = y * mask
        return x + y


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_linear(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and module.bias is None
        and not _has_module_hooks(module)
        and not hasattr(module, "parametrizations")
        and "forward" not in module.__dict__
    )


class DenseFFN(nn.Module):
    def __init__(self, config: LMConfig, *, canon_d: bool = False) -> None:
        super().__init__()
        self.kind = config.ffn if config.ffn in ("relu2", "situ_glu", "powlu") else "swiglu"
        self.situ_beta1 = float(getattr(config, "situ_beta1", 4.0))
        self.situ_beta2 = float(getattr(config, "situ_beta2", 25.0))
        self.clamp = config.swiglu_clamp
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False) if self.kind != "relu2" else None
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.conv = (
            nn.Conv1d(config.d_ff, config.d_ff, config.conv_kernel_size, groups=config.d_ff, bias=False)
            if config.ffn == "conv_swiglu"
            else None
        )
        self.canon_d = ResidualShortConv1d(config.d_ff, config.conv_kernel_size) if canon_d else None
        self.mlp_out_conv = (
            ResidualShortConv1d(config.d_model, config.conv_kernel_size)
            if getattr(config, "conv_on_mlp_out", False)
            else None
        )
        if self.kind == "powlu":
            degree = int(getattr(config, "powlu_degree", 3))
            self.powlu_coef = nn.Parameter(torch.tensor([1.0 / (10.0**i) for i in range(degree)], dtype=torch.float32))
        else:
            self.register_parameter("powlu_coef", None)

    def reset_parameters(self) -> None:
        self.w_up.reset_parameters()
        if self.w_gate is not None:
            self.w_gate.reset_parameters()
        self.w_down.reset_parameters()
        if self.conv is not None:
            self.conv.reset_parameters()
        if self.canon_d is not None:
            self.canon_d.reset_parameters()
        if self.mlp_out_conv is not None:
            self.mlp_out_conv.reset_parameters()
        if self.powlu_coef is not None:
            degree = self.powlu_coef.numel()
            with torch.no_grad():
                self.powlu_coef.copy_(
                    torch.tensor(
                        [1.0 / (10.0**i) for i in range(degree)],
                        dtype=self.powlu_coef.dtype,
                        device=self.powlu_coef.device,
                    )
                )

    def _finish_hidden(self, h: Tensor, active_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if active_mask is not None:
            mask = active_mask.to(h.dtype)
            while mask.ndim < h.ndim:
                mask = mask.unsqueeze(-1)
            h = h * mask
        else:
            mask = None
        if self.conv is not None:
            h = self.conv(F.pad(h.transpose(-1, -2), (self.conv.kernel_size[0] - 1, 0))).transpose(-1, -2)
            if mask is not None:
                h = h * mask
        out = self.w_down(h)
        if self.mlp_out_conv is not None:
            out = self.mlp_out_conv(out, active_mask=active_mask)
        return out, h.new_zeros((), dtype=torch.float32)

    def _forward_from_up(self, x: Tensor, up: Tensor, active_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.canon_d is not None:
            up = self.canon_d(up, active_mask=active_mask)
        if self.w_gate is None:
            h = F.relu(up).square()
        elif self.kind == "situ_glu":
            gate = self.w_gate(x)
            situ = (self.situ_beta1 * torch.tanh(gate / self.situ_beta1)) * torch.sigmoid(gate)
            up_cap = self.situ_beta2 * torch.tanh(up / self.situ_beta2)
            h = situ * up_cap
        elif self.kind == "powlu":
            z = F.relu(self.w_gate(x).float()).clamp_max(8.0)
            poly = self.powlu_coef[0].float() * z
            for i in range(1, self.powlu_coef.numel()):
                poly = poly + self.powlu_coef[i].float() * z.pow(i + 1)
            h = (poly * up.float()).to(x.dtype)
        else:
            h = F.silu(self.w_gate(x)) * up
            if self.clamp > 0:
                h = h.clamp(-self.clamp, self.clamp)
        return self._finish_hidden(h, active_mask=active_mask)

    def forward(
        self, x: Tensor, token_ids: Tensor | None = None, *, step: int = 0, active_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        return self._forward_from_up(x, self.w_up(x), active_mask=active_mask)


class MoEFFN(nn.Module):
    """Fine-grained MoE reference; fixed-shape masked dispatch supports FakeTensor.

    Every expert is evaluated on the token batch, with only selected expert outputs
    contributing. This deliberately favors portable autograd/shape tracing over a
    device-specific packed sparse dispatch kernel.
    """

    def __init__(self, config: LMConfig, layer_idx: int, shared_experts_pool: nn.ModuleList | None = None) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("moe_top_k must be in [1, moe_num_experts]")
        if config.moe_balance not in (
            "aux_loss",
            "aux_free",
            "quantile",
            "dynamic_quantile",
            "hash",
            "mqb",
            "expert_choice",
            "zero_expert_top_p",
            "relu_routing",
        ):
            raise ValueError(f"Unknown MoE balancing mode: {config.moe_balance}")
        config.validate()
        dim = config.moe_latent_dim if config.ffn == "latent_moe" else config.d_model
        self.in_proj = nn.Linear(config.d_model, dim, bias=False) if dim != config.d_model else nn.Identity()
        self.out_proj = nn.Linear(dim, config.d_model, bias=False) if dim != config.d_model else nn.Identity()
        self.bottleneck_norm = (
            RMSNorm(dim, config.norm_eps) if getattr(config, "moe_bottleneck_norm", False) else nn.Identity()
        )
        self.num_zero_experts = (
            getattr(config, "moe_num_zero_experts", 1) if config.moe_balance == "zero_expert_top_p" else 0
        )
        self.router_gate_up_concat = bool(getattr(config, "moe_router_gate_up_concat", False))
        if self.router_gate_up_concat:
            summary_dim = max(8, min(config.d_model // 4, config.moe_expert_dim))
            self.router_summary_gate = nn.Linear(config.d_model, summary_dim, bias=False)
            self.router_summary_up = nn.Linear(config.d_model, summary_dim, bias=False)
            self.router_summary_gate.weight._tinyarch_role = "router"
            self.router_summary_up.weight._tinyarch_role = "router"
            router_in_dim = config.d_model + summary_dim
        else:
            self.router_summary_gate = None
            self.router_summary_up = None
            router_in_dim = config.d_model
        self.router_in_dim = router_in_dim
        self.multihead_latent_heads = int(getattr(config, "moe_multihead_latent_heads", 0))
        if self.multihead_latent_heads > 0 and dim % self.multihead_latent_heads != 0:
            raise ValueError(
                f"MoE latent dim ({dim}) must be divisible by moe_multihead_latent_heads ({self.multihead_latent_heads})"
            )
        self.sub_dim = dim // self.multihead_latent_heads if self.multihead_latent_heads > 0 else dim
        self.router_mode = config.moe_loop_router_mode
        repeats = (
            (config.circle_max_steps or config.loop_repeats) if config.loop_mode == "circle" else config.loop_repeats
        )
        self.router_steps = max(1, repeats) if config.loop_mode != "none" else 1
        self.aux_repeats = max(1, config.loop_repeats) if config.loop_mode != "none" else 1
        n_routes = self.num_experts + self.num_zero_experts
        if self.multihead_latent_heads > 0:
            h_sub = self.multihead_latent_heads
            self.router = None
            self.sub_routers = nn.Parameter(torch.empty(h_sub, n_routes, router_in_dim))
            nn.init.kaiming_uniform_(self.sub_routers, a=math.sqrt(5))
            self.sub_routers._tinyarch_role = "router"
            self.step_routers = nn.ModuleList()
            self.step_sub_routers = (
                nn.ParameterList(
                    nn.Parameter(torch.empty(h_sub, n_routes, router_in_dim)) for _ in range(self.router_steps - 1)
                )
                if self.router_mode == "per_step"
                else nn.ParameterList()
            )
            for sr in self.step_sub_routers:
                nn.init.kaiming_uniform_(sr, a=math.sqrt(5))
                sr._tinyarch_role = "router"
            self.step_offsets = (
                nn.Parameter(torch.zeros(self.router_steps, h_sub, n_routes))
                if self.router_mode == "step_conditioned"
                else None
            )
        else:
            self.router = nn.Linear(router_in_dim, n_routes, bias=False)
            self.router.weight._tinyarch_role = "router"
            self.register_parameter("sub_routers", None)
            self.step_sub_routers = nn.ParameterList()
            self.step_routers = (
                nn.ModuleList(nn.Linear(router_in_dim, n_routes, bias=False) for _ in range(self.router_steps - 1))
                if self.router_mode == "per_step"
                else nn.ModuleList()
            )
            for router in self.step_routers:
                router.weight._tinyarch_role = "router"
            self.step_offsets = (
                nn.Parameter(torch.zeros(self.router_steps, n_routes))
                if self.router_mode == "step_conditioned"
                else None
            )
        if isinstance(self.in_proj, nn.Linear):
            self.in_proj.weight._tinyarch_role_sub = "latent_down"
            self.out_proj.weight._tinyarch_role_sub = "latent_up"
        if self.step_offsets is not None:
            self.step_offsets._tinyarch_role = "router"
        self.post_norm = RMSNorm(config.d_model, config.norm_eps) if config.moe_post_norm else nn.Identity()
        if self.multihead_latent_heads > 0:
            sub_exp_dim = max(1, config.moe_expert_dim // self.multihead_latent_heads)
            sub_expert_config = config.with_updates(
                d_model=self.sub_dim, d_ff=sub_exp_dim, ffn=config.moe_expert_ffn, conv_on_mlp_out=False
            )
            expected_pool = self.multihead_latent_heads * self.num_experts
            self.experts = (
                shared_experts_pool
                if shared_experts_pool is not None
                else nn.ModuleList(DenseFFN(sub_expert_config) for _ in range(expected_pool))
            )
            if len(self.experts) != expected_pool:
                raise ValueError("Shared expert pool has incorrect size")
        else:
            sub_expert_config = config.with_updates(
                d_model=dim, d_ff=config.moe_expert_dim, ffn=config.moe_expert_ffn, conv_on_mlp_out=False
            )
            self.experts = (
                shared_experts_pool
                if shared_experts_pool is not None
                else nn.ModuleList(DenseFFN(sub_expert_config) for _ in range(self.num_experts))
            )
            if len(self.experts) != self.num_experts:
                raise ValueError("Shared expert pool has incorrect size")
        expert_config = config.with_updates(
            d_model=dim, d_ff=config.moe_expert_dim, ffn=config.moe_expert_ffn, conv_on_mlp_out=False
        )
        shared_canon_d = bool(
            getattr(config, "hydra_causal_capacity_moe", False) or getattr(config, "canon_abcd", False)
        )
        self.shared_experts = nn.ModuleList(
            DenseFFN(expert_config, canon_d=shared_canon_d) for _ in range(config.moe_num_shared)
        )
        self.mlp_out_conv = (
            ResidualShortConv1d(config.d_model, config.conv_kernel_size)
            if getattr(config, "conv_on_mlp_out", False)
            else None
        )
        self.shared_gate = (
            nn.Linear(config.d_model, 1, bias=False) if config.moe_shared_gate and config.moe_num_shared else None
        )
        if self.shared_gate is not None:
            self.shared_gate.weight._tinyarch_role = "router"
        if config.moe_balance == "relu_routing":
            self.register_buffer("sparsity_coef", torch.tensor(config.moe_aux_loss_coef, dtype=torch.float32))
            self.register_buffer("relu_active_sum", torch.zeros((), dtype=torch.float32))
            self.register_buffer("relu_calls", torch.zeros((), dtype=torch.float32))
        if config.moe_balance == "dynamic_quantile":
            p_q = min(max(1.0 - self.top_k / self.num_experts, 1e-4), 1.0 - 1e-4)
            z_q = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * p_q - 1.0, device="cpu")))
            sigma_init = 1.0 / math.sqrt(3.0)
            self._dyn_beta_init = sigma_init * z_q
            self.register_buffer("dyn_threshold", torch.tensor(self._dyn_beta_init, dtype=torch.float32))
            self.register_buffer("dyn_active_sum", torch.zeros((), dtype=torch.float32))
            self.register_buffer("dyn_calls", torch.zeros((), dtype=torch.float32))
        self.mqb_bins = int(getattr(config, "moe_mqb_histogram_bins", 0))
        if self.mqb_bins > 0:
            self.register_buffer(
                "mqb_hist_ema", torch.full((self.num_experts, self.mqb_bins), 1.0 / self.mqb_bins, dtype=torch.float32)
            )
        else:
            self.register_buffer("mqb_hist_ema", torch.empty(0, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer("load_counts", torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer("quantile_target", torch.zeros(self.num_experts, dtype=torch.float32))
        self.register_buffer("step_bias", torch.zeros(self.router_steps - 1, self.num_experts))
        self.register_buffer("step_load_counts", torch.zeros_like(self.step_bias))
        self.register_buffer("step_quantile_target", torch.zeros_like(self.step_bias))
        self.register_buffer("quantile_calls", torch.zeros(self.router_steps))
        self._previous_assignments = None
        token = torch.arange(config.vocab_size).unsqueeze(-1)
        slots = torch.arange(self.top_k).unsqueeze(0)
        self.register_buffer("tid2eid", (token + layer_idx + slots).remainder(self.num_experts))
        self.last_telemetry: dict[str, Tensor] = {}
        self._has_load = False

    def set_frequency_tid2eid(self, token_freqs: Tensor) -> None:
        """Update hash routing buffer deterministically from vocabulary token frequencies."""
        tid2eid = compute_frequency_tid2eid(token_freqs, self.num_experts, self.top_k, layer_idx=self.layer_idx)
        with torch.no_grad():
            self.tid2eid.copy_(tid2eid.to(device=self.tid2eid.device, dtype=self.tid2eid.dtype))

    def reset_parameters(self) -> None:
        if isinstance(self.in_proj, nn.Linear):
            self.in_proj.reset_parameters()
        if isinstance(self.out_proj, nn.Linear):
            self.out_proj.reset_parameters()
        if hasattr(self.bottleneck_norm, "reset_parameters"):
            self.bottleneck_norm.reset_parameters()
        if self.router_summary_gate is not None:
            self.router_summary_gate.reset_parameters()
        if self.router_summary_up is not None:
            self.router_summary_up.reset_parameters()
        if self.router is not None:
            self.router.reset_parameters()
        if self.sub_routers is not None:
            nn.init.kaiming_uniform_(self.sub_routers, a=math.sqrt(5))
        for sr in self.step_sub_routers:
            nn.init.kaiming_uniform_(sr, a=math.sqrt(5))
        for router in self.step_routers:
            router.reset_parameters()
        if self.step_offsets is not None:
            nn.init.zeros_(self.step_offsets)
        if hasattr(self.post_norm, "reset_parameters"):
            self.post_norm.reset_parameters()
        for expert in self.experts:
            expert.reset_parameters()
        for expert in self.shared_experts:
            expert.reset_parameters()
        if self.mlp_out_conv is not None:
            self.mlp_out_conv.reset_parameters()
        if self.shared_gate is not None:
            self.shared_gate.reset_parameters()
        with torch.no_grad():
            if hasattr(self, "sparsity_coef"):
                self.sparsity_coef.fill_(float(self.config.moe_aux_loss_coef))
                self.relu_active_sum.zero_()
                self.relu_calls.zero_()
            if hasattr(self, "dyn_threshold"):
                self.dyn_threshold.fill_(self._dyn_beta_init)
                self.dyn_active_sum.zero_()
                self.dyn_calls.zero_()
            if self.mqb_bins > 0:
                self.mqb_hist_ema.fill_(1.0 / self.mqb_bins)
            for buf in (
                self.bias,
                self.load_counts,
                self.quantile_target,
                self.step_bias,
                self.step_load_counts,
                self.step_quantile_target,
                self.quantile_calls,
            ):
                buf.zero_()
            dev = self.tid2eid.device
            token = torch.arange(self.config.vocab_size, device=dev).unsqueeze(-1)
            slots = torch.arange(self.top_k, device=dev).unsqueeze(0)
            self.tid2eid.copy_((token + self.layer_idx + slots).remainder(self.num_experts))
        self._previous_assignments = None
        self._has_load = False

    def forward(
        self, x: Tensor, token_ids: Tensor | None = None, *, step: int = 0, active_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        c = self.config
        flat = x.reshape(-1, x.shape[-1])
        slot = min(step, self.router_steps - 1)
        bias = self.bias if slot == 0 else self.step_bias[slot - 1]
        load_counts = self.load_counts if slot == 0 else self.step_load_counts[slot - 1]
        quantile_target = self.quantile_target if slot == 0 else self.step_quantile_target[slot - 1]
        active = (
            torch.ones(flat.shape[0], 1, device=x.device) if active_mask is None else active_mask.reshape(-1, 1).float()
        )
        denominator = active.sum().clamp_min(1)
        track_load = self.training and torch.is_grad_enabled() and not _is_backward_recompute()
        gate_norm_mode = getattr(c, "moe_gate_norm_mode", "none")
        renorm = bool(getattr(c, "moe_renorm", True)) or (gate_norm_mode == "post_topk")
        h_sub = self.multihead_latent_heads
        # Explicitly disable autocast: float() alone does not protect GEMM.
        with safe_autocast_disabled(x.device.type):
            if self.router_gate_up_concat:
                summary = F.silu(F.linear(flat.float(), self.router_summary_gate.weight.float())) * F.linear(
                    flat.float(), self.router_summary_up.weight.float()
                )
                router_in = torch.cat((flat.float(), summary), dim=-1)
            else:
                router_in = flat.float()
            if h_sub > 0:
                sub_router_w = (
                    self.step_sub_routers[slot - 1].float()
                    if self.router_mode == "per_step" and slot
                    else self.sub_routers.float()
                )
                logits = torch.einsum("tr,her->the", router_in, sub_router_w)
            else:
                router = self.step_routers[slot - 1] if self.router_mode == "per_step" and slot else self.router
                if router is None:
                    raise RuntimeError("MoE router is not initialized")
                logits = F.linear(router_in, router.weight.float())
            if self.step_offsets is not None:
                logits = logits + self.step_offsets[slot].float()
            if gate_norm_mode == "pre_softmax" and logits.shape[-1] > 1:
                logits = (logits - logits.mean(-1, keepdim=True)) * torch.rsqrt(
                    logits.var(-1, unbiased=False, keepdim=True) + 1e-6
                )
            if gate_norm_mode == "sigmoid_norm":
                scores = logits.sigmoid()
                scores = scores / scores.sum(-1, keepdim=True).clamp_min(1e-9)
            else:
                scores = (
                    F.relu(logits)
                    if c.moe_balance == "relu_routing"
                    else (logits.softmax(-1) if c.moe_balance == "aux_loss" else logits.sigmoid())
                )
            bias_padded = F.pad(bias.float(), (0, self.num_zero_experts))
            if h_sub > 0:
                bias_padded = bias_padded.unsqueeze(0)
            selection_scores = scores + bias_padded
            if c.moe_balance == "mqb":
                # Each sequence has its own history; neither future tokens nor
                # another batch member can alter a prefix routing decision.
                sequence = scores.reshape(*x.shape[:-1], *scores.shape[1:])
                if self.mqb_bins > 0:
                    bins = self.mqb_bins
                    q_target = 1.0 - self.top_k / self.num_experts
                    bin_idx = (sequence.detach().clamp(0.0, 1.0 - 1e-6) * bins).long()
                    hist = F.one_hot(bin_idx, num_classes=bins).float()
                    hist_causal = hist.cumsum(dim=1)
                    ema_h = self.mqb_hist_ema.float()
                    while ema_h.ndim < hist_causal.ndim:
                        ema_h = ema_h.unsqueeze(0)
                    hist_blend = hist_causal + ema_h

                    def _hist_quantile(h_tensor: Tensor) -> Tensor:
                        cdf = h_tensor.cumsum(dim=-1) / h_tensor.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                        below = (cdf < q_target).sum(dim=-1).clamp(0, bins - 1)
                        cdf_hi = cdf.gather(-1, below.unsqueeze(-1)).squeeze(-1)
                        prev_idx = (below - 1).clamp_min(0)
                        cdf_lo = torch.where(
                            below > 0,
                            cdf.gather(-1, prev_idx.unsqueeze(-1)).squeeze(-1),
                            torch.zeros_like(cdf_hi),
                        )
                        frac = ((q_target - cdf_lo) / (cdf_hi - cdf_lo).clamp_min(1e-9)).clamp(0.0, 1.0)
                        return (below.float() + frac) / bins

                    thresh_causal = _hist_quantile(hist_blend)
                    thresh_global = _hist_quantile(ema_h)
                    thresh = 0.75 * thresh_causal + 0.25 * thresh_global
                    selection_scores = scores - thresh.reshape_as(scores)
                    if track_load:
                        with torch.no_grad():
                            reduce_dims = tuple(range(hist.ndim - 2))
                            batch_hist = hist.mean(dim=reduce_dims)
                            self.mqb_hist_ema.lerp_(batch_hist.detach(), min(max(c.moe_bias_lr, 0.01), 0.5))
                else:
                    thresholds = []
                    for t in range(x.shape[-2]):
                        ordered = sequence[:, : t + 1].detach().sort(dim=1).values
                        rank = t * (1 - self.top_k / self.num_experts)
                        lo = int(rank)
                        thresholds.append(ordered[:, lo].lerp(ordered[:, min(lo + 1, t)], rank - lo))
                    selection_scores = scores - torch.stack(thresholds, 1).reshape_as(scores)
            if c.moe_n_groups > 1:
                # Group-limited routing; arXiv:2412.19437. Stable ties favor lower indices.
                grouped = selection_scores.reshape(*scores.shape[:-1], c.moe_n_groups, -1)
                group_scores = grouped.sort(dim=-1, descending=True, stable=True).values[..., :2].sum(-1)
                groups = group_scores.argsort(dim=-1, descending=True, stable=True)[..., : c.moe_topk_groups]
                allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter(-1, groups, True)
                allowed = allowed.unsqueeze(-1).expand_as(grouped).reshape_as(logits)
                selection_scores = selection_scores.masked_fill(~allowed, -torch.inf)
            if c.moe_balance == "hash":
                if token_ids is None:
                    raise ValueError("Hash routing requires token_ids")
                selected = (self.tid2eid[token_ids.reshape(-1)] + step).remainder(self.num_experts)
                if h_sub > 0:
                    selected = selected.unsqueeze(1).expand(-1, h_sub, -1)
            else:
                selected = (
                    selection_scores.argsort(dim=-1, descending=True, stable=True)[..., : self.top_k]
                    if c.moe_n_groups > 1
                    else selection_scores.topk(self.top_k, dim=-1).indices
                )
            selected_scores = scores.gather(-1, selected)
            weights = (
                selected_scores / selected_scores.sum(-1, keepdim=True).clamp_min(1e-9) if renorm else selected_scores
            )
            dispatch = torch.zeros_like(scores).scatter(-1, selected, weights)
            assignments = torch.zeros_like(scores).scatter(-1, selected, 1.0)
            if c.moe_balance == "relu_routing":
                dispatch = scores
                assignments = (scores > 0).float()
            elif c.moe_balance == "dynamic_quantile":
                assignments = (logits > self.dyn_threshold.float()).float()
                raw_dispatch = scores * assignments
                dispatch = raw_dispatch / raw_dispatch.sum(-1, keepdim=True).clamp_min(1e-9) if renorm else raw_dispatch
            elif c.moe_balance == "expert_choice":
                sequence = selection_scores.reshape(*x.shape[:-1], *selection_scores.shape[1:])
                length = x.shape[-2]
                if c.moe_expert_choice_causal:
                    chosen = []
                    for t in range(length):
                        capacity = max(1, math.ceil((t + 1) * self.top_k / self.num_experts))
                        # Current token wins ties; capacity is computed solely
                        # from the prefix length, never the eventual sequence.
                        rank = (sequence[:, : t + 1] > sequence[:, t : t + 1]).sum(1)
                        chosen.append(rank < capacity)
                    assignments = torch.stack(chosen, 1).reshape_as(scores).float()
                else:
                    capacity = min(length, max(1, math.ceil(length * self.top_k / self.num_experts)))
                    chosen = sequence.topk(capacity, dim=1).indices
                    assignments = torch.zeros_like(sequence).scatter(1, chosen, 1).reshape_as(scores)
                dispatch = scores * assignments
                dispatch = dispatch / dispatch.sum(-1, keepdim=True).clamp_min(1e-9)
            elif c.moe_balance == "zero_expert_top_p":
                probabilities = logits.softmax(-1)
                ordered, indices = probabilities.sort(-1, descending=True)
                keep = ordered.cumsum(-1) - ordered < c.moe_top_p
                assignments = torch.zeros_like(scores).scatter(-1, indices, keep.float())
                dispatch = probabilities * assignments
                dispatch = dispatch / dispatch.sum(-1, keepdim=True).clamp_min(1e-9)
            if getattr(c, "hydra_causal_capacity_moe", False) and c.moe_balance not in (
                "hash",
                "expert_choice",
                "zero_expert_top_p",
                "relu_routing",
                "dynamic_quantile",
            ):
                seq_sel = selection_scores.reshape(*x.shape[:-1], *selection_scores.shape[1:])
                tok_mask = assignments.reshape(*x.shape[:-1], *assignments.shape[1:]) > 0
                masked_sel = seq_sel.masked_fill(~tok_mask, -torch.inf)
                length = x.shape[-2]
                kept_steps = []
                for t_idx in range(length):
                    cap = max(1, math.ceil((t_idx + 1) * self.top_k / self.num_experts))
                    if t_idx == 0:
                        kept_steps.append(tok_mask[:, 0])
                    else:
                        cur = masked_sel[:, t_idx : t_idx + 1]
                        prev = masked_sel[:, :t_idx]
                        prev_mask = tok_mask[:, :t_idx]
                        higher_earlier = ((prev >= cur) & prev_mask).sum(dim=1)
                        kept_steps.append(tok_mask[:, t_idx] & (higher_earlier < cap))
                kept = torch.stack(kept_steps, dim=1).reshape_as(assignments)
                assignments = assignments * kept.float()
                selected_scores = scores * assignments
                dispatch = (
                    selected_scores / selected_scores.sum(-1, keepdim=True).clamp_min(1e-9)
                    if renorm
                    else selected_scores
                )
            active_b = active.unsqueeze(-1) if h_sub > 0 else active
            assignments = assignments * active_b
            dispatch = dispatch * active_b
            self.last_dispatch = dispatch.detach()
            counts = assignments[..., : self.num_experts].sum(dim=(0, 1) if h_sub > 0 else 0)
            head_scale = max(1, h_sub)
            mean_load = counts.mean().clamp_min(1e-9)
            active_fraction = counts.sum() / (denominator * head_scale * self.num_experts)
            ties = scores.sort(-1).values.diff(dim=-1) == 0
            self.last_telemetry = {
                "moe_max_vio": ((counts.max() - counts.mean()) / mean_load).detach(),
                "moe_load_cv": (counts.std(unbiased=False) / mean_load).detach(),
                "moe_dead_frac": (counts == 0).float().mean().detach(),
                "moe_tie_ratio": (
                    (ties.float() * active_b).sum() / (denominator * head_scale * ties.shape[-1])
                ).detach()
                if self.num_experts > 1
                else logits.new_zeros(()),
            }
            if c.moe_balance in ("relu_routing", "dynamic_quantile", "zero_expert_top_p", "expert_choice"):
                self.last_telemetry["moe_active_frac"] = active_fraction.detach()
            if c.moe_balance == "dynamic_quantile":
                self.last_telemetry["moe_dyn_threshold"] = self.dyn_threshold.detach().clone()
            if c.moe_balance in ("relu_routing", "zero_expert_top_p"):
                self.last_telemetry["moe_zero_token_frac"] = (
                    (assignments[..., : self.num_experts].sum(-1) == 0).float() * active.squeeze(-1)
                ).sum().detach() / (denominator * head_scale)
                self.last_telemetry["moe_zero_expert_frac"] = dispatch[..., self.num_experts :].sum().detach() / (
                    denominator * head_scale
                )
            if c.loop_mode != "none":
                probabilities = logits.softmax(-1)
                entropy = (
                    -(probabilities * probabilities.clamp_min(1e-20).log()).sum(-1, keepdim=True) * active_b
                ).sum() / (denominator * head_scale)
                self.last_telemetry["routing_entropy"] = entropy.detach()
                if step == 0 or not hasattr(self, "_step_entropies"):
                    self._step_entropies: dict[int, Tensor] = {}
                self._step_entropies[step] = entropy.detach()
                self.last_telemetry["routing_entropy_by_step"] = dict(self._step_entropies)
                chosen = assignments.detach() > 0
                previous = self._previous_assignments
                if step > 0 and previous is not None and previous.shape == chosen.shape:
                    intersection = (chosen & previous).sum(-1).float()
                    union = (chosen | previous).sum(-1).clamp_min(1)
                    self.last_telemetry["cross_loop_jaccard"] = ((intersection / union) * active.squeeze(-1)).sum() / (
                        denominator * head_scale
                    )
                else:
                    self.last_telemetry["cross_loop_jaccard"] = logits.new_zeros(())
                self._previous_assignments = chosen
            aux = logits.new_zeros(())
            if c.moe_balance == "relu_routing":
                # Adaptive L1 penalty on unnormalized ReLU gates; arXiv:2412.14711.
                aux = self.sparsity_coef.detach().clone() * (scores * active_b).sum() / (denominator * head_scale)
                if track_load:
                    with torch.no_grad():
                        has_active = (active.sum() > 0).float()
                        self.relu_active_sum.add_(active_fraction.detach() * has_active)
                        self.relu_calls.add_(has_active)
                        self._has_load = True
                self.last_telemetry["moe_sparsity_coef"] = self.sparsity_coef.detach().clone()
            if c.moe_balance == "dynamic_quantile" and track_load:
                with torch.no_grad():
                    has_active = (active.sum() > 0).float()
                    self.dyn_active_sum.add_(active_fraction.detach() * has_active)
                    self.dyn_calls.add_(has_active)
                    self._has_load = True
            if c.moe_balance == "aux_loss":
                load_fraction = assignments.sum(dim=(0, 1) if h_sub > 0 else 0) / (
                    denominator * head_scale * self.top_k
                )
                mean_scores = (scores * active_b).sum(dim=(0, 1) if h_sub > 0 else 0) / (denominator * head_scale)
                aux = c.moe_aux_loss_coef * self.num_experts * (mean_scores * load_fraction).sum()
                aux = aux + c.moe_z_loss_coef * (
                    logits.logsumexp(-1).square() * (active.squeeze(-1) if h_sub == 0 else active)
                ).sum() / (denominator * head_scale)
            if track_load and c.moe_balance in ("aux_free", "quantile"):
                with torch.no_grad():
                    load_counts.add_(counts.detach())
                    if c.moe_balance == "quantile":
                        # The negative per-expert upper-quantile threshold aligns
                        # all experts at zero; additive common offsets cancel.
                        # Inactive rows sort after all participating tokens.
                        scores_flat = scores.reshape(-1, scores.shape[-1]) if h_sub > 0 else scores
                        act_flat = active.expand(-1, h_sub).reshape(-1, 1) if h_sub > 0 else active
                        ordered = scores_flat.detach().masked_fill(act_flat == 0, torch.inf).sort(dim=0).values
                        rank = (act_flat.sum() - 1).clamp_min(0) * (1.0 - self.top_k / self.num_experts)
                        lower = rank.long().clamp(max=scores_flat.shape[0] - 1)
                        upper = (lower + 1).clamp(max=scores_flat.shape[0] - 1)
                        low = ordered.gather(0, lower.expand(1, ordered.shape[-1])).squeeze(0)
                        high = ordered.gather(0, upper.expand(1, ordered.shape[-1])).squeeze(0)
                        high = torch.where(torch.isfinite(high), high, low)
                        threshold = low.lerp(high, rank - lower)
                        threshold = torch.where(act_flat.sum() > 0, threshold, torch.zeros_like(threshold))
                        quantile_target.add_(-threshold + threshold.mean())
                        self.quantile_calls[slot].add_((active.sum() > 0).float())
                    self._has_load = True
        latent = self.in_proj(flat)
        can_batch = (
            self.num_experts > 1
            and not type(x).__name__.endswith("FakeTensor")
            and isinstance(self.experts[0], DenseFFN)
            and self.experts[0].kind in ("swiglu", "relu2", "situ_glu")
            and all(
                isinstance(e, DenseFFN)
                and not _has_module_hooks(e)
                and e.kind == self.experts[0].kind
                and e.clamp == self.experts[0].clamp
                and e.situ_beta1 == self.experts[0].situ_beta1
                and e.situ_beta2 == self.experts[0].situ_beta2
                and e.conv is None
                and e.canon_d is None
                and e.mlp_out_conv is None
                and _is_plain_linear(e.w_up)
                and _is_plain_linear(e.w_down)
                and (e.w_gate is None or _is_plain_linear(e.w_gate))
                for e in self.experts
            )
        )
        if h_sub > 0:
            n_exp = self.num_experts
            latent_h = latent.reshape(flat.shape[0], h_sub, self.sub_dim)
            if can_batch:
                expert0 = self.experts[0]
                kind0 = expert0.kind
                sub_exp_dim = expert0.w_up.out_features
                w_up = torch.stack([e.w_up.weight for e in self.experts], dim=0).reshape(
                    h_sub, n_exp, sub_exp_dim, self.sub_dim
                )
                up = torch.einsum("nhd,hefd->nhef", latent_h, w_up)
                if kind0 == "relu2":
                    h = F.relu(up).square()
                else:
                    w_gate = torch.stack([e.w_gate.weight for e in self.experts], dim=0).reshape(
                        h_sub, n_exp, sub_exp_dim, self.sub_dim
                    )
                    gate = torch.einsum("nhd,hefd->nhef", latent_h, w_gate)
                    if kind0 == "situ_glu":
                        b1, b2 = expert0.situ_beta1, expert0.situ_beta2
                        h = ((b1 * torch.tanh(gate / b1)) * torch.sigmoid(gate)) * (b2 * torch.tanh(up / b2))
                    else:
                        h = F.silu(gate) * up
                        if expert0.clamp > 0:
                            h = h.clamp(-expert0.clamp, expert0.clamp)
                if active_mask is not None:
                    h = h * active_mask.reshape(latent.shape[0], 1, 1, 1).to(h.dtype)
                w_down = torch.stack([e.w_down.weight for e in self.experts], dim=0).reshape(
                    h_sub, n_exp, self.sub_dim, sub_exp_dim
                )
                expert_out = torch.einsum("nhef,hedf->nhed", h, w_down)
                combined_h = torch.einsum("nhed,nhe->nhd", expert_out, dispatch[:, :, :n_exp].to(expert_out.dtype))
            else:
                combined_h = torch.zeros_like(latent_h)
                for h_idx in range(h_sub):
                    sub_in = latent_h[:, h_idx].reshape(*x.shape[:-1], self.sub_dim)
                    for e_idx in range(n_exp):
                        expert = self.experts[h_idx * n_exp + e_idx]
                        e_out, _ = expert(sub_in, active_mask=active_mask)
                        e_out = e_out.reshape(flat.shape[0], self.sub_dim)
                        combined_h[:, h_idx] = combined_h[:, h_idx] + e_out * dispatch[:, h_idx, e_idx : e_idx + 1].to(
                            e_out.dtype
                        )
            if self.num_zero_experts:
                combined_h = combined_h + latent_h * dispatch[:, :, n_exp:].sum(-1, keepdim=True).to(latent_h.dtype)
            combined = combined_h.reshape_as(latent)
        elif can_batch:
            n_exp = len(self.experts)
            expert0 = self.experts[0]
            kind0 = expert0.kind
            if kind0 == "relu2":
                w_up = torch.cat([e.w_up.weight for e in self.experts], dim=0)
                up = F.linear(latent, w_up).reshape(latent.shape[0], n_exp, -1)
                h = F.relu(up).square()
            else:
                w_ug = torch.cat(
                    [torch.cat((e.w_up.weight, e.w_gate.weight), dim=0) for e in self.experts],
                    dim=0,
                )
                up, gate = F.linear(latent, w_ug).reshape(latent.shape[0], n_exp, 2, -1).unbind(dim=2)
                if kind0 == "situ_glu":
                    b1, b2 = expert0.situ_beta1, expert0.situ_beta2
                    h = ((b1 * torch.tanh(gate / b1)) * torch.sigmoid(gate)) * (b2 * torch.tanh(up / b2))
                else:
                    h = F.silu(gate) * up
                    if expert0.clamp > 0:
                        h = h.clamp(-expert0.clamp, expert0.clamp)
            if active_mask is not None:
                h = h * active_mask.reshape(latent.shape[0], 1, 1).to(h.dtype)
            w_down = torch.stack([e.w_down.weight for e in self.experts], dim=0)
            expert_out = torch.bmm(h.transpose(0, 1), w_down.transpose(-1, -2))
            combined = torch.einsum("etd,te->td", expert_out, dispatch[:, :n_exp].to(expert_out.dtype))
            if self.num_zero_experts:
                combined = combined + latent * dispatch[:, self.num_experts :].sum(-1, keepdim=True).to(latent.dtype)
        else:
            combined = torch.zeros_like(latent)
            for index, expert in enumerate(self.experts):
                expert_out, _ = expert(latent.reshape(*x.shape[:-1], -1), active_mask=active_mask)
                expert_out = expert_out.reshape_as(latent)
                combined = combined + expert_out * dispatch[:, index : index + 1].to(expert_out.dtype)
            if self.num_zero_experts:
                combined = combined + latent * dispatch[:, self.num_experts :].sum(-1, keepdim=True).to(latent.dtype)
        combined = combined * c.moe_routed_scaling_factor
        for expert in self.shared_experts:
            shared, _ = expert(latent.reshape(*x.shape[:-1], -1), active_mask=active_mask)
            shared = shared.reshape_as(latent)
            if self.shared_gate is not None:
                shared = shared * self.shared_gate(flat).sigmoid().to(shared.dtype)
            combined = combined + shared
        out = self.post_norm(self.out_proj(self.bottleneck_norm(combined)).reshape_as(x))
        if self.mlp_out_conv is not None:
            out = self.mlp_out_conv(out, active_mask=active_mask)
        return out, aux / self.aux_repeats

    @torch.no_grad()
    def update_load_balance_bias(self) -> None:
        if not self._has_load:
            return
        dist_sync = (
            not self.bias.is_meta
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        if self.config.moe_balance == "relu_routing":
            if dist_sync:
                stats = torch.stack((self.relu_active_sum, self.relu_calls))
                torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
                active_sum, calls = stats[0], stats[1]
            else:
                active_sum, calls = self.relu_active_sum, self.relu_calls
            mean_active = active_sum / calls.clamp_min(1.0)
            direction = (mean_active - self.top_k / self.num_experts).sign()
            self.sparsity_coef.mul_(torch.exp(self.config.moe_bias_lr * direction * (calls > 0))).clamp_(1e-8, 1e3)
            self.relu_active_sum.zero_()
            self.relu_calls.zero_()
            self._has_load = False
            return
        if self.config.moe_balance == "dynamic_quantile":
            if dist_sync:
                stats = torch.stack((self.dyn_active_sum, self.dyn_calls))
                torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
                active_sum, calls = stats[0], stats[1]
            else:
                active_sum, calls = self.dyn_active_sum, self.dyn_calls
            mean_active = active_sum / calls.clamp_min(1.0)
            self.dyn_threshold.add_(
                self.config.moe_bias_lr * (mean_active - self.top_k / self.num_experts) * (calls > 0)
            )
            self.dyn_active_sum.zero_()
            self.dyn_calls.zero_()
            self._has_load = False
            return
        if dist_sync:
            torch.distributed.all_reduce(self.quantile_calls, op=torch.distributed.ReduceOp.SUM)
        for slot in range(self.router_steps):
            bias = self.bias if slot == 0 else self.step_bias[slot - 1]
            counts = self.load_counts if slot == 0 else self.step_load_counts[slot - 1]
            target = self.quantile_target if slot == 0 else self.step_quantile_target[slot - 1]
            if dist_sync:
                torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(target, op=torch.distributed.ReduceOp.SUM)
            if self.config.moe_balance == "aux_free":
                direction = (counts.float() - counts.float().mean()).sign()
                bias.sub_((self.config.moe_bias_lr * (direction - direction.mean())).to(bias.dtype))
            elif self.config.moe_balance == "quantile":
                rate = min(max(self.config.moe_bias_lr, 0.0), 1.0)
                updated = target / self.quantile_calls[slot].clamp_min(1)
                bias.lerp_(updated.to(bias.dtype), rate * (self.quantile_calls[slot] > 0))
            counts.zero_()
            target.zero_()
        self.quantile_calls.zero_()
        self._has_load = False


class LatentMoE(MoEFFN):
    """MoE with tagged down/up latent projections."""


def compute_frequency_tid2eid(
    token_freqs: Tensor,
    num_experts: int,
    top_k: int = 1,
    layer_idx: int = 0,
) -> Tensor:
    """Deterministic frequency-ordered snake assignment for balanced hash routing (kexue.fm/11750)."""
    if token_freqs.ndim != 1 or token_freqs.numel() < 1:
        raise ValueError("token_freqs must be a non-empty 1D tensor")
    if num_experts < 1 or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
    vocab_size = token_freqs.numel()
    order = torch.argsort(token_freqs.float(), descending=True, stable=True)
    ranks = torch.arange(vocab_size, device=token_freqs.device)
    q = ranks // num_experts
    m = ranks.remainder(num_experts)
    base_eid = torch.where((q % 2) == 0, m, num_experts - 1 - m)
    slots = torch.arange(top_k, device=token_freqs.device)
    assigned = (base_eid.unsqueeze(-1) + int(layer_idx) + slots.unsqueeze(0)).remainder(num_experts)
    tid2eid = torch.empty((vocab_size, top_k), dtype=torch.long, device=token_freqs.device)
    tid2eid.scatter_(0, order.unsqueeze(-1).expand(-1, top_k), assigned)
    return tid2eid


def build_ffn(config: LMConfig, layer_idx: int, shared_experts_pool: nn.ModuleList | None = None) -> nn.Module:
    if (
        config.ffn in ("swiglu", "relu2", "conv_swiglu", "situ_glu", "powlu")
        or layer_idx < config.moe_dense_prefix_layers
    ):
        return DenseFFN(config, canon_d=bool(getattr(config, "canon_abcd", False)))
    cls = LatentMoE if config.ffn == "latent_moe" else MoEFFN
    return cls(config, layer_idx, shared_experts_pool)
