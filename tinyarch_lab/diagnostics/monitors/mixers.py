"""Specialist monitor for linear/SSM mixers, attention logits/entropy, and norm gammas."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.models.lm import RankGatedNorm
from tinyarch_lab.models.mixers.attention import (
    MLAMixer,
    StandardAttentionMixer,
    TPAMixer,
    _expand_heads,
    effective_swa_window,
)
from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer
from tinyarch_lab.models.norms import (
    AVNorm,
    Derf,
    DyISRU,
    DyT,
    GatedNorm,
    GroupRMSNorm,
    RMSNorm,
    SeedNorm,
    SiameseNorm,
    ZeroCenteredRMSNorm,
)
from tinyarch_lab.optim.internal_medicine import _estimate_a_log_horizon

from .base import (
    SpecialistMonitor,
    compute_tensor_effective_rank,
    is_observable,
    safe_scalar,
    to_strict_json,
)


def _norm_gamma_absmax(model: nn.Module, included: set[nn.Module] | None = None) -> float | None:
    """Read-only max absolute normalization scale across all norm layers."""
    best: float | None = None

    def _update(t: Any) -> None:
        nonlocal best
        if not is_observable(t):
            return
        val = float(t.detach().float().abs().max().item())
        if math.isfinite(val):
            best = val if best is None else max(best, val)

    for module in model.modules():
        if included is not None and module not in included:
            continue
        if isinstance(module, ZeroCenteredRMSNorm):
            _update(1.0 + module.weight.detach().float())
        elif isinstance(module, SeedNorm):
            _update(module.alpha.detach().float() * module.weight.detach().float())
        elif isinstance(module, AVNorm):
            _update(module.log_scale.detach().float().exp())
        elif isinstance(module, Derf):
            _update(module.gamma)
        elif isinstance(module, GatedNorm):
            _update(module.norm.weight)
        elif isinstance(
            module,
            (RMSNorm, DyT, DyISRU, SiameseNorm, GroupRMSNorm, RankGatedNorm, nn.LayerNorm),
        ):
            _update(getattr(module, "weight", None))
    return best


class LinearAndAttentionMonitor(SpecialistMonitor):
    """Monitors linear recurrence stability, dt_bias horizons, attention logits, and norm gammas."""

    name = "mixers"

    def __init__(self) -> None:
        self._model: nn.Module | None = None
        self._included: set[nn.Module] | None = None

        self._eff_beta_k_sq_max: float | None = None
        self._beta_max: float | None = None
        self._beta_near_limit_fracs: list[float] = []
        self._preclamp_min_log_decay: float | None = None
        self._kda_overflow_risk: bool | None = None
        self._decay_near_one_fracs: list[float] = []
        self._decay_near_zero_fracs: list[float] = []
        self._dt_bias_horizons: list[float] = []
        self._state_eff_ranks: list[float] = []

        self._attn_logit_means: list[float] = []
        self._attn_logit_centered_max: float | None = None
        self._attn_norm_entropies: list[float] = []

    def reset(self) -> None:
        self._eff_beta_k_sq_max = None
        self._beta_max = None
        self._beta_near_limit_fracs.clear()
        self._preclamp_min_log_decay = None
        self._kda_overflow_risk = None
        self._decay_near_one_fracs.clear()
        self._decay_near_zero_fracs.clear()
        self._dt_bias_horizons.clear()
        self._state_eff_ranks.clear()
        self._attn_logit_means.clear()
        self._attn_logit_centered_max = None
        self._attn_norm_entropies.clear()

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        self._model = model
        self._included = included
        for module in model.modules():
            if included is not None and module not in included:
                continue
            if batched_experts is not None and module in batched_experts:
                continue
            if isinstance(module, LinearAttentionMixer):
                register_hook(module, self._on_linear)
                if module.beta_proj is not None and module.mixer_type != "ttt_linear":
                    register_hook(module.beta_proj, self._make_beta_hook(module))
                if module.decay_proj is not None:
                    register_hook(module.decay_proj, self._make_decay_hook(module))
            elif isinstance(
                module,
                (StandardAttentionMixer, SparseAttentionMixer, MLAMixer, TPAMixer),
            ):
                register_hook(module, self._on_attention)

    def _make_beta_hook(self, mixer: LinearAttentionMixer) -> Callable[..., None]:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            if not is_observable(output):
                return
            kind = mixer.mixer_type
            if kind == "efla":
                eta = F.softplus(output.detach().float()).transpose(1, 2).unsqueeze(-1)
                k_sq = 1.0
                if args and is_observable(args[0]) and mixer.k_proj is not None:
                    x_in = args[0].detach()
                    b, t, _ = x_in.shape
                    k = (
                        mixer._project(mixer.k_proj, x_in)
                        .float()
                        .reshape(b, t, mixer.n_heads, mixer.head_dim)
                        .transpose(1, 2)
                    )
                    k_sq = k.square().sum(dim=-1, keepdim=True)
                eff = -torch.expm1(-eta * k_sq)
                eff_max = float(eff.max().item())
                self._eff_beta_k_sq_max = (
                    eff_max if self._eff_beta_k_sq_max is None else max(self._eff_beta_k_sq_max, eff_max)
                )
                self._beta_near_limit_fracs.append(0.0)
                return

            scale = float(mixer.config.beta_max)
            if kind in {"gdn2", "gated_oja"}:
                scale = 1.0
            elif kind == "momentum_deltanet":
                scale = min(scale, 1.5)
            beta = output.detach().float().sigmoid() * scale
            b_max = float(beta.max().item())
            self._beta_max = b_max if self._beta_max is None else max(self._beta_max, b_max)
            self._beta_near_limit_fracs.append(float((beta >= 1.95).float().mean().item()))

            k_sq_val: Tensor | float = 1.0
            if (
                kind in {"elu_linear", "elu_norm", "elu_qknorm", "gsa"}
                and args
                and is_observable(args[0])
                and mixer.k_proj is not None
            ):
                x_in = args[0].detach()
                b, t, _ = x_in.shape
                k = (
                    mixer._project(mixer.k_proj, x_in)
                    .float()
                    .reshape(b, t, mixer.n_heads, mixer.head_dim)
                    .transpose(1, 2)
                )
                if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
                    if kind == "elu_qknorm":
                        k = mixer._rms(k) * mixer.log_temperature.detach().float().exp()
                    k = F.elu(k) + 1.0
                elif kind == "gsa" and mixer.config.qk_norm:
                    k = mixer._rms(k)
                k_sq_val = k.square().sum(dim=-1).transpose(1, 2)  # [B, T, H]
            eff_tensor = beta * k_sq_val
            eff_max = float(eff_tensor.max().item())
            self._eff_beta_k_sq_max = (
                eff_max if self._eff_beta_k_sq_max is None else max(self._eff_beta_k_sq_max, eff_max)
            )

        return _hook

    def _make_decay_hook(self, mixer: LinearAttentionMixer) -> Callable[..., None]:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            if not is_observable(output):
                return
            kind = mixer.mixer_type
            if kind in {"lightnet", "mamba1"} or (kind == "stable_gdn2" and mixer.config.stable_gdn2_mode == "d_clamp"):
                return
            raw = output.detach().float().unflatten(-1, (mixer.n_heads, mixer.decay_channels))
            log_decay = -F.softplus(raw)
            if mixer.A_log is not None:
                log_decay = log_decay * mixer.A_log.detach().float().exp()
            pre_min = float(log_decay.min().item())
            if math.isfinite(pre_min):
                self._preclamp_min_log_decay = (
                    pre_min if self._preclamp_min_log_decay is None else min(self._preclamp_min_log_decay, pre_min)
                )
                risk = bool(pre_min * int(mixer.config.chunk_size) < -80.0)
                if self._kda_overflow_risk is None:
                    self._kda_overflow_risk = risk
                else:
                    self._kda_overflow_risk = bool(self._kda_overflow_risk or risk)
            if mixer.A_log is not None:
                a_min = float(mixer.A_log.detach().float().min().item())
                bias = getattr(mod, "bias", None)
                if is_observable(bias):
                    dt_b = float(bias.detach().float().min().item())
                    self._dt_bias_horizons.append(_estimate_a_log_horizon(a_min, dt_bias=dt_b))
                else:
                    self._dt_bias_horizons.append(_estimate_a_log_horizon(a_min))
            if kind in {"kda", "precond_kda"}:
                log_decay = log_decay.clamp_min(mixer.config.kda_log_decay_floor)
            decay = log_decay.exp()
            if kind == "hgrn":
                floor = 1 - math.exp(-mixer.layer_idx / max(1, mixer.config.n_layers))
                decay = floor + (1 - floor) * raw.sigmoid()
            elif kind == "hgrn2":
                floor = mixer.layer_idx / max(1, mixer.config.n_layers) * mixer.lower_bound.detach().float().sigmoid()
                decay = floor + (1 - floor) * decay
            self._decay_near_one_fracs.append(float((decay > 0.999).float().mean().item()))
            self._decay_near_zero_fracs.append(float((decay < 1e-4).float().mean().item()))

        return _hook

    def _on_linear(
        self,
        mixer: LinearAttentionMixer,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not isinstance(output, tuple) or len(output) < 3 or not isinstance(output[2], dict):
            return
        state = output[2].get("final_state")
        if is_observable(state) and state.ndim >= 2:
            if state.ndim == 4:
                flat = state.detach().reshape(-1, state.shape[-2], state.shape[-1])
                ranks = []
                for idx in range(min(8, flat.shape[0])):
                    r = compute_tensor_effective_rank(flat[idx])
                    if r is not None:
                        ranks.append(r)
                if ranks:
                    self._state_eff_ranks.append(sum(ranks) / len(ranks))
            else:
                r = compute_tensor_effective_rank(state)
                if r is not None:
                    self._state_eff_ranks.append(r)

    def _on_attention(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not isinstance(output, tuple) or len(output) < 3 or not isinstance(output[2], dict):
            return
        extras = output[2]
        telemetry = {**getattr(module, "last_telemetry", {}), **extras.get("telemetry", {})}
        x = args[0] if args else kwargs.get("x")
        seq_len = int(x.shape[1]) if is_observable(x) and x.ndim >= 2 else 1

        ent_val = safe_scalar(telemetry.get("attn_entropy"))
        if ent_val is not None and seq_len >= 2:
            self._attn_norm_entropies.append(ent_val / math.log(seq_len))

        if (
            isinstance(module, StandardAttentionMixer)
            and is_observable(x)
            and x.ndim == 3
            and x.shape[1] <= 256
            and module.mixer_type != "lfm2_conv"
            and not module.is_shared_kv_consumer
            and not module.uses_kv_mirror
            and getattr(module, "k_proj", None) is not None
            and kwargs.get("shared_kv") is None
        ):
            try:
                q, k, _ = module._project(x.detach(), None)
                k_exp = _expand_heads(k, module.n_heads)
                score_q = (
                    q.reshape(q.shape[0], module.n_heads, 2, q.shape[2], q.shape[3])[:, :, 0]
                    if module.query_heads != module.n_heads
                    else q
                )
                scores = score_q.float() @ k_exp.float().transpose(-1, -2) / math.sqrt(module.head_dim)
                t, s = scores.shape[-2], scores.shape[-1]
                row = torch.arange(t, device=scores.device) + s - t
                col = torch.arange(s, device=scores.device)
                mask = col[None, :] <= row[:, None]
                if module.mixer_type == "swa":
                    w = effective_swa_window(module.config, s)
                    mask = mask & (col[None, :] > row[:, None] - w)
                elif module.mixer_type == "chunk_attn":
                    w = max(1, min(int(module.config.window_size), s))
                    mask = mask & ((col[None, :] // w) == (row[:, None] // w))
                valid_scores = scores.masked_select(mask.expand_as(scores))
                if valid_scores.numel() > 0:
                    self._attn_logit_means.append(float(valid_scores.mean().item()))
                counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)
                row_means = scores.masked_fill(~mask, 0.0).sum(dim=-1, keepdim=True) / counts
                centered = (scores - row_means).masked_fill(~mask, -torch.inf)
                cmax = float(centered.max().item())
                if math.isfinite(cmax):
                    self._attn_logit_centered_max = (
                        cmax if self._attn_logit_centered_max is None else max(self._attn_logit_centered_max, cmax)
                    )
                if ent_val is None and seq_len >= 2:
                    probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
                    ent = -(probs * probs.clamp_min(1e-30).log()).sum(-1).mean()
                    self._attn_norm_entropies.append(float(ent.item()) / math.log(seq_len))
            except (ValueError, RuntimeError, NotImplementedError):
                pass
        elif (
            isinstance(module, MLAMixer)
            and is_observable(x)
            and x.ndim == 3
            and x.shape[1] <= 256
            and kwargs.get("shared_kv") is None
        ):
            try:
                from tinyarch_lab.models.mixers.attention import _apply_position, _heads

                xd = x.detach()
                b, t, _ = xd.shape
                cq = module.q_latent_norm(module.q_down(xd))
                ckv = module.kv_latent_norm(module.kv_down(xd))
                q = _heads(module.q_up(cq), module.n_heads)
                qr = kr = None
                if module.rope_dim > 0 and module.k_rope is not None:
                    q, qr = q.split((module.head_dim, module.rope_dim), -1)
                    kr = module.k_rope(xd).unsqueeze(1)
                    qr, kr = _apply_position(module.rotary, qr, kr, False)
                q = module.q_norm(q)
                k = module.k_norm(_heads(module.k_up(ckv), module.n_heads))
                scores = q.float() @ k.float().transpose(-1, -2)
                if qr is not None and kr is not None:
                    scores = scores + qr.float() @ kr.float().transpose(-1, -2)
                scores = scores / math.sqrt(module.head_dim + module.rope_dim)
                mask = torch.arange(t, device=scores.device)[None, :] <= torch.arange(t, device=scores.device)[:, None]
                valid_scores = scores.masked_select(mask.expand_as(scores))
                if valid_scores.numel() > 0:
                    self._attn_logit_means.append(float(valid_scores.mean().item()))
                counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)
                row_means = scores.masked_fill(~mask, 0.0).sum(dim=-1, keepdim=True) / counts
                centered = (scores - row_means).masked_fill(~mask, -torch.inf)
                cmax = float(centered.max().item())
                if math.isfinite(cmax):
                    self._attn_logit_centered_max = (
                        cmax if self._attn_logit_centered_max is None else max(self._attn_logit_centered_max, cmax)
                    )
            except (ValueError, RuntimeError, NotImplementedError):
                pass
        elif "max_attn_logit" in telemetry:
            max_l = safe_scalar(telemetry.get("max_attn_logit"))
            if max_l is not None and not self._attn_logit_means:
                # Fallback observation if score matrix was not re-evaluated.
                self._attn_logit_centered_max = (
                    max_l if self._attn_logit_centered_max is None else max(self._attn_logit_centered_max, max_l)
                )

    def summarize(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        if self._eff_beta_k_sq_max is not None:
            summary["effective_beta_k_sq_max"] = self._eff_beta_k_sq_max
        if self._beta_max is not None:
            summary["linear_beta_max"] = self._beta_max
        if self._beta_near_limit_fracs:
            summary["beta_near_limit_frac"] = sum(self._beta_near_limit_fracs) / len(self._beta_near_limit_fracs)
        if self._preclamp_min_log_decay is not None:
            summary["kda_preclamp_min_log_decay"] = self._preclamp_min_log_decay
        if self._kda_overflow_risk is not None:
            summary["kda_safe_gate_overflow_risk"] = bool(self._kda_overflow_risk)
        if self._decay_near_one_fracs:
            summary["linear_decay_near_one_frac"] = sum(self._decay_near_one_fracs) / len(self._decay_near_one_fracs)
        if self._decay_near_zero_fracs:
            summary["linear_decay_near_zero_frac"] = sum(self._decay_near_zero_fracs) / len(self._decay_near_zero_fracs)
        if self._dt_bias_horizons:
            summary["dt_bias_horizon_max"] = max(self._dt_bias_horizons)
        if self._state_eff_ranks:
            summary["linear_state_effective_rank"] = sum(self._state_eff_ranks) / len(self._state_eff_ranks)
        if self._attn_logit_means:
            summary["attn_logit_mean"] = sum(self._attn_logit_means) / len(self._attn_logit_means)
        if self._attn_logit_centered_max is not None:
            summary["attn_logit_centered_max"] = self._attn_logit_centered_max
        if self._attn_norm_entropies:
            summary["attn_norm_entropy"] = sum(self._attn_norm_entropies) / len(self._attn_norm_entropies)
        if self._model is not None:
            gamma_max = _norm_gamma_absmax(self._model, self._included)
            if gamma_max is not None:
                summary["norm_gamma_absmax"] = gamma_max
        return cast(dict[str, Any], to_strict_json(summary))
