"""Specialist monitor and probes for looped / recurrent-depth language models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.diagnostics.lenses import (
    _is_parcae,
    _is_terminal_share,
    capture_layer_states,
    probe_coda_lens,
    project_hidden_to_logits,
)
from tinyarch_lab.models.lm import ModularBlock
from tinyarch_lab.models.macro.looped import PRC_LOOP_MODES
from tinyarch_lab.models.mixers.attention import (
    HySparse2Mixer,
    MLAMixer,
    StandardAttentionMixer,
    TPAMixer,
)
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer

from .base import (
    SpecialistMonitor,
    compute_tensor_effective_rank,
    is_observable,
    tensor_rms,
    to_strict_json,
)


def _flatten_kv(kv: Any) -> Tensor | None:
    """Flatten arbitrary attention KV cache structures into a single FP32 vector/tensor."""
    if isinstance(kv, Tensor) and is_observable(kv):
        return kv.detach().float().reshape(-1)
    if isinstance(kv, dict):
        parts = [_flatten_kv(kv[k]) for k in sorted(kv) if k != "telemetry"]
        valid = [p for p in parts if p is not None]
        return torch.cat(valid) if valid else None
    if isinstance(kv, (tuple, list)):
        parts = [_flatten_kv(item) for item in kv]
        valid = [p for p in parts if p is not None]
        return torch.cat(valid) if valid else None
    return None


def _stage_bounds(config: Any) -> tuple[bool, int, int]:
    """Return (has_prc_stages, core_start, core_end)."""
    mode = getattr(config, "loop_mode", "none")
    n_layers = int(getattr(config, "n_layers", 0))
    if mode in PRC_LOOP_MODES:
        pre = int(getattr(config, "loop_prelude_layers", 0))
        end = n_layers - int(getattr(config, "loop_coda_layers", 0))
        return True, pre, end
    if mode == "yoco_u":
        return True, 0, n_layers // 2
    return False, 0, n_layers


class LoopMonitor(SpecialistMonitor):
    """Monitors looped pass convergence, stage ranks, lazy sinks, sink RMS, and KV drift."""

    name = "loop"

    def __init__(self) -> None:
        self._model_config: Any = None
        self._has_prc: bool = False
        self._core_start: int = 0
        self._core_end: int = 0
        self._loop_mode: str = "none"

        self._stage_rms: dict[str, list[float]] = defaultdict(list)
        self._stage_ranks: dict[str, list[float]] = defaultdict(list)
        self._delta_rel_by_pass: dict[int, list[float]] = defaultdict(list)
        self._lazy_token_fracs: list[float] = []
        self._contraction_ratios: list[float] = []
        self._sink_rms_by_pass: dict[int, list[float]] = defaultdict(list)
        self._kv_drifts: list[float] = []

        # Per-forward transient state.
        self._seen_block_calls: dict[tuple[int, int], int] = {}
        self._pass_outputs: dict[int, Tensor] = {}
        self._pass_inputs: dict[int, Tensor] = {}
        self._prev_kv_by_mixer: dict[int, tuple[int, Tensor]] = {}

    def reset(self) -> None:
        self._stage_rms.clear()
        self._stage_ranks.clear()
        self._delta_rel_by_pass.clear()
        self._lazy_token_fracs.clear()
        self._contraction_ratios.clear()
        self._sink_rms_by_pass.clear()
        self._kv_drifts.clear()
        self._seen_block_calls.clear()
        self._pass_outputs.clear()
        self._pass_inputs.clear()
        self._prev_kv_by_mixer.clear()

    def _flush_current_forward(self) -> None:
        if len(self._pass_outputs) >= 2:
            passes = sorted(self._pass_outputs)
            pass_deltas: list[float] = []
            for idx in range(1, len(passes)):
                p_prev, p_curr = passes[idx - 1], passes[idx]
                h_prev = self._pass_outputs[p_prev]
                h_curr = self._pass_outputs[p_curr]
                if h_prev.shape == h_curr.shape:
                    diff = h_curr - h_prev
                    rel = tensor_rms(diff) / (tensor_rms(h_prev) + 1e-12)
                    self._delta_rel_by_pass[p_curr].append(rel)
                    pass_deltas.append(rel)
                    tok_diff = diff.norm(dim=-1)
                    tok_base = h_prev.norm(dim=-1) + 1e-12
                    lazy = float(((tok_diff / tok_base) < 1e-3).float().mean().item())
                    self._lazy_token_fracs.append(lazy)
            for idx in range(1, len(pass_deltas)):
                self._contraction_ratios.append(pass_deltas[idx] / (pass_deltas[idx - 1] + 1e-12))
            if len(pass_deltas) == 1 and passes[0] in self._pass_inputs:
                h_in = self._pass_inputs[passes[0]]
                h0 = self._pass_outputs[passes[0]]
                if h_in.shape == h0.shape:
                    d0 = tensor_rms(h0 - h_in) / (tensor_rms(h_in) + 1e-12)
                    self._contraction_ratios.append(pass_deltas[0] / (d0 + 1e-12))
        self._seen_block_calls.clear()
        self._pass_outputs.clear()
        self._pass_inputs.clear()
        self._prev_kv_by_mixer.clear()

    def begin_forward(self) -> None:
        self._flush_current_forward()

    def attach(
        self,
        model: nn.Module,
        register_hook: Callable[[nn.Module, Callable[..., Any]], Any],
        *,
        included: set[nn.Module] | None = None,
        batched_experts: set[nn.Module] | None = None,
    ) -> None:
        cfg = getattr(model, "config", None)
        self._model_config = cfg
        self._loop_mode = getattr(cfg, "loop_mode", "none") if cfg is not None else "none"
        self._has_prc, self._core_start, self._core_end = _stage_bounds(cfg) if cfg is not None else (False, 0, 0)
        for module in model.modules():
            if included is not None and module not in included:
                continue
            if batched_experts is not None and module in batched_experts:
                continue
            if isinstance(module, ModularBlock):
                register_hook(module, self._on_block)
            elif isinstance(
                module,
                (StandardAttentionMixer, SparseAttentionMixer, MLAMixer, TPAMixer, HySparse2Mixer),
            ):
                register_hook(module, self._on_attention)

    def _on_block(
        self,
        module: ModularBlock,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        x_in = args[0] if args else kwargs.get("x")
        x_out = output[0] if isinstance(output, tuple) else output
        if not is_observable(x_out):
            return
        step = int(kwargs.get("step", 0))
        layer_idx = int(getattr(module, "layer_idx", 0))
        key = (layer_idx, step)
        count = self._seen_block_calls.get(key, 0)
        self._seen_block_calls[key] = count + 1
        if count > 0:
            return

        flat_out = x_out.detach().float()
        if flat_out.ndim == 4:
            combine = getattr(self._model_config, "residual_combine", "mean")
            flat_out = flat_out.sum(dim=-2) if combine == "sum" else flat_out.mean(dim=-2)

        if self._loop_mode == "none":
            stage_label = "stack"
        elif self._has_prc and layer_idx < self._core_start:
            stage_label = "prelude"
        elif self._has_prc and layer_idx >= self._core_end:
            stage_label = "coda"
        else:
            stage_label = f"core_pass_{step}"

        rms_val = tensor_rms(flat_out)
        self._stage_rms[stage_label].append(rms_val)
        rank_val = compute_tensor_effective_rank(flat_out)
        if rank_val is not None:
            self._stage_ranks[stage_label].append(rank_val)

        if stage_label.startswith("core_pass_"):
            self._stage_rms["core"].append(rms_val)
            if rank_val is not None:
                self._stage_ranks["core"].append(rank_val)
            if is_observable(x_in) and step not in self._pass_inputs:
                flat_in = x_in.detach().float()
                if flat_in.ndim == 4:
                    combine = getattr(self._model_config, "residual_combine", "mean")
                    flat_in = flat_in.sum(dim=-2) if combine == "sum" else flat_in.mean(dim=-2)
                self._pass_inputs[step] = flat_in
            self._pass_outputs[step] = flat_out
            if flat_out.ndim >= 2 and flat_out.shape[-2] >= 1:
                sink_slice = flat_out[:, 0, :] if flat_out.ndim == 3 else flat_out[0, :]
                self._sink_rms_by_pass[step].append(tensor_rms(sink_slice))

    def _on_attention(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if self._loop_mode == "none" or not isinstance(output, tuple) or len(output) < 3:
            return
        extras = output[2]
        if not isinstance(extras, dict):
            return
        kv_payload = extras.get("full_kv") if "full_kv" in extras else extras.get("kv")
        kv_vec = _flatten_kv(kv_payload)
        if kv_vec is None:
            return
        mid = id(module)
        if mid in self._prev_kv_by_mixer:
            prev_step, prev_vec = self._prev_kv_by_mixer[mid]
            if prev_vec.shape == kv_vec.shape:
                drift = float((kv_vec - prev_vec).norm().item()) / (float(prev_vec.norm().item()) + 1e-12)
                self._kv_drifts.append(drift)
            self._prev_kv_by_mixer[mid] = (prev_step + 1, kv_vec)
        else:
            self._prev_kv_by_mixer[mid] = (0, kv_vec)

    def summarize(self) -> dict[str, Any]:
        self._flush_current_forward()
        summary: dict[str, Any] = {}
        if self._stage_rms:
            summary["stage_hidden_rms"] = {k: sum(v) / len(v) for k, v in sorted(self._stage_rms.items())}
        if self._stage_ranks:
            summary["stage_effective_rank"] = {k: sum(v) / len(v) for k, v in sorted(self._stage_ranks.items())}
        if self._delta_rel_by_pass:
            summary["stage_delta_rel_by_pass"] = {
                str(k): sum(v) / len(v) for k, v in sorted(self._delta_rel_by_pass.items())
            }
        if self._lazy_token_fracs:
            summary["loop_lazy_token_frac"] = sum(self._lazy_token_fracs) / len(self._lazy_token_fracs)
        if self._contraction_ratios:
            summary["loop_contraction_ratio"] = sum(self._contraction_ratios) / len(self._contraction_ratios)
        if self._sink_rms_by_pass:
            by_pass = {str(k): sum(v) / len(v) for k, v in sorted(self._sink_rms_by_pass.items())}
            summary["attn_sink_rms_by_pass"] = by_pass
            vals = [by_pass[str(k)] for k in sorted(self._sink_rms_by_pass)]
            summary["attn_sink_escalation_ratio"] = max(vals) / max(vals[0], 1e-12)
        if self._kv_drifts:
            summary["loop_kv_fixed_point_drift"] = sum(self._kv_drifts) / len(self._kv_drifts)
        return cast(dict[str, Any], to_strict_json(summary))


@torch.no_grad()
def compute_halting_calibration(
    exits: list[Tensor],
    halts: list[Tensor],
    targets: Tensor,
    model: nn.Module,
    *,
    input_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Measure ponder depth, exit entropy, halting-to-CE-gain correlation, and oracle gap."""
    if not exits or not halts or len(exits) != len(halts):
        raise ValueError("exits and halts must be non-empty lists of equal length")
    was_training = model.training
    model.eval()
    try:
        exit_mode = getattr(getattr(model, "config", None), "ouro_exit_mode", "softmax")
        loop_ctrl = getattr(model, "loop", None)
        if loop_ctrl is not None:
            weights = loop_ctrl.exit_distribution(halts) if exit_mode == "survival" else loop_ctrl.exit_weights(halts)
        else:
            weights = torch.stack(halts, dim=-1).float().softmax(dim=-1)
        weights = weights.float()  # [B, T, R]
        r = weights.shape[-1]
        depths = torch.arange(1, r + 1, device=weights.device, dtype=torch.float32)
        expected_depth_tok = (weights * depths).sum(dim=-1)
        entropy_tok = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)

        per_exit_ce: list[Tensor] = []
        for h in exits:
            logits = project_hidden_to_logits(model, h, input_ids).float()
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1).clamp_min(0),
                reduction="none",
            ).reshape_as(targets)
            per_exit_ce.append(ce)
        ce_stack = torch.stack(per_exit_ce, dim=-1)  # [B, T, R]

        valid = targets.ne(-100)
        if not bool(valid.any()):
            return to_strict_json(
                {
                    "expected_ponder_depth": None,
                    "ponder_entropy": None,
                    "halting_ce_gain_corr": None,
                    "oracle_exit_ce_gap": None,
                }
            )

        w_valid = weights[valid]
        ce_valid = ce_stack[valid]
        depth_valid = expected_depth_tok[valid]
        ent_valid = entropy_tok[valid]

        actual_ce_tok = (w_valid * ce_valid).sum(dim=-1)
        oracle_ce_tok = ce_valid.min(dim=-1).values
        ce_gain_tok = ce_valid[:, 0] - ce_valid[:, -1]

        corr = 0.0
        if depth_valid.numel() >= 2:
            dx = depth_valid - depth_valid.mean()
            dy = ce_gain_tok - ce_gain_tok.mean()
            denom = dx.norm() * dy.norm()
            if float(denom.item()) > 1e-12:
                corr = float(((dx * dy).sum() / denom).clamp(-1.0, 1.0).item())

        return to_strict_json(
            {
                "expected_ponder_depth": float(depth_valid.mean().item()),
                "ponder_entropy": float(ent_valid.mean().item()),
                "halting_ce_gain_corr": corr,
                "oracle_exit_ce_gap": float((actual_ce_tok - oracle_ce_tok).mean().item()),
                "actual_exit_ce": float(actual_ce_tok.mean().item()),
                "oracle_exit_ce": float(oracle_ce_tok.mean().item()),
                "per_exit_ce": [float(ce_valid[:, i].mean().item()) for i in range(r)],
            }
        )
    finally:
        model.train(was_training)


@torch.no_grad()
def compute_latent_overthinking_metrics(
    model: nn.Module,
    input_ids: Tensor,
    targets: Tensor | None = None,
) -> dict[str, Any]:
    """Compute per-pass argmax flips, right-to-wrong regressions, and InfiLoop gamma trajectory."""
    was_training = model.training
    model.eval()
    try:
        cfg = model.config
        is_ts = _is_terminal_share(model)
        is_parcae = _is_parcae(model)
        has_coda = (
            (is_parcae and int(model.coda_layers) > 0)
            or (is_ts and int(cfg.loop_coda_layers) > 0)
            or (cfg.loop_mode in PRC_LOOP_MODES and int(cfg.loop_coda_layers) > 0)
        )

        trace = capture_layer_states(model, input_ids)
        by_pass_hidden: dict[int, Tensor] = {}
        for state in trace["states"]:
            if state["stage"] in ("core", "stack"):
                by_pass_hidden[int(state["loop_pass"])] = state["hidden"]
        if not by_pass_hidden:
            for state in trace["states"]:
                by_pass_hidden[int(state["loop_pass"])] = state["hidden"]

        passes_sorted = sorted(by_pass_hidden)
        pass_hiddens = [by_pass_hidden[p] for p in passes_sorted]

        coda_report: dict[str, Any] | None = None
        pass_logits: list[Tensor] = []
        if has_coda:
            coda_report = probe_coda_lens(
                model,
                input_ids,
                targets=targets,
                return_pass_logits=True,
            )
            pass_logits = list(coda_report.get("pass_logits") or [])
        if not pass_logits:
            for h in pass_hiddens:
                pass_logits.append(project_hidden_to_logits(model, h, input_ids))

        # Prefer CodaLens' exact per-pass flip rates when coda_report is available.
        preds = [logits.argmax(dim=-1) for logits in pass_logits]
        if coda_report is not None and len(coda_report["passes"]) >= 2:
            flips = [float(p["top1_changed_from_prev_pass"]) for p in coda_report["passes"][1:]]
            argmax_flip_rate = sum(flips) / len(flips)
        elif len(preds) >= 2:
            flips = [float((preds[i] != preds[i - 1]).float().mean().item()) for i in range(1, len(preds))]
            argmax_flip_rate = sum(flips) / len(flips)
        else:
            argmax_flip_rate = 0.0

        right_to_wrong_frac: float | None = None
        if targets is not None and len(preds) >= 2:
            valid = targets.ne(-100)
            if bool(valid.any()):
                ever_right_earlier = torch.zeros_like(valid)
                for pred in preds[:-1]:
                    ever_right_earlier = ever_right_earlier | (pred == targets)
                wrong_final = preds[-1] != targets
                rtw = (ever_right_earlier & wrong_final) & valid
                right_to_wrong_frac = float(rtw.float().sum().item() / valid.float().sum().clamp_min(1).item())
            else:
                right_to_wrong_frac = 0.0

        gamma_trajectory: list[float] = []
        contraction_ratios: list[float] = []
        rel_deltas: list[float] = []
        for i in range(1, len(pass_hiddens)):
            h_prev = pass_hiddens[i - 1].float()
            h_curr = pass_hiddens[i].float()
            rel = tensor_rms(h_curr - h_prev) / (tensor_rms(h_prev) + 1e-12)
            rel_deltas.append(rel)
            gamma_trajectory.append(rel)
        for i in range(1, len(rel_deltas)):
            contraction_ratios.append(rel_deltas[i] / (rel_deltas[i - 1] + 1e-12))

        result: dict[str, Any] = {
            "num_passes": len(pass_hiddens),
            "loop_argmax_flip_rate": argmax_flip_rate,
            "loop_right_to_wrong_frac": right_to_wrong_frac,
            "infiloop_gamma_trajectory": gamma_trajectory,
            "infiloop_contraction_ratios": contraction_ratios,
            "used_coda_lens": coda_report is not None,
        }
        if coda_report is not None:
            result["coda_lens_passes"] = coda_report["passes"]
        return cast(dict[str, Any], to_strict_json(result))
    finally:
        model.train(was_training)


@torch.no_grad()
def probe_loop_kv_tim(model: nn.Module, input_ids: Tensor) -> dict[str, Any]:
    """Measure cross-loop KV fixed-point drift and per-pass norms (non-mutating)."""
    was_training = model.training
    model.eval()
    kv_by_layer_pass: dict[int, dict[int, Tensor]] = defaultdict(dict)
    handles: list[Any] = []
    call_counts: dict[int, int] = defaultdict(int)
    try:

        def _make_hook(layer_id: int):
            def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
                if not isinstance(output, tuple) or len(output) < 3 or not isinstance(output[2], dict):
                    return
                extras = output[2]
                kv_payload = extras.get("full_kv") if "full_kv" in extras else extras.get("kv")
                kv_vec = _flatten_kv(kv_payload)
                if kv_vec is None:
                    return
                pass_idx = call_counts[layer_id]
                call_counts[layer_id] = pass_idx + 1
                kv_by_layer_pass[layer_id][pass_idx] = kv_vec

            return _hook

        for idx, block in enumerate(getattr(model, "blocks", ())):
            mixer = getattr(block, "mixer", None)
            if mixer is not None:
                handles.append(mixer.register_forward_hook(_make_hook(idx), with_kwargs=True))
        model(input_ids)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    per_pass_drifts: dict[str, list[float]] = defaultdict(list)
    per_layer_drifts: dict[str, float] = {}
    kv_norm_by_pass: dict[str, list[float]] = defaultdict(list)
    all_drifts: list[float] = []

    for layer_idx, pass_map in sorted(kv_by_layer_pass.items()):
        passes = sorted(pass_map)
        for p in passes:
            kv_norm_by_pass[str(p)].append(tensor_rms(pass_map[p]))
        layer_drifts: list[float] = []
        for idx in range(1, len(passes)):
            p0, p1 = passes[idx - 1], passes[idx]
            v0, v1 = pass_map[p0], pass_map[p1]
            if v0.shape == v1.shape:
                drift = float((v1 - v0).norm().item()) / (float(v0.norm().item()) + 1e-12)
                per_pass_drifts[f"{p0}->{p1}"].append(drift)
                layer_drifts.append(drift)
                all_drifts.append(drift)
        if layer_drifts:
            per_layer_drifts[str(layer_idx)] = sum(layer_drifts) / len(layer_drifts)

    pass_drift_summary = {k: sum(v) / len(v) for k, v in sorted(per_pass_drifts.items())}
    mean_drift = sum(all_drifts) / len(all_drifts) if all_drifts else 0.0
    ordered_drifts = [pass_drift_summary[k] for k in sorted(pass_drift_summary)]
    converged = bool((not ordered_drifts) or (ordered_drifts[-1] <= ordered_drifts[0] + 1e-6 and mean_drift < 0.5))
    return to_strict_json(
        {
            "schema": "tinyarch-lab-loop-kv-tim-v1",
            "loop_kv_fixed_point_drift": mean_drift,
            "per_pass_drift": pass_drift_summary,
            "per_layer_drift": per_layer_drifts,
            "kv_norm_by_pass": {k: sum(v) / len(v) for k, v in sorted(kv_norm_by_pass.items())},
            "converged": converged,
        }
    )


class PerLoopTranscoderProbe(nn.Module):
    """Lightweight TopK sparse transcoder comparing per-pass feature reuse vs bifurcation."""

    def __init__(self, d_model: int, n_features: int | None = None, top_k: int = 8) -> None:
        super().__init__()
        if d_model < 1 or top_k < 1:
            raise ValueError("d_model and top_k must be positive")
        self.d_model = int(d_model)
        self.n_features = int(n_features if n_features is not None else max(16, 4 * d_model))
        self.top_k = min(int(top_k), self.n_features)
        self.encoder = nn.Linear(self.d_model, self.n_features, bias=True)
        self.decoder = nn.Linear(self.n_features, self.d_model, bias=True)

    def encode(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        pre = F.relu(self.encoder(hidden.float()))
        vals, idx = pre.topk(self.top_k, dim=-1)
        sparse = torch.zeros_like(pre).scatter(-1, idx, vals)
        active = torch.zeros_like(pre, dtype=torch.bool).scatter(-1, idx, vals > 0)
        return sparse, active

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sparse, active = self.encode(hidden)
        recon = self.decoder(sparse).to(hidden.dtype)
        return recon, sparse, active

    def fit_states(
        self,
        states: list[Tensor],
        *,
        steps: int = 16,
        lr: float = 2e-2,
    ) -> dict[str, float]:
        if not states:
            raise ValueError("fit_states requires at least one state tensor")
        flat = torch.cat([s.detach().float().reshape(-1, self.d_model) for s in states], dim=0)
        self.train()
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        initial_mse = 0.0
        final_mse = 0.0
        with torch.enable_grad():
            for step_idx in range(max(1, int(steps))):
                opt.zero_grad(set_to_none=True)
                recon, _, _ = self.forward(flat)
                loss = F.mse_loss(recon, flat)
                if step_idx == 0:
                    initial_mse = float(loss.item())
                loss.backward()
                opt.step()
                final_mse = float(loss.item())
        self.eval()
        var = float(flat.var(unbiased=False).item()) + 1e-12
        return {"initial_mse": initial_mse, "final_mse": final_mse, "r2": max(0.0, 1.0 - final_mse / var)}

    @torch.no_grad()
    def probe(
        self,
        model: nn.Module,
        input_ids: Tensor,
        *,
        fit_steps: int = 16,
        lr: float = 2e-2,
    ) -> dict[str, Any]:
        trace = capture_layer_states(model, input_ids)
        by_pass: dict[int, Tensor] = {}
        for state in trace["states"]:
            if state["stage"] in ("core", "stack"):
                by_pass[int(state["loop_pass"])] = state["hidden"]
        if not by_pass:
            for state in trace["states"]:
                by_pass[int(state["loop_pass"])] = state["hidden"]
        passes = sorted(by_pass)
        pass_tensors = [by_pass[p] for p in passes]
        fit_stats = (
            self.fit_states(pass_tensors, steps=fit_steps, lr=lr)
            if fit_steps > 0
            else {"initial_mse": 0.0, "final_mse": 0.0, "r2": 0.0}
        )

        actives: list[Tensor] = []
        active_fracs: dict[str, float] = {}
        for p, tensor in zip(passes, pass_tensors):
            _, _, active = self.forward(tensor.reshape(-1, self.d_model))
            actives.append(active)
            active_fracs[str(p)] = float(active.any(dim=0).float().mean().item())

        r = len(actives)
        reuse_matrix: list[list[float]] = [[1.0 if i == j else 0.0 for j in range(r)] for i in range(r)]
        consec_reuse: list[float] = []
        consec_bifurcation: list[float] = []
        for i in range(r):
            for j in range(i + 1, r):
                inter = (actives[i] & actives[j]).sum(-1).float()
                union = (actives[i] | actives[j]).sum(-1).clamp_min(1).float()
                jacc = float((inter / union).mean().item())
                reuse_matrix[i][j] = jacc
                reuse_matrix[j][i] = jacc
                if j == i + 1:
                    consec_reuse.append(jacc)
                    denom = actives[j].sum(-1).clamp_min(1).float()
                    bifurc = float((1.0 - inter / denom).mean().item())
                    consec_bifurcation.append(bifurc)

        return to_strict_json(
            {
                "schema": "tinyarch-lab-per-loop-transcoder-v1",
                "num_passes": r,
                "top_k": self.top_k,
                "n_features": self.n_features,
                "feature_reuse_jaccard": (sum(consec_reuse) / len(consec_reuse)) if consec_reuse else 1.0,
                "feature_bifurcation_frac": (sum(consec_bifurcation) / len(consec_bifurcation))
                if consec_bifurcation
                else 0.0,
                "reuse_matrix": reuse_matrix,
                "per_pass_active_feature_frac": active_fracs,
                "reconstruction_mse": fit_stats["final_mse"],
                "reconstruction_r2": fit_stats["r2"],
            }
        )


def _linear_cka(x: Tensor, y: Tensor) -> float:
    """Compute exact centered linear CKA between two [N, D] representations in FP64."""
    xc = x.double() - x.double().mean(dim=0, keepdim=True)
    yc = y.double() - y.double().mean(dim=0, keepdim=True)
    if xc.shape[0] < 2:
        return 1.0 if torch.allclose(x, y) else 0.0
    cross = yc.T @ xc
    xx = xc.T @ xc
    yy = yc.T @ yc
    denom = float(xx.norm().item() * yy.norm().item())
    if denom <= 1e-24:
        return 0.0
    val = float(cross.square().sum().item()) / denom
    return max(0.0, min(1.0, val))


@torch.no_grad()
def compute_layer_cka_matrix(
    model: nn.Module,
    input_ids: Tensor,
    *,
    include_random_baseline: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute pairwise linear CKA matrix across all executed layer slots."""
    trace = capture_layer_states(model, input_ids)
    states = trace["states"]
    n = len(states)
    mats = [s["hidden"].detach().reshape(-1, s["hidden"].shape[-1]).cpu() for s in states]
    labels = [f"{s['stage']}:L{s['layer_index']}:P{s['loop_pass']}" for s in states]

    cka: list[list[float]] = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            val = _linear_cka(mats[i], mats[j])
            cka[i][j] = val
            cka[j][i] = val

    result: dict[str, Any] = {
        "schema": "tinyarch-lab-layer-cka-v1",
        "num_slots": n,
        "slot_labels": labels,
        "cka_matrix": cka,
    }
    if include_random_baseline and n > 0:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rand_mat = torch.randn(mats[0].shape, generator=gen, dtype=torch.float64)
        rand_scores = [_linear_cka(m, rand_mat) for m in mats]
        off_diag = [cka[i][j] for i in range(n) for j in range(n) if i != j]
        rand_mean = sum(rand_scores) / len(rand_scores)
        mean_off = (sum(off_diag) / len(off_diag)) if off_diag else 1.0
        result["random_baseline_cka_mean"] = rand_mean
        result["random_baseline_cka_max"] = max(rand_scores)
        result["cka_above_random_margin"] = mean_off - rand_mean
    return cast(dict[str, Any], to_strict_json(result))
