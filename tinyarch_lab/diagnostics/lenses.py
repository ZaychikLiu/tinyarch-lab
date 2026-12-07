"""Mechanistic interpretability lenses for real ModularLM and plugin models.

Provides four complementary read-only / frozen-model probes operating directly
on TinyArch Lab models without modifying model source files:
1. LogitLens (capture_layer_states + probe_logit_lens)
2. TunedLens (per-slot residual-initialized linear translators + fit/probe)
3. CodaLens (Prelude-CorexR-Coda early-exit readout across PRC, Parcae, and TerminalShareLM)
4. JacobianLens / JLens (exact VJP sensitivity and directional push via perturbation hooks)
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.models.macro.looped import PRC_LOOP_MODES
from tinyarch_lab.models.macro.memory import PLEStemMemory
from tinyarch_lab.models.macro.residual import DEPTH_MODES, HC_MODES
from tinyarch_lab.models.mixers.attention import _kv_share_producer_idx

__all__ = [
    "TunedLens",
    "capture_layer_states",
    "fit_tuned_lens",
    "probe_coda_lens",
    "probe_jacobian_lens",
    "probe_logit_lens",
    "probe_tuned_lens",
    "project_hidden_to_logits",
]


def _is_terminal_share(model: nn.Module) -> bool:
    return hasattr(model, "_visit") and hasattr(model, "ffn_output_conv")


def _is_parcae(model: nn.Module) -> bool:
    return hasattr(model, "prelude_norm") and hasattr(model, "coda_diagonal") and hasattr(model, "spectral_diag")


def _collapse_hidden(model: nn.Module, tensor: Tensor) -> Tensor:
    """Collapse hyper-connection stream tensors [B, T, S, D] to [B, T, D]."""
    if tensor.ndim == 4:
        ihc_merge = getattr(model, "ihc_final_merge", None)
        if ihc_merge is not None:
            return ihc_merge(tensor)
        combine = getattr(getattr(model, "config", None), "residual_combine", "mean")
        return tensor.sum(dim=-2) if combine == "sum" else tensor.mean(dim=-2)
    return tensor


class _PrimarySlotFilter:
    """Filter block hooks to the primary execution stream (skipping aux branches / SPS replay)."""

    def __init__(self, model: nn.Module) -> None:
        self.active = (
            getattr(model, "final_loop_mixture", None) is not None or getattr(model, "sps_token", None) is not None
        )
        self.seen_in_step: dict[tuple[int, int], int] = {}

    def accept(self, block_idx: int, kwargs: dict[str, Any] | None) -> bool:
        if not self.active:
            return True
        step = int(kwargs.get("step", 0)) if kwargs else 0
        key = (block_idx, step)
        count = self.seen_in_step.get(key, 0)
        self.seen_in_step[key] = count + 1
        return count == 0


def _snapshot_tree(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _snapshot_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_tree(v) for v in value)
    return value


def _execution_schedule_metadata(model: nn.Module) -> list[tuple[int, int, str]]:
    """Return (layer_index, loop_pass, stage) for every executed block step."""
    cfg = model.config
    n_layers = len(model.blocks)
    if _is_terminal_share(model):
        start = int(cfg.loop_prelude_layers)
        stop = n_layers - int(cfg.loop_coda_layers)
        repeats = int(cfg.loop_repeats)
        return (
            [(layer, 0, "prelude") for layer in range(start)]
            + [(layer, r, "core") for r in range(repeats) for layer in range(start, stop)]
            + [(layer, repeats - 1, "coda") for layer in range(stop, n_layers)]
        )
    if _is_parcae(model):
        start = int(model.prelude_layers)
        stop = n_layers - int(model.coda_layers)
        repeats = int(cfg.loop_repeats)
        return (
            [(layer, 0, "prelude") for layer in range(start)]
            + [(layer, r, "core") for r in range(repeats) for layer in range(start, stop)]
            + [(layer, repeats - 1, "coda") for layer in range(stop, n_layers)]
        )
    plan = model.loop.execution_plan()
    if cfg.loop_mode in PRC_LOOP_MODES:
        pre = int(cfg.loop_prelude_layers)
        end = int(cfg.n_layers) - int(cfg.loop_coda_layers)
        return [
            (
                layer,
                step,
                "prelude" if layer < pre else ("coda" if layer >= end else "core"),
            )
            for layer, step in plan
        ]
    return [(layer, step, "stack") for layer, step in plan]


def _validate_input_ids(input_ids: Tensor) -> Tensor:
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[1] < 1:
        raise ValueError("input_ids must be a nonempty 2-D [batch, seq_len] token tensor")
    return input_ids


def _extract_batch_ids(batch: Tensor | dict[str, Any]) -> Tensor:
    if isinstance(batch, dict):
        if "input_ids" not in batch:
            raise ValueError("Batch dict must contain 'input_ids'")
        ids = batch["input_ids"]
    else:
        ids = batch
    if isinstance(ids, Tensor) and ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return _validate_input_ids(ids)


def project_hidden_to_logits(
    model: nn.Module,
    hidden: Tensor,
    input_ids: Tensor | None = None,
) -> Tensor:
    """Project collapsed hidden states [B, T, D] (or 4-D streams) to vocabulary logits."""
    collapsed = _collapse_hidden(model, hidden)
    return model._logits(collapsed, input_ids)


def capture_layer_states(model: nn.Module, input_ids: Tensor) -> dict[str, Any]:
    """Capture collapsed [B, T, D] hidden states after every executed block in order."""
    _validate_input_ids(input_ids)
    was_training = model.training
    model.eval()
    schedule = _execution_schedule_metadata(model)
    captured: list[Tensor] = []
    handles: list[Any] = []
    had_instance_visit = False
    orig_instance_visit = None

    try:
        with torch.no_grad():
            if _is_terminal_share(model):
                had_instance_visit = "_visit" in model.__dict__
                orig_instance_visit = model.__dict__.get("_visit")
                orig_visit = model._visit

                def _wrapped_visit(layer: int, x: Tensor, ids: Tensor, cache: Any):
                    out_x, aux, entry = orig_visit(layer, x, ids, cache)
                    captured.append(_collapse_hidden(model, out_x).detach())
                    return out_x, aux, entry

                model._visit = _wrapped_visit
            else:
                slot_filter = _PrimarySlotFilter(model)

                def _make_hook(block_idx: int):
                    def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
                        if not slot_filter.accept(block_idx, kwargs):
                            return
                        x_out = output[0] if isinstance(output, tuple) else output
                        captured.append(_collapse_hidden(model, x_out).detach())

                    return _hook

                for idx, block in enumerate(model.blocks):
                    handles.append(block.register_forward_hook(_make_hook(idx), with_kwargs=True))

            output = model(input_ids)
            final_logits = output["logits"].detach()
    finally:
        for handle in handles:
            handle.remove()
        if _is_terminal_share(model):
            if had_instance_visit:
                model.__dict__["_visit"] = orig_instance_visit
            else:
                model.__dict__.pop("_visit", None)
        model.train(was_training)

    # For fixed-point solvers (DEQ) that execute the stack multiple times, keep the final sweep.
    if len(captured) > len(schedule) and len(schedule) > 0 and len(captured) % len(schedule) == 0:
        captured = captured[-len(schedule) :]

    states: list[dict[str, Any]] = []
    for step_index, hidden in enumerate(captured):
        if step_index < len(schedule):
            layer_idx, loop_pass, stage = schedule[step_index]
        else:
            layer_idx = step_index % max(1, len(model.blocks))
            loop_pass = step_index // max(1, len(model.blocks))
            stage = "stack"
        states.append(
            {
                "step_index": step_index,
                "layer_index": int(layer_idx),
                "loop_pass": int(loop_pass),
                "stage": stage,
                "hidden": hidden,
            }
        )

    return {
        "states": states,
        "final_logits": final_logits,
        "final_hidden": states[-1]["hidden"] if states else None,
    }


def _distribution_metrics(
    layer_logits: Tensor,
    final_logits: Tensor,
    *,
    top_k: int = 5,
    targets: Tensor | None = None,
) -> dict[str, Any]:
    """Compute KL(p_final || p_layer), JS, entropy, top-1 match, top-k, and optional target metrics."""
    log_p_final = F.log_softmax(final_logits.float(), dim=-1)
    p_final = log_p_final.exp()
    log_p_layer = F.log_softmax(layer_logits.float(), dim=-1)
    p_layer = log_p_layer.exp()

    kl_to_final = float((p_final * (log_p_final - log_p_layer)).sum(dim=-1).mean().clamp_min(0.0).item())
    m = 0.5 * (p_final + p_layer)
    log_m = m.clamp_min(1e-30).log()
    js_to_final = float(
        (0.5 * (p_final * (log_p_final - log_m)).sum(dim=-1) + 0.5 * (p_layer * (log_p_layer - log_m)).sum(dim=-1))
        .mean()
        .clamp_min(0.0)
        .item()
    )
    entropy = float((-(p_layer * log_p_layer).sum(dim=-1)).mean().clamp_min(0.0).item())
    top1_matches_final = float((layer_logits.argmax(dim=-1) == final_logits.argmax(dim=-1)).float().mean().item())

    k = max(1, min(int(top_k), p_layer.shape[-1]))
    vals, idxs = p_layer[0, -1].topk(k)
    record: dict[str, Any] = {
        "kl_to_final": kl_to_final,
        "js_to_final": js_to_final,
        "entropy": entropy,
        "top1_matches_final": top1_matches_final,
        "top_k_tokens": [int(i) for i in idxs.tolist()],
        "top_k_probs": [float(v) for v in vals.tolist()],
    }

    if targets is not None:
        if targets.ndim == 1 and targets.shape[0] == p_layer.shape[0]:
            probs_pos = p_layer[:, -1]
            valid = targets.ne(-100)
            safe_t = torch.where(valid, targets, 0)
            t_prob = probs_pos.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            ranks = 1.0 + (probs_pos > t_prob.unsqueeze(-1)).sum(dim=-1).float()
        elif targets.shape == p_layer.shape[:2]:
            valid = targets.ne(-100)
            safe_t = torch.where(valid, targets, 0)
            t_prob = p_layer.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            ranks = 1.0 + (p_layer > t_prob.unsqueeze(-1)).sum(dim=-1).float()
        else:
            raise ValueError("targets must match [B, T] or [B] shape")
        denom = float(valid.sum().clamp_min(1).item())
        record["target_prob"] = float((t_prob * valid.float()).sum().item() / denom)
        record["target_mean_rank"] = float((ranks * valid.float()).sum().item() / denom)

    return record


def _score_hidden_slots(
    model: nn.Module,
    input_ids: Tensor,
    trace: dict[str, Any],
    *,
    lens_name: str,
    top_k: int = 5,
    targets: Tensor | None = None,
    tuned_lens: TunedLens | None = None,
) -> dict[str, Any]:
    final_logits = trace["final_logits"]
    slots: list[dict[str, Any]] = []
    with torch.no_grad():
        for idx, state in enumerate(trace["states"]):
            hidden = state["hidden"]
            if tuned_lens is not None:
                hidden = tuned_lens(hidden, slot=idx)
            slot_logits = project_hidden_to_logits(model, hidden, input_ids)
            metrics = _distribution_metrics(slot_logits, final_logits, top_k=top_k, targets=targets)
            slots.append(
                {
                    "step_index": state["step_index"],
                    "layer_index": state["layer_index"],
                    "loop_pass": state["loop_pass"],
                    "stage": state["stage"],
                    **metrics,
                }
            )

    return {
        "schema": "tinyarch-lab-lens-probe-v1",
        "lens": lens_name,
        "num_slots": len(slots),
        "top_k": int(top_k),
        "slots": slots,
        "final_slot_kl_to_final": slots[-1]["kl_to_final"] if slots else 0.0,
        "final_slot_top1_matches_final": slots[-1]["top1_matches_final"] if slots else 1.0,
    }


def probe_logit_lens(
    model: nn.Module,
    input_ids: Tensor,
    *,
    top_k: int = 5,
    targets: Tensor | None = None,
) -> dict[str, Any]:
    """Run direct unembedding LogitLens across every executed block slot."""
    trace = capture_layer_states(model, input_ids)
    return _score_hidden_slots(
        model,
        input_ids,
        trace,
        lens_name="logit_lens",
        top_k=top_k,
        targets=targets,
    )


class _ResidualTranslator(nn.Module):
    """Zero-initialized residual translator h + W h + b (or h + up(down(h)))."""

    def __init__(self, d_model: int, rank: int | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = rank
        if rank is None:
            self.linear = nn.Linear(self.d_model, self.d_model, bias=True)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            self.down = None
            self.up = None
        else:
            if type(rank) is not int or rank < 1:
                raise ValueError("TunedLens rank must be a positive integer or None")
            self.linear = None
            self.down = nn.Linear(self.d_model, rank, bias=False)
            self.up = nn.Linear(rank, self.d_model, bias=True)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.linear is not None:
            return hidden + self.linear(hidden)
        assert self.up is not None and self.down is not None
        return hidden + self.up(self.down(hidden))


class TunedLens(nn.Module):
    """Per-slot residual-initialized linear translators from intermediate to final hidden space."""

    def __init__(self, num_slots: int, d_model: int, *, rank: int | None = None) -> None:
        super().__init__()
        if num_slots < 1 or d_model < 1:
            raise ValueError("TunedLens requires positive num_slots and d_model")
        self.num_slots = int(num_slots)
        self.d_model = int(d_model)
        self.rank = rank
        self.translators = nn.ModuleList(_ResidualTranslator(self.d_model, rank=rank) for _ in range(self.num_slots))

    def forward(self, hidden: Tensor, slot: int) -> Tensor:
        if not 0 <= slot < self.num_slots:
            raise IndexError(f"Slot index {slot} out of range [0, {self.num_slots})")
        return self.translators[slot](hidden)


def fit_tuned_lens(
    model: nn.Module,
    input_batches: Iterable[Tensor | dict[str, Any]],
    *,
    steps: int = 40,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    rank: int | None = None,
) -> tuple[TunedLens, dict[str, Any]]:
    """Freeze model weights and fit per-slot TunedLens translators by minimizing KL(p_final || p_layer)."""
    batches = [_extract_batch_ids(b) for b in input_batches]
    if not batches:
        raise ValueError("fit_tuned_lens requires at least one input batch")
    if steps < 0:
        raise ValueError("steps must be nonnegative")

    was_training = model.training
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        cached: list[tuple[Tensor, list[Tensor], Tensor, Tensor]] = []
        with torch.no_grad():
            for batch_ids in batches:
                trace = capture_layer_states(model, batch_ids)
                slot_hiddens = [s["hidden"].detach() for s in trace["states"]]
                final_logits = trace["final_logits"].detach().float()
                log_p_final = F.log_softmax(final_logits, dim=-1)
                p_final = log_p_final.exp()
                cached.append((batch_ids, slot_hiddens, log_p_final, p_final))

        num_slots = len(cached[0][1])
        sample_h = cached[0][1][0]
        d_model = int(sample_h.shape[-1])
        tuned_lens = TunedLens(num_slots, d_model, rank=rank).to(
            device=sample_h.device,
            dtype=sample_h.dtype,
        )

        def _eval_per_slot_kl() -> list[float]:
            was_lens_training = tuned_lens.training
            tuned_lens.eval()
            slot_sums = [0.0] * num_slots
            with torch.no_grad():
                for batch_ids, slot_hiddens, log_p_final, p_final in cached:
                    for idx, h_slot in enumerate(slot_hiddens):
                        translated = tuned_lens(h_slot, slot=idx)
                        slot_logits = project_hidden_to_logits(model, translated, batch_ids).float()
                        log_p_slot = F.log_softmax(slot_logits, dim=-1)
                        kl = (p_final * (log_p_final - log_p_slot)).sum(dim=-1).mean().clamp_min(0.0)
                        slot_sums[idx] += float(kl.item())
            tuned_lens.train(was_lens_training)
            return [s / len(cached) for s in slot_sums]

        per_slot_kl_before = _eval_per_slot_kl()

        if steps > 0:
            if num_slots > 1:
                for p in tuned_lens.translators[-1].parameters():
                    p.requires_grad_(False)
            train_params = [p for p in tuned_lens.parameters() if p.requires_grad]
            if train_params:
                tuned_lens.train()
                optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=weight_decay)
                train_slots = num_slots - 1 if num_slots > 1 else num_slots
                with torch.enable_grad():
                    for _ in range(steps):
                        optimizer.zero_grad(set_to_none=True)
                        total_kl: Tensor | None = None
                        count = 0
                        for batch_ids, slot_hiddens, log_p_final, p_final in cached:
                            for idx in range(train_slots):
                                h_slot = slot_hiddens[idx]
                                translated = tuned_lens(h_slot, slot=idx)
                                slot_logits = project_hidden_to_logits(model, translated, batch_ids).float()
                                log_p_slot = F.log_softmax(slot_logits, dim=-1)
                                kl = (p_final * (log_p_final - log_p_slot)).sum(dim=-1).mean()
                                total_kl = kl if total_kl is None else (total_kl + kl)
                                count += 1
                        assert total_kl is not None
                        mean_kl = total_kl / max(1, count)
                        mean_kl.backward()
                        optimizer.step()
            for p in tuned_lens.parameters():
                p.requires_grad_(True)

        tuned_lens.eval()
        per_slot_kl_after = _eval_per_slot_kl()
    finally:
        for param, orig in zip(model.parameters(), saved_req_grad):
            param.requires_grad_(orig)
        model.train(was_training)

    summary = {
        "schema": "tinyarch-lab-tuned-lens-fit-v1",
        "num_slots": num_slots,
        "num_batches": len(cached),
        "steps": int(steps),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "rank": rank,
        "initial_mean_kl": float(sum(per_slot_kl_before) / max(1, num_slots)),
        "final_mean_kl": float(sum(per_slot_kl_after) / max(1, num_slots)),
        "per_slot_kl_before": per_slot_kl_before,
        "per_slot_kl_after": per_slot_kl_after,
    }
    return tuned_lens, summary


def probe_tuned_lens(
    model: nn.Module,
    tuned_lens: TunedLens,
    input_ids: Tensor,
    *,
    top_k: int = 5,
    targets: Tensor | None = None,
) -> dict[str, Any]:
    """Probe every executed slot using fitted TunedLens translators."""
    was_lens_training = tuned_lens.training
    tuned_lens.eval()
    try:
        trace = capture_layer_states(model, input_ids)
        if len(trace["states"]) != tuned_lens.num_slots:
            raise ValueError(
                f"TunedLens has {tuned_lens.num_slots} slots, but model trace has {len(trace['states'])} slots"
            )
        return _score_hidden_slots(
            model,
            input_ids,
            trace,
            lens_name="tuned_lens",
            top_k=top_k,
            targets=targets,
            tuned_lens=tuned_lens,
        )
    finally:
        tuned_lens.train(was_lens_training)


def _encode_inputs(model: nn.Module, input_ids: Tensor) -> tuple[Tensor, Tensor | None, list[Tensor] | None]:
    """Replicate ModularLM._encode embedding/stem preparation up to _stack."""
    cfg = model.config
    embedded = model.token_embedding(input_ids)
    if getattr(model, "smear_gate", None) is not None:
        shifted = F.pad(embedded[:, :-1], (0, 0, 1, 0))
        embedded = embedded + model.smear_gate.sigmoid().to(embedded.dtype) * shifted
    memory = getattr(model, "memory", None)
    if memory is not None and not isinstance(memory, PLEStemMemory):
        embedded = embedded + memory(input_ids, embedded)
    value_memory = getattr(model, "value_memory", None)
    v_aug = value_memory(input_ids) if value_memory is not None else None
    extra_sources: list[Tensor] | None = None
    ngram_memory = getattr(model, "ngram_memory", None)
    if ngram_memory is not None:
        ngram_val = ngram_memory(input_ids)
        ngram_inject = getattr(cfg, "ngram_inject", "embed")
        if ngram_inject == "embed":
            embedded = embedded + ngram_val
        elif ngram_inject == "source":
            if cfg.residual in DEPTH_MODES:
                extra_sources = [ngram_val]
            else:
                embedded = embedded + ngram_val
        elif ngram_inject == "none":
            v_aug = ngram_val if v_aug is None else (v_aug + ngram_val)
    canon_embed = getattr(model, "canon_embed", None)
    if canon_embed is not None:
        embedded = canon_embed(embedded)
    return embedded, v_aug, extra_sources


def _run_coda_pass_record(
    pass_idx: int,
    coda_logits: Tensor,
    raw_logits: Tensor,
    final_logits: Tensor,
    prev_top1: Tensor | None,
    *,
    top_k: int,
    targets: Tensor | None,
) -> tuple[dict[str, Any], Tensor]:
    coda_m = _distribution_metrics(coda_logits, final_logits, top_k=top_k, targets=targets)
    raw_m = _distribution_metrics(raw_logits, final_logits, top_k=top_k, targets=targets)
    cur_top1 = coda_logits.argmax(dim=-1)
    if prev_top1 is None:
        top1_changed = 0.0
    else:
        top1_changed = float((cur_top1 != prev_top1).float().mean().item())
    record: dict[str, Any] = {
        "pass_index": pass_idx + 1,
        "loop_pass": pass_idx,
        "coda_lens_kl_to_final": coda_m["kl_to_final"],
        "raw_logit_lens_kl_to_final": raw_m["kl_to_final"],
        "coda_lens_js_to_final": coda_m["js_to_final"],
        "coda_lens_entropy": coda_m["entropy"],
        "top1_matches_final": coda_m["top1_matches_final"],
        "top1_changed_from_prev_pass": top1_changed,
        "top_k_tokens": coda_m["top_k_tokens"],
        "top_k_probs": coda_m["top_k_probs"],
    }
    if "target_prob" in coda_m:
        record["target_prob"] = coda_m["target_prob"]
        record["target_mean_rank"] = coda_m["target_mean_rank"]
        record["raw_target_prob"] = raw_m["target_prob"]
    return record, cur_top1


def probe_coda_lens(
    model: nn.Module,
    input_ids: Tensor,
    *,
    top_k: int = 5,
    targets: Tensor | None = None,
    return_pass_logits: bool = False,
) -> dict[str, Any]:
    """Evaluate Coda early-exit readouts across every core loop pass."""
    _validate_input_ids(input_ids)
    cfg = model.config
    is_ts = _is_terminal_share(model)
    is_parcae = _is_parcae(model)

    if is_parcae:
        prelude_layers = int(model.prelude_layers)
        coda_layers = int(model.coda_layers)
    else:
        prelude_layers = int(cfg.loop_prelude_layers)
        coda_layers = int(cfg.loop_coda_layers)

    if coda_layers <= 0:
        raise ValueError("probe_coda_lens requires a coda stage (loop_coda_layers > 0)")
    if not (is_ts or is_parcae) and cfg.loop_mode not in PRC_LOOP_MODES:
        raise ValueError(
            f"probe_coda_lens requires a PRC-style loop_mode in {sorted(PRC_LOOP_MODES)}, got {cfg.loop_mode!r}"
        )

    start = prelude_layers
    stop = len(model.blocks) - coda_layers
    if stop <= start:
        raise ValueError("Model must have at least one core layer between prelude and coda")

    was_training = model.training
    model.eval()
    pass_records: list[dict[str, Any]] = []
    pass_logits: list[Tensor] = []
    final_pass_logits: Tensor | None = None

    try:
        with torch.no_grad():
            final_logits = model(input_ids)["logits"].detach()
            prev_top1: Tensor | None = None

            if is_ts:
                repeats = int(cfg.loop_repeats)
                x = model.token_embedding(input_ids)
                terminal: dict[int, Any] = {}
                for layer in range(start):
                    x, _, terminal[layer] = model._visit(layer, x, input_ids, None)
                for r in range(repeats):
                    for layer in range(start, stop):
                        x, _, terminal[layer] = model._visit(layer, x, input_ids, None)
                    x_snap = x.clone()
                    _ = _snapshot_tree(terminal)
                    raw_logits = project_hidden_to_logits(model, x_snap, input_ids)
                    coda_x = x_snap
                    for layer in range(stop, len(model.blocks)):
                        coda_x, _, _ = model._visit(layer, coda_x, input_ids, None)
                    coda_logits = project_hidden_to_logits(model, coda_x, input_ids)
                    final_pass_logits = coda_logits
                    if return_pass_logits:
                        pass_logits.append(coda_logits.detach())
                    rec, prev_top1 = _run_coda_pass_record(
                        r,
                        coda_logits,
                        raw_logits,
                        final_logits,
                        prev_top1,
                        top_k=top_k,
                        targets=targets,
                    )
                    pass_records.append(rec)

            elif is_parcae:
                repeats = int(cfg.loop_repeats)
                embedded, v_aug, _ = _encode_inputs(model, input_ids)
                x = embedded
                for block in model.blocks[:start]:
                    x, _, _ = block(x, token_ids=input_ids, v_aug=v_aug, exec_mode=None)
                delta = F.softplus(model.injection_delta.float())
                decay = model.spectral_decay(delta).to(x.dtype)
                injection = delta * model.input_diagonal.float()
                drive = model.prelude_norm(x) * injection.to(x.dtype)
                state = torch.zeros_like(x)
                core = model.blocks[start:stop]
                for r in range(repeats):
                    candidate = decay * state + drive
                    for block in core:
                        candidate, _, _ = block(candidate, token_ids=input_ids, v_aug=v_aug, exec_mode=None)
                    state = candidate
                    raw_logits = project_hidden_to_logits(model, state, input_ids)
                    coda_x = state * model.coda_diagonal.to(state.dtype)
                    for block in model.blocks[stop:]:
                        coda_x, _, _ = block(coda_x, token_ids=input_ids, v_aug=v_aug, exec_mode=None)
                    coda_logits = project_hidden_to_logits(model, coda_x, input_ids)
                    final_pass_logits = coda_logits
                    if return_pass_logits:
                        pass_logits.append(coda_logits.detach())
                    rec, prev_top1 = _run_coda_pass_record(
                        r,
                        coda_logits,
                        raw_logits,
                        final_logits,
                        prev_top1,
                        top_k=top_k,
                        targets=targets,
                    )
                    pass_records.append(rec)

            else:
                repeats = int(model.loop.repeats)
                final_step = repeats - 1
                hc = cfg.residual in HC_MODES
                is_molt = cfg.loop_mode in ("molt_r", "molt_kv", "u_molt")
                embedded, v_aug, extra_sources = _encode_inputs(model, input_ids)
                x = embedded
                if hc:
                    eff_streams = (
                        max(cfg.hc_streams, int(cfg.loom_streams))
                        if (cfg.residual == "loom_hc" and cfg.loom_streams > 0)
                        else cfg.hc_streams
                    )
                    x = x.unsqueeze(-2).expand(*x.shape[:-1], eff_streams, x.shape[-1])
                sources: list[Tensor] = [embedded]
                shared_kv = v0 = None
                producer_kv: dict[int, Any] = {}
                index_cache = mirror_h = None
                layer_bridges: dict[int, Tensor] = {}
                loop_kv: dict[int, Any] = {}
                midpoint = None
                cumulative = None
                prelude_out = embedded
                molt_memories: list[Tensor] = []
                mola_used = False
                loopres_history: list[tuple[int, Tensor]] = []
                loopres_used = False
                alf_prev_sublayers: list[Tensor] = []
                alf_cur_sublayers: list[Tensor] = []
                step_sublayer_base = 0
                resolved_mixers = cfg.resolved_layer_mixers()
                first_dsa = resolved_mixers.index("dsa") if "dsa" in resolved_mixers else -1
                plan = model.loop.execution_plan()
                step_order: dict[int, list[int]] = {}
                for l_idx, s_idx in plan:
                    step_order.setdefault(s_idx, []).append(l_idx)

                def _begin_step(step: int) -> None:
                    nonlocal x, sources, shared_kv, loop_kv, index_cache, step_sublayer_base
                    nonlocal mola_used, loopres_used
                    block = model.blocks[start if step > 0 or start == 0 else 0]
                    step_sublayer_base = 0
                    flat = x.mean(-2) if hc else x
                    if model.loopres_agg is not None and step > 0 and loopres_history:
                        agg_h = model.loopres_agg(flat, loopres_history)
                        delta_lr = agg_h - flat
                        x = x + (delta_lr.unsqueeze(-2) if hc else delta_lr)
                        flat = agg_h
                        loopres_used = True
                        if block.attnres:
                            sources = model._shift_depth_sources(sources, delta_lr)
                    if model.mola_agg is not None and step > 0 and molt_memories:
                        if cfg.loop_mode == "molt_r":
                            mem_delta = model.mola_agg(flat, molt_memories, causal_shift=cfg.loop_block_coarsen)
                            x = x + (mem_delta.unsqueeze(-2) if hc else mem_delta)
                            flat = x.mean(-2) if hc else x
                            mola_used = True
                            if block.attnres:
                                sources = model._shift_depth_sources(sources, mem_delta)
                        elif cfg.loop_mode == "molt_kv":
                            kv_shift = cfg.loop_block_coarsen if cfg.loop_block_coarsen > 0 else 1
                            restart_src = embedded if cfg.loop_core_input == "embedding" else prelude_out
                            mem_delta = model.mola_agg(restart_src, molt_memories, causal_shift=kv_shift)
                            new_flat = restart_src + mem_delta
                            delta_kv = new_flat - flat
                            x = new_flat.unsqueeze(-2).expand_as(x) if hc else new_flat
                            flat = new_flat
                            mola_used = True
                            if block.attnres:
                                sources = model._shift_depth_sources(sources, delta_kv)
                    loop_input = (
                        model.loop.reembed(flat, model.token_embedding.weight)
                        if cfg.loop_mode == "discoloop" and step > 0
                        else flat
                    )
                    if (
                        cfg.loop_mode in ("prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt", "loopres", "alf")
                        and cfg.loop_core_input == "embedding"
                    ):
                        injection = embedded
                    elif cfg.loop_mode in PRC_LOOP_MODES:
                        injection = prelude_out
                    else:
                        injection = embedded
                    stepped = model.loop.step_input(loop_input, injection, step)
                    delta = stepped - flat
                    x = x + delta.unsqueeze(-2) if hc else x + delta
                    if block.attnres:
                        sources = model._shift_depth_sources(sources, delta)
                    if cfg.loop_mode not in ("none", "aabbcc"):
                        if (not cfg.loop_share_global_kv) and not (
                            block.mixer_type in ("yoco", "yoco_pp") and block.layer_idx >= max(1, cfg.n_layers // 2)
                        ):
                            shared_kv = None
                        if not (cfg.loop_mode == "plt" or cfg.loop_share_global_kv):
                            loop_kv.clear()
                            layers_in_step = step_order.get(step, ())
                            first_pos_in_step = {layer_item: idx for idx, layer_item in enumerate(layers_in_step)}
                            for l_cur in layers_in_step:
                                p_idx = _kv_share_producer_idx(cfg, l_cur)
                                if (
                                    p_idx is not None
                                    and p_idx in first_pos_in_step
                                    and first_pos_in_step[p_idx] < first_pos_in_step[l_cur]
                                ):
                                    producer_kv.pop(p_idx, None)
                            if first_dsa >= 0 and first_dsa in first_pos_in_step and first_pos_in_step[first_dsa] == 0:
                                index_cache = None

                def _run_one_block(
                    layer_idx: int,
                    step: int,
                    cur_x: Tensor,
                    cur_sources: list[Tensor],
                    cur_shared_kv: Any,
                    cur_producer_kv: dict[int, Any],
                    cur_loop_kv: dict[int, Any],
                    cur_v0: Tensor | None,
                    cur_index_cache: Any,
                    cur_mirror_h: Any,
                    cur_layer_bridges: dict[int, Tensor],
                    cur_midpoint: Tensor | None,
                    cur_alf_prev: list[Tensor],
                    cur_alf_cur: list[Tensor],
                    cur_sublayer_base: int,
                ):
                    block = model.blocks[layer_idx]
                    cross = block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= cfg.n_layers // 2
                    before_block = cur_x
                    if isinstance(model.memory, PLEStemMemory):
                        addition = model.memory(input_ids, cur_x.mean(-2) if hc else cur_x, layer_idx=layer_idx)
                        cur_x = cur_x + (addition.unsqueeze(-2) if hc else addition)
                        if block.attnres:
                            cur_sources = model._shift_depth_sources(cur_sources, addition)
                    uses_mirror = getattr(block.mixer, "uses_kv_mirror", block.mixer_type == "kv_mirror")
                    cache = cur_shared_kv if cross or block.mixer_type == "hysparse2" else None
                    if (
                        (cfg.loop_mode == "plt" or cfg.loop_share_global_kv)
                        and step > 0
                        and block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp")
                    ):
                        cache = cur_loop_kv.get(layer_idx, cache)
                    if uses_mirror and cur_mirror_h is not None:
                        cache = {"kv_mirror_h": cur_mirror_h}
                    producer_idx = _kv_share_producer_idx(cfg, layer_idx)
                    if (
                        cache is None
                        and getattr(block.mixer, "is_shared_kv_consumer", False)
                        and producer_idx is not None
                    ):
                        cache = cur_producer_kv.get(producer_idx)
                    bridge = cur_layer_bridges.get(cfg.n_layers - 1 - layer_idx)
                    dsa_logits = (
                        cur_index_cache
                        if (
                            block.mixer_type == "dsa"
                            and (
                                getattr(block.mixer, "is_shared_indexer_consumer", False)
                                or (cfg.dsa_share_indexer and cur_index_cache is not None)
                            )
                        )
                        else None
                    )
                    cur_x, _, extra = block(
                        cur_x,
                        token_ids=input_ids,
                        shared_kv=cache,
                        v0=cur_v0,
                        v_aug=v_aug,
                        exec_mode=None,
                        step=step,
                        embedded=embedded,
                        bridge=bridge,
                        shared_indexer_logits=dsa_logits,
                        mirror_h=cur_mirror_h,
                        sources=cur_sources,
                        extra_sources=extra_sources,
                        residual_scale=model.loop.residual_scale,
                        active_mask=None,
                        loop_repeats=model.loop.repeats,
                        initial_state=None,
                        alf_agg=model.alf_agg,
                        alf_prev_sublayers=cur_alf_prev,
                        alf_sublayer_base=cur_sublayer_base,
                    )
                    if model.alf_agg is not None and "sublayer_outputs" in extra:
                        cur_alf_cur.extend(extra["sublayer_outputs"])
                    cur_sublayer_base += 2
                    if layer_idx < cfg.n_layers // 2:
                        cur_layer_bridges[layer_idx] = cur_x
                    if layer_idx == cfg.n_layers // 2:
                        cur_midpoint = cur_x.mean(-2) if hc else cur_x
                    if cfg.dsa_share_indexer and "shared_indexer_logits" in extra:
                        cur_index_cache = extra["shared_indexer_logits"]
                    if uses_mirror:
                        cur_mirror_h = extra.get(
                            "kv_mirror_h",
                            extra.get("mirror_h", before_block.mean(-2) if hc else before_block),
                        )
                    if "full_kv" in extra:
                        cur_shared_kv = {"full_kv": extra["full_kv"]}
                    if block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp"):
                        cur_loop_kv[layer_idx] = (
                            {"full_kv": extra["full_kv"]} if "full_kv" in extra else extra.get("kv")
                        )
                    if block.mixer_type in ("yoco", "yoco_pp") and not cross and "kv" in extra:
                        cur_shared_kv = extra["kv"]
                    if "kv" in extra:
                        cur_producer_kv[layer_idx] = extra["kv"]
                    if cur_v0 is None and cfg.residual == "value_residual":
                        cur_v0 = extra.get("v")
                    return (
                        cur_x,
                        cur_sources,
                        cur_shared_kv,
                        cur_producer_kv,
                        cur_loop_kv,
                        cur_v0,
                        cur_index_cache,
                        cur_mirror_h,
                        cur_layer_bridges,
                        cur_midpoint,
                        cur_sublayer_base,
                    )

                _begin_step(0)
                step_start = x
                for layer_idx in range(start):
                    (
                        x,
                        sources,
                        shared_kv,
                        producer_kv,
                        loop_kv,
                        v0,
                        index_cache,
                        mirror_h,
                        layer_bridges,
                        midpoint,
                        step_sublayer_base,
                    ) = _run_one_block(
                        layer_idx,
                        0,
                        x,
                        sources,
                        shared_kv,
                        producer_kv,
                        loop_kv,
                        v0,
                        index_cache,
                        mirror_h,
                        layer_bridges,
                        midpoint,
                        alf_prev_sublayers,
                        alf_cur_sublayers,
                        step_sublayer_base,
                    )
                    if layer_idx == start - 1:
                        prelude_out = x.mean(-2) if hc else x

                for r in range(repeats):
                    if r > 0:
                        _begin_step(r)
                        step_start = x
                    branch_states = None
                    branch_sources = None
                    branch_query = None
                    in_final = r == final_step
                    for layer_idx in range(start, stop):
                        if model.final_loop_mixture is not None and in_final and layer_idx == start:
                            branch_query = x.mean(-2) if hc else x
                            branch_states = model.final_loop_mixture.make_branches(x)
                            if model.blocks[layer_idx].attnres:
                                branch_sources = [
                                    list(sources)
                                    if b == 0
                                    else model._shift_depth_sources(
                                        sources,
                                        (branch_states[b] - x).mean(-2) if hc else (branch_states[b] - x),
                                    )
                                    for b in range(model.final_loop_mixture.branches)
                                ]
                            x = branch_states[0]
                        if branch_states is not None and in_final:
                            snap_shared = _snapshot_tree(shared_kv)
                            snap_prod = _snapshot_tree(producer_kv)
                            snap_loop = _snapshot_tree(loop_kv)
                            snap_v0 = _snapshot_tree(v0)
                            snap_idx = _snapshot_tree(index_cache)
                            snap_mir = _snapshot_tree(mirror_h)
                        (
                            x,
                            sources,
                            shared_kv,
                            producer_kv,
                            loop_kv,
                            v0,
                            index_cache,
                            mirror_h,
                            layer_bridges,
                            midpoint,
                            next_sub_base,
                        ) = _run_one_block(
                            layer_idx,
                            r,
                            x,
                            sources,
                            shared_kv,
                            producer_kv,
                            loop_kv,
                            v0,
                            index_cache,
                            mirror_h,
                            layer_bridges,
                            midpoint,
                            alf_prev_sublayers,
                            alf_cur_sublayers,
                            step_sublayer_base,
                        )
                        if branch_states is not None and in_final:
                            branch_states[0] = x
                            for b_idx in range(1, model.final_loop_mixture.branches):
                                b_src = (
                                    branch_sources[b_idx]
                                    if (model.blocks[layer_idx].attnres and branch_sources is not None)
                                    else list(sources)
                                )
                                b_x, *_ = _run_one_block(
                                    layer_idx,
                                    r,
                                    branch_states[b_idx],
                                    b_src,
                                    _snapshot_tree(snap_shared),
                                    _snapshot_tree(snap_prod),
                                    _snapshot_tree(snap_loop),
                                    _snapshot_tree(snap_v0),
                                    _snapshot_tree(snap_idx),
                                    _snapshot_tree(snap_mir),
                                    _snapshot_tree(layer_bridges),
                                    midpoint,
                                    alf_prev_sublayers,
                                    [],
                                    step_sublayer_base,
                                )
                                branch_states[b_idx] = b_x
                            if layer_idx == stop - 1:
                                x = model.final_loop_mixture(branch_query, branch_states)
                                if model.blocks[layer_idx].attnres and branch_sources is not None:
                                    bw = model.final_loop_mixture.weights(branch_query).to(branch_sources[0][0].dtype)
                                    sources = [
                                        sum(
                                            bw[..., b_idx : b_idx + 1] * branch_sources[b_idx][k]
                                            for b_idx in range(model.final_loop_mixture.branches)
                                        )
                                        for k in range(len(branch_sources[0]))
                                    ]
                                branch_states = None
                                branch_sources = None
                        step_sublayer_base = next_sub_base

                    if is_molt:
                        molt_memories.append(x.mean(-2) if hc else x)

                    raw_hidden = _collapse_hidden(model, x)
                    raw_logits = project_hidden_to_logits(model, raw_hidden, input_ids)

                    # Snapshot state after core pass r and evaluate Coda exit.
                    coda_x = x.clone()
                    coda_sources = [s.clone() for s in sources]
                    coda_shared_kv = _snapshot_tree(shared_kv)
                    coda_producer_kv = _snapshot_tree(producer_kv)
                    coda_loop_kv = _snapshot_tree(loop_kv)
                    coda_v0 = _snapshot_tree(v0)
                    coda_index_cache = _snapshot_tree(index_cache)
                    coda_mirror_h = _snapshot_tree(mirror_h)
                    coda_layer_bridges = _snapshot_tree(layer_bridges)
                    coda_midpoint = _snapshot_tree(midpoint)
                    coda_alf_prev = _snapshot_tree(alf_prev_sublayers)
                    coda_alf_cur: list[Tensor] = []
                    coda_sub_base = step_sublayer_base

                    if model.mola_agg is not None and molt_memories and (cfg.loop_mode == "u_molt" or not mola_used):
                        flat_pre_coda = coda_x.mean(-2) if hc else coda_x
                        u_shift = (
                            (cfg.loop_block_coarsen if cfg.loop_block_coarsen > 0 else 1)
                            if cfg.loop_mode == "molt_kv"
                            else cfg.loop_block_coarsen
                        )
                        u_mem = model.mola_agg(flat_pre_coda, molt_memories, causal_shift=u_shift)
                        coda_x = coda_x + (u_mem.unsqueeze(-2) if hc else u_mem)
                        if model.blocks[stop].attnres:
                            coda_sources = model._shift_depth_sources(coda_sources, u_mem)

                    for c_layer_idx in range(stop, len(model.blocks)):
                        (
                            coda_x,
                            coda_sources,
                            coda_shared_kv,
                            coda_producer_kv,
                            coda_loop_kv,
                            coda_v0,
                            coda_index_cache,
                            coda_mirror_h,
                            coda_layer_bridges,
                            coda_midpoint,
                            coda_sub_base,
                        ) = _run_one_block(
                            c_layer_idx,
                            final_step,
                            coda_x,
                            coda_sources,
                            coda_shared_kv,
                            coda_producer_kv,
                            coda_loop_kv,
                            coda_v0,
                            coda_index_cache,
                            coda_mirror_h,
                            coda_layer_bridges,
                            coda_midpoint,
                            coda_alf_prev,
                            coda_alf_cur,
                            coda_sub_base,
                        )

                    if model.ihc_final_merge is not None:
                        coda_hidden = model.ihc_final_merge(coda_x)
                    else:
                        coda_hidden = _collapse_hidden(model, coda_x)
                    if model.loopres_agg is not None and not loopres_used and loopres_history:
                        coda_hidden = model.loopres_agg(coda_hidden, loopres_history)
                    if model.backout is not None and coda_midpoint is not None:
                        coda_hidden = coda_hidden - model.backout.to(coda_hidden.dtype) * coda_midpoint

                    coda_logits = project_hidden_to_logits(model, coda_hidden, input_ids)
                    final_pass_logits = coda_logits
                    if return_pass_logits:
                        pass_logits.append(coda_logits.detach())
                    rec, prev_top1 = _run_coda_pass_record(
                        r,
                        coda_logits,
                        raw_logits,
                        final_logits,
                        prev_top1,
                        top_k=top_k,
                        targets=targets,
                    )
                    pass_records.append(rec)

                    if r < repeats - 1:
                        flat = x.mean(-2) if hc else x
                        before = step_start.mean(-2) if hc else step_start
                        completed, _, cumulative = model.loop.complete_step(before, flat, r, cumulative)
                        x = x + (completed - flat).unsqueeze(-2) if hc else completed
                        if model.loopres_agg is not None:
                            loopres_history.append((r, completed))
                            if len(loopres_history) > model.loopres_agg.window:
                                loopres_history = loopres_history[-model.loopres_agg.window :]
                        if model.alf_agg is not None:
                            alf_prev_sublayers = alf_cur_sublayers
                            alf_cur_sublayers = []

            parity_diff = (
                float((final_pass_logits - final_logits).abs().max().item()) if final_pass_logits is not None else 0.0
            )
    finally:
        model.train(was_training)

    result: dict[str, Any] = {
        "schema": "tinyarch-lab-coda-lens-v1",
        "lens": "coda_lens",
        "prelude_layers": prelude_layers,
        "core_layers": stop - start,
        "coda_layers": coda_layers,
        "repeats": len(pass_records),
        "final_pass_parity_max_abs_diff": parity_diff,
        "passes": pass_records,
    }
    if return_pass_logits:
        result["pass_logits"] = pass_logits
    return result


def probe_jacobian_lens(
    model: nn.Module,
    input_ids: Tensor,
    *,
    position: int = -1,
    top_k: int = 5,
    target_token_ids: Iterable[int] | None = None,
    verify_finite_diff: bool = False,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute real-model JLens exact VJP sensitivities and directional pushes per execution slot."""
    _validate_input_ids(input_ids)
    seq_len = input_ids.shape[1]
    pos = position if position >= 0 else seq_len + position
    if not 0 <= pos < seq_len:
        raise ValueError(f"position {position} out of range for seq_len={seq_len}")
    if eps <= 0:
        raise ValueError("eps must be positive")

    was_training = model.training
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    orig_ckpt = getattr(model, "_activation_checkpointing", False)
    schedule = _execution_schedule_metadata(model)

    deltas: list[Tensor] = []
    raw_states: list[Tensor] = []
    first_inputs: list[Tensor] = []
    slot_meta: list[tuple[int, int, str]] = []
    handles: list[Any] = []
    had_instance_visit = False
    orig_instance_visit = None

    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if hasattr(model, "_activation_checkpointing"):
            model._activation_checkpointing = False

        try:
            with torch.enable_grad():
                if _is_terminal_share(model):
                    had_instance_visit = "_visit" in model.__dict__
                    orig_instance_visit = model.__dict__.get("_visit")
                    orig_visit = model._visit

                    def _wrapped_visit(layer: int, x: Tensor, ids: Tensor, cache: Any):
                        if not first_inputs:
                            first_inputs.append(x.detach())
                        out_x, aux, entry = orig_visit(layer, x, ids, cache)
                        delta_k = torch.zeros_like(out_x, requires_grad=True)
                        deltas.append(delta_k)
                        raw_states.append(out_x.detach())
                        idx = len(slot_meta)
                        slot_meta.append(schedule[idx] if idx < len(schedule) else (layer, 0, "stack"))
                        return out_x + delta_k, aux, entry

                    model._visit = _wrapped_visit
                else:
                    vjp_slot_filter = _PrimarySlotFilter(model)

                    def _make_hook(block_idx: int):
                        def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
                            if not vjp_slot_filter.accept(block_idx, kwargs):
                                return None
                            x_out = output[0] if isinstance(output, tuple) else output
                            if not first_inputs and args:
                                first_inputs.append(args[0].detach())
                            delta_k = torch.zeros_like(x_out, requires_grad=True)
                            deltas.append(delta_k)
                            raw_states.append(x_out.detach())
                            idx = len(slot_meta)
                            slot_meta.append(schedule[idx] if idx < len(schedule) else (block_idx, 0, "stack"))
                            x_mod = x_out + delta_k
                            # AttnRes/Block-AttnRes read from `sources` rather than returned `x` on intermediate steps.
                            if getattr(module, "attnres", False):
                                sources = kwargs.get("sources") if kwargs else None
                                if isinstance(sources, list) and sources:
                                    sources[-1] = sources[-1] + delta_k
                            if isinstance(output, tuple):
                                return (x_mod, *output[1:])
                            return x_mod

                        return _hook

                    for idx, block in enumerate(model.blocks):
                        handles.append(block.register_forward_hook(_make_hook(idx), with_kwargs=True))

                out = model(input_ids)
                logits = out["logits"]
                pos_logits = logits[0, pos]
                vocab_size = int(pos_logits.shape[-1])

                if target_token_ids is None:
                    k = max(1, min(int(top_k), vocab_size))
                    target_ids = [int(i) for i in pos_logits.detach().topk(k).indices.tolist()]
                else:
                    target_ids = [int(t) for t in target_token_ids]
                    if not target_ids:
                        raise ValueError("target_token_ids must be non-empty")
                    for tok in target_ids:
                        if not 0 <= tok < vocab_size:
                            raise ValueError(f"target token id {tok} out of range [0, {vocab_size})")

                vjps_by_token: list[tuple[Tensor | None, ...]] = []
                for t_idx, tok in enumerate(target_ids):
                    grads = torch.autograd.grad(
                        pos_logits[tok],
                        deltas,
                        retain_graph=(t_idx < len(target_ids) - 1),
                        allow_unused=True,
                    )
                    vjps_by_token.append(grads)
        finally:
            for handle in handles:
                handle.remove()
            if _is_terminal_share(model):
                if had_instance_visit:
                    model.__dict__["_visit"] = orig_instance_visit
                else:
                    model.__dict__.pop("_visit", None)

        num_slots = len(deltas)
        grads_by_slot: list[list[Tensor]] = []
        slots: list[dict[str, Any]] = []

        for k in range(num_slots):
            layer_idx, loop_pass, stage = slot_meta[k]
            h_k = raw_states[k]
            h_prev = raw_states[k - 1] if k > 0 else (first_inputs[0] if first_inputs else torch.zeros_like(h_k))
            h_k_pos = h_k[0, pos].float()
            delta_h_pos = (h_k[0, pos] - h_prev[0, pos]).float()

            sq_frob = 0.0
            sq_pos_frob = 0.0
            dir_push: dict[str, float] = {}
            delta_push: dict[str, float] = {}
            slot_grads: list[Tensor] = []

            for t_idx, tok in enumerate(target_ids):
                g = vjps_by_token[t_idx][k]
                g_t = torch.zeros_like(h_k) if g is None else g.detach()
                slot_grads.append(g_t)
                sq_frob += float(g_t.float().square().sum().item())
                g_pos = g_t[0, pos].float()
                sq_pos_frob += float(g_pos.square().sum().item())
                dir_push[str(tok)] = float((g_pos * h_k_pos).sum().item())
                delta_push[str(tok)] = float((g_pos * delta_h_pos).sum().item())

            grads_by_slot.append(slot_grads)
            top_tok_key = str(target_ids[0])
            slots.append(
                {
                    "step_index": k,
                    "layer_index": int(layer_idx),
                    "loop_pass": int(loop_pass),
                    "stage": stage,
                    "causal_push_frobenius": math.sqrt(sq_frob),
                    "causal_push_at_position_frobenius": math.sqrt(sq_pos_frob),
                    "top1_directional_push": dir_push[top_tok_key],
                    "top1_delta_push": delta_push[top_tok_key],
                    "directional_push_by_token": dir_push,
                    "delta_push_by_token": delta_push,
                }
            )

        max_fd_err: float | None = None
        if verify_finite_diff and num_slots > 0:
            if num_slots <= 12:
                tested_slots = list(range(num_slots))
            else:
                step = max(1, num_slots // 8)
                tested_slots = sorted(set(list(range(0, num_slots, step)) + [num_slots - 1]))
            max_fd_err = 0.0

            def _run_with_unit_perturbation(target_slot: int, perturbation: Tensor) -> Tensor:
                call_counter = 0
                fd_handles: list[Any] = []
                fd_had_visit = False
                fd_orig_visit_inst = None
                try:
                    with torch.no_grad():
                        if _is_terminal_share(model):
                            fd_had_visit = "_visit" in model.__dict__
                            fd_orig_visit_inst = model.__dict__.get("_visit")
                            fd_orig_visit = model._visit

                            def _fd_visit(layer: int, x: Tensor, ids: Tensor, cache: Any):
                                nonlocal call_counter
                                out_x, aux, entry = fd_orig_visit(layer, x, ids, cache)
                                if call_counter == target_slot:
                                    out_x = out_x + perturbation
                                call_counter += 1
                                return out_x, aux, entry

                            model._visit = _fd_visit
                        else:
                            fd_slot_filter = _PrimarySlotFilter(model)

                            def _make_fd_hook(block_idx: int):
                                def _fd_hook(
                                    module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any
                                ):
                                    nonlocal call_counter
                                    if not fd_slot_filter.accept(block_idx, kwargs):
                                        return None
                                    idx = call_counter
                                    call_counter += 1
                                    if idx != target_slot:
                                        return None
                                    x_out = output[0] if isinstance(output, tuple) else output
                                    x_mod = x_out + perturbation
                                    if getattr(module, "attnres", False):
                                        sources = kwargs.get("sources") if kwargs else None
                                        if isinstance(sources, list) and sources:
                                            sources[-1] = sources[-1] + perturbation
                                    if isinstance(output, tuple):
                                        return (x_mod, *output[1:])
                                    return x_mod

                                return _fd_hook

                            for b_idx, blk in enumerate(model.blocks):
                                fd_handles.append(blk.register_forward_hook(_make_fd_hook(b_idx), with_kwargs=True))

                        return model(input_ids)["logits"][0, pos].detach()
                finally:
                    for h in fd_handles:
                        h.remove()
                    if _is_terminal_share(model):
                        if fd_had_visit:
                            model.__dict__["_visit"] = fd_orig_visit_inst
                        else:
                            model.__dict__.pop("_visit", None)

            for k in tested_slots:
                unit = torch.zeros_like(raw_states[k])
                rng = torch.Generator(device="cpu").manual_seed(1000 + k)
                tangent = torch.randn(unit[0, pos].shape, generator=rng, dtype=torch.float32)
                tangent = tangent / tangent.norm().clamp_min(1e-12)
                unit[0, pos] = tangent.to(device=unit.device, dtype=unit.dtype)

                logits_plus = _run_with_unit_perturbation(k, eps * unit)
                logits_minus = _run_with_unit_perturbation(k, -eps * unit)
                slot_max_err = 0.0
                for t_idx, tok in enumerate(target_ids):
                    numeric = float((logits_plus[tok].float() - logits_minus[tok].float()).item()) / (2.0 * eps)
                    analytic = float((grads_by_slot[k][t_idx].float() * unit.float()).sum().item())
                    slot_max_err = max(slot_max_err, abs(numeric - analytic))
                slots[k]["finite_diff_abs_err"] = slot_max_err
                max_fd_err = max(max_fd_err, slot_max_err)
    finally:
        # Restore model state cleanly even on exceptions.
        for param, orig in zip(model.parameters(), saved_req_grad):
            param.requires_grad_(orig)
        if hasattr(model, "_activation_checkpointing"):
            model._activation_checkpointing = orig_ckpt
        model.train(was_training)

    result: dict[str, Any] = {
        "schema": "tinyarch-lab-jacobian-lens-v1",
        "lens": "jacobian_lens",
        "position": int(pos),
        "target_token_ids": target_ids,
        "num_slots": num_slots,
        "slots": slots,
    }
    if verify_finite_diff:
        result["eps"] = float(eps)
        result["max_finite_diff_abs_err"] = max_fd_err
    return result
