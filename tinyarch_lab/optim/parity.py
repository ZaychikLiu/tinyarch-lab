"""Train/inference parity metrics with margin and recurrent-state diagnostics."""

from __future__ import annotations

import contextlib
import inspect
import itertools
import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models._utils import safe_autocast_disabled


def _finite_scalar(value: Tensor) -> float | None:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else None


def _finite_report(report: dict[str, Any]) -> dict[str, Any]:
    for key, value in list(report.items()):
        if isinstance(value, float) and not math.isfinite(value):
            report[key] = None
            report["finite"] = False
    return report


def compute_logit_parity(logits_ref: Tensor, logits_cand: Tensor) -> dict[str, Any]:
    """Compare logits, including KL over reference top-k tokens and their pooled tail."""
    if logits_ref.shape != logits_cand.shape or logits_ref.ndim < 1:
        raise ValueError("Logits must have matching shapes and a vocabulary dimension")
    if logits_ref.numel() == 0 or logits_ref.shape[-1] == 0:
        raise ValueError("Logits must be nonempty")
    # Double accumulation also covers FP32 logits near the ends of their range.
    device = "cpu" if logits_ref.device.type == "mps" else logits_ref.device
    ref = logits_ref.detach().to(device=device, dtype=torch.float64)
    cand = logits_cand.detach().to(device=device, dtype=torch.float64)
    diff = ref - cand
    k = min(20, ref.shape[-1])
    indices = ref.topk(k, dim=-1).indices
    logp = ref.gather(-1, indices).log_softmax(-1)
    logq = cand.gather(-1, indices).log_softmax(-1)
    kl = (logp.exp() * (logp - logq)).sum(-1).mean().clamp_min(0)
    in_topk = torch.zeros_like(ref, dtype=torch.bool).scatter_(-1, indices, True)

    def pooled_log_probs(logits: Tensor) -> Tensor:
        logits = logits - logits.amax(-1, keepdim=True)
        selected = logits.gather(-1, indices)
        if k < logits.shape[-1]:
            tail = logits.masked_fill(in_topk, -torch.inf).logsumexp(-1, keepdim=True)
            selected = torch.cat((selected, tail), dim=-1)
        return selected.log_softmax(-1)

    pooled_p, pooled_q = pooled_log_probs(ref), pooled_log_probs(cand)
    pooled_kl = (pooled_p.exp() * (pooled_p - pooled_q)).sum(-1).mean().clamp_min(0)
    ref_mass = pooled_p[..., :k].exp().sum(-1).clamp_max(1).mean()
    cand_mass = pooled_q[..., :k].exp().sum(-1).clamp_max(1).mean()
    overlap = in_topk.gather(-1, cand.topk(k, dim=-1).indices).float().mean()
    flips = ref.argmax(-1) != cand.argmax(-1)
    best = ref.topk(min(2, ref.shape[-1]), dim=-1).values
    margins = best[..., 0] - best[..., 1] if best.shape[-1] == 2 else torch.full_like(best[..., 0], float("inf"))
    masks = {
        "<0.1": margins < 0.1,
        "0.1-0.5": (margins >= 0.1) & (margins < 0.5),
        "0.5-2.0": (margins >= 0.5) & (margins <= 2.0),
        ">2.0": margins > 2.0,
    }
    buckets = {
        name: {
            "count": int(mask.sum()),
            "top1_flip_rate": float(flips[mask].float().mean()) if bool(mask.any()) else None,
        }
        for name, mask in masks.items()
    }
    r, c = ref.reshape(-1, ref.shape[-1]), cand.reshape(-1, cand.shape[-1])

    def rescale_rows(rows):
        scale = rows.abs().amax(-1, keepdim=True)
        return rows / torch.where(scale == 0, 1.0, scale)

    r, c = rescale_rows(r), rescale_rows(c)
    cosine = F.cosine_similarity(r, c, dim=-1)
    cosine = torch.where((r.norm(dim=-1) == 0) & (c.norm(dim=-1) == 0), 1.0, cosine)
    return _finite_report(
        {
            "max_abs_diff": float(diff.abs().max()),
            "mae": float(diff.abs().mean()),
            "cosine_sim": float(cosine.mean()),
            "top20_kl": float(kl),
            "top20_plus_other_kl": float(pooled_kl),
            "ref_topk_mass": float(ref_mass),
            "cand_on_ref_topk_mass": float(cand_mass),
            "topk_overlap": float(overlap),
            "top1_flip_rate": float(flips.float().mean()),
            "margin_buckets": buckets,
            "margin_bucketed_top1_flip_rate": {key: value["top1_flip_rate"] for key, value in buckets.items()},
            "finite": bool(torch.isfinite(ref).all() & torch.isfinite(cand).all()),
        }
    )


def check_bf16_kernel_gold_parity(
    ref_fp32: Tensor,
    cand: Tensor,
    *,
    rel_avg_tol: float = 1e-4,
    rel_max_tol: float = 0.10,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare mean absolute error relative to mean reference magnitude and
    worst elementwise relative error. Both denominators have an `eps` floor.
    """
    if ref_fp32.shape != cand.shape or ref_fp32.numel() == 0:
        raise ValueError("Reference and candidate must have matching nonempty shapes")
    if not all(math.isfinite(tol) and tol >= 0 for tol in (rel_avg_tol, rel_max_tol)):
        raise ValueError("Relative tolerances must be finite and nonnegative")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    # Accumulate in double precision so a value exactly at the inclusive
    # maximum tolerance survives conversion to a Python float.
    device = "cpu" if ref_fp32.device.type == "mps" else ref_fp32.device
    ref = ref_fp32.detach().float().to(device=device, dtype=torch.float64)
    error = (ref - cand.detach().float().to(device=device, dtype=torch.float64)).abs()
    magnitude = ref.abs()
    rel_avg = _finite_scalar(error.mean() / magnitude.mean().clamp_min(eps))
    rel_max = _finite_scalar((error / magnitude.clamp_min(eps)).max())
    max_abs_diff = _finite_scalar(error.max())
    finite = rel_avg is not None and rel_max is not None and max_abs_diff is not None
    return {
        "rel_avg": rel_avg,
        "rel_max": rel_max,
        "max_abs_diff": max_abs_diff,
        "finite": finite,
        "passed": bool(
            rel_avg is not None
            and rel_max is not None
            and max_abs_diff is not None
            and rel_avg < rel_avg_tol
            and rel_max <= rel_max_tol
        ),
    }


def _logits(output):
    return output["logits"] if isinstance(output, dict) else output


def _tensor_tree(value, prefix=""):
    if isinstance(value, Tensor):
        return {prefix: value}
    if isinstance(value, dict):
        return {k: t for name, child in value.items() for k, t in _tensor_tree(child, prefix + "/" + str(name)).items()}
    if isinstance(value, (tuple, list)):
        return {
            k: t for index, child in enumerate(value) for k, t in _tensor_tree(child, prefix + "/" + str(index)).items()
        }
    return {}


def _states(output):
    if not isinstance(output, dict):
        return {}
    for key in ("final_states", "final_state", "states", "state", "recurrent_states"):
        if key in output:
            return _tensor_tree(output[key])
    return {}


def _snapshot(value):
    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    return value


@contextlib.contextmanager
def _fp32_context(model, ids):
    from .precision import disable_precision_sim

    with disable_precision_sim(model), safe_autocast_disabled(ids.device.type):
        yield


def _eval_pair(model, ids, first, second, *, preserve_precision: bool = False):
    training = [(module, module.training) for module in model.modules()]
    ctx = contextlib.nullcontext() if preserve_precision else _fp32_context(model, ids)
    try:
        model.eval()
        with torch.no_grad(), ctx:
            return _snapshot(first()), second()
    finally:
        for module, flag in training:
            module.training = flag


def check_chunk_vs_recurrent_parity(
    model,
    input_ids,
    *,
    preserve_precision: bool = False,
) -> dict[str, Any]:
    chunk, recurrent = _eval_pair(
        model,
        input_ids,
        lambda: model(input_ids, exec_mode="chunkwise"),
        lambda: model(input_ids, exec_mode="recurrent"),
        preserve_precision=preserve_precision,
    )
    result = compute_logit_parity(_logits(recurrent), _logits(chunk))
    a, b = _states(chunk), _states(recurrent)
    result["relative_final_state_drift"] = None
    if not a or not b:
        result["state_drift_available"] = False
        result["state_drift_reason"] = "Model did not expose final recurrent states"
    elif a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        result["state_drift_available"] = False
        result["state_drift_reason"] = "Final-state structures differ between execution modes"
    else:
        device = "cpu" if input_ids.device.type == "mps" else input_ids.device
        drift_sq, reference_sq = [], []
        for key in a:
            candidate = a[key].to(device=device, dtype=torch.float64)
            reference = b[key].to(device=device, dtype=torch.float64)
            drift_sq.append((candidate - reference).square().sum())
            reference_sq.append(reference.square().sum())
        numerator = float(torch.stack(drift_sq).sum())
        denominator = float(torch.stack(reference_sq).sum())
        if not math.isfinite(numerator) or not math.isfinite(denominator):
            result.update(state_drift_available=False, state_drift_reason="Nonfinite final-state norms", finite=False)
        elif denominator == 0 and numerator > 0:
            result.update(state_drift_available=False, state_drift_reason="Reference final-state norm is zero")
        else:
            result["relative_final_state_drift"] = (numerator / denominator) ** 0.5 if denominator else 0.0
            result["state_drift_available"] = True
    return result


def check_batch_invariance(
    model,
    input_ids,
    *,
    preserve_precision: bool = False,
    cu_seqlens: Tensor | None = None,
) -> dict[str, Any]:
    if input_ids.shape[0] < 1:
        raise ValueError("Batch must contain at least one example")

    if cu_seqlens is not None:
        if "cu_seqlens" not in inspect.signature(model.forward).parameters:
            raise ValueError("Model forward() does not support packed cu_seqlens")
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must be a 1-D tensor with at least two offsets")
        offsets = [int(v) for v in cu_seqlens.tolist()]
        total_len = int(input_ids.shape[1]) if input_ids.shape[0] == 1 else int(input_ids.numel())
        if offsets[0] != 0 or offsets[-1] != total_len or any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens must be strictly increasing from 0 to total sequence length")
        if input_ids.shape[0] == 1:

            def _individual_packed():
                return torch.cat(
                    [_logits(model(input_ids[:, a:b])).detach().clone() for a, b in zip(offsets, offsets[1:])],
                    dim=1,
                )

            single, batched = _eval_pair(
                model,
                input_ids,
                _individual_packed,
                lambda: _logits(model(input_ids, cu_seqlens=cu_seqlens)),
                preserve_precision=preserve_precision,
            )
            result = compute_logit_parity(single, batched)
            seg_diffs = [
                float((single[:, a:b].float() - batched[:, a:b].float()).abs().max())
                for a, b in zip(offsets, offsets[1:])
            ]
            result["worst_row"] = int(max(range(len(seg_diffs)), key=seg_diffs.__getitem__))
            result["batch_size"] = len(seg_diffs)
            result["nontrivial"] = len(seg_diffs) > 1
            result["cu_seqlens"] = offsets
            return result

        def _individual_cu():
            return torch.cat([_logits(model(row.unsqueeze(0))).detach().clone() for row in input_ids])

        single, batched = _eval_pair(
            model,
            input_ids,
            _individual_cu,
            lambda: _logits(model(input_ids, cu_seqlens=cu_seqlens)),
            preserve_precision=preserve_precision,
        )
        result = compute_logit_parity(single, batched)
        per_row = (single.float() - batched.float()).abs().flatten(1).amax(-1)
        result["worst_row"] = int(per_row.argmax())
        result["batch_size"] = input_ids.shape[0]
        result["nontrivial"] = input_ids.shape[0] > 1
        result["cu_seqlens"] = offsets
        return result

    def _individual_rows():
        return torch.cat([_logits(model(row.unsqueeze(0))).detach().clone() for row in input_ids])

    single, batched = _eval_pair(
        model,
        input_ids,
        _individual_rows,
        lambda: _logits(model(input_ids)),
        preserve_precision=preserve_precision,
    )
    result = compute_logit_parity(single, batched)
    per_row = (single.float() - batched.float()).abs().flatten(1).amax(-1)
    result["worst_row"] = int(per_row.argmax())
    result["batch_size"] = input_ids.shape[0]
    result["nontrivial"] = input_ids.shape[0] > 1
    return result


def check_varlen_batch_invariance(
    model,
    sequences: Sequence[Tensor],
    *,
    preserve_precision: bool = False,
) -> dict[str, Any]:
    """Compare packed ``cu_seqlens`` execution against unpadded individual sequences."""
    seqs = list(sequences)
    if not seqs:
        raise ValueError("sequences must be nonempty")
    if "cu_seqlens" not in inspect.signature(model.forward).parameters:
        raise ValueError("Model forward() does not support packed cu_seqlens")
    seqs_1d: list[Tensor] = []
    for seq in seqs:
        if not isinstance(seq, Tensor) or seq.dtype not in (torch.int32, torch.int64):
            raise TypeError("sequences must contain integer token tensors")
        if seq.ndim == 2 and seq.shape[0] == 1:
            seq = seq.squeeze(0)
        if seq.ndim != 1 or seq.numel() < 1:
            raise ValueError("each sequence must be a nonempty 1-D or [1, T] tensor")
        seqs_1d.append(seq)
    packed = torch.cat(seqs_1d, dim=0).unsqueeze(0)
    offsets = [0, *itertools.accumulate(int(s.numel()) for s in seqs_1d)]
    cu_seqlens = torch.tensor(offsets, dtype=torch.long, device=packed.device)

    def individual():
        return torch.cat([_logits(model(s.unsqueeze(0))).detach().clone() for s in seqs_1d], dim=1)

    single, batched = _eval_pair(
        model,
        packed,
        individual,
        lambda: _logits(model(packed, cu_seqlens=cu_seqlens)),
        preserve_precision=preserve_precision,
    )
    result = compute_logit_parity(single, batched)
    per_seq = [
        float((single[:, a:b].float() - batched[:, a:b].float()).abs().max()) for a, b in zip(offsets, offsets[1:])
    ]
    result["per_seq_max_abs_diff"] = per_seq
    result["worst_sequence"] = int(max(range(len(per_seq)), key=per_seq.__getitem__))
    result["num_sequences"] = len(seqs_1d)
    result["nontrivial"] = len(seqs_1d) > 1
    result["cu_seqlens"] = offsets
    result["invariant"] = bool(result["finite"] and result["max_abs_diff"] < 1e-5)
    return _finite_report(result)


def check_ce_kernel_divergence(
    logits: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Compare FP64 reference cross-entropy against FP32, cancellation-safe FP32, and low-precision CE."""
    from ..losses import compute_lm_loss

    if not isinstance(logits, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("logits and targets must be Tensors")
    if logits.ndim < 1 or logits.numel() == 0 or logits.shape[-1] < 2:
        raise ValueError("logits must have a nonempty vocabulary dimension >= 2")
    if targets.shape != logits.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("targets must be int64 matching logits' leading dimensions")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if not dtype.is_floating_point:
        raise ValueError("dtype must be floating point")

    dev = "cpu" if logits.device.type == "mps" else logits.device
    flat_logits = logits.detach().to(device=dev).reshape(-1, logits.shape[-1])
    flat_targets = targets.detach().to(device=dev).reshape(-1)
    valid = flat_targets != ignore_index
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("At least one non-ignored target is required")

    with torch.inference_mode(False), torch.enable_grad():
        z64 = flat_logits.double().clone().requires_grad_(True)
        loss_64 = F.cross_entropy(z64, flat_targets, ignore_index=ignore_index, reduction="mean")
        (grad_64,) = torch.autograd.grad(loss_64, z64)
        tok_64 = F.cross_entropy(z64.detach(), flat_targets, ignore_index=ignore_index, reduction="none")[valid]

        z32 = flat_logits.float().clone().requires_grad_(True)
        loss_32 = F.cross_entropy(z32, flat_targets, ignore_index=ignore_index, reduction="mean")
        (grad_32,) = torch.autograd.grad(loss_32, z32)
        tok_32 = F.cross_entropy(z32.detach(), flat_targets, ignore_index=ignore_index, reduction="none")[valid]

        z_stable = flat_logits.float().clone().requires_grad_(True)
        loss_stable = compute_lm_loss(
            z_stable,
            flat_targets,
            mode="cross_entropy",
            ignore_index=ignore_index,
            reduction="mean",
            stable_cancellation=True,
        )
        (grad_stable,) = torch.autograd.grad(loss_stable, z_stable)

        z_lowp = flat_logits.to(dtype).float().clone().requires_grad_(True)
        loss_lowp = F.cross_entropy(z_lowp, flat_targets, ignore_index=ignore_index, reduction="mean")
        (grad_lowp,) = torch.autograd.grad(loss_lowp, z_lowp)
        tok_lowp = F.cross_entropy(z_lowp.detach(), flat_targets, ignore_index=ignore_index, reduction="none")[valid]

    l64 = _finite_scalar(loss_64.detach())
    l32 = _finite_scalar(loss_32.detach())
    ls = _finite_scalar(loss_stable.detach())
    llp = _finite_scalar(loss_lowp.detach())
    finite = all(v is not None for v in (l64, l32, ls, llp)) and bool(
        torch.isfinite(grad_64).all()
        and torch.isfinite(grad_32).all()
        and torch.isfinite(grad_stable).all()
        and torch.isfinite(grad_lowp).all()
    )
    fp32_tok_diff = _finite_scalar((tok_32.double() - tok_64).abs().max())
    lowp_tok_diff = _finite_scalar((tok_lowp.double() - tok_64).abs().max())
    fp32_grad_diff = _finite_scalar((grad_32.double() - grad_64).abs().max())
    stable_grad_diff = _finite_scalar((grad_stable.double() - grad_64).abs().max())
    lowp_grad_diff = _finite_scalar((grad_lowp.double() - grad_64).abs().max())
    return _finite_report(
        {
            "finite": finite,
            "valid_positions": n_valid,
            "dtype": str(dtype).replace("torch.", ""),
            "fp64_loss": l64,
            "fp32_loss": l32,
            "stable_loss": ls,
            "lowp_loss": llp,
            "fp32_vs_fp64_loss_abs_diff": abs(l32 - l64) if (finite and l32 is not None and l64 is not None) else None,
            "stable_vs_fp64_loss_abs_diff": abs(ls - l64) if (finite and ls is not None and l64 is not None) else None,
            "lowp_vs_fp64_loss_abs_diff": abs(llp - l64) if (finite and llp is not None and l64 is not None) else None,
            "fp32_vs_fp64_token_max_abs_diff": fp32_tok_diff,
            "lowp_vs_fp64_token_max_abs_diff": lowp_tok_diff,
            "fp32_vs_fp64_grad_max_abs_diff": fp32_grad_diff,
            "stable_vs_fp64_grad_max_abs_diff": stable_grad_diff,
            "lowp_vs_fp64_grad_max_abs_diff": lowp_grad_diff,
            "max_abs_diff": max(v for v in (fp32_tok_diff, lowp_tok_diff) if v is not None) if finite else None,
        }
    )


def check_merge_parity(
    base_model,
    merged_model,
    input_ids: Tensor,
    *,
    preserve_precision: bool = False,
) -> dict[str, Any]:
    """Compare forward logits between an unmerged/base model and a merged model."""
    base_training = [(m, m.training) for m in base_model.modules()]
    merged_training = [(m, m.training) for m in merged_model.modules()]
    try:
        base_model.eval()
        merged_model.eval()
        base_ctx = contextlib.nullcontext() if preserve_precision else _fp32_context(base_model, input_ids)
        merged_ctx = contextlib.nullcontext() if preserve_precision else _fp32_context(merged_model, input_ids)
        with torch.no_grad():
            with base_ctx:
                base_logits = _logits(base_model(input_ids)).detach().clone()
            with merged_ctx:
                merged_logits = _logits(merged_model(input_ids)).detach().clone()
    finally:
        for m, flag in base_training:
            m.training = flag
        for m, flag in merged_training:
            m.training = flag
    result = compute_logit_parity(base_logits, merged_logits)
    result["parity_ok"] = bool(result["finite"] and result["max_abs_diff"] < 1e-4)
    return _finite_report(result)


def run_parity_suite(model, input_ids) -> dict[str, Any]:
    from tinyarch_lab.models.mixers.linear import LINEAR_MIXER_TYPES

    from .precision import measure_precision_distortion

    config = getattr(model, "config", getattr(model, "cfg", None))
    mixers = config.resolved_layer_mixers() if config is not None and hasattr(config, "resolved_layer_mixers") else ()
    applicable = bool(set(LINEAR_MIXER_TYPES).intersection(mixers)) or getattr(config, "family", "") in (
        "linear",
        "hybrid",
    )
    return {
        "chunk_vs_recurrent": check_chunk_vs_recurrent_parity(model, input_ids)
        if applicable
        else {"skipped": True, "reason": "No linear/recurrent mixer configured"},
        "batch_invariance": check_batch_invariance(model, input_ids),
        "precision": {
            mode: _finite_report(metrics) for mode, metrics in measure_precision_distortion(model, input_ids).items()
        },
    }


def check_doc_boundary_isolation(model, doc_a: Tensor, doc_b: Tensor) -> dict[str, Any]:
    """Verify packed ``cu_seqlens`` execution isolates documents across boundaries.

    Compares ``model(cat([doc_a, doc_b]), cu_seqlens=[0, Ta, Ta+Tb])`` against
    standalone ``model(doc_a)`` and ``model(doc_b)``, and measures naive
    unpacked concatenation cross-document leakage as a control reference.
    """
    if not isinstance(doc_a, Tensor) or not isinstance(doc_b, Tensor):
        raise TypeError("doc_a and doc_b must be Tensors")
    if doc_a.dtype not in (torch.int32, torch.int64) or doc_b.dtype not in (torch.int32, torch.int64):
        raise TypeError("doc_a and doc_b must contain integer token IDs")
    a = doc_a.unsqueeze(0) if doc_a.ndim == 1 else doc_a
    b = doc_b.unsqueeze(0) if doc_b.ndim == 1 else doc_b
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0] or a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError("doc_a and doc_b must be nonempty 1-D or matching-batch 2-D token tensors")
    if "cu_seqlens" not in inspect.signature(model.forward).parameters:
        raise ValueError("Model forward() does not support packed cu_seqlens boundaries")

    len_a = a.shape[1]
    combined = torch.cat((a, b), dim=1)
    cu_seqlens = torch.tensor([0, len_a, len_a + b.shape[1]], dtype=torch.long, device=a.device)

    training = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad(), _fp32_context(model, a):
            alone_a = _logits(model(a)).detach().clone()
            alone_b = _logits(model(b)).detach().clone()
            packed = _logits(model(combined, cu_seqlens=cu_seqlens)).detach().clone()
            unpacked = _logits(model(combined))
    finally:
        for module, flag in training:
            module.training = flag

    packed_a = packed[:, :len_a]
    packed_b = packed[:, len_a:]
    naive_b = unpacked[:, len_a:]

    parity_a = compute_logit_parity(alone_a, packed_a)
    parity_b = compute_logit_parity(alone_b, packed_b)
    naive_leak = float((alone_b.float() - naive_b.float()).abs().max())
    isolated = (
        parity_a["finite"]
        and parity_b["finite"]
        and parity_a["max_abs_diff"] < 1e-5
        and parity_b["max_abs_diff"] < 1e-5
    )
    return _finite_report(
        {
            "finite": parity_a["finite"] and parity_b["finite"] and math.isfinite(naive_leak),
            "isolated": isolated,
            "doc_a_parity": parity_a,
            "doc_b_parity": parity_b,
            "doc_a_max_abs_diff": parity_a["max_abs_diff"],
            "doc_b_max_abs_diff": parity_b["max_abs_diff"],
            "naive_concat_leak_max_abs_diff": naive_leak,
            "naive_leaks": naive_leak > 1e-6 if math.isfinite(naive_leak) else None,
            "cu_seqlens": [0, int(len_a), int(len_a + b.shape[1])],
        }
    )


def _bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def check_bitwise_and_reduction_invariance(
    model,
    input_ids: Tensor,
    targets: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Check repeated-run bitwise determinism, microbatch reduction invariance, and dtype parity."""
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError("input_ids must be a nonempty 2-D tensor")
    if targets is not None and targets.shape != input_ids.shape:
        raise ValueError("targets must match input_ids shape")

    training = [(module, module.training) for module in model.modules()]
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        model.eval()
        with torch.no_grad(), _fp32_context(model, input_ids):
            logits_1 = _logits(model(input_ids)).detach().clone()
            logits_2 = _logits(model(input_ids)).detach().clone()
            with torch.autocast(device_type=input_ids.device.type, dtype=dtype):
                lowp_logits = _logits(model(input_ids)).detach().clone()

            batch_size = input_ids.shape[0]
            batch_reduction_max_abs_diff: float | None = 0.0
            batch_reduction_bitwise = True
            batch_rows_finite = True
            if batch_size >= 2:
                rows = [_logits(model(row.unsqueeze(0))).detach().clone() for row in input_ids]
                batch_rows_finite = bool(torch.stack([torch.isfinite(row).all() for row in rows]).all())
                row_shapes_match = all(row.shape == logits_1[:1].shape for row in rows)
                batch_reduction_max_abs_diff = None
                batch_reduction_bitwise = False
                if row_shapes_match:
                    per_item = torch.cat(rows)
                    batch_reduction_max_abs_diff = float((logits_1.float() - per_item.float()).abs().max())
                    batch_reduction_bitwise = all(row.dtype == logits_1.dtype for row in rows) and _bitwise_equal(
                        logits_1, per_item
                    )

        bitwise_identical = bool(_bitwise_equal(logits_1, logits_2))
        repeat_max_abs_diff = (
            float((logits_1.float() - logits_2.float()).abs().max()) if logits_1.shape == logits_2.shape else None
        )
        dtype_parity = compute_logit_parity(logits_1, lowp_logits)

        grads_finite = True
        grad_bitwise_identical = None
        grad_repeat_max_abs_diff = None
        grad_reduction_max_abs_diff = None
        loss_reduction_max_abs_diff = None
        if targets is not None and trainable:

            def run_grads(ids_arg: Tensor, tgt_arg: Tensor):
                out = model(ids_arg, targets=tgt_arg)
                loss = (
                    out["loss"]
                    if isinstance(out, dict) and out.get("loss") is not None
                    else F.cross_entropy(
                        _logits(out).float().reshape(-1, _logits(out).shape[-1]),
                        tgt_arg.reshape(-1),
                    )
                )
                grads = torch.autograd.grad(loss, trainable, allow_unused=True)
                return _snapshot(loss), _snapshot(grads)

            with torch.inference_mode(False), torch.enable_grad(), _fp32_context(model, input_ids):
                loss_1, grads_1 = run_grads(input_ids, targets)
                loss_2, grads_2 = run_grads(input_ids, targets)
                grads_finite = bool(
                    torch.stack(
                        [
                            torch.isfinite(tensor).all().to(input_ids.device)
                            for tensor in (loss_1, loss_2, *grads_1, *grads_2)
                            if tensor is not None
                        ]
                    ).all()
                )
                diffs = [
                    (g1.float() - g2.float()).abs().max().to(input_ids.device)
                    for g1, g2 in zip(grads_1, grads_2)
                    if g1 is not None and g2 is not None
                ]
                grad_repeat_max_abs_diff = float(torch.stack(diffs).max()) if diffs else 0.0
                grad_bitwise_identical = all(
                    (g1 is None and g2 is None) or (g1 is not None and g2 is not None and _bitwise_equal(g1, g2))
                    for g1, g2 in zip(grads_1, grads_2)
                )
                if batch_size >= 2:
                    micro_losses = []
                    micro_weights = []
                    acc_grads = [torch.zeros_like(p, dtype=torch.float32) for p in trainable]
                    valid_counts = targets.ne(-100).sum(dim=1).tolist()
                    total_valid = sum(valid_counts)
                    for i in range(batch_size):
                        t_i = targets[i : i + 1]
                        valid_i = valid_counts[i]
                        if valid_i == 0:
                            continue
                        l_i, g_i = run_grads(input_ids[i : i + 1], t_i)
                        weight = valid_i / max(1, total_valid)
                        micro_losses.append(l_i * weight)
                        micro_weights.append(valid_i)
                        for idx, g in enumerate(g_i):
                            if g is not None:
                                acc_grads[idx] += g.float() * weight
                    if micro_weights:
                        loss_reduction_max_abs_diff = float((loss_1 - torch.stack(micro_losses).sum()).abs())
                        diffs = [
                            (g1.float() - ag).abs().max().to(input_ids.device)
                            for g1, ag in zip(grads_1, acc_grads)
                            if g1 is not None
                        ]
                        grad_reduction_max_abs_diff = float(torch.stack(diffs).max()) if diffs else 0.0
    finally:
        for module, flag in training:
            module.training = flag

    return _finite_report(
        {
            "finite": dtype_parity["finite"]
            and bool(torch.isfinite(logits_2).all())
            and batch_rows_finite
            and grads_finite,
            "bitwise_identical": bitwise_identical,
            "repeat_max_abs_diff": repeat_max_abs_diff,
            "batch_reduction_tested": input_ids.shape[0] >= 2,
            "batch_reduction_bitwise_identical": batch_reduction_bitwise,
            "batch_reduction_max_abs_diff": batch_reduction_max_abs_diff,
            "dtype": str(dtype).replace("torch.", ""),
            "dtype_parity": dtype_parity,
            "dtype_max_abs_diff": dtype_parity["max_abs_diff"],
            "grad_bitwise_identical": grad_bitwise_identical,
            "grad_repeat_max_abs_diff": grad_repeat_max_abs_diff,
            "loss_reduction_max_abs_diff": loss_reduction_max_abs_diff,
            "grad_reduction_max_abs_diff": grad_reduction_max_abs_diff,
        }
    )
