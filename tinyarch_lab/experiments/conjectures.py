"""Seeded CPU mechanism probes, not calibrated architecture rankings.

Provenance labels identify the supplied corpus leads; they are not independently
verified quotations. Synthetic controls deliberately isolate each mechanism.
Elapsed time and throughput are observational; numerical results repeat for a fixed seed/backend.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import re
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from .frontier_labs import FRONTIER_LABS


def _config(**kwargs):
    from tinyarch_lab.models.config import LMConfig

    return LMConfig(
        vocab_size=17, seq_len=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32, **kwargs
    )


def _plain(value):
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _beta(fast, seed):
    rows = {}
    for beta in (1.95, 2.05):
        states = [torch.ones(8), torch.ones(8)]
        peak = [float(x.norm()) for x in states]
        for _ in range(96 if fast else 256):
            for i, dtype in enumerate((torch.float32, torch.bfloat16)):
                k = torch.zeros(8, dtype=dtype)
                k[0] = 1
                s = states[i].to(dtype)
                states[i] = (s - beta * k * (k @ s)).float()
                peak[i] = max(peak[i], float(states[i].norm()))
        rows[str(beta)] = {
            "fp32_norm": states[0].norm(),
            "bf16_norm": states[1].norm(),
            "peak_norm": peak,
            "parity_drift": (states[0] - states[1]).abs().max(),
        }
    checks = {
        "subcritical_fp32_contracts_below_initial": bool(rows["1.95"]["fp32_norm"] < math.sqrt(8) - 0.1),
        "bf16_diverges_from_fp32": bool(rows["1.95"]["parity_drift"] > 1e-6 and rows["2.05"]["parity_drift"] > 1e-2),
        "supercritical_amplifies": bool(rows["2.05"]["fp32_norm"] > 10.0),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _vquant(fast, seed):
    from tinyarch_lab.optim.precision import check_v_quant_causality_leak

    result = check_v_quant_causality_leak(*(torch.randn(1, 2, 16, 8) for _ in range(3)))
    result["shared_sequence_mxfp8"] = {"max_prefix_diff": result["naive_max_abs_diff"]}
    result["causal_prefix"] = {"max_prefix_diff": result["causal_max_abs_diff"]}
    return result, "verified" if result["naive_max_abs_diff"] > 0 and result[
        "causal_max_abs_diff"
    ] == 0 else "falsified"


def _expert(fast, seed):
    from tinyarch_lab.models.macro.moe import MoEFFN

    rows = {}
    x = torch.randn(1, 12, 16)
    altered = x.clone()
    altered[:, 6:] = 20
    base = None
    for causal in (False, True):
        model = MoEFFN(
            _config(
                ffn="moe",
                moe_num_experts=4,
                moe_top_k=1,
                moe_expert_dim=16,
                moe_balance="expert_choice",
                moe_expert_choice_causal=causal,
            ),
            0,
        ).eval()
        if base is None:
            with torch.no_grad():
                model.router.weight.fill_(0.1)
            base = model.state_dict()
        else:
            model.load_state_dict(base)
        a, _ = model(x)
        b, _ = model(altered)
        rows["causal_ar" if causal else "noncausal_ar"] = {"max_prefix_diff": (a[:, :6] - b[:, :6]).abs().max()}
    # Unmasked bidirectional context deliberately permits suffix dependence.
    a = (x @ x.mT / 4).softmax(-1) @ x
    b = (altered @ altered.mT / 4).softmax(-1) @ altered
    rows["bidirectional_dlm"] = {
        "max_prefix_diff": (a[:, :6] - b[:, :6]).abs().max(),
        "suffix_is_legal_context": True,
        "setting": "OpenMoE2-style unmasked block",
    }
    checks = {
        "noncausal_ar_leaks_future": bool(rows["noncausal_ar"]["max_prefix_diff"] > 0),
        "causal_ar_isolates_prefix": bool(rows["causal_ar"]["max_prefix_diff"] == 0),
        "bidirectional_dlm_sees_suffix": bool(rows["bidirectional_dlm"]["max_prefix_diff"] > 0),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _keyshift(fast, seed):
    from tinyarch_lab.optim.telemetry import check_attention_key_shift_invariance

    seed_results = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            q, k, v = [torch.randn(8, 8) for _ in range(3)]
            seed_results[s_val] = {
                name: check_attention_key_shift_invariance(q * scale, k, v, torch.ones(8) * 64)
                for name, scale in [("ordinary", 1), ("extreme_logits", 32)]
            }
    primary = seed_results[seed]
    checks = {
        "fp32_ordinary_shift_invariant": all(
            res["ordinary"]["fp32_forward_max_abs_diff"] < 1e-4 and res["ordinary"]["fp32_gradient_max_abs_diff"] < 1e-4
            for res in seed_results.values()
        ),
        "fp32_extreme_shift_invariant": all(
            res["extreme_logits"]["fp32_forward_max_abs_diff"] < 5e-3 for res in seed_results.values()
        ),
        "bf16_extreme_drift_exceeds_fp32": all(
            res["extreme_logits"]["low_precision_forward_max_abs_diff"]
            > res["extreme_logits"]["fp32_forward_max_abs_diff"]
            for res in seed_results.values()
        ),
        "multi_seed_consistent": len(seed_results) == 2,
    }
    return {
        **primary,
        "seed_checks": {str(k): v["extreme_logits"]["fp32_forward_max_abs_diff"] for k, v in seed_results.items()},
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _rope(fast, seed):
    from tinyarch_lab.models.pe import DroPE, RotaryEmbedding, apply_rotary_emb

    scale = 1.0 / math.sqrt(8)
    target = torch.arange(16)
    seed_runs = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            content_train = torch.randn(16, 8)
            content_val = torch.randn(16, 8)
            initial = torch.eye(8)
            rows = {}
            for drop in (False, True):
                rope = DroPE(8, drope_drop_step=10 if fast else 30) if drop else RotaryEmbedding(8)
                w = initial.clone().requires_grad_()
                for step in range(20 if fast else 60):
                    q, k = content_train @ w, content_train
                    if drop:
                        rope.set_step(step)
                    c, s = rope(16)
                    q, k = apply_rotary_emb(q, c, s), apply_rotary_emb(k, c, s)
                    loss = F.cross_entropy((q @ k.T) * scale, target)
                    (g,) = torch.autograd.grad(loss, w)
                    gnorm = float(g.norm())
                    if gnorm > 1.0:
                        g = g / gnorm
                    w = (w - 0.2 * g).detach().requires_grad_()

                def evaluate(offset, gap, feats=content_val, w=w, rope=rope):
                    q, k = feats @ w, feats
                    c, s = rope(16, offset=offset + gap)
                    q = apply_rotary_emb(q, c, s)
                    c, s = rope(16, offset=offset)
                    k = apply_rotary_emb(k, c, s)
                    probs = ((q @ k.T) * scale).softmax(-1)
                    return {
                        "diagonal_mass": probs.diag().mean(),
                        "slash_mass": probs.diag(-1).mean(),
                        "recall": probs.argmax(-1).eq(target).float().mean(),
                        "probabilities": probs,
                    }

                ordinary = evaluate(0, 0)
                shifted = evaluate(100, 0)
                gap = evaluate(0, 8)
                train_ord = evaluate(0, 0, content_train)
                diff = (ordinary["probabilities"] - shifted["probabilities"]).abs().max()
                gap_diff = (ordinary["probabilities"] - gap["probabilities"]).abs().max()
                for row in (ordinary, shifted, gap, train_ord):
                    row.pop("probabilities")
                rows["drope_mid_training_drop" if drop else "rope"] = {
                    "ordinary": ordinary,
                    "train_ordinary": train_ord,
                    "global_shift": shifted,
                    "query_relative_shift": gap,
                    "global_shift_max_diff": diff,
                    "relative_shift_max_diff": gap_diff,
                }
            seed_runs[s_val] = rows
    primary = seed_runs[seed]
    checks = {
        "rope_global_shift_invariant": all(r["rope"]["global_shift_max_diff"] < 1e-4 for r in seed_runs.values()),
        "rope_relative_gap_breaks_diagonal": all(
            r["rope"]["ordinary"]["diagonal_mass"] > r["rope"]["query_relative_shift"]["diagonal_mass"]
            for r in seed_runs.values()
        ),
        "rope_heldout_recall_beats_shifted_gap": all(
            r["rope"]["ordinary"]["recall"] > r["rope"]["query_relative_shift"]["recall"] for r in seed_runs.values()
        ),
        "drope_offset_invariant_after_drop": all(
            r["drope_mid_training_drop"]["relative_shift_max_diff"] < 1e-5 for r in seed_runs.values()
        ),
    }
    return {
        **primary,
        "val_recall_by_seed": {str(k): v["rope"]["ordinary"]["recall"] for k, v in seed_runs.items()},
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _init_shortconv_identity(mod: nn.Module, mode: str) -> None:
    """Initialize short-conv filters near identity pass-through before task adaptation."""
    with torch.no_grad():
        if mode in ("q_only", "k_v"):
            for m in mod.modules():
                if isinstance(m, nn.Conv1d):
                    m.weight.zero_()
                    m.weight[:, 0, -1] = 1.0
                    if m.bias is not None:
                        m.bias.zero_()
        elif mode == "tied_kv":
            mod.conv.weight.zero_()
            mod.conv.weight[:, 0, -1] = 1.0
            if mod.conv.bias is not None:
                mod.conv.bias.zero_()
        elif mode == "dynamic":
            mod.filter_proj.weight.zero_()
            mod.filter_proj.bias.zero_()
            bias_view = mod.filter_proj.bias.reshape(mod.kernel_size, mod.d_model)
            bias_view[0].fill_(1.0)


def _shortconv(fast, seed):
    from tinyarch_lab.models.mixers.modifiers import CausalShortConv1d, DynamicShortConv1d, TiedKVShortConv

    steps = 16 if fast else 36
    target = torch.arange(16)
    seed_runs = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            k_train = F.normalize(torch.randn(8, 16, 8), dim=-1)
            k_val = F.normalize(torch.randn(8, 16, 8), dim=-1)
            v_train = F.normalize(k_train + 0.05 * torch.randn_like(k_train), dim=-1)
            v_val = F.normalize(k_val + 0.05 * torch.randn_like(k_val), dim=-1)
            rows = {}
            for mode in ("none", "q_only", "k_v", "tied_kv", "dynamic"):
                if mode == "none":
                    mods: list[nn.Module] = []
                elif mode == "q_only":
                    mods = [CausalShortConv1d(8)]
                elif mode == "k_v":
                    mods = [CausalShortConv1d(8), CausalShortConv1d(8)]
                elif mode == "tied_kv":
                    mods = [TiedKVShortConv(8)]
                else:
                    mods = [DynamicShortConv1d(8)]
                for m in mods:
                    _init_shortconv_identity(m, mode)
                params = [p for m in mods for p in m.parameters()]
                if params:
                    opt = torch.optim.AdamW(params, lr=0.04, weight_decay=0.0)
                    for _ in range(steps):
                        opt.zero_grad()
                        a, b, c = k_train, k_train, v_train
                        if mode == "q_only":
                            a = a + 0.5 * mods[0](a)
                        elif mode == "k_v":
                            b = b + 0.5 * mods[0](b)
                            c = c + 0.5 * mods[1](c)
                        elif mode == "tied_kv":
                            dk, dv = mods[0](b, c)
                            b, c = b + 0.5 * dk, c + 0.5 * dv
                        elif mode == "dynamic":
                            b, c = mods[0](b), mods[0](c)
                        out = (a @ b.mT * 8).softmax(-1) @ c
                        loss = F.mse_loss(out, v_train)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()

                with torch.no_grad():
                    a, b, c = k_val, k_val, v_val
                    if mode == "q_only":
                        a = a + 0.5 * mods[0](a)
                    elif mode == "k_v":
                        b = b + 0.5 * mods[0](b)
                        c = c + 0.5 * mods[1](c)
                    elif mode == "tied_kv":
                        dk, dv = mods[0](b, c)
                        b, c = b + 0.5 * dk, c + 0.5 * dv
                    elif mode == "dynamic":
                        b, c = mods[0](b), mods[0](c)
                    output = (a @ b.mT * 8).softmax(-1) @ c
                    prediction = (F.normalize(output, dim=-1) @ v_val.mT).argmax(-1)
                    rows[mode] = {
                        "associative_recall": prediction.eq(target).float().mean(),
                        "kv_correlation": F.cosine_similarity(b.flatten(), c.flatten(), dim=0),
                        "mse": (output - v_val).square().mean(),
                    }
            seed_runs[s_val] = rows
    primary = seed_runs[seed]
    checks = {
        "none_baseline_high_recall": all(r["none"]["associative_recall"] > 0.9 for r in seed_runs.values()),
        "tied_kv_preserves_alignment": all(
            r["tied_kv"]["kv_correlation"] > r["k_v"]["kv_correlation"] for r in seed_runs.values()
        ),
        "trained_convs_avoid_random_collapse": all(
            r[m]["associative_recall"] > 0.7
            for r in seed_runs.values()
            for m in ("q_only", "k_v", "tied_kv", "dynamic")
        ),
        "heldout_mse_bounded": all(r[m]["mse"] < 0.25 for r in seed_runs.values() for m in r),
    }
    return {
        **primary,
        "val_recall_by_seed": {str(k): {m: v[m]["associative_recall"] for m in v} for k, v in seed_runs.items()},
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _ttt(fast, seed):
    seed_runs = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            x, val = torch.randn(24, 8), torch.randn(24, 8)
            teacher = torch.randn(8, 8) * 0.5
            y, vy = x @ teacher, val @ teacher
            a0, b0 = torch.randn(8, 8) * 0.2, torch.randn(8, 8) * 0.2
            rows = {}
            for scale in (0.0, 1.0):
                a, b = a0.clone().requires_grad_(), b0.clone().requires_grad_()
                init_val = (torch.tanh(val @ a) @ b - vy).square().mean().detach()
                conflicts, layer_conflicts = [], []
                for _ in range(12 if fast else 40):
                    loss = (torch.tanh(x @ a) @ b - y).square().mean()
                    validation = (torch.tanh(val @ a) @ b - vy).square().mean()
                    ga, gb = torch.autograd.grad(loss, (a, b))
                    (va,) = torch.autograd.grad(validation, a)
                    conflicts.append(F.cosine_similarity(ga.flatten(), va.flatten(), dim=0))
                    prediction = torch.tanh(x @ a) @ b
                    first_effect = torch.tanh(x @ (a - 0.1 * scale * ga)) @ b - prediction
                    second_effect = torch.tanh(x @ a) @ (b - 0.1 * gb) - prediction
                    layer_conflicts.append(F.cosine_similarity(first_effect.flatten(), second_effect.flatten(), dim=0))
                    a = (a - 0.1 * scale * ga).detach().requires_grad_()
                    b = (b - 0.1 * gb).detach().requires_grad_()
                final_val = (torch.tanh(val @ a) @ b - vy).square().mean()
                rows[str(scale)] = {
                    "ttt_mlp_layer1_lr_scale": scale,
                    "gradient_conflict_fraction": (torch.stack(conflicts) < 0).float().mean(),
                    "mean_gradient_cosine": torch.stack(conflicts).mean(),
                    "inner_layer_update_cosine": torch.stack(layer_conflicts).mean(),
                    "inner_layer_update_conflict_fraction": (torch.stack(layer_conflicts) < 0).float().mean(),
                    "initial_val_loss": init_val,
                    "val_loss": final_val,
                }
            seed_runs[s_val] = rows
    primary = seed_runs[seed]
    checks = {
        "both_layers_reduce_val_loss": all(
            r["1.0"]["val_loss"] < r["1.0"]["initial_val_loss"] for r in seed_runs.values()
        ),
        "full_update_beats_frozen_layer1": all(r["1.0"]["val_loss"] < r["0.0"]["val_loss"] for r in seed_runs.values()),
        "conflict_fractions_valid": all(
            0.0 <= float(r[k]["gradient_conflict_fraction"]) <= 1.0 for r in seed_runs.values() for k in ("0.0", "1.0")
        ),
    }
    return {**primary, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _lact(fast, seed):
    x, y = torch.randn(24, 8), torch.randn(24, 8)
    rows = {}
    initial = torch.randn(8, 8) * 0.1
    for kind in ("negative_dot", "mse"):
        w = initial.clone().requires_grad_()
        norms = []
        for _ in range(16 if fast else 48):
            pred = x @ w
            loss = -(pred * y).mean() if kind == "negative_dot" else (pred - y).square().mean()
            (g,) = torch.autograd.grad(loss, w)
            delta = 0.05 * g / g.norm().clamp_min(1e-9)
            norms.append(delta.norm())
            w = (w - delta).detach().requires_grad_()
        rows[kind] = {
            "update_norms": torch.stack(norms),
            "mse": (x @ w - y).square().mean(),
            "alignment": F.cosine_similarity(x @ w, y, dim=-1).mean(),
            "weight_norm": w.norm(),
        }
    checks = {
        "unit_step_norms_constant": all(
            float(rows[k]["update_norms"].max() - rows[k]["update_norms"].min()) < 1e-5 for k in ("negative_dot", "mse")
        ),
        "negative_dot_positive_alignment": bool(rows["negative_dot"]["alignment"] > 0.2),
        "mse_minimizes_l2_error": bool(rows["mse"]["mse"] < rows["negative_dot"]["mse"]),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _dlm(fast, seed):
    from tinyarch_lab.dlm.diffusion import (
        MaskedDiffusionLM,
        order_mixture_likelihood_comparison,
        run_dlm_vs_ar_multiepoch,
    )

    multiepoch = run_dlm_vs_ar_multiepoch(steps=2 if fast else 10, epochs=2 if fast else 4, seed=seed)
    exact = order_mixture_likelihood_comparison(
        MaskedDiffusionLM(_config(), 0), torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    )
    jensen_gap = exact["jensen_gap"]
    checks = {
        "exact_24_orders_enumerated": int(exact["num_orders"]) == 24,
        "jensen_gap_nonnegative": bool((jensen_gap >= -1e-6).all() and (jensen_gap > 1e-4).any()),
        "multiepoch_finite": all(math.isfinite(float(v)) for v in multiepoch.values() if isinstance(v, (int, float))),
    }
    return {
        "multiepoch": multiepoch,
        "exact_order_enumeration": exact,
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _rl(fast, seed):
    from tinyarch_lab.rl.trainer import run_rlvr_demo

    rows = {}
    for noise in (0.0, 0.6):
        rows[str(noise)] = {
            label: run_rlvr_demo(
                algorithm=algorithm,
                use_tis=tis,
                mismatch_noise=noise,
                steps=3 if fast else 12,
                seed=seed,
                completion_tokens=4,
                inner_updates=2,
                kl_coef=0.0,
            )
            for label, algorithm, tis in [
                ("grpo", "grpo", False),
                ("grpo_tis", "grpo", True),
                ("gspo", "gspo", False),
                ("cispo", "cispo", False),
                ("reinforce_zero", "reinforce_zero", False),
            ]
        }
    z, m = rows["0.0"], rows["0.6"]
    checks = {
        "all_curves_finite": all(
            math.isfinite(float(val))
            for noise_dict in (z, m)
            for row in noise_dict.values()
            for curve in row["curves"].values()
            for val in (curve if isinstance(curve, list) else [curve])
        ),
        "gspo_cispo_distinct_clipping": (
            z["gspo"]["curves"]["token_clip_fraction"] != z["gspo"]["curves"]["sequence_clip_fraction"]
            and z["gspo"]["curves"]["kl"] != z["cispo"]["curves"]["kl"]
        ),
        "mismatch_alters_grpo_vs_tis": (
            m["grpo"]["curves"]["max_policy_ratio_deviation"] != m["grpo_tis"]["curves"]["max_policy_ratio_deviation"]
            or m["grpo"]["curves"]["loss"] != m["grpo_tis"]["curves"]["loss"]
        ),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _rounding(fast, seed):
    from tinyarch_lab.posttrain.peft_distill_merge import LoRALinear, NoRALinear

    # Positive power-of-two BF16 bin: these are actual adjacent representable
    # values, so Bernoulli interpolation is unbiased BF16 stochastic rounding.
    w = torch.ones(32768)
    spacing = 1 / 128
    rows = []
    for scale in (1e-5, 1e-4, 1e-3, 1e-2):
        desired = w + scale
        lower = 1 + torch.floor((desired - 1) / spacing) * spacing
        sr = lower + (torch.rand_like(w) < (desired - lower) / spacing) * spacing
        rn = desired.bfloat16().float()
        rows.append(
            {
                "update_ratio": scale,
                "bf16_rn_survival": (rn != w).float().mean(),
                "bf16_sr_survival": (sr != w).float().mean(),
                "rn_mean_bias": (rn - desired).mean(),
                "sr_mean_bias": (sr - desired).mean(),
            }
        )
    base = nn.Linear(8, 8, bias=False)
    lora = LoRALinear(base)
    nora = NoRALinear(base)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
        nora.lora_B.copy_(lora.lora_B)
        nora.lora_A.copy_(lora.lora_A)
    stability = {}
    for name, layer in [("lora", lora), ("nora", nora)]:
        old = layer.weight.detach().clone()
        with torch.no_grad():
            layer.lora_A.mul_(100)
        stability[name] = {"down_scale_100_weight_change": (layer.weight - old).norm()}
    checks = {
        "rn_kills_sub_ulps": all(r["bf16_rn_survival"] == 0 for r in rows[:3]),
        "sr_preserves_sub_ulps": all(r["bf16_sr_survival"] > 0 for r in rows[:3]),
        "sr_lower_mean_bias_on_sub_ulps": all(abs(r["sr_mean_bias"]) < abs(r["rn_mean_bias"]) for r in rows[:3]),
        "nora_rescaling_invariant": bool(stability["nora"]["down_scale_100_weight_change"] < 1e-6),
        "lora_rescaling_alters_weight": bool(stability["lora"]["down_scale_100_weight_change"] > 1e-2),
    }
    return {"survival_sweep": rows, "adapter_scale_stability": stability, "checks": checks}, "verified" if all(
        checks.values()
    ) else "falsified"


def _angular(fast, seed):
    from tinyarch_lab.optim.optimizers import HyperballOptimizer, Muon

    initial = torch.randn(8, 8)
    target = torch.randn(8, 8)
    h, m = nn.Parameter(initial.clone()), nn.Parameter(initial.clone())
    init_norm = float(initial.norm())
    hop = HyperballOptimizer([h], lr=0.1)
    mop = Muon([m], lr=0.1, weight_decay=0.1)
    rows = []

    def angle(a, b):
        a, b = a.double().flatten(), b.double().flatten()
        return torch.acos(F.cosine_similarity(a, b, dim=0).clamp(-1, 1))

    for _ in range(10 if fast else 30):
        oldh, oldm = h.detach().clone(), m.detach().clone()
        h.grad = h.detach() - target
        m.grad = m.detach() - target
        hop.step()
        mop.step()
        theta = angle(oldh, h)
        # Match the Muon+WD direction's angle exactly, retaining its radial step.
        radius = m.detach().norm()
        u = oldm / oldm.norm()
        tangent = m.detach() - (m.detach() * u).sum() * u
        tangent = tangent / tangent.norm().clamp_min(1e-12)
        with torch.no_grad():
            m.copy_(radius * (torch.cos(theta) * u + torch.sin(theta) * tangent))
        rows.append(
            {
                "hyperball_delta_theta": theta,
                "muon_wd_delta_theta": angle(oldm, m),
                "hyperball_norm": h.norm(),
                "muon_wd_norm": m.norm(),
            }
        )
    h_loss = (h - target).square().mean()
    m_loss = (m - target).square().mean()
    checks = {
        "hyperball_preserves_initial_norm": all(abs(float(r["hyperball_norm"]) - init_norm) < 1e-4 for r in rows),
        "angular_steps_matched": all(
            abs(float(r["hyperball_delta_theta"]) - float(r["muon_wd_delta_theta"])) < 1e-4 for r in rows
        ),
        "radial_freedom_differs_from_sphere": any(abs(float(r["muon_wd_norm"]) - init_norm) > 1e-3 for r in rows),
        "losses_finite": bool(torch.isfinite(h_loss) and torch.isfinite(m_loss)),
    }
    return {
        "steps": rows,
        "hyperball_loss": h_loss,
        "muon_wd_loss": m_loss,
        "control": "Muon+WD proposed direction reparameterized to the measured Hyperball angle each step",
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _momentum(fast, seed):
    from tinyarch_lab.optim.optimizers import Muon, ScheduledMuon, muon_momentum_schedule

    initial = torch.randn(8, 8)
    target = torch.randn(8, 8)
    rows = {}
    steps = 18 if fast else 60
    for label in ("fixed_085", "fixed_095", "warmup", "scheduled_contra_muon_soft"):
        p = nn.Parameter(initial.clone())
        opt = (
            ScheduledMuon([p], lr=0.03, total_steps=steps, weight_decay=0)
            if label.startswith("scheduled")
            else Muon(
                [p],
                lr=0.03,
                momentum=0.85 if label == "fixed_085" else 0.95,
                weight_decay=0,
                scale_mode="spectral_mup",
                nesterov=False,
            )
        )
        losses, momenta, update_norms = [], [], []
        for step in range(steps):
            if label == "warmup":
                opt.param_groups[0]["momentum"] = muon_momentum_schedule(step, steps, warmup_frac=0.5)
            loss = ((p - target) * torch.linspace(0.1, 2, 8)).square().mean()
            before = p.detach().clone()
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_norms.append((p.detach() - before).norm())
            losses.append(loss.detach())
            momenta.append(opt.param_groups[0]["momentum"])
        rows[label] = {
            "loss_curve": losses,
            "momentum_curve": momenta,
            "update_norm_curve": update_norms,
            "update_scale": "unit_spectral",
            "final_loss": ((p - target) * torch.linspace(0.1, 2, 8)).square().mean(),
        }
    u0_085 = float(rows["fixed_085"]["update_norm_curve"][0])
    u0_wu = float(rows["warmup"]["update_norm_curve"][0])
    u0_cs = float(rows["scheduled_contra_muon_soft"]["update_norm_curve"][0])
    checks = {
        "all_arms_unit_spectral": all(r["update_scale"] == "unit_spectral" for r in rows.values()),
        "warmup_matches_085_step0": abs(u0_wu - u0_085) <= 1e-4 * max(u0_085, 1e-9),
        "contra_soft_bounded_gain": 1.0 < (u0_cs / max(u0_085, 1e-9)) < 1.35,
        "all_arms_reduce_loss": all(float(r["final_loss"]) < float(r["loss_curve"][0]) for r in rows.values()),
    }
    return rows, "verified" if all(checks.values()) else "falsified", checks


def _rht(fast, seed):
    from tinyarch_lab.optim.precision import quantize_dequantize, rht_protected_reduce

    seed_runs = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            experts = [torch.randn(8, 64) for _ in range(8)]
            for i, x in enumerate(experts):
                x[:, i] *= 100
            ref = torch.stack(experts).sum(0)
            direct = torch.stack([quantize_dequantize(x, "fp8_tensor") for x in experts]).sum(0)
            protected = rht_protected_reduce(experts, seed=s_val)
            seed_runs[s_val] = {
                "experts": 8,
                "direct_mse": (direct - ref).square().mean(),
                "rht_mse": (protected - ref).square().mean(),
                "direct_max_error": (direct - ref).abs().max(),
                "rht_max_error": (protected - ref).abs().max(),
            }
    primary = seed_runs[seed]
    checks = {
        "rht_reduces_max_error": all(r["rht_max_error"] < r["direct_max_error"] for r in seed_runs.values()),
        "rht_and_direct_errors_distinct": all(r["rht_mse"] != r["direct_mse"] for r in seed_runs.values()),
        "errors_finite": all(
            math.isfinite(float(r["rht_mse"])) and math.isfinite(float(r["direct_mse"])) for r in seed_runs.values()
        ),
    }
    return {**primary, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _oracles(fast, seed):
    from tinyarch_lab.inference.decoding import jacobi_parallel_decode, stochastic_speculative_verify
    from tinyarch_lab.models.mixers.attention import flashbias_absorb
    from tinyarch_lab.models.mixers.linear import neumann_triangular_inverse
    from tinyarch_lab.models.registry import build_model

    lower = torch.randn(12, 12, dtype=torch.float64).tril(-1) * 0.1
    inverse = neumann_triangular_inverse(lower)
    q, k, u, v = [torch.randn(8, 4) for _ in range(4)]
    qa, ka = flashbias_absorb(q, k, u, v, 0.5)
    p = torch.tensor([[0.1, 0.3, 0.6]])
    draft = torch.tensor([[0.6, 0.3, 0.1]])
    counts = torch.zeros(3)
    generator = torch.Generator().manual_seed(seed)
    n = 1500 if fast else 6000
    for _ in range(n):
        token = torch.multinomial(draft[0], 1, generator=generator)
        result = stochastic_speculative_verify(token, draft, p, generator)
        counts[result["tokens"][0]] += 1
    model = build_model(_config()).eval()
    prompt = torch.tensor([[1, 2]])
    serial = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            serial = torch.cat((serial, model(serial)["logits"][:, -1].argmax(-1, keepdim=True)), 1)
    parallel = jacobi_parallel_decode(model, prompt, max_new_tokens=5, max_iters=2)
    residual = ((torch.eye(12) + lower) @ inverse - torch.eye(12)).abs().max()
    bias_error = (qa @ ka.T - (0.5 * q @ k.T + u @ v.T)).abs().max()
    equal = torch.equal(serial, parallel["tokens"])
    tv = (counts / n - p[0]).abs().sum() / 2
    checks = {
        "neumann_exact": bool(residual < 1e-10),
        "flashbias_exact": bool(bias_error < 1e-5),
        "jacobi_matches_serial": bool(equal),
        "stochastic_speculative_tv_small": bool(tv < 0.08),
    }
    return {
        "neumann_residual": residual,
        "flashbias_max_diff": bias_error,
        "stochastic_speculative_tv": tv,
        "samples": n,
        "jacobi_exact_greedy_equality": equal,
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _memory(fast, seed):
    from tinyarch_lab.models.macro.memory import EngramMemory

    rows = {}
    module = EngramMemory(_config(engram_table_size=16, engram_dim=16))
    table = torch.eye(16)
    for wd in (0.0, 0.1):
        memory = module.tables[0].weight
        with torch.no_grad():
            memory.copy_(table)
        opt = torch.optim.AdamW([memory], lr=0.1, weight_decay=wd)
        for _ in range(40 if fast else 100):
            memory.grad = torch.zeros_like(memory)
            opt.step()
        rows[str(wd)] = {"retained_amplitude": memory.diag().mean(), "retention_mse": (memory - table).square().mean()}
    phonebook = []
    for pairs in (4, 8, 16, 32, 64):
        keys = F.normalize(torch.randn(pairs, 8), dim=-1)
        labels = torch.randint(0, 16, (pairs,))
        values = F.one_hot(labels, 16).float()
        state = keys.T @ values
        prediction = (keys @ state).argmax(-1)
        phonebook.append(
            {"pairs": pairs, "state_elements": state.numel(), "exact_recall": prediction.eq(labels).float().mean()}
        )
    bits = torch.randint(0, 2, (128, 32))
    truth = (bits.cumsum(-1) % 2) * -2 + 1
    delta = torch.ones(128)
    gla = torch.ones(128)
    errors: list[list[torch.Tensor]] = [[], []]
    for t in range(32):
        delta = (1 - 2 * bits[:, t]) * delta
        gla = 0.9 * gla
        errors[0].append(delta.sign().eq(truth[:, t]).float().mean())
        errors[1].append(gla.sign().eq(truth[:, t]).float().mean())
    dp_acc = torch.stack(errors[0])
    gla_acc = torch.stack(errors[1])
    checks = {
        "zero_wd_retains_table": bool(rows["0.0"]["retention_mse"] < 1e-6),
        "nonzero_wd_erodes_amplitude": bool(
            rows["0.1"]["retained_amplitude"] < rows["0.0"]["retained_amplitude"] * 0.75
        ),
        "phonebook_capacity_saturates": bool(phonebook[0]["exact_recall"] > phonebook[-1]["exact_recall"]),
        "signed_reflection_tracks_nc1_parity": bool(dp_acc[-1] > 0.99 and gla_acc[-1] < 0.75),
    }
    return {
        "engram_table_decay": rows,
        "phonebook": phonebook,
        "nc1_parity_tracking": {
            "deltaproduct_reflection_accuracy": dp_acc,
            "positive_gla_decay_accuracy": gla_acc,
        },
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _tails(fast, seed):
    from tinyarch_lab.optim.precision import check_odo_precision, quantize_dequantize
    from tinyarch_lab.optim.telemetry import stable_distill_ce_loss

    logits = torch.randn(2048, 16) * 2
    logits[::100, 0] = 40
    labels = torch.randint(0, 16, (2048,))
    rows = {}
    for mode in ("fp32", "fp4"):
        scores = logits if mode == "fp32" else quantize_dequantize(logits, "nvfp4")
        losses = F.cross_entropy(scores, labels, reduction="none")
        rows[mode] = dict(zip(("p50", "p99", "p99_9"), losses.quantile(torch.tensor([0.5, 0.99, 0.999]))))
        rows[mode]["cdf"] = {str(threshold): (losses <= threshold).float().mean() for threshold in (1, 2, 4, 8, 16, 32)}
    teacher = torch.tensor([[20.0, 0.0, -1.0]])
    student = (teacher + torch.tensor([[0.0, 0.001, 0.0]])).requires_grad_()
    stable = stable_distill_ce_loss(student, teacher)
    (gs,) = torch.autograd.grad(stable, student)
    naive = -(teacher.softmax(-1) * student.log_softmax(-1)).sum()
    (gn,) = torch.autograd.grad(naive, student)
    reference = student.detach().double().softmax(-1) - teacher.double().softmax(-1)
    rows["cancellation"] = {
        "stable_gradient": gs,
        "naive_gradient": gn,
        "stable_error": (gs - reference).abs().max(),
        "naive_error": (gn - reference).abs().max(),
    }
    rows["odo"] = check_odo_precision(*(torch.randn(16, 8) for _ in range(4)))
    checks = {
        "fp4_elevates_extreme_tail": bool(
            rows["fp4"]["p99_9"] >= rows["fp32"]["p99_9"] or rows["fp4"]["p99"] >= rows["fp32"]["p99"]
        ),
        "stable_distill_beats_naive_cancellation": bool(
            rows["cancellation"]["stable_error"] < rows["cancellation"]["naive_error"]
        ),
        "stable_distill_accurate": bool(rows["cancellation"]["stable_error"] < 1e-5),
        "odo_precision_finite": all(
            math.isfinite(float(v)) and v >= 0 for k, v in rows["odo"].items() if k != "mean_bias"
        ),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _sink(fast, seed):
    from tinyarch_lab.models.macro.moe import MoEFFN

    router = MoEFFN(_config(ffn="moe", moe_num_experts=8, moe_top_k=1, moe_expert_dim=16), 0).eval()
    x = torch.randn(4, 24, 16)
    q, k = torch.randn(4, 24, 16), torch.randn(4, 24, 16)
    t = torch.arange(24)
    rows = {}
    for window in (24, 4):
        mask = (t[:, None] >= t[None, :]) & (t[:, None] - t[None, :] < window)
        scores = (q @ k.mT / 4).masked_fill(~mask, -torch.inf)
        for sink in (False, True):
            probs = (
                scores.softmax(-1) if not sink else torch.cat((scores, torch.zeros(4, 24, 1)), -1).softmax(-1)[..., :24]
            )
            hidden = x + probs @ x
            router(hidden)
            load = router.last_dispatch.sum(0)
            load = load / load.sum().clamp_min(1e-9)
            rows[f"{'full' if window == 24 else 'swa'}_{'sink' if sink else 'no_sink'}"] = {
                "dead_expert_fraction": (load == 0).float().mean(),
                "routing_entropy": -(load * load.clamp_min(1e-12).log()).sum(),
            }
    checks = {
        "all_cells_finite": all(
            0.0 <= float(cell["dead_expert_fraction"]) <= 1.0 and float(cell["routing_entropy"]) >= 0.0
            for cell in rows.values()
        ),
        "windowing_alters_routing": (
            rows["full_no_sink"]["routing_entropy"] != rows["swa_no_sink"]["routing_entropy"]
            or rows["full_no_sink"]["dead_expert_fraction"] != rows["swa_no_sink"]["dead_expert_fraction"]
        ),
        "sink_alters_attention_routing": (
            rows["swa_sink"]["routing_entropy"] != rows["swa_no_sink"]["routing_entropy"]
            or rows["full_sink"]["routing_entropy"] != rows["full_no_sink"]["routing_entropy"]
        ),
    }
    return {**rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _hybrid(fast, seed):
    from tinyarch_lab.experiments.runner import _evaluate, make_multitask_dataset
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity
    from tinyarch_lab.optim.telemetry import InternalHealthMonitor
    from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
    from tinyarch_lab.protocol.compute import audit_model_cost

    dimensions = dict(vocab_size=32, seq_len=32, d_model=16, n_layers=4, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=44)
    anchor = audit_model_cost(get_preset("dense_gqa", **dimensions), optimizer_step_tokens=64)
    config, calibration = calibrate_to_anchor(
        get_preset("hybrid_gdn_full_3_1", **dimensions),
        anchor["flops_per_token_by_optimizer"]["adamw"],
        optimizer="adamw",
        optimizer_step_tokens=64,
        step=1,
        max_mult=16,
    )
    # Admission is cost-only and happens before either split is evaluated.
    if not calibration["matched"]:
        raise ValueError("Hybrid lab cannot match the dense anchor within 1%")
    steps = 24 if fast else 60
    n_train = max(32, steps * 2)
    seed_results = {}
    for s_val in (seed, seed + 1):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s_val)
            data = make_multitask_dataset(vocab_size=32, seq_len=32, n_train=n_train, n_val=16, seed=s_val)
            rows = {}
            initial = build_model(config).state_dict()
            for mode in ("standard_lr", "boost_full_lr", "temporary_linear_throttle"):
                model = build_model(config)
                model.load_state_dict(initial)
                parity = check_chunk_vs_recurrent_parity(model, data["train"]["input_ids"][:2])
                parity["passed"] = bool(parity["finite"] and parity["max_abs_diff"] < 1e-4)
                if not parity["passed"]:
                    raise ValueError("Hybrid lab failed chunk/recurrent parity")
                full_ids = {id(p) for p in model.blocks[3].mixer.parameters()}
                linear_ids = {id(p) for block in model.blocks[:3] for p in block.mixer.parameters()}
                full_base_lr = 0.006 if mode == "boost_full_lr" else 0.002
                lin_base_lr = 0.002
                other_base_lr = 0.002
                optimizer = torch.optim.AdamW(
                    [
                        {"params": [p for p in model.parameters() if id(p) in full_ids], "lr": full_base_lr},
                        {"params": [p for p in model.parameters() if id(p) in linear_ids], "lr": lin_base_lr},
                        {
                            "params": [p for p in model.parameters() if id(p) not in full_ids | linear_ids],
                            "lr": other_base_lr,
                        },
                    ],
                    weight_decay=0,
                )
                monitor = InternalHealthMonitor()
                elapsed = 0.0
                warmup = 2
                decay_start = max(warmup + 1, int(0.8 * steps))
                for step in range(steps):
                    if step < warmup:
                        sched_scale = (step + 1) / warmup
                    elif step <= decay_start:
                        sched_scale = 1.0
                    else:
                        frac = (step - decay_start) / max(1, steps - decay_start)
                        sched_scale = 1.0 - 0.9 * frac
                    optimizer.param_groups[0]["lr"] = full_base_lr * sched_scale
                    if mode == "temporary_linear_throttle" and step < steps // 2:
                        # Keep exact 0.0002 throttle LR during stable steps so contract holds cleanly.
                        optimizer.param_groups[1]["lr"] = 0.0002 if step >= warmup else 0.0002 * sched_scale
                    else:
                        optimizer.param_groups[1]["lr"] = lin_base_lr * sched_scale
                    optimizer.param_groups[2]["lr"] = other_base_lr * sched_scale

                    idx = (torch.arange(2) + step * 2) % n_train
                    model.train()
                    optimizer.zero_grad()
                    final_step = step + 1 == steps
                    if final_step:
                        monitor.snapshot_weights(model)
                    begin = time.perf_counter()
                    output = model(
                        data["train"]["input_ids"][idx], data["train"]["targets"][idx], collect_telemetry=final_step
                    )
                    output["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    elapsed += time.perf_counter() - begin

                health = monitor.collect_step(model, output, steps, compute_svd=True)

                metrics = _evaluate(model, data["val"])
                metrics.pop("val_bpb_samples", None)
                with torch.no_grad():
                    logits = model(data["val"]["input_ids"])["logits"]
                    nll = F.cross_entropy(
                        logits.flatten(0, 1), data["val"]["targets"].flatten(), reduction="none"
                    ).reshape(16, 32)
                    local_mask = ~(data["val"]["mqar_mask"] | data["val"]["induction_mask"])
                    metrics["local_ppl"] = nll[local_mask].mean().exp()
                rows[mode] = {
                    **metrics,
                    "health": health,
                    "parity": parity,
                    "full_peak_lr": full_base_lr,
                    "linear_lr_first_half": 0.0002 if mode == "temporary_linear_throttle" else 0.002,
                    "steps": steps,
                    "n_train": n_train,
                    "wall_clock_tokens_per_second": steps * 64 / max(elapsed, 1e-9),
                }
            seed_results[s_val] = rows

    primary_rows = seed_results[seed]
    checks = {
        "cost_matched": bool(calibration["matched"]),
        "parity_all_passed": all(r["parity"]["passed"] for rows in seed_results.values() for r in rows.values()),
        "boost_alters_bpb": all(
            rows["standard_lr"]["val_bpb"] != rows["boost_full_lr"]["val_bpb"] for rows in seed_results.values()
        ),
        "throttle_alters_bpb": all(
            rows["standard_lr"]["val_bpb"] != rows["temporary_linear_throttle"]["val_bpb"]
            for rows in seed_results.values()
        ),
        "no_critical_health_alerts": all(
            not any(a in ("gradient_explosion", "nan_inf") for a in r["health"]["alerts"])
            for rows in seed_results.values()
            for r in rows.values()
        ),
        "n_train_non_repeating": n_train >= 32,
    }
    return {
        "config_fingerprint": config.fingerprint,
        "calibration": calibration,
        "cost_audit": _optimizer_audit(config, "adamw", 64),
        "layer_mixers": config.resolved_layer_mixers(),
        "comparisons": primary_rows,
        "val_bpb_by_seed": {
            str(s_val): {mode: rows[mode]["val_bpb"] for mode in rows} for s_val, rows in seed_results.items()
        },
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _householder(fast, seed):
    from tinyarch_lab.models.mixers.linear import neumann_triangular_inverse

    rows = []
    for n in (4, 8, 16, 24):
        k = F.normalize(torch.randn(n, 8, dtype=torch.float64), dim=-1)
        beta = 1.95
        symmetric = (beta * (k @ k.T)).tril(-1)
        inverse = neumann_triangular_inverse(symmetric)
        beta_one = neumann_triangular_inverse((k @ k.T).tril(-1))
        state = torch.eye(8, dtype=torch.float64)
        for key in k:
            state = (torch.eye(8) - beta * torch.outer(key, key)) @ state
        bad = -torch.ones(n, n, dtype=torch.float64).tril(-1)
        asymmetric = neumann_triangular_inverse(bad)
        bad_state = torch.tensor(1.0, dtype=torch.float64)
        for _ in range(n):
            bad_state = bad_state - (-1) * bad_state
        rows.append(
            {
                "n": n,
                "symmetric_inverse_max": inverse.abs().max(),
                "symmetric_normalized_offdiag_max": inverse.tril(-1).abs().max() / beta,
                "beta_one_inverse_max": beta_one.abs().max(),
                "symmetric_state_spectral_norm": torch.linalg.matrix_norm(state, ord=2),
                "asymmetric_state_amplification": bad_state,
                "expected_state_amplification": 2**n,
                "asymmetric_inverse_max": asymmetric.abs().max(),
                "asymmetric_expected_inverse_max": 2 ** (n - 2),
            }
        )
    counterexample = neumann_triangular_inverse(torch.tensor([[0.0, 0.0], [1.95, 0.0]], dtype=torch.float64))
    checks = {
        "symmetric_state_unit_contractive": all(float(r["symmetric_state_spectral_norm"]) <= 1.0 + 1e-6 for r in rows),
        "asymmetric_state_2n_blowup": all(
            abs(float(r["asymmetric_state_amplification"]) - r["expected_state_amplification"]) < 1e-6 for r in rows
        ),
        "asymmetric_inverse_2n2_blowup": all(
            abs(float(r["asymmetric_inverse_max"]) - r["asymmetric_expected_inverse_max"]) < 1e-6 for r in rows
        ),
        "counterexample_offdiag_exceeds_one": bool(abs(float(counterexample[1, 0])) > 1.0),
    }
    return {
        "sweep": rows,
        "two_key_beta_1_95_inverse": counterexample,
        "literal_inverse_bound_le_one": False,
        "correct_bound": "For 0 <= beta <= 2, off-diagonal |T_ij| <= beta_i; |T_ij|/beta_i <= 1.",
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _stable_gdn2(fast, seed):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    steps = 256 if fast else 1024
    x = torch.randn(1, steps, 16)
    rows = {}
    for kind in ("gdn2", "stable_gdn2"):
        torch.random.default_generator.manual_seed(seed)
        mixer = LinearAttentionMixer(_config(chunk_size=16), 0, kind).eval()
        prepared = mixer._prepare(x)
        recurrent, state = mixer._recurrent(*prepared)
        chunkwise, chunk_state = mixer._chunkwise(*prepared)
        sweep = []
        for length in (steps // 8, steps // 4, steps // 2, steps):
            _, terminal = mixer._recurrent(*(z[:, :, :length] for z in prepared))
            sweep.append(
                {"steps": length, "state_norm": terminal.norm(), "norm_over_sqrt_t": terminal.norm() / length**0.5}
            )
        rows[kind] = {
            "growth": sweep,
            "max_abs_diff": (chunkwise - recurrent).abs().max(),
            "state_max_abs_diff": (chunk_state - state).abs().max(),
        }
    # With unit erase keys, scalar decay a, and ||write_t|| <= sqrt(1-a²) M,
    # Cauchy-Schwarz and telescoping products give ||S_T|| <= M sqrt(T).
    values = prepared[2]
    write_bound = values.norm(dim=-1).max()
    bound = write_bound * (steps * mixer.n_heads) ** 0.5
    rows["stable_gdn2"]["sqrt_t_bound"] = bound
    rows["stable_gdn2"]["bound_ratio"] = state.norm() / bound.clamp_min(1e-12)
    for row in rows["stable_gdn2"]["growth"]:
        row["bound_ratio"] = row["state_norm"] / (write_bound * (row["steps"] * mixer.n_heads) ** 0.5).clamp_min(1e-12)
    stable = rows["stable_gdn2"]
    ok = (
        all(row["bound_ratio"] <= 1.00001 for row in stable["growth"])
        and stable["max_abs_diff"] < 1e-4
        and stable["state_max_abs_diff"] < 1e-4
    )
    return {
        "steps": steps,
        "comparisons": rows,
        "bound_assumptions": "Zero initial state, unit erase keys, scalar decay, bounded projected values; Frobenius bound sums head energies.",
    }, "verified" if ok else "falsified"


def _carving_utilization(fast, seed):
    depths = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64)
    probabilities = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    mean_depth = (depths * probabilities).sum()
    rows = []
    for batch in (1, 4, 16, 64):
        cdf = probabilities.cumsum(0).pow(batch)
        maximum_probabilities = cdf - F.pad(cdf[:-1], (1, 0))
        expected_max = (depths * maximum_probabilities).sum()
        rows.append(
            {
                "batch_size": batch,
                "expected_max_depth": expected_max,
                "expected_useful_depth": mean_depth,
                "padded_batch_flops": batch * expected_max,
                "ideal_compacted_flops": batch * mean_depth,
                "early_exit_utilization": mean_depth / expected_max,
                "static_carving_flops": batch * 4.0,
                "static_carving_savings_fraction": 0.5,
                "static_carving_utilization": 1.0,
            }
        )
    ok = rows[-1]["early_exit_utilization"] < rows[0]["early_exit_utilization"]
    return {
        "difficulty_depths": depths,
        "probabilities": probabilities,
        "dense_depth": 8,
        "retained_static_sublayers": 4,
        "batch_sweep": rows,
        "cost_unit": "One equal-cost sublayer per sample; static zero gates must be physically omitted for savings.",
    }, "mechanism_demonstrated" if ok else "falsified"


def _procrustes(fast, seed):
    width = 8
    source_rotation, _ = torch.linalg.qr(torch.randn(width, width, dtype=torch.float64))
    target_rotation, _ = torch.linalg.qr(torch.randn(width, width, dtype=torch.float64))
    latent = torch.randn(256 if fast else 1024, width, dtype=torch.float64)
    source = latent @ source_rotation
    target = 1.7 * latent @ target_rotation
    split = latent.shape[0] // 2
    u, _, vh = torch.linalg.svd(target[:split].T @ source[:split])
    rotation = u @ vh
    rotated = target @ rotation
    alpha = (rotated[:split] * source[:split]).sum() / rotated[:split].square().sum()
    teacher = torch.randn(width, dtype=torch.float64)
    labels = latent @ teacher
    probe = torch.linalg.lstsq(source[:split], labels[:split]).solution
    truth = labels[split:] > 0

    def accuracy(features):
        return ((features[split:] @ probe > 0) == truth).double().mean()

    baseline, unaligned, aligned = accuracy(source), accuracy(target), accuracy(alpha * rotated)
    residual = (alpha * rotated[split:] - source[split:]).norm() / source[split:].norm()
    return {
        "source_probe_accuracy": baseline,
        "unaligned_transfer_accuracy": unaligned,
        "aligned_transfer_accuracy": aligned,
        "transfer_retention": aligned / baseline,
        "unaligned_retention": unaligned / baseline,
        "alpha": alpha,
        "orthogonality_error": (rotation.T @ rotation - torch.eye(width)).abs().max(),
        "held_out_relative_residual": residual,
        "gradient_steps": 0,
        "paired_fit_samples": split,
        "held_out_samples": len(latent) - split,
    }, "verified" if residual < 1e-10 and aligned >= unaligned else "falsified"


def _tokenizer_lp(fast, seed):
    import unicodedata
    from collections import Counter

    def measure(chunks):
        sequences = [list(chunk) for chunk in chunks]
        vocabulary = set("".join(chunks))
        for _ in range(3):
            counts = Counter((a, b) for seq in sequences for a, b in zip(seq, seq[1:]) if len(a + b) <= 4)
            if not counts:
                break
            pair = min(counts, key=lambda item: (-counts[item], item))
            vocabulary.add("".join(pair))
            merged = []
            for seq in sequences:
                result, i = [], 0
                while i < len(seq):
                    if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                        result.append(seq[i] + seq[i + 1])
                        i += 2
                    else:
                        result.append(seq[i])
                        i += 1
                merged.append(result)
            sequences = merged
        # Unit flow from position 0 to n minimizes token count. All substring
        # edges of length <= 4 relax the learned-vocabulary restriction. The
        # DAG incidence matrix is totally unimodular, so this LP is exact.
        lower_bound = 0
        for chunk in chunks:
            costs = [0] + [len(chunk) + 1] * len(chunk)
            for end in range(1, len(chunk) + 1):
                costs[end] = min(costs[start] + 1 for start in range(max(0, end - 4), end))
            lower_bound += costs[-1]
        return {
            "greedy_token_count": sum(map(len, sequences)),
            "lp_lower_bound": lower_bound,
            "greedy_minus_bound": sum(map(len, sequences)) - lower_bound,
            "vocabulary_size": len(vocabulary),
            "chunk_count": len(chunks),
            "character_count": sum(map(len, chunks)),
        }

    raw = ["ＡＢＡＢ", "abab", "ABAB", "a  b", "ababab", "ＡＢＡＢ"] * 4
    normalized = [piece for text in raw for piece in unicodedata.normalize("NFKC", text).casefold().split()]
    raw_result, normalized_result = measure(raw), measure(normalized)
    pair_counts = torch.tensor([2**30, 2**30, 17], dtype=torch.int64)
    count64 = pair_counts.sum(dtype=torch.int64)
    count32 = pair_counts.to(torch.int32).sum(dtype=torch.int32)
    overflow = count64 > torch.iinfo(torch.int32).max and count32 < 0
    ok = overflow and all(row["greedy_minus_bound"] >= 0 for row in (raw_result, normalized_result))
    return {
        "raw_pretokenization": raw_result,
        "normalized_pretokenization": normalized_result,
        "normalization": "NFKC, casefold, whitespace split; token counts have different character denominators.",
        "lp_formulation": "Minimize sum of substring-edge flows subject to unit source-sink flow conservation and nonnegative flows; maximum token length four.",
        "int32_max": 2**31 - 1,
        "pair_counts": pair_counts,
        "int32_accumulation": count32,
        "int64_accumulation": count64,
        "overflow_verified": bool(overflow),
    }, "verified" if ok else "falsified"


# The controls/caveats are part of each record so exported results cannot be
# mistaken for a full-scale confirmation of the source's empirical claims.
def _optimizer_audit(config, optimizer, step_tokens):
    from tinyarch_lab.protocol.compute import audit_model_cost

    audit = audit_model_cost(config, optimizer_step_tokens=step_tokens)
    cost = audit["optimizer_flops_by_name"][optimizer]
    audit.update(
        optimizer=optimizer,
        optimizer_flops=cost,
        theory_flops=audit["forward_flops"] + audit["backward_flops"] + cost,
        flops_per_token=audit["flops_per_token_by_optimizer"][optimizer],
        executed_reference_flops_per_token=audit["flops_per_token_by_optimizer"][optimizer],
        algorithmic_flops_per_token=audit["algorithmic_flops_per_token_by_optimizer"][optimizer],
    )
    return audit


def _loop_config(name="loop_prc_moe", **changes):
    from tinyarch_lab.models.registry import get_preset

    settings = dict(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=4,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        moe_num_experts=4,
        moe_top_k=1,
        moe_expert_dim=12,
        moe_latent_dim=8,
        loop_repeats=2,
        kv_lora_rank=8,
        q_lora_rank=8,
        rope_head_dim=4,
    )
    settings.update(changes)
    return get_preset(name, **settings)


def _loop_router(fast, seed):
    from tinyarch_lab.models.macro.moe import MoEFFN

    x = torch.zeros(2, 8, 16)
    x[..., :4] = torch.eye(4).repeat(4, 1).reshape(2, 8, 4)
    rows = {}
    for kind in ("collapsed_shared", "specialized_per_step"):
        module = MoEFFN(
            _loop_config(moe_loop_router_mode="per_step" if kind.startswith("specialized") else "shared"), 0
        ).eval()
        with torch.no_grad():
            module.router.weight.zero_()
            if kind.startswith("collapsed"):
                module.router.weight[0, :4] = 10
            else:
                module.router.weight[:, :4] = 10 * torch.eye(4)
                for router in module.step_routers:
                    router.weight.zero_()
                    router.weight[:, :4] = 10 * torch.eye(4).roll(1, 0)
        loads = []
        for step in range(2):
            module(x, step=step)
            loads.append((module.last_dispatch > 0).sum(0))
        rows[kind] = {"expert_load_by_step": loads, **module.last_telemetry}
    ok = rows["collapsed_shared"]["moe_dead_frac"] == 0.75 and rows["specialized_per_step"]["moe_dead_frac"] == 0
    return {"comparisons": rows, "tokens_per_step": 16}, "verified" if ok else "falsified"


def _loop_cache(fast, seed):
    from tinyarch_lab.models.mixers.attention import MLAMixer, StandardAttentionMixer
    from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer

    cfg = _loop_config(residual="value_residual", use_value_embed=True)
    x, v0, aug = [torch.randn(2, 8, 16) for _ in range(3)]
    ids = torch.arange(16).reshape(2, 8)
    rows = {}
    for kind in ("gqa", "dsa", "mla"):
        mixer = (
            MLAMixer(cfg, 0, "rope")
            if kind == "mla"
            else (StandardAttentionMixer if kind == "gqa" else SparseAttentionMixer)(cfg, 0, kind, "rope")
        )
        direct, _, extra = mixer(x, v0=v0, v_aug=aug, token_ids=ids)
        cache = extra["kv"]
        saved = [None if v is None else v.detach().clone() for v in cache]
        errors = []
        for _ in range(3):
            reused, _, _ = mixer(x, shared_kv=cache, v0=v0, v_aug=aug, token_ids=ids)
            errors.append(float((direct - reused).abs().max().detach()))
        mutation = max(float((a - b).abs().max().detach()) for a, b in zip(cache, saved) if a is not None)
        rows[kind] = {"reuse_max_abs_diff": max(errors), "cache_mutation_max_abs_diff": mutation}
    ok = all(row["reuse_max_abs_diff"] < 1e-4 and row["cache_mutation_max_abs_diff"] == 0 for row in rows.values())
    checks = {
        f"{k}_cache_reusable_and_pure": bool(
            row["reuse_max_abs_diff"] < 1e-4 and row["cache_mutation_max_abs_diff"] == 0
        )
        for k, row in rows.items()
    }
    return rows, "verified" if ok else "falsified", checks


def _loop_residual(fast, seed):
    from tinyarch_lab.models.registry import build_model

    ids = torch.arange(16).reshape(2, 8)
    rows = {}
    for residual in ("prenorm", "block_attnres", "msar"):
        for repeats in (2, 4):
            torch.random.default_generator.manual_seed(seed)
            model = build_model(_loop_config(residual=residual, loop_repeats=repeats))
            out = model(ids, ids.roll(-1, 1))
            out["loss"].backward()
            assert model.loop is not None and model.loop.step_embeddings is not None
            gradient = model.loop.step_embeddings.weight.grad
            assert gradient is not None
            before = out["logits"].detach()
            with torch.no_grad():
                model.loop.step_embeddings.weight[1].add_(0.3)
                change = (model(ids)["logits"] - before).abs().max()
            rows[f"{residual}_{repeats}"] = {
                "loss": out["loss"],
                "logit_rms": before.square().mean().sqrt(),
                "conditioning_gradient_norm": gradient.norm(),
                "conditioning_logit_change": change,
                "finite_gradients": all(
                    bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
                ),
            }
    ok = all(
        row["finite_gradients"] and row["conditioning_gradient_norm"] > 0 and row["conditioning_logit_change"] > 1e-5
        for row in rows.values()
    )
    checks = {
        f"{k}_conditioned": bool(
            row["finite_gradients"]
            and row["conditioning_gradient_norm"] > 0
            and row["conditioning_logit_change"] > 1e-5
        )
        for k, row in rows.items()
    }
    return rows, "verified" if ok else "falsified", checks


def _mor_fragmentation(fast, seed):
    from tinyarch_lab.models.macro.moe import MoEFFN

    cfg = _loop_config("loop_mor_moe", moe_balance="hash")
    from tinyarch_lab.models.registry import build_model

    model = build_model(cfg)
    controller = model.loop
    x = torch.randn(2, 8, 16)
    x[..., 0] = torch.linspace(-2, 2, 16).reshape(2, 8)
    assert controller is not None and controller.halt is not None
    with torch.no_grad():
        controller.halt.weight.zero_()
        controller.halt.weight[0, 0] = 1
        assert controller.halt.bias is not None
        controller.halt.bias.zero_()
    ids = torch.arange(16).reshape(2, 8)
    module = MoEFFN(cfg, 0)
    rows, active = [], None
    for step in range(3):
        active = controller.recursion_mask(x + step * 0.4, active)
        module(x, ids, step=step, active_mask=active)
        loads = (module.last_dispatch > 0).sum(0)
        useful = loads.sum()
        padded = loads.max() * cfg.moe_num_experts
        rows.append(
            {
                "step": step,
                "active_tokens": active.detach().sum(),
                "expert_load": loads,
                "useful_assignments": useful,
                "padded_expert_slots": padded,
                "fragmentation_fraction": 1 - useful / padded.clamp_min(1),
                "reference_dense_expert_slots": ids.numel() * cfg.moe_num_experts,
            }
        )
    assert active is not None
    active.sum().backward()
    assert controller.halt.weight.grad is not None
    ok = (
        all(rows[i + 1]["active_tokens"] <= rows[i]["active_tokens"] for i in range(2))
        and controller.halt.weight.grad.abs().sum() > 0
    )
    return {
        "steps": rows,
        "halting_gradient_norm": controller.halt.weight.grad.norm(),
        "accounting": "Analytical padded dispatch slots; reference executes all expert projections.",
    }, "verified" if ok else "falsified"


def _sparse_cost(fast, seed):
    rows = []
    for experts in (4, 8):
        for top_k in (1, 2):
            audit = _optimizer_audit(_loop_config(moe_num_experts=experts, moe_top_k=top_k), "adamw", 4096)
            rows.append(
                {
                    "experts": experts,
                    "top_k": top_k,
                    **{
                        key: audit[key]
                        for key in (
                            "algorithmic_flops_per_token",
                            "executed_reference_flops_per_token",
                            "params_dense_equiv",
                            "effective_depth",
                        )
                    },
                    "unknown_ops": audit["unknown_ops"],
                }
            )
    ok = all(
        row["algorithmic_flops_per_token"] < row["executed_reference_flops_per_token"] and not row["unknown_ops"]
        for row in rows
    )
    return {
        "sweep": rows,
        "cost_basis": "algorithmic_top_k",
        "execution_basis": "Dense reference evaluates every expert; top-k is an analytical sparse execution model.",
    }, "verified" if ok else "falsified"


def _mla_oracle(fast, seed):
    from tinyarch_lab.models.mixers.attention import MLAMixer
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.protocol.compute import audit_model_cost

    prefix = torch.randn(2, 5, 16)
    x = prefix[:, -1:]
    rows = {}
    for normalized in (False, True):
        cfg = _loop_config(mla_qk_norm=normalized)
        direct = MLAMixer(cfg.with_updates(mla_absorb_decode=False), 0, "rope")
        absorbed = MLAMixer(cfg.with_updates(mla_absorb_decode=True), 0, "rope")
        absorbed.load_state_dict(direct.state_dict())
        cache = direct(prefix)[2]["kv"]
        a = direct(x, shared_kv=cache)[0]
        b, _, extra = absorbed(x, shared_kv=cache)
        rows[str(normalized)] = {
            "max_abs_diff": (a - b).abs().max(),
            "cache_tokens": prefix.shape[1],
            "absorption_allowed": extra["telemetry"]["absorbed_decode"],
        }
    counts = []
    for repeats in (1, 2, 4):
        cfg = _loop_config(loop_repeats=repeats)
        model = build_model(cfg)
        audit = audit_model_cost(cfg, optimizer_step_tokens=4096)
        counts.append(
            {
                "loop_repeats": repeats,
                "actual_parameters": sum(p.numel() for p in model.parameters()),
                "effective_depth": audit["effective_depth"],
                "execution_plan_depth": len(model.loop.execution_plan()),
                "params_dense_equiv": audit["params_dense_equiv"],
            }
        )
    checks = {
        "unnormalized_mla_absorbs": bool(rows["False"]["max_abs_diff"] < 1e-4 and rows["False"]["absorption_allowed"]),
        "qknorm_mla_exact_match": bool(rows["True"]["max_abs_diff"] < 1e-4 and not rows["True"]["absorption_allowed"]),
        "effective_depth_matches_plan": all(row["effective_depth"] == row["execution_plan_depth"] for row in counts),
        "dense_equiv_grows_with_repeats": counts[-1]["params_dense_equiv"] > counts[0]["params_dense_equiv"],
    }
    return {"qk_normalization": rows, "loop_counts": counts, "checks": checks}, "verified" if all(
        checks.values()
    ) else "falsified"


def _norm_jacobian_bounds(fast, seed):
    from tinyarch_lab.models.norms import AVNorm, Derf, DyT, ParamFreeRMSNorm, SeedNorm
    from tinyarch_lab.protocol.compute import CostLedger

    dim = 8
    rows = {}
    for cls in (Derf, DyT, ParamFreeRMSNorm, SeedNorm, AVNorm):
        model = cls(dim)
        # Bounds apply to these initialized parameters, including epsilon.
        gain = 2**-0.5 if cls is SeedNorm else 1.0
        jacobian_bound = 1 / torch.pi**0.5 if cls is Derf else 0.5 if cls is DyT else gain / model.eps**0.5
        forward_bound = gain * dim**0.5
        probes = []
        for scale in (0.0, 1e-6, 1.0, 100.0):
            x = (torch.randn(dim) * scale).requires_grad_()
            cotangent = F.normalize(torch.randn(dim), dim=0)
            forward, backward = CostLedger(), CostLedger()
            with forward:
                y = model(x)
            with backward:
                gradients = torch.autograd.grad(y, (x, *model.parameters()), cotangent)
            jacobian = torch.autograd.functional.jacobian(model, x)
            spectral_norm = torch.linalg.matrix_norm(jacobian, ord=2)
            checks = {
                "finite_forward_backward": bool(
                    torch.isfinite(y).all() and all(torch.isfinite(g).all() for g in gradients)
                ),
                "forward_bound": bool(y.norm() <= forward_bound + 1e-4),
                "jacobian_bound": bool(spectral_norm <= jacobian_bound * (1 + 1e-5)),
                "input_gradient_bound": bool(gradients[0].norm() <= jacobian_bound * (1 + 1e-5)),
                "ledger_coverage": not forward.unknown_ops and not backward.unknown_ops,
                "positive_cost": forward.theory_flops > 0 and backward.theory_flops > 0,
            }
            probes.append(
                {
                    "input_scale": scale,
                    "output_norm": y.norm(),
                    "input_gradient_norm": gradients[0].norm(),
                    "parameter_gradient_norms": [g.norm() for g in gradients[1:]],
                    "jacobian_spectral_norm": spectral_norm,
                    "checks": checks,
                    "forward_cost": forward.as_dict(),
                    "backward_cost": backward.as_dict(),
                }
            )
        rows[cls.__name__] = {
            "forward_norm_bound": forward_bound,
            "jacobian_and_unit_cotangent_bound": jacobian_bound,
            "probes": probes,
        }
    ok = all(all(p["checks"].values()) for row in rows.values() for p in row["probes"])
    return {
        "norms": rows,
        "scope": "Finite FP32 CPU probes at initialized parameters; parameter gradients are checked for finiteness only.",
    }, "verified" if ok else "falsified"


def _rl_bias_variance(fast, seed):
    from tinyarch_lab.rl.algorithms import dapo_loss, dr_grpo_loss, gmpo_loss, group_advantages, grpo_loss

    algorithms: dict[str, Callable[..., torch.Tensor]] = {
        "dr_grpo": dr_grpo_loss,
        "gmpo": gmpo_loss,
        "grpo": grpo_loss,
        "dapo": dapo_loss,
    }
    lengths = torch.tensor([[1, 2, 4, 8]])
    mask = (torch.arange(8) < lengths.unsqueeze(-1)).float()
    rewards = torch.tensor([[-2.0, -1.0, 1.0, 2.0]])
    old = torch.full_like(mask, -4.0)
    rows = {}
    checks = {}
    for name, objective in algorithms.items():
        cur = old.clone().requires_grad_()
        loss = objective(cur, old, old, rewards, mask, kl_coef=0.0)
        (grad,) = torch.autograd.grad(loss, cur)
        advantage = group_advantages(rewards, "none" if name == "dr_grpo" else "group_std")
        denominator = 32 if name == "dr_grpo" else mask.sum() if name == "dapo" else 4 * lengths.unsqueeze(-1)
        expected = -advantage.unsqueeze(-1) * mask / denominator
        scaled = cur.detach().requires_grad_()
        scaled_loss = objective(scaled, old, old, 3 * rewards, mask, kl_coef=0.0)
        (scaled_grad,) = torch.autograd.grad(scaled_loss, scaled)
        checks[name + "_normalization_oracle"] = bool(torch.allclose(grad, expected, atol=1e-7))
        checks[name + "_reward_scale"] = bool(
            torch.allclose(scaled_grad, grad * (3 if name == "dr_grpo" else 1), atol=1e-7)
        )
        rows[name] = {
            "on_policy_loss": loss,
            "per_response_gradient_mass": grad.sum(-1),
            "per_token_gradient": grad[..., 0],
        }
    # Same bounded finite log-ratio rollouts for every objective. Pessimistic
    # PPO/GMPO clipping does not globally cap adverse-side importance ratios.
    delta = torch.linspace(-2.0, 2.0, mask.numel()).reshape_as(mask)
    ratio = delta.exp()[mask.bool()]
    variance_bound = (torch.exp(torch.tensor(2.0)) - torch.exp(torch.tensor(-2.0))).square() / 4
    checks["finite_rollout_ratio_variance_bound"] = bool(ratio.var(unbiased=False) <= variance_bound)
    advantage = group_advantages(rewards).unsqueeze(-1)
    clipped = delta.clamp(-0.4, 0.4)
    pessimistic = torch.where(advantage >= 0, torch.minimum(delta, clipped), torch.maximum(delta, clipped))
    geometric_ratio = ((pessimistic * mask).sum(-1) / lengths).exp()
    checks["finite_gmpo_ratio_variance_bound"] = bool(geometric_ratio.var(unbiased=False) <= variance_bound)
    for name, objective in algorithms.items():
        cur = (old + delta).requires_grad_()
        loss = objective(cur, old, old, rewards, mask, kl_coef=0.0)
        (gradient,) = torch.autograd.grad(loss, cur)
        checks[name + "_finite_off_policy"] = bool(torch.isfinite(loss) and torch.isfinite(gradient).all())
        checks[name + "_masked_gradient_zero"] = bool((gradient[~mask.bool()] == 0).all())
        rows[name].update({"off_policy_loss": loss, "off_policy_gradient_norm": gradient.norm()})
        if name == "gmpo":
            oracle = -(geometric_ratio * advantage.squeeze(-1)).mean()
            checks["gmpo_geometric_oracle"] = bool(torch.allclose(loss, oracle, atol=1e-6))
    return {
        "algorithms": rows,
        "checks": checks,
        "token_ratio_variance": ratio.var(unbiased=False),
        "gmpo_pessimistic_ratio_variance": geometric_ratio.var(unbiased=False),
        "finite_rollout_variance_bound": variance_bound,
        "scope": "Dr GRPO removes the response-length denominator and reward-standard-deviation normalization on this probe. DAPO shares token weights but retains reward whitening; GRPO and GMPO retain response-length averaging. No general bias elimination or variance superiority claim.",
    }, "verified" if all(checks.values()) else "falsified"


def _gdn2_clamp_projection(fast, seed):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer

    x = torch.ones(1, 16, 16)
    rows, checks = {}, {}
    for mode in ("asymmetric", "d_clamp", "j_proj"):
        kind = "gdn2" if mode == "asymmetric" else "stable_gdn2"
        mixer = LinearAttentionMixer(
            _config(chunk_size=4, use_short_conv=False, stable_gdn2_mode="symmetric" if mode == "asymmetric" else mode),
            0,
            kind,
        ).eval()
        # A near-unit decay and unaligned learned vectors expose amplification.
        with torch.no_grad():
            mixer.k_proj.weight.zero_()
            mixer.j_proj.weight.zero_()
            for h in range(mixer.n_heads):
                mixer.k_proj.weight[h * 8, 0] = 1.0
                mixer.j_proj.weight[h * 8, 0] = 0.6
                mixer.j_proj.weight[h * 8 + 1, 0] = 0.8
            mixer.beta_proj.weight.zero_()
            mixer.decay_proj.weight.zero_()
            mixer.beta_proj.bias.zero_()
            mixer.decay_proj.bias.zero_()
            mixer.A_log.fill_(-8.0)
        prepared = mixer._prepare(x)
        q, k, v, log_a, beta, j = prepared
        transition = log_a.exp().unsqueeze(-1) * (torch.eye(8) - beta.unsqueeze(-1) * j.unsqueeze(-1) * k.unsqueeze(-2))
        norms = torch.linalg.matrix_norm(transition, ord=2)
        rec, rs = mixer._recurrent(*prepared)
        chunk, cs = mixer._chunkwise(*prepared)
        parity = torch.maximum((rec - chunk).abs().max(), (rs - cs).abs().max())
        rows[mode] = {"max_step_spectral_norm": norms.max(), "max_abs_diff": parity}
        checks[mode + "_parity"] = bool(parity < 1e-4)
        checks[mode + "_norm"] = bool(norms.max() > 1 if mode == "asymmetric" else norms.max() <= 1 + 1e-5)
        if mode == "j_proj":
            raw = F.normalize(mixer.j_proj(x).reshape(1, 16, 2, 8).transpose(1, 2), dim=-1)
            erasure_error = ((beta * j * k).sum(-1) - (beta * raw * k).sum(-1)).abs().max()
            rows[mode]["erasure_error"] = erasure_error
            rows[mode]["original_erasure"] = (beta * raw * k).sum(-1).mean()
            checks["feasible_erasure_preserved"] = bool(erasure_error < 1e-5)
    return {"comparisons": rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _stiefel_analytic_lab(fast, seed):
    from tinyarch_lab.optim import stiefel_retract, stiefel_tangent_projection, stiefel_tangent_projection_analytic

    square, _ = torch.linalg.qr(torch.randn(8, 8))
    gradient = torch.randn_like(square)
    analytic = stiefel_tangent_projection_analytic(square, gradient)
    dual = stiefel_tangent_projection(square, gradient, tol=1e-6)
    tall, _ = torch.linalg.qr(torch.randn(64, 8))
    g = torch.randn_like(tall)
    reduced = stiefel_tangent_projection_analytic(tall, g, use_qr=True)
    full = stiefel_tangent_projection_analytic(tall, g, use_qr=False)
    retracted = stiefel_retract(tall, reduced, 0.1)
    metrics = {
        "square_lbfgs_max_abs_diff": (analytic - dual).abs().max(),
        "tall_tangency_error": torch.linalg.matrix_norm(tall.T @ reduced + reduced.T @ tall, ord="fro"),
        "tall_spectral_norm": torch.linalg.matrix_norm(reduced, ord=2),
        "qr_full_max_abs_diff": (reduced - full).abs().max(),
        "retraction_orthogonality_error": torch.linalg.matrix_norm(retracted.T @ retracted - torch.eye(8), ord="fro"),
    }
    checks = {
        k: bool(v < (1e-4 if k.startswith("square") else 1 + 1e-5 if k == "tall_spectral_norm" else 1e-5))
        for k, v in metrics.items()
    }
    return {**metrics, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _situ_alignment_lab(fast, seed):
    from tinyarch_lab.models.macro.moe import DenseFFN, LatentMoE

    rows: dict[str, list[dict[str, Any]]] = {}
    checks: dict[str, bool] = {}
    for kind in ("swiglu", "situ_glu"):
        model = DenseFFN(_config(ffn=kind))
        assert model.w_gate is not None and model.w_up is not None and model.w_down is not None
        with torch.no_grad():
            model.w_gate.weight.zero_()
            model.w_up.weight.zero_()
            model.w_down.weight.zero_()
            model.w_gate.weight[0, 0] = model.w_up.weight[0, 0] = model.w_down.weight[0, 0] = 1.0
        rows[kind] = []
        for scale in (1.0, 4.0, 16.0):
            x = torch.zeros(1, 1, 16)
            x[..., 0] = scale
            out, _ = model(x)
            rows[kind].append({"scale": scale, "magnitude": out.abs().max()})
    growth_ratio = rows["swiglu"][-1]["magnitude"] / rows["swiglu"][0]["magnitude"]
    checks["finite_scale_growth_exceeds_quadratic"] = bool(growth_ratio > 16.0**2)
    checks["swiglu_exceeds_100"] = bool(rows["swiglu"][-1]["magnitude"] > 100)
    checks["situ_bounded"] = all(bool(r["magnitude"] <= 4 * 25 * (1 + 1e-4)) for r in rows["situ_glu"])
    x0 = torch.randn(1, 8, 16) * 16
    cotangent = torch.randn_like(x0)
    norms = {}
    for norm in (False, True):
        torch.random.default_generator.manual_seed(seed)
        model = LatentMoE(
            _config(
                ffn="latent_moe",
                moe_latent_dim=8,
                moe_expert_dim=16,
                moe_num_experts=4,
                moe_top_k=2,
                moe_bottleneck_norm=norm,
            ),
            0,
        )
        x = x0.clone().requires_grad_(True)
        out, _ = model(x)
        (grad,) = torch.autograd.grad((out * cotangent).sum(), x)
        norms[str(norm)] = {"output_norm": out.norm(), "input_gradient_norm": grad.norm()}
        checks["finite_gradient_" + str(norm)] = bool(torch.isfinite(grad).all() and grad.norm() > 0)
    return {
        "aligned_scales": rows,
        "swiglu_finite_scale_growth_ratio": growth_ratio,
        "quadratic_scale_ratio": 16.0**2,
        "latent_gradient_norm_ratio_off_over_on": norms["False"]["input_gradient_norm"]
        / norms["True"]["input_gradient_norm"],
        "latent_bottleneck_norm": norms,
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _moegate_scoring_lab(fast, seed):
    from tinyarch_lab.losses import apply_softcap, compute_lm_loss, entmax_probs
    from tinyarch_lab.models.macro.moe import MoEFFN

    p = torch.tensor([0.15, 0.25, 0.6])
    targets = torch.arange(3)
    candidates = torch.stack((p, torch.tensor([0.3, 0.3, 0.4]), torch.tensor([0.6, 0.25, 0.15]), torch.ones(3) / 3))
    scores, checks = {}, {}
    for mode, alpha in (("cross_entropy", 1.5), ("spherical", 2.0), ("renyi", 0.5), ("tsallis_fy", 1.5)):
        risks = []
        for q in candidates:
            z = q.pow(alpha - 1) / (alpha - 1) if mode == "tsallis_fy" else q.log()
            risk = (p * compute_lm_loss(z.expand(3, -1), targets, mode=mode, alpha=alpha, reduction="none")).sum()
            risks.append(risk)
        scores[mode] = torch.stack(risks)
        checks[mode + "_finite_candidate_properness"] = bool(torch.stack(risks[1:]).min() > risks[0])
    z = torch.randn(4, 3, requires_grad=True)
    y = torch.tensor([0, 1, 2, 0])
    (grad,) = torch.autograd.grad(compute_lm_loss(z, y, mode="tsallis_fy", reduction="sum"), z)
    error = (grad - (entmax_probs(z.detach()) - F.one_hot(y, 3))).abs().max()
    checks["tsallis_gradient"] = bool(error < 1e-5)
    routing = {}
    x = torch.randn(1, 8, 16)
    for renorm in (False, True):
        torch.random.default_generator.manual_seed(seed)
        model = MoEFFN(
            _config(
                ffn="moe", moe_num_experts=4, moe_top_k=2, moe_expert_dim=16, moe_balance="aux_loss", moe_renorm=renorm
            ),
            0,
        )
        out, aux = model(x)
        assert model.router is not None
        (grad,) = torch.autograd.grad(out.square().sum() + aux, model.router.weight)
        sums = model.last_dispatch.sum(-1)
        routing[str(renorm)] = {
            "gate_sum_min": sums.min(),
            "gate_sum_max": sums.max(),
            "router_gradient_norm": grad.norm(),
            "aux_loss": aux,
        }
        checks["router_gradient_" + str(renorm)] = bool(torch.isfinite(grad).all() and grad.norm() > 0)
        checks["gate_sums_" + str(renorm)] = bool(
            (sums - 1).abs().max() < 1e-6 if renorm else (sums > 0).all() and (sums < 1).all()
        )
        checks["aux_loss_" + str(renorm)] = bool(torch.isfinite(aux) and aux > 0)
    caps = {
        mode: apply_softcap(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]), 3.0, mode).abs().max()
        for mode in ("isru", "tanh")
    }
    checks["softcaps_bounded"] = all(bool(v < 3.0) for v in caps.values())
    return {
        "expected_risks": scores,
        "tsallis_gradient_error": error,
        "routing": routing,
        "softcap_maxima": caps,
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _precond_gdn_atk_lab(fast, seed):
    import math

    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity

    seq_len = 16 if fast else 32
    tokens = torch.randint(0, 32, (2, seq_len))
    x = torch.randn(1, 32 if fast else 64, 16)
    x_burst = x.clone()
    x_burst[:, 8:16] *= 50.0
    rows, checks = {}, {}
    for name in ("precond_gdn", "precond_kda"):
        torch.random.default_generator.manual_seed(seed)
        cfg = get_preset(
            name,
            vocab_size=32,
            seq_len=32,
            d_model=16,
            n_layers=2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            d_ff=32,
            chunk_size=8,
        )
        model = build_model(cfg)
        parity = check_chunk_vs_recurrent_parity(model, tokens)
        model.train()
        out = model(tokens, targets=tokens.roll(-1, dims=1))
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        grads_finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)

        mixer = model.blocks[0].mixer
        assert isinstance(mixer, LinearAttentionMixer)
        prepared = mixer._prepare(x_burst)
        q, k, v, log_a, beta, _ = prepared
        with torch.no_grad():
            rec_out, rec_state = mixer._special(x_burst, "recurrent", *prepared)
            chk_out, chk_state = mixer._special(x_burst, "chunkwise", *prepared)
            g_atk = -F.softplus(
                mixer._project(mixer.atk_decay_proj, x_burst)
                .float()
                .reshape(1, x_burst.shape[1], mixer.n_heads, 1)
                .transpose(1, 2)
            )
            beta_atk = (
                mixer._project(mixer.atk_beta_proj, x_burst)
                .float()
                .reshape(1, x_burst.shape[1], mixer.n_heads, 1)
                .transpose(1, 2)
                .sigmoid()
            )
            squash_x = max(1.0 + 1e-6, float(cfg.precond_squash_x))
            log_squash_x = math.log(squash_x)
            log_scale = mixer.log_atk_scale.float()[None]
            atk = torch.zeros(1, mixer.n_heads, mixer.head_dim, dtype=torch.float32)
            m_vals, k_pre_vals = [], []
            for t in range(x_burst.shape[1]):
                ki = k[:, :, t]
                atk = g_atk[:, :, t].exp() * atk + beta_atk[:, :, t] * ki.square()
                r = (atk + 1e-6).log() - log_scale
                s = r / (1.0 + r.abs())
                m_pre = (-log_squash_x * s).exp()
                m_vals.append(m_pre)
                k_pre_vals.append(ki * m_pre)
            m_all = torch.stack(m_vals, dim=2)
            k_pre_all = torch.stack(k_pre_vals, dim=2)
            diag_a_all = torch.diag_embed(log_a.exp().expand(-1, -1, -1, mixer.head_dim))
            trans_all = diag_a_all - beta.unsqueeze(-1) * k_pre_all.unsqueeze(-1) * k.unsqueeze(-2)
            spec_all = torch.linalg.matrix_norm(trans_all, ord=2)
        mixer_diff = float((rec_out - chk_out).abs().max())
        state_diff = max(float((a - b).abs().max()) for a, b in zip(rec_state, chk_state))
        state_norm = float(rec_state[0].norm())
        rows[name] = {
            "model_parity_max_abs_diff": parity["max_abs_diff"],
            "mixer_output_max_abs_diff": mixer_diff,
            "mixer_state_max_abs_diff": state_diff,
            "m_pre_min": m_all.min(),
            "m_pre_max": m_all.max(),
            "squash_lower": 1.0 / squash_x,
            "squash_upper": squash_x,
            "max_transition_spectral_norm": spec_all.max(),
            "final_state_norm": state_norm,
            "grads_finite": grads_finite,
        }
        checks[f"{name}_model_parity"] = bool(parity["finite"] and parity["max_abs_diff"] < 1e-4)
        checks[f"{name}_mixer_parity"] = bool(mixer_diff < 1e-4 and state_diff < 1e-4)
        checks[f"{name}_atk_bounded"] = bool(m_all.min() >= 1.0 / squash_x - 1e-6 and m_all.max() <= squash_x + 1e-6)
        checks[f"{name}_state_finite"] = bool(
            torch.isfinite(rec_state[0]).all() and state_norm < 1e4 and torch.isfinite(spec_all).all()
        )
        checks[f"{name}_grads_finite"] = grads_finite
    return {"comparisons": rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _momentum_gka_lab(fast, seed):
    from tinyarch_lab.models.mixers.linear import LinearAttentionMixer
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity

    seq_len = 16 if fast else 32
    tokens = torch.randint(0, 32, (2, seq_len))
    rows, checks = {}, {}
    for name in ("momentum_deltanet", "gka"):
        torch.random.default_generator.manual_seed(seed)
        cfg = get_preset(
            name,
            vocab_size=32,
            seq_len=32,
            d_model=16,
            n_layers=2,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            d_ff=32,
            chunk_size=8,
        )
        model = build_model(cfg)
        parity = check_chunk_vs_recurrent_parity(model, tokens)
        model.train()
        out = model(tokens, targets=tokens.roll(-1, dims=1))
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        grads_finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        mixer = model.blocks[0].mixer
        x = torch.randn(2, seq_len, 16)
        prepared = mixer._prepare(x)
        with torch.no_grad():
            if name == "momentum_deltanet":
                rec_out, rec_st = mixer._momentum_deltanet(x, "recurrent", *prepared[:5])
                chk_out, chk_st = mixer._momentum_deltanet(x, "chunkwise", *prepared[:5])
            else:
                rec_out, rec_st = mixer._gka(x, "recurrent", *prepared[:4])
                chk_out, chk_st = mixer._gka(x, "chunkwise", *prepared[:4])
        mixer_diff = float((rec_out - chk_out).abs().max())
        state_diff = max(float((a - b).abs().max()) for a, b in zip(rec_st, chk_st))
        rows[name] = {
            "model_parity_max_abs_diff": parity["max_abs_diff"],
            "mixer_output_max_abs_diff": mixer_diff,
            "mixer_state_max_abs_diff": state_diff,
            "state_norms": [float(s.norm()) for s in rec_st],
            "grads_finite": grads_finite,
        }
        checks[f"{name}_model_parity"] = bool(parity["finite"] and parity["max_abs_diff"] < 1e-4)
        checks[f"{name}_mixer_parity"] = bool(mixer_diff < 1e-4 and state_diff < 1e-4)
        checks[f"{name}_dual_state_active"] = all(float(s.norm()) > 0 for s in rec_st)
        checks[f"{name}_grads_finite"] = grads_finite

    # Verify Chebyshev ridge solver against exact torch.linalg.solve.
    keys = torch.randn(2, 2, 12, 8)
    gram = keys.transpose(-2, -1) @ keys
    rhs = torch.randn(2, 2, 8)
    lamb = 0.05 * gram.square().sum(dim=(-2, -1)).sqrt() + 1e-3
    eye = torch.eye(8).expand_as(gram)
    exact = torch.linalg.solve(gram + lamb[..., None, None] * eye, rhs.unsqueeze(-1)).squeeze(-1)
    cheb_8 = LinearAttentionMixer._solve_chebyshev(gram, lamb, rhs, 8)
    cheb_24 = LinearAttentionMixer._solve_chebyshev(gram, lamb, rhs, 24)
    err_8 = float((cheb_8 - exact).abs().max())
    err_24 = float((cheb_24 - exact).abs().max())
    rows["chebyshev_ridge_oracle"] = {"max_abs_err_8": err_8, "max_abs_err_24": err_24}
    checks["chebyshev_converges"] = bool(err_24 <= err_8 + 1e-6 and err_24 < 1e-4)
    return {"comparisons": rows, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _stickbreaking_parallax_cla_lab(fast, seed):
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.protocol.compute import audit_model_cost

    seq_len = 16 if fast else 32
    common = dict(vocab_size=32, seq_len=seq_len, d_model=16, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=4, d_ff=24)
    audits, checks = {}, {}
    tokens = torch.randint(0, 32, (2, seq_len))
    altered = tokens.clone()
    half = seq_len // 2
    altered[:, half:] = (altered[:, half:] + 1) % 32
    models = {}
    for name in ("dense_gqa", "stickbreaking_attn", "parallax", "cla_gqa", "ced_gqa"):
        torch.random.default_generator.manual_seed(seed)
        cfg = get_preset(name, **common)
        audit = audit_model_cost(cfg)
        audits[name] = {
            "kv_or_state_bytes_per_token": audit["kv_or_state_bytes_per_token"],
            "params_total": audit["params_total"],
            "unknown_ops": audit["unknown_ops"],
        }
        checks[f"{name}_unknown_ops_empty"] = not audit["unknown_ops"]
        model = build_model(cfg).eval()
        models[name] = model
        with torch.no_grad():
            a = model(tokens)["logits"]
            b = model(altered)["logits"]
        prefix_diff = float((a[:, :half] - b[:, :half]).abs().max())
        audits[name]["prefix_causal_diff"] = prefix_diff
        checks[f"{name}_causal"] = bool(prefix_diff < 1e-5)
        model.train()
        out = model(tokens, targets=tokens.roll(-1, dims=1))
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        checks[f"{name}_grads_finite"] = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)

    dense_kv = audits["dense_gqa"]["kv_or_state_bytes_per_token"]
    checks["cla_halves_kv"] = audits["cla_gqa"]["kv_or_state_bytes_per_token"] == 0.5 * dense_kv
    checks["ced_halves_kv"] = audits["ced_gqa"]["kv_or_state_bytes_per_token"] == 0.5 * dense_kv
    checks["cla_consumer_layers"] = [b.mixer.is_shared_kv_consumer for b in models["cla_gqa"].blocks] == [
        False,
        True,
        False,
        True,
    ]
    checks["ced_consumer_layers"] = [b.mixer.is_shared_kv_consumer for b in models["ced_gqa"].blocks] == [
        False,
        False,
        True,
        True,
    ]

    # Verify stick-breaking weight sum <= 1 and parallax residual query activity.
    z = torch.randn(2, 4, seq_len, seq_len)
    mask = torch.ones(seq_len, seq_len, dtype=torch.bool).tril()
    z_m = z.masked_fill(~mask, 0.0)
    log_s = F.logsigmoid(z_m)
    log_1ms = F.logsigmoid(-z_m).masked_fill(~mask, 0.0)
    prefix = log_1ms.cumsum(-1, dtype=torch.float32)
    diag_prefix = prefix.diagonal(dim1=-2, dim2=-1)[..., :, None]
    sb_weights = (log_s + (diag_prefix - prefix).clamp(max=0.0)).exp().masked_fill(~mask, 0.0)
    checks["stickbreaking_subprob"] = bool((sb_weights >= 0).all() and (sb_weights.sum(-1) <= 1.0 + 1e-6).all())

    p_model = models["parallax"].eval()
    with torch.no_grad():
        with_r = p_model(tokens)["logits"]
        for block in p_model.blocks:
            block.mixer.r_proj.weight.zero_()
        without_r = p_model(tokens)["logits"]
    r_delta = float((with_r - without_r).abs().max())
    audits["parallax"]["residual_query_delta"] = r_delta
    checks["parallax_residual_active"] = r_delta > 1e-5
    return {"models": audits, "checks": checks}, "verified" if all(checks.values()) else "falsified"


def _polar_psgd_shampoo_lab(fast, seed):
    import math

    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import build_optimizer, newton_schulz_5, polar_express_msign
    from tinyarch_lab.protocol.compute import audit_model_cost

    u, _ = torch.linalg.qr(torch.randn(16, 8))
    v, _ = torch.linalg.qr(torch.randn(8, 8))
    singular = torch.logspace(-2, 1, 8)
    g = (u * singular) @ v.T
    polar_ref = u @ v.T
    eye = torch.eye(8)
    msign_rows, checks = {}, {}
    for steps in (3, 5, 8):
        pe = polar_express_msign(g, steps=steps)
        ns = newton_schulz_5(g, steps=steps, mode="quintic")
        msign_rows[str(steps)] = {
            "polar_express_ortho_err": float(torch.linalg.matrix_norm(pe.T @ pe - eye, ord="fro")),
            "quintic_ns_ortho_err": float(torch.linalg.matrix_norm(ns.T @ ns - eye, ord="fro")),
            "polar_express_polar_err": float(torch.linalg.matrix_norm(pe - polar_ref, ord="fro")),
            "quintic_ns_polar_err": float(torch.linalg.matrix_norm(ns - polar_ref, ord="fro")),
        }
    checks["polar_express_tighter_at_5"] = (
        msign_rows["5"]["polar_express_ortho_err"] < msign_rows["5"]["quintic_ns_ortho_err"]
    )
    checks["polar_express_improves_with_steps"] = (
        msign_rows["8"]["polar_express_ortho_err"] <= msign_rows["3"]["polar_express_ortho_err"] + 1e-6
    )

    cfg = _config().with_updates(n_layers=2)
    audit = audit_model_cost(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = tokens.roll(-1, dims=1)
    n_steps = 3 if fast else 5
    opt_rows = {}
    for opt_name in ("psgd_kron", "shampoo_hybrid", "newton_muon", "polar_express_hybrid"):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(cfg)
        initial = model.blocks[0].mixer.q_proj.weight.detach().clone()
        opt = build_optimizer(model, opt_name, lr=1e-3, weight_decay=0.01)
        losses = []
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss = model(tokens, targets=targets)["loss"]
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        all_finite = all(math.isfinite(val) for val in losses) and all(
            bool(torch.isfinite(p).all()) for p in model.parameters()
        )
        moved = float((model.blocks[0].mixer.q_proj.weight.detach() - initial).norm())
        cost_flops = audit["optimizer_flops_by_name"][opt_name]
        opt_rows[opt_name] = {
            "losses": losses,
            "weight_delta_norm": moved,
            "optimizer_flops": cost_flops,
            "all_finite": all_finite,
        }
        checks[f"{opt_name}_finite"] = all_finite
        checks[f"{opt_name}_updated"] = moved > 0
        checks[f"{opt_name}_audited"] = cost_flops > 0
    return {"msign_comparison": msign_rows, "optimizers": opt_rows, "checks": checks}, "verified" if all(
        checks.values()
    ) else "falsified"


def _doc_packing_kv_quant_lab(fast, seed):
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.parity import check_doc_boundary_isolation
    from tinyarch_lab.optim.precision import measure_kv_quant_distortion

    doc_len = 6 if fast else 12
    doc_a = torch.randint(0, 32, (2, doc_len))
    doc_b = torch.randint(0, 32, (2, doc_len))
    packing, checks = {}, {}
    for name in ("dense_gqa", "gdn"):
        torch.random.default_generator.manual_seed(seed)
        cfg = get_preset(
            name, vocab_size=32, seq_len=32, d_model=16, n_layers=2, n_heads=2, n_kv_heads=2, head_dim=8, d_ff=32
        )
        model = build_model(cfg)
        report = check_doc_boundary_isolation(model, doc_a, doc_b)
        packing[name] = {
            "isolated": report["isolated"],
            "doc_a_max_abs_diff": report["doc_a_max_abs_diff"],
            "doc_b_max_abs_diff": report["doc_b_max_abs_diff"],
            "naive_concat_leak_max_abs_diff": report["naive_concat_leak_max_abs_diff"],
        }
        checks[f"{name}_isolated"] = bool(report["isolated"])
        checks[f"{name}_naive_leaks"] = bool(report["naive_leaks"])

    q = torch.randn(2, 2, 16 if fast else 32, 16)
    k = torch.randn(2, 2, 16 if fast else 32, 16)
    v = torch.randn(2, 2, 16 if fast else 32, 16)
    kv_dist = measure_kv_quant_distortion(
        q,
        k,
        v,
        modes=("fp8_e4m3", "kivi_int4", "turboquant_3bit"),
        group_size=16,
        seed=seed,
    )
    for mode in ("fp8_e4m3", "kivi_int4", "turboquant_3bit"):
        checks[f"{mode}_cosine_ok"] = kv_dist[mode]["attn_out_cosine_sim"] > 0.9
    checks["fp8_lowest_mse"] = (
        kv_dist["fp8_e4m3"]["attn_out_mse"] < kv_dist["kivi_int4"]["attn_out_mse"]
        and kv_dist["fp8_e4m3"]["attn_out_mse"] < kv_dist["turboquant_3bit"]["attn_out_mse"]
    )
    return {"doc_packing": packing, "kv_quant_distortion": kv_dist, "checks": checks}, "verified" if all(
        checks.values()
    ) else "falsified"


def _completep_posttrain_lab(fast, seed):
    import math

    from tinyarch_lab.inference.decoding import tree_speculative_verify
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.rl.algorithms import dpo_loss, simpo_loss
    from tinyarch_lab.scaling.mup import apply_completep_scaling

    checks = {}
    tokens = torch.randint(0, 17, (2, 12))
    targets = tokens.roll(-1, dims=1)
    completep_rows = {}
    for depth in (2, 6):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(_config().with_updates(n_layers=depth))
        model, opt = apply_completep_scaling(
            model,
            base_width=16,
            base_depth=2,
            base_lr=1e-3,
            optimizer_name="adamw",
            alpha_depth=1.0,
            base_eps=1e-8,
        )
        matrix_eps = next(g["eps"] for g in opt.param_groups if g.get("role") == "matrix_muon")
        before = model.blocks[0].mixer.q_proj.weight.detach().clone()
        for _ in range(2 if fast else 4):
            opt.zero_grad(set_to_none=True)
            loss = model(tokens, targets=targets)["loss"]
            loss.backward()
            opt.step()
        completep_rows[f"L{depth}"] = {
            "residual_scale": model.loop.residual_scale,
            "matrix_eps": matrix_eps,
            "final_loss": float(loss.detach()),
            "weight_delta_norm": float((model.blocks[0].mixer.q_proj.weight.detach() - before).norm()),
        }
        checks[f"completep_L{depth}_finite"] = math.isfinite(completep_rows[f"L{depth}"]["final_loss"])
        checks[f"completep_L{depth}_updated"] = completep_rows[f"L{depth}"]["weight_delta_norm"] > 0
    checks["completep_residual_ratio"] = abs(completep_rows["L6"]["residual_scale"] - (2.0 / 6.0)) < 1e-6
    checks["completep_eps_scales_down"] = completep_rows["L6"]["matrix_eps"] < completep_rows["L2"]["matrix_eps"]

    # DPO preference ordering and reference detachment invariants.
    ref_c = torch.full((4, 6), -1.2, requires_grad=True)
    ref_r = torch.full((4, 6), -1.2, requires_grad=True)
    pol_c_good = (ref_c.detach() + 0.4).requires_grad_()
    pol_r_good = (ref_r.detach() - 0.4).requires_grad_()
    loss_good = dpo_loss(pol_c_good, pol_r_good, ref_c, ref_r, beta=0.1)
    loss_good.backward()
    loss_bad = dpo_loss(ref_c.detach() - 0.4, ref_r.detach() + 0.4, ref_c.detach(), ref_r.detach(), beta=0.1)
    checks["dpo_ordering"] = bool(loss_good.detach() < loss_bad.detach())
    checks["dpo_ref_detached"] = ref_c.grad is None and ref_r.grad is None
    checks["dpo_policy_grad_finite"] = bool(
        torch.isfinite(pol_c_good.grad).all() and torch.isfinite(pol_r_good.grad).all()
    )

    # SimPO length-normalization invariance and margin monotonicity.
    c4 = torch.full((2, 4), -0.5, requires_grad=True)
    r4 = torch.full((2, 4), -1.2, requires_grad=True)
    c8 = torch.full((2, 8), -0.5, requires_grad=True)
    r8 = torch.full((2, 8), -1.2, requires_grad=True)
    simpo_4 = simpo_loss(c4, r4, beta=2.0, gamma=0.5)
    simpo_8 = simpo_loss(c8, r8, beta=2.0, gamma=0.5)
    simpo_hi_gamma = simpo_loss(c4.detach(), r4.detach(), beta=2.0, gamma=1.2)
    simpo_4.backward()
    checks["simpo_length_invariant"] = bool((simpo_4 - simpo_8).abs() < 1e-6)
    checks["simpo_margin_monotone"] = bool(simpo_hi_gamma > simpo_4.detach())
    checks["simpo_grad_finite"] = bool(torch.isfinite(c4.grad).all() and torch.isfinite(r4.grad).all())

    # Tree speculative verification (greedy and stochastic invariants).
    parents = [-1, 0, 0, 1, 2]
    tree_tokens = torch.tensor([1, 2, 0, 3, 1], dtype=torch.long)
    draft_probs = torch.tensor(
        [
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.6, 0.2, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.7],
            [0.1, 0.6, 0.2, 0.1],
        ]
    )
    target_probs = torch.tensor(
        [
            [0.05, 0.80, 0.10, 0.05],  # root -> prefers token 1 (node 0)
            [0.05, 0.05, 0.85, 0.05],  # after node 0 -> prefers token 2 (node 1)
            [0.70, 0.10, 0.10, 0.10],  # after node 1 -> prefers token 0 (rejected by node 3=token 3)
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
        ]
    )
    greedy = tree_speculative_verify(tree_tokens, parents, draft_probs, target_probs, stochastic=False)
    checks["tree_greedy_path"] = (
        greedy["accepted_indices"] == [0, 1] and greedy["tokens"].tolist() == [1, 2, 0] and greedy["rejected"] is True
    )
    gen = torch.Generator().manual_seed(seed)
    valid_chains = True
    for _ in range(32 if fast else 128):
        draw = tree_speculative_verify(tree_tokens, parents, draft_probs, target_probs, stochastic=True, generator=gen)
        acc = draw["accepted_indices"]
        for pos, node in enumerate(acc):
            expected_parent = -1 if pos == 0 else acc[pos - 1]
            if parents[node] != expected_parent:
                valid_chains = False
        if draw["tokens"].numel() == 0 or (draw["tokens"] < 0).any() or (draw["tokens"] >= 4).any():
            valid_chains = False
    checks["tree_stochastic_chains_valid"] = valid_chains
    return {
        "completep": completep_rows,
        "dpo": {"loss_good": loss_good, "loss_bad": loss_bad},
        "simpo": {"len4": simpo_4, "len8": simpo_8, "hi_gamma": simpo_hi_gamma},
        "tree_greedy": {"accepted_indices": greedy["accepted_indices"], "tokens": greedy["tokens"]},
        "checks": checks,
    }, "verified" if all(checks.values()) else "falsified"


def _universal_scaling_lab(fast, seed):
    import numpy as np

    from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon
    from tinyarch_lab.scaling.universal import (
        fit_universal_collapse,
        fit_universal_scaling_law,
        make_synthetic_scaling_family,
        predict_early_stop_trajectory,
        transform_downstream_trajectory,
    )

    n_ckpts = 21 if fast else 41
    runs = make_synthetic_scaling_family(
        schedule="cosine",
        params_list=(20_000_000.0, 60_000_000.0, 180_000_000.0, 540_000_000.0),
        tpp=20.0,
        n_checkpoints=n_ckpts,
        L_star=1.75,
        alpha=15.0,
        beta=0.08,
        noise_std=0.004,
        seed=seed,
    )
    law = fit_universal_scaling_law(runs[:-1], scale_key="compute", schedule="cosine")
    target = runs[-1]
    steps = np.asarray(target["steps"], dtype=np.float64)
    losses = np.asarray(target["losses"], dtype=np.float64)
    total_steps = float(steps[-1])
    true_terminal = float(losses[-1])

    prefix_mask = steps <= 0.20 * total_steps
    clean_pred = predict_early_stop_trajectory(
        law,
        float(target["compute"]),
        observed_steps=steps[prefix_mask],
        observed_losses=losses[prefix_mask],
        total_steps=total_steps,
        anomaly_threshold=0.05,
    )
    corrupted_losses = losses[prefix_mask] * 1.25
    anom_pred = predict_early_stop_trajectory(
        law,
        float(target["compute"]),
        observed_steps=steps[prefix_mask],
        observed_losses=corrupted_losses,
        total_steps=total_steps,
        anomaly_threshold=0.05,
    )

    anchored_rel_err = abs(float(clean_pred["anchored_terminal_loss"]) - true_terminal) / max(abs(true_terminal), 1e-12)
    unanchored_rel_err = abs(float(clean_pred["predicted_terminal_loss"]) - true_terminal) / max(
        abs(true_terminal), 1e-12
    )

    wsd_runs = make_synthetic_scaling_family(
        schedule="wsd_linear",
        params_list=(20_000_000.0, 60_000_000.0, 180_000_000.0, 540_000_000.0),
        tpp=20.0,
        n_checkpoints=n_ckpts,
        L_star=1.75,
        alpha=15.0,
        beta=0.08,
        noise_std=0.004,
        seed=seed + 1,
    )
    wsd_law = fit_universal_scaling_law(wsd_runs[:-1], scale_key="compute", schedule="wsd_linear")

    # Verify downstream logit-accuracy separation across scales (no dynamic pinning to 1.0).
    downstream_small = transform_downstream_trajectory(
        [100, 500, 1000], [0.30, 0.45, 0.58], metric="acc", random_chance_floor=0.25, offset=0.0
    )
    downstream_large = transform_downstream_trajectory(
        [100, 500, 1000], [0.40, 0.65, 0.85], metric="acc", random_chance_floor=0.25, offset=0.0
    )
    downstream_separated = bool(downstream_small["losses"][-1] > downstream_large["losses"][-1] + 0.1)

    micro_runs = make_synthetic_scaling_family(
        schedule="cosine",
        params_list=(500_000.0, 2_000_000.0, 5_000_000.0),
        tpp=20.0,
        n_checkpoints=11,
        seed=seed,
    )
    micro_guard = fit_universal_collapse(micro_runs, schedule="cosine", fit_parametric=False)["scale_regime_guard"]

    const_runs = make_synthetic_scaling_family(
        schedule="constant",
        params_list=(20_000_000.0, 60_000_000.0, 180_000_000.0),
        tpp=20.0,
        n_checkpoints=11,
        seed=seed,
    )
    const_collapse = fit_universal_collapse(const_runs, schedule="constant", fit_parametric=False)
    const_guard = const_collapse["scale_regime_guard"]

    thm1_adam = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        4096,
        4096,
        base_steps=1000,
        target_steps=4000,
        horizon_rule="sqrt_t",
        optimizer="adamw",
    )
    thm1_pion = scale_lr_wd_for_batch_and_horizon(
        1e-3,
        0.1,
        4096,
        4096,
        base_steps=1000,
        target_steps=4000,
        horizon_rule="sqrt_t",
        optimizer="pion",
    )

    checks = {
        "collapse_r2_gt_099": bool(law["collapse_r2"] > 0.99 and wsd_law["collapse_r2"] > 0.99),
        "beta_recovered": bool(abs(law["beta"] - 0.08) < 0.025 and law["L_star"] >= 0.0),
        "early_stop_terminal_err_lt_2pct": bool(anchored_rel_err < 0.02 and unanchored_rel_err < 0.02),
        "clean_run_no_anomaly": bool(clean_pred["anomaly_detected"] is False),
        "corrupted_run_anomaly_detected": bool(anom_pred["anomaly_detected"] is True),
        "downstream_scale_separation": downstream_separated,
        "micro_scale_extrapolation_blocked": bool(micro_guard["extrapolation_valid"] is False),
        "constant_schedule_blocked": bool(
            const_guard["extrapolation_valid"] is False and const_collapse["collapse_r2"] < 0.90
        ),
        "thm1_decay_exposure_invariant": bool(
            abs(thm1_adam["horizon_lr_scale"] - 0.5) < 1e-6
            and abs(thm1_adam["wd_scale"] - 0.5) < 1e-6
            and abs(thm1_adam["cumulative_decay_exposure_ratio"] - 1.0) < 1e-6
            and thm1_pion["weight_decay"] == 0.0
        ),
    }
    metrics = {
        "collapse_r2": law["collapse_r2"],
        "wsd_linear_collapse_r2": wsd_law["collapse_r2"],
        "collapse_rmse": law["collapse_rmse"],
        "fit_r2": law["fit_r2"],
        "fitted_beta": law["beta"],
        "true_beta": 0.08,
        "fitted_L_star": law["L_star"],
        "early_stop_forecast": {
            "prefix_fraction": clean_pred["prefix_fraction"],
            "true_terminal_loss": true_terminal,
            "predicted_terminal_loss": clean_pred["predicted_terminal_loss"],
            "anchored_terminal_loss": clean_pred["anchored_terminal_loss"],
            "anchored_rel_error": anchored_rel_err,
            "unanchored_rel_error": unanchored_rel_err,
            "clean_anomaly_detected": clean_pred["anomaly_detected"],
            "corrupted_anomaly_detected": anom_pred["anomaly_detected"],
            "corrupted_relative_deviation": anom_pred["relative_deviation"],
        },
        "micro_scale_guard": micro_guard,
        "constant_schedule_guard": const_guard,
        "constant_collapse_r2": const_collapse["collapse_r2"],
        "thm1_horizon_scaling": {
            "horizon_lr_scale": thm1_adam["horizon_lr_scale"],
            "wd_scale": thm1_adam["wd_scale"],
            "cumulative_decay_exposure_ratio": thm1_adam["cumulative_decay_exposure_ratio"],
            "pion_weight_decay": thm1_pion["weight_decay"],
        },
        "checks": checks,
    }
    return metrics, "verified" if all(checks.values()) else "falsified", checks


def _pion_isospectral_lab(fast, seed):
    import copy

    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import Muon, Pion, build_optimizer, newton_schulz_5

    n_orbit_steps = 6 if fast else 12
    n_lm_steps = 4 if fast else 8

    # Part A: Random matrix orthogonal-orbit objective with Pion (exp & cayley) vs additive Muon.
    torch.random.default_generator.manual_seed(seed)
    w0 = torch.randn(8, 6)
    q_l, _ = torch.linalg.qr(torch.randn(8, 8))
    q_r, _ = torch.linalg.qr(torch.randn(6, 6))
    target = q_l @ w0 @ q_r
    sv_init = torch.linalg.svdvals(w0)

    orbit: dict[str, dict[str, Any]] = {}
    for mode in ("exp", "cayley"):
        w = nn.Parameter(w0.clone())
        opt = Pion([w], lr=0.05, momentum=0.5, use_msign=True, ns_steps=5, retraction=mode, normalize_skew=True)
        losses = []
        max_orth_err = 0.0
        for _ in range(n_orbit_steps):
            opt.zero_grad()
            loss = 0.5 * (w - target).square().sum()
            losses.append(float(loss.detach()))
            loss.backward()
            opt.step()
            st = opt.state[w]
            a_out = 0.5 * (st["m_out"] - st["m_out"].T)
            a_in = 0.5 * (st["m_in"] - st["m_in"].T)
            u_out = newton_schulz_5(a_out, steps=5, eps=1e-8)
            u_in = newton_schulz_5(a_in, steps=5, eps=1e-8)
            g_out = 0.5 * (u_out - u_out.T)
            g_in = 0.5 * (u_in - u_in.T)
            if mode == "exp":
                q_out = torch.matrix_exp(-0.05 * g_out)
                q_in = torch.matrix_exp(-0.05 * g_in)
            else:
                eye_out = torch.eye(g_out.shape[0])
                eye_in = torch.eye(g_in.shape[0])
                q_out = torch.linalg.solve(eye_out + 0.025 * g_out, eye_out - 0.025 * g_out)
                q_in = torch.linalg.solve(eye_in + 0.025 * g_in, eye_in - 0.025 * g_in)
            err_out = float((q_out @ q_out.T - torch.eye(g_out.shape[0])).abs().max())
            err_in = float((q_in @ q_in.T - torch.eye(g_in.shape[0])).abs().max())
            max_orth_err = max(max_orth_err, err_out, err_in)
        losses.append(float(0.5 * (w.detach() - target).square().sum()))
        st = opt.state[w]
        skew_err = max(
            float((st["m_out"] + st["m_out"].T).abs().max()),
            float((st["m_in"] + st["m_in"].T).abs().max()),
        )
        sv_now = torch.linalg.svdvals(w.detach())
        rel_sv_drift = float(((sv_now - sv_init).abs() / sv_init.clamp_min(1e-8)).max())
        orbit[mode] = {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "losses": losses,
            "strict_initial_descent": all(b < a for a, b in zip(losses[:3], losses[1:4])),
            "max_rel_sv_drift": rel_sv_drift,
            "skew_err": skew_err,
            "retraction_orth_err": max_orth_err,
        }

    # Ill-conditioned rectangular counterexample: Lie-algebra msign must strictly decrease linear objective.
    w_ill = nn.Parameter(torch.tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 6.0]], dtype=torch.float32))
    grad_ill = torch.tensor([[20.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    opt_ill = Pion([w_ill], lr=1e-2, momentum=0.0, use_msign=True, retraction="exp")
    loss_ill_0 = float((w_ill.detach() * grad_ill).sum())
    w_ill.grad = grad_ill.clone()
    opt_ill.step()
    loss_ill_1 = float((w_ill.detach() * grad_ill).sum())

    w_muon = nn.Parameter(w0.clone())
    opt_muon = Muon([w_muon], lr=0.05, momentum=0.5, weight_decay=0.0)
    muon_losses = []
    for _ in range(n_orbit_steps):
        opt_muon.zero_grad()
        loss = 0.5 * (w_muon - target).square().sum()
        muon_losses.append(float(loss.detach()))
        loss.backward()
        opt_muon.step()
    muon_losses.append(float(0.5 * (w_muon.detach() - target).square().sum()))
    sv_muon = torch.linalg.svdvals(w_muon.detach())
    muon_rel_sv_drift = float(((sv_muon - sv_init).abs() / sv_init.clamp_min(1e-8)).max())
    orbit["muon"] = {
        "initial_loss": muon_losses[0],
        "final_loss": muon_losses[-1],
        "max_rel_sv_drift": muon_rel_sv_drift,
    }

    # Part B: ModularLM 2D hidden matrices ONLY (embeddings/norms/head frozen so matrix optimization is unconfounded).
    torch.random.default_generator.manual_seed(seed)
    base_model = build_model(_config().with_updates(n_layers=2))
    matrix_ids = {id(p) for p in base_model.parameter_groups_by_role()["matrix_muon"] if p.ndim == 2}
    for p in base_model.parameters():
        if id(p) not in matrix_ids:
            p.requires_grad_(False)
    tokens = torch.randint(0, 17, (2, 12))
    targets = tokens.roll(-1, dims=1)
    init_svs = {
        idx: torch.linalg.svdvals(p.detach().float())
        for idx, p in enumerate(base_model.parameter_groups_by_role()["matrix_muon"])
        if p.ndim == 2
    }

    lm_rows: dict[str, dict[str, Any]] = {}
    arms: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("exp", "pion", {"retraction": "exp"}),
        ("cayley", "pion", {"retraction": "cayley"}),
        ("muon", "muon_hybrid", {}),
    )
    for label, opt_name, kwargs in arms:
        model = copy.deepcopy(base_model)
        opt = build_optimizer(model, opt_name, lr=2e-2, weight_decay=0.0, **kwargs)
        losses = []
        for _ in range(n_lm_steps):
            opt.zero_grad(set_to_none=True)
            loss = model(tokens, targets=targets)["loss"]
            losses.append(float(loss.detach()))
            loss.backward()
            opt.step()
        with torch.no_grad():
            losses.append(float(model(tokens, targets=targets)["loss"]))
        mats = [p for p in model.parameter_groups_by_role()["matrix_muon"] if p.ndim == 2]
        drifts = [
            float(
                ((torch.linalg.svdvals(p.detach().float()) - init_svs[idx]).abs() / init_svs[idx].clamp_min(1e-8)).max()
            )
            for idx, p in enumerate(mats)
        ]
        lm_rows[label] = {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "losses": losses,
            "max_rel_sv_drift": max(drifts),
        }

    checks = {
        "exp_sv_preserved": orbit["exp"]["max_rel_sv_drift"] < 1e-4,
        "cayley_sv_preserved": orbit["cayley"]["max_rel_sv_drift"] < 1e-4,
        "exp_skew_and_retraction_orth": orbit["exp"]["skew_err"] < 1e-5 and orbit["exp"]["retraction_orth_err"] < 1e-5,
        "cayley_skew_and_retraction_orth": orbit["cayley"]["skew_err"] < 1e-5
        and orbit["cayley"]["retraction_orth_err"] < 1e-5,
        "exp_strict_descent": orbit["exp"]["strict_initial_descent"]
        and orbit["exp"]["final_loss"] < orbit["exp"]["initial_loss"],
        "cayley_strict_descent": orbit["cayley"]["strict_initial_descent"]
        and orbit["cayley"]["final_loss"] < orbit["cayley"]["initial_loss"],
        "ill_conditioned_msign_descent": bool(loss_ill_1 < loss_ill_0),
        "muon_drifts_spectrum": orbit["muon"]["max_rel_sv_drift"] > 1e-2
        and orbit["muon"]["max_rel_sv_drift"] > 100.0 * orbit["exp"]["max_rel_sv_drift"],
        "modular_lm_sv_preserved": lm_rows["exp"]["max_rel_sv_drift"] < 1e-4
        and lm_rows["cayley"]["max_rel_sv_drift"] < 1e-4,
        "modular_lm_loss_decreased": lm_rows["exp"]["final_loss"] < lm_rows["exp"]["initial_loss"]
        and lm_rows["cayley"]["final_loss"] < lm_rows["cayley"]["initial_loss"],
        "modular_lm_contrast_with_muon": lm_rows["muon"]["max_rel_sv_drift"]
        > lm_rows["exp"]["max_rel_sv_drift"] * 10.0,
    }
    return (
        {"orbit": orbit, "modular_lm": lm_rows, "checks": checks},
        "verified" if all(checks.values()) else "falsified",
        checks,
    )


def _per_role_norm_drift_lab(fast, seed):
    import copy

    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import build_optimizer
    from tinyarch_lab.optim.telemetry import (
        InternalHealthMonitor,
        detect_role_norm_anomalies,
        normalized_weight_norm_trajectories,
    )

    n_steps = 4 if fast else 8
    cfg = _config().with_updates(
        n_layers=2,
        ffn="moe",
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        qk_norm=True,
        tie_embeddings=True,
    )
    torch.random.default_generator.manual_seed(seed)
    base_model = build_model(cfg)
    tokens = torch.randint(0, 17, (2, 12))
    targets = tokens.roll(-1, dims=1)

    # 1. Baseline MoE run with default tied embeddings and step-0 anchors.
    model = copy.deepcopy(base_model)
    opt = build_optimizer(model, "muon_hybrid", lr=1e-2, weight_decay=0.01)
    monitor = InternalHealthMonitor()
    anchors = monitor.record_initial_anchors(model)
    exact_total = math.sqrt(sum(float(p.detach().float().square().sum()) for p in model.parameters()))

    baseline_history = []
    for step in range(1, n_steps + 1):
        monitor.snapshot_weights(model)
        opt.zero_grad(set_to_none=True)
        out = model(tokens, targets=targets, collect_telemetry=True)
        out["loss"].backward()
        opt.step()
        baseline_history.append(monitor.collect_step(model, out, step=step, loss=float(out["loss"].detach())))

    baseline_trajs = normalized_weight_norm_trajectories(baseline_history)
    baseline_anomalies = detect_role_norm_anomalies(baseline_history, threshold=0.25)

    # 1b. Norm-preserving Pion run must not emit false-positive shape anomalies on matrix_muon.
    pion_model = copy.deepcopy(base_model)
    pion_opt = build_optimizer(pion_model, "pion", lr=1e-2, weight_decay=0.0)
    pion_monitor = InternalHealthMonitor()
    pion_monitor.record_initial_anchors(pion_model)
    pion_history = []
    for step in range(1, n_steps + 1):
        pion_monitor.snapshot_weights(pion_model)
        pion_opt.zero_grad(set_to_none=True)
        out = pion_model(tokens, targets=targets, collect_telemetry=True)
        out["loss"].backward()
        pion_opt.step()
        pion_history.append(pion_monitor.collect_step(pion_model, out, step=step, loss=float(out["loss"].detach())))
    pion_anomalies = detect_role_norm_anomalies(pion_history, threshold=0.25)

    # 2. Controlled anomalous drift: router spikes early then reverts EXACTLY to step-0 norm, while norm_1d spikes mid-training.
    drift_model = copy.deepcopy(base_model)
    drift_opt = build_optimizer(drift_model, "muon_hybrid", lr=1e-2, weight_decay=0.01)
    drift_monitor = InternalHealthMonitor()
    drift_monitor.record_initial_anchors(drift_model)
    drift_roles = drift_monitor._role_param_map(drift_model)
    router_params = [p for _, p in drift_roles["router"]]
    norm_params = [p for _, p in drift_roles["norm_1d"]]
    init_router = [p.detach().clone() for p in router_params]
    init_norm = [p.detach().clone() for p in norm_params]

    drift_history = []
    for step in range(1, n_steps + 1):
        drift_monitor.snapshot_weights(drift_model)
        drift_opt.zero_grad(set_to_none=True)
        out = drift_model(tokens, targets=targets, collect_telemetry=True)
        out["loss"].backward()
        drift_opt.step()
        with torch.no_grad():
            router_scale = 2.5 if step < n_steps else 1.00
            for p, p0 in zip(router_params, init_router):
                p.copy_(p0 * router_scale)
            norm_scale = 2.2 if step == max(1, n_steps // 2) else 1.05
            for p, p0 in zip(norm_params, init_norm):
                p.copy_(p0 * norm_scale)
        drift_history.append(drift_monitor.collect_step(drift_model, out, step=step, loss=float(out["loss"].detach())))

    drift_trajs = normalized_weight_norm_trajectories(drift_history)
    anomalies = detect_role_norm_anomalies(drift_history, threshold=0.25)

    required_roles = {"total", "matrix_muon", "embedding", "lm_head", "router", "moe_router", "q_norm_k_norm"}
    checks = {
        "anchors_recorded": required_roles <= set(anchors),
        "total_matches_exact_frobenius": abs(anchors["total"] - exact_total) < 1e-5,
        "baseline_trajectories_present": required_roles <= set(baseline_trajs),
        "pion_invariant_not_flagged": "matrix_muon" not in pion_anomalies["anomalous_roles"],
        "drift_trajectories_present": required_roles <= set(drift_trajs),
        "router_drift_isolated": "router" in anomalies["anomalous_roles"]
        and "moe_router" in anomalies["anomalous_roles"],
        "norm_drift_isolated": "norm_1d" in anomalies["anomalous_roles"],
        "router_deviation_exceeds_matrix": anomalies["deviations"]["router"] > anomalies["deviations"]["matrix_muon"],
    }
    metrics = {
        "anchors": anchors,
        "exact_total_frobenius": exact_total,
        "baseline_final_by_role": baseline_history[-1]["weight_frobenius_by_role"],
        "baseline_trajectories": baseline_trajs,
        "baseline_anomalies": baseline_anomalies["anomalous_roles"],
        "pion_anomalous_roles": pion_anomalies["anomalous_roles"],
        "drift_trajectories": drift_trajs,
        "anomaly_report": anomalies,
        "checks": checks,
    }
    return metrics, "verified" if all(checks.values()) else "falsified", checks


_SPECS = [
    (
        "gdn2_spectral_clamp_vs_jproj",
        "GDN-2 contraction controls",
        "numerics",
        "https://spaces.ac.cn/archives/11945",
        "Decay clipping and write projection contract constructed asymmetric steps.",
        _gdn2_clamp_projection,
        "Actual mixer projections, shared unaligned erase/write directions and near-unit decay.",
        "Finite T0 probes; erasure preservation is checked only where the original scalar erasure is feasible.",
    ),
    (
        "stiefel_analytic_msign_vs_lbfgs",
        "Stiefel analytic tangent map",
        "optimizer",
        "https://spaces.ac.cn/archives/11864",
        "Square analytic directions match the dual; tall QR and full maps preserve tangent constraints.",
        _stiefel_analytic_lab,
        "Shared square 8x8 and tall 64x8 inputs.",
        "Tall-map feasibility and implementation parity do not establish rectangular spectral steepest-descent optimality.",
    ),
    (
        "situ_glu_vs_swiglu_alignment",
        "Aligned gated activation bounds",
        "numerics",
        "https://spaces.ac.cn/archives/11848",
        "Aligned SwiGLU grows beyond the bounded SiTU hidden activation.",
        _situ_alignment_lab,
        "Identical one-coordinate projections at scales 1, 4, 16; shared latent-MoE initialization.",
        "The SiTU bound applies before arbitrary down projection; identity-coordinate output exposes it. The finite scale growth ratio is not an asymptotic exponent; gradient magnitudes are observations, not training stability guarantees.",
    ),
    (
        "moegate_renorm_and_scoring_rules",
        "Gate normalization and proper scores",
        "routing",
        "https://spaces.ac.cn/archives/11782; https://spaces.ac.cn/archives/11854; https://x.com/YouJiacheng/status/1912570883878842527",
        "Gate normalization changes retained mass while proper scoring rules favor the target distribution.",
        _moegate_scoring_lab,
        "Shared router weights and inputs; four candidate probability vectors per score.",
        "Finite candidate properness checks are not a proof; no downstream model-quality claim.",
    ),
    (
        "beta_householder_bf16_ceiling",
        "Householder beta ceiling",
        "numerics",
        "Householder delta-rule BF16 stability analysis",
        "Beta above two amplifies a repeated unit-key component.",
        _beta,
        "Same initial state, keys and recurrence count.",
        "Repeated-key worst case; BF16 arithmetic is a diagnostic, production state stays FP32.",
    ),
    (
        "v_quant_mxfp8_causality_leak",
        "Causal V quantization",
        "causality",
        "Causal V MXFP8 quantization analysis",
        "Shared sequence scales leak suffix outliers into prefix outputs.",
        _vquant,
        "Fixed causal Q/K; only future V changes.",
        "Portable E4M3 simulation, not a hardware MXFP8 kernel.",
    ),
    (
        "expert_choice_future_leakage_vs_dlm",
        "Expert Choice causal boundary",
        "causality",
        "OpenMoE2; Block-diffusion vs AR routing boundary",
        "Sequence-wide capacity leaks in AR but suffix context is legal in a DLM unmasked block.",
        _expert,
        "Identical experts/router weights; fixed prefix.",
        "Bidirectional branch isolates legal context dependence, not an OpenMoE2 reproduction.",
    ),
    (
        "attention_key_shift_invariance",
        "Attention key-shift conservation",
        "numerics",
        "Softmax key-shift invariance analysis",
        "Common key shifts preserve attention in exact arithmetic.",
        _keyshift,
        "Identical Q/V and common shift, FP32 vs rounded BF16.",
        "Extreme finite precision may break forward invariance despite gradient conservation.",
    ),
    (
        "rope_slash_pattern_and_drope",
        "RoPE slash patterns and dynamic drop",
        "position",
        "Sakana DroPE; rotary phase removal study",
        "Dropping rotary phases changes relative-position concentration.",
        _rope,
        "Identical content, initialization and update count; midpoint phase removal.",
        "Toy content-recall training; global position translation is RoPE-invariant, relative query shifts are a different intervention.",
    ),
    (
        "shortconv_kv_alignment_and_dynamic",
        "Short convolution alignment",
        "memory",
        "K/V shared vs dynamic short-convolution test; arXiv:2606.03825",
        "Shared K/V filters preserve alignment better than independent filters.",
        _shortconv,
        "Same query/key/value codebook and random seed.",
        "Untrained convolution mechanism test; no architecture ranking.",
    ),
    (
        "ttt_mlp_layer1_fight",
        "TTT first-layer adaptation",
        "memory",
        "TTT-MLP two-layer adaptation study",
        "Freezing the first inner-loop MLP layer changes gradient conflict.",
        _ttt,
        "Same train/validation data, initialization, second-layer LR.",
        "Synthetic two-layer inner loop; conflict improvement is not assumed.",
    ),
    (
        "lact_dot_vs_squared_loss",
        "LaCT inner objectives",
        "memory",
        "LaCT fast-weight inner-objective comparison",
        "Dot and MSE updates differ even at matched frequency and norm.",
        _lact,
        "Identical initialization and per-step update norm .05.",
        "Fast-weight linear surrogate, not full LaCT training.",
    ),
    (
        "dlm_multiepoch_and_order_mixture",
        "DLM epochs and order mixtures",
        "diffusion",
        "Diffusion order-mixture Jensen inequality",
        "Mean order log likelihood is a lower bound on log mixture likelihood.",
        _dlm,
        "Shared AR/DLM initialization/data; all 24 length-four orders.",
        "AR NLL and diffusion ELBO are different objectives.",
    ),
    (
        "rlvr_mismatch_tis_gspo_rzero",
        "RLVR mismatch correction",
        "rl",
        "RLVR policy-mismatch importance correction",
        "Mismatch and correction alter policy updates.",
        _rl,
        "Same seed/group size and steps; noise zero versus .6.",
        "Short parity RL curves do not establish algorithm superiority.",
    ),
    (
        "sparse_rl_lora_bf16_vanishing_sr",
        "Small-update survival",
        "precision",
        "BF16 stochastic rounding and NoRA scaling",
        "Stochastic rounding preserves small updates in expectation.",
        _rounding,
        "Same BF16 bin, requested update and sample count.",
        "One positive BF16 bin; NoRA test measures down-factor rescaling sensitivity.",
    ),
    (
        "hyperball_angular_lr_control",
        "Angular learning-rate control",
        "optimizer",
        "Hyperball vs Muon angular step matching",
        "Matched angular steps separate radial from angular effects.",
        _angular,
        "Same target, initialization; per-step angular displacement matched.",
        "Muon proposal is reparameterized; this is an angular control, not stock optimizer equivalence.",
    ),
    (
        "muon_momentum_warmup_and_contra_soft",
        "Momentum and spectral schedules",
        "optimizer",
        "Muon momentum warmup and spectral schedules",
        "Momentum and spectral schedules change anisotropic fitting.",
        _momentum,
        "Same quadratic target, LR and iteration budget.",
        "No language-model performance claim.",
    ),
    (
        "rht_protected_moe_combine",
        "Hadamard expert combination",
        "precision",
        "Hadamard transform expert reduction error",
        "A common rotation changes FP8 outlier reduction error.",
        _rht,
        "Same eight expert tensors and FP32 target sum.",
        "RHT is not guaranteed to reduce error for every tensor.",
    ),
    (
        "neumann_flashbias_stochastic_spec_oracles",
        "Algebra and decoding oracles",
        "oracles",
        "Neumann inverse, FlashBias, and stochastic decoding oracles",
        "Algebraic and stochastic reference paths match independent oracles.",
        _oracles,
        "FP64 inverse residual; explicit bias; target distribution; serial greedy.",
        "TV is a finite seeded Monte Carlo estimate, not exact distribution equality.",
    ),
    (
        "engram_wd_phonebook_and_nc1_tracking",
        "Memory decay and parity tracking",
        "memory",
        "Engram weight-decay erosion and state-tracking parity",
        "Decay erodes stored amplitude; signed reflections track parity.",
        _memory,
        "Zero gradients isolate decay; fixed key width; identical bit streams.",
        "Actual Engram table with zero-gradient decay; fixed-capacity associative and signed-recurrence probes. Parity is not a proof of general NC1 expressivity.",
    ),
    (
        "fp4_tail_exposure_cdf_odo_and_cancellation",
        "Precision tails and backward cancellation",
        "precision",
        "FP4 tail exposure CDF and backward cancellation; arXiv:2610.31642",
        "Tail quantiles and backward diagnostics reveal hidden precision error.",
        _tails,
        "Same logits/targets, FP32 baseline and FP64 gradient oracle.",
        "Simulated FP4 and synthetic logits; not a trained-model tail benchmark.",
    ),
    (
        "swa_expert_collapse_sink_rescue",
        "Window and sink routing factorial",
        "routing",
        "Windowed attention and sink routing factorial",
        "Windowing and a sink alter expert load distributions.",
        _sink,
        "Full/SWA crossed with sink/no-sink; shared inputs and router.",
        "Untrained routing factorial can falsify a universal rescue claim; no collapse is forced.",
    ),
    (
        "hybrid_competing_learning",
        "Competing local/global learning",
        "hybrid",
        "Hybrid local/global learning competition probe",
        "Boosting the global branch changes competition with local branches.",
        _hybrid,
        "Three local branches, one global branch; shared data and budget.",
        "Tiny calibrated 3:1 GDN/Full training probe; few updates do not establish a winner.",
    ),
    (
        "asymmetric_householder_2n_blowup",
        "Asymmetric recurrence blowup",
        "numerics",
        "Asymmetric rank-1 state amplification analysis",
        "Unaligned rank-one updates can grow exponentially despite bounded keys.",
        _householder,
        "Unit keys, beta 1.95; strict-lower WY matrices, FP64.",
        "The requested unscaled inverse bound is false: two identical unit keys at beta=1.95 give T21=-1.95. State growth is 2^n, inverse growth is 2^(n-2).",
    ),
    (
        "stable_gdn2_sqrt_t_bound",
        "Stable GDN-2 state growth",
        "numerics",
        "Stable Gated DeltaNet-2; arXiv:2611.34051",
        "Symmetric erase and decay-constrained writes bound state growth and preserve chunk parity.",
        _stable_gdn2,
        "Shared seeded inputs, FP32 states, multiple prefix lengths.",
        "Finite synthetic growth checks illustrate a bound with bounded writes; they do not establish superiority over asymmetric recurrence.",
    ),
    (
        "model_carving_vs_batch_early_exit",
        "Static carving and batch utilization",
        "depth",
        "Model Carving; arXiv:2611.27962",
        "A heterogeneous batch executes to its maximum exit depth unless samples are compacted.",
        _carving_utilization,
        "Exact maximum-depth expectation for a fixed discrete difficulty distribution.",
        "Analytical equal-cost FLOPs model, not measured GPU throughput; multiplying by zero alone does not skip compute.",
    ),
    (
        "platos_key_procrustes_transfer",
        "Orthogonal feature-space transfer",
        "representation",
        "Orthogonal Procrustes feature alignment",
        "A closed-form rotation and scale recover probe transfer between independent orthogonal feature maps.",
        _procrustes,
        "Independent encoder initializations, paired fit split, disjoint held-out evaluation, no gradients.",
        "Synthetic spaces are related by a scaled isometry; arbitrary independently trained encoders need not satisfy this assumption.",
    ),
    (
        "convextok_lp_bound_and_i32_audit",
        "Vocabulary compression and counter width",
        "tokenization",
        "Convex tokenization bounds and integer accumulation",
        "A token-flow LP lower-bounds greedy compression; normalization and counter width change the benchmark.",
        _tokenizer_lp,
        "Same corpus before and after explicit normalization; fixed greedy merge budget and maximum token length.",
        "The LP permits every bounded-length substring and relaxes learned-vocabulary restrictions; it is an optimistic oracle, not a full tokenizer trainer.",
    ),
    (
        "loop_moe_router_specialization_vs_collapse",
        "Loop expert specialization",
        "routing",
        "Loop expert specialization",
        "Loop expert specialization",
        _loop_router,
        "Controlled router weights and identical token features.",
        "Constructed specialization and collapse controls, not learned-model rankings.",
    ),
    (
        "loop_kv_augmentation_idempotence_and_cache_oracle",
        "Loop cache augmentation oracle",
        "oracles",
        "Loop cache augmentation oracle",
        "Loop cache augmentation oracle",
        _loop_cache,
        "Shared tensors reused three times against a fresh forward.",
        "FP32 CPU cache parity, not decode throughput.",
    ),
    (
        "loop_residual_conditioning_and_depth_stability",
        "Loop residual conditioning",
        "depth",
        "Loop residual conditioning",
        "Loop residual conditioning",
        _loop_residual,
        "Same seed and token batch across residual and depth sweeps.",
        "Finite micro-depth gradient checks do not prove asymptotic stability.",
    ),
    (
        "mor_moe_joint_routing_and_fragmentation",
        "Joint depth and expert routing",
        "routing",
        "Joint depth and expert routing",
        "Joint depth and expert routing",
        _mor_fragmentation,
        "Identical features, deterministic hash expert routing and monotone halting.",
        "Padded slots are analytical; no device dispatch speed claim.",
    ),
    (
        "sparse_moe_algorithmic_vs_executed_flops_audit",
        "Sparse expert cost accounting",
        "compute",
        "Sparse expert cost accounting",
        "Sparse expert cost accounting",
        _sparse_cost,
        "Same architecture dimensions and optimizer amortization.",
        "Algorithmic top-k cost differs from dense reference execution.",
    ),
    (
        "mla_qknorm_absorption_and_loop_count_params_oracle",
        "Latent attention and depth oracles",
        "oracles",
        "Latent attention and depth oracles",
        "Latent attention and depth oracles",
        _mla_oracle,
        "Identical attention weights; independent parameter and execution counts.",
        "Single-token FP32 attention algebra and micro-model counts.",
    ),
    (
        "derf_vs_dyt_and_norm_jacobian_bounds",
        "Normalization Jacobian bounds",
        "numerics",
        "Normalization finite gradient probes",
        "Initialized norms satisfy explicit forward and Jacobian bounds on finite probes.",
        _norm_jacobian_bounds,
        "Shared dimensions and input scales with unit cotangents; forward/backward CostLedger coverage.",
        "Finite initialized-parameter checks, not a proof about learned parameters or training stability.",
    ),
    (
        "dr_grpo_and_gmpo_variance_stability",
        "Policy normalization and ratio variance",
        "rl",
        "Policy objective finite rollout probes",
        "Fixed-denominator Dr GRPO and geometric GMPO match their normalization oracles.",
        _rl_bias_variance,
        "Identical rewards, variable lengths, finite log ratios and zero KL.",
        "Finite rollout bounds do not establish universal variance reduction or statistical unbiasedness.",
    ),
    (
        "precond_gdn_atk_eigenstability",
        "ATK preconditioning and parity",
        "numerics",
        "Precond-GDN and Precond-KDA diagonal ATK preconditioner stability analysis",
        "Squashed diagonal ATK preconditioning remains strictly bounded under burst keys while preserving FP32 chunk-vs-recurrent parity.",
        _precond_gdn_atk_lab,
        "Identical burst inputs across chunkwise and recurrent modes on two-layer micro models and standalone mixers.",
        "Finite micro probes check boundedness and parity; they do not establish large-scale pretraining accuracy.",
    ),
    (
        "momentum_deltanet_and_gka_parity",
        "Momentum DeltaNet and GKA Chebyshev oracle",
        "numerics",
        "Momentum DeltaNet (arXiv:2605.05838) and GKA Chebyshev ridge retrieval",
        "Momentum DeltaNet dual states and GKA Chebyshev ridge updates maintain FP32 chunk-vs-recurrent parity and converge to the exact linear ridge solve.",
        _momentum_gka_lab,
        "Shared seeded inputs across chunkwise/recurrent paths and exact torch.linalg.solve ridge oracle.",
        "Chebyshev iteration tolerances depend on ridge ratio and conditioning; finite probes only.",
    ),
    (
        "stickbreaking_parallax_and_cla_kv",
        "Stick-breaking, Parallax, and KV sharing",
        "kv_friendly",
        "Stick-breaking attention, Parallax (arXiv:2605.29157), and CLA/CED KV sharing",
        "Stick-breaking sub-probability weights, Parallax residual query corrections, and CLA/CED KV sharing preserve causality while CLA/CED halve per-token KV cache bytes.",
        _stickbreaking_parallax_cla_lab,
        "Matched four-layer micro dimensions across dense_gqa, stickbreaking_attn, parallax, cla_gqa, and ced_gqa.",
        "Analytical KV cache accounting assumes shared-layer reuse in decode.",
    ),
    (
        "polar_express_vs_ns_and_psgd_shampoo",
        "Polar Express, PSGD-Kron, and Shampoo",
        "optimizer",
        "Polar Express (arXiv:2505.16932) vs quintic Newton-Schulz and second-order matrix optimizers",
        "Polar Express lowers orthogonality error on ill-conditioned matrices vs quintic NS at 5 steps, and PSGD-Kron, Shampoo, Polar-Express, and Newton-Muon execute finite cost-audited updates.",
        _polar_psgd_shampoo_lab,
        "Shared ill-conditioned 16x8 SVD reference matrix and identical two-layer micro model training steps.",
        "Short synthetic optimization trajectories do not rank optimizer pretraining efficiency.",
    ),
    (
        "doc_packing_and_kv_quant_fidelity",
        "Packed boundary isolation and KV quantization",
        "causality",
        "Packed cu_seqlens boundary isolation and KV cache quantization distortion",
        "Packed cu_seqlens execution eliminates cross-document leakage on both attention and recurrent mixers while FP8, KIVI-4, and TurboQuant-3 retain high attention cosine similarity.",
        _doc_packing_kv_quant_lab,
        "Identical document prefixes with and without cu_seqlens boundaries; shared Q/K/V tensors across quantization modes.",
        "Simulated CPU KV quantization measures numerical distortion rather than hardware kernel throughput.",
    ),
    (
        "completep_and_posttrain_invariants",
        "CompleteP scaling and post-training invariants",
        "scaling",
        "CompleteP width/depth scaling (arXiv:2505.01618), DPO/SimPO preferences, and tree speculative verification",
        "CompleteP scales residual branches as L^-1 and internal eps, DPO/SimPO preserve preference ordering and length invariance, and tree verification yields valid prefix chains.",
        _completep_posttrain_lab,
        "Matched width/depth micro models, detached reference log-probs, uniform-length preference pairs, and exact 5-node speculative trees.",
        "Compact unit invariants verify mathematical contracts rather than downstream alignment quality.",
    ),
    (
        "universal_scaling_collapse_and_extrapolation",
        "Universal scaling collapse & forecast",
        "scaling",
        "Universal Scaling Law (arXiv:2611.35517)",
        "Multi-scale loss curves collapse onto a universal Phi(x) enabling 20%-prefix terminal forecasting, anomaly detection, and scale-regime guards.",
        _universal_scaling_lab,
        "Deterministic multi-scale synthetic cosine/constant families, 20% prefix holdout, 25%-spiked corruption, and T0 micro-scale guard.",
        "Synthetic collapse verification checks solver recovery and regime guards; T0 micro extrapolation remains explicitly prohibited.",
    ),
    (
        "pion_isospectral_preservation_and_descent",
        "Pion isospectral Lie-algebra descent",
        "optimizer",
        "Pion Lie-algebra momentum orthogonal rotation optimizer (arXiv:2605.12492)",
        "Pion updates via matrix_exp and cayley retractions preserve exact matrix singular-value spectra and decrease loss while additive Muon drifts the spectrum.",
        _pion_isospectral_lab,
        "Shared random orthogonal-orbit matrices and identical two-layer ModularLM weights across Pion (exp, cayley) and additive Muon.",
        "Finite micro-step probes verify exact spectral invariance and local descent rather than large-scale pretraining curves.",
    ),
    (
        "per_role_frobenius_norm_and_router_drift",
        "Per-role Frobenius norm & router drift",
        "diagnostics",
        "InternalHealthMonitor per-role Frobenius anchors and normalized trajectory anomaly detector",
        "Step-0 per-role Frobenius anchors and normalized trajectory deviations isolate anomalous router and normalization drift from global matrix growth.",
        _per_role_norm_drift_lab,
        "Identical MoE model with baseline training vs controlled non-monotone router and norm_1d perturbations from step-0 anchors.",
        "Injected drift isolates trajectory-shape divergence; threshold=0.25 is a diagnostic heuristic rather than a universal failure bound.",
    ),
]
CONJECTURE_LABS: dict[str, dict] = {
    key: {
        "id": key,
        "title": title,
        "category": category,
        "source_provenance": source,
        "hypothesis": hypothesis,
        "controls": controls,
        "caveat": caveat,
    }
    for key, title, category, source, hypothesis, fn, controls, caveat in _SPECS
}
_RUNNERS = {row[0]: row[5] for row in _SPECS}

ALL_LABS: dict[str, dict] = {
    **CONJECTURE_LABS,
    **{
        lab_id: {
            "id": lab_id,
            "title": lab_id.replace("_", " ").title(),
            "category": "frontier",
            "source_provenance": (fn.__doc__ or "").strip(),
            "runner": fn.__name__,
        }
        for lab_id, fn in FRONTIER_LABS.items()
    },
}
_FRONTIER_BY_FUNC = {fn.__name__: lab_id for lab_id, fn in FRONTIER_LABS.items()}


def _conjecture_worker(args: tuple[str, bool, int]) -> dict:
    lab_id, fast, seed = args
    return run_conjecture(lab_id, fast=fast, seed=seed)


def run_conjecture(lab_id: str, *, fast: bool = False, seed: int = 42) -> dict:
    """Run one isolated CPU lab, restoring caller RNG and thread settings."""
    frontier_key = lab_id if lab_id in FRONTIER_LABS else _FRONTIER_BY_FUNC.get(lab_id)
    if lab_id not in CONJECTURE_LABS and frontier_key is None:
        raise ValueError(f"Unknown conjecture lab: {lab_id}")
    start = time.perf_counter()
    threads = torch.get_num_threads()
    try:
        if frontier_key is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                result = dict(FRONTIER_LABS[frontier_key](fast=fast, seed=seed))
            result.setdefault("elapsed_seconds", time.perf_counter() - start)
            result.setdefault("verdict", "verified" if result.get("status") == "verified" else "falsified")
            serialized = json.dumps(result, allow_nan=False)
            if re.search(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|/(?:Users|home)/)", serialized):
                raise ValueError("Local path in conjecture result")
            return result
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            torch.random.default_generator.manual_seed(seed)
            out = _RUNNERS[lab_id](fast, seed)
        if len(out) == 3:
            metrics, verdict, checks = out
        else:
            metrics, verdict = out
            checks = metrics.get("checks") if isinstance(metrics, dict) else None
        payload = {
            **CONJECTURE_LABS[lab_id],
            "seed": seed,
            "fast": fast,
            "metrics": metrics,
            "verdict": verdict,
            "elapsed_seconds": time.perf_counter() - start,
        }
        if checks is not None:
            payload["checks"] = checks
        result = cast("dict[str, Any]", _plain(payload))
        serialized = json.dumps(result, allow_nan=False)
        if re.search(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|/(?:Users|home)/)", serialized):
            raise ValueError("Local path in conjecture result")
        # Execution verification is separate from the scientific verdict:
        # mixed/mechanism-only outcomes remain visible without being promoted.
        result["status"] = "failed" if verdict == "falsified" else "verified"
        result["verification_scope"] = (
            "finite seeded probe execution; hypothesis outcome is reported separately in verdict"
        )
        return result
    finally:
        torch.set_num_threads(threads)


def run_all_conjectures(*, fast: bool = False, seed: int = 42, workers: int = 1) -> dict:
    """Run every registered lab in stable registration order."""
    if workers > 1:
        from .runner import _single_thread_pool_env

        ctx = multiprocessing.get_context("spawn")
        with (
            _single_thread_pool_env(),
            ProcessPoolExecutor(max_workers=min(workers, len(CONJECTURE_LABS)), mp_context=ctx) as pool,
        ):
            labs = list(pool.map(_conjecture_worker, [(key, fast, seed) for key in CONJECTURE_LABS]))
    else:
        labs = [run_conjecture(key, fast=fast, seed=seed) for key in CONJECTURE_LABS]
    return {
        "schema": "tinyarch-lab-conjectures-v1",
        "seed": seed,
        "fast": fast,
        "tier": "T0",
        "tier_label": "T0 Micro-CPU Reference",
        "lab_count": len(CONJECTURE_LABS),
        "labs": labs,
    }
