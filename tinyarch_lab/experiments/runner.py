"""Small deterministic mechanism benchmarks, not checkpoint-quality comparisons.

Synthetic tokens represent bytes, so BPB is CE / log(2). T0-v2 uses
single-epoch non-repeating batch streams, unweighted evaluation probes,
matched WSD-SH LR tuning for optimizer comparisons, multi-seed CRN uncertainty
estimates, MDS-6 diagnostics, and FairnessLedger admission checks. Calibration
uses the actual optimizer-step token budget consistently for anchors and
candidates (with optimizer comparisons disclosing both the 4096-token
large-batch amortized baseline ``optimizer_step_flops_overhead_pct`` and the
actual single-step micro-batch ``actual_step_opt_overhead_pct``); FLOPs admission
and parameter/cache alignment are reported separately. Unmatched candidates
remain descriptive runs and MUST NOT be treated as isoFLOP winners. Timings are
measured CPU times; systems sweeps are explicitly analytical estimates.
"""

from __future__ import annotations

import heapq
import math
import multiprocessing
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.optim.optimizers import SUPPORTED_OPTIMIZERS, build_optimizer
from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity, run_parity_suite
from tinyarch_lab.optim.telemetry import InternalHealthMonitor
from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
from tinyarch_lab.protocol.compute import LINEAR_MIXERS, OPTIMIZER_COST_KEYS, audit_model_cost
from tinyarch_lab.protocol.fairness import apply_holm_bonferroni_to_ledgers, detect_config_confounders
from tinyarch_lab.protocol.fingerprint import ast_source_hash
from tinyarch_lab.protocol.spec import Protocol, cumulative_decay_exposure
from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon
from tinyarch_lab.scaling.isoflop import fit_chinchilla_power_law, verify_scaling_ladder

from .fair_sweep import aggregate_seed_health, evaluate_run_fairness, run_multiseed_crn, select_anchored_lr

CRN_DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 2026)


def _select_disjoint_hpo_seed(seeds: Sequence[int], start: int = 7) -> int:
    """Choose the first integer HPO seed >= ``start`` strictly disjoint from ``seeds``."""
    used = {int(s) for s in seeds}
    candidate = int(start)
    while candidate in used:
        candidate += 1
    return candidate


def _resolve_comparison_status(
    admitted: bool,
    cost_ok: bool,
    fairness: Mapping[str, Any],
    multi_seed: bool,
) -> str:
    """Map cost/protocol admission and FairnessLedger badge to a consistent comparison_status."""
    reasons = list(fairness.get("disqualification_reasons") or ())
    if "missing_or_invalid_cumulative_flops_err" in reasons:
        return f"descriptive_only: {', '.join(reasons)}"
    if not cost_ok:
        return "descriptive_only: cost tolerances not met"
    if not fairness.get("protocol_valid"):
        disq = list(fairness.get("disqualification_reasons") or ())
        return f"descriptive_only: {', '.join(disq[:2]) or 'protocol_not_valid'}"
    if not multi_seed:
        return "descriptive_only: single CRN seed"
    badge = str(fairness.get("badge", "")).upper()
    if badge == "ANCHOR" and admitted and fairness.get("admitted"):
        return "anchor"
    if badge in ("ADMITTED", "ORACLE_VERIFIED") and admitted and fairness.get("admitted"):
        return "admitted"
    if badge == "WITHIN_NOISE":
        return "within_noise"
    if badge == "INFERIOR":
        return "inferior"
    disq = list(fairness.get("disqualification_reasons") or ())
    return f"descriptive_only: {', '.join(disq[:2]) or 'protocol_not_valid'}"


DEFAULT_PRESETS = (
    # Core 65 baseline + study presets
    "dense_gqa",
    "dense_mha",
    "gdn",
    "kda",
    "deltanet",
    "stable_gdn2",
    "gla",
    "mamba2",
    "mamba3",
    "rwkv7",
    "block_attnres",
    "attnres",
    "attnres_canon_abcd",
    "mhc",
    "mhc_lite",
    "denseformer_gqa",
    "laurel_gqa",
    "dsa",
    "nsa",
    "moba",
    "seer",
    "dsa_moe",
    "hybrid_kda_mla_3_1",
    "hybrid_gdn_full_3_1",
    "hymba",
    "qwen3_next_hybrid",
    "t3_hybrid_kda_dsa_moe",
    "mla",
    "tpa",
    "yoco",
    "yoco_pp",
    "moe_aux_free",
    "remoe",
    "deepseek_v3_group_moe",
    "latent_moe",
    "moe_attnres",
    "engram_gqa",
    "hnet_chunk_gqa",
    "derf_gqa",
    "gated_attention",
    "loop_prc",
    "t3_looped_moe",
    "loop_foil",
    "loop_prc_moe",
    "loop_loom_moe",
    "loop_latent_moe",
    "loop_hybrid_kda_mla_moe",
    "loop_attnres_moe",
    "loop_engram_moe",
    "k3",
    "mudd_gqa",
    "stable_gdn2_jproj",
    "nanogpt_speedrun",
    "situ_glu_gqa",
    "paired_head_gqa",
    "precond_gdn",
    "momentum_deltanet",
    "gka",
    "stickbreaking_attn",
    "parallax",
    "gated_mla",
    "cla_gqa",
    "powlu_gqa",
    "llama4_irope",
    "gemma4_hybrid",
    # 31 previously omitted flagship / study presets
    "dense_full",
    "dense_sssl",
    "dense_mqa",
    "residual_standard",
    "hc",
    "simplehc",
    "msar",
    "attnres_full_canon_abcd",
    "loop_ut_act",
    "loop_fixed_recursive",
    "loop_huginn",
    "loop_ouro",
    "loop_deeploop",
    "loop_mor",
    "loop_loopformer",
    "loop_circle",
    "qsa",
    "elu_qknorm",
    "gsa_qknorm",
    "retnet",
    "gdn_hybrid",
    "gdn_hybrid_swa",
    "deltanet_hybrid",
    "kda_hybrid",
    "qsa_hybrid",
    "moba_hybrid",
    "mla_qknorm",
    "mla_nope_qknorm",
    "gated_attention_headwise",
    "xsa",
    "inkling_rel",
    # 14 v0.6.0 new flagship / MoE / residual / hybrid presets
    "hydra",
    "canon_depth_lab",
    "ngram_canon_attnres",
    "sconv_out",
    "sconv_dynamic_out",
    "ihc",
    "gdn_hybrid_swa512",
    "gdn_hybrid_1_1",
    "pko_gqa",
    "grug_moe",
    "grug_moe_hc",
    "grug_moe_mhc",
    "grug_moe_simplehc",
    "grug_moe_ihc",
)

_MOE_TRACK_PRESETS = frozenset(
    {
        "deepseek_v3_group_moe",
        "qwen3_moe_gated_shared",
        "latent_moe",
        "remoe",
        "dsa_moe",
        "moba_moe",
        "tpa_moe",
        "hybrid_gdn2_dsa_moe",
        "engram_moe",
        "pkm_moe",
    }
)

_SPARSE_MIXERS = frozenset(
    {
        "dsa",
        "nsa",
        "moba",
        "qsa",
        "seer",
        "cobs",
        "cat_attn",
        "dosa",
        "infllm_v2",
        "twilight",
    }
)

_HYPERBALL_OPTIMIZERS = frozenset({"muonh", "hyperball_hybrid"})

_CALIBRATION_CACHE: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}


def preset_track(preset: str, config: LMConfig | None = None) -> str:
    """Return 'moe' or 'dense' track identifier for leaderboard/reporting splits."""
    if (
        preset.startswith(("grug_moe", "moe_"))
        or preset in _MOE_TRACK_PRESETS
        or (preset.startswith("loop_") and "moe" in preset)
        or (preset.startswith("t3_") and "moe" in preset)
        or (config is not None and config.ffn in ("moe", "latent_moe"))
    ):
        return "moe"
    return "dense"


@contextmanager
def _cpu_run(seed=42):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        torch.set_num_threads(threads)


@contextmanager
def _single_thread_pool_env():
    """Ensure spawned child workers inherit single-thread BLAS/OpenMP and short AF_UNIX TMPDIR."""
    keys = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    prev = {k: os.environ.get(k) for k in keys}
    prev_tmpdir = os.environ.get("TMPDIR")
    prev_tempdir = tempfile.tempdir
    try:
        for k in keys:
            os.environ[k] = "1"
        if (
            os.name == "posix"
            and len(tempfile.gettempdir().encode("utf-8")) > 64
            and os.path.isdir("/tmp")
            and os.access("/tmp", os.W_OK | os.X_OK)
        ):
            os.environ["TMPDIR"] = "/tmp"
            tempfile.tempdir = None
        yield
    finally:
        for k, val in prev.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        if prev_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = prev_tmpdir
        tempfile.tempdir = prev_tempdir


def _json_value(value):
    if isinstance(value, torch.Tensor):
        return _json_value(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Benchmark produced a nonfinite metric")
    return value


def _pool_map(fn, items: list[Any], workers: int, pool: ProcessPoolExecutor | None = None) -> list[Any]:
    if pool is not None and len(items) > 1:
        return list(pool.map(fn, items))
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    ctx = multiprocessing.get_context("spawn")
    with (
        _single_thread_pool_env(),
        ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=ctx) as local_pool,
    ):
        return list(local_pool.map(fn, items))


def make_multitask_dataset(vocab_size=256, seq_len=96, n_train=96, n_val=32, seed=42):
    """Return train/val tensors [examples, seq_len] and next-token task masks.

    Every sequence embeds phonebook entries, randomly ordered queries, and
    four-token induction patterns scaled proportionally with ``seq_len`` so
    longer extrapolation sequences preserve structured-token entropy density.
    Held-out rows use independent draws; values cannot be inferred from a
    fixed key-to-value mapping.
    """
    if vocab_size < 32 or seq_len < 32 or min(n_train, n_val) < 1:
        raise ValueError("Require vocab_size >= 32, seq_len >= 32 and nonempty splits")
    gen = torch.Generator().manual_seed(seed)
    n = n_train + n_val
    raw = torch.empty(n, seq_len + 1, dtype=torch.long)
    q = vocab_size // 4
    raw[:, :2] = torch.randint(0, q, (n, 2), generator=gen)
    for t in range(2, seq_len + 1):
        noise = torch.multinomial(torch.tensor([0.65, 0.25, 0.10]), n, replacement=True, generator=gen)
        raw[:, t] = (raw[:, t - 1] + raw[:, t - 2] // 4 + 1 + noise) % q
    n_pairs = min(q, max(4, (4 * seq_len) // 64))
    n_queries = min(n_pairs, max(2, (2 * seq_len) // 64))
    n_induction = max(1, seq_len // 64)
    query_start = seq_len - 3 * n_queries + 1
    mqar = torch.zeros(n, seq_len, dtype=torch.bool)
    induction = torch.zeros_like(mqar)
    for row in range(n):
        keys = torch.randperm(q, generator=gen)[:n_pairs] + q
        vals = torch.randint(2 * q, 3 * q, (n_pairs,), generator=gen)
        raw[row, 1 : 1 + 2 * n_pairs : 2], raw[row, 2 : 2 + 2 * n_pairs : 2] = keys, vals
        if n_induction == 1:
            pattern = torch.randperm(q, generator=gen)[:4] + 3 * q
            start = seq_len // 2 - 3
            raw[row, start : start + 4] = pattern
            copy = query_start - 5
            raw[row, copy : copy + 4] = pattern
            induction[row, copy + 1 : copy + 3] = True
        else:
            pat_base = 2 * n_pairs + 2
            for j in range(n_induction):
                pattern = torch.randperm(q, generator=gen)[:4] + 3 * q
                p_start = pat_base + j * 8
                copy = query_start - 5 * (n_induction - j)
                raw[row, p_start : p_start + 4] = pattern
                raw[row, copy : copy + 4] = pattern
                induction[row, copy + 1 : copy + 3] = True
        query_positions = [query_start + 3 * k for k in range(n_queries)]
        for pos, idx in zip(query_positions, torch.randperm(n_pairs, generator=gen)[:n_queries]):
            raw[row, pos : pos + 2] = torch.stack((keys[idx], vals[idx]))
            mqar[row, pos] = True

    def split(lo, hi):
        return {
            "input_ids": raw[lo:hi, :-1].clone(),
            "targets": raw[lo:hi, 1:].clone(),
            "mqar_mask": mqar[lo:hi],
            "induction_mask": induction[lo:hi],
        }

    return {
        "train": split(0, n_train),
        "val": split(n_train, n),
        "metadata": {
            "seed": seed,
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "n_train": n_train,
            "n_val": n_val,
            "phonebook_pairs": n_pairs,
            "queries_per_sequence": n_queries,
            "induction_patterns": n_induction,
            "bpb_convention": "one synthetic token = one byte",
        },
    }


def _config(preset, seq_len=96, width=32, vocab_size=256):
    # At micro width, two loop repeats retain tied recurrence and permit cost matching.
    # Sparse/SWA parameters are bounded below seq_len so selective routing truncates keys.
    base = get_preset(preset)
    n_heads = 4
    if base.mixer == "mha" or base.n_kv_heads >= base.n_heads:
        n_kv_heads = n_heads
    elif base.mixer == "mqa" or base.n_kv_heads == 1:
        n_kv_heads = 1
    else:
        n_kv_heads = 2

    micro_options: dict[str, Any] = {}
    if base.loop_mode != "none":
        micro_options["loop_repeats"] = 2

    resolved_mixers = base.resolved_layer_mixers()
    sparse_block = max(4, min(base.sparse_block_size, max(4, seq_len // 12)))
    n_blocks = max(2, seq_len // sparse_block)
    if any(m == "swa" for m in resolved_mixers) and not getattr(base, "swa_scale_to_seq", False):
        if base.window_size >= seq_len or base.window_size > seq_len // 2:
            micro_options["window_size"] = max(4, min(base.window_size, max(4, seq_len // 3)))
    if any(m in _SPARSE_MIXERS for m in resolved_mixers):
        micro_options["sparse_block_size"] = sparse_block
        micro_options["sparse_topk"] = max(1, min(base.sparse_topk, max(1, n_blocks - 1), max(2, n_blocks // 2)))

    return get_preset(
        preset,
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=width,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=width // 4,
        d_ff=round(2.75 * width),
        n_layers=4,
        kv_lora_rank=max(8, width // 4),
        q_lora_rank=max(8, width // 2),
        rope_head_dim=min(8, width // 4),
        moe_expert_dim=max(8, width // 2),
        moe_latent_dim=max(8, width // 2),
        engram_dim=max(8, width // 2),
        engram_table_size=128,
        dsa_indexer_dim=8,
        **micro_options,
    )


def _stabilize_moe_routers(model: torch.nn.Module, std: float = 0.004) -> None:
    """Use matched small router initialization so MoE experts start balanced."""
    from tinyarch_lab.models.macro.moe import MoEFFN

    for mod in model.modules():
        if isinstance(mod, MoEFFN):
            with torch.no_grad():
                if mod.router is not None:
                    torch.nn.init.normal_(mod.router.weight, mean=0.0, std=std)
                for sr in getattr(mod, "step_routers", ()):
                    torch.nn.init.normal_(sr.weight, mean=0.0, std=std)


@torch.no_grad()
def _evaluate(model, split):
    model.eval()
    out = model(split["input_ids"], split["targets"])
    targets = split["targets"]
    nll = F.cross_entropy(out["logits"].float().flatten(0, 1), targets.flatten(), reduction="none")
    per_seq_bpb = (nll.reshape(targets.shape).mean(dim=-1) / math.log(2)).detach().cpu().tolist()
    pred = out["logits"].argmax(-1)
    metrics: dict[str, Any] = {
        "val_loss": float(nll.mean()),
        "val_bpb": float(nll.mean()) / math.log(2),
        "val_bpb_samples": [float(x) for x in per_seq_bpb],
    }
    for key in ("mqar", "induction"):
        mask = split[key + "_mask"]
        metrics[key + "_acc"] = float((pred[mask] == targets[mask]).float().mean())
    metrics["copy_induction"] = metrics["induction_acc"]
    return metrics


def _clip_gradients(
    model: torch.nn.Module,
    optimizer_name: str,
    matrix_ids: set[int],
    max_grad_norm: float | None,
) -> float:
    """Clip all trainable gradients uniformly and return the pre-clip global L2 norm."""
    del optimizer_name, matrix_ids
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    if max_grad_norm is None:
        sq = sum(float(p.grad.detach().float().square().sum()) for p in params)
        return math.sqrt(sq)
    return float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))


def _train(
    config,
    data,
    optimizer_name,
    steps,
    batch_size,
    seed,
    *,
    state_tracking=False,
    preflight_tolerance=0.01,
    lr_schedule="constant",
    lr=1e-3,
    min_lr=None,
    weight_decay=0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    collect_steps=None,
    probe_loss_weight=1.0,
    max_grad_norm: float | None = 1.0,
    optimizer_kwargs: dict[str, Any] | None = None,
    collect_mds6: bool = False,
    mds6_trials: int = 6,
    mds6_bootstrap: int = 200,
    extrap_val: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(probe_loss_weight) or probe_loss_weight < 1:
        raise ValueError("probe_loss_weight must be finite and >= 1")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    torch.random.default_generator.manual_seed(seed)
    model = build_model(config)
    _stabilize_moe_routers(model)
    parity = None
    if LINEAR_MIXERS.intersection(config.resolved_layer_mixers()):
        parity = check_chunk_vs_recurrent_parity(model, data["train"]["input_ids"][:2])
        parity["passed"] = parity["finite"] and parity["max_abs_diff"] < 1e-4
        if not parity["passed"]:
            raise ValueError(f"Chunk/recurrent preflight failed for {config.name}")
    roles = model.parameter_groups_by_role()
    nonmatrix = [p for p in roles["matrix_muon"] if p.ndim != 2]
    roles["matrix_muon"] = [p for p in roles["matrix_muon"] if p.ndim == 2]
    roles["router"].extend(nonmatrix)
    # The reference role inventory also labels convolution kernels as matrices.
    # Keep those kernels on AdamW; Muon is defined here only for hidden 2D maps.
    cast("Any", model).parameter_groups_by_role = lambda: roles
    build_kw = dict(optimizer_kwargs or {})
    if "qk_clip_tau" in build_kw and "tau" not in build_kw:
        build_kw["tau"] = build_kw.pop("qk_clip_tau")
    if optimizer_name == "muon_clip":
        build_kw.setdefault("tau", "auto")
    try:
        optimizer = build_optimizer(
            model,
            optimizer_name,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            total_steps=steps,
            **build_kw,
        )
    finally:
        del model.parameter_groups_by_role
    if optimizer_name in ("muont", "adamt"):
        from ..optim.optimizers import attach_toner_activation_hooks

        attach_toner_activation_hooks(model)
    for group in optimizer.param_groups:
        if group.get("role") in ("norm_1d", "gate_1d", "memory_no_wd"):
            group["weight_decay"] = 0.0
    matrix_ids = {id(p) for p in roles["matrix_muon"]}
    matrix_decay = next(
        (g["weight_decay"] for g in optimizer.param_groups if any(id(p) in matrix_ids for p in g["params"])),
        0.0,
    )
    monitor = InternalHealthMonitor()
    monitor.record_initial_anchors(model)
    curve, health_curve = [], []
    elapsed = 0.0
    train = data["train"]
    count = len(train["input_ids"])
    _FRONTIER_SCHEDULES = ("air", "variational_wn", "reciprocal_wd", "adam_elr", "scheduleless")
    if lr_schedule not in ("constant", "cosine", "wsd", "wsd_linear", *_FRONTIER_SCHEDULES):
        raise ValueError("Unknown benchmark learning-rate schedule")
    floor = (0.0 if lr_schedule in ("wsd_linear", "scheduleless") else lr / 10) if min_lr is None else min_lr
    if not 0 <= floor <= lr:
        raise ValueError("min_lr must be between zero and peak lr")
    warmup = min(5, max(1, steps // 10))
    decay_start = max(warmup, int(0.8 * steps)) if steps >= 4 else steps
    learning_rates = []
    for step in range(1, steps + 1):
        rate = lr
        if lr_schedule in _FRONTIER_SCHEDULES:
            from tinyarch_lab.train import learning_rate as _train_learning_rate

            rate = _train_learning_rate(
                step,
                steps,
                lr,
                warmup=warmup,
                schedule=lr_schedule,
                min_lr_ratio=floor / max(lr, 1e-12),
            )
        elif lr_schedule == "cosine":
            rate = (
                lr * step / warmup
                if step <= warmup
                else floor + (lr - floor) * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))) / 2
            )
        elif lr_schedule in ("wsd", "wsd_linear"):
            if step <= warmup:
                rate = lr * step / warmup
            elif step <= decay_start:
                rate = lr
            else:
                frac = (step - decay_start) / max(1, steps - decay_start)
                target_end = 0.0 if (lr_schedule == "wsd_linear" and min_lr is None) else floor
                rate = lr + (target_end - lr) * frac
        learning_rates.append(rate)
        lr_ratio = rate / max(lr, 1e-12)
        for group in optimizer.param_groups:
            group["lr"] = rate
            if "lr_ratio" in group:
                group["lr_ratio"] = lr_ratio
        idx = (torch.arange(batch_size) + (step - 1) * batch_size) % count
        x, y = train["input_ids"][idx], train["targets"][idx]
        collect = (step in collect_steps if collect_steps is not None else step % 5 == 0) or step == steps
        model.train()
        if hasattr(model, "set_step"):
            model.set_step(step)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if collect:
            monitor.snapshot_weights(model)
        out = model(x, y, collect_telemetry=collect)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError(f"Nonfinite loss: {config.name}, {optimizer_name}, step {step}")
        loss = out["loss"]
        if probe_loss_weight != 1:
            nll = (
                out["token_ce_loss"]
                if config.loop_mode == "ouro"
                else F.cross_entropy(out["logits"].float().flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
            )
            probe = train["mqar_mask"][idx] | train["induction_mask"][idx]
            weights = 1 + (probe_loss_weight - 1) * probe.to(nll.dtype)
            loss = loss - out["ce_loss"] + (nll * weights).sum() / weights.sum()
        loss.backward()
        pre_clip_norm = _clip_gradients(model, optimizer_name, matrix_ids, max_grad_norm)
        if hasattr(optimizer, "optimizers"):
            optimizer.step(step_fraction=(step - 1) / max(1, steps - 1))
        else:
            optimizer.step()
        model.update_moe_biases()
        elapsed += time.perf_counter() - started
        if collect:
            out["nll"] = F.cross_entropy(out["logits"].detach().float().flatten(0, 1), y.flatten(), reduction="none")
            health = _json_value(
                monitor.collect_step(
                    model,
                    out,
                    step,
                    compute_svd=step == steps,
                    pre_clip_grad_norm=pre_clip_norm,
                    loss=float(out["ce_loss"].detach()),
                )
            )
            health_curve.append(health)
            if hasattr(optimizer, "eval"):
                optimizer.eval()
            metrics = _evaluate(model, data["val"])
            if hasattr(optimizer, "train"):
                optimizer.train()
            curve_point = {k: v for k, v in metrics.items() if k != "val_bpb_samples"}
            curve.append({"step": step, "lr": rate, "train_loss": float(out["ce_loss"].detach()), **curve_point})
    if hasattr(optimizer, "eval"):
        optimizer.eval()
    if state_tracking:
        from tinyarch_lab.data.eval import evaluate_state_tracking_nc1

        probe = evaluate_state_tracking_nc1(model, config.vocab_size, min(16, config.seq_len), depth=8, seed=seed)
        metrics["state_track_acc"] = (
            sum(probe[key]["accuracy"] for key in ("parity", "modular_sum", "permutation_group")) / 3
        )
        metrics["state_tracking"] = metrics["state_track_acc"]
    mds6_diag: dict[str, Any] | None = None
    if collect_mds6:
        from tinyarch_lab.data.diagnostics import run_mds6_diagnostics

        mds6_diag = run_mds6_diagnostics(
            model,
            eval_seed=seed,
            n_trials=mds6_trials,
            allow_extrapolation=True,
            telemetry_history=health_curve,
            run_grad_probe=True,
            n_bootstrap=mds6_bootstrap,
        )
        if "state_tracking" not in metrics:
            metrics["state_tracking"] = float(mds6_diag["axis_scores"]["state_tracking"])
            metrics["state_track_acc"] = metrics["state_tracking"]
    if extrap_val is not None:
        from tinyarch_lab.models.pe import RotaryEmbedding

        saved_yarn_scales: list[tuple[Any, float]] = []
        saved_configs: list[tuple[Any, LMConfig]] = []
        try:
            if config.pe == "yarn":
                ext_seq = int(extrap_val["input_ids"].shape[1])
                ext_scale = max(1.0, float(ext_seq) / max(1, int(config.seq_len)))
                for mod in model.modules():
                    if isinstance(mod, RotaryEmbedding):
                        saved_yarn_scales.append((mod, float(mod.yarn_scale)))
                        mod.yarn_scale = ext_scale
                    if hasattr(mod, "config") and isinstance(mod.config, LMConfig):
                        saved_configs.append((mod, mod.config))
                        mod.config = mod.config.with_updates(yarn_scale=ext_scale)
            ext_metrics = _evaluate(model, extrap_val)
            metrics["extrap_val_bpb"] = float(ext_metrics["val_bpb"])
            metrics["extrap_mqar_acc"] = float(ext_metrics["mqar_acc"])
        except (RuntimeError, ValueError, IndexError):
            pass
        finally:
            for mod, prev_scale in saved_yarn_scales:
                mod.yarn_scale = prev_scale
            for mod, prev_cfg in saved_configs:
                mod.config = prev_cfg
    protocol = Protocol(
        f"synthetic-training-run-probe-weight-{probe_loss_weight:g}",
        "1",
        config.seq_len,
        config.vocab_size,
        batch_size * config.seq_len,
        steps * batch_size * config.seq_len,
        optimizer=optimizer_name,
        seed=seed,
        lr=lr,
        lr_schedule=lr_schedule,
        weight_decay=weight_decay,
        betas=betas,
        preflight_flops_tol=preflight_tolerance,
        eval_metrics=("val_loss", "val_bpb", "mqar_acc", "induction_acc")
        + (("state_track_acc",) if ("state_track_acc" in metrics) else ()),
    )
    out_dict = {
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint,
        "protocol": asdict(protocol),
        "protocol_fingerprint": protocol.fingerprint,
        "cumulative_decay_exposure": cumulative_decay_exposure(learning_rates, matrix_decay),
        "decay_exposure_by_group": [
            cumulative_decay_exposure(learning_rates, g["weight_decay"]) for g in optimizer.param_groups
        ],
        "parity_preflight": parity,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "seed": seed,
        "steps": steps,
        "probe_loss_weight": probe_loss_weight,
        "eval_mode": "unweighted_bpb_probe" if probe_loss_weight == 1.0 else "weighted_probe",
        "lr_schedule": {
            "name": lr_schedule,
            "peak_lr": lr,
            "min_lr": floor,
            "warmup_steps": warmup,
            "learning_rates": learning_rates,
        },
        "learning_curve": curve,
        **metrics,
        "health": health,
        "health_curve": health_curve,
        "tokens_per_sec": steps * batch_size * config.seq_len / max(elapsed, 1e-9),
        "training_seconds": elapsed,
        "tokens_seen": steps * batch_size * config.seq_len,
        "throughput_scope": "training forward/backward/update; includes sampled telemetry, excludes validation and SVD",
    }
    if mds6_diag is not None:
        out_dict["mds6"] = mds6_diag
        out_dict["mds6_seed"] = seed
    return out_dict


def _triple_alignment(audit, anchor, matched):
    active_ratio = audit["params_active"] / anchor["params_active"]
    cache = audit["kv_or_state_bytes_per_token"] * audit["seq_len"] + audit["fixed_state_bytes"]
    anchor_cache = anchor["kv_or_state_bytes_per_token"] * anchor["seq_len"] + anchor["fixed_state_bytes"]
    cache_ratio = cache / max(1, anchor_cache)
    return {
        "flops_rel_err": abs(audit["flops_per_token"] / anchor["flops_per_token"] - 1),
        "active_param_ratio": active_ratio,
        "cache_bytes_ratio": cache_ratio,
        "triple_aligned": matched and abs(active_ratio - 1) <= 0.15 and cache_ratio <= 1.25,
    }


def _width_shell(original: LMConfig, width: int, *, freeze_head_dim: bool = False) -> LMConfig:
    if freeze_head_dim:
        head_dim = max(1, int(original.head_dim))
        n_heads = max(1, int(width) // head_dim)
        if original.n_kv_heads >= original.n_heads:
            n_kv_heads = n_heads
        elif original.n_kv_heads == 1:
            n_kv_heads = 1
        else:
            n_kv_heads = max(1, min(n_heads, original.n_kv_heads))
            while n_heads % n_kv_heads != 0 and n_kv_heads > 1:
                n_kv_heads -= 1
        return original.with_updates(
            d_model=width,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            d_ff=round(original.d_ff * width / original.d_model),
            kv_lora_rank=max(8, width // 4),
            q_lora_rank=max(8, width // 2),
            rope_head_dim=min(8, head_dim),
            moe_latent_dim=max(8, width // 2),
            engram_dim=max(8, width // 2),
        )
    return original.with_updates(
        d_model=width,
        head_dim=width // original.n_heads,
        d_ff=round(original.d_ff * width / original.d_model),
        kv_lora_rank=max(8, width // 4),
        q_lora_rank=max(8, width // 2),
        rope_head_dim=min(8, width // original.n_heads),
        moe_latent_dim=max(8, width // 2),
        engram_dim=max(8, width // 2),
    )


_ORIG_CALIBRATE_TO_ANCHOR = calibrate_to_anchor

_SLOW_PRESET_PRIORITY = {
    "gka": 0,
    "mamba3": 1,
    "precond_gdn": 2,
    "momentum_deltanet": 3,
    "rwkv7": 4,
    "gsa_qknorm": 5,
    "stable_gdn2": 6,
    "stable_gdn2_jproj": 7,
    "stable_gdn2_dclamp": 8,
    "k3": 9,
    "deltaproduct": 10,
    "grug_moe_mhc": 11,
    "grug_moe_hc": 12,
    "grug_moe_ihc": 13,
    "grug_moe_simplehc": 14,
    "grug_moe": 15,
    "msar": 16,
    "loop_ouro": 17,
    "loop_circle": 18,
    "loop_mor": 19,
    "loop_foil": 20,
    "loop_attnres_moe": 21,
    "loop_loom_moe": 22,
    "loop_prc_moe": 23,
    "t3_hybrid_kda_dsa_moe": 24,
    "qwen3_next_hybrid": 25,
    "hymba": 26,
    "gdn": 27,
    "kda": 28,
    "ttt_mlp": 29,
    "lact": 30,
    "loop_shift1_fbt": 31,
    "titans": 32,
    "raven": 33,
    "mlstm": 34,
    "rodimus": 35,
    "rwkv6": 36,
    "path": 37,
    "zamba_hybrid": 38,
    "ham_lola": 39,
}


def _preset_cal_priority(preset: str) -> tuple[int, str]:
    if preset in _SLOW_PRESET_PRIORITY:
        return (_SLOW_PRESET_PRIORITY[preset], preset)
    if "moe" in preset or "loop" in preset:
        return (40, preset)
    if any(tok in preset for tok in ("gdn", "kda", "delta", "mamba", "gla", "hgrn", "comba", "mom", "gsa", "retnet")):
        return (50, preset)
    return (100, preset)


def _build_secant_cal_report(
    shell_cfg: LMConfig,
    candidate: LMConfig,
    audit: dict[str, Any],
    *,
    field: str,
    anchor_cost: float,
    tolerance: float,
    optimizer: str,
    cost_mode: str,
    evaluations: int,
    lo: int,
    hi: int,
) -> dict[str, Any]:
    opt_key = OPTIMIZER_COST_KEYS[optimizer]
    cost_key = (
        "algorithmic_flops_per_token_by_optimizer" if cost_mode == "algorithmic" else "flops_per_token_by_optimizer"
    )
    audit_copy = dict(audit)
    audit_copy["optimizer"] = optimizer
    if "optimizer_flops_by_name" in audit:
        audit_copy["optimizer_flops"] = audit["optimizer_flops_by_name"][opt_key]
        audit_copy["theory_flops"] = audit["forward_flops"] + audit["backward_flops"] + audit_copy["optimizer_flops"]
    audit_copy["flops_per_token"] = audit["flops_per_token_by_optimizer"][opt_key]
    audit_copy["executed_reference_flops_per_token"] = audit_copy["flops_per_token"]
    if "algorithmic_flops_per_token_by_optimizer" in audit:
        audit_copy["algorithmic_flops_per_token"] = audit["algorithmic_flops_per_token_by_optimizer"][opt_key]
    audit_copy["cost_basis"] = cost_mode
    audit_copy["calibration_flops_per_token"] = audit[cost_key][opt_key]
    error = abs(audit_copy["calibration_flops_per_token"] / anchor_cost - 1.0)
    return dict(
        cost_basis=cost_mode,
        params_dense_equiv=audit_copy.get("params_dense_equiv"),
        effective_depth=audit_copy.get("effective_depth"),
        dense_equiv_param_ratio=(
            audit_copy["params_dense_equiv"] / max(1, audit_copy["params_active"])
            if audit_copy.get("params_dense_equiv") is not None and audit_copy.get("params_active") is not None
            else None
        ),
        matched=error <= tolerance,
        rel_error=error,
        tolerance=tolerance,
        anchor_flops_per_token=anchor_cost,
        adjusted_field=field,
        original_width=getattr(shell_cfg, field),
        calibrated_width=getattr(candidate, field),
        evaluations=evaluations,
        search_bounds=[lo, hi],
        audit=audit_copy,
        plugin_stages=audit_copy.get("plugin_stages"),
        reasons=[] if error <= tolerance else ["No grid width within tolerance in the requested range"],
    )


def _fast_calibrate_width(
    shell_cfg: LMConfig,
    anchor_cost: float,
    *,
    optimizer_step_tokens: int,
    tolerance: float,
    optimizer: str,
    cost_mode: str,
    min_mult: float,
    max_mult: float = 12.0,
    step: int = 1,
    ref_dff_slope: float | None = None,
) -> tuple[LMConfig, dict[str, Any]]:
    """Solve width calibration in 1-3 exact audits (often 2 with ref_dff_slope) before fallback."""
    import tinyarch_lab.protocol.calibrate as _cal_mod

    if (
        calibrate_to_anchor is not _ORIG_CALIBRATE_TO_ANCHOR
        or _cal_mod.calibrate_to_anchor is not _ORIG_CALIBRATE_TO_ANCHOR
        or shell_cfg.loop_mode == "foil"
    ):
        return calibrate_to_anchor(
            shell_cfg,
            anchor_cost,
            step=step,
            min_mult=min_mult,
            max_mult=max_mult,
            tolerance=tolerance,
            optimizer_step_tokens=optimizer_step_tokens,
            optimizer=optimizer,
            cost_mode=cast("Literal['executed', 'algorithmic']", cost_mode),
        )
    field = "moe_expert_dim" if shell_cfg.ffn in ("moe", "latent_moe") else "d_ff"
    opt_key = OPTIMIZER_COST_KEYS[optimizer]
    cost_key = (
        "algorithmic_flops_per_token_by_optimizer" if cost_mode == "algorithmic" else "flops_per_token_by_optimizer"
    )
    lo = max(step, math.ceil(shell_cfg.d_model * min_mult / step) * step)
    hi = math.floor(shell_cfg.d_model * max_mult / step) * step
    if lo > hi:
        return calibrate_to_anchor(
            shell_cfg,
            anchor_cost,
            step=step,
            min_mult=min_mult,
            max_mult=max_mult,
            tolerance=tolerance,
            optimizer_step_tokens=optimizer_step_tokens,
            optimizer=optimizer,
            cost_mode=cast("Literal['executed', 'algorithmic']", cost_mode),
        )

    def _snap(val: float) -> int:
        return max(lo, min(hi, round(val / step) * step))

    eval_cache: dict[int, tuple[LMConfig, dict[str, Any], float]] = {}

    def _eval(w: int) -> tuple[LMConfig, dict[str, Any], float]:
        if w not in eval_cache:
            cand = shell_cfg.with_updates(**{field: w})
            aud = audit_model_cost(cand, optimizer_step_tokens=optimizer_step_tokens)
            if aud.get("unknown_ops"):
                raise ValueError(f"Cost trace has unknown operations: {sorted(aud['unknown_ops'])}")
            eval_cache[w] = (cand, aud, float(aud[cost_key][opt_key]))
        return eval_cache[w]

    w1 = _snap(int(getattr(shell_cfg, field)))
    _, _, c1 = _eval(w1)
    if abs(c1 / anchor_cost - 1.0) <= tolerance:
        cand, aud, _ = eval_cache[w1]
        return cand, _build_secant_cal_report(
            shell_cfg,
            cand,
            aud,
            field=field,
            anchor_cost=anchor_cost,
            tolerance=tolerance,
            optimizer=optimizer,
            cost_mode=cost_mode,
            evaluations=len(eval_cache),
            lo=lo,
            hi=hi,
        )

    if (
        ref_dff_slope is not None
        and ref_dff_slope > 0
        and field == "d_ff"
        and shell_cfg.ffn == "swiglu"
        and shell_cfg.n_layers == 4
        and shell_cfg.loop_repeats == 1
    ):
        w2 = _snap(w1 + (anchor_cost - c1) / ref_dff_slope)
    else:
        w2 = _snap(w1 * anchor_cost / max(c1, 1e-9))
    if w2 == w1:
        nudge = max(step, 8)
        w2 = min(hi, w1 + nudge) if c1 < anchor_cost else max(lo, w1 - nudge)
    if w2 != w1:
        _, _, c2 = _eval(w2)
        if abs(c2 / anchor_cost - 1.0) <= tolerance:
            cand, aud, _ = eval_cache[w2]
            return cand, _build_secant_cal_report(
                shell_cfg,
                cand,
                aud,
                field=field,
                anchor_cost=anchor_cost,
                tolerance=tolerance,
                optimizer=optimizer,
                cost_mode=cost_mode,
                evaluations=len(eval_cache),
                lo=lo,
                hi=hi,
            )
        if c2 != c1:
            est_f = w1 + (anchor_cost - c1) * (w2 - w1) / (c2 - c1)
            if not (est_f <= lo and lo in eval_cache and eval_cache[lo][2] > anchor_cost) and not (
                est_f >= hi and hi in eval_cache and eval_cache[hi][2] < anchor_cost
            ):
                w3 = _snap(est_f)
                if w3 not in eval_cache:
                    _eval(w3)

    best_w = min(eval_cache, key=lambda w: abs(eval_cache[w][2] / anchor_cost - 1.0))
    cand, aud, best_c = eval_cache[best_w]
    if (
        abs(best_c / anchor_cost - 1.0) <= tolerance
        or (best_w == lo and best_c > anchor_cost)
        or (best_w == hi and best_c < anchor_cost)
    ):
        return cand, _build_secant_cal_report(
            shell_cfg,
            cand,
            aud,
            field=field,
            anchor_cost=anchor_cost,
            tolerance=tolerance,
            optimizer=optimizer,
            cost_mode=cost_mode,
            evaluations=len(eval_cache),
            lo=lo,
            hi=hi,
        )
    return calibrate_to_anchor(
        shell_cfg,
        anchor_cost,
        step=step,
        min_mult=min_mult,
        max_mult=max_mult,
        tolerance=tolerance,
        optimizer_step_tokens=optimizer_step_tokens,
        optimizer=optimizer,
        cost_mode=cast("Literal['executed', 'algorithmic']", cost_mode),
    )


def _calibrate_micro_config(
    original,
    anchor_cost,
    *,
    optimizer_step_tokens,
    tolerance=0.01,
    optimizer="muon_hybrid",
    cost_mode=None,
    ref_dff_slope: float | None = None,
    freeze_head_dim: bool = False,
    min_ffn_ratio: float | None = None,
):
    """Cost-only calibration preventing micro d_ff collapse when wider grids match.

    First searches d_ff >= 0.5 * d_model (preventing tiny 4-unit MLPs). If an
    exact cost match requires narrower model widths (e.g., 2x looped models),
    tries bounded d_model offsets at min_mult=0.5 before falling back to 0.125.
    """
    if min_ffn_ratio is not None and (
        isinstance(min_ffn_ratio, bool) or not math.isfinite(min_ffn_ratio) or min_ffn_ratio <= 0
    ):
        raise ValueError("min_ffn_ratio must be finite and positive")
    is_moe_like = original.ffn in ("moe", "latent_moe") or original.loop_mode == "foil"
    mode = cost_mode or ("algorithmic" if is_moe_like else "executed")
    cache_key = (
        original.fingerprint,
        round(float(anchor_cost), 6),
        int(optimizer_step_tokens),
        round(float(tolerance), 6),
        optimizer,
        mode,
        bool(freeze_head_dim),
        round(float(min_ffn_ratio), 6) if min_ffn_ratio is not None else None,
    )
    if cache_key in _CALIBRATION_CACHE:
        cfg_dict, rep_dict = _CALIBRATION_CACHE[cache_key]
        return LMConfig(**cfg_dict), dict(rep_dict)

    base_min = float(min_ffn_ratio) if min_ffn_ratio is not None else (0.25 if is_moe_like else 0.5)
    fast_kw = dict(
        tolerance=tolerance,
        optimizer_step_tokens=optimizer_step_tokens,
        optimizer=optimizer,
        cost_mode=mode,
        min_mult=base_min,
        max_mult=12.0,
        ref_dff_slope=ref_dff_slope,
    )
    best_config, best = _fast_calibrate_width(original, anchor_cost, **fast_kw)

    def _d_ff_collapsed(cfg: LMConfig) -> bool:
        if min_ffn_ratio is not None:
            floor_w = round(cfg.d_model * float(min_ffn_ratio))
            return (cfg.moe_expert_dim < max(8, floor_w)) if is_moe_like else (cfg.d_ff < max(16, floor_w))
        return (not is_moe_like) and cfg.d_ff < max(16, cfg.d_model // 2)

    def _overshoots_at_lo(rep: dict[str, Any]) -> bool:
        return bool(
            rep["calibrated_width"] == rep["search_bounds"][0]
            and rep["audit"]["calibration_flops_per_token"] > anchor_cost
        )

    increment = max(1, int(original.head_dim)) if freeze_head_dim else (2 * original.n_heads)
    if not best["matched"] or _d_ff_collapsed(best_config):
        overshoots = _overshoots_at_lo(best)
        for width in (original.d_model - increment, original.d_model + increment):
            if width < 16 or (overshoots and width > original.d_model):
                continue
            if freeze_head_dim and width % max(1, int(original.head_dim)) != 0:
                continue
            shell_slope = ref_dff_slope * (width / original.d_model) if ref_dff_slope else None
            candidate, report = _fast_calibrate_width(
                _width_shell(original, width, freeze_head_dim=freeze_head_dim),
                anchor_cost,
                **{**fast_kw, "ref_dff_slope": shell_slope},
            )
            if report["matched"] and not _d_ff_collapsed(candidate):
                best_config, best = candidate, report
                break
            if report["rel_error"] < best["rel_error"] and not _d_ff_collapsed(candidate):
                best_config, best = candidate, report

    if not best["matched"]:
        fb_min = min(0.125, float(min_ffn_ratio)) if min_ffn_ratio is not None else 0.125
        fallback_kw = dict(fast_kw, min_mult=fb_min)
        candidate, report = _fast_calibrate_width(original, anchor_cost, **fallback_kw)
        if report["rel_error"] < best["rel_error"]:
            best_config, best = candidate, report
        if not best["matched"]:
            overshoots = _overshoots_at_lo(best)
            for width in (
                original.d_model - increment,
                original.d_model + increment,
                original.d_model - 2 * increment,
                original.d_model + 2 * increment,
            ):
                if width < 16 or (overshoots and width > original.d_model):
                    continue
                if freeze_head_dim and width % max(1, int(original.head_dim)) != 0:
                    continue
                shell_slope = ref_dff_slope * (width / original.d_model) if ref_dff_slope else None
                cand_fb, rep_fb = _fast_calibrate_width(
                    _width_shell(original, width, freeze_head_dim=freeze_head_dim),
                    anchor_cost,
                    **{**fallback_kw, "ref_dff_slope": shell_slope},
                )
                if rep_fb["rel_error"] < best["rel_error"]:
                    best_config, best = cand_fb, rep_fb
                if best["matched"]:
                    break

    best["d_model_changed"] = bool(best_config.d_model != original.d_model)
    best["micro_width_search"] = {
        "original_d_model": original.d_model,
        "calibrated_d_model": best_config.d_model,
        "freeze_head_dim": bool(freeze_head_dim),
        "min_ffn_ratio": float(min_ffn_ratio) if min_ffn_ratio is not None else None,
        "selection_basis": "cost_only_before_training",
        "changed_config_fields": {
            key: value for key, value in best_config.to_dict().items() if value != original.to_dict()[key]
        },
    }
    _CALIBRATION_CACHE[cache_key] = (best_config.to_dict(), dict(best))
    return best_config, best


def _cost_metadata(config, audit):
    is_moe_like = config.ffn in ("moe", "latent_moe") or config.loop_mode == "foil"
    return {
        **{
            key: audit[key]
            for key in (
                "params_total",
                "params_active",
                "params_active_non_embedding",
                "params_dense_equiv",
                "effective_depth",
                "algorithmic_flops_per_token",
                "executed_reference_flops_per_token",
            )
        },
        "params_effective": math.sqrt(audit["params_total"] * audit["params_active"]),
        "cost_basis": "algorithmic_top_k" if is_moe_like else "executed_reference",
        **{
            key: getattr(config, key)
            for key in (
                "loop_repeats",
                "loop_share_global_kv",
                "moe_expert_dim",
                "moe_latent_dim",
                "moe_loop_router_mode",
            )
        },
    }


def _isoflop_calibrate_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    preset, seq_len, vocab_size, step_tokens, anchor_exec, anchor_alg = args[:6]
    ref_slope = args[6] if len(args) > 6 else None
    with _cpu_run(42):
        original = _config(preset, seq_len, vocab_size=vocab_size)
        is_moe_like = original.ffn in ("moe", "latent_moe") or original.loop_mode == "foil"
        mode = "algorithmic" if is_moe_like else "executed"
        anchor_cost = anchor_alg if is_moe_like else anchor_exec
        config, calibration = _calibrate_micro_config(
            original,
            anchor_cost,
            cost_mode=mode,
            optimizer_step_tokens=step_tokens,
            ref_dff_slope=None if is_moe_like else ref_slope,
        )
        return preset, config.to_dict(), calibration


def _isoflop_hpo_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    preset, config_dict, hpo_data, steps, batch_size, hpo_seed, lr_grid, rungs, step_flops, probe_loss_weight = args
    with _cpu_run(hpo_seed):
        cfg = LMConfig(**config_dict)

        def _trial(lr_val: float, wd_val: float, trial_steps: int, trial_seed: int) -> dict[str, Any]:
            trial_collect = tuple(sorted({1, max(1, trial_steps // 2), trial_steps}))
            return _train(
                cfg,
                hpo_data,
                "muon_hybrid",
                trial_steps,
                batch_size,
                trial_seed,
                lr_schedule="wsd",
                lr=lr_val,
                min_lr=lr_val * 0.1,
                weight_decay=wd_val,
                collect_steps=trial_collect,
                probe_loss_weight=probe_loss_weight,
            )

        hpo = select_anchored_lr(
            _trial,
            lr_grid=lr_grid,
            wd_grid=(0.01,),
            total_steps=steps,
            rungs=rungs,
            eta=2,
            seed=hpo_seed,
            step_flops=step_flops,
        )
        summary = {
            "best_lr": hpo["best_lr"],
            "best_weight_decay": hpo["best_weight_decay"],
            "hpo_schedule": hpo["hpo_schedule"],
            "hpo_seed": hpo_seed,
            "trials_evaluated": hpo["trials_evaluated"],
            "total_hpo_steps": hpo["total_hpo_steps"],
            "total_hpo_flops": hpo["total_hpo_flops"],
            "wsd_sh_matched": hpo["wsd_sh_matched"],
            "rungs": hpo["rungs"],
        }
        return preset, summary


def _isoflop_train_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        preset,
        config_dict,
        data,
        steps,
        batch_size,
        seed_val,
        lr_schedule,
        lr,
        collect_steps,
        probe_loss_weight,
        mds6_trials,
        *extra,
    ) = args
    weight_decay = float(extra[0]) if len(extra) > 0 else 0.01
    with _cpu_run(seed_val):
        cfg = LMConfig(**config_dict)
        row = _train(
            cfg,
            data,
            "muon_hybrid",
            steps,
            batch_size,
            seed_val,
            state_tracking=True,
            lr_schedule=lr_schedule,
            lr=lr,
            min_lr=lr * 0.1,
            weight_decay=weight_decay,
            collect_steps=collect_steps,
            probe_loss_weight=probe_loss_weight,
            collect_mds6=mds6_trials is not None,
            mds6_trials=mds6_trials or 4,
            mds6_bootstrap=200,
        )
        return {"preset": preset, "seed": seed_val, "row": row}


def _isoflop_aggregate_row(
    preset: str,
    config: LMConfig,
    calibration: dict[str, Any],
    seed_runs: list[dict[str, Any]],
    anchor_runs: list[dict[str, Any]],
    anchor_audit: dict[str, Any],
    seq_len: int,
    vocab_size: int,
    probe_loss_weight: float,
    seeds_used: list[int],
    *,
    is_anchor: bool = False,
    anchor_protocol_valid: bool = True,
    anchor_above_noise_floor: bool = True,
    anchor_config: LMConfig | None = None,
    strict_fairness: bool = False,
    enforce_triple_alignment: bool = False,
    per_arm_hpo: bool = False,
    hpo_summary: dict[str, Any] | None = None,
    anchor_hpo_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seed_order = {s: idx for idx, s in enumerate(seeds_used)}
    seed_runs = sorted(seed_runs, key=lambda r: seed_order.get(int(r.get("seed", 0)), 0))
    anchor_runs = sorted(anchor_runs, key=lambda r: seed_order.get(int(r.get("seed", 0)), 0))

    audit = calibration["audit"]
    cost = audit["calibration_flops_per_token"]

    crn = run_multiseed_crn(
        lambda s: next(r for r in seed_runs if r["seed"] == s),
        seeds=seeds_used,
        baseline_runs=anchor_runs,
        metric_key="val_bpb",
        random_chance_floor=math.log2(vocab_size),
        lower_is_better=True,
        n_resamples=300,
    )
    rep = dict(crn["representative_run"])
    run_tokens = rep.get("tokens_seen")
    anchor_tokens = anchor_runs[0].get("tokens_seen")
    token_ratio = run_tokens / anchor_tokens if run_tokens is not None and anchor_tokens else None
    rel_tokens_err = abs(token_ratio - 1.0) if token_ratio is not None else None
    anchor_cost_key = "algorithmic_flops_per_token" if audit.get("cost_basis") == "algorithmic" else "flops_per_token"
    cumulative_error = (
        abs(cost * token_ratio / anchor_audit[anchor_cost_key] - 1.0) if token_ratio is not None else None
    )
    rep.pop("val_bpb_samples", None)
    rep["val_bpb"] = crn["mean"]
    primary_run = next((r for r in seed_runs if "mds6" in r), seed_runs[0])
    if "mds6" not in rep and "mds6" in primary_run:
        rep["mds6"] = primary_run["mds6"]
        rep["mds6_seed"] = primary_run["seed"]
    mds6_by_seed = {int(r["seed"]): r["mds6"] for r in seed_runs if "mds6" in r}
    if len(mds6_by_seed) > 1:
        rep["mds6_by_seed"] = mds6_by_seed
    if len(rep.get("learning_curve", [])) < len(primary_run.get("learning_curve", [])):
        rep["learning_curve"] = primary_run["learning_curve"]
    for m_key in ("val_loss", "mqar_acc", "induction_acc", "copy_induction", "state_tracking", "state_track_acc"):
        vals = [float(r[m_key]) for r in seed_runs if m_key in r]
        if vals:
            rep[m_key] = sum(vals) / len(vals)
    if "state_tracking" in rep and "state_track_acc" not in rep:
        rep["state_track_acc"] = rep["state_tracking"]

    base_samples: list[float] = []
    for ar in anchor_runs:
        if ar.get("val_bpb_samples"):
            base_samples.extend(float(x) for x in ar["val_bpb_samples"])
        else:
            base_samples.append(float(ar["val_bpb"]))

    seed_health = aggregate_seed_health(seed_runs)
    rel_params_err = abs(audit["params_active"] / anchor_audit["params_active"] - 1.0)
    aligned_audit = {**audit, "flops_per_token": cost}
    triple_align = _triple_alignment(aligned_audit, anchor_audit, calibration["matched"])

    declared_cal_fields: set[str] = set()
    if calibration.get("adjusted_field"):
        declared_cal_fields.add(str(calibration["adjusted_field"]))
    mws = calibration.get("micro_width_search")
    if isinstance(mws, Mapping) and isinstance(mws.get("changed_config_fields"), Mapping):
        declared_cal_fields.update(str(k) for k in mws["changed_config_fields"])
    confounder_report = (
        detect_config_confounders(anchor_config, config, declared_axes=declared_cal_fields)
        if anchor_config is not None
        else None
    )

    eff_strict_triple = bool(enforce_triple_alignment or strict_fairness)
    eff_require_hpo = bool(per_arm_hpo or strict_fairness)
    cand_cost_mode = (
        "algorithmic"
        if (
            audit.get("cost_basis") == "algorithmic"
            or config.ffn in ("moe", "latent_moe")
            or config.loop_mode == "foil"
        )
        else "executed"
    )
    anch_cost_mode = (
        "algorithmic"
        if (
            anchor_config is not None
            and (anchor_config.ffn in ("moe", "latent_moe") or anchor_config.loop_mode == "foil")
        )
        else "executed"
    )

    fair_eval = evaluate_run_fairness(
        None,
        rel_flops_err=calibration["rel_error"],
        cumulative_flops_err=cumulative_error,
        rel_tokens_err=rel_tokens_err,
        rel_params_err=rel_params_err,
        cache_bytes_ratio=triple_align["cache_bytes_ratio"],
        anchor_protocol_valid=True if is_anchor else anchor_protocol_valid,
        anchor_above_noise_floor=True if is_anchor else anchor_above_noise_floor,
        losses=seed_health["losses"] or [rep["val_loss"]],
        final_loss=rep["val_loss"],
        max_grad_norm=seed_health["max_grad_norm"],
        health_report=rep["health"],
        health_curve=seed_health["health_entries"],
        candidate_scores=crn["sample_scores"],
        baseline_scores=base_samples if len(base_samples) == len(crn["sample_scores"]) else None,
        paired_bootstrap=crn["paired_bootstrap"],
        random_chance_floor=math.log2(vocab_size),
        cluster_ids=crn["cluster_ids"],
        lower_is_better=True,
        lr_tuned=bool(hpo_summary is not None),
        anchor_lr_tuned=bool(anchor_hpo_summary is not None),
        candidate_hpo_trials=hpo_summary["trials_evaluated"] if hpo_summary else 1,
        anchor_hpo_trials=anchor_hpo_summary["trials_evaluated"] if anchor_hpo_summary else 1,
        candidate_hpo_flops=hpo_summary["total_hpo_flops"] if hpo_summary else None,
        anchor_hpo_flops=anchor_hpo_summary["total_hpo_flops"] if anchor_hpo_summary else None,
        wsd_sh_matched=(bool(hpo_summary.get("wsd_sh_matched", True)) if hpo_summary is not None else None),
        hpo_budget_matched=True,
        hpo_schedule=hpo_summary["hpo_schedule"] if hpo_summary else "fixed_anchor_lr_no_sweep",
        eval_mode="unweighted_bpb_probe",
        probe_loss_weight_eval=float(probe_loss_weight),
        circular_probe_detected=not math.isclose(float(probe_loss_weight), 1.0, rel_tol=0.0, abs_tol=1e-9),
        is_anchor=is_anchor,
        max_rel_flops_err=0.01,
        max_rel_params_err=0.15 if eff_strict_triple else None,
        seed=seeds_used[0],
        strict_triple_alignment=eff_strict_triple,
        require_per_arm_hpo=eff_require_hpo,
        enforce_confounder_free=bool(strict_fairness),
        confounder_report=confounder_report,
        candidate_cost_mode=cand_cost_mode if strict_fairness else None,
        anchor_cost_mode=anch_cost_mode if strict_fairness else None,
    )
    cost_ok = bool(
        calibration["matched"]
        and calibration["rel_error"] <= 0.01
        and cumulative_error is not None
        and cumulative_error <= 0.02
    )
    admitted = bool(cost_ok and len(seeds_used) >= 2 and fair_eval["fairness"]["admitted"])
    tokens_int = int(run_tokens) if run_tokens is not None else 0
    tpp = float(tokens_int) / max(1, int(audit["params_active"]))
    total_tpp = float(tokens_int) / max(1, int(audit["params_total"]))

    rep.update(
        preset=preset,
        track=preset_track(preset, config),
        **_cost_metadata(config, audit),
        flops_per_token=cost,
        tpp=tpp,
        total_tpp=total_tpp,
        confounder_report=confounder_report,
        comparison_basis="iso_flops",
        kv_or_state_bytes_per_token=audit["kv_or_state_bytes_per_token"] + audit["fixed_state_bytes"] / seq_len,
        fixed_state_bytes=audit["fixed_state_bytes"],
        rel_flops_err=calibration["rel_error"],
        cumulative_flops_err=cumulative_error,
        actual_flops_per_token=audit["executed_reference_flops_per_token"],
        compute_eligible=cost_ok,
        anchor_tokens=anchor_tokens,
        rel_tokens_err=rel_tokens_err,
        admitted=admitted,
        comparison_status=_resolve_comparison_status(admitted, cost_ok, fair_eval["fairness"], len(seeds_used) >= 2),
        calibration=calibration,
        triple_alignment=triple_align,
        crn_seeds=seeds_used,
        seed_std=crn["metric_seed_stds"] if len(seeds_used) > 1 else 0.0,
        ci_low=crn["ci_low"],
        ci_high=crn["ci_high"],
        ci_95=crn["ci_95"],
        paired_bootstrap=crn["paired_ci"],
        delta_ci_95=(
            {
                "ci_low": crn["paired_ci"]["ci_low"],
                "ci_high": crn["paired_ci"]["ci_high"],
                "std_error": crn["paired_ci"]["std_error"],
            }
            if crn["paired_ci"] is not None
            else None
        ),
        above_noise_floor=crn["above_noise_floor"],
        noise_floor=crn["noise_floor"],
        hpo_policy=hpo_summary["hpo_schedule"] if hpo_summary else "fixed_anchor_lr_no_sweep",
        fairness=fair_eval["fairness"],
    )
    if hpo_summary is not None:
        rep["tuned_lr"] = hpo_summary["best_lr"]
        rep["tuned_weight_decay"] = hpo_summary["best_weight_decay"]
        rep["hpo_summary"] = hpo_summary
    return rep


def run_isoflop_shootout(
    presets=DEFAULT_PRESETS,
    steps=60,
    batch_size=8,
    seq_len=96,
    seed=42,
    *,
    fast=False,
    crn_seeds=None,
    workers: int | None = None,
    strict_fairness: bool = False,
    enforce_triple_alignment: bool = False,
    per_arm_hpo: bool = False,
    run_mds6_all_seeds: bool = False,
):
    """Run T0-v2 synthetic IsoFLOP shootout with unweighted probes and fairness ledgers."""
    if fast:
        steps, batch_size, seq_len = 2, 2, 32
    eff_workers = (
        workers
        if workers is not None
        else (
            1 if os.environ.get("PYTEST_XDIST_WORKER") else (min(12, os.cpu_count() or 1) if len(presets) >= 24 else 1)
        )
    )
    vocab_size = 32
    seeds_used = (
        list(crn_seeds) if crn_seeds is not None else ([seed] if (fast or steps < 20) else list(CRN_DEFAULT_SEEDS))
    )
    if not seeds_used:
        seeds_used = [seed]
    n_train = max(96, steps * batch_size)
    probe_loss_weight = 1.0
    collect_steps = sorted({1, 15, 30, 45, steps} & set(range(1, steps + 1)))
    if not collect_steps:
        collect_steps = [steps]
    mds6_trials = 4 if fast else 6

    with _cpu_run(seed):
        data_by_seed: dict[int, dict[str, Any]] = {}
        for s_val in seeds_used:
            ds = make_multitask_dataset(vocab_size=vocab_size, seq_len=seq_len, n_train=n_train, n_val=32, seed=s_val)
            ds["metadata"]["probe_loss_weight"] = probe_loss_weight
            ds["metadata"]["eval_mode"] = "unweighted_bpb_probe"
            ds["metadata"]["data_policy"] = "single_epoch_non_repeating_stream"
            ds["metadata"]["probe_scope"] = "T0-v2 unweighted BPB & probe targets; non-repeating single-epoch batches"
            data_by_seed[s_val] = ds

        hpo_seed = _select_disjoint_hpo_seed(seeds_used)
        hpo_data = None
        hpo_lr_grid = (2e-3, 4e-3) if fast else (1.5e-3, 4.0e-3, 1.0e-2)
        hpo_rungs = [steps] if steps < 8 else sorted({max(2, steps // 2), steps})
        if per_arm_hpo:
            hpo_data = make_multitask_dataset(
                vocab_size=vocab_size, seq_len=seq_len, n_train=n_train, n_val=24, seed=hpo_seed
            )
            hpo_data["metadata"]["probe_loss_weight"] = probe_loss_weight
            hpo_data["metadata"]["eval_mode"] = "unweighted_bpb_probe"

        anchor_cfg = _config("dense_gqa", seq_len, vocab_size=vocab_size)
        step_tokens = batch_size * seq_len
        anchor_audit = audit_model_cost(anchor_cfg, optimizer_step_tokens=step_tokens)
        anchor_plus1 = audit_model_cost(
            anchor_cfg.with_updates(d_ff=anchor_cfg.d_ff + 1), optimizer_step_tokens=step_tokens
        )
        ref_dff_slope = float(anchor_plus1["flops_per_token"] - anchor_audit["flops_per_token"])

        candidates: list[tuple[str, LMConfig, dict[str, Any]]] = []
        cal_tasks: list[tuple[Any, ...]] = []
        cal_map: dict[str, tuple[LMConfig, dict[str, Any]]] = {}

        for preset in presets:
            if preset == "dense_gqa":
                audit = {
                    **anchor_audit,
                    "cost_basis": "executed",
                    "calibration_flops_per_token": anchor_audit["flops_per_token"],
                }
                cal_map[preset] = (
                    anchor_cfg,
                    {
                        "cost_basis": "executed",
                        "matched": True,
                        "rel_error": 0.0,
                        "tolerance": 0.01,
                        "anchor_flops_per_token": anchor_audit["flops_per_token"],
                        "adjusted_field": "d_ff",
                        "original_width": anchor_cfg.d_ff,
                        "calibrated_width": anchor_cfg.d_ff,
                        "evaluations": 0,
                        "search_bounds": [anchor_cfg.d_ff, anchor_cfg.d_ff],
                        "audit": audit,
                        "reasons": [],
                        "d_model_changed": False,
                        "micro_width_search": {
                            "original_d_model": anchor_cfg.d_model,
                            "calibrated_d_model": anchor_cfg.d_model,
                            "selection_basis": "unchanged_anchor",
                            "changed_config_fields": {},
                        },
                    },
                )
            else:
                cal_tasks.append(
                    (
                        preset,
                        seq_len,
                        vocab_size,
                        step_tokens,
                        anchor_audit["flops_per_token"],
                        anchor_audit["algorithmic_flops_per_token"],
                        ref_dff_slope,
                    )
                )

        hpo_by_preset: dict[str, dict[str, Any]] = {}
        if eff_workers > 1 and not per_arm_hpo:
            ctx = multiprocessing.get_context("spawn")
            trained_flat = []
            ready_heap: list[tuple[tuple[int, str], int, str, tuple[Any, ...]]] = []
            seq_id = 0
            for task in cal_tasks:
                heapq.heappush(ready_heap, (_preset_cal_priority(task[0]), seq_id, "cal", task))
                seq_id += 1
            for preset in presets:
                if preset in cal_map:
                    cfg_dict = cal_map[preset][0].to_dict()
                    for s_val in seeds_used:
                        t_args = (
                            preset,
                            cfg_dict,
                            data_by_seed[s_val],
                            steps,
                            batch_size,
                            s_val,
                            "wsd",
                            4e-3,
                            collect_steps,
                            probe_loss_weight,
                            mds6_trials if (run_mds6_all_seeds or s_val == seeds_used[0]) else None,
                        )
                        heapq.heappush(ready_heap, (_preset_cal_priority(preset), seq_id, "train", t_args))
                        seq_id += 1

            inflight_limit = eff_workers + 2
            pending_cal: set[Any] = set()
            pending_train: set[Any] = set()
            with _single_thread_pool_env(), ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as shared_pool:
                while ready_heap or pending_cal or pending_train:
                    while ready_heap and (len(pending_cal) + len(pending_train)) < inflight_limit:
                        _, _, kind, payload = heapq.heappop(ready_heap)
                        if kind == "cal":
                            pending_cal.add(shared_pool.submit(_isoflop_calibrate_worker, payload))
                        else:
                            pending_train.add(shared_pool.submit(_isoflop_train_worker, payload))
                    done, _ = wait(pending_cal | pending_train, return_when=FIRST_COMPLETED)
                    for fut in done:
                        if fut in pending_cal:
                            pending_cal.remove(fut)
                            preset, cfg_dict, cal = fut.result()
                            cal_map[preset] = (LMConfig(**cfg_dict), cal)
                            for s_val in seeds_used:
                                t_args = (
                                    preset,
                                    cfg_dict,
                                    data_by_seed[s_val],
                                    steps,
                                    batch_size,
                                    s_val,
                                    "wsd",
                                    4e-3,
                                    collect_steps,
                                    probe_loss_weight,
                                    mds6_trials if (run_mds6_all_seeds or s_val == seeds_used[0]) else None,
                                )
                                heapq.heappush(ready_heap, (_preset_cal_priority(preset), seq_id, "train", t_args))
                                seq_id += 1
                        else:
                            pending_train.remove(fut)
                            trained_flat.append(fut.result())
            for preset in presets:
                cfg, cal = cal_map[preset]
                candidates.append((preset, cfg, cal))
        else:
            if cal_tasks:
                for preset, cfg_dict, cal in _pool_map(_isoflop_calibrate_worker, cal_tasks, eff_workers):
                    cal_map[preset] = (LMConfig(**cfg_dict), cal)
            for preset in presets:
                cfg, cal = cal_map[preset]
                candidates.append((preset, cfg, cal))
            if per_arm_hpo:
                hpo_tasks = [
                    (
                        preset,
                        cfg.to_dict(),
                        hpo_data,
                        steps,
                        batch_size,
                        hpo_seed,
                        hpo_lr_grid,
                        hpo_rungs,
                        float(cal["audit"]["calibration_flops_per_token"]) * batch_size * seq_len,
                        probe_loss_weight,
                    )
                    for preset, cfg, cal in candidates
                ]
                for preset, summary in _pool_map(_isoflop_hpo_worker, hpo_tasks, eff_workers):
                    hpo_by_preset[preset] = summary
            train_tasks = [
                (
                    preset,
                    cfg.to_dict(),
                    data_by_seed[s_val],
                    steps,
                    batch_size,
                    s_val,
                    "wsd",
                    hpo_by_preset[preset]["best_lr"] if preset in hpo_by_preset else 4e-3,
                    collect_steps,
                    probe_loss_weight,
                    mds6_trials if (run_mds6_all_seeds or s_val == seeds_used[0]) else None,
                    hpo_by_preset[preset]["best_weight_decay"] if preset in hpo_by_preset else 0.01,
                )
                for preset, cfg, _ in candidates
                for s_val in seeds_used
            ]
            trained_flat = _pool_map(_isoflop_train_worker, train_tasks, eff_workers)
        by_preset: dict[str, list[dict[str, Any]]] = {preset: [] for preset, _, _ in candidates}
        for item in trained_flat:
            by_preset[item["preset"]].append(item["row"])

        anchor_preset = "dense_gqa" if "dense_gqa" in by_preset else candidates[0][0]
        anchor_runs = by_preset[anchor_preset]
        cand_by_preset = {preset: (cfg, cal) for preset, cfg, cal in candidates}
        anchor_cfg_eff, anchor_cal_eff = cand_by_preset[anchor_preset]
        anchor_hpo_sum = hpo_by_preset.get(anchor_preset)
        anchor_row = _isoflop_aggregate_row(
            anchor_preset,
            anchor_cfg_eff,
            anchor_cal_eff,
            anchor_runs,
            anchor_runs,
            anchor_audit,
            seq_len,
            vocab_size,
            probe_loss_weight,
            seeds_used,
            is_anchor=True,
            anchor_protocol_valid=True,
            anchor_above_noise_floor=True,
            anchor_config=anchor_cfg_eff,
            strict_fairness=strict_fairness,
            enforce_triple_alignment=enforce_triple_alignment,
            per_arm_hpo=per_arm_hpo,
            hpo_summary=anchor_hpo_sum,
            anchor_hpo_summary=anchor_hpo_sum,
        )
        anchor_protocol_valid = bool(anchor_row["fairness"]["protocol_valid"])
        anchor_above_noise_floor = bool(anchor_row["fairness"]["above_noise_floor"]) if len(seeds_used) >= 2 else True

        rows_by_preset: dict[str, dict[str, Any]] = {anchor_preset: anchor_row}
        for preset, cfg, cal in candidates:
            if preset == anchor_preset:
                continue
            rows_by_preset[preset] = _isoflop_aggregate_row(
                preset,
                cfg,
                cal,
                by_preset[preset],
                anchor_runs,
                anchor_audit,
                seq_len,
                vocab_size,
                probe_loss_weight,
                seeds_used,
                is_anchor=False,
                anchor_protocol_valid=anchor_protocol_valid,
                anchor_above_noise_floor=anchor_above_noise_floor,
                anchor_config=anchor_cfg_eff,
                strict_fairness=strict_fairness,
                enforce_triple_alignment=enforce_triple_alignment,
                per_arm_hpo=per_arm_hpo,
                hpo_summary=hpo_by_preset.get(preset),
                anchor_hpo_summary=anchor_hpo_sum,
            )
        results = [rows_by_preset[preset] for preset, _, _ in candidates]
        apply_holm_bonferroni_to_ledgers([row["fairness"] for row in results])
        for row in results:
            cost_ok = row["compute_eligible"]
            row["admitted"] = bool(cost_ok and len(seeds_used) >= 2 and row["fairness"]["admitted"])
            row["comparison_status"] = _resolve_comparison_status(
                row["admitted"], cost_ok, row["fairness"], len(seeds_used) >= 2
            )
        return {
            "tier": "T0-v2",
            "tier_label": "T0-v2 Fair Micro-CPU Protocol",
            "cost_scope": "Audited model forward/backward and optimizer update; unweighted BPB & probe loss; excludes telemetry, validation, and SVD.",
            "results": results,
            "anchor": anchor_preset,
            "anchor_flops_per_token": anchor_audit["flops_per_token"],
            "batch_size": batch_size,
            "dataset": data_by_seed[seeds_used[0]]["metadata"],
            "eval_mode": "unweighted_bpb_probe",
            "hpo_policy": "wsd_sh_matched" if per_arm_hpo else "fixed_anchor_lr_no_sweep",
            "strict_fairness": bool(strict_fairness),
            "enforce_triple_alignment": bool(enforce_triple_alignment or strict_fairness),
            "per_arm_hpo": bool(per_arm_hpo),
            "run_mds6_all_seeds": bool(run_mds6_all_seeds),
            "crn_seeds": seeds_used,
            "preflight_tolerance": 0.01,
            "cumulative_tolerance": 0.02,
        }


def _optimizer_tune_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    opt_name, cfg_dict, data_by_seed, steps, batch_size, seq_len, seeds_used, anchor_cost, lr_grid, rungs = args[:10]
    baseline_runs = args[10] if len(args) > 10 else None
    hpo_seed = _select_disjoint_hpo_seed(seeds_used)
    with _cpu_run(seeds_used[0]):
        cfg = LMConfig(**cfg_dict)
        if hpo_seed not in data_by_seed:
            data_by_seed = dict(data_by_seed)
            n_train_hpo = max(96, steps * batch_size)
            hpo_ds = make_multitask_dataset(
                vocab_size=cfg.vocab_size, seq_len=seq_len, n_train=n_train_hpo, n_val=32, seed=hpo_seed
            )
            hpo_ds["metadata"]["probe_loss_weight"] = 1.0
            hpo_ds["metadata"]["eval_mode"] = "unweighted_bpb_probe"
            data_by_seed[hpo_seed] = hpo_ds
        calibrated_cfg, calibration = _calibrate_micro_config(
            cfg,
            anchor_cost,
            optimizer_step_tokens=batch_size * seq_len,
            tolerance=0.015,
            optimizer=opt_name,
            cost_mode="executed",
        )
        actual_audit = calibration["audit"]
        cal_audit = audit_model_cost(calibrated_cfg, optimizer_step_tokens=4096)
        opt_cost_key = OPTIMIZER_COST_KEYS.get(opt_name, opt_name)
        adamw_fpt = float(
            cal_audit["flops_per_token_by_optimizer"].get(OPTIMIZER_COST_KEYS["adamw"], cal_audit["flops_per_token"])
        )
        opt_fpt = float(cal_audit["flops_per_token_by_optimizer"].get(opt_cost_key, cal_audit["flops_per_token"]))
        opt_overhead_pct = ((opt_fpt - adamw_fpt) / max(adamw_fpt, 1e-12)) * 100.0
        actual_adamw_fpt = float(
            actual_audit["flops_per_token_by_optimizer"].get(
                OPTIMIZER_COST_KEYS["adamw"], actual_audit["flops_per_token"]
            )
        )
        actual_opt_fpt = float(
            actual_audit["flops_per_token_by_optimizer"].get(opt_cost_key, actual_audit["flops_per_token"])
        )
        actual_step_opt_overhead_pct = ((actual_opt_fpt - actual_adamw_fpt) / max(actual_adamw_fpt, 1e-12)) * 100.0
        step_flops = actual_opt_fpt * batch_size * seq_len
        multi_collect = (
            tuple(sorted({1, max(1, steps // 3), max(1, (2 * steps) // 3), steps})) if steps >= 10 else (steps,)
        )

        def _trial(lr_val: float, wd_val: float, trial_steps: int, trial_seed: int) -> dict[str, Any]:
            trial_collect = tuple(sorted({1, max(1, trial_steps // 2), trial_steps}))
            return _train(
                calibrated_cfg,
                data_by_seed[trial_seed],
                opt_name,
                trial_steps,
                batch_size,
                trial_seed,
                lr_schedule="wsd",
                lr=lr_val,
                min_lr=lr_val * 0.1,
                weight_decay=wd_val,
                collect_steps=trial_collect,
                probe_loss_weight=1.0,
            )

        hpo = select_anchored_lr(
            _trial,
            lr_grid=lr_grid,
            wd_grid=(0.01,),
            total_steps=steps,
            rungs=rungs,
            eta=2,
            seed=hpo_seed,
            step_flops=step_flops,
        )
        best_lr = hpo["best_lr"]
        best_wd = hpo["best_weight_decay"]

        def _final_seed(s_val: int) -> dict[str, Any]:
            is_primary = s_val == seeds_used[0]
            return _train(
                calibrated_cfg,
                data_by_seed[s_val],
                opt_name,
                steps,
                batch_size,
                s_val,
                lr_schedule="wsd",
                lr=best_lr,
                min_lr=best_lr * 0.1,
                weight_decay=best_wd,
                collect_steps=multi_collect,
                probe_loss_weight=1.0,
                collect_mds6=is_primary,
                mds6_trials=4,
                mds6_bootstrap=200,
            )

        crn = run_multiseed_crn(
            _final_seed,
            seeds=seeds_used,
            baseline_runs=baseline_runs,
            random_chance_floor=math.log2(cfg.vocab_size),
            lower_is_better=True,
            n_resamples=200,
        )
        rep = dict(crn["representative_run"])
        rep.pop("val_bpb_samples", None)
        rep["val_bpb"] = crn["mean"]
        primary_run = next((r for r in crn["runs"] if "mds6" in r), crn["runs"][0])
        if "mds6" not in rep and "mds6" in primary_run:
            rep["mds6"] = primary_run["mds6"]
            rep["mds6_seed"] = primary_run["seed"]
        if len(rep.get("learning_curve", [])) < len(primary_run.get("learning_curve", [])):
            rep["learning_curve"] = primary_run["learning_curve"]
        for m_key in ("val_loss", "mqar_acc", "induction_acc", "copy_induction", "state_tracking", "state_track_acc"):
            vals = [float(r[m_key]) for r in crn["runs"] if m_key in r]
            if vals:
                rep[m_key] = sum(vals) / len(vals)
        rep.update({key: rep["health"][key] for key in ("max_attn_logit", "update_to_weight_rms", "effective_rank")})
        rep["tuned_lr"] = best_lr
        rep["tuned_weight_decay"] = best_wd
        rep["systems_estimate_step_tokens"] = 4096
        rep["optimizer_step_flops_overhead_pct"] = opt_overhead_pct
        rep["actual_step_opt_overhead_pct"] = actual_step_opt_overhead_pct
        rep["hpo_summary"] = {
            "hpo_schedule": hpo["hpo_schedule"],
            "hpo_seed": hpo_seed,
            "trials_evaluated": hpo["trials_evaluated"],
            "total_hpo_steps": hpo["total_hpo_steps"],
            "total_hpo_flops": hpo["total_hpo_flops"],
            "wsd_sh_matched": hpo["wsd_sh_matched"],
            "rungs": hpo["rungs"],
        }
        rep["flops_per_token"] = actual_opt_fpt
        rep["executed_reference_flops_per_token"] = actual_opt_fpt
        rep["optimizer_step_tokens"] = batch_size * seq_len
        rep["calibration"] = calibration
        rep["rel_flops_err"] = calibration["rel_error"]
        rep["compute_eligible"] = bool(calibration["matched"])
        rep["crn_seeds"] = seeds_used
        rep["seed_std"] = crn["metric_seed_stds"] if len(seeds_used) > 1 else 0.0
        rep["ci_low"] = crn["ci_low"]
        rep["ci_high"] = crn["ci_high"]
        rep["ci_95"] = crn["ci_95"]
        rep["paired_bootstrap"] = crn["paired_bootstrap"]
        rep["delta_ci_95"] = (
            {
                "ci_low": crn["paired_bootstrap"]["ci_low"],
                "ci_high": crn["paired_bootstrap"]["ci_high"],
                "std_error": crn["paired_bootstrap"]["std_error"],
            }
            if crn["paired_bootstrap"] is not None
            else None
        )
        rep["above_noise_floor"] = crn["above_noise_floor"]
        rep["noise_floor"] = crn["noise_floor"]
        seed_health = aggregate_seed_health(crn["runs"])
        rep["_sample_scores"] = crn["sample_scores"]
        rep["_cluster_ids"] = crn["cluster_ids"]
        rep["_all_losses"] = seed_health["losses"]
        rep["_all_health_entries"] = seed_health["health_entries"]
        rep["_max_grad_norm"] = seed_health["max_grad_norm"]
        rep["_seed_runs"] = crn["runs"]
        return rep


def run_optimizer_shootout(
    preset="dense_gqa",
    optimizers=SUPPORTED_OPTIMIZERS,
    steps=40,
    seed=42,
    *,
    fast=False,
    crn_seeds=None,
    workers: int | None = None,
):
    """Benchmark all supported optimizers with matched WSD-SH LR tuning (hpo_seed=7) and CRN seeds.

    Discloses both the 4096-token large-batch amortized optimizer FLOPs overhead
    (``optimizer_step_flops_overhead_pct``) and the actual single-step micro-batch
    overhead (``actual_step_opt_overhead_pct``).
    """
    from tinyarch_lab.data.eval import paired_clustered_bootstrap

    if fast or steps <= 4:
        steps = min(steps, 4)
    seq_len = 32 if (fast or steps <= 4) else 64
    batch_size = 4 if (fast or steps <= 4) else 12
    vocab_size = 32
    eff_workers = (
        workers
        if workers is not None
        else (
            1
            if os.environ.get("PYTEST_XDIST_WORKER")
            else (min(12, os.cpu_count() or 1) if (len(optimizers) >= 8 and not fast and steps > 4) else 1)
        )
    )
    seeds_used = (
        list(crn_seeds) if crn_seeds is not None else ([seed] if (fast or steps < 20) else list(CRN_DEFAULT_SEEDS))
    )
    hpo_seed = _select_disjoint_hpo_seed(seeds_used)
    lr_grid = (3e-3, 1.0e-2) if (fast or steps < 10) else (1.5e-3, 4.0e-3, 1.0e-2, 2.5e-2, 5.0e-2, 1.0e-1, 2.0e-1)
    rungs = [steps] if (fast or steps < 10) else sorted({max(4, steps // 4), max(8, steps // 2), steps})
    n_train = max(96, steps * batch_size)

    with _cpu_run(seed):
        cfg = _config(preset, seq_len=seq_len, vocab_size=vocab_size)
        all_data_seeds = list(dict.fromkeys([*seeds_used, hpo_seed]))
        data_by_seed = {
            s_val: make_multitask_dataset(vocab_size=vocab_size, seq_len=seq_len, n_train=n_train, n_val=32, seed=s_val)
            for s_val in all_data_seeds
        }
        for ds in data_by_seed.values():
            ds["metadata"]["probe_loss_weight"] = 1.0
            ds["metadata"]["eval_mode"] = "unweighted_bpb_probe"

        anchor_audit = audit_model_cost(cfg, optimizer_step_tokens=batch_size * seq_len)
        anchor_cost = anchor_audit["flops_per_token_by_optimizer"][OPTIMIZER_COST_KEYS["adamw"]]

        opt_list = list(optimizers)
        if not opt_list:
            return {
                "preset": preset,
                "results": [],
                "hpo_protocol": "wsd_sh_matched",
                "hpo_seed": hpo_seed,
                "eval_mode": "unweighted_bpb_probe",
                "crn_seeds": seeds_used,
                "initialization": "identical seed, config, and matched WSD-SH HPO budget for every optimizer",
            }

        anchor_opt = "adamw" if "adamw" in opt_list else opt_list[0]
        anchor_res = _optimizer_tune_worker(
            (
                anchor_opt,
                cfg.to_dict(),
                data_by_seed,
                steps,
                batch_size,
                seq_len,
                seeds_used,
                anchor_cost,
                lr_grid,
                rungs,
                None,
            )
        )
        anchor_seed_runs = anchor_res.pop("_seed_runs", [])
        anchor_self_boot = paired_clustered_bootstrap(
            anchor_res["_sample_scores"],
            anchor_res["_sample_scores"],
            cluster_ids=anchor_res["_cluster_ids"],
            n_resamples=200,
            seed=43,
        )
        anchor_res["paired_bootstrap"] = anchor_self_boot
        anchor_res["delta_ci_95"] = {
            "ci_low": anchor_self_boot["ci_low"],
            "ci_high": anchor_self_boot["ci_high"],
            "std_error": anchor_self_boot["std_error"],
        }

        remaining_opts = [name for name in opt_list if name != anchor_opt]
        other_tasks = [
            (
                name,
                cfg.to_dict(),
                data_by_seed,
                steps,
                batch_size,
                seq_len,
                seeds_used,
                anchor_cost,
                lr_grid,
                rungs,
                anchor_seed_runs,
            )
            for name in remaining_opts
        ]
        other_results = _pool_map(_optimizer_tune_worker, other_tasks, eff_workers) if other_tasks else []
        for row in other_results:
            row.pop("_seed_runs", None)
        by_opt = {anchor_opt: anchor_res, **{r["optimizer"]: r for r in other_results}}
        results = [dict(by_opt[name]) for name in opt_list]

        # Attach FairnessLedger against the anchor optimizer first so anchor gates propagate.
        anchor_row = next((r for r in results if r["optimizer"] == anchor_opt), results[0])
        anchor_audit_eff = anchor_row["calibration"]["audit"]
        anchor_hpo = anchor_row["hpo_summary"]
        anchor_samples = list(anchor_row.get("_sample_scores") or ())
        anchor_protocol_valid = True
        anchor_above_noise_floor = True
        eval_order = [anchor_row, *[r for r in results if r is not anchor_row]]
        for row in eval_order:
            aud = row["calibration"]["audit"]
            rel_params_err = abs(aud["params_active"] / anchor_audit_eff["params_active"] - 1.0)
            cand_samples = row.pop("_sample_scores", [row["val_bpb"]])
            cand_clusters = row.pop("_cluster_ids", None)
            all_losses = (
                row.pop("_all_losses", None)
                or [float(p["train_loss"]) for p in row["learning_curve"]]
                or [row["val_loss"]]
            )
            all_health_entries = row.pop("_all_health_entries", None) or row["health_curve"]
            all_max_grad_norm = row.pop("_max_grad_norm", None)
            if all_max_grad_norm is None:
                all_max_grad_norm = max(
                    (
                        float(h["pre_clip_grad_norm"] if h.get("pre_clip_grad_norm") is not None else h["grad_norm"])
                        for h in row["health_curve"]
                        if (h.get("pre_clip_grad_norm") is not None or h.get("grad_norm") is not None)
                    ),
                    default=None,
                )
            cand_hpo = row["hpo_summary"]
            is_anchor_opt = row is anchor_row
            row["anchor_tokens"] = anchor_row["tokens_seen"]
            row["rel_tokens_err"] = abs(row["tokens_seen"] / row["anchor_tokens"] - 1.0)
            anchor_compute = anchor_row["flops_per_token"] * row["anchor_tokens"]
            row["cumulative_flops_err"] = abs(row["flops_per_token"] * row["tokens_seen"] / anchor_compute - 1.0)
            ledger = evaluate_run_fairness(
                None,
                rel_flops_err=row["rel_flops_err"],
                cumulative_flops_err=row["cumulative_flops_err"],
                rel_tokens_err=row["rel_tokens_err"],
                rel_params_err=rel_params_err,
                anchor_protocol_valid=True if is_anchor_opt else anchor_protocol_valid,
                anchor_above_noise_floor=True if is_anchor_opt else anchor_above_noise_floor,
                losses=all_losses,
                final_loss=row["val_loss"],
                max_grad_norm=all_max_grad_norm,
                health_report=row["health"],
                health_curve=all_health_entries,
                candidate_scores=cand_samples,
                baseline_scores=anchor_samples
                if (anchor_samples and len(anchor_samples) == len(cand_samples))
                else None,
                paired_bootstrap=row.get("paired_bootstrap"),
                random_chance_floor=math.log2(vocab_size),
                cluster_ids=cand_clusters,
                lr_tuned=True,
                anchor_lr_tuned=True,
                candidate_hpo_trials=cand_hpo.get("trials_evaluated"),
                anchor_hpo_trials=anchor_hpo.get("trials_evaluated"),
                candidate_hpo_flops=cand_hpo.get("total_hpo_flops"),
                anchor_hpo_flops=anchor_hpo.get("total_hpo_flops"),
                wsd_sh_matched=bool(cand_hpo.get("wsd_sh_matched", True)),
                hpo_budget_matched=True,
                hpo_schedule=cand_hpo.get("hpo_schedule", "wsd_sh"),
                eval_mode="unweighted_bpb_probe",
                probe_loss_weight_eval=1.0,
                is_anchor=is_anchor_opt,
                max_rel_flops_err=0.015,
                max_rel_params_err=None,
                seed=seed,
            )
            if is_anchor_opt:
                anchor_protocol_valid = bool(ledger["fairness"]["protocol_valid"])
                anchor_above_noise_floor = (
                    bool(ledger["fairness"]["above_noise_floor"]) if len(seeds_used) >= 2 else True
                )
            row["fairness"] = ledger["fairness"]
            cost_ok = bool(
                row["calibration"]["matched"] and row["rel_flops_err"] <= 0.015 and row["cumulative_flops_err"] <= 0.02
            )
            row["compute_eligible"] = cost_ok
            row["delta_val_bpb"] = float(row["val_bpb"] - anchor_row["val_bpb"])

        apply_holm_bonferroni_to_ledgers([row["fairness"] for row in results])
        for row in results:
            cost_ok = bool(
                row["calibration"]["matched"] and row["rel_flops_err"] <= 0.015 and row["cumulative_flops_err"] <= 0.02
            )
            row["admitted"] = bool(cost_ok and len(seeds_used) >= 2 and row["fairness"]["admitted"])
            row["comparison_status"] = _resolve_comparison_status(
                row["admitted"], cost_ok, row["fairness"], len(seeds_used) >= 2
            )

        return {
            "preset": preset,
            "results": results,
            "hpo_protocol": "wsd_sh_matched",
            "hpo_seed": hpo_seed,
            "eval_mode": "unweighted_bpb_probe",
            "crn_seeds": seeds_used,
            "initialization": f"identical seed, config, and matched WSD-SH HPO budget (hpo_seed={hpo_seed}) for every optimizer",
        }


def run_parity_matrix(
    presets=("gdn", "kda", "deltanet", "gla", "mamba3", "rwkv7", "comba", "hybrid_kda_mla_3_1", "dense_gqa"),
    seq_len=64,
    seed=42,
):
    with _cpu_run(seed):
        tokens = torch.randint(0, 256, (2, seq_len), generator=torch.Generator().manual_seed(seed))
        results = []
        for preset in presets:
            torch.random.default_generator.manual_seed(seed)
            config = _config(preset, seq_len)
            suite = run_parity_suite(build_model(config), tokens)
            chunk = suite["chunk_vs_recurrent"]
            if not chunk.get("skipped"):
                chunk["passed"] = chunk["finite"] and chunk["max_abs_diff"] < 1e-4
            results.append({"preset": preset, "config_fingerprint": config.fingerprint, **suite})
        return {
            "results": results,
            "seq_len": seq_len,
            "seed": seed,
            "precision_scope": "numerical simulation; no low-precision kernel speed claims",
        }


def _scaling_cal_worker(args: tuple[Any, ...]) -> tuple[str, int, dict[str, Any], dict[str, Any]]:
    preset, width, step_tokens, anchor_exec, anchor_alg = args
    with _cpu_run(42):
        original = _config(preset, seq_len=32, width=width, vocab_size=64)
        mode = "algorithmic" if original.ffn in ("moe", "latent_moe") else "executed"
        anchor_cost = anchor_alg if mode == "algorithmic" else anchor_exec
        if preset == "dense_gqa":
            bounds = dict(min_mult=original.d_ff / width, max_mult=original.d_ff / width)
            cfg_cal, rep_cal = _fast_calibrate_width(
                original,
                anchor_cost,
                optimizer_step_tokens=step_tokens,
                tolerance=0.01,
                optimizer="muon_hybrid",
                cost_mode=mode,
                **bounds,
            )
            return preset, width, cfg_cal.to_dict(), rep_cal
        if mode == "algorithmic":
            cfg_cal, rep_cal = _calibrate_micro_config(
                original,
                anchor_cost,
                optimizer_step_tokens=step_tokens,
                cost_mode=mode,
            )
            return preset, width, cfg_cal.to_dict(), rep_cal
        cfg_cal, rep_cal = _fast_calibrate_width(
            original,
            anchor_cost,
            optimizer_step_tokens=step_tokens,
            tolerance=0.01,
            optimizer="muon_hybrid",
            cost_mode=mode,
            min_mult=0.25,
            max_mult=12.0,
        )
        if not rep_cal["matched"]:
            cfg_cal, rep_cal = _calibrate_micro_config(
                original,
                anchor_cost,
                optimizer_step_tokens=step_tokens,
                cost_mode=mode,
            )
        return preset, width, cfg_cal.to_dict(), rep_cal


def _scaling_run_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    preset, width, step_budget, config_dict, calibration, data, batch_size, seed, *extra = args
    lr_val = float(extra[0]) if len(extra) > 0 else 4e-3
    wd_val = float(extra[1]) if len(extra) > 1 else 0.01
    beta2_val = float(extra[2]) if len(extra) > 2 and extra[2] is not None else 0.95
    collect_mds6 = bool(extra[3]) if len(extra) > 3 else False
    with _cpu_run(seed):
        cfg = LMConfig(**config_dict)
        collect_steps = sorted(
            {1, max(1, step_budget // 4), max(1, step_budget // 2), max(1, 3 * step_budget // 4), step_budget}
        )
        trained = _train(
            cfg,
            data,
            "muon_hybrid",
            step_budget,
            batch_size,
            seed,
            lr_schedule="wsd",
            lr=lr_val,
            min_lr=lr_val * 0.1,
            weight_decay=wd_val,
            betas=(0.9, beta2_val),
            collect_steps=collect_steps,
            probe_loss_weight=1.0,
            collect_mds6=collect_mds6,
            mds6_trials=4,
            mds6_bootstrap=100,
        )
        trained.pop("val_bpb_samples", None)
        return {
            "preset": preset,
            "width": width,
            "step_budget": step_budget,
            "config_dict": config_dict,
            "calibration": calibration,
            "trained": trained,
        }


def run_scaling_ladder_demo(
    widths=(48, 64, 96, 128),
    steps=40,
    seed=42,
    *,
    workers: int = 1,
    run_mds6_all_seeds: bool = False,
):
    """Run independent terminal training runs at distinct width and step-budget cells."""
    if len(widths) < 3 or len(set(widths)) != len(widths) or any(w < 16 or w % 8 for w in widths):
        raise ValueError("Use at least three distinct widths divisible by eight")
    if steps < 2:
        raise ValueError("Need at least two updates to vary the token budget in scaling fits")
    with _cpu_run(seed):
        results = []
        candidates = {}
        # Increase real token budgets so adjacent compute rungs exceed 2x.
        batches = {width: 2 * (2**index) for index, width in enumerate(sorted(widths))}
        step_budgets = sorted({max(1, steps // 2), steps})
        data = make_multitask_dataset(
            vocab_size=64,
            seq_len=32,
            n_train=max(96, steps * max(batches.values())),
            n_val=16,
            seed=seed,
        )
        families = ("dense_gqa", "hybrid_kda_mla_3_1", "t3_looped_moe")
        anchors = {
            width: audit_model_cost(
                _config("dense_gqa", seq_len=32, width=width, vocab_size=64),
                optimizer_step_tokens=batches[width] * 32,
            )
            for width in widths
        }
        cal_args = [
            (
                preset,
                width,
                batches[width] * 32,
                anchors[width]["flops_per_token"],
                anchors[width]["algorithmic_flops_per_token"],
            )
            for preset in families
            for width in widths
        ]
        for preset, width, cfg_dict, rep_cal in _pool_map(_scaling_cal_worker, cal_args, workers):
            candidates[preset, width] = (LMConfig(**cfg_dict), rep_cal)

        # Launch an independent complete run for every (family, width, step_budget)
        # using scale_lr_wd_for_batch_and_horizon from the smallest width & full steps.
        base_width = min(widths)
        base_batch_tokens = batches[base_width] * 32
        scaled_by_cell: dict[tuple[int, int], dict[str, Any]] = {}
        for width in widths:
            for sb in step_budgets:
                scaled_by_cell[width, sb] = scale_lr_wd_for_batch_and_horizon(
                    4e-3,
                    0.01,
                    base_batch_tokens,
                    batches[width] * 32,
                    base_steps=steps,
                    target_steps=sb,
                    optimizer="muon_hybrid",
                )
        tasks = [
            (
                preset,
                width,
                sb,
                candidates[preset, width][0].to_dict(),
                candidates[preset, width][1],
                data,
                batches[width],
                seed,
                scaled_by_cell[width, sb]["lr"],
                scaled_by_cell[width, sb]["weight_decay"],
                scaled_by_cell[width, sb]["beta2"],
                bool(run_mds6_all_seeds),
            )
            for preset in families
            for width in widths
            for sb in step_budgets
        ]
        completed = _pool_map(_scaling_run_worker, tasks, workers)
        by_key = {(item["preset"], item["width"], item["step_budget"]): item for item in completed}

        max_sb = max(step_budgets)
        for preset in families:
            rungs, points = [], []
            for width in widths:
                config, calibration = candidates[preset, width]
                audit = calibration["audit"]
                params = audit["params_active"]
                actual_flops = audit["calibration_flops_per_token"]
                cumulative_error = abs(actual_flops / calibration["anchor_flops_per_token"] - 1)
                admitted = calibration["matched"] and cumulative_error <= 0.02

                for sb in step_budgets:
                    trained = by_key[preset, width, sb]["trained"]
                    points.append(
                        {
                            "N": params,
                            "D": trained["tokens_seen"],
                            "C": actual_flops * trained["tokens_seen"],
                            "flops_per_token": actual_flops,
                            "loss": trained["val_loss"],
                            "scaled_lr": scaled_by_cell[width, sb]["lr"],
                            "scaled_weight_decay": scaled_by_cell[width, sb]["weight_decay"],
                            "independent_terminal_run": True,
                        }
                    )

                final_trained = by_key[preset, width, max_sb]["trained"]
                rung_entry = {
                    "width": width,
                    "N": params,
                    "D": final_trained["tokens_seen"],
                    "C": actual_flops * final_trained["tokens_seen"],
                    **_cost_metadata(config, audit),
                    "comparison_basis": "iso_flops",
                    "loss": final_trained["val_loss"],
                    "config_fingerprint": config.fingerprint,
                    "config": config.to_dict(),
                    "protocol": final_trained["protocol"],
                    "protocol_fingerprint": final_trained["protocol_fingerprint"],
                    "calibration": calibration,
                    "compute_eligible": admitted,
                    "admitted": False,
                    "comparison_status": "descriptive_only: no FairnessLedger",
                    "flops_per_token": actual_flops,
                    "actual_flops_per_token": audit["executed_reference_flops_per_token"],
                    "cumulative_flops_err": cumulative_error,
                    "params_total": audit["params_total"],
                    "params_active": params,
                    "params_effective": math.sqrt(audit["params_total"] * params),
                    "fixed_state_bytes": audit["fixed_state_bytes"],
                    "kv_or_state_bytes_per_token": audit["kv_or_state_bytes_per_token"]
                    + audit["fixed_state_bytes"] / 32,
                    **{
                        k: final_trained[k]
                        for k in (
                            "mqar_acc",
                            "induction_acc",
                            "val_bpb",
                            "health",
                            "tokens_per_sec",
                            "parity_preflight",
                        )
                    },
                    "learning_curve": final_trained["learning_curve"],
                }
                if "mds6" in final_trained:
                    rung_entry["mds6"] = final_trained["mds6"]
                rungs.append(rung_entry)
            fit_fixed_e = (
                None if len(points) >= 5 else (0.5 * min(p["loss"] for p in points) if len(points) >= 4 else 0.0)
            )
            fit = _json_value(fit_chinchilla_power_law(points, fixed_E=fit_fixed_e))
            results.append(
                {
                    "preset": preset,
                    "rungs": rungs,
                    "fit_points": points,
                    "fit": fit,
                    "verification": verify_scaling_ladder(rungs),
                }
            )
        return {
            "tier": "T0",
            "dataset": data["metadata"],
            "data_policy": "single_epoch_fresh_sequences",
            "compute_convention": "C = audited flops_per_token * D",
            "budget_scope": "Independent terminal runs per width and step-budget pair; batch size doubles between ascending widths for >= 2x compute spacing.",
            "run_mds6_all_seeds": bool(run_mds6_all_seeds),
            "results": results,
            "seed": seed,
            "scope": "T0 synthetic independent-terminal width/token-scaling diagnostic (not a 50B Chinchilla extrapolation claim)",
        }


_HW_EXPORT_FIELDS = (
    "id",
    "name",
    "vendor",
    "memory_gb",
    "hbm_bw_tb_s",
    "bf16_tflops",
    "fp8_tflops",
    "fp4_tflops",
    "interconnect_bw_gb_s",
    "interconnect_type",
    "l2_cache_mb",
    "rdma_bw_gb_s",
    "scale_up_domain",
    "sfu_tflops",
    "spec_status",
    "notes",
)


def run_systems_sweeps():
    from tinyarch_lab.systems.hardware import HARDWARE_CATALOG
    from tinyarch_lab.systems.kv_cache import ARCHITECTURES, sweep_kv_wall
    from tinyarch_lab.systems.parallelism import plan_3d_parallelism
    from tinyarch_lab.systems.roofline import analyze_roofline, linear_vs_full_crossover
    from tinyarch_lab.systems.serving import simulate_pd_disaggregation, simulate_speculative_decoding

    plans = []
    for name, total, active, layers, width, heads, kv, tp, pp, ep in (
        ("7B Dense", 7, 7, 32, 4096, 32, 32, 2, 1, 1),
        ("70B GQA", 70, 70, 80, 8192, 64, 8, 4, 4, 1),
        ("671B-A37B MoE", 671, 37, 64, 7168, 56, 8, 1, 4, 8),
    ):
        args: dict[str, Any] = dict(
            params_total_b=total,
            params_active_b=active,
            n_layers=layers,
            d_model=width,
            n_heads=heads,
            n_kv_heads=kv,
            seq_len=8192,
            global_batch_tokens=1048576,
            n_gpus=64,
            tp=tp,
            pp=pp,
            ep=ep,
            cp=2,
        )
        plans.append({"name": name, "inputs": args, **plan_3d_parallelism(**args)})
    hardware = [{field: getattr(spec, field) for field in _HW_EXPORT_FIELDS} for spec in HARDWARE_CATALOG.values()]
    return _json_value(
        {
            "hardware": hardware,
            "kv_wall": sweep_kv_wall(hw_id="b200_sxm", model_scale="70b"),
            "kv_wall_7b_h100": sweep_kv_wall(hw_id="h100_sxm", model_scale="7b"),
            "prefill_crossover": {hw: linear_vs_full_crossover(hw) for hw in HARDWARE_CATALOG},
            "roofline": [
                {"hw_id": hw, "arch": arch, **analyze_roofline(hw, arch, 7, 7, 32, 32, 8, 128, 8192)}
                for hw in HARDWARE_CATALOG
                for arch in ARCHITECTURES
            ],
            "pd_disaggregation": [
                {"input_len": length, "prefix_hit_rate": hit, **simulate_pd_disaggregation(length, 256, hit, 4)}
                for length in (1024, 8192, 32768)
                for hit in (0.0, 0.5, 0.9)
            ],
            "speculative_decoding": [
                {
                    "alpha": alpha,
                    "gamma": gamma,
                    "batch_size": batch,
                    "is_moe": moe,
                    **simulate_speculative_decoding(alpha, gamma, batch, is_moe=moe),
                }
                for alpha in (0.3, 0.5, 0.7, 0.9)
                for gamma in (1, 2, 4, 8)
                for batch in (1, 32, 128)
                for moe in (False, True)
            ],
            "parallelism": plans,
            "scope": "analytical estimates, not measured hardware benchmarks",
        }
    )


def run_full_benchmark(fast: bool = False, workers: int = 1) -> dict[str, Any]:
    from tinyarch_lab.scaling.mup import run_coordinate_check

    steps, length, batch = (2, 32, 2) if fast else (60, 96, 8)
    seeds = (42,) if fast else CRN_DEFAULT_SEEDS
    protocol = Protocol(
        "deterministic-multitask-fast" if fast else "deterministic-multitask",
        "1",
        length,
        32,
        batch * length,
        steps * batch * length,
        eval_metrics=("val_loss", "val_bpb", "mqar_acc", "induction_acc"),
    )
    with _cpu_run():
        result = {
            "schema": "tinyarch-lab-benchmark-v1",
            "fast": fast,
            "protocol": asdict(protocol),
            "protocol_fingerprint": protocol.fingerprint,
            "protocol_scope": "Top-level budget describes isoFLOP suite; each training row carries its own protocol",
            "isoflop": run_isoflop_shootout(
                steps=steps, batch_size=batch, seq_len=length, fast=fast, crn_seeds=seeds, workers=workers
            ),
            "optimizers": run_optimizer_shootout(steps=2 if fast else 40, fast=fast, crn_seeds=seeds, workers=workers),
            "parity": run_parity_matrix(seq_len=32 if fast else 64),
            "scaling": run_scaling_ladder_demo(
                widths=(32, 48, 64, 96) if fast else (48, 64, 96, 128), steps=2 if fast else 40, workers=workers
            ),
            "systems": run_systems_sweeps(),
            "mup": run_coordinate_check(widths=(32, 64, 128) if fast else (64, 128, 256, 512), steps=2 if fast else 10),
        }
        package = Path(__file__).resolve().parents[1]
        result["source_fingerprints"] = {
            name: ast_source_hash(list((package / name).rglob("*.py")))
            for name in ("models", "protocol", "optim", "scaling", "systems", "experiments")
        }
        result["source_fingerprints"]["cli"] = ast_source_hash([package / "cli.py", package / "__main__.py"])
        return cast("dict[str, Any]", _json_value(result))
