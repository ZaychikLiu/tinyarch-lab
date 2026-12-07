"""Tiny CPU RLVR experiment and scoped exact MoE routing replay.

The demo verifies binary parity of three input bits. It trains a real ModularLM
from sampled completions, with no supervised warm start. Reported metrics are
illustrations on this finite task, not architecture benchmark claims.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, cast

import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

from ..models.config import LMConfig
from ..models.macro.moe import MoEFFN
from ..models.registry import build_model
from ..optim.internal_medicine import compute_rlvr_internal_medicine
from .algorithms import (
    cispo_loss,
    dapo_loss,
    dr_grpo_loss,
    gmpo_loss,
    group_advantages,
    grpo_loss,
    gspo_loss,
    length_penalty_reward,
    maxrl_pass_at_k_loss,
    opo_loss,
    reinforce_pp_loss,
    reinforce_zero_loss,
    rloo_loss,
    sapo_loss,
    tis_mis_correction,
    vimco_loss,
)
from .frontier_rl import compute_token_entropy_covariance


class _RouteMode(TorchFunctionMode):
    def __init__(self, buffer, key, replay):
        self.buffer, self.key, self.replay = buffer, key, replay
        self._skipped_group_argsort = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func.__name__ not in ("topk", "argsort")
            or not args
            or not isinstance(args[0], Tensor)
            or args[0].ndim not in (2, 3)
            or args[0].shape[-1] != self.buffer.expert_counts[self.key]
        ):
            return func(*args, **kwargs)
        scores = args[0]
        if func.__name__ == "topk":
            dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
            if dim not in (-1, scores.ndim - 1):
                raise ValueError("router replay supports top-k on the expert axis only")
            if self.replay:
                indices = self.buffer.replay(self.key, device=scores.device)
                k = args[1] if len(args) > 1 else kwargs["k"]
                if indices.shape != (*scores.shape[:-1], k):
                    raise ValueError("replayed expert indices do not match this token batch")
                return torch.return_types.topk((scores.gather(-1, indices), indices))
            result = func(*args, **kwargs)
            self.buffer.store(self.key, result.indices)
            return result
        if func.__name__ == "argsort":
            descending = bool(args[2] if len(args) > 2 else kwargs.get("descending", False))
            if not descending:
                return func(*args, **kwargs)
            dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
            if dim not in (-1, scores.ndim - 1):
                raise ValueError("router replay supports argsort on the expert axis only")
            expert_count = self.buffer.expert_counts[self.key]
            if self.buffer.n_groups.get(self.key, 1) == expert_count and not self._skipped_group_argsort:
                self._skipped_group_argsort = True
                return func(*args, **kwargs)
            k = self.buffer.top_k[self.key]
            if self.replay:
                indices = self.buffer.replay(self.key, device=scores.device)
                if indices.shape != (*scores.shape[:-1], k):
                    raise ValueError("replayed expert indices do not match this token batch")
                replayed = torch.zeros(scores.shape, dtype=torch.long, device=scores.device)
                replayed[..., :k] = indices
                return replayed
            result = func(*args, **kwargs)
            self.buffer.store(self.key, result[..., :k])
            return result
        return func(*args, **kwargs)


class RouterReplayBuffer:
    """Record/replay top-k selections while preserving live router weights.

    Use ``with buffer.capture(model): model(ids)`` followed by
    ``with buffer.apply(model): model(ids)``. Each context temporarily wraps only
    MoEFFN forwards and restores them even on failure. Contexts MUST NOT overlap
    across threads on the same model. Hash routing is deterministic and skipped.
    """

    def __init__(self):
        self.routes: dict[str, list[Tensor]] = {}
        self.positions: dict[str, int] = {}
        self.expert_counts: dict[str, int] = {}
        self.top_k: dict[str, int] = {}
        self.n_groups: dict[str, int] = {}

    def clear(self):
        self.expert_counts.clear()
        self.top_k.clear()
        self.n_groups.clear()
        self.routes.clear()
        self.positions.clear()

    def store(self, key: str, indices: Tensor):
        if indices.dtype != torch.long:
            raise ValueError("expert indices must be int64")
        self.routes.setdefault(key, []).append(indices.detach().cpu().clone())

    def replay(self, key: str, *, device=None) -> Tensor:
        position = self.positions.get(key, 0)
        if key not in self.routes or position >= len(self.routes[key]):
            raise ValueError(f"no recorded routing for {key} invocation {position}")
        self.positions[key] = position + 1
        return self.routes[key][position].to(device=device).clone()

    @contextmanager
    def _context(self, model, replay):
        if replay:
            self.positions.clear()
        else:
            self.clear()
        originals = []
        try:
            for name, module in model.named_modules():
                if not isinstance(module, MoEFFN) or module.config.moe_balance == "hash":
                    continue
                if module.config.moe_balance not in ("aux_loss", "aux_free", "quantile", "mqb"):
                    raise ValueError("router replay requires token-choice top-k routing")
                self.expert_counts[name] = module.num_experts + module.num_zero_experts
                self.top_k[name] = module.top_k
                self.n_groups[name] = module.config.moe_n_groups
                original = module.forward
                had_local = "forward" in module.__dict__
                originals.append((module, original, had_local))

                def wrapped(*args, _name=name, _original=original, **kwargs):
                    with _RouteMode(self, _name, replay):
                        return _original(*args, **kwargs)

                cast("Any", module).forward = wrapped
            yield self
            if replay and any(self.positions.get(k, 0) != len(v) for k, v in self.routes.items()):
                raise ValueError("training forward did not consume every recorded route")
        finally:
            for module, original, had_local in originals:
                if had_local:
                    cast("Any", module).forward = original
                else:
                    del module.forward

    def capture(self, model):
        return self._context(model, False)

    def apply(self, model):
        return self._context(model, True)


def compute_router_replay_agreement(
    rollout_routes: Tensor | Mapping[str, Sequence[Tensor] | Tensor] | Sequence[Tensor] | None,
    train_routes: Tensor | Mapping[str, Sequence[Tensor] | Tensor] | Sequence[Tensor] | None,
    *,
    mask: Tensor | None = None,
) -> dict[str, Any]:
    """Compare rollout-captured vs trainer-recomputed MoE expert selections."""
    if rollout_routes is None or train_routes is None:
        return {
            "router_replay_agreement": 0.0,
            "router_replay_applicable": False,
            "total_comparisons": 0,
            "matched_comparisons": 0,
        }

    pairs: list[tuple[Tensor, Tensor]] = []
    if isinstance(rollout_routes, Mapping) and isinstance(train_routes, Mapping):
        for key in sorted(rollout_routes.keys() & train_routes.keys()):
            r_raw = rollout_routes[key]
            t_raw = train_routes[key]
            r_seq = [r_raw] if isinstance(r_raw, Tensor) else list(r_raw)
            t_seq = [t_raw] if isinstance(t_raw, Tensor) else list(t_raw)
            if len(r_seq) != len(t_seq):
                raise ValueError(f"Mismatched router invocation counts for {key!r}")
            pairs.extend(zip(r_seq, t_seq))
    elif isinstance(rollout_routes, Tensor) and isinstance(train_routes, Tensor):
        pairs.append((rollout_routes, train_routes))
    elif (
        isinstance(rollout_routes, Sequence)
        and not isinstance(rollout_routes, (str, bytes))
        and isinstance(train_routes, Sequence)
        and not isinstance(train_routes, (str, bytes))
    ):
        if len(rollout_routes) != len(train_routes):
            raise ValueError("Mismatched router route sequence lengths")
        pairs.extend(zip(rollout_routes, train_routes))
    else:
        raise TypeError("rollout_routes and train_routes must have matching container types")

    total = 0
    matched = 0
    valid_mask = mask.bool().cpu() if mask is not None else None
    for r_tensor, t_tensor in pairs:
        if not isinstance(r_tensor, Tensor) or not isinstance(t_tensor, Tensor):
            raise TypeError("Router route entries must be Tensors")
        if r_tensor.shape != t_tensor.shape:
            raise ValueError("Rollout and trainer route tensors must have matching shapes")
        if r_tensor.numel() == 0:
            continue
        r_cpu = r_tensor.detach().cpu()
        t_cpu = t_tensor.detach().cpu().to(r_cpu.device)
        eq = r_cpu.eq(t_cpu).all(dim=-1) if r_cpu.ndim >= 2 else r_cpu.eq(t_cpu)
        if valid_mask is not None and eq.shape == valid_mask.shape:
            eq = eq[valid_mask]
        elif valid_mask is not None and eq.numel() == valid_mask.numel():
            eq = eq.reshape(-1)[valid_mask.reshape(-1)]
        total += int(eq.numel())
        matched += int(eq.sum().item())

    if total == 0:
        return {
            "router_replay_agreement": 0.0,
            "router_replay_applicable": False,
            "total_comparisons": 0,
            "matched_comparisons": 0,
        }
    return {
        "router_replay_agreement": float(matched / total),
        "router_replay_applicable": True,
        "total_comparisons": total,
        "matched_comparisons": matched,
    }


def _rollout_metrics(
    rewards,
    objective_rewards,
    sampled,
    old,
    infer,
    valid,
    active,
    truncated,
    k,
    *,
    behavior_logp: Tensor | None = None,
    staleness: Tensor | Sequence[float] | None = None,
    stale_dropped: Tensor | Sequence[bool | int | float] | None = None,
    infra_errors: Tensor | Sequence[bool | int | float] | None = None,
    rollout_routes: Tensor | Mapping[str, Sequence[Tensor] | Tensor] | Sequence[Tensor] | None = None,
    train_routes: Tensor | Mapping[str, Sequence[Tensor] | Tensor] | Sequence[Tensor] | None = None,
):
    """Report raw token IS, adjacent repeats and group-normalized objective advantages.

    Valid tokens include terminal EOS. Effective group size counts completions
    retained by the training mask per prompt. Dense policies have zero replay
    comparisons and report 0 agreement with router_replay_applicable=False.
    """
    valid = valid.bool()
    pairs = valid[..., :-1] & valid[..., 1:]
    repeats = sampled[..., :-1].eq(sampled[..., 1:])[pairs]
    stats = compute_rlvr_internal_medicine(
        old.reshape(-1, old.shape[-1]),
        infer.reshape(-1, infer.shape[-1]),
        rewards,
        completion_mask=valid.reshape(-1, valid.shape[-1]),
        k_eval=k,
        repetition_flags=repeats,
        truncated_flags=truncated,
    )
    retained = active.bool().any(-1)
    advantages = group_advantages(objective_rewards, mask=retained)
    cov = compute_token_entropy_covariance(advantages, old.detach(), valid)
    entropy_drift = float(-cov.sum() / valid.sum().clamp_min(1))
    group_active = retained.any(-1)
    active_groups = float(group_active.sum().clamp_min(1))
    all_pass = (((rewards > 0) | ~retained).all(-1) & group_active).float().sum() / active_groups
    all_fail = (((rewards <= 0) | ~retained).all(-1) & group_active).float().sum() / active_groups
    replay = compute_router_replay_agreement(rollout_routes, train_routes, mask=valid)

    metrics: dict[str, Any] = {
        "valid_completion_tokens": stats["valid_completion_tokens"],
        "effective_completion_tokens": int(active.bool().sum()),
        "effective_group_size": float(retained.float().sum(-1).mean()),
        "reward_std": stats["reward_std"] if stats["reward_std"] is not None else 0.0,
        "advantage_std": float(advantages[retained].std(unbiased=False)) if retained.any() else 0.0,
        "zero_variance_group_fraction": (
            stats["zero_variance_group_fraction"] if stats["zero_variance_group_fraction"] is not None else 0.0
        ),
        "all_pass_group_frac": float(all_pass),
        "all_fail_group_frac": float(all_fail),
        "importance_ratio_p95": stats["importance_ratio_p95"] if stats["importance_ratio_p95"] is not None else 1.0,
        "importance_ess": stats["importance_ess"] if stats["importance_ess"] is not None else 0.0,
        "importance_ess_ratio": stats["importance_ess_ratio"] if stats["importance_ess_ratio"] is not None else 0.0,
        "rollout_train_kl": stats["rollout_train_kl"] if stats["rollout_train_kl"] is not None else 0.0,
        "rollout_train_kl_k3": stats["rollout_train_kl_k3"] if stats["rollout_train_kl_k3"] is not None else 0.0,
        "max_prob_diff": stats["max_prob_diff"] if stats["max_prob_diff"] is not None else 0.0,
        "ppl_ratio": stats["ppl_ratio"] if stats["ppl_ratio"] is not None else 1.0,
        "entropy_drift": entropy_drift,
        "truncation_rate": stats["truncation_rate"] if stats["truncation_rate"] is not None else 0.0,
        "repetition_rate": stats["repetition_rate"] or 0.0,
        "router_replay_agreement": replay["router_replay_agreement"],
        "router_replay_applicable": replay["router_replay_applicable"],
        "pass_at_k_k": k,
        "pass_pow_k_k": k,
    }
    if behavior_logp is not None:
        behav = behavior_logp.detach().double()
        if behav.shape != old.shape:
            raise ValueError("behavior_logp must match old logp shape")
        behav_v = behav[valid]
        old_v = old.detach().double()[valid]
        infer_v = infer.detach().double()[valid]
        if behav_v.numel():
            c_ratio = (infer_v - behav_v).clamp(-60.0, 60.0).exp()
            rho_ratio = (old_v - infer_v).clamp(-60.0, 60.0).exp()
            c_p95 = float(c_ratio.quantile(0.95))
            rho_p95 = float(rho_ratio.quantile(0.95))
        else:
            c_p95, rho_p95 = 1.0, 1.0
        metrics["c_ratio_p95"] = c_p95
        metrics["rho_ratio_p95"] = rho_p95
        metrics["separated_is"] = {"c_ratio_p95": c_p95, "rho_ratio_p95": rho_p95}
    if staleness is not None:
        st = torch.as_tensor(staleness, dtype=torch.float64).reshape(-1)
        st = st[torch.isfinite(st)]
        metrics["avg_staleness"] = float(st.mean()) if st.numel() else 0.0
        metrics["max_staleness"] = float(st.max()) if st.numel() else 0.0
        if stale_dropped is not None:
            sd = torch.as_tensor(stale_dropped, dtype=torch.float64).reshape(-1)
            metrics["stale_drop_rate"] = float((sd != 0).double().mean()) if sd.numel() else 0.0
        else:
            metrics["stale_drop_rate"] = 0.0
    if infra_errors is not None:
        err = torch.as_tensor(infra_errors, dtype=torch.float64).reshape(-1)
        metrics["infra_error_rate"] = float((err != 0).double().mean()) if err.numel() else 0.0
    return metrics


def run_rlvr_demo(
    algorithm="grpo",
    steps=16,
    group_size=4,
    mismatch_noise=0.0,
    use_tis=True,
    seed=42,
    *,
    completion_tokens=1,
    inner_updates=1,
    kl_coef=None,
    dynamic_sampling=False,
    length_penalty=0.0,
) -> dict:
    """On-policy parity RL with an explicitly perturbed rollout distribution.

    pass@k is the fraction of prompt groups with at least one correct sample;
    pass^k is the fraction where ALL k samples are correct. Importance ratios
    use normalized probabilities from the actual perturbed sampling engine.
    """
    losses: dict[str, Callable[..., Tensor]] = {
        "grpo": grpo_loss,
        "dapo": dapo_loss,
        "reinforce_pp": reinforce_pp_loss,
        "rloo": rloo_loss,
        "maxrl": maxrl_pass_at_k_loss,
        "gspo": gspo_loss,
        "cispo": cispo_loss,
        "sapo": sapo_loss,
        "reinforce_zero": reinforce_zero_loss,
        "vimco": vimco_loss,
        "dr_grpo": dr_grpo_loss,
        "gmpo": gmpo_loss,
    }
    if (
        algorithm not in losses
        or steps < 1
        or group_size < 2
        or mismatch_noise < 0
        or completion_tokens < 1
        or inner_updates < 1
        or not math.isfinite(length_penalty)
        or length_penalty < 0
        or (kl_coef is not None and kl_coef < 0)
    ):
        raise ValueError("invalid algorithm, steps, group_size, or mismatch_noise")
    if algorithm == "vimco" and inner_updates != 1:
        raise ValueError("VIMCO requires one on-policy inner update per rollout")
    use_tis = bool(use_tis and algorithm not in ("reinforce_zero", "vimco"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            config = LMConfig(
                vocab_size=4,
                seq_len=max(8, 4 + completion_tokens),
                d_model=16,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=8,
                d_ff=32,
                tie_embeddings=False,
            )
            model = build_model(config)
            # Frozen configuration metadata can contain non-pickleable mappings.
            with torch.random.fork_rng(devices=[]):
                reference = build_model(config)
            reference.load_state_dict(model.state_dict())
            reference.eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
            generator = torch.Generator().manual_seed(seed + 1)
            metric_keys = (
                "reward",
                "entropy",
                "kl",
                "pass@k",
                "pass^k",
                "max_is_ratio",
                "loss",
                "max_policy_ratio_deviation",
                "token_clip_fraction",
                "sequence_clip_fraction",
            )
            curves: dict[str, list[float]] = {k: [] for k in metric_keys}
            for _ in range(steps):
                bits = torch.randint(0, 2, (8, 3), generator=generator)
                prompts = torch.cat((bits, torch.full((8, 1), 2)), -1)
                expanded = prompts.repeat_interleave(group_size, 0)
                truth = bits.sum(-1).remainder(2).repeat_interleave(group_size)
                with torch.no_grad():
                    sequence = expanded
                    samples, old_logs, infer_logs, perturbations = [], [], [], []
                    for _token in range(completion_tokens):
                        train_logits = model(sequence)["logits"][:, -1, :2].float()
                        noise = mismatch_noise * torch.randn(train_logits.shape, generator=generator)
                        infer_all = (train_logits + noise).log_softmax(-1)
                        sampled = torch.multinomial(infer_all.exp(), 1, generator=generator)
                        samples.append(sampled)
                        old_logs.append(train_logits.log_softmax(-1).gather(-1, sampled))
                        infer_logs.append(infer_all.gather(-1, sampled))
                        perturbations.append(noise)
                        sequence = torch.cat((sequence, sampled), -1)
                    sampled = torch.cat(samples, -1)
                    old = torch.cat(old_logs, -1).reshape(8, group_size, completion_tokens)
                    infer = torch.cat(infer_logs, -1).reshape_as(old)
                    noise = torch.stack(perturbations, 1)
                    ref_all = reference(sequence[:, :-1])["logits"][:, 3:, :2].float().log_softmax(-1)
                    ref = ref_all.gather(-1, sampled.unsqueeze(-1)).reshape_as(old)
                    rewards = sampled[:, -1].eq(truth).float().reshape(8, group_size)
                valid = torch.ones_like(old)
                mask = valid
                objective_rewards = length_penalty_reward(rewards, mask.sum(-1), penalty=length_penalty)
                if dynamic_sampling and algorithm == "dapo":
                    # A zero mask excludes tied groups without changing rollout metrics.
                    mask = mask * (rewards.var(-1, unbiased=False) > 0)[:, None, None]
                correction = tis_mis_correction(old, infer, mask, mask) if use_tis else None
                deviations, token_clips, sequence_clips = [], [], []
                for _update in range(inner_updates):
                    cur_all = model(sequence[:, :-1])["logits"][:, 3:, :2].float().log_softmax(-1)
                    cur = cur_all.gather(-1, sampled.unsqueeze(-1)).reshape_as(old)
                    kwargs = {} if kl_coef is None else {"kl_coef": kl_coef}
                    if algorithm == "maxrl":
                        loss = maxrl_pass_at_k_loss(cur, objective_rewards, mask if correction is None else correction)
                    elif algorithm == "reinforce_zero":
                        loss = reinforce_zero_loss(cur, infer, ref, objective_rewards, mask, **kwargs)
                    elif algorithm == "vimco":
                        proposal = (cur_all + noise).log_softmax(-1)
                        sample_logp = proposal.gather(-1, sampled.unsqueeze(-1)).reshape_as(old).sum(-1)
                        loss = vimco_loss(objective_rewards - sample_logp, sample_logp)
                    else:
                        loss = losses[algorithm](
                            cur, old, ref, objective_rewards, mask, correction=correction, **kwargs
                        )
                    with torch.no_grad():
                        ratios = (cur - old).exp()
                        sequence_ratio = (cur - old).mean(-1).exp()
                        deviations.append((ratios - 1).abs().max())
                        token_upper = 1.28 if algorithm in ("cispo", "dapo") else 1.2
                        token_lower = 0.8
                        if algorithm == "gmpo":
                            token_lower, token_upper = math.exp(-0.4), math.exp(0.4)
                        token_clips.append(((ratios < token_lower) | (ratios > token_upper)).float().mean())
                        sequence_clips.append(((sequence_ratio < 0.8) | (sequence_ratio > 1.2)).float().mean())
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if mask.bool().any():
                        optimizer.step()
                with torch.no_grad():
                    entropy = -(cur_all.exp() * cur_all).sum(-1).mean()
                    kl = (cur_all.exp() * (cur_all - ref_all)).sum(-1).mean()
                    stats = (
                        rewards.mean(),
                        entropy,
                        kl,
                        rewards.bool().any(-1).float().mean(),
                        rewards.bool().all(-1).float().mean(),
                        (old - infer).exp().max(),
                        loss,
                        torch.stack(deviations).max(),
                        torch.stack(token_clips).max(),
                        torch.stack(sequence_clips).max(),
                    )
                    for key, value in zip(metric_keys, stats):
                        curves[key].append(float(value.detach()))
                    diagnostics = _rollout_metrics(
                        rewards,
                        objective_rewards,
                        sampled.reshape_as(old),
                        old,
                        infer,
                        valid,
                        mask if correction is None else correction,
                        torch.zeros_like(rewards),
                        group_size,
                    )
                    for key, value in diagnostics.items():
                        curves.setdefault(key, []).append(value)
            return {
                "algorithm": algorithm,
                "task": "three_bit_parity",
                "seed": seed,
                "group_size": group_size,
                "completion_tokens": completion_tokens,
                "inner_updates": inner_updates,
                "kl_coef": kl_coef,
                "use_tis": use_tis,
                "mismatch_noise": mismatch_noise,
                "dynamic_sampling": dynamic_sampling,
                "length_penalty": length_penalty,
                "curves": curves,
                "reward_curve": curves["reward"],
                "final_metrics": {k: v[-1] for k, v in curves.items()},
                "router_replay_applicable": False,
                "config_fingerprint": config.fingerprint,
                "note": "CPU mechanism demo; no claim of benchmark superiority.",
            }
    finally:
        torch.set_num_threads(threads)


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def run_rlvr_variable_length_eval(
    algorithm: str = "grpo",
    steps: int = 8,
    group_size: int = 4,
    *,
    num_prompts: int = 8,
    min_prompt_len: int = 2,
    max_prompt_len: int = 5,
    max_completion_tokens: int = 6,
    mismatch_noise: float = 0.0,
    use_tis: bool = True,
    seed: int = 42,
    kl_coef: float | None = None,
    length_penalty: float = 0.0,
    k_eval: int | None = None,
) -> dict:
    """Variable-length verifiable binary-count reasoning and pass@k RLVR evaluation.

    Prompts have varying lengths ``L in [min_prompt_len, max_prompt_len]`` over bits
    {0, 1} followed by a separator token. Completions emit variable-length minimal
    binary representations of ``sum(bits)`` terminated by ``EOS`` (with trailing
    tokens masked out), avoiding fixed 3-bit XOR or fixed-length collapse.
    """
    losses: dict[str, Callable[..., Tensor]] = {
        "grpo": grpo_loss,
        "dapo": dapo_loss,
        "reinforce_pp": reinforce_pp_loss,
        "rloo": rloo_loss,
        "maxrl": maxrl_pass_at_k_loss,
        "gspo": gspo_loss,
        "cispo": cispo_loss,
        "sapo": sapo_loss,
        "reinforce_zero": reinforce_zero_loss,
        "dr_grpo": dr_grpo_loss,
        "gmpo": gmpo_loss,
        "opo": opo_loss,
    }
    eval_k = group_size if k_eval is None else k_eval
    if (
        algorithm not in losses
        or steps < 1
        or group_size < 2
        or num_prompts < 1
        or min_prompt_len < 1
        or max_prompt_len < min_prompt_len
        or max_completion_tokens < 2
        or mismatch_noise < 0
        or not math.isfinite(length_penalty)
        or length_penalty < 0
        or (kl_coef is not None and kl_coef < 0)
        or not (1 <= eval_k <= group_size)
    ):
        raise ValueError("invalid variable-length RLVR evaluation arguments")

    eos_id, sep_id, pad_id = 2, 3, 4
    n_actions = 3  # {0, 1, EOS}
    use_tis = bool(use_tis and algorithm != "reinforce_zero")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            config = LMConfig(
                vocab_size=5,
                seq_len=max(16, max_prompt_len + 1 + max_completion_tokens),
                d_model=16,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=8,
                d_ff=32,
                tie_embeddings=False,
            )
            model = build_model(config)
            with torch.random.fork_rng(devices=[]):
                reference = build_model(config)
            reference.load_state_dict(model.state_dict())
            reference.eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
            generator = torch.Generator().manual_seed(seed + 1)

            metric_keys = (
                "reward",
                "pass@1",
                "pass@k",
                "pass^k",
                "mean_length",
                "length_std",
                "eos_rate",
                "entropy",
                "kl",
                "loss",
            )
            curves: dict[str, list[float]] = {k: [] for k in metric_keys}
            observed_lengths: set[int] = set()
            observed_prompt_lengths: set[int] = set()

            for _ in range(steps):
                prompt_batches: list[Tensor] = []
                targets: list[list[int]] = []
                for _p in range(num_prompts):
                    plen = int(torch.randint(min_prompt_len, max_prompt_len + 1, (), generator=generator).item())
                    observed_prompt_lengths.add(plen)
                    bits = torch.randint(0, 2, (plen,), generator=generator)
                    total_ones = int(bits.sum().item())
                    target_bits = [0] if total_ones == 0 else [int(b) for b in bin(total_ones)[2:]]
                    prompt = torch.cat((bits, torch.tensor([sep_id], dtype=torch.long)))
                    prompt_batches.append(prompt.unsqueeze(0).expand(group_size, -1).clone())
                    targets.append(target_bits)

                with torch.no_grad():
                    sampled_pad = torch.full((num_prompts, group_size, max_completion_tokens), pad_id, dtype=torch.long)
                    old_pad = torch.zeros((num_prompts, group_size, max_completion_tokens))
                    infer_pad = torch.zeros_like(old_pad)
                    ref_pad = torch.zeros_like(old_pad)
                    mask = torch.zeros_like(old_pad)
                    rewards = torch.zeros((num_prompts, group_size))
                    eos_hits = torch.zeros((num_prompts, group_size))
                    seqs_for_grad: list[Tensor] = []
                    prompt_lens: list[int] = []

                    for p_idx in range(num_prompts):
                        seq = prompt_batches[p_idx]
                        p_len = seq.shape[1]
                        prompt_lens.append(p_len)
                        alive = torch.ones(group_size, dtype=torch.bool)
                        for t in range(max_completion_tokens):
                            if not alive.any():
                                break
                            train_logits = model(seq)["logits"][:, -1, :n_actions].float()
                            noise = mismatch_noise * torch.randn(train_logits.shape, generator=generator)
                            infer_all = (train_logits + noise).log_softmax(-1)
                            tok = torch.multinomial(infer_all.exp(), 1, generator=generator)
                            tok_flat = tok.squeeze(-1)
                            old_step = train_logits.log_softmax(-1).gather(-1, tok).squeeze(-1)
                            infer_step = infer_all.gather(-1, tok).squeeze(-1)

                            sampled_pad[p_idx, alive, t] = tok_flat[alive]
                            old_pad[p_idx, alive, t] = old_step[alive]
                            infer_pad[p_idx, alive, t] = infer_step[alive]
                            mask[p_idx, alive, t] = 1.0

                            seq = torch.cat((seq, torch.where(alive, tok_flat, pad_id).unsqueeze(-1)), dim=-1)
                            hit_eos = alive & tok_flat.eq(eos_id)
                            eos_hits[p_idx, hit_eos] = 1.0
                            alive = alive & ~tok_flat.eq(eos_id)

                        seqs_for_grad.append(seq)
                        gen_len = seq.shape[1] - p_len
                        ref_logits = (
                            reference(seq[:, :-1])["logits"][:, p_len - 1 : p_len - 1 + gen_len, :n_actions]
                            .float()
                            .log_softmax(-1)
                        )
                        tok_slice = sampled_pad[p_idx, :, :gen_len].clamp(max=n_actions - 1)
                        ref_pad[p_idx, :, :gen_len] = (
                            ref_logits.gather(-1, tok_slice.unsqueeze(-1)).squeeze(-1) * mask[p_idx, :, :gen_len]
                        )

                        for g_idx in range(group_size):
                            length_g = int(mask[p_idx, g_idx].sum().item())
                            observed_lengths.add(length_g)
                            if eos_hits[p_idx, g_idx] > 0:
                                pred_bits = sampled_pad[p_idx, g_idx, : max(0, length_g - 1)].tolist()
                                if pred_bits == targets[p_idx]:
                                    rewards[p_idx, g_idx] = 1.0

                lengths = mask.sum(-1)
                objective_rewards = length_penalty_reward(rewards, lengths, penalty=length_penalty)
                correction = tis_mis_correction(old_pad, infer_pad, mask, mask) if use_tis else None

                cur_pad = torch.zeros_like(old_pad)
                entropies, kls = [], []
                for p_idx in range(num_prompts):
                    seq = seqs_for_grad[p_idx]
                    p_len = prompt_lens[p_idx]
                    gen_len = seq.shape[1] - p_len
                    cur_all = (
                        model(seq[:, :-1])["logits"][:, p_len - 1 : p_len - 1 + gen_len, :n_actions]
                        .float()
                        .log_softmax(-1)
                    )
                    tok_slice = sampled_pad[p_idx, :, :gen_len].clamp(max=n_actions - 1)
                    cur_pad[p_idx, :, :gen_len] = (
                        cur_all.gather(-1, tok_slice.unsqueeze(-1)).squeeze(-1) * mask[p_idx, :, :gen_len]
                    )
                    with torch.no_grad():
                        m_slice = mask[p_idx, :, :gen_len]
                        denom = m_slice.sum().clamp_min(1.0)
                        ent = -(cur_all.exp() * cur_all).sum(-1)
                        entropies.append((ent * m_slice).sum() / denom)
                        ref_all = (
                            reference(seq[:, :-1])["logits"][:, p_len - 1 : p_len - 1 + gen_len, :n_actions]
                            .float()
                            .log_softmax(-1)
                        )
                        kl_step = (cur_all.exp() * (cur_all - ref_all)).sum(-1)
                        kls.append((kl_step * m_slice).sum() / denom)

                kwargs = {} if kl_coef is None else {"kl_coef": kl_coef}
                if algorithm == "maxrl":
                    loss = maxrl_pass_at_k_loss(cur_pad, objective_rewards, mask if correction is None else correction)
                elif algorithm == "reinforce_zero":
                    loss = reinforce_zero_loss(cur_pad, infer_pad, ref_pad, objective_rewards, mask, **kwargs)
                else:
                    loss = losses[algorithm](
                        cur_pad, old_pad, ref_pad, objective_rewards, mask, correction=correction, **kwargs
                    )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if mask.bool().any():
                    optimizer.step()

                with torch.no_grad():
                    correct_counts = rewards.bool().sum(-1).tolist()
                    pass_at_1 = float(rewards.mean().item())
                    pass_at_k = (
                        sum(_unbiased_pass_at_k(group_size, int(c), eval_k) for c in correct_counts) / num_prompts
                    )
                    subsets = math.comb(group_size, eval_k)
                    pass_pow_k = sum(math.comb(c, eval_k) / subsets for c in correct_counts) / num_prompts
                    step_stats = (
                        float(rewards.mean().item()),
                        pass_at_1,
                        pass_at_k,
                        pass_pow_k,
                        float(lengths.mean().item()),
                        float(lengths.std(unbiased=False).item()),
                        float(eos_hits.mean().item()),
                        float(torch.stack(entropies).mean().item()),
                        float(torch.stack(kls).mean().item()),
                        float(loss.detach().item()),
                    )
                    for key, value in zip(metric_keys, step_stats):
                        curves[key].append(value)
                    diagnostics = _rollout_metrics(
                        rewards,
                        objective_rewards,
                        sampled_pad,
                        old_pad,
                        infer_pad,
                        mask,
                        mask if correction is None else correction,
                        eos_hits.eq(0),
                        eval_k,
                    )
                    for key, value in diagnostics.items():
                        curves.setdefault(key, []).append(value)

            return {
                "algorithm": algorithm,
                "task": "variable_length_binary_count",
                "seed": seed,
                "steps": steps,
                "group_size": group_size,
                "num_prompts": num_prompts,
                "min_prompt_len": min_prompt_len,
                "max_prompt_len": max_prompt_len,
                "max_completion_tokens": max_completion_tokens,
                "k_eval": eval_k,
                "use_tis": use_tis,
                "mismatch_noise": mismatch_noise,
                "length_penalty": length_penalty,
                "curves": curves,
                "final_metrics": {k: v[-1] for k, v in curves.items()},
                "router_replay_applicable": False,
                "variable_lengths_observed": len(observed_lengths) > 1,
                "observed_completion_lengths": sorted(observed_lengths),
                "observed_prompt_lengths": sorted(observed_prompt_lengths),
                "config_fingerprint": config.fingerprint,
                "note": "Variable-length CPU RLVR evaluation with EOS stopping and unbiased pass@k.",
            }
    finally:
        torch.set_num_threads(threads)
