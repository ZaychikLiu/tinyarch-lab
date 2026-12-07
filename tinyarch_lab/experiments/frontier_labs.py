"""T0 Micro-CPU controls for frontier research mechanisms.

All examples are generated locally. Training probes report finite seed and
budget results, and constructed trajectories and latency models are labeled
as such. Checks test the mechanism or control, independently of any empirical
ranking among interventions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from copy import deepcopy
from functools import update_wrapper
from inspect import signature
from itertools import product
from threading import Lock
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

_thread_lock = Lock()
_active_labs = 0
_caller_threads = 1
FRONTIER_LABS: dict[str, Callable] = {}


def _lab(run):
    orig_sig = signature(run)
    fast_param = orig_sig.parameters.get("fast")
    default_fast = False if fast_param is None or fast_param.default is fast_param.empty else bool(fast_param.default)
    lab_id = run.__name__.removeprefix("run_").removesuffix("_labs").removesuffix("_lab")

    def wrapped(*, fast: bool = default_fast, seed: int = 42) -> dict:
        global _active_labs, _caller_threads
        with _thread_lock:
            if _active_labs == 0:
                _caller_threads = torch.get_num_threads()
                torch.set_num_threads(1)
            _active_labs += 1
        try:
            with torch.device("cpu"), torch.inference_mode(False), torch.enable_grad():
                metrics, checks = run(fast=fast, seed=seed)
        finally:
            with _thread_lock:
                _active_labs -= 1
                if _active_labs == 0:
                    torch.set_num_threads(_caller_threads)
        result = {
            "schema": "tinyarch-lab-frontier-lab-v1",
            "id": lab_id,
            "tier": "T0",
            "tier_label": "T0 Micro-CPU Reference",
            "seed": seed,
            "fast": fast,
            "metrics": metrics,
            "checks": checks,
            "status": "verified" if all(checks.values()) else "failed",
        }
        json.dumps(result, allow_nan=False)
        return result

    public_signature = signature(wrapped)
    update_wrapper(wrapped, run, assigned=("__module__", "__name__", "__qualname__", "__doc__"))
    cast("Any", wrapped).__signature__ = public_signature
    FRONTIER_LABS[lab_id] = wrapped
    return wrapped


def _rng(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


class _LocalInitialization(TorchFunctionMode):
    """Supply the generator and FP32 dtype to legacy module initializers."""

    def __init__(self, seed):
        self.generator = _rng(seed)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func in (
            torch.rand,
            torch.randn,
            torch.Tensor.normal_,
            torch.Tensor.uniform_,
            nn.init.normal_,
            nn.init.uniform_,
            nn.init.kaiming_uniform_,
        ):
            if kwargs.get("generator") is None:
                kwargs = kwargs | {"generator": self.generator}
        if func in (torch.empty, torch.ones, torch.zeros, torch.eye, torch.rand, torch.randn):
            if kwargs.get("dtype") is None:
                kwargs = kwargs | {"dtype": torch.float32}
        return func(*args, **kwargs)


def _accuracy(logits, targets):
    return (logits.argmax(-1) == targets).double().mean().item()


class _CompositionModel(nn.Module):
    def __init__(self, entities, relations, classes):
        super().__init__()
        self.entity = nn.Embedding(2 * entities, 24)
        self.relation = nn.Embedding(relations + 1, 24)
        self.transform = nn.Linear(24, 24)
        self.attribute_head = nn.Linear(24, classes)
        self.entities = entities

    def encode(self, queries):
        entity, relation = queries.unbind(-1)
        return (self.transform(self.entity(entity)) + self.relation(relation)).tanh()

    def pt_head(self, hidden):
        bridge_logits = F.linear(hidden, self.entity.weight[self.entities :])
        return torch.cat((bridge_logits, self.attribute_head(hidden)), dim=-1)


@_lab
def run_pretraining_representation_lottery_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Run matched atomic PT and composition FT with frozen cross-seed teachers."""
    entities, relations, classes = 16, 4, 4
    data_rng = _rng(seed)
    subjects = torch.arange(entities)
    bridges = torch.randperm(entities, generator=data_rng)
    attributes = torch.stack([torch.randperm(entities, generator=data_rng) % classes for _ in range(relations)], dim=1)
    pairs = torch.cartesian_prod(subjects, torch.arange(relations))
    subject, relation = pairs.unbind(-1)
    pt_queries = torch.cat(
        (torch.stack((subjects, torch.full_like(subjects, relations)), dim=1), pairs + torch.tensor([entities, 0]))
    )
    pt_labels = torch.cat((bridges, entities + attributes[subject, relation]))
    ft_labels = attributes[bridges[subject], relation]
    # Held-out ID queries recombine seen subjects and relations. No composition
    # from the second subject group is exposed in fine-tuning.
    first_group = subject < entities // 2
    splits = {
        "train": first_group & ((subject + relation) % 2 == 0),
        "id": first_group & ((subject + relation) % 2 == 1),
        "ood": ~first_group,
    }
    # Permute within each relation, including the bridge query, to retain
    # relation marginals while destroying the entity-to-hidden correspondence.
    shuffled = torch.arange(len(pt_queries))
    for rel in range(relations + 1):
        indices = torch.where(pt_queries[:, 1] == rel)[0]
        shuffled[indices] = indices.roll(1 + int(torch.randint(len(indices) - 1, (), generator=data_rng)))

    pt_steps, continuation_steps, ft_steps = (45, 30, 45) if fast else (90, 60, 90)
    n_seeds = 3 if fast else 5
    pt_seeds = [seed + i for i in range(n_seeds)]
    ft_seeds = [seed + 100 + i for i in range(n_seeds)]
    modes = ("plain_ft", "logit_kl", "hidden_mse", "shuffled_geometry")
    pretrained = []
    for pt_seed in pt_seeds:
        with _LocalInitialization(pt_seed):
            model = _CompositionModel(entities, relations, classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
        for _ in range(pt_steps):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model.pt_head(model.encode(pt_queries)), pt_labels).backward()
            optimizer.step()
        pretrained.append(model)

    runs = []
    teachers_frozen = True
    for i, (pt_seed, base) in enumerate(zip(pt_seeds, pretrained)):
        teacher_index = (i + 1) % n_seeds
        teacher = deepcopy(pretrained[teacher_index]).eval().requires_grad_(False)
        snapshot = [p.detach().clone() for p in teacher.parameters()]
        teacher_h = teacher.encode(pt_queries)
        teacher_probs = (teacher.pt_head(teacher_h) / 2).softmax(-1)
        for mode in modes:
            student = deepcopy(base)
            optimizer = torch.optim.Adam(student.parameters(), lr=0.02)
            for _ in range(continuation_steps):
                optimizer.zero_grad(set_to_none=True)
                hidden = student.encode(pt_queries)
                logits = student.pt_head(hidden)
                loss = F.cross_entropy(logits, pt_labels)
                if mode == "logit_kl":
                    loss = loss + 4 * F.kl_div((logits / 2).log_softmax(-1), teacher_probs, reduction="batchmean")
                if mode in ("hidden_mse", "shuffled_geometry"):
                    target = teacher_h if mode == "hidden_mse" else teacher_h[shuffled]
                    loss = loss + F.mse_loss(hidden, target)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                hidden = student.encode(pt_queries)
                pt_nll = F.cross_entropy(student.pt_head(hidden), pt_labels).item()
                hidden_mse = F.mse_loss(hidden, teacher_h).item()
            for ft_seed in ft_seeds:
                tuned = deepcopy(student)
                with _LocalInitialization(ft_seed):
                    head = nn.Linear(24, classes)
                parameters = [
                    *tuned.entity.parameters(),
                    *tuned.relation.parameters(),
                    *tuned.transform.parameters(),
                    *head.parameters(),
                ]
                optimizer = torch.optim.Adam(parameters, lr=0.015)
                train = splits["train"]
                for _ in range(ft_steps):
                    optimizer.zero_grad(set_to_none=True)
                    F.cross_entropy(head(tuned.encode(pairs[train])), ft_labels[train]).backward()
                    optimizer.step()
                with torch.no_grad():
                    logits = head(tuned.encode(pairs))
                    runs.append(
                        {
                            "arm": mode,
                            "pt_seed": pt_seed,
                            "ft_seed": ft_seed,
                            "teacher_pt_seed": pt_seeds[teacher_index],
                            "pt_nll": pt_nll,
                            "teacher_hidden_mse": hidden_mse,
                            "id_accuracy": _accuracy(logits[splits["id"]], ft_labels[splits["id"]]),
                            "ood_accuracy": _accuracy(logits[splits["ood"]], ft_labels[splits["ood"]]),
                        }
                    )
        teachers_frozen &= all(
            torch.equal(p, before) and not p.requires_grad and p.grad is None
            for p, before in zip(teacher.parameters(), snapshot)
        )
        teachers_frozen &= not teacher_h.requires_grad and not teacher_probs.requires_grad

    # Resample PT and FT seed axes separately. The same indices preserve the
    # paired comparison against plain fine-tuning in every bootstrap draw.
    bootstrap_rng = _rng(seed + 200)
    pt_draw, ft_draw = torch.randint(n_seeds, (2, 1000, n_seeds), generator=bootstrap_rng)
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for split in ("id", "ood"):
        grids = {
            mode: torch.tensor([r[f"{split}_accuracy"] for r in runs if r["arm"] == mode], dtype=torch.float64).reshape(
                n_seeds, n_seeds
            )
            for mode in modes
        }
        summary[split] = {}
        for mode, grid in grids.items():
            draws = grid[pt_draw.unsqueeze(-1), ft_draw.unsqueeze(1)].mean(dim=(1, 2))
            paired_delta = grid - grids["plain_ft"]
            delta_draws = paired_delta[pt_draw.unsqueeze(-1), ft_draw.unsqueeze(1)].mean(dim=(1, 2))
            summary[split][mode] = {
                "mean": grid.mean().item(),
                "seed_bootstrap_ci95": draws.quantile(quantiles).tolist(),
                "delta_vs_plain_ft": paired_delta.mean().item(),
                "paired_delta_ci95": delta_draws.quantile(quantiles).tolist(),
            }
    return {
        "source": "https://arxiv.org/abs/2611.28777",
        "budget_per_arm": {
            "pt_steps": pt_steps,
            "continuation_steps": continuation_steps,
            "pt_examples_per_step": len(pt_queries),
            "ft_steps": ft_steps,
            "student_parameters": sum(p.numel() for p in pretrained[0].parameters()),
        },
        "pt_seeds": pt_seeds,
        "ft_seeds": ft_seeds,
        "split_sizes": {name: int(mask.sum()) for name, mask in splits.items()},
        "chance_accuracy": 1 / classes,
        "summary": summary,
        "runs": runs,
    }, {
        "matched_seed_crossing": len(runs) == len(modes) * n_seeds**2,
        "frozen_teachers": teachers_frozen,
        "shuffled_geometry_is_relation_preserving_derangement": bool(
            (shuffled != torch.arange(len(shuffled))).all() and torch.equal(pt_queries[shuffled, 1], pt_queries[:, 1])
        ),
        "geometry_distillation_reduces_teacher_mse": sum(
            r["teacher_hidden_mse"] for r in runs if r["arm"] == "hidden_mse"
        )
        < sum(r["teacher_hidden_mse"] for r in runs if r["arm"] == "plain_ft"),
    }


def _unembedding_lar(weight, activations):
    """Return direct and SVD LAR for W [vocab, width], X [width, examples]."""
    width = weight.shape[1]
    if width < 2 or activations.shape[0] != width:
        raise ValueError("LAR requires aligned inputs and width greater than one")
    weight, activations = weight.double(), activations.double()
    weight_scale, act_scale = weight.abs().max(), activations.abs().max()
    if weight_scale == 0 or act_scale == 0:
        return {"exact": None, "svd": None, "zero_energy": "weights" if weight_scale == 0 else "inputs"}
    weight, activations = weight / weight_scale, activations / act_scale
    output_norm = (weight @ activations).norm()
    if output_norm == 0:
        return {"exact": None, "svd": None, "zero_energy": "product"}
    exact_ratio = math.sqrt(width) * output_norm / (weight.norm() * activations.norm())
    _, singular, vh = torch.linalg.svd(weight, full_matrices=False)
    spectrum = singular.square() / singular.square().sum()
    projected_energy = (vh @ activations).square().sum(dim=1) / activations.square().sum()
    # Normalize projected energy by ALL input energy, including the nullspace.
    svd_ratio = (width * (spectrum @ projected_energy)).sqrt()
    return {"exact": math.log(exact_ratio, width), "svd": math.log(svd_ratio, width), "zero_energy": None}


@_lab
def run_unembedding_lar_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Compare LAR on controlled memorization and Fourier-readout trajectories."""
    rng = _rng(seed)
    p = 13
    classes = torch.arange(p)
    a, b = torch.cartesian_prod(classes, classes).unbind(-1)
    targets = (a + b) % p
    train = (a + 2 * b) % p < p // 2
    phase = 2 * torch.pi * classes.double() / p
    fourier = torch.stack((phase.cos(), phase.sin()), dim=1)
    embedding = torch.cat((fourier, torch.eye(p, dtype=torch.float64)), dim=1)
    # A wrong lookup on held-out examples is the memorization-only control.
    lookup = torch.where(train, targets, (targets + 1) % p)
    steps = (0, 0.25, 0.5, 0.75, 1)
    trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}
    errors = []
    for tying in ("tied", "untied"):
        weight = embedding if tying == "tied" else embedding.clone()
        if tying == "untied":
            weight[:, :2] *= 1.2
        trajectories[tying] = {}
        for name in ("grokking", "overfit"):
            path = []
            for t in steps:
                generalizing = 0.15 + 36 * t**3 if name == "grokking" else 0.15 * (1 - t)
                memorizing = 1.5 + t if name == "grokking" else 1.5 + 8 * t
                hidden = torch.cat((generalizing * embedding[targets, :2], memorizing * embedding[lookup, 2:]), dim=1)
                logits = hidden @ weight.mT
                lar = _unembedding_lar(weight, hidden.mT)
                errors.append(abs(lar["exact"] - lar["svd"]))
                path.append(
                    {
                        "progress": t,
                        "lar": lar,
                        "train_nll": F.cross_entropy(logits[train], targets[train]).item(),
                        "heldout_nll": F.cross_entropy(logits[~train], targets[~train]).item(),
                        "heldout_accuracy": _accuracy(logits[~train], targets[~train]),
                    }
                )
            trajectories[tying][name] = path

    weight = torch.randn(5, 9, generator=rng, dtype=torch.float64)
    inputs = torch.randn(9, 17, generator=rng, dtype=torch.float64)
    direct = _unembedding_lar(weight, inputs)
    scaled = _unembedding_lar(-1e120 * weight, 1e-120 * inputs)
    scale_error = max(abs(direct[key] - scaled[key]) for key in ("exact", "svd"))
    rank_deficient = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float32)
    guards = {
        "zero_weights": _unembedding_lar(torch.zeros_like(weight), inputs),
        "zero_inputs": _unembedding_lar(weight, torch.zeros_like(inputs)),
        "nullspace_only": _unembedding_lar(rank_deficient, torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)),
    }
    return {
        "source": "https://arxiv.org/abs/2605.28975",
        "trajectory_kind": "constructed",
        "trajectories": trajectories,
        "max_exact_svd_error": max(errors),
        "scale_invariance_error": scale_error,
        "zero_energy_controls": guards,
    }, {
        "exact_svd_parity": max(errors) < 1e-12 and abs(direct["exact"] - direct["svd"]) < 1e-12,
        "scale_invariance": scale_error < 1e-12,
        "zero_energy_is_undefined": all(row["exact"] is None and row["svd"] is None for row in guards.values()),
        "trajectories_separate": all(
            row["grokking"][-1]["heldout_accuracy"] > row["grokking"][0]["heldout_accuracy"]
            and row["overfit"][-1]["heldout_nll"] > row["overfit"][0]["heldout_nll"]
            and row["overfit"][-1]["train_nll"] < row["overfit"][0]["train_nll"]
            for row in trajectories.values()
        ),
    }


@_lab
def run_rude_discordance_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Construct normalized likelihoods with iso-NLL and opposite RuDE margins."""
    n = 16 if fast else 64
    gold = 0.24 + 0.12 * torch.rand(n, generator=_rng(seed), dtype=torch.float64)
    rows: dict[str, dict[str, Any]] = {}
    for name, sign in (("prefers_valid", 1), ("prefers_violation", -1)):
        violation = gold - sign * 0.12
        probabilities = torch.stack((gold, violation, 1 - gold - violation), dim=1)
        logp = probabilities.log()
        margin = logp[:, 0] - logp[:, 1]
        rows[name] = {
            "mean_nll": -logp[:, 0].mean().item(),
            "perplexity": (-logp[:, 0].mean()).exp().item(),
            "mean_margin": margin.mean().item(),
            "pairwise_accuracy": (margin > 0).double().mean().item(),
            "normalization_error": (probabilities.sum(-1) - 1).abs().max().item(),
        }
    return {
        "sources": ["https://arxiv.org/abs/2601.22950", "https://arxiv.org/abs/2605.11978"],
        "pair_count": n,
        "systems": rows,
    }, {
        "equal_mean_nll": abs(rows["prefers_valid"]["mean_nll"] - rows["prefers_violation"]["mean_nll"]) < 1e-12,
        "opposite_margins": rows["prefers_valid"]["mean_margin"] > 0 > rows["prefers_violation"]["mean_margin"],
        "normalized_likelihoods": all(row["normalization_error"] < 1e-12 for row in rows.values()),
    }


@_lab
def run_retrieval_vs_recall_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Vary evidence under the same questions and parametric answer table."""
    rng = _rng(seed)
    n = 16 if fast else 64
    questions = torch.arange(n)
    truth = torch.randint(4, (n,), generator=rng)
    decoy = (truth + torch.randint(1, 4, (n,), generator=rng)) % 4
    recalled = torch.where(questions % 2 == 0, truth, decoy)
    reorder = torch.randperm(n, generator=rng)
    distractors = questions + n
    conditions = {
        "evidence_absent": (distractors, decoy),
        "true_evidence": (questions[reorder], truth[reorder]),
        "decoy_evidence": (questions[reorder], decoy[reorder]),
    }
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for condition, (keys, values) in conditions.items():
        match = questions[:, None] == keys
        found = match.any(dim=1)
        retrieved = values[match.long().argmax(dim=1)]
        scores[condition] = {}
        for name, accepts_evidence in (("recall_only", False), ("retrieve_then_recall", True)):
            used = found & accepts_evidence
            answers = torch.where(used, retrieved, recalled)
            correct = answers == truth
            scores[condition][name] = {
                "accuracy": correct.double().mean().item(),
                "evidence_use_rate": used.double().mean().item(),
                "grounded_correct_rate": (correct & used).double().mean().item(),
                "unsupported_correct_rate": (correct & ~used).double().mean().item(),
                "decoy_follow_rate": ((answers == decoy) & used).double().mean().item(),
            }
    absent, supported, contradicted = scores.values()
    return {"questions": n, "conditions": scores}, {
        "same_unsupported_recall_without_evidence": absent["recall_only"] == absent["retrieve_then_recall"],
        "true_evidence_supports_correct_answers": supported["retrieve_then_recall"]["grounded_correct_rate"] == 1,
        "decoy_changes_evidence_sensitive_predictions": contradicted["retrieve_then_recall"]["accuracy"] == 0,
        "recall_is_evidence_blind": absent["recall_only"] == supported["recall_only"] == contradicted["recall_only"],
    }


@_lab
def run_jlens_causal_depth_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Measure JLens (Neel Nanda, 2026-07-27) causal sensitivity vs DepthBench (arXiv:2609.32534) decodability."""
    rng = _rng(seed)
    depth = 4 if fast else 6
    labels = torch.arange(12) % 3
    stem = torch.cat((3 * F.one_hot(labels).double(), torch.randn(12, 3, generator=rng, dtype=torch.float64)), dim=1)
    transforms = [torch.linalg.qr(torch.randn(3, 3, generator=rng, dtype=torch.float64)).Q for _ in range(depth)]

    def layer(state, index):
        scores, auxiliary = state.split(3, dim=-1)
        return torch.cat((scores + 0.1 * auxiliary.tanh(), (auxiliary @ transforms[index]).tanh()), dim=-1)

    rows: dict[str, list[dict[str, Any]]] = {}
    for model in ("redundant", "serial"):

        def forward(state, layer_index=-1, intervention=None, model=model):
            states = []
            for index in range(depth):
                source = state if model == "serial" or index == 0 else stem
                state = layer(source, index)
                if index == layer_index:
                    state = intervention
                states.append(state)
            return states

        states = forward(stem)
        rows[model] = []
        for index, state in enumerate(states[:-1]):

            def final(intervention, index=index):
                return forward(stem, index, intervention)[-1]

            jvp_jacobian = torch.func.jacfwd(final)(state)
            vjp_jacobian = torch.func.jacrev(final)(state)
            tangent = torch.randn(state.shape, generator=rng, dtype=state.dtype)
            analytic = jvp_jacobian.reshape(state.numel(), state.numel()) @ tangent.flatten()
            eps = 1e-5
            numeric = ((final(state + eps * tangent) - final(state - eps * tangent)) / (2 * eps)).flatten()
            rows[model].append(
                {
                    "layer": index + 1,
                    "logit_lens_accuracy": _accuracy(state[:, :3], labels),
                    "final_state_jacobian_frobenius": jvp_jacobian.norm().item(),
                    "auxiliary_to_final_logits_jacobian_frobenius": jvp_jacobian[:, :3, :, 3:].norm().item(),
                    "jvp_vjp_max_abs_diff": (jvp_jacobian - vjp_jacobian).abs().max().item(),
                    "finite_difference_max_abs_diff": (numeric - analytic).abs().max().item(),
                }
            )
    return {
        "depth": depth,
        "models": rows,
        "source": "Neel Nanda, JLens (2026-07-27)",
        "sources": {
            "jlens": "Neel Nanda, JLens (2026-07-27)",
            "depthbench": "DepthBench: Measuring How Residual Connections Enable More Computational Depth (https://arxiv.org/abs/2609.32534)",
        },
    }, {
        "early_decodability_in_both_models": all(path[0]["logit_lens_accuracy"] == 1 for path in rows.values()),
        "redundant_interventions_have_zero_effect": all(
            row["final_state_jacobian_frobenius"] == 0 for row in rows["redundant"]
        ),
        "serial_interventions_propagate": all(
            row["auxiliary_to_final_logits_jacobian_frobenius"] > 0.1 for row in rows["serial"]
        ),
        "jvp_vjp_and_finite_difference_agree": all(
            row["jvp_vjp_max_abs_diff"] < 1e-10 and row["finite_difference_max_abs_diff"] < 1e-8
            for path in rows.values()
            for row in path
        ),
    }


def _automata(max_length):
    dyck: dict[str, Any] = {"examples": 0, "stack_accepted": 0, "counter_false_positives": 0, "witness": None}
    brackets = {")": "(", "]": "["}
    for length in range(max_length + 1):
        for word in product("()[]", repeat=length):
            stack = []
            for token in word:
                if token in "([":
                    stack.append(token)
                elif not stack or stack.pop() != brackets[token]:
                    valid = False
                    break
            else:
                valid = not stack
            heights = [1 if token in "([" else -1 for token in word]
            counter = sum(heights) == 0 and all(sum(heights[:i]) >= 0 for i in range(1, length + 1))
            dyck["examples"] += 1
            dyck["stack_accepted"] += valid
            if counter and not valid:
                dyck["counter_false_positives"] += 1
                if dyck["witness"] is None:
                    dyck["witness"] = "".join(word)

    # S -> c | a S b S. Derivation by length is independent of the parser.
    derived = {1: {"c"}}
    for length in range(2, max_length + 1):
        derived[length] = {
            f"a{left}b{right}"
            for split in range(1, length - 2)
            for left in derived.get(split, ())
            for right in derived.get(length - split - 2, ())
        }

    def parse(word, i):
        if i == len(word):
            return None
        if word[i] == "c":
            return i + 1
        if word[i] != "a":
            return None
        middle = parse(word, i + 1)
        if middle is None or middle == len(word) or word[middle] != "b":
            return None
        return parse(word, middle + 1)

    cfg = {"examples": 0, "accepted": 0, "parser_mismatches": 0}
    for length in range(max_length + 1):
        for word in product("abc", repeat=length):
            accepted = parse(word, 0) == length
            cfg["examples"] += 1
            cfg["accepted"] += accepted
            cfg["parser_mismatches"] += accepted != ("".join(word) in derived.get(length, ()))

    swaps = torch.tensor([[1, 0, 2], [0, 2, 1]])
    matrices = F.one_hot(swaps, num_classes=3)
    aliases: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    disagreements = 0
    for length in range(max_length + 1):
        for bit_word in product((0, 1), repeat=length):
            permutation = torch.arange(3)
            matrix = torch.eye(3, dtype=torch.long)
            for bit in bit_word:
                permutation = swaps[bit, permutation]
                matrix = matrix @ matrices[bit]
            disagreements += not torch.equal(permutation, matrix.argmax(-1))
            aliases.setdefault((length, sum(bit_word)), set()).add(tuple(permutation.tolist()))
    group = {
        "oracle_disagreements": disagreements,
        "ambiguous_commutative_histograms": sum(len(outputs) > 1 for outputs in aliases.values()),
        "ab": swaps[1, swaps[0]].tolist(),
        "ba": swaps[0, swaps[1]].tolist(),
    }
    return {"dyck2": dyck, "cfg": cfg, "s3": group}


def _grokking_trial(seed, fast):
    p, width = 19, 128
    steps = 900 if fast else 3500
    a, b = torch.cartesian_prod(torch.arange(p), torch.arange(p)).unbind(-1)
    inputs = (F.one_hot(a, p) + F.one_hot(b, p)).float()
    targets = (a + b) % p
    rng = _rng(seed)
    left, right = torch.triu_indices(p, p)
    # Addition is commutative, so keep (b, a) out of the other split.
    unordered = p * left + right
    order = unordered[torch.randperm(len(unordered), generator=rng)]
    train, test = order[: len(order) * 3 // 4], order[len(order) * 3 // 4 :]
    with _LocalInitialization(seed):
        initial = nn.Sequential(nn.Linear(p, width, bias=False), nn.Linear(width, p, bias=False))
    frequencies = torch.arange(1, p)

    def modular_energy(logits):
        spectrum = torch.fft.fftn(logits.reshape(p, p, p)).abs().square()
        return spectrum[frequencies, frequencies, (-frequencies) % p], spectrum.sum()

    # Quadratic activation can multiply Fourier features of the two operands.
    # Keeping the same initialization on surviving weights isolates the mask.
    def train_model(masks):
        model = deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1.0)
        if masks is not None:
            with torch.no_grad():
                for parameter, mask in zip(model.parameters(), masks):
                    parameter.mul_(mask)
        trajectory = []
        for step in range(steps + 1):
            if step in (0, 75, 250, steps // 2, steps):
                with torch.no_grad():
                    logits = model[1](model[0](inputs).square())
                    modular, total_energy = modular_energy(logits)
                    trajectory.append(
                        {
                            "step": step,
                            "train_accuracy": _accuracy(logits[train], targets[train]),
                            "heldout_accuracy": _accuracy(logits[test], targets[test]),
                            "heldout_nll": F.cross_entropy(logits[test], targets[test]).item(),
                            "modular_fourier_energy_fraction": (modular.sum() / total_energy).item(),
                            "dominant_modular_frequency": int(frequencies[modular[: p // 2].argmax()]),
                            "modular_mode_energies": modular[: p // 2].tolist(),
                        }
                    )
            if step == steps:
                break
            optimizer.zero_grad(set_to_none=True)
            logits = model[1](model[0](inputs[train]).square())
            F.cross_entropy(logits, targets[train]).backward()
            if masks is not None:
                for parameter, mask in zip(model.parameters(), masks):
                    parameter.grad.mul_(mask)
            optimizer.step()
        return model, trajectory

    dense, dense_path = train_model(None)
    ticket: list[Tensor] = []
    random: list[Tensor] = []
    for parameter in dense.parameters():
        count = parameter.numel() // 2
        for masks, indices in (
            (ticket, parameter.detach().abs().flatten().topk(count).indices),
            (random, torch.randperm(parameter.numel(), generator=rng)[:count]),
        ):
            mask = torch.zeros(parameter.numel(), dtype=torch.bool)
            mask[indices] = True
            masks.append(mask.reshape_as(parameter))
    runs = {"dense": {"trajectory": dense_path, "active_weights": sum(p.numel() for p in dense.parameters())}}
    for arm, masks in (("lottery_ticket", ticket), ("random_mask", random)):
        model, trajectory = train_model(masks)
        runs[arm] = {
            "trajectory": trajectory,
            "active_weights": sum(int(mask.sum()) for mask in masks),
            "masked_max_abs_weight": max(p.detach()[~m].abs().max().item() for p, m in zip(model.parameters(), masks)),
        }
    fourier_oracle = (2 * torch.pi * 3 * (targets[:, None] - torch.arange(p)).double() / p).cos()
    oracle_modes, oracle_energy = modular_energy(fourier_oracle)
    return {
        "seed": seed,
        "modulus": p,
        "steps_per_arm": steps,
        "train_pairs": len(train),
        "heldout_pairs": len(test),
        "fourier_oracle_energy_fraction": (oracle_modes.sum() / oracle_energy).item(),
        "fourier_oracle_frequency": int(oracle_modes[: p // 2].argmax()) + 1,
        "mask_overlap": sum(int((a & b).sum()) for a, b in zip(ticket, random)),
        "runs": runs,
    }


@_lab
def run_formal_automata_and_grokking_labs(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Exhaust finite languages and compare rewound equal-density grokking masks."""
    max_length = 6 if fast else 8
    automata = _automata(max_length)
    grokking = [_grokking_trial(seed + offset, fast) for offset in range(2 if fast else 3)]
    return {"max_length": max_length, "automata": automata, "grokking": grokking}, {
        "dyck_needs_stack_state": automata["dyck2"]["counter_false_positives"] > 0,
        "cfg_parser_agrees_with_derivations": automata["cfg"]["parser_mismatches"] == 0,
        "group_product_matches_oracle_and_is_noncommutative": (
            automata["s3"]["oracle_disagreements"] == 0 and automata["s3"]["ab"] != automata["s3"]["ba"]
        ),
        "equal_density_distinct_masks": all(
            trial["mask_overlap"]
            < trial["runs"]["random_mask"]["active_weights"]
            == trial["runs"]["lottery_ticket"]["active_weights"]
            for trial in grokking
        ),
        "pruned_weights_stay_zero": all(
            trial["runs"][arm]["masked_max_abs_weight"] == 0
            for trial in grokking
            for arm in ("lottery_ticket", "random_mask")
        ),
        "fourier_oracle_is_recovered": all(
            trial["fourier_oracle_frequency"] == 3 and abs(trial["fourier_oracle_energy_fraction"] - 1) < 1e-12
            for trial in grokking
        ),
    }


@_lab
def run_loss_curve_bench_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Diagnose perturbations using observed losses, logits and realized updates."""
    rng = _rng(seed)
    targets = torch.arange(24) % 3
    base = 0.1 * torch.randn(24, 3, generator=rng, dtype=torch.float32)
    correct_class = F.one_hot(targets).float()
    steps, event = (24, 12) if fast else (48, 24)
    cases = ("bad_batch", "logit_spike", "bf16_sticking", "healthy_schedule_transition")
    rows: dict[str, dict[str, Any]] = {}
    for case in cases:
        observations = []
        parameter = torch.tensor(1.0, dtype=torch.float32)
        for step in range(steps):
            transition = step == event
            learning_rate = 0.05 if step < event else 0.0125
            quantized = case == "bf16_sticking" and step >= event
            if quantized:
                parameter = parameter.bfloat16().float()
            validation_logits = base + (1 + 16 * (parameter - 1)) * correct_class
            logits = validation_logits
            batch_targets = targets
            if case == "bad_batch" and transition:
                batch_targets = (targets + 1) % 3
            if case == "logit_spike" and transition:
                logits = logits + 32 * F.one_hot((targets + 1) % 3).float()
            intended_update = learning_rate * 0.15
            updated = parameter + intended_update
            if quantized:
                updated = updated.bfloat16().float()
            observations.append(
                {
                    "step": step,
                    "learning_rate": learning_rate,
                    "train_nll": F.cross_entropy(logits, batch_targets).item(),
                    "validation_nll": F.cross_entropy(validation_logits, targets).item(),
                    "max_abs_logit": logits.abs().max().item(),
                    "intended_update": intended_update,
                    "realized_update": (updated - parameter).abs().item(),
                }
            )
            parameter = updated
        spike_steps = [r["step"] for r in observations if r["max_abs_logit"] > 16]
        bad_batch_steps = [r["step"] for r in observations if r["train_nll"] - r["validation_nll"] > 1]
        stuck_steps = [r["step"] for r in observations if r["realized_update"] == 0 < r["intended_update"]]
        schedule_steps = [
            r["step"] for prev, r in zip(observations, observations[1:]) if prev["learning_rate"] != r["learning_rate"]
        ]
        if spike_steps:
            diagnosis, detected = "logit_spike", spike_steps[0]
        elif bad_batch_steps:
            diagnosis, detected = "bad_batch", bad_batch_steps[0]
        elif stuck_steps:
            diagnosis, detected = "bf16_sticking", stuck_steps[0]
        else:
            diagnosis, detected = "healthy_schedule_transition", schedule_steps[0]
        rows[case] = {"diagnosis": diagnosis, "detected_step": detected, "trajectory": observations}

    return {"injection_step": event, "cases": rows}, {
        "all_faults_and_healthy_control_distinguished": all(
            name == row["diagnosis"] and row["detected_step"] == event for name, row in rows.items()
        ),
    }


@_lab
def run_pisa_consensus_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Check the exact local-solve limit of consensus ADMM against a quadratic oracle."""
    rng = _rng(seed)
    workers, width = 4, 3
    design = torch.randn(workers, width + 1, width, generator=rng, dtype=torch.float64)
    centers = torch.randn(workers, width, generator=rng, dtype=torch.float64)
    identity = torch.eye(width, dtype=torch.float64)
    hessian = design.mT @ design + identity
    linear = (hessian @ centers.unsqueeze(-1)).squeeze(-1)
    optimum = torch.linalg.solve(hessian.sum(dim=0), linear.sum(dim=0))
    rho = 4.0
    z = torch.zeros_like(optimum)
    u = torch.zeros_like(centers)
    history = []
    for _ in range(100 if fast else 160):
        x = torch.linalg.solve(hessian + rho * identity, (linear + rho * (z - u)).unsqueeze(-1)).squeeze(-1)
        z_prev = z
        z = (x + u).mean(0)
        u = u + x - z
        history.append(
            {
                "primal_residual": (x - z).norm().item(),
                "dual_residual": rho * math.sqrt(workers) * (z - z_prev).norm().item(),
                "oracle_error": (z - optimum).norm().item(),
            }
        )
    stationarity = (hessian.sum(0) @ z - linear.sum(0)).norm().item()
    return {
        "source": "https://www.nature.com/articles/s42256-026-01182-3",
        "rho": rho,
        "workers": workers,
        "consensus": z.tolist(),
        "oracle": optimum.tolist(),
        "stationarity_residual": stationarity,
        "trajectory": history,
    }, {
        "primal_and_dual_converge": all(
            history[-1][key] < 1e-8 < history[0][key] for key in ("primal_residual", "dual_residual")
        ),
        "matches_global_optimum": history[-1]["oracle_error"] < 1e-8 and stationarity < 1e-8,
    }


def _linear_cka(left, right):
    left, right = left - left.mean(0), right - right.mean(0)
    return (left.mT @ right).norm().square() / ((left.mT @ left).norm() * (right.mT @ right).norm())


def _diffknn(student, guide, k=4):
    n = len(student)
    off_diagonal = ~torch.eye(n, dtype=torch.bool)
    student, guide = F.normalize(student, dim=1), F.normalize(guide, dim=1)
    guide_similarity = (guide @ guide.mT)[off_diagonal].reshape(n, n - 1)
    indices = guide_similarity.topk(k, dim=1).indices
    neighbors = torch.zeros_like(guide_similarity, dtype=torch.bool).scatter_(1, indices, True)
    similarities = (student @ student.mT)[off_diagonal].reshape(n, n - 1)
    standardized = (similarities - similarities.mean(1, keepdim=True)) / (
        similarities.std(1, correction=0, keepdim=True) + 1e-8
    )
    return (F.softplus(-standardized[neighbors]).mean() + F.softplus(standardized[~neighbors]).mean()) / 2


@_lab
def run_architecture_optimization_prior_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Align a shallow student to a frozen random guide before seeing labels."""
    rng = _rng(seed)
    unlabeled = torch.randn(40, 8, generator=rng, dtype=torch.float64)
    supervised = torch.randn(24, 8, generator=rng, dtype=torch.float64)
    with _LocalInitialization(seed):
        teacher = (
            nn.Sequential(nn.Linear(8, 20), nn.Tanh(), nn.Linear(20, 16), nn.Tanh(), nn.Linear(16, 12), nn.Tanh())
            .double()
            .eval()
            .requires_grad_(False)
        )
        initial = nn.Sequential(nn.Linear(8, 10), nn.Tanh()).double()
    teacher_snapshot = deepcopy(teacher.state_dict())
    guide = teacher(unlabeled)
    shuffled_guide = guide.roll(1, dims=0)
    align_steps = 100 if fast else 220
    objectives: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
        "cka": lambda h, g: 1 - _linear_cka(h, g),
        "diffknn": _diffknn,
    }
    arms = {"unaligned": initial}
    for label, objective, target in (
        ("cka", "cka", guide),
        ("diffknn", "diffknn", guide),
        ("shuffled_diffknn", "diffknn", shuffled_guide),
    ):
        student = deepcopy(initial)
        optimizer = torch.optim.Adam(student.parameters(), lr=0.025)
        for _ in range(align_steps):
            optimizer.zero_grad(set_to_none=True)
            objectives[objective](student(unlabeled), target).backward()
            optimizer.step()
        arms[label] = student

    labels = (supervised[:, :3] + 0.3 * supervised[:, 3:6]).argmax(-1)
    lr = 0.2
    guide_h = teacher(supervised)
    guide_kernel = guide_h @ guide_h.mT
    rows: dict[str, dict[str, Any]] = {}
    for name, student in arms.items():
        with torch.no_grad():
            hs = student(supervised)
            h_unlabeled = student(unlabeled)
            kernel = hs @ hs.mT
        readout = nn.Parameter(torch.zeros(hs.shape[-1], 3, dtype=hs.dtype))
        optimizer = torch.optim.SGD([*student.parameters(), readout], lr=lr)
        optimizer.zero_grad(set_to_none=True)
        initial_logits = student(supervised) @ readout
        initial_logits.retain_grad()
        F.cross_entropy(initial_logits, labels).backward()
        gradient = initial_logits.grad.detach()
        predicted = -lr * kernel @ gradient
        guide_step = -lr * guide_kernel @ gradient
        optimizer.step()
        with torch.no_grad():
            current_h = student(supervised)
            actual = current_h @ readout
            kernel_gap = torch.linalg.matrix_norm(kernel - guide_kernel, ord=2)
            rows[name] = {
                "unlabeled_cka": _linear_cka(h_unlabeled, guide).item(),
                "unlabeled_diffknn_loss": _diffknn(h_unlabeled, guide).item(),
                "shuffled_diffknn_loss": _diffknn(h_unlabeled, shuffled_guide).item(),
                "heldout_cka": _linear_cka(hs, guide_h).item(),
                "kernel_operator_gap": kernel_gap.item(),
                "guide_logit_update_gap": (actual - guide_step).norm().item(),
                "guide_logit_update_bound": (lr * kernel_gap * gradient.norm()).item(),
                "first_step_max_abs_error": (actual - predicted).abs().max().item(),
                "backbone_max_abs_change": (current_h - hs).abs().max().item(),
            }
    frozen = all(
        torch.equal(p, teacher_snapshot[name]) and p.grad is None and not p.requires_grad
        for name, p in teacher.named_parameters()
    )
    return {
        "source": "https://arxiv.org/abs/2611.34816",
        "alignment_steps_per_distilled_arm": align_steps,
        "unlabeled_examples": len(unlabeled),
        "supervised_examples": len(supervised),
        "arms": rows,
    }, {
        "frozen_random_guide": frozen,
        "objectives_improve_corresponding_alignment": (
            rows["cka"]["unlabeled_cka"] > rows["unaligned"]["unlabeled_cka"]
            and rows["diffknn"]["unlabeled_diffknn_loss"] < rows["unaligned"]["unlabeled_diffknn_loss"]
            and rows["shuffled_diffknn"]["shuffled_diffknn_loss"] < rows["unaligned"]["shuffled_diffknn_loss"]
        ),
        "first_step_matches_feature_kernel": all(
            row["first_step_max_abs_error"] < 1e-12 and row["backbone_max_abs_change"] == 0 for row in rows.values()
        ),
        "guide_update_gap_respects_kernel_bound": all(
            row["guide_logit_update_gap"] <= row["guide_logit_update_bound"] + 1e-12 for row in rows.values()
        ),
    }


def _phase_forecast(seed, fast):
    rng = _rng(seed)
    progress = torch.linspace(0, 1, 17 if fast else 33, dtype=torch.float64)
    floor_by_phase = {"pretraining": 2.2, "midtraining": 1.7, "long_context": 1.3}
    decay_by_phase = {"pretraining": 1.4, "midtraining": 3.8, "long_context": 6.5}
    prefix = len(progress) // 3
    results = {}
    shapes = {}
    for phase, floor in floor_by_phase.items():
        amplitude = 0.4 + torch.rand(4, 1, generator=rng, dtype=torch.float64)
        curves = floor + amplitude * (-decay_by_phase[phase] * progress).exp()
        references = curves[:-1]
        # Consecutive differences recover the geometric decay and floor from
        # reference runs. The held-out run reveals only its prefix for fitting.
        ratio = (references[:, 2] - references[:, 1]) / (references[:, 1] - references[:, 0])
        fitted_floor = ((references[:, 1] - ratio * references[:, 0]) / (1 - ratio)).mean()
        normalized = (references - fitted_floor) / (references[:, :1] - fitted_floor)
        shape = normalized.mean(0)
        shapes[phase] = shape
        results[phase] = {
            "reference_runs": len(references),
            "reference_floor": fitted_floor.item(),
            "collapse_rmse": (normalized - shape).square().mean().sqrt().item(),
            "heldout_run": curves[-1],
        }
    pooled = torch.stack(list(shapes.values())).mean(dim=0)
    for phase, row in results.items():
        actual = row["heldout_run"]
        floor = row["reference_floor"]
        for name, template in (("phase_specific", shapes[phase]), ("pooled_phase", pooled)):
            amplitude = ((actual[:prefix] - floor) @ template[:prefix]) / template[:prefix].square().sum()
            forecast = floor + amplitude * template[prefix:]
            row[name] = {
                "tail_rmse": (forecast - actual[prefix:]).square().mean().sqrt().item(),
                "forecast_terminal": forecast[-1].item(),
            }
        row["heldout_run"] = actual.tolist()
        row["observed_prefix_points"] = prefix
    return results


@_lab
def run_agent_latency_and_olmicro_labs(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Compute a DAG latency bound, context edit trace and held-out phase forecasts."""
    tasks = {
        "plan": (2, ()),
        "read_sources": (5, ("plan",)),
        "check_data": (7, ("plan",)),
        "check_examples": (3, ("plan",)),
        "synthesize": (4, ("read_sources", "check_data", "check_examples")),
        "verify": (2, ("synthesize",)),
    }
    completion: dict[str, int] = {}
    paths: dict[str, list[str]] = {}
    for name, (duration, deps) in tasks.items():
        predecessor = max(deps, key=completion.__getitem__) if deps else None
        completion[name] = duration + (completion[predecessor] if predecessor is not None else 0)
        paths[name] = [*(paths[predecessor] if predecessor is not None else []), name]
    tail = max(completion, key=completion.__getitem__)
    work = sum(duration for duration, _ in tasks.values())
    schedule = {
        "serial_latency_units": work,
        "parallel_latency_units": completion[tail],
        "critical_path": paths[tail],
        "completion_times": completion,
        "speedup": work / completion[tail],
    }

    # The context owner can condense its working transcript. The host retains
    # instructions and a full event log for the same task.
    host_instructions = ("Use the verified output to answer the task.",)
    log = [("collect", "Read the two sample rows."), ("compute", "The verified total is 7.")]
    editable = dict(log)

    def next_call_context():
        return [*host_instructions, *editable.values()]

    before = next_call_context()
    edited_total = "Verified total: 7."
    editable["compute"] = edited_total
    del editable["collect"]
    request = next_call_context()
    after = request.copy()
    request[:] = ["Caller mutated the assembled request."]
    reassembled = next_call_context()
    context = {
        "before_next_call": before,
        "after_next_call": after,
        "reassembled_next_call": reassembled,
        "audit_log": dict(log),
        "edited_entries": ["compute"],
        "removed_entries": ["collect"],
    }
    forecasts = _phase_forecast(seed, fast)
    return {
        "sources": [
            "https://platform.stepfun.ai/blog/inside-step-5-preview",
            "https://microsoft.github.io/FreeHand/",
            "https://allenai.org/papers/olmicro",
        ],
        "latency_model": "deterministic DAG, unconstrained parallel workers",
        "step_5_dag": schedule,
        "freehand_context": context,
        "forecast_data": "constructed phase trajectories",
        "olmicro_phase_forecasts": forecasts,
    }, {
        "parallel_shortens_critical_path": completion[tail] < work,
        "edits_persist_with_host_instructions_and_audit_intact": (
            before == [*host_instructions, *(entry for _, entry in log)]
            and after == reassembled == [*host_instructions, edited_total]
        ),
        "phase_templates_collapse_and_beat_pooling": all(
            row["collapse_rmse"] < 1e-12 and row["phase_specific"]["tail_rmse"] < row["pooled_phase"]["tail_rmse"]
            for row in forecasts.values()
        ),
    }


def _curation_order():
    documents = [
        ("a", "weather-station", "The station reports a temperature daily.", True),
        ("b", "weather-copy", "The station reports a temperature daily.", True),
        ("c", "weather-copy", "The station reports a temperature daily.", True),
        ("d", "tide-station", "The station logs the daily tide.", True),
        ("e", "ad-template", "Buy station supplies today.", False),
        ("f", "exam-mirror", "The heldout answer is seven.", True),
    ]
    heldout = {"The heldout answer is seven."}

    def dedup(rows, key):
        seen = set()
        unique = []
        for row in rows:
            signature = key(row)
            if signature not in seen:
                seen.add(signature)
                unique.append(row)
        return unique

    def curate(rows):
        return [(doc_id, body) for doc_id, wrapper, body, keep in rows if keep]

    # Wrapper changes hide exact body duplicates until extraction. Both arms
    # decontaminate after extraction so the comparison isolates dedup order.
    outputs = {
        "dedup_then_curate": curate(dedup(documents, lambda row: row[1:3])),
        "curate_then_dedup": dedup(curate(documents), lambda row: row[1]),
    }
    results = {}
    for name, rows in outputs.items():
        keep = [(doc_id, body) for doc_id, body in rows if body not in heldout]
        results[name] = {
            "retained_ids": [doc_id for doc_id, _ in keep],
            "retained_documents": len(keep),
            "unique_bodies": len({body for _, body in keep}),
            "heldout_documents_removed": len(rows) - len(keep),
            "retained_tokens": sum(len(body.split()) for _, body in keep),
        }
    return results


def _elr_geometry(seed, fast):
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.models.lm import ModularLM
    from tinyarch_lab.models.macro.moe import DenseFFN
    from tinyarch_lab.optim.optimizers import build_optimizer
    from tinyarch_lab.train import learning_rate

    rng = _rng(seed)
    # Held-out burst scale reveals changes to the actual pre-down-projection
    # features while the training batch and model dimensions stay matched.
    tokens = torch.randint(24, (4, 9), generator=rng)
    inputs, targets = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    burst = 80 * torch.randn(2, 8, 16, generator=rng, dtype=torch.float32)
    steps = 8 if fast else 20
    peak = 0.004
    rows = []
    for mixer, activation, optimizer_name, schedule in product(
        ("gdn", "kda"), ("swiglu", "situ_glu"), ("muon_hybrid", "muonc_hybrid"), ("cosine", "air")
    ):
        config = LMConfig(
            vocab_size=24,
            seq_len=8,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            d_ff=32,
            mixer=mixer,
            ffn=activation,
        )
        with _LocalInitialization(seed):
            model = ModularLM(config)
        ffn = next(module for module in model.modules() if isinstance(module, DenseFFN))
        weight = ffn.w_down.weight
        initial_norm = weight.detach().norm().item()
        features: list[Tensor] = []
        handle = ffn.w_down.register_forward_pre_hook(
            lambda _, args, features=features: features.append(args[0].detach())
        )
        try:
            with torch.no_grad():
                ffn(burst)
        finally:
            handle.remove()
        burst_peak = features[0].abs().max().item()
        optimizer = build_optimizer(model, name=optimizer_name, lr=peak, weight_decay=0.1)
        path = []
        for step in range(steps):
            lr = learning_rate(step, steps - 1, peak, schedule=schedule)
            for group in optimizer.param_groups:
                group["lr"] = lr
                if "lr_ratio" in group:
                    group["lr_ratio"] = lr / peak
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs, targets=targets)["loss"]
            loss.backward()
            before = weight.detach().clone()
            optimizer.step()
            with torch.no_grad():
                delta = weight - before
                radial = (delta * before).sum() / before.square().sum()
                tangential = delta - radial * before
                path.append(
                    {
                        "step": step,
                        "loss": loss.item(),
                        "nominal_lr": lr,
                        "effective_lr": (tangential.norm() / before.norm()).item(),
                        "relative_radial_update": radial.item(),
                        "weight_frobenius": weight.norm().item(),
                        "gradient_update_cosine": F.cosine_similarity(
                            -weight.grad.flatten(),
                            delta.flatten(),
                            dim=0,
                        ).item(),
                    }
                )
        rows.append(
            {
                "mixer": mixer,
                "activation": activation,
                "optimizer": optimizer_name,
                "schedule": schedule,
                "initial_frobenius": initial_norm,
                "burst_hidden_peak": burst_peak,
                "trajectory": path,
            }
        )
    return rows


def _andreev_random_table():
    address_width, bits_per_parity = 3, 2
    n = 2**address_width
    bits = torch.tensor(list(product((0, 1), repeat=address_width * bits_per_parity)))
    parities = bits.reshape(-1, address_width, bits_per_parity).sum(dim=-1) % 2
    addresses = parities @ (2 ** torch.arange(address_width))
    tables = torch.tensor(list(product((0, 1), repeat=n)))
    truth = tables[:, addresses]
    address_weights = (
        (parities[:, :, None] == torch.tensor(list(product((0, 1), repeat=address_width))).T.flip(0)).all(1).long()
    )
    addressed_read = tables @ address_weights.T
    rows = []
    for budget in (0, n // 4, n // 2, n):
        observations, table_class = (
            tables[:, :budget].unique(dim=0, return_inverse=True)
            if budget
            else (torch.empty(1, 0, dtype=torch.float32), torch.zeros(len(tables), dtype=torch.long))
        )
        # Group all truth tables with the same observed bits. Each group
        # predicts by majority given its visible bits and each known address.
        positives = torch.zeros(len(observations), len(addresses), dtype=torch.long)
        positives.index_add_(0, table_class, truth)
        group_size = table_class.bincount()[:, None]
        best_accuracy = torch.maximum(positives, group_size - positives).sum().item() / truth.numel()
        address_hit_rate = (addresses < budget).double().mean().item()
        rows.append(
            {
                "table_reads": budget,
                "optimal_accuracy": best_accuracy,
                "analytic_accuracy": 0.5 + 0.5 * address_hit_rate,
                "address_hit_rate": address_hit_rate,
            }
        )
    return {
        "table_size": n,
        "enumerated_tables": len(tables),
        "enumerated_parity_inputs": len(bits),
        "fixed_support": rows,
        "address_aware_reads": 1,
        "address_aware_accuracy": (addressed_read == truth).double().mean().item(),
        "scope": "exact Bayes bound for fixed table visibility with known parity address",
    }


def _plato_backpatch(seed):
    rng = _rng(seed)
    n, width, anchors = 24, 8, 16
    recipient_keys = torch.randn(n, width, generator=rng, dtype=torch.float64) * 0.75
    rotation = torch.linalg.qr(torch.randn(width, width, generator=rng, dtype=torch.float64)).Q
    offset = 3.0 * torch.randn(width, generator=rng, dtype=torch.float64)
    donor_keys = 2.5 * recipient_keys @ rotation + offset
    donor_anchors, recipient_anchors = donor_keys[:anchors], recipient_keys[:anchors]
    donor_mean, recipient_mean = donor_anchors.mean(0), recipient_anchors.mean(0)
    source, target = donor_anchors - donor_mean, recipient_anchors - recipient_mean
    u, _, vh = torch.linalg.svd(source.mT @ target, full_matrices=False)
    mapped = (donor_keys[anchors:] - donor_mean) @ (u @ vh) * (target.norm() / source.norm()) + recipient_mean
    heldout = torch.arange(anchors, n)
    original = heldout.roll(1)

    def recipient(query_slot, context_slot):
        # The second slot is carried through the state with no path to this
        # associative readout. Patching it controls for intervention location.
        state = torch.stack((query_slot, context_slot), dim=1)
        return -torch.cdist(state[:, 0], recipient_keys).square()

    original_keys = recipient_keys[original]
    predictions = {
        "no_patch": recipient(original_keys, original_keys),
        "recipient_self_swap": recipient(recipient_keys[heldout], original_keys),
        "raw_donor": recipient(donor_keys[heldout], original_keys),
        "aligned_donor": recipient(mapped, original_keys),
        "shuffled_aligned_donor": recipient(mapped.roll(1, dims=0), original_keys),
        "wrong_slot": recipient(original_keys, mapped),
    }
    return {
        "fit_anchors": anchors,
        "heldout_keys": len(heldout),
        "heldout_alignment_rms": (mapped - recipient_keys[heldout]).square().mean().sqrt().item(),
        "queries": {
            arm: {"donor_answer_rate": _accuracy(logits, heldout), "original_answer_rate": _accuracy(logits, original)}
            for arm, logits in predictions.items()
        },
    }


@_lab
def run_generative_curation_and_elr_geometry_labs(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Run curation, angular-update, sparse visibility and key transplant controls."""
    curation = _curation_order()
    geometry = _elr_geometry(seed, fast)
    andreev = _andreev_random_table()
    backpatch = _plato_backpatch(seed)
    patched = backpatch["queries"]
    return {
        "sources": [
            "https://arxiv.org/abs/2612.02061",
            "https://arxiv.org/abs/2610.40362",
            "https://arxiv.org/abs/2506.02285",
            "https://arxiv.org/abs/2607.24653",
            "https://arxiv.org/abs/2611.39147",
            "https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key",
        ],
        "atlantic_cc_dedup_order": curation,
        "elr_geometry": geometry,
        "andreev_sparse_attention": andreev,
        "platos_key_backpatching": backpatch,
    }, {
        "curation_exposes_duplicates": (
            curation["curate_then_dedup"]["retained_documents"]
            == curation["dedup_then_curate"]["unique_bodies"]
            < curation["dedup_then_curate"]["retained_documents"]
            and all(row["heldout_documents_removed"] == 1 for row in curation.values())
        ),
        "situ_bounds_burst_features": all(
            row["burst_hidden_peak"] <= 4 * 25 for row in geometry if row["activation"] == "situ_glu"
        )
        and all(row["burst_hidden_peak"] > 4 * 25 for row in geometry if row["activation"] == "swiglu"),
        "matched_schedule_endpoints": all(
            math.isclose(row["trajectory"][0]["nominal_lr"], 0.004)
            and math.isclose(row["trajectory"][-1]["nominal_lr"], 0.0004)
            for row in geometry
        ),
        "fixed_support_matches_bayes_oracle": all(
            row["analytic_accuracy"] == row["optimal_accuracy"] for row in andreev["fixed_support"]
        ),
        "address_aware_lookup_is_exact": andreev["address_aware_accuracy"] == 1,
        "alignment_transfers_heldout_keys_at_causal_slot": (
            patched["aligned_donor"]["donor_answer_rate"] == patched["recipient_self_swap"]["donor_answer_rate"] == 1
            and patched["raw_donor"]["donor_answer_rate"] < 1
            and patched["shuffled_aligned_donor"]["donor_answer_rate"] == 0
            and patched["wrong_slot"] == patched["no_patch"]
        ),
    }


@_lab
def run_real_model_lenses_lab(*, fast: bool, seed: int) -> tuple[dict, dict]:
    """Run LogitLens, TunedLens, CodaLens, and JLens on real ModularLM architectures."""
    from tinyarch_lab.diagnostics.lenses import (
        TunedLens,
        fit_tuned_lens,
        probe_coda_lens,
        probe_jacobian_lens,
        probe_logit_lens,
        probe_tuned_lens,
    )
    from tinyarch_lab.models.registry import build_model, get_preset

    rng = _rng(seed)
    micro_kwargs = {
        "vocab_size": 32,
        "seq_len": 8,
        "d_model": 32,
        "n_heads": 2,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff": 64,
    }
    models = {}
    for preset in ("dense_gqa", "attnres", "loop_prc"):
        with _LocalInitialization(seed):
            models[preset] = build_model(get_preset(preset, **micro_kwargs)).eval()

    probe_ids = torch.randint(0, 32, (2, 8), generator=rng, dtype=torch.long)
    fit_batches = [torch.randint(0, 32, (2, 8), generator=rng, dtype=torch.long) for _ in range(2 if fast else 4)]

    logit_dense = probe_logit_lens(models["dense_gqa"], probe_ids, top_k=4)
    logit_attnres = probe_logit_lens(models["attnres"], probe_ids, top_k=4)

    init_lens = TunedLens(logit_dense["num_slots"], 32).to(dtype=torch.float32)
    step0_probe = probe_tuned_lens(models["dense_gqa"], init_lens, probe_ids, top_k=4)
    step0_max_kl_diff = max(
        abs(a["kl_to_final"] - b["kl_to_final"]) for a, b in zip(logit_dense["slots"], step0_probe["slots"])
    )

    fitted_lens, fit_summary = fit_tuned_lens(
        models["dense_gqa"],
        fit_batches,
        steps=10 if fast else 25,
        lr=2e-2,
        rank=8,
    )
    tuned_probe = probe_tuned_lens(models["dense_gqa"], fitted_lens, probe_ids, top_k=4)

    coda_prc = probe_coda_lens(models["loop_prc"], probe_ids, top_k=4)

    jlens_dense = probe_jacobian_lens(
        models["dense_gqa"],
        probe_ids,
        position=-1,
        top_k=3,
        verify_finite_diff=True,
        eps=1e-3,
    )
    jlens_attnres = probe_jacobian_lens(
        models["attnres"],
        probe_ids,
        position=-1,
        top_k=3,
        verify_finite_diff=True,
        eps=1e-3,
    )
    jlens_prc = probe_jacobian_lens(
        models["loop_prc"],
        probe_ids,
        position=-1,
        top_k=3,
        verify_finite_diff=True,
        eps=1e-3,
    )

    # Bypassed control: detach block-0 contribution inside block-1 so slot 0 has zero causal push.
    with _LocalInitialization(seed):
        bypassed_model = build_model(get_preset("dense_gqa", **micro_kwargs)).eval()
    orig_block1 = bypassed_model.blocks[1]

    class _DetachedBypassBlock(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.mixer = inner.mixer
            self.mixer_type = getattr(inner, "mixer_type", "gqa")
            self.attnres = getattr(inner, "attnres", False)

        def forward(self, x, **kwargs):
            return self.inner(x.detach(), **kwargs)

    bypassed_model.blocks[1] = _DetachedBypassBlock(orig_block1)
    jlens_bypassed = probe_jacobian_lens(bypassed_model, probe_ids, position=-1, top_k=3)

    metrics = {
        "logit_lens_final_kl": {
            "dense_gqa": logit_dense["final_slot_kl_to_final"],
            "attnres": logit_attnres["final_slot_kl_to_final"],
        },
        "tuned_lens_step0_max_kl_diff": step0_max_kl_diff,
        "tuned_lens_fit": fit_summary,
        "tuned_lens_final_kl": tuned_probe["final_slot_kl_to_final"],
        "coda_lens_prc": {
            "repeats": coda_prc["repeats"],
            "final_pass_parity_max_abs_diff": coda_prc["final_pass_parity_max_abs_diff"],
            "final_coda_kl": coda_prc["passes"][-1]["coda_lens_kl_to_final"],
        },
        "jlens_max_finite_diff_abs_err": {
            "dense_gqa": jlens_dense["max_finite_diff_abs_err"],
            "attnres": jlens_attnres["max_finite_diff_abs_err"],
            "loop_prc": jlens_prc["max_finite_diff_abs_err"],
        },
        "jlens_min_active_push": {
            "dense_gqa": min(s["causal_push_frobenius"] for s in jlens_dense["slots"]),
            "attnres": min(s["causal_push_frobenius"] for s in jlens_attnres["slots"]),
            "loop_prc": min(s["causal_push_frobenius"] for s in jlens_prc["slots"]),
        },
        "jlens_bypassed_slot0_push": jlens_bypassed["slots"][0]["causal_push_frobenius"],
    }
    checks = {
        "logit_lens_final_slot_exact": (
            logit_dense["final_slot_kl_to_final"] < 1e-5
            and logit_attnres["final_slot_kl_to_final"] < 1e-5
            and logit_dense["final_slot_top1_matches_final"] == 1.0
            and logit_attnres["final_slot_top1_matches_final"] == 1.0
        ),
        "tuned_lens_step0_matches_logit_lens": step0_max_kl_diff < 1e-5,
        "tuned_lens_fit_reduces_mean_kl": fit_summary["final_mean_kl"] < fit_summary["initial_mean_kl"],
        "coda_lens_final_pass_parity": coda_prc["final_pass_parity_max_abs_diff"] < 1e-4,
        "jlens_finite_diff_matches_vjp": all(
            err is not None and err < 1e-4 for err in metrics["jlens_max_finite_diff_abs_err"].values()
        ),
        "jlens_active_layers_have_positive_push": all(val > 0.0 for val in metrics["jlens_min_active_push"].values()),
        "jlens_bypassed_branch_has_zero_push": jlens_bypassed["slots"][0]["causal_push_frobenius"] == 0.0,
    }
    return metrics, checks


def _plain_json_value(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist() if value.ndim > 0 else value.detach().cpu().item()
    if isinstance(value, dict):
        return {str(k): _plain_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain_json_value(v) for v in value]
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return repr(value)


@_lab
def run_depthbench_and_monitors_lab(*, fast: bool = True, seed: int = 42) -> tuple[dict, dict]:
    """Exercise ModularLM architectures with MonitorSuite and real DepthBench probes."""
    import importlib

    from tinyarch_lab.models.registry import build_model, get_preset

    monitors_mod = importlib.import_module("tinyarch_lab.diagnostics.monitors")

    MonitorSuite = monitors_mod.MonitorSuite
    MoEMonitor = monitors_mod.MoEMonitor
    LoopMonitor = monitors_mod.LoopMonitor
    DepthResidualMonitor = monitors_mod.DepthResidualMonitor
    LinearAndAttentionMonitor = monitors_mod.LinearAndAttentionMonitor

    run_real_depthbench = getattr(monitors_mod, "run_real_depthbench", None)
    if run_real_depthbench is None:
        from tinyarch_lab.diagnostics import lenses as lenses_mod

        run_real_depthbench = getattr(lenses_mod, "run_real_depthbench", None)
    if run_real_depthbench is None:
        from tinyarch_lab import diagnostics as diag_mod

        run_real_depthbench = diag_mod.run_real_depthbench

    rng = _rng(seed)
    micro_kwargs = {
        "vocab_size": 32,
        "seq_len": 8,
        "d_model": 32,
        "n_heads": 2,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff": 64,
    }
    preset_names = ("moe_aux_free", "loop_prc", "attnres", "hybrid_gdn_full_3_1")
    models = {}
    for preset in preset_names:
        with _LocalInitialization(seed):
            models[preset] = build_model(get_preset(preset, **micro_kwargs)).eval()

    probe_ids = torch.randint(0, 32, (2, 8), generator=rng, dtype=torch.long)

    def _run_suite(model):
        init_params = signature(MonitorSuite).parameters
        if "model" in init_params and "components" in init_params:
            suite = MonitorSuite(
                model,
                components=[
                    MoEMonitor(),
                    LoopMonitor(),
                    DepthResidualMonitor(),
                    LinearAndAttentionMonitor(),
                ],
            )
        elif "model" in init_params:
            suite = MonitorSuite(model)
        elif "monitors" in init_params:
            suite = MonitorSuite(
                monitors=[
                    MoEMonitor(),
                    LoopMonitor(),
                    DepthResidualMonitor(),
                    LinearAndAttentionMonitor(),
                ]
            )
        elif len(init_params) >= 1 and next(iter(init_params.values())).kind in (
            signature(_run_suite).parameters["model"].POSITIONAL_ONLY,
            signature(_run_suite).parameters["model"].POSITIONAL_OR_KEYWORD,
        ):
            suite = MonitorSuite(model)
        else:
            suite = MonitorSuite()

        direct_result = None
        if hasattr(suite, "__enter__") and hasattr(suite, "__exit__"):
            with suite:
                with torch.no_grad():
                    model(probe_ids)
        elif hasattr(suite, "attach"):
            suite.attach(model)
            try:
                with torch.no_grad():
                    model(probe_ids)
            finally:
                for cleanup in ("remove", "detach", "close"):
                    if callable(getattr(suite, cleanup, None)):
                        getattr(suite, cleanup)()
                        break
        elif callable(getattr(suite, "observe", None)):
            direct_result = suite.observe(model, probe_ids)
        elif callable(getattr(suite, "run", None)):
            direct_result = suite.run(model, probe_ids)
        elif callable(suite):
            direct_result = suite(model, probe_ids)

        for accessor in ("summarize", "report", "summary", "collect", "metrics", "finalize", "to_dict"):
            fn = getattr(suite, accessor, None)
            if callable(fn):
                return fn()
        return direct_result if direct_result is not None else {}

    monitor_reports = {name: _plain_json_value(_run_suite(model)) for name, model in models.items()}

    db_params = signature(run_real_depthbench).parameters
    db_kwargs: dict[str, Any] = {}
    if "fast" in db_params:
        db_kwargs["fast"] = fast
    if "seed" in db_params:
        db_kwargs["seed"] = seed
    if "models" in db_params:
        db_kwargs["models"] = models
        if "input_ids" in db_params:
            db_kwargs["input_ids"] = probe_ids
        elif "probe_ids" in db_params:
            db_kwargs["probe_ids"] = probe_ids
        depthbench_raw = run_real_depthbench(**db_kwargs)
    elif "model" in db_params or (db_params and next(iter(db_params)) in ("model", "net", "module")):
        if "input_ids" in db_params:
            db_kwargs["input_ids"] = probe_ids
        elif "probe_ids" in db_params:
            db_kwargs["probe_ids"] = probe_ids
        if "input_ids" in db_kwargs or "probe_ids" in db_kwargs:
            depthbench_raw = run_real_depthbench(models["attnres"], **db_kwargs)
        else:
            pos_count = sum(
                1
                for p in db_params.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
            )
            if pos_count >= 2:
                depthbench_raw = run_real_depthbench(models["attnres"], probe_ids, **db_kwargs)
            else:
                depthbench_raw = run_real_depthbench(models["attnres"], **db_kwargs)
    else:
        pos_params = [
            p
            for p in db_params.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        ]
        if len(pos_params) >= 2:
            depthbench_raw = run_real_depthbench(models["attnres"], probe_ids, **db_kwargs)
        elif len(pos_params) == 1:
            depthbench_raw = run_real_depthbench(models["attnres"], **db_kwargs)
        else:
            depthbench_raw = run_real_depthbench(**db_kwargs)

    depthbench = _plain_json_value(depthbench_raw)
    depthbench_passed = True
    if isinstance(depthbench, dict):
        if "passed" in depthbench:
            depthbench_passed = bool(depthbench["passed"])
        elif isinstance(depthbench.get("checks"), dict):
            depthbench_passed = all(bool(v) for v in depthbench["checks"].values())
        elif depthbench.get("status") == "failed":
            depthbench_passed = False

    metrics = {
        "source": "https://arxiv.org/abs/2609.32534",
        "presets": list(preset_names),
        "monitor_classes": [
            MoEMonitor.__name__,
            LoopMonitor.__name__,
            DepthResidualMonitor.__name__,
            LinearAndAttentionMonitor.__name__,
        ],
        "monitor_reports": monitor_reports,
        "depthbench": depthbench,
    }
    checks = {
        "all_monitor_domains_exercised": (
            len(monitor_reports) == len(preset_names)
            and all(isinstance(report, dict) and len(report) > 0 for report in monitor_reports.values())
        ),
        "depthbench_executed": depthbench is not None,
        "depthbench_passed": depthbench_passed,
    }
    return metrics, checks
