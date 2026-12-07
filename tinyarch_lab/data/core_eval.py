"""CORE-22 downstream evaluation harness and long-context retrieval checks.

Supports both JSONL task evaluation from ``tasks_dir`` and deterministic
CPU synthetic smoke checks (``smoke=True``) to verify all 22 task pipelines
without claiming pretraining benchmark scores.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..inference.decoding import sample_deterministic_fp64
from ..scaling.universal import transform_downstream_trajectory
from .eval import _device, _evaluation, _logits, compute_pass_at_k_and_pass_pow_k
from .tokenizer import ByteTokenizer

CORE_22_SCHEMA_NAME = "tinyarch_core22"

CORE_22_TASKS: tuple[dict[str, Any], ...] = (
    # Commonsense reasoning
    {"id": "piqa", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "winogrande", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "hellaswag", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "arc_easy", "category": "commonsense", "metric": "acc", "random_baseline": 0.25},
    {"id": "arc_challenge", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "boolq", "category": "commonsense", "metric": "acc", "random_baseline": 0.5},
    {"id": "openbook_qa", "category": "commonsense", "metric": "acc_norm", "random_baseline": 0.25},
    {"id": "social_iqa", "category": "commonsense", "metric": "acc", "random_baseline": 1.0 / 3.0},
    {"id": "commonsense_qa", "category": "commonsense", "metric": "acc", "random_baseline": 0.2},
    # World & factual knowledge
    {"id": "mmlu", "category": "knowledge", "metric": "acc", "random_baseline": 0.25},
    {"id": "triviaqa", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    {"id": "nq", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    {"id": "jeopardy", "category": "knowledge", "metric": "em", "random_baseline": 0.0},
    # Language understanding & reading
    {"id": "lambada", "category": "language", "metric": "acc", "random_baseline": 0.0},
    {"id": "squad", "category": "language", "metric": "em", "random_baseline": 0.0},
    {"id": "coqa", "category": "language", "metric": "em", "random_baseline": 0.0},
    {"id": "copa", "category": "language", "metric": "acc", "random_baseline": 0.5},
    {"id": "winograd", "category": "language", "metric": "acc", "random_baseline": 0.5},
    # Symbolic, math & structured comprehension
    {"id": "gsm8k", "category": "symbolic", "metric": "em", "random_baseline": 0.0},
    {"id": "bbh", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
    {"id": "agi_eval", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
    {"id": "race", "category": "symbolic", "metric": "acc", "random_baseline": 0.25},
)


_CORE_22_BY_ID: dict[str, dict[str, Any]] = {task["id"]: task for task in CORE_22_TASKS}

# External DCLM CORE-22 task IDs differ in naming/splits (for instance bigbench
# subtasks, lambada_openai, coqa/squad split conventions, and no race/bbh union),
# so cross-repo runs must declare schema_name explicitly rather than conflating scores.
REFERENCE_DCLM_CORE_22_IDS: tuple[str, ...] = (
    "piqa",
    "winogrande",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "openbook_qa",
    "social_iqa",
    "commonsense_qa",
    "mmlu",
    "triviaqa",
    "nq",
    "jeopardy",
    "lambada_openai",
    "squad",
    "coqa",
    "copa",
    "winograd",
    "bigbench_cs_algorithms",
    "bigbench_dyck_languages",
    "bigbench_operators",
    "agi_eval_lsat_ar",
)
REFERENCE_DCLM_CORE_22_IDS: tuple[str, ...] = REFERENCE_DCLM_CORE_22_IDS
CORE_22_SCHEMA_REGISTRY: dict[str, tuple[str, ...]] = {
    CORE_22_SCHEMA_NAME: tuple(task["id"] for task in CORE_22_TASKS),
    "reference_dclm_core22": REFERENCE_DCLM_CORE_22_IDS,
}

CODING_AGENTIC_TASKS: tuple[dict[str, Any], ...] = (
    {"id": "gsm8k_em", "category": "math", "metric": "em"},
    {"id": "humaneval", "category": "coding", "metric": "pass_at_k"},
    {"id": "mbpp", "category": "coding", "metric": "pass_at_k"},
    {"id": "livecodebench_lite", "category": "coding", "metric": "pass_at_k"},
    {"id": "swe_bench_lite_eval", "category": "agentic", "metric": "em"},
)
_CODING_AGENTIC_BY_ID: dict[str, dict[str, Any]] = {t["id"]: t for t in CODING_AGENTIC_TASKS}


def center_core_score(raw_acc: float, random_baseline: float) -> float:
    """Normalize raw accuracy relative to the task's random-guess baseline."""
    if not math.isfinite(raw_acc) or not math.isfinite(random_baseline):
        raise ValueError("raw_acc and random_baseline must be finite")
    if not 0.0 <= random_baseline < 1.0:
        raise ValueError("random_baseline must lie in [0.0, 1.0)")
    return float((raw_acc - random_baseline) / (1.0 - random_baseline))


def compute_core_logit_trajectory(
    task_id: str,
    steps: Sequence[float],
    accuracies: Sequence[float],
) -> dict[str, Any]:
    """Convert raw CORE-22 task accuracies along training steps into logit trajectories."""
    if task_id not in _CORE_22_BY_ID:
        raise ValueError(f"Unknown CORE-22 task_id {task_id!r}")
    task = _CORE_22_BY_ID[task_id]
    floor = float(task["random_baseline"])
    traj = transform_downstream_trajectory(
        steps,
        accuracies,
        metric="acc",
        random_chance_floor=floor,
        offset=0.0,
    )
    return {
        "task_id": task_id,
        "category": task["category"],
        "metric": task["metric"],
        "random_baseline": floor,
        "offset": traj["offset"],
        "shift": traj["shift"],
        "steps": traj["steps"],
        "accuracies": [float(a) for a in accuracies],
        "logit_accuracies": traj["transformed"],
        "losses": traj["losses"],
    }


def _valid_token_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Token ID must be a nonnegative integer, got {value!r}")
    return int(value)


def _encode_item(
    record: dict[str, Any], tokenizer: ByteTokenizer, vocab_size: int
) -> tuple[list[int], list[list[int]], int]:
    if not isinstance(record, dict):
        raise ValueError("Task record must be a JSON object")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    raw_label = record.get("label")
    if isinstance(raw_label, bool) or not isinstance(raw_label, int):
        raise ValueError(f"Choice label must be an integer, got {raw_label!r}")
    label = raw_label
    if "prompt_ids" in record and "choices" in record:
        raw_prompt = record["prompt_ids"]
        raw_choices = record["choices"]
        if not isinstance(raw_prompt, list) or not raw_prompt or not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError("Record requires nonempty prompt_ids and choices")
        prompt_ids = [_valid_token_id(t) for t in raw_prompt]
        if all(isinstance(c, list) for c in raw_choices):
            choices = [[_valid_token_id(t) for t in c] for c in raw_choices]
        elif any(isinstance(c, list) for c in raw_choices):
            raise ValueError("Choices cannot mix token-ID lists and strings")
        else:
            if any(not isinstance(c, str) for c in raw_choices):
                raise ValueError("Choice continuations must be token lists or strings")
            choices = [tokenizer.encode(c) for c in raw_choices]
    elif ("prompt" in record or "context" in record) and "choices" in record:
        raw_choices = record["choices"]
        if not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError("Record requires nonempty choices list")
        text = record.get("prompt", record.get("context"))
        if not isinstance(text, str) or not text or any(not isinstance(c, str) for c in raw_choices):
            raise ValueError("Text CORE records require a nonempty prompt and string choices")
        prompt_ids = tokenizer.encode(text)
        choices = [tokenizer.encode(c) for c in raw_choices]
    else:
        raise ValueError("Task record requires prompt_ids/prompt/context, choices, and label")
    if not 0 <= label < len(choices) or any(not c for c in choices):
        raise ValueError("Invalid choice label or empty choice continuation")
    if any(t >= vocab_size for ids in (prompt_ids, *choices) for t in ids):
        raise ValueError("CORE token ID exceeds model vocabulary")
    return prompt_ids, choices, label


def _score_choice_example(model, prompt_ids: list[int], choices: list[list[int]], *, normalize_by_length: bool) -> int:
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    if not choices or any(not c for c in choices):
        raise ValueError("choices must be nonempty with nonempty continuations")
    device = _device(model)
    max_seq = getattr(getattr(model, "config", None), "seq_len", None)
    if max_seq is not None:
        max_seq = int(max_seq)
        if max_seq < 2:
            raise ValueError(f"model seq_len must be >= 2, got {max_seq}")
    scores: list[float] = []
    for choice in choices:
        full = prompt_ids + choice
        ids = torch.tensor(full, dtype=torch.long, device=device)
        first = len(prompt_ids)
        window = max_seq or len(full)
        # Score the in-window prefix together. Later targets get the full
        # available left context, even when the continuation itself is long.
        end = min(len(full), max(first + 1, window + 1))
        start = max(0, end - 1 - window)
        logits = _logits(model, ids[start : end - 1].unsqueeze(0))[0]
        nll = F.cross_entropy(logits[first - start - 1 :], ids[first:end], reduction="sum")
        for pos in range(end, len(full)):
            logits = _logits(model, ids[pos - window : pos].unsqueeze(0))[:, -1]
            nll = nll + F.cross_entropy(logits, ids[pos : pos + 1], reduction="sum")
        if normalize_by_length:
            nll = nll / len(choice)
        val = float(nll.item())
        if not math.isfinite(val):
            raise ValueError("Non-finite cross-entropy encountered during CORE evaluation")
        scores.append(val)
    return min(range(len(scores)), key=scores.__getitem__)


def _synthetic_smoke_examples(
    task_idx: int, *, vocab_size: int, max_seq: int, seed: int
) -> list[tuple[list[int], list[list[int]], int]]:
    rng = random.Random(seed + task_idx * 97)
    seq_cap = min(16, max(4, max_seq))
    p_len = max(2, min(8, seq_cap - 4))
    c_len = max(1, min(4, seq_cap - p_len))
    examples = []
    for _ in range(2):
        prompt = [rng.randrange(vocab_size) for _ in range(p_len)]
        choices = [[rng.randrange(vocab_size) for _ in range(c_len)] for _ in range(4)]
        label = rng.randrange(4)
        examples.append((prompt, choices, label))
    return examples


def evaluate_core22(
    model,
    *,
    tasks_dir: Path | None = None,
    smoke: bool = False,
    seed: int = 42,
    schema_name: str = CORE_22_SCHEMA_NAME,
    tokenizer: Any | None = None,
) -> dict:
    """Evaluate a model on the 22 CORE tasks from JSONL files or synthetic smoke prompts."""
    if tasks_dir is None and not smoke:
        raise ValueError("Pass tasks_dir or smoke=True")
    if schema_name not in CORE_22_SCHEMA_REGISTRY:
        raise ValueError(f"Unknown CORE-22 schema {schema_name!r}; expected one of {tuple(CORE_22_SCHEMA_REGISTRY)}")

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 259))
    max_seq = int(getattr(getattr(model, "config", None), "seq_len", 16))
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    if max_seq < 2:
        raise ValueError(f"model seq_len must be >= 2, got {max_seq}")
    tokenizer = ByteTokenizer() if tokenizer is None else tokenizer
    root = Path(tasks_dir) if tasks_dir is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"tasks_dir does not exist: {root}")

    threads = torch.get_num_threads()
    task_results: dict[str, dict[str, Any]] = {}
    centered_scores: list[float] = []
    raw_accs: list[float] = []

    try:
        torch.set_num_threads(1)
        with _evaluation(model):
            for idx, task in enumerate(CORE_22_TASKS):
                tid = task["id"]
                normalize = task["metric"] == "acc_norm"
                task_path = root / f"{tid}.jsonl" if root is not None else None

                examples: list[tuple[list[int], list[list[int]], int]] = []
                source = "synthetic_smoke"
                if task_path is not None and task_path.is_file():
                    source = "jsonl"
                    for line in task_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            examples.append(_encode_item(json.loads(line), tokenizer, vocab_size))
                elif smoke and root is None:
                    examples = _synthetic_smoke_examples(idx, vocab_size=vocab_size, max_seq=max_seq, seed=seed)
                else:
                    continue

                if not examples:
                    raise ValueError(f"Task {tid} has zero examples")
                correct = sum(
                    int(_score_choice_example(model, prompt, choices, normalize_by_length=normalize) == label)
                    for prompt, choices, label in examples
                )
                raw_acc = correct / len(examples)
                centered = center_core_score(raw_acc, float(task["random_baseline"]))
                task_results[tid] = {
                    "category": task["category"],
                    "metric": task["metric"],
                    "random_baseline": float(task["random_baseline"]),
                    "raw_acc": raw_acc,
                    "centered_score": centered,
                    "num_examples": len(examples),
                    "source": source,
                }
                raw_accs.append(raw_acc)
                centered_scores.append(centered)
    finally:
        torch.set_num_threads(threads)

    if not task_results:
        raise ValueError("No CORE-22 task files found in tasks_dir")

    mean_raw = sum(raw_accs) / len(raw_accs)
    mean_centered = sum(centered_scores) / len(centered_scores)
    if not (math.isfinite(mean_raw) and math.isfinite(mean_centered)):
        raise ValueError("CORE-22 aggregation produced non-finite metrics")

    is_smoke_only = smoke and all(entry["source"] == "synthetic_smoke" for entry in task_results.values())
    payload: dict[str, Any] = {
        "schema": "tinyarch-lab-core22-v1",
        "schema_name": schema_name,
        "schema_ids_match_reference_dclm": schema_name == "reference_dclm_core22",
        "mode": "smoke_synthetic" if is_smoke_only else "tasks_dir",
        "status": "scaffold_only" if is_smoke_only else "evaluated",
        "seed": seed,
        "num_tasks_evaluated": len(task_results),
        "raw_mean_acc": mean_raw,
        "core_score": mean_centered,
        "core_score_scope": "synthetic_smoke_only" if is_smoke_only else "available_real_tasks",
        "real_core_score": None if is_smoke_only else mean_centered,
        "real_task_coverage": {
            "evaluated": 0 if is_smoke_only else len(task_results),
            "total": len(CORE_22_TASKS),
            "missing": [task["id"] for task in CORE_22_TASKS if is_smoke_only or task["id"] not in task_results],
        },
        "tasks": task_results,
    }
    if schema_name != CORE_22_SCHEMA_NAME:
        local_ids = set(CORE_22_SCHEMA_REGISTRY[CORE_22_SCHEMA_NAME])
        ext_ids = set(CORE_22_SCHEMA_REGISTRY[schema_name])
        payload["schema_mismatch"] = {
            "only_in_tinyarch_core22": sorted(local_ids - ext_ids),
            "only_in_requested_schema": sorted(ext_ids - local_ids),
        }
    if is_smoke_only:
        payload["note"] = "Synthetic smoke pipeline check only; never treat as real pretraining CORE scores."
    return payload


def _normalize_em_text(text: str) -> str:
    return " ".join(text.strip().split())


def evaluate_generative_em(
    model,
    *,
    tasks: Sequence[str] | None = None,
    tasks_dir: Path | None = None,
    smoke: bool = False,
    seed: int = 42,
    tokenizer: Any | None = None,
    max_new_tokens: int = 12,
    samples_per_task: int = 2,
    k: int = 2,
) -> dict:
    """Evaluate generative math/coding/agentic tasks with exact-match and pass@k / pass^k."""
    if tasks_dir is None and not smoke:
        raise ValueError("Pass tasks_dir or smoke=True")
    if max_new_tokens < 1 or samples_per_task < 1 or k < 1:
        raise ValueError("max_new_tokens, samples_per_task, and k must be positive")
    selected = tuple(tasks) if tasks is not None else tuple(t["id"] for t in CODING_AGENTIC_TASKS)
    unknown = [tid for tid in selected if tid not in _CODING_AGENTIC_BY_ID]
    if unknown:
        raise ValueError(f"Unknown coding/agentic tasks: {unknown}")

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 259))
    max_seq = int(getattr(getattr(model, "config", None), "seq_len", 16))
    tokenizer = ByteTokenizer() if tokenizer is None else tokenizer
    root = Path(tasks_dir) if tasks_dir is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"tasks_dir does not exist: {root}")

    device = _device(model)
    threads = torch.get_num_threads()
    task_results: dict[str, dict[str, Any]] = {}
    all_trials: list[list[bool]] = []
    try:
        torch.set_num_threads(1)
        with _evaluation(model):
            for t_idx, tid in enumerate(selected):
                meta = _CODING_AGENTIC_BY_ID[tid]
                task_path = root / f"{tid}.jsonl" if root is not None else None
                examples: list[tuple[list[int], str]] = []
                source = "synthetic_smoke"
                if task_path is not None and task_path.is_file():
                    source = "jsonl"
                    for line in task_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        prompt_ids = [int(t) % vocab_size for t in tokenizer.encode(str(rec["prompt"]))]
                        examples.append((prompt_ids or [0], _normalize_em_text(str(rec["answer"]))))
                elif smoke:
                    rng = random.Random(seed + t_idx * 37)
                    for _ in range(2):
                        a = rng.randrange(1, 10)
                        b = rng.randrange(1, 10)
                        p_str = f"{a}+{b}="
                        ans_str = str(a + b)
                        p_ids = [int(t) % vocab_size for t in tokenizer.encode(p_str)]
                        examples.append((p_ids or [0], ans_str))
                else:
                    continue

                if not examples:
                    raise ValueError(f"Generative task {tid} has zero examples")

                em_hits = 0
                task_trials: list[list[bool]] = []
                for ex_idx, (prompt_ids, target_str) in enumerate(examples):
                    ctx = prompt_ids[-max(1, max_seq - 1) :]
                    trial_hits: list[bool] = []
                    for s_idx in range(samples_per_task):
                        gen_rng = torch.Generator(device="cpu").manual_seed(seed + t_idx * 1009 + ex_idx * 31 + s_idx)
                        cur = list(ctx)
                        generated: list[int] = []
                        temp = 0.0 if s_idx == 0 else 0.7
                        for _ in range(max_new_tokens):
                            inp = torch.tensor([cur[-max_seq:]], dtype=torch.long, device=device)
                            logits = _logits(model, inp)[0, -1]
                            nxt = int(sample_deterministic_fp64(logits, temperature=temp, generator=gen_rng).item())
                            cur.append(nxt)
                            generated.append(nxt)
                        pred_text = (
                            _normalize_em_text(tokenizer.decode(generated)) if hasattr(tokenizer, "decode") else ""
                        )
                        ok = bool(pred_text and (pred_text == target_str or target_str in pred_text))
                        trial_hits.append(ok)
                    em_hits += int(trial_hits[0])
                    task_trials.append(trial_hits)
                    all_trials.append(trial_hits)

                eff_k = min(k, samples_per_task)
                pass_stats = compute_pass_at_k_and_pass_pow_k(task_trials, k=eff_k)
                task_results[tid] = {
                    "category": meta["category"],
                    "metric": meta["metric"],
                    "em": em_hits / len(examples),
                    "pass_at_k": pass_stats["pass@k"],
                    "pass_pow_k": pass_stats["pass^k"],
                    "k": eff_k,
                    "num_examples": len(examples),
                    "source": source,
                }
    finally:
        torch.set_num_threads(threads)

    if not task_results:
        raise ValueError("No coding/agentic tasks evaluated")
    is_smoke_only = smoke and all(v["source"] == "synthetic_smoke" for v in task_results.values())
    eff_k_all = min(k, samples_per_task)
    overall_pass = compute_pass_at_k_and_pass_pow_k(all_trials, k=eff_k_all)
    return {
        "schema": "tinyarch-lab-generative-em-v1",
        "mode": "smoke_synthetic" if is_smoke_only else "tasks_dir",
        "status": "scaffold_only" if is_smoke_only else "evaluated",
        "seed": seed,
        "k": eff_k_all,
        "mean_em": sum(v["em"] for v in task_results.values()) / len(task_results),
        "pass_at_k": overall_pass["pass@k"],
        "pass_pow_k": overall_pass["pass^k"],
        "tasks": task_results,
    }


def evaluate_long_context(
    model,
    *,
    seq_lengths: tuple[int, ...] = (32, 64),
    seed: int = 42,
    strict_length: bool = False,
    mode: str = "natural_multikey",
) -> dict:
    """Evaluate causal NLL/BPB, filtered LongPPL, and retrieval across in-window and extrapolated lengths."""
    if not seq_lengths:
        raise ValueError("seq_lengths cannot be empty")
    if mode not in ("needle", "natural_multikey"):
        raise ValueError(f"Unsupported long-context eval mode {mode!r}")
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 259))
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    model_seq_len = getattr(getattr(model, "config", None), "seq_len", None)
    if model_seq_len is not None:
        model_seq_len = int(model_seq_len)
        if model_seq_len < 4:
            raise ValueError(f"model seq_len must be >= 4 for long-context evaluation, got {model_seq_len}")

    device = _device(model)
    threads = torch.get_num_threads()
    results: dict[str, dict[str, Any]] = {}

    try:
        torch.set_num_threads(1)
        with _evaluation(model):
            for length in seq_lengths:
                if not isinstance(length, int) or isinstance(length, bool) or length < 8:
                    raise ValueError(f"Each seq_length must be an integer >= 8, got {length!r}")
                gen = torch.Generator(device="cpu").manual_seed(seed + length)
                stream = torch.randint(0, vocab_size, (1, length + 1), generator=gen, dtype=torch.long).to(device)
                is_extrapolated = model_seq_len is not None and length > model_seq_len
                context_regime = "extrapolated" if is_extrapolated else "in_window"

                def _run_at_length(
                    eval_len: int, *, _length: int = length, _stream: torch.Tensor = stream
                ) -> dict[str, float]:
                    if eval_len < 4:
                        raise ValueError(f"Effective evaluation window must be >= 4, got {eval_len}")
                    total_nll = 0.0
                    total_tokens = 0
                    filtered_nll = 0.0
                    filtered_tokens = 0
                    for start in range(0, _length, eval_len):
                        end = min(start + eval_len, _length)
                        x = _stream[:, start:end]
                        y = _stream[:, start + 1 : end + 1]
                        logits = _logits(model, x)
                        token_nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
                        total_nll += float(token_nll.sum().item())
                        total_tokens += int(y.numel())
                        # LongPPL filtered score excludes the initial context ramp (first 1/4 of window)
                        # and any low-entropy boundary tokens (0 or 1) so long-range dependence dominates.
                        y_flat = y.flatten()
                        ramp_skip = min(y_flat.numel() // 4, max(1, eval_len // 4))
                        pos_mask = torch.arange(y_flat.numel(), device=y_flat.device) >= ramp_skip
                        if vocab_size > 2:
                            pos_mask = pos_mask & (y_flat > 1)
                        if bool(pos_mask.any().item()):
                            filtered_nll += float(token_nll[pos_mask].sum().item())
                            filtered_tokens += int(pos_mask.sum().item())

                    mean_nll = total_nll / max(1, total_tokens)
                    bpb = mean_nll / math.log(2.0)
                    long_ppl_filtered = (
                        math.exp(min(30.0, filtered_nll / max(1, filtered_tokens)))
                        if filtered_tokens > 0
                        else math.exp(min(30.0, mean_nll))
                    )

                    rng = random.Random(seed + _length * 13)
                    needle_low = min(4, max(0, vocab_size - 2))
                    prompts: list[list[int]] = []
                    answers: list[int] = []
                    for idx in range(8):
                        ans = rng.randrange(needle_low, vocab_size) if vocab_size > needle_low else 0
                        prompt = [0] * (eval_len - 1) + [1]
                        pos = (idx * max(1, (eval_len - 3) // 8)) % max(1, eval_len - 2)
                        prompt[pos : pos + 2] = [1 % vocab_size, ans]
                        prompts.append(prompt)
                        answers.append(ans)
                    nx = torch.tensor(prompts, dtype=torch.long, device=device)
                    ny = torch.tensor(answers, dtype=torch.long, device=device)
                    nlogits = _logits(model, nx)[:, -1]
                    needle_acc = float((nlogits.argmax(-1) == ny).float().mean().item())
                    needle_loss = float(F.cross_entropy(nlogits, ny).item())

                    multikey3_acc = needle_acc
                    if mode == "natural_multikey" and eval_len >= 8:
                        mk_prompts: list[list[int]] = []
                        mk_answers: list[int] = []
                        filler_mod = max(1, vocab_size - 6)
                        for idx in range(8):
                            # Pseudo-natural non-zero background stream with 3 dispersed key-value pairs.
                            base_seq = [6 + ((idx * 17 + j * 11) % filler_mod) for j in range(eval_len - 1)]
                            keys = [2 % vocab_size, 3 % vocab_size, 4 % vocab_size]
                            vals = [
                                rng.randrange(needle_low, vocab_size) if vocab_size > needle_low else 0
                                for _ in range(3)
                            ]
                            slots = [
                                max(0, (eval_len - 4) // 6),
                                max(2, (eval_len - 4) // 2),
                                max(4, (5 * (eval_len - 4)) // 6),
                            ]
                            for k_tok, v_tok, s_pos in zip(keys, vals, slots):
                                if s_pos + 1 < len(base_seq):
                                    base_seq[s_pos] = k_tok
                                    base_seq[s_pos + 1] = v_tok
                            q_idx = idx % 3
                            mk_prompts.append(base_seq + [keys[q_idx]])
                            mk_answers.append(vals[q_idx])
                        mk_x = torch.tensor(mk_prompts, dtype=torch.long, device=device)
                        mk_y = torch.tensor(mk_answers, dtype=torch.long, device=device)
                        mk_logits = _logits(model, mk_x)[:, -1]
                        multikey3_acc = float((mk_logits.argmax(-1) == mk_y).float().mean().item())

                    return {
                        "mean_nll": mean_nll,
                        "bpb": bpb,
                        "needle_acc": needle_acc,
                        "needle_loss": needle_loss,
                        "multikey3_acc": multikey3_acc,
                        "long_ppl_filtered": long_ppl_filtered,
                    }

                fallback_reason: str | None = None
                try:
                    m = _run_at_length(length)
                    eff_len = length
                    windowed = False
                    clamped = False
                    evaluation_mode = "extrapolated_full" if is_extrapolated else "in_window"
                except (RuntimeError, ValueError, IndexError) as exc:
                    if not (is_extrapolated and not strict_length and model_seq_len is not None):
                        raise
                    eff_len = model_seq_len
                    m = _run_at_length(eff_len)
                    windowed = True
                    clamped = True
                    evaluation_mode = "windowed_fallback"
                    fallback_reason = type(exc).__name__

                if not all(math.isfinite(v) for v in m.values()):
                    raise ValueError("Non-finite long-context metric encountered")

                results[str(length)] = {
                    "requested_seq_len": length,
                    "effective_window": eff_len,
                    "context_regime": context_regime,
                    "in_window": not is_extrapolated,
                    "extrapolated": is_extrapolated,
                    "extrapolation_ratio": float(length / model_seq_len) if model_seq_len else 1.0,
                    "evaluation_mode": evaluation_mode,
                    "mode": mode,
                    "windowed": windowed,
                    "clamped": clamped,
                    "fallback_reason": fallback_reason,
                    "causal_nll": m["mean_nll"],
                    "causal_bits_per_token": m["bpb"],
                    "long_ppl_filtered": m["long_ppl_filtered"],
                    "needle_acc": m["needle_acc"],
                    "needle_loss": m["needle_loss"],
                    "multikey3_acc": m["multikey3_acc"],
                }
    finally:
        torch.set_num_threads(threads)

    return {
        "schema": "tinyarch-lab-long-context-v1",
        "mode": mode,
        "seed": seed,
        "model_seq_len": model_seq_len,
        "in_window_lengths": [seq for seq in seq_lengths if model_seq_len is None or seq <= model_seq_len],
        "extrapolated_lengths": [seq for seq in seq_lengths if model_seq_len is not None and seq > model_seq_len],
        "clamped_lengths": [seq for seq in seq_lengths if results[str(seq)]["clamped"]],
        "results": results,
    }
