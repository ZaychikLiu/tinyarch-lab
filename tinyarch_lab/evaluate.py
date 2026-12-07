"""Verified checkpoint evaluation, mechanistic diagnostics, and seeded generation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from tinyarch_lab.data.core_eval import evaluate_core22, evaluate_generative_em, evaluate_long_context
from tinyarch_lab.data.diagnostics import (
    MDS6_AXES,
    audit_glitch_token_embeddings,
    check_chat_template_incremental_parity,
    run_mds6_diagnostics,
)
from tinyarch_lab.data.eval import (
    compare_against_noise_floor,
    compute_pass_at_k_and_pass_pow_k,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    evaluate_phonebook,
    evaluate_ruler_micro,
    evaluate_state_tracking_nc1,
    min_k_percent_pp,
    paired_clustered_bootstrap,
)
from tinyarch_lab.data.frontier_data import audit_benchmark_leakage, audit_multilingual_fertility
from tinyarch_lab.data.tokenizer import audit_tokenizer

__all__ = [
    "MDS6_AXES",
    "audit_glitch_token_embeddings",
    "audit_tokenizer",
    "check_chat_template_incremental_parity",
    "checkpoint_model",
    "compare_against_noise_floor",
    "compute_cot_telemetry",
    "compute_loss_bmk_spearman_rho",
    "compute_pass_at_k_and_pass_pow_k",
    "evaluate",
    "evaluate_bpb_and_cdf",
    "evaluate_core22",
    "evaluate_diagnostics",
    "evaluate_generative_em",
    "evaluate_long_context",
    "evaluate_long_ppl_slope",
    "evaluate_phonebook",
    "evaluate_ruler_micro",
    "evaluate_state_tracking_nc1",
    "generate",
    "min_k_percent_pp",
    "paired_clustered_bootstrap",
    "run_mds6_diagnostics",
]


def _checkpoint_with_provenance(path):
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.runtime.checkpoint import load_weights_for_transfer, verify_checkpoint

    path = Path(path)
    verify_checkpoint(path)
    state = json.loads((path / "trainer_state.json").read_text())
    config = LMConfig.from_dict(state["config"])
    if config.fingerprint != state["model_hash"]:
        raise ValueError("Checkpoint configuration fingerprint mismatch")
    model = build_model(config)
    provenance = load_weights_for_transfer(path, model, target_config=config)
    if hasattr(model, "set_step") and "step" in state:
        model.set_step(int(state["step"]))
    protocol = state.get("protocol")
    run_provenance = path.parent.parent / "provenance.json"
    if protocol is None and path.parent.name == "checkpoints" and run_provenance.is_file():
        protocol = json.loads(run_provenance.read_text(encoding="utf-8")).get("protocol")
    if protocol is not None:
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if digest != state["protocol_hash"]:
            raise ValueError("Checkpoint protocol fingerprint mismatch")
    return model.eval(), config, provenance, protocol


def checkpoint_model(path: str | os.PathLike[str]) -> tuple[Any, Any]:
    model, config, _, _ = _checkpoint_with_provenance(path)
    return model, config


def _evaluation_tokenizer(args, config, protocol):
    from tinyarch_lab.train import _resolve_tokenizer

    spec = getattr(args, "tokenizer", None)
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint and spec is None:
        path = Path(checkpoint)
        run_dir = path.parent.parent
        record_file = run_dir / "run_record.json"
        if path.parent.name == "checkpoints" and record_file.is_file():
            record = json.loads(record_file.read_text(encoding="utf-8"))
            spec = record.get("provenance", {}).get("launch_args", {}).get("tokenizer")
            if spec and not spec.startswith(("hf:", "tiktoken:")) and spec != "byte":
                local = Path(spec.removeprefix("json:"))
                if not local.is_file() and (run_dir / local.name).is_file():
                    spec = str(run_dir / local.name)
        if protocol is None and spec is None:
            raise ValueError("Checkpoint lacks tokenizer provenance. Supply the training tokenizer explicitly.")
    tokenizer = _resolve_tokenizer(spec, config)
    if protocol is not None:
        expected = protocol.get("tokenizer") or _resolve_tokenizer("byte", config).fingerprint
        if tokenizer.fingerprint != expected:
            raise ValueError("Evaluation requires the training tokenizer matching the checkpoint fingerprint")
    return tokenizer


def _data_fingerprint(batches):
    digest = hashlib.sha256()
    for batch in batches:
        record = {
            k: v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
            if k != "tokenizer"
        }
        if "tokenizer" in batch:
            record["tokenizer"] = batch["tokenizer"].fingerprint
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def evaluate_diagnostics(
    model: Any,
    *,
    tokenizer: Any = None,
    eval_seed: int = 42,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the MDS-6 (tinyarch-lab-diag-v1) mechanistic diagnostic suite on a model."""
    return run_mds6_diagnostics(model, tokenizer=tokenizer, eval_seed=eval_seed, **kwargs)


def _dynamic_slope_edges(seq_len: int) -> tuple[int, ...]:
    if seq_len <= 16:
        small_edges = tuple(sorted({max(2, seq_len // 4), max(4, seq_len // 2)} - {seq_len}))
        return small_edges or (2,)
    edges: list[int] = []
    edge = 16
    while edge < seq_len and len(edges) < 6:
        edges.append(edge)
        edge *= 2
    if not edges:
        edges.append(max(2, seq_len // 2))
    return tuple(edges)


def _rank_with_ties(values) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def compute_loss_bmk_spearman_rho(
    losses: Sequence[float],
    benchmark_scores: Sequence[float],
    *,
    higher_score_is_better: bool = True,
) -> float:
    """Compute Spearman rank correlation between (-loss) and benchmark score."""
    if len(losses) != len(benchmark_scores):
        raise ValueError("losses and benchmark_scores must have equal length")
    n = len(losses)
    if n < 2:
        return 0.0
    x_vals = [-float(v) for v in losses]
    y_vals = [float(v) if higher_score_is_better else -float(v) for v in benchmark_scores]
    rx = _rank_with_ties(x_vals)
    ry = _rank_with_ties(y_vals)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return float(num / (den_x * den_y))


def compute_cot_telemetry(
    generations: Iterable[Sequence[int]],
    *,
    eos_token_id: int | None = None,
    max_new_tokens: int | None = None,
    ngram_n: int = 4,
) -> dict[str, Any]:
    """Summarize CoT token lengths, repetition rate, and termination reasons."""
    if ngram_n < 1:
        raise ValueError("ngram_n must be >= 1")
    seqs = [list(int(t) for t in g) for g in generations]
    if not seqs:
        return {
            "num_generations": 0,
            "cot_tokens_mean": 0.0,
            "cot_tokens_p95": 0.0,
            "repeat_ngram_rate": 0.0,
            "finish_reason_counts": {"eos": 0, "length_limit": 0, "other": 0},
        }
    lengths = sorted(len(s) for s in seqs)
    mean_len = sum(lengths) / len(lengths)
    p95_idx = min(len(lengths) - 1, max(0, math.ceil(0.95 * len(lengths)) - 1))
    p95_len = float(lengths[p95_idx])

    total_ngrams = 0
    repeated_ngrams = 0
    finish_counts = {"eos": 0, "length_limit": 0, "other": 0}
    for s in seqs:
        if len(s) >= ngram_n:
            seen: set[tuple[int, ...]] = set()
            for i in range(len(s) - ngram_n + 1):
                gram = tuple(s[i : i + ngram_n])
                total_ngrams += 1
                if gram in seen:
                    repeated_ngrams += 1
                else:
                    seen.add(gram)
        if eos_token_id is not None and eos_token_id in s:
            finish_counts["eos"] += 1
        elif max_new_tokens is not None and len(s) >= max_new_tokens:
            finish_counts["length_limit"] += 1
        else:
            finish_counts["other"] += 1
    return {
        "num_generations": len(seqs),
        "cot_tokens_mean": float(mean_len),
        "cot_tokens_p95": p95_len,
        "repeat_ngram_rate": float(repeated_ngrams / total_ngrams) if total_ngrams > 0 else 0.0,
        "finish_reason_counts": finish_counts,
    }


def _eval_batches(config, args, tokenizer, *, split: str = "dev", max_docs: int = 256):
    from tinyarch_lab.train import _resolve_binary_dtype, _validation_batches

    if args.dataset == "synthetic":
        batches = _validation_batches(config, args)
        return batches, _data_fingerprint(batches)
    from tinyarch_lab.data.pipeline import ShardDataset

    root = Path(args.data_dir)
    split_dir = root / split
    paths = [p for p in split_dir.glob("*") if p.suffix.lower() in (".txt", ".bin", ".jsonl", ".parquet")]
    if not paths:
        return [], ""
    doc_limit = max(1, int(getattr(args, "max_docs", max_docs)))
    dataset = ShardDataset(paths, tokenizer=tokenizer, binary_dtype=_resolve_binary_dtype(args), with_byte_lengths=True)
    batches = []
    for doc in itertools.islice(dataset, doc_limit):
        ids = torch.tensor(doc[: config.seq_len + 1], dtype=torch.long)
        if len(ids) < 2:
            continue
        if ids.min() < 0 or ids.max() >= config.vocab_size:
            raise ValueError("Validation token ID exceeds model vocabulary")
        lengths = getattr(doc, "byte_lengths", None)
        lengths = lengths[1 : len(ids)] if lengths is not None else tokenizer.bytes_per_token(ids[1:].tolist())
        batches.append({"input_ids": ids, "target_byte_lengths": lengths})
    manifest = root / "manifest.json"
    fingerprint = (
        hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else dataset.state_dict()["shards_hash"]
    )
    return batches, fingerprint


def _run_shard_and_model_audits(model, config, args, tok, batches) -> dict:
    audits: dict = {}
    if batches:
        sample = batches[0]
        ids = sample["input_ids"]
        with torch.no_grad():
            inp = ids[:-1].unsqueeze(0)
            tgt = ids[1:].unsqueeze(0)
            logits = model(inp)["logits"]
        audits["min_k_percent_pp"] = min_k_percent_pp(logits, tgt, k_frac=0.2)
    try:
        audits["glitch_token_embeddings"] = audit_glitch_token_embeddings(model, tokenizer=tok)
    except ValueError as exc:
        audits["glitch_token_embeddings"] = {"passed": False, "error": str(exc)}
    try:
        audits["chat_template_parity"] = check_chat_template_incremental_parity(tok)
    except Exception as exc:
        audits["chat_template_parity"] = {"passed": False, "error": str(exc)}

    if args.dataset != "synthetic" and args.data_dir and hasattr(tok, "decode"):
        root = Path(args.data_dir)
        train_batches, _ = (
            _eval_batches(config, args, tok, split="train", max_docs=64) if (root / "train").is_dir() else ([], "")
        )
        if train_batches and batches:
            train_docs = [
                {"id": f"train_{i}", "text": tok.decode(b["input_ids"].tolist())}
                for i, b in enumerate(train_batches[:32])
            ]
            eval_docs = [
                {"id": f"eval_{i}", "text": tok.decode(b["input_ids"].tolist())} for i, b in enumerate(batches[:32])
            ]
            audits["benchmark_leakage"] = audit_benchmark_leakage(train_docs, eval_docs)
        if batches:
            sample_texts = [tok.decode(b["input_ids"].tolist()) for b in batches[:8]]
            audits["multilingual_fertility"] = audit_multilingual_fertility(tok, {"eval": sample_texts})
    return audits


def evaluate(args: Any, *, max_docs: int = 256, run_audits: bool | None = None) -> dict[str, Any]:
    model, config, provenance, protocol = _checkpoint_with_provenance(args.checkpoint)
    tok = _evaluation_tokenizer(args, config, protocol)
    if args.dataset == "shards" and args.data_dir is None:
        raise ValueError("Shard evaluation requires --data-dir")
    eff_max_docs = int(getattr(args, "max_docs", max_docs))
    batches, manifest_digest = _eval_batches(config, args, tok, split="dev", max_docs=eff_max_docs)
    result = {
        "metrics": evaluate_bpb_and_cdf(model, batches),
        "scope": "synthetic diagnostic" if args.dataset == "synthetic" else "development shards",
        "max_docs": eff_max_docs,
        "model_hash": config.fingerprint,
        "checkpoint_sha256": provenance["parent_checkpoint_sha256"],
        "model_sha256": provenance["parent_model_sha256"],
        "protocol_hash": provenance["parent_protocol_hash"],
        "checkpoint_step": provenance["parent_step"],
        "eval_seed": args.seed,
        "training_seed": protocol.get("seed") if protocol else None,
        "data_manifest_fingerprint": manifest_digest,
        "tokenizer_fingerprint": tok.fingerprint,
        "tokenizer_verified": protocol is not None,
        "data_fingerprint": _data_fingerprint(batches),
    }
    if args.dataset != "synthetic" and args.data_dir and (Path(args.data_dir) / "heldout_val").is_dir():
        hv_batches, hv_fp = _eval_batches(config, args, tok, split="heldout_val", max_docs=eff_max_docs)
        if hv_batches:
            result["heldout_val_metrics"] = evaluate_bpb_and_cdf(model, hv_batches)
            result["heldout_val_data_fingerprint"] = _data_fingerprint(hv_batches)
            result["heldout_val_manifest_fingerprint"] = hv_fp

    do_audits = bool(getattr(args, "run_audits", False) if run_audits is None else run_audits)
    if do_audits:
        result["audits"] = _run_shard_and_model_audits(model, config, args, tok, batches)

    trial_successes = getattr(args, "trial_successes", None)
    if trial_successes is not None:
        pass_k = int(getattr(args, "pass_k", 1))
        result["pass_at_k_metrics"] = compute_pass_at_k_and_pass_pow_k(trial_successes, k=pass_k)

    cot_generations = getattr(args, "cot_generations", None)
    if cot_generations is not None:
        result["cot_telemetry"] = compute_cot_telemetry(
            cot_generations,
            eos_token_id=getattr(args, "eos_token_id", None),
            max_new_tokens=getattr(args, "eval_cot_max_tokens", None),
        )

    bmk_history = getattr(args, "benchmark_history", None)
    if isinstance(bmk_history, dict) and "losses" in bmk_history and "scores" in bmk_history:
        result["loss_bmk_spearman_rho"] = compute_loss_bmk_spearman_rho(
            bmk_history["losses"],
            bmk_history["scores"],
        )

    if getattr(args, "probes", False):
        result["probes"] = evaluate_ruler_micro(model, config.vocab_size, config.seq_len, seed=args.seed)
        max_pairs = min(config.seq_len // 2 - 1, (config.vocab_size + 2) // 2 - 2)
        pair_counts = tuple(p for p in (2, 4, 8) if p <= max_pairs)
        if pair_counts:
            result["phonebook"] = evaluate_phonebook(
                model, config.vocab_size, config.seq_len, n_pairs_list=pair_counts, seed=args.seed
            )
        depth = min(8, config.seq_len - 2)
        if depth >= 1:
            result["state_tracking"] = evaluate_state_tracking_nc1(
                model, config.vocab_size, config.seq_len, depth=depth, seed=args.seed
            )
        slope_edges = _dynamic_slope_edges(config.seq_len)
        result["long_ppl_slope"] = evaluate_long_ppl_slope(model, batches, bucket_edges=slope_edges)
        from tinyarch_lab.train import _Utf8ByteAdapter

        diagnostic_tok = None if config.vocab_size < 128 and isinstance(tok, _Utf8ByteAdapter) else tok
        result["mds6"] = run_mds6_diagnostics(model, tokenizer=diagnostic_tok, eval_seed=args.seed)
    if args.output:
        from tinyarch_lab.runtime.tracking import atomic_json

        atomic_json(args.output, result)
    return result


def generate(args: Any) -> dict[str, Any]:
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    from tinyarch_lab.inference.decoding import sample_deterministic_fp64
    from tinyarch_lab.models.registry import build_model, get_preset

    torch.manual_seed(args.seed)
    if args.checkpoint:
        model, config, _, protocol = _checkpoint_with_provenance(args.checkpoint)
    else:
        protocol = None
        config = get_preset(args.preset)
        model = build_model(config).eval()
    if args.tokens:
        ids = [int(value) for value in args.tokens.split(",")]
    else:
        ids = _evaluation_tokenizer(args, config, protocol).encode(args.prompt) or [0]
    if min(ids) < 0 or max(ids) >= config.vocab_size:
        raise ValueError("Prompt tokens exceed model vocabulary; supply --tokens for non-byte vocabularies")
    tokens = torch.tensor([ids], dtype=torch.long)
    generator = torch.Generator().manual_seed(args.seed)
    eos_token_id = getattr(args, "eos_token_id", None)
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            logits = model(tokens[:, -config.seq_len :])["logits"][:, -1]
            token = sample_deterministic_fp64(logits, temperature=args.temperature, generator=generator)
            tokens = torch.cat((tokens, token[:, None]), dim=1)
            if eos_token_id is not None and int(token.item()) == int(eos_token_id):
                break
    generated_only = tokens[0].tolist()[len(ids) :]
    cot_telemetry = compute_cot_telemetry(
        [generated_only],
        eos_token_id=eos_token_id,
        max_new_tokens=args.max_new_tokens,
    )
    result = {
        "tokens": tokens[0].tolist(),
        "generated_tokens": generated_only,
        "cot_telemetry": cot_telemetry,
        "initialized_from": "checkpoint" if args.checkpoint else "random_preset",
    }
    return result
