"""Resumable training entry point with audited compute and explicit runtime selection."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import signal
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack, closing, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch

_TPU_PREEMPTED = 1
_TPU_WALL_BUDGET = 2
_TPU_NONFINITE = 4
_TPU_WRITE_ERROR = 8


def add_train_arguments(parser):
    from tinyarch_lab.cli.train_args import add_train_arguments as _cli_add_train_arguments

    return _cli_add_train_arguments(parser)


def _affine_decay_factor(raw_u: float, raw_end: float, min_ratio: float) -> float:
    h = (raw_u - raw_end) / max(1e-12, 1.0 - raw_end)
    return min_ratio + (1.0 - min_ratio) * min(1.0, max(0.0, h))


def learning_rate(step, steps, peak, warmup=0, schedule="cosine", decay_steps=None, min_lr_ratio=None):
    valid_schedules = (
        "cosine",
        "wsd",
        "wsd_cosine",
        "wsd_linear",
        "wsd_1sqrt",
        "constant",
        "air",
        "variational_wn",
        "reciprocal_wd",
        "adam_elr",
        "scheduleless",
    )
    if schedule not in valid_schedules:
        raise ValueError(f"Unknown lr_schedule {schedule!r}; expected one of {valid_schedules}")
    if decay_steps is not None and (
        isinstance(decay_steps, bool) or not isinstance(decay_steps, int) or decay_steps < 0
    ):
        raise ValueError("decay_steps must be a nonnegative integer")
    default_min = 0.0 if schedule in ("wsd_linear", "scheduleless") else 0.1
    min_ratio = default_min if min_lr_ratio is None else float(min_lr_ratio)
    if not math.isfinite(min_ratio) or not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_lr_ratio must lie in [0, 1]")
    if warmup and step <= warmup:
        return peak * step / warmup
    if schedule == "constant":
        return peak
    if schedule == "scheduleless":
        raw = 1.0 / math.sqrt(1.0 + max(0, step - warmup))
        return peak * max(min_ratio, raw)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, steps - warmup)))
    if schedule == "cosine":
        return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    if schedule == "air":
        # Affine Inverse-square-Root decay (arXiv:2610.40362).
        alpha = 8.0
        return peak * _affine_decay_factor(
            1.0 / math.sqrt(1.0 + alpha * progress), 1.0 / math.sqrt(1.0 + alpha), min_ratio
        )
    if schedule == "variational_wn":
        # Variational weight-norm decay 1 / sqrt(1 + 2 b t) (kexue.fm/12010).
        b = 1.5
        return peak * _affine_decay_factor(
            1.0 / math.sqrt(1.0 + 2.0 * b * progress), 1.0 / math.sqrt(1.0 + 2.0 * b), min_ratio
        )
    if schedule == "reciprocal_wd":
        # Rational reciprocal decay 1 / (1 + lambda t) (kexue.fm/11459).
        lam = 9.0
        return peak * _affine_decay_factor(1.0 / (1.0 + lam * progress), 1.0 / (1.0 + lam), min_ratio)
    if schedule == "adam_elr":
        # ELR-matched schedule (1 - p) / sqrt(1 - c0 * exp(-c1 * p)) (kexue.fm/11985).
        c0, c1 = 0.9, 4.0
        h = (1.0 - progress) * math.sqrt((1.0 - c0) / (1.0 - c0 * math.exp(-c1 * progress)))
        return peak * (min_ratio + (1.0 - min_ratio) * min(1.0, max(0.0, h)))
    if decay_steps is None:
        decay_progress = min(1.0, max(0.0, (progress - 0.8) / 0.2))
    elif decay_steps == 0:
        decay_progress = 0.0
    else:
        decay_start = max(warmup, steps - decay_steps)
        decay_progress = (
            0.0 if step <= decay_start else min(1.0, max(0.0, (step - decay_start) / max(1, steps - decay_start)))
        )
    if schedule in ("wsd", "wsd_cosine"):
        factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    elif schedule == "wsd_linear":
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - decay_progress)
    else:  # wsd_1sqrt
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(decay_progress))
    return peak * factor


def _resolve_binary_dtype(args) -> str:
    explicit = getattr(args, "binary_dtype", None)
    if explicit is not None:
        return str(explicit)
    data_dir = getattr(args, "data_dir", None)
    if data_dir is not None:
        manifest_path = Path(data_dir) / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                dtype = manifest.get("dtype")
                if dtype in ("uint16", "uint32"):
                    return str(dtype)
            except Exception:
                pass
    return "uint16"


def _resolve_data_mix(
    mix_path: Path,
    data_dir: Path | None,
    seq_len: int,
    seed: int,
    rank: int,
    world_size: int,
    *,
    tokenizer=None,
    binary_dtype: str = "uint16",
    pack_mode: str = "concat",
):
    from tinyarch_lab.data.pipeline import ShardDataset, WeightedMixtureDataset

    mix_path = Path(mix_path).resolve()
    data_dir = Path(data_dir).resolve() if data_dir is not None else None
    raw = json.loads(mix_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("data-mix JSON must be a nonempty mapping")
    suffixes = (".txt", ".bin", ".jsonl", ".parquet")

    def _collect_shards(spec_item, domain_name):
        if isinstance(spec_item, (str, Path)):
            candidates = [Path(spec_item)]
        elif isinstance(spec_item, list):
            candidates = [Path(p) for p in spec_item]
        else:
            raise ValueError(f"Invalid shard specification for domain {domain_name!r}")
        resolved = []
        for cand in candidates:
            if not cand.is_absolute():
                near_mix = mix_path.parent / cand
                near_data = (Path(data_dir) / cand) if data_dir is not None else near_mix
                cand = near_mix if near_mix.exists() else near_data
            if cand.is_dir():
                resolved.extend(sorted(p for p in cand.glob("*") if p.suffix.lower() in suffixes))
            else:
                resolved.append(cand)
        if not resolved:
            raise ValueError(f"Domain {domain_name!r} resolved to zero shard files")
        return resolved

    domains = {}
    for domain, entry in raw.items():
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            weight = float(entry)
            if data_dir is None:
                cand = mix_path.parent / domain
            else:
                train_sub = Path(data_dir) / "train" / domain
                cand = train_sub if train_sub.exists() else Path(data_dir) / domain
            shards = _collect_shards(cand, domain)
        elif isinstance(entry, dict):
            if "weight" not in entry:
                raise ValueError(f"Domain {domain!r} entry requires weight")
            weight = float(entry["weight"])
            source = entry.get("shards", entry.get("paths", entry.get("files", entry.get("path", entry.get("dir")))))
            if source is None:
                raise ValueError(f"Domain {domain!r} entry requires shards/paths")
            shards = _collect_shards(source, domain)
        else:
            raise ValueError(f"Invalid entry for domain {domain!r} in data-mix")
        domains[domain] = (
            ShardDataset(shards, tokenizer=tokenizer, binary_dtype=binary_dtype, rank=rank, world_size=world_size),
            weight,
        )
    if data_dir is not None:
        from tinyarch_lab.data.pipeline import SplitManager

        manifests = {
            name: [p for p in (data_dir / name).glob("*") if p.suffix.lower() in suffixes]
            for name in ("dev", "heldout_val")
        }
        manifests["train"] = [path for source, _ in domains.values() for path in source.shards]
        SplitManager(manifests)
    wmd_kwargs: dict[str, Any] = {"seq_len": seq_len, "seed": seed}
    if (
        pack_mode == "varlen"
        and "preserve_doc_boundaries" in inspect.signature(WeightedMixtureDataset.__init__).parameters
    ):
        wmd_kwargs["preserve_doc_boundaries"] = True
    return WeightedMixtureDataset(domains, **wmd_kwargs)


class _Utf8ByteAdapter:
    """Encode text shards to UTF-8 bytes and fail loudly on vocabulary overflow."""

    def __init__(self, vocab_size: int | None = None):
        self.vocab_size = vocab_size
        self.sha256_fingerprint = hashlib.sha256(f"tinyarch-lab-utf8-adapter:{vocab_size}".encode()).hexdigest()
        self.fingerprint = self.sha256_fingerprint

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        if self.vocab_size is not None and any(t >= self.vocab_size for t in ids):
            raise ValueError(f"UTF-8 byte token exceeds model vocab_size={self.vocab_size}")
        return ids

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        raw = bytes(int(t) for t in ids if 0 <= int(t) < 256)
        return raw.decode("utf-8", errors="replace")

    def bytes_per_token(self, token_ids):
        if isinstance(token_ids, int):
            return 1 if 0 <= token_ids < 256 else 0
        return [1 if 0 <= int(t) < 256 else 0 for t in token_ids]


class _JsonVocabTokenizer:
    """Lightweight deterministic JSON vocabulary adapter with exact UTF-8 byte lengths."""

    def __init__(self, path: Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"Tokenizer JSON {path} must be a nonempty object")
        vocab = raw.get("vocab", raw.get("token_to_id", raw))
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError(f"Tokenizer JSON {path} lacks a valid vocab mapping")
        self.token_to_id = {str(k): int(v) for k, v in vocab.items()}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        if any(v < 0 for v in self.token_to_id.values()):
            raise ValueError("Tokenizer JSON token IDs must be nonnegative")
        self.vocab_size = max(self.token_to_id.values()) + 1
        specials = raw.get("special_tokens", ())
        special_ids = {self.token_to_id[s] for s in specials if s in self.token_to_id}
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            if raw.get(key) is not None:
                special_ids.add(int(raw[key]))
        self._special_ids = frozenset(special_ids)
        self.eos_id = raw.get("eos_token_id")
        self.unk_id = raw.get("unk_token_id", self.token_to_id.get("<unk>"))
        self._sorted_tokens = sorted(
            (tok for tok in self.token_to_id if self.token_to_id[tok] not in self._special_ids and tok),
            key=len,
            reverse=True,
        )
        canonical = json.dumps(
            {"vocab": sorted(self.token_to_id.items()), "specials": sorted(self._special_ids)}, sort_keys=True
        )
        self.sha256_fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.fingerprint = self.sha256_fingerprint

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        idx = 0
        n = len(text)
        while idx < n:
            matched = None
            for tok in self._sorted_tokens:
                if text.startswith(tok, idx):
                    matched = tok
                    break
            if matched is not None:
                ids.append(self.token_to_id[matched])
                idx += len(matched)
            elif self.unk_id is not None:
                ids.append(int(self.unk_id))
                idx += 1
            else:
                raise ValueError(f"Character {text[idx]!r} cannot be encoded by JSON tokenizer")
        return ids

    def decode(self, token_ids, *, skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        for tid in token_ids:
            tid_i = int(tid)
            if tid_i not in self.id_to_token:
                raise ValueError(f"Invalid token ID {tid_i} for JSON tokenizer")
            if skip_special_tokens and tid_i in self._special_ids:
                continue
            pieces.append(self.id_to_token[tid_i])
        return "".join(pieces)

    def bytes_per_token(self, token_ids):
        def _len_one(tid: int) -> int:
            tid_i = int(tid)
            if tid_i not in self.id_to_token:
                raise ValueError(f"Invalid token ID {tid_i} for JSON tokenizer")
            if tid_i in self._special_ids:
                return 0
            return len(self.id_to_token[tid_i].encode("utf-8"))

        if isinstance(token_ids, int):
            return _len_one(token_ids)
        return [_len_one(t) for t in token_ids]


def _resolve_tokenizer(spec: str | None, config):
    from tinyarch_lab.data.tokenizer import ByteTokenizer, _HFTokenizerWrapper, load_tokenizer

    raw = "byte" if spec is None else str(spec).strip()
    if raw == "byte":
        return ByteTokenizer() if config.vocab_size == 259 else _Utf8ByteAdapter(vocab_size=config.vocab_size)
    if raw.startswith("tiktoken:"):
        tok = load_tokenizer("tiktoken", raw.split(":", 1)[1])
    elif raw.startswith("hf:"):
        tok = load_tokenizer("hf", raw.split(":", 1)[1])
    else:
        path_str = raw.split(":", 1)[1] if raw.startswith("json:") else raw
        path = Path(path_str)
        if not path.is_file():
            raise ValueError(f"Unknown tokenizer specification or missing file: {raw!r}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "model" in data and "added_tokens" in data:
            try:
                from transformers import PreTrainedTokenizerFast

                tok = _HFTokenizerWrapper(PreTrainedTokenizerFast(tokenizer_file=str(path)))
            except ImportError as exc:
                raise ImportError("HF tokenizer.json requires optional package 'transformers'") from exc
        else:
            tok = _JsonVocabTokenizer(path)
    tok_vocab = getattr(tok, "vocab_size", None)
    if isinstance(tok_vocab, int) and tok_vocab > config.vocab_size:
        raise ValueError(f"Tokenizer vocab_size ({tok_vocab}) exceeds model vocab_size ({config.vocab_size})")
    return tok


def _split_shards(root, name):
    """Use the prepared split inventory when available."""
    suffixes = {".txt", ".bin", ".jsonl", ".parquet"}
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        from tinyarch_lab.diagnostics.history import parse_object

        manifest = parse_object(manifest_path.read_bytes())
        if manifest.get("schema") == "tinyarch-lab-data-manifest-v1" and "splits" in manifest:
            paths = []
            for row in manifest["splits"][name]:
                relative = Path(row["path"] if isinstance(row, dict) else row)
                path = root / relative
                if (
                    relative.parent != Path(name)
                    or path.suffix.lower() not in suffixes
                    or path.is_symlink()
                    or not path.is_file()
                ):
                    raise ValueError(f"Invalid shard in {name} manifest")
                paths.append(path)
            if not paths or len(paths) != len(set(paths)):
                raise ValueError(f"Empty or duplicate shard inventory in {name} manifest")
            return sorted(paths)
    return sorted(p for p in (root / name).glob("*") if p.suffix.lower() in suffixes)


class TrainingStream:
    """Persist both document cursor and unconsumed tokens for exact replay."""

    def __init__(self, config, args, rank=0, world_size=1):
        self.config, self.args = config, args
        self.rank, self.world_size = int(rank), int(world_size)
        self.doc_buffer: list[list[int]] = []
        self._np_chunks = []
        self._np_len = 0
        self.dataset = None
        self.generator = torch.Generator().manual_seed(args.seed + rank)
        self.tokenizer = _resolve_tokenizer(getattr(args, "tokenizer", "byte"), config)
        binary_dtype = _resolve_binary_dtype(args)
        data_mix = getattr(args, "data_mix", None)
        pack_mode = getattr(args, "pack_mode", "concat")
        if data_mix is not None:
            self.dataset = _resolve_data_mix(
                data_mix,
                getattr(args, "data_dir", None),
                config.seq_len,
                args.seed + rank,
                rank,
                world_size,
                tokenizer=self.tokenizer,
                binary_dtype=binary_dtype,
                pack_mode=pack_mode,
            )
            self.iterator = iter(self.dataset)
        elif args.dataset == "shards":
            from tinyarch_lab.data.pipeline import ShardDataset, SplitManager

            root = Path(args.data_dir)
            manifests = {name: _split_shards(root, name) for name in SplitManager.names}
            self.splits = SplitManager(manifests)
            self.dataset = ShardDataset(
                self.splits["train"],
                tokenizer=self.tokenizer,
                binary_dtype=binary_dtype,
                rank=rank,
                world_size=world_size,
                return_numpy=(pack_mode == "concat"),
            )
            self.iterator = iter(self.dataset)

    def _next_nonempty_doc(self, *, skip_eos=None) -> list[int]:
        if self.doc_buffer:
            return self.doc_buffer.pop(0)
        if self.dataset is None:
            length = self.config.seq_len
            low = min(length, max(2, length // 2))
            doc_len = int(torch.randint(low, length + 2, (1,), generator=self.generator).item())
            tokens_list: list[int] = torch.randint(
                self.config.vocab_size, (doc_len,), generator=self.generator
            ).tolist()
            return tokens_list
        empty = 0
        # A weighted mixture cycles forever. Two epoch boundaries per domain
        # ensure we have seen one complete pass regardless of its initial cursor.
        start_epochs = dict(getattr(self.dataset, "epochs_by_domain", {}))
        while True:
            try:
                record = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.dataset)
                empty += 1
                if empty > 1:
                    raise ValueError("Training rank has no usable shard records") from None
                continue
            if len(record) > 0 and not (len(record) == 1 and record[0] == skip_eos):
                min_tok = int(record.min()) if hasattr(record, "min") else min(record)
                max_tok = int(record.max()) if hasattr(record, "max") else max(record)
                if min_tok < 0 or max_tok >= self.config.vocab_size:
                    raise ValueError("Shard token ID exceeds model vocabulary")
                return record.tolist() if hasattr(record, "tolist") else list(record)
            if start_epochs and all(
                self.dataset.epochs_by_domain[name] >= epoch + 2 for name, epoch in start_epochs.items()
            ):
                raise ValueError("Training mixture has no usable varlen transitions")

    def batch(self):
        b, length = self.args.batch_size, self.config.seq_len
        pack_mode = getattr(self.args, "pack_mode", "concat")
        if pack_mode == "varlen":
            from tinyarch_lab.data.pipeline import pack_sequences_varlen

            eos_id = getattr(self.args, "eos_id", None)
            if eos_id is None:
                eos_id = getattr(self.tokenizer, "eos_id", None) or 0
            doc_mask_ratio = getattr(self.args, "doc_mask_ratio", 0.0)
            cap = max(1, b * length)
            docs: list[list[int]] = []
            append_eos = []
            total_pairs = 0
            while total_pairs < cap:
                doc = self._next_nonempty_doc(skip_eos=eos_id)
                pairs = len(doc) - 1 if doc[-1] == eos_id else len(doc)
                if pairs <= 0:
                    continue
                if total_pairs + pairs <= cap:
                    docs.append(doc)
                    append_eos.append(True)
                    total_pairs += pairs
                elif not docs:
                    docs.append(doc[: cap + 1])
                    append_eos.append(False)
                    self.doc_buffer.insert(0, doc[cap:])
                    total_pairs += cap
                else:
                    self.doc_buffer.insert(0, doc)
                    break
            packed = pack_sequences_varlen(docs, length, eos_id, doc_mask_ratio=doc_mask_ratio, append_eos=append_eos)
            if packed["input_ids"].numel() == 0:
                raise ValueError("Training rank has no usable varlen transitions")
            return packed["input_ids"].unsqueeze(0), packed["targets"].unsqueeze(0), packed["cu_seqlens"]

        if self.dataset is None:
            tokens = torch.randint(self.config.vocab_size, (b, length + 1), generator=self.generator)
        else:
            import numpy as np

            needed = b * (length + 1)
            empty = 0
            while self._np_len < needed:
                try:
                    record = next(self.iterator)
                except StopIteration:
                    self.iterator = iter(self.dataset)
                    empty += 1
                    if empty > 1:
                        raise ValueError("Training rank has no usable shard records") from None
                    continue
                arr = record if isinstance(record, np.ndarray) else np.asarray(record, dtype=np.int64)
                if arr.size > 0:
                    empty = 0
                    self._np_chunks.append(arr)
                    self._np_len += int(arr.size)
            if len(self._np_chunks) == 1:
                full = self._np_chunks[0]
                batch_np = full[:needed]
                rem = full[needed:]
                self._np_chunks = [rem] if rem.size > 0 else []
                self._np_len = int(rem.size)
            else:
                parts = []
                rem_need = needed
                new_chunks = []
                idx = 0
                while rem_need > 0 and idx < len(self._np_chunks):
                    c = self._np_chunks[idx]
                    if c.size <= rem_need:
                        parts.append(c)
                        rem_need -= int(c.size)
                        idx += 1
                    else:
                        parts.append(c[:rem_need])
                        rem = c[rem_need:]
                        if rem.size > 0:
                            new_chunks.append(rem)
                        rem_need = 0
                        idx += 1
                if idx < len(self._np_chunks):
                    new_chunks.extend(self._np_chunks[idx:])
                batch_np = parts[0] if len(parts) == 1 else np.concatenate(parts)
                self._np_chunks = new_chunks
                self._np_len -= needed
            if int(batch_np.min()) < 0 or int(batch_np.max()) >= self.config.vocab_size:
                raise ValueError("Shard token ID exceeds model vocabulary")
            tokens = torch.from_numpy(np.ascontiguousarray(batch_np.reshape(b, length + 1))).clone()
        return tokens[:, :-1], tokens[:, 1:]

    @property
    def buffer(self):
        if not self._np_chunks:
            return []
        import numpy as np

        flat = self._np_chunks[0] if len(self._np_chunks) == 1 else np.concatenate(self._np_chunks)
        return flat.tolist()

    @buffer.setter
    def buffer(self, value):
        import numpy as np

        arr = np.asarray(list(value), dtype=np.int64)
        self._np_chunks = [arr] if arr.size > 0 else []
        self._np_len = int(arr.size)

    @staticmethod
    def _pack_token_tensor(values) -> torch.Tensor:
        import numpy as np

        if isinstance(values, np.ndarray):
            arr = values
        elif not values:
            return torch.empty(0, dtype=torch.int32)
        else:
            arr = np.asarray(values, dtype=np.int64)
        if arr.size == 0:
            return torch.empty(0, dtype=torch.int32)
        min_v = int(arr.min())
        max_v = int(arr.max())
        if -2147483648 <= min_v and max_v <= 2147483647:
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int32)).clone()
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64)).clone()

    def state_dict(self):
        import numpy as np

        if not self._np_chunks:
            buf_tensor = torch.empty(0, dtype=torch.int32)
        else:
            flat = self._np_chunks[0] if len(self._np_chunks) == 1 else np.concatenate(self._np_chunks)
            buf_tensor = self._pack_token_tensor(flat)
        if self.doc_buffer:
            doc_lengths = torch.tensor([len(d) for d in self.doc_buffer], dtype=torch.int32)
            flat_docs = [tok for doc in self.doc_buffer for tok in doc]
            doc_tokens = self._pack_token_tensor(flat_docs)
        else:
            doc_lengths = torch.empty(0, dtype=torch.int32)
            doc_tokens = torch.empty(0, dtype=torch.int32)
        return {
            "state_format": "tensor_v2",
            "buffer_tensor": buf_tensor,
            "doc_buffer_tokens": doc_tokens,
            "doc_buffer_lengths": doc_lengths,
            "generator": self.generator.get_state(),
            "rank": self.rank,
            "world_size": self.world_size,
            "dataset": self.dataset.state_dict() if self.dataset is not None else None,
        }

    def load_state_dict(self, state):
        if "rank" in state and int(state["rank"]) != self.rank:
            raise ValueError(f"TrainingStream rank mismatch: checkpoint rank {state['rank']} != {self.rank}")
        if "world_size" in state and int(state["world_size"]) != self.world_size:
            raise ValueError(
                f"TrainingStream world_size mismatch: checkpoint world_size {state['world_size']} != {self.world_size}"
            )
        if "buffer_tensor" in state:
            import numpy as np

            buf_t = state["buffer_tensor"]
            arr = (
                buf_t.detach().cpu().numpy().astype(np.int64, copy=False)
                if buf_t.numel() > 0
                else np.empty(0, dtype=np.int64)
            )
            self._np_chunks = [arr.copy()] if arr.size > 0 else []
            self._np_len = int(arr.size)
        else:
            self.buffer = state["buffer"]
        if "doc_buffer_tokens" in state and "doc_buffer_lengths" in state:
            toks_list = state["doc_buffer_tokens"].detach().cpu().tolist()
            lens_list = state["doc_buffer_lengths"].detach().cpu().tolist()
            docs = []
            offset = 0
            for length in lens_list:
                end = offset + int(length)
                docs.append(toks_list[offset:end])
                offset = end
            self.doc_buffer = docs
        else:
            self.doc_buffer = [list(d) for d in state.get("doc_buffer", ())]
        self.generator.set_state(state["generator"])
        if self.dataset is not None:
            self.dataset.load_state_dict(state["dataset"])
            self.iterator = iter(self.dataset)


def _utf8_target_bytes(tokenizer, target_ids: list[int]) -> int:
    """Compute true UTF-8 byte length for target token IDs under arbitrary tokenizers."""
    if hasattr(tokenizer, "decode"):
        try:
            decoded = tokenizer.decode(target_ids, skip_special_tokens=True)
        except TypeError:
            decoded = tokenizer.decode(target_ids)
        if "\ufffd" not in decoded:
            return len(decoded.encode("utf-8"))
    if hasattr(tokenizer, "bytes_per_token"):
        lengths = tokenizer.bytes_per_token(target_ids)
        return int(sum(int(v) for v in lengths))
    return len(target_ids)


def _validation_batches(config, args):
    data_dir = getattr(args, "data_dir", None)
    if args.dataset == "synthetic" and getattr(args, "data_mix", None) is None:
        generator = torch.Generator().manual_seed(args.seed + 10000)
        # Synthetic symbols represent one byte each, explicitly for this diagnostic.
        return [
            {
                "input_ids": torch.randint(
                    config.vocab_size, (args.batch_size, config.seq_len + 1), generator=generator
                ),
                "num_bytes": args.batch_size * config.seq_len,
            }
        ]
    from tinyarch_lab.data.pipeline import ShardDataset
    from tinyarch_lab.data.tokenizer import ByteTokenizer

    if data_dir is None:
        raise ValueError("Shard training requires a real dev split")
    paths = _split_shards(Path(data_dir), "dev")
    tokenizer = _resolve_tokenizer(getattr(args, "tokenizer", "byte"), config)
    binary_dtype = _resolve_binary_dtype(args)
    if isinstance(tokenizer, ByteTokenizer):
        return [
            {"input_ids": torch.as_tensor(doc[: config.seq_len + 1], dtype=torch.long).clone(), "tokenizer": tokenizer}
            for doc in itertools.islice(
                ShardDataset(paths, tokenizer=tokenizer, binary_dtype=binary_dtype, return_numpy=True), 32
            )
            if len(doc) > 1
        ]
    batches = []
    for doc in itertools.islice(
        ShardDataset(paths, tokenizer=tokenizer, binary_dtype=binary_dtype, return_numpy=True), 32
    ):
        if len(doc) > 1:
            seq = [int(t) for t in doc[: config.seq_len + 1]]
            if min(seq) < 0 or max(seq) >= config.vocab_size:
                raise ValueError("Validation token ID exceeds model vocabulary")
            num_bytes = _utf8_target_bytes(tokenizer, seq[1:])
            batches.append({"input_ids": torch.tensor(seq, dtype=torch.long), "num_bytes": num_bytes})
    return batches


def _validate_fsdp2_optimizer(optimizer) -> None:
    """Fail fast when an optimizer uses proxy parameters, SVD, or non-parameter-shaped state."""
    from tinyarch_lab.optim.optimizers import (
        SOAP,
        SSO,
        Dion,
        Echelon,
        GaLoreOptimizer,
        HybridOptimizer,
        Muon,
        MuonR,
        Pion,
        PolarAdamW,
        PSGDKron,
        ScheduledMuon,
        Shampoo,
        StreamingMuon,
        TransportMuon,
        _GroupedMatrixOptimizer,
    )

    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    unsupported = (
        _GroupedMatrixOptimizer,
        PSGDKron,
        Shampoo,
        SOAP,
        StreamingMuon,
        GaLoreOptimizer,
        Pion,
        MuonR,
        TransportMuon,
        Dion,
        SSO,
        Echelon,
        PolarAdamW,
        ScheduledMuon,
    )
    for child in children:
        if isinstance(child, unsupported):
            raise NotImplementedError(
                f"FSDP2 checkpointing does not support {type(child).__name__} "
                "(grouped proxy, SVD, or non-parameter-shaped Kronecker/subspace state)"
            )
        if isinstance(child, Muon) and (
            getattr(child, "row_norm", False)
            or any(group.get("row_norm", False) for group in getattr(child, "param_groups", ()))
        ):
            raise NotImplementedError(
                "FSDP2 checkpointing does not support NorMuon (Muon with row_norm=True) "
                "(non-parameter-shaped (M, 1) row_second_moment state)"
            )


def _fsdp_state_options(*, full_state_dict: bool, cpu_offload: bool, broadcast_from_rank0: bool = False):
    from torch.distributed.checkpoint.state_dict import StateDictOptions

    fields = getattr(StateDictOptions, "__dataclass_fields__", {})
    kwargs: dict[str, Any] = {"full_state_dict": full_state_dict, "cpu_offload": cpu_offload}
    if "broadcast_from_rank0" in fields and full_state_dict and broadcast_from_rank0:
        kwargs["broadcast_from_rank0"] = True
    if "rank0_only" in fields and full_state_dict and not broadcast_from_rank0:
        kwargs["rank0_only"] = True
    return StateDictOptions(**kwargs)


def _has_dcp_io() -> bool:
    try:
        import torch.distributed.checkpoint as dcp

        return callable(getattr(dcp, "save", None)) and callable(getattr(dcp, "load", None))
    except ImportError:
        return False


def _capture_fp32_state_fields(model, sub, sub_state) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    """Extract floating-point state tensors from an optimizer checkpoint before DCP loading."""
    if not isinstance(sub_state, dict) or "state" not in sub_state:
        return []
    raw_state = sub_state.get("state", {})
    if not isinstance(raw_state, dict):
        return []
    fqn_to_param = {name: p for name, p in model.named_parameters()}
    captured: dict[int, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}

    def _record(p: torch.Tensor, entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        fields = {
            str(k): v.detach().clone()
            for k, v in entry.items()
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        }
        if fields:
            captured[id(p)] = (p, fields)

    for key, entry in raw_state.items():
        if isinstance(key, str) and key in fqn_to_param:
            _record(fqn_to_param[key], entry)
    for live_group, saved_group in zip(sub.param_groups, sub_state.get("param_groups", ())):
        for p, pid in zip(live_group.get("params", ()), saved_group.get("params", ())):
            if pid in raw_state:
                _record(p, raw_state[pid])
    return list(captured.values())


def _restore_fp32_state_fields(sub, captured: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> None:
    """Restore FP32 state tensor dtypes if set_optimizer_state_dict downcast them."""
    from tinyarch_lab.optim.optimizers import _FP32StateOptimizer

    for p, fields in captured:
        live_entry = sub.state.get(p)
        if not isinstance(live_entry, dict):
            continue
        for key, saved_val in fields.items():
            if key not in live_entry or not isinstance(live_entry[key], torch.Tensor):
                continue
            live_val = live_entry[key]
            target_dtype = torch.float32 if saved_val.dtype in (torch.float16, torch.bfloat16) else saved_val.dtype
            if live_val.dtype != target_dtype:
                if hasattr(live_val, "device_mesh"):
                    from torch.distributed.tensor import DTensor

                    if hasattr(saved_val, "device_mesh"):
                        local_dev = live_val.to_local().device
                        local = saved_val.to_local().to(device=local_dev, dtype=target_dtype)
                    else:
                        local = live_val.to_local().to(dtype=target_dtype)
                    live_entry[key] = DTensor.from_local(local, live_val.device_mesh, live_val.placements)
                else:
                    target_device = p.device if key == "radius" else live_val.device
                    live_entry[key] = saved_val.to(device=target_device, dtype=target_dtype)
    if isinstance(sub, _FP32StateOptimizer):
        for live_entry in sub.state.values():
            if not isinstance(live_entry, dict):
                continue
            for key, live_val in list(live_entry.items()):
                if (
                    isinstance(live_val, torch.Tensor)
                    and live_val.is_floating_point()
                    and live_val.dtype != torch.float32
                ):
                    if hasattr(live_val, "device_mesh"):
                        from torch.distributed.tensor import DTensor

                        local = live_val.to_local().to(dtype=torch.float32)
                        live_entry[key] = DTensor.from_local(local, live_val.device_mesh, live_val.placements)
                    else:
                        live_entry[key] = live_val.to(dtype=torch.float32)


class _CheckpointState:
    """Materialize portable or sharded state; FSDP collectives execute on every rank."""

    def __init__(self, model, optimizer=None, *, fsdp=False, full_state_dict=False):
        self.model, self.optimizer, self.fsdp = model, optimizer, fsdp
        self.full_state_dict = bool(full_state_dict)

    def state_dict(self):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_optimizer_state_dict

            from tinyarch_lab.optim.optimizers import HybridOptimizer, MuonClip

            options = _fsdp_state_options(full_state_dict=self.full_state_dict, cpu_offload=self.full_state_dict)
            if self.optimizer is None:
                state = get_model_state_dict(self.model, options=options)
            else:
                _validate_fsdp2_optimizer(self.optimizer)
                if isinstance(self.optimizer, HybridOptimizer):
                    state = {
                        "version": 1,
                        "optimizers": [
                            get_optimizer_state_dict(self.model, sub, options=options)
                            for sub in self.optimizer.optimizers
                        ],
                        "types": [type(sub).__name__ for sub in self.optimizer.optimizers],
                    }
                    if isinstance(self.optimizer, MuonClip):
                        state["qk_clip_tau"] = self.optimizer.tau
                else:
                    state = get_optimizer_state_dict(self.model, self.optimizer, options=options)
            return _cpu_state(state) if self.full_state_dict else state
        state = (self.optimizer or self.model).state_dict()
        return _cpu_state(state)

    def load_state_dict(self, state):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import set_model_state_dict, set_optimizer_state_dict

            options = _fsdp_state_options(
                full_state_dict=self.full_state_dict,
                cpu_offload=self.full_state_dict,
                broadcast_from_rank0=self.full_state_dict,
            )
            if self.optimizer is None:
                set_model_state_dict(self.model, state, options=options)
            else:
                self._load_fsdp_optimizer_state(state, options, set_optimizer_state_dict=set_optimizer_state_dict)
        else:
            if (
                self.optimizer is not None
                and isinstance(state, dict)
                and "param_groups" in state
                and len(state["param_groups"]) == 1
                and len(self.optimizer.param_groups) > 1
            ):
                # Older checkpoints stored model-order parameters in one AdamW group.
                old_group = state["param_groups"][0]
                parameters = list(self.model.parameters())
                if len(old_group["params"]) != len(parameters):
                    raise ValueError("Legacy optimizer parameter count mismatch")
                old_ids = {id(p): key for p, key in zip(parameters, old_group["params"])}
                current = self.optimizer.state_dict()
                migrated: dict[str, Any] = {"state": {}, "param_groups": []}
                for live, saved in zip(self.optimizer.param_groups, current["param_groups"]):
                    group = {**old_group, **saved}
                    for key in ("lr", "betas", "eps", "amsgrad"):
                        if key in old_group:
                            group[key] = old_group[key]
                    migrated["param_groups"].append(group)
                    for p, key in zip(live["params"], saved["params"]):
                        if old_ids[id(p)] in state["state"]:
                            migrated["state"][key] = state["state"][old_ids[id(p)]]
                state = migrated
            (self.optimizer or self.model).load_state_dict(state)

    def _load_fsdp_optimizer_state(self, state, options, *, set_optimizer_state_dict=None, trainer_state=None) -> None:
        if set_optimizer_state_dict is None:
            from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict as _set_opt_sd

            set_optimizer_state_dict = _set_opt_sd
        from tinyarch_lab.optim.optimizers import HybridOptimizer, MuonClip

        _validate_fsdp2_optimizer(self.optimizer)
        if isinstance(self.optimizer, HybridOptimizer):
            states = state["optimizers"] if isinstance(state, dict) and "optimizers" in state else []
            expected_types = [type(sub).__name__ for sub in self.optimizer.optimizers]
            saved_types = state.get("types") if isinstance(state, dict) else None
            if saved_types is None and isinstance(trainer_state, dict):
                saved_types = trainer_state.get("optimizer_types")
            if not states and isinstance(state, dict):
                if state:
                    states = [state.get(f"opt_{i}") for i in range(len(self.optimizer.optimizers))]
                else:
                    states = [{} for _ in self.optimizer.optimizers]
            if len(states) != len(self.optimizer.optimizers) or (
                saved_types is not None and saved_types != expected_types
            ):
                raise ValueError("Hybrid optimizer checkpoint layout mismatch")
            tau = None
            if isinstance(self.optimizer, MuonClip):
                tau_src = state.get("qk_clip_tau") if isinstance(state, dict) else None
                if tau_src is None and isinstance(trainer_state, dict):
                    tau_src = trainer_state.get("qk_clip_tau")
                tau = self.optimizer.tau if tau_src is None else tau_src
                if not math.isfinite(tau) or tau <= 0:
                    raise ValueError("Invalid clipping threshold in checkpoint")
            for sub, sub_state in zip(self.optimizer.optimizers, states):
                self._load_fsdp_sub_optimizer(sub, sub_state, set_optimizer_state_dict, options)
            if isinstance(self.optimizer, MuonClip) and tau is not None:
                self.optimizer.tau = float(tau)
                self.optimizer._bounds.clear()
        else:
            self._load_fsdp_sub_optimizer(self.optimizer, state, set_optimizer_state_dict, options)

    def _load_fsdp_sub_optimizer(self, sub, sub_state, set_optimizer_state_dict, options) -> None:
        if isinstance(sub_state, dict) and "state" in sub_state:
            # DCP's FQN-to-parameter mapping expects an entry even for unused parameters.
            for group in sub_state.get("param_groups", ()):
                for name in group.get("params", ()):
                    sub_state["state"].setdefault(name, {})
        captured = _capture_fp32_state_fields(self.model, sub, sub_state) if isinstance(sub_state, dict) else []
        has_dtensor = any(hasattr(p, "device_mesh") for group in sub.param_groups for p in group.get("params", ()))
        # Optimizers that pre-populate only "radius" at __init__ would otherwise short-circuit
        # PyTorch DCP's _init_optim_state before DTensor state shards are materialized.
        if (
            has_dtensor
            and sub.state
            and not any(
                k in entry
                for entry in sub.state.values()
                if isinstance(entry, dict)
                for k in ("step", "momentum_buffer", "exp_avg", "exp_avg_sq")
            )
        ):
            sub.state.clear()
        set_optimizer_state_dict(self.model, sub, sub_state, options=options)
        _restore_fp32_state_fields(sub, captured)


def _save_fsdp2_checkpoint(
    base,
    optimizer,
    *,
    shared_ckpt_dir: Path,
    rank_ckpt_dir: Path,
    ckpt_state: dict[str, Any],
    stream,
    compatibility: dict[str, Any],
    rank: int,
) -> None:
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_optimizer_state_dict

    from tinyarch_lab.optim.optimizers import HybridOptimizer, MuonClip
    from tinyarch_lab.runtime.checkpoint import _save_tensor, _signature, save_fsdp2_rank_checkpoint

    _validate_fsdp2_optimizer(optimizer)
    error: list[str | None] = [None]
    if rank == 0:
        try:
            from tinyarch_lab.runtime.tracking import atomic_json

            shared_ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
            if shared_ckpt_dir.exists():
                raise FileExistsError(shared_ckpt_dir.name)
            with tempfile.TemporaryDirectory(prefix=".fsdp2-", dir=shared_ckpt_dir.parent) as pending:
                stage = Path(pending)
                atomic_json(stage / ".pending.json", {**compatibility, "step": ckpt_state["step"]})
                stage.rename(shared_ckpt_dir)
        except (OSError, ValueError) as exc:
            error[0] = str(exc)
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise FileExistsError(f"Cannot create shared FSDP2 checkpoint: {error[0]}")
    state_meta = dict(ckpt_state)
    if isinstance(optimizer, HybridOptimizer):
        state_meta["optimizer_types"] = [type(sub).__name__ for sub in optimizer.optimizers]
        if isinstance(optimizer, MuonClip):
            state_meta["qk_clip_tau"] = float(optimizer.tau)

    if _has_dcp_io():
        import torch.distributed.checkpoint as dcp

        sharded_opts = _fsdp_state_options(full_state_dict=False, cpu_offload=False)
        model_sd = get_model_state_dict(base, options=sharded_opts)
        if isinstance(optimizer, HybridOptimizer):
            opt_sd: Any = {
                f"opt_{i}": get_optimizer_state_dict(base, sub, options=sharded_opts)
                for i, sub in enumerate(optimizer.optimizers)
            }
        else:
            opt_sd = get_optimizer_state_dict(base, optimizer, options=sharded_opts)
        dcp_dir = shared_ckpt_dir / "dcp"
        dcp_dir.mkdir(parents=True, exist_ok=True)
        dcp.save({"model": model_sd, "optimizer": opt_sd}, checkpoint_id=str(dcp_dir))
        save_fsdp2_rank_checkpoint(
            rank_ckpt_dir,
            state_meta,
            format_name="fsdp2_dcp",
            shared_dir=dcp_dir,
            data_stream=stream,
            **compatibility,
        )
        return

    full_opts = _fsdp_state_options(full_state_dict=True, cpu_offload=True)
    model_sd = get_model_state_dict(base, options=full_opts)
    if isinstance(optimizer, HybridOptimizer):
        opt_sd = {
            "version": 1,
            "optimizers": [get_optimizer_state_dict(base, sub, options=full_opts) for sub in optimizer.optimizers],
            "types": [type(sub).__name__ for sub in optimizer.optimizers],
        }
        if isinstance(optimizer, MuonClip):
            opt_sd["qk_clip_tau"] = float(optimizer.tau)
    else:
        opt_sd = get_optimizer_state_dict(base, optimizer, options=full_opts)
    shared_files_list: list[Any] = [(None, None)]
    if rank == 0:
        try:
            shared_files_list[0] = (
                {
                    "model.pt": _save_tensor(shared_ckpt_dir / "model.pt", _cpu_state(model_sd)),
                    "optimizer.pt": _save_tensor(shared_ckpt_dir / "optimizer.pt", _cpu_state(opt_sd)),
                },
                None,
            )
        except Exception as exc:
            if not torch.distributed.is_initialized():
                raise
            shared_files_list[0] = (None, str(exc))
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(shared_files_list, src=0)
    shared_files, write_error = shared_files_list[0]
    if write_error is not None:
        raise RuntimeError(f"Shared FSDP2 checkpoint write failed: {write_error}")
    shared_files = shared_files or {
        "model.pt": _signature(shared_ckpt_dir / "model.pt"),
        "optimizer.pt": _signature(shared_ckpt_dir / "optimizer.pt"),
    }
    save_fsdp2_rank_checkpoint(
        rank_ckpt_dir,
        state_meta,
        format_name="fsdp2_rank0",
        shared_dir=shared_ckpt_dir,
        shared_files=shared_files,
        data_stream=stream,
        **compatibility,
    )


def _prime_fsdp2_optimizer_state(sub) -> None:
    """Ensure empty optimizer state tensors exist before DCP load so DefaultLoadPlanner populates them."""
    from tinyarch_lab.optim.optimizers import (
        MARS,
        AdamAtan2,
        AdEMAMix,
        Anvil,
        CautiousAdamW,
        HyperballOptimizer,
        Lion,
        Muon,
        MuonH,
        NewtonMuon,
        ScheduleFreeAdamW,
        Scion,
    )

    if isinstance(sub, torch.optim.AdamW):
        for group in sub.param_groups:
            dev_on_param = bool(group.get("fused") or group.get("capturable"))
            for p in group.get("params", ()):
                if not p.requires_grad or p.numel() == 0:
                    continue
                st = sub.state[p]
                step_dev = (
                    (p.to_local().device if hasattr(p, "to_local") else p.device)
                    if dev_on_param
                    else torch.device("cpu")
                )
                st.setdefault("step", torch.zeros((), dtype=torch.float32, device=step_dev))
                st.setdefault("exp_avg", torch.zeros_like(p))
                st.setdefault("exp_avg_sq", torch.zeros_like(p))
                if group.get("amsgrad"):
                    st.setdefault("max_exp_avg_sq", torch.zeros_like(p))
        return
    for group in sub.param_groups:
        for p in group.get("params", ()):
            if not p.requires_grad or p.numel() == 0:
                continue
            if isinstance(sub, (Muon, HyperballOptimizer)):
                sub.state[p].setdefault("momentum_buffer", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, MuonH):
                st = sub.state[p]
                if sub._effective_mode(group, p) == "muonh":
                    st.setdefault("momentum_buffer", torch.zeros_like(p, dtype=torch.float32))
                else:
                    st.setdefault("step", 0)
                    st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
                    st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, (CautiousAdamW, NewtonMuon, AdamAtan2)):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, Anvil):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("fast", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("slow", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, AdEMAMix):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg_slow", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, Lion):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, MARS):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("previous_grad", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, ScheduleFreeAdamW):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("z", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("x", torch.zeros_like(p, dtype=torch.float32))
                st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            elif isinstance(sub, Scion):
                st = sub.state[p]
                st.setdefault("step", 0)
                st.setdefault("momentum_buffer", torch.zeros_like(p, dtype=torch.float32))


def _load_fsdp2_checkpoint(
    rank_ckpt_dir: Path,
    base,
    optimizer,
    checkpoint_optimizer: _CheckpointState,
    *,
    stream,
    compatibility: dict[str, Any],
    rank: int,
) -> dict[str, Any]:
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        get_optimizer_state_dict,
        set_model_state_dict,
    )

    from tinyarch_lab.optim.optimizers import HybridOptimizer
    from tinyarch_lab.runtime.checkpoint import _resolve_shared_dir, load_checkpoint, verify_checkpoint

    manifest = verify_checkpoint(rank_ckpt_dir)
    state = load_checkpoint(rank_ckpt_dir, model=None, optimizer=None, data_stream=stream, **compatibility)
    fmt = manifest.get("format")
    opt_sd: Any
    if not fmt:
        # Legacy checkpoints carry a complete state dict in each rank directory.
        full_opts = _fsdp_state_options(full_state_dict=True, cpu_offload=False)
        model_sd = torch.load(rank_ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
        opt_sd = torch.load(rank_ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=True)
        set_model_state_dict(base, model_sd, options=full_opts)
        checkpoint_optimizer._load_fsdp_optimizer_state(opt_sd, full_opts, trainer_state=state)
        return state
    shared_dir = _resolve_shared_dir(rank_ckpt_dir, manifest["shared_dir"])

    if fmt == "fsdp2_dcp":
        import torch.distributed.checkpoint as dcp

        sharded_opts = _fsdp_state_options(full_state_dict=False, cpu_offload=False)
        model_sd = get_model_state_dict(base, options=sharded_opts)
        if isinstance(optimizer, HybridOptimizer):
            for sub in optimizer.optimizers:
                _prime_fsdp2_optimizer_state(sub)
            opt_sd = {
                f"opt_{i}": get_optimizer_state_dict(base, sub, options=sharded_opts)
                for i, sub in enumerate(optimizer.optimizers)
            }
        else:
            _prime_fsdp2_optimizer_state(optimizer)
            opt_sd = get_optimizer_state_dict(base, optimizer, options=sharded_opts)
        # DCP only fills entries requested by the loader. Reconstruct its exact
        # saved layout, including lazily created optimizer fields, and omit
        # primed moments for parameters that never received a gradient.
        from torch.distributed.checkpoint._nested_dict import flatten_state_dict, unflatten_state_dict
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata

        metadata = dcp.FileSystemReader(shared_dir).read_metadata()
        templates, _ = flatten_state_dict({"optimizer": opt_sd})
        saved, paths = {}, {}
        params = dict(base.named_parameters(remove_duplicate=False))
        for key, path in metadata.planner_data.items():
            if path[0] != "optimizer":
                continue
            item = metadata.state_dict_metadata[key]
            value = templates.get(key)
            if isinstance(item, TensorStorageMetadata):
                if isinstance(value, torch.Tensor) and value.shape == item.size:
                    value = torch.empty_like(value, dtype=item.properties.dtype)
                elif (
                    "state" in path
                    and (param := params.get(path[path.index("state") + 1])) is not None
                    and param.shape == item.size
                ):
                    value = torch.empty_like(param, dtype=item.properties.dtype)
                else:
                    value = torch.empty(item.size, dtype=item.properties.dtype)
            else:
                value = None  # DCP replaces byte-storage leaves with their saved objects.
            saved[key], paths[key] = value, path
        payload = unflatten_state_dict(saved, paths)
        payload["model"] = model_sd
        dcp.load(payload, checkpoint_id=str(shared_dir))
        set_model_state_dict(base, payload["model"], options=sharded_opts)
        checkpoint_optimizer._load_fsdp_optimizer_state(payload["optimizer"], sharded_opts, trainer_state=state)
        return state

    load_opts = _fsdp_state_options(full_state_dict=True, cpu_offload=True, broadcast_from_rank0=True)
    if rank == 0:
        model_sd = torch.load(shared_dir / "model.pt", map_location="cpu", weights_only=True)
        opt_sd = torch.load(shared_dir / "optimizer.pt", map_location="cpu", weights_only=True)
    else:
        model_sd = {}
        opt_sd = {}
    set_model_state_dict(base, model_sd, options=load_opts)
    checkpoint_optimizer._load_fsdp_optimizer_state(opt_sd, load_opts, trainer_state=state)
    return state


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


@torch.no_grad()
def _capture_pre_clip_role_stats(base):
    """Reduce sharded gradient moments before computing role-level statistics."""
    from tinyarch_lab.optim.telemetry import _is_dtensor_sharded, _local_tensor

    groups = (
        base.parameter_groups_by_role() if hasattr(base, "parameter_groups_by_role") else {"total": base.parameters()}
    )
    stats = {}
    for role, parameters in groups.items():
        replicated = sharded = None
        for parameter in parameters:
            weight = _local_tensor(parameter.detach())
            distributed_param = _is_dtensor_sharded(parameter)
            # Ranks with an empty local shard still participate in the reduction.
            stat_dtype = torch.float32 if weight.device.type == "xla" else torch.float64
            if distributed_param and sharded is None:
                sharded = torch.zeros(5, dtype=stat_dtype, device=weight.device)
            if parameter.grad is None:
                continue
            weight, grad = weight.float(), _local_tensor(parameter.grad.detach()).float()
            if grad.is_sparse:
                grad = grad.coalesce()
                values = grad.values()
                dot = (weight.sparse_mask(grad).values() * values).sum()
            else:
                values = grad
                dot = (weight * grad).sum()
            dtype = torch.float32 if weight.device.type == "xla" else torch.float64
            part = torch.stack(
                (
                    weight.square().sum().to(dtype),
                    values.square().sum().to(dtype),
                    dot.to(dtype),
                    values.ne(0).to(dtype).sum(),
                    torch.full((), float(weight.numel()), dtype=dtype, device=weight.device),
                )
            )
            if distributed_param:
                sharded += part
            else:
                replicated = part if replicated is None else replicated + part
        if sharded is not None:
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(sharded)
            replicated = sharded if replicated is None else replicated + sharded
        if replicated is None:
            continue
        w_sq, g_sq, dot, nonzero_count, numel = replicated.cpu().tolist()
        if numel:
            stats[role] = {
                "w_rms": math.sqrt(w_sq / numel),
                "g_rms": math.sqrt(g_sq / numel),
                "gw_prod": dot / numel,
                "exact_zero_grad_frac": (numel - nonzero_count) / numel,
                "numel": int(numel),
            }
    return stats


@torch.no_grad()
def _sample_token_nll(logits, targets, limit):
    # Sample across the sequence before promoting large vocabulary projections.
    labels = targets.detach().reshape(-1)
    # Bound the FP32 temporary for large vocabularies as well as the token history.
    limit = min(limit, max(1, (4 * 1024 * 1024) // logits.shape[-1]))
    stride = max(1, math.ceil(labels.numel() / limit))
    labels = labels[::stride]
    scores = logits.detach().reshape(-1, logits.shape[-1])[::stride]
    values = torch.nn.functional.cross_entropy(scores.float(), labels, reduction="none", ignore_index=-100)
    return values.cpu()[labels.cpu().ne(-100)]


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _extract_max_logits_by_layer(model, outputs) -> dict[int, float]:
    peaks: dict[int, float] = {}
    for idx, block in enumerate(getattr(model, "blocks", ())):
        tele = getattr(getattr(block, "mixer", None), "last_telemetry", None)
        if isinstance(tele, dict):
            val = tele.get("max_attn_logit", tele.get("max_logit"))
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                peaks[idx] = max(peaks.get(idx, float("-inf")), float(val))
    raw_tele = outputs.get("telemetry") if isinstance(outputs, dict) else None
    if isinstance(raw_tele, dict):
        for key, item in raw_tele.items():
            if not isinstance(item, dict) or "layer_" not in key:
                continue
            val = item.get("max_attn_logit", item.get("max_logit"))
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                continue
            for part in key.split("/"):
                if part.startswith("layer_"):
                    try:
                        layer_idx = int(part[6:])
                        peaks[layer_idx] = max(peaks.get(layer_idx, float("-inf")), float(val))
                    except ValueError:
                        pass
    return peaks


def _unwrap_model(module):
    """Iteratively unwrap DDP/FSDP (.module) and torch.compile (._orig_mod) wrappers."""
    cur = module
    while True:
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        else:
            return cur


class _TPUControllers:
    """CPU control plane for one SPMD process per TPU worker."""

    def __init__(self, tpu, index):
        xr = tpu["xla_runtime"]
        self.count = getattr(xr, "process_count", lambda: 1)()
        self.index = 0 if self.count == 1 else index
        self.mock = tpu["device"].type == "cpu"
        self.xm = tpu["xla_model"]
        expected = int(os.environ.get("TINYARCH_LAB_TPU_EXPECTED_HOSTS", self.count))
        if expected != self.count or not 0 <= self.index < self.count:
            raise ValueError(
                f"TPU controller topology mismatch: expected {expected}, found {self.count}, index {index}"
            )
        if "TPU_WORKER_ID" in os.environ and index != int(os.environ["TPU_WORKER_ID"]):
            raise ValueError("TPU runtime controller index disagrees with the launcher worker index")
        self.owns_group = False

    def start(self):
        if self.count > 1 and (not self.mock or os.environ.get("MASTER_ADDR")):
            dist = torch.distributed
            if dist.is_initialized():
                raise RuntimeError("TPU controller rendezvous requires a fresh Gloo process group")
            host = os.environ.get("MASTER_ADDR")
            if not host:
                # PJRT process zero can differ from Cloud TPU worker zero.
                from torch_xla._internal.tpu import get_worker_ips

                workers = get_worker_ips()
                if len(workers) != self.count:
                    raise ValueError("TPU worker metadata disagrees with the controller count")
                host = workers[0]
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = int(os.environ.get("MASTER_PORT", "29517"))
            dist.init_process_group(
                "gloo",
                init_method=f"tcp://{host}:{port}",
                rank=self.index,
                world_size=self.count,
                timeout=timedelta(minutes=10),
            )
            self.owns_group = True

    def values(self, tag, value):
        if self.count == 1:
            return [value]
        votes: list[Any] = [None] * self.count
        local = (self.index, tag, value)
        if self.owns_group:
            torch.distributed.all_gather_object(votes, local)
        else:
            votes = self.xm.mesh_reduce(tag, local, list)
        if len(votes) != self.count or {index for index, _, _ in votes} != set(range(self.count)):
            raise RuntimeError("Did not collect votes from every TPU controller")
        if any(vote_tag != tag for _, vote_tag, _ in votes):
            raise RuntimeError(f"TPU controllers disagree on collective phase {tag}")
        return [value for _, _, value in votes]

    def close(self):
        if self.owns_group:
            torch.distributed.destroy_process_group()


def _resolve_distributed_checkpoint(
    rank_output: Path,
    resume: str,
    *,
    distributed: bool,
    world: int,
    save_every: int,
    verify_fn,
    resolve_fn,
) -> Path | None:
    """Resolve checkpoint across ranks, rolling back to highest verified common step if unaligned."""
    if not distributed:
        resolved_ckpt: Path | None = resolve_fn(rank_output, resume)
        return resolved_ckpt
    if resume == "never":
        return None
    if resume != "auto":
        local_path = None
        local_step = None
        local_err = None
        try:
            cand = Path(resume)
            resolved_resume = resume
            parts = list(cand.parts)
            rank_indices = [idx for idx, part in enumerate(parts) if re.fullmatch(r"rank-\d+", part)]
            if rank_indices:
                mapped_parts = list(parts)
                mapped_parts[rank_indices[-1]] = rank_output.name
                mapped = Path(*mapped_parts)
                resolved_resume = str(mapped)
            elif cand.parent.name == "checkpoints":
                sibling = cand.parent.parent / rank_output.name / "checkpoints" / cand.name
                if sibling.exists():
                    resolved_resume = str(sibling)
            local_path = resolve_fn(rank_output, resolved_resume)
            if local_path is not None:
                local_step = int(json.loads((local_path / "trainer_state.json").read_text(encoding="utf-8"))["step"])
        except Exception as exc:
            local_err = f"{type(exc).__name__}: {exc}"
        gathered: list[Any] = [None] * world
        torch.distributed.all_gather_object(gathered, (local_step, local_err))
        if any(err is not None for _, err in gathered):
            raise ValueError(
                f"Distributed explicit resume failed: {[err for _, err in gathered if err is not None][0]}"
            )
        steps_found = [step for step, _ in gathered]
        if len(set(steps_found)) != 1:
            raise ValueError(f"Unaligned multi-rank resume steps: {steps_found}")
        return local_path

    from tinyarch_lab.runtime.checkpoint import verified_step

    local_steps: dict[int, Path] = {}
    ckpt_root = rank_output / "checkpoints"
    if ckpt_root.is_dir():
        for entry in sorted(ckpt_root.iterdir()):
            if not entry.is_dir() or not (entry / "complete.json").exists():
                continue
            try:
                local_steps[verified_step(entry, verify_fn)] = entry
            except Exception:
                continue
    try:
        latest_path = resolve_fn(rank_output, "auto")
        if latest_path is not None:
            local_steps.setdefault(verified_step(latest_path, verify_fn), latest_path)
    except Exception:
        pass

    gathered_steps: list[Any] = [None] * world
    torch.distributed.all_gather_object(gathered_steps, sorted(local_steps.keys()))
    if all(not s for s in gathered_steps):
        return None
    common = set.intersection(*(set(s) for s in gathered_steps))
    if common:
        target_step = max(common)
        return local_steps[target_step]
    # No common verified checkpoint across all ranks.
    if any(not s for s in gathered_steps) and all((max(s) <= save_every if s else True) for s in gathered_steps):
        return None
    raise ValueError(f"Unaligned multi-rank checkpoints share no common verified step: {gathered_steps}")


def _common_tpu_checkpoint(controllers, rank_output, checkpoint, identity, discovery_error):
    """Fast path the same latest commit, then intersect verified step/hash pairs."""
    from tinyarch_lab.runtime.checkpoint import _signature, verified_step

    votes = controllers.values("checkpoint_discovery", (identity, discovery_error))
    if all(candidate == identity and error is None for candidate, error in votes):
        return checkpoint, identity

    local = {identity: checkpoint} if identity is not None else {}
    markers = itertools.chain.from_iterable(
        directory.glob("step-*/complete.json") for directory in (rank_output / "checkpoints", rank_output)
    )
    for marker in markers:
        entry = marker.parent
        if entry == checkpoint or entry.is_symlink() or not (entry / "trainer_state.json").is_file():
            continue
        try:
            local[(verified_step(entry), _signature(marker)["sha256"])] = entry
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    histories = controllers.values("checkpoint_history", sorted(local))
    common = set.intersection(*(set(history) for history in histories))
    if not common:
        reason = next((error for _, error in votes if error is not None), None)
        raise ValueError(reason or "TPU controllers share no verified checkpoint")
    newest = max(step for step, _ in common)
    selected = [candidate for candidate in common if candidate[0] == newest]
    if len(selected) != 1:
        raise ValueError(f"TPU controllers have conflicting verified checkpoints at step {newest}")
    return local[selected[0]], selected[0]


def _rewind_future_checkpoints(
    rank_output: Path,
    target_step: int,
    *,
    checkpoint_path: Path | None = None,
    shared: bool = False,
) -> None:
    """Remove checkpoints ahead of target_step and refresh latest.json so resume can overwrite cleanly."""
    ckpt_root = rank_output / "checkpoints"
    if not ckpt_root.is_dir():
        return
    from tinyarch_lab.runtime.checkpoint import _signature, verified_step
    from tinyarch_lab.runtime.tracking import atomic_json

    best_step = -1
    best_dir: Path | None = None
    for entry in sorted(ckpt_root.glob("step-*")):
        if not entry.is_dir() or entry.is_symlink() or not re.fullmatch(r"step-\d+", entry.name):
            continue
        entry_step = int(entry.name[5:])
        if entry_step > target_step:
            # Keep interrupted and rolled-back generations out of discovery
            # while preserving their artifacts for diagnosis or recovery.
            retired = Path(tempfile.mkdtemp(prefix=f".rewound-{entry.name}-", dir=ckpt_root))
            try:
                entry.rename(retired)
            except OSError:
                retired.rmdir()
                raise
            continue
        if not shared and entry_step > best_step and (entry / "complete.json").exists():
            try:
                if entry == checkpoint_path or verified_step(entry) == entry_step:
                    best_step, best_dir = entry_step, entry
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    if shared:
        return
    latest_file = ckpt_root / "latest.json"
    if best_dir is not None:
        atomic_json(latest_file, {"checkpoint": best_dir.name, "complete": _signature(best_dir / "complete.json")})
    else:
        latest_file.unlink(missing_ok=True)


def _validate_shared_fsdp2_lineage(shared_output, rank_output, compatibility, target_step, existing):
    for shared in (shared_output / "checkpoints").glob("step-*"):
        if not shared.is_dir() or not re.fullmatch(r"step-\d+", shared.name):
            continue
        if shared.is_symlink():
            raise ValueError("Shared FSDP2 checkpoint cannot be a symlink")
        if (rank_output / "checkpoints" / shared.name / "complete.json").is_file():
            continue
        pending = shared / ".pending.json"
        if pending.is_file():
            owner = json.loads(pending.read_text())
            if shared.name == f"step-{owner.get('step')}" and all(owner.get(k) == v for k, v in compatibility.items()):
                continue
        # Legacy writers published the directory before the rank manifest.
        if (
            existing
            and not pending.exists()
            and int(shared.name[5:]) > target_step
            and {entry.name for entry in shared.iterdir()} <= {"dcp", "model.pt", "optimizer.pt"}
        ):
            continue
        raise ValueError("Shared FSDP2 checkpoint lacks destination lineage")


def _validate_retained_journal(path, target_step, final_step, schedule, tokens_per_step, step_cost):
    from tinyarch_lab.audit_run import valid_training_journal
    from tinyarch_lab.diagnostics.history import parse_object

    events = []
    seen_uncommitted = False
    if path.is_file():
        lines = path.read_bytes().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                event = parse_object(line)
            except (ValueError, UnicodeDecodeError):
                if index == len(lines) - 1 and not line.endswith((b"\r", b"\n")):
                    break
                raise
            if type(event.get("step")) is not int or event["step"] < 1:
                raise ValueError("Malformed training journal step")
            if event["step"] <= target_step:
                if seen_uncommitted:
                    raise ValueError("Retained training journal rows follow an uncommitted step")
                events.append(event)
            else:
                seen_uncommitted = True
    if not valid_training_journal(events, target_step, final_step, schedule, tokens_per_step, step_cost):
        raise ValueError("Retained training journal does not match the resume step or accounting")


def train(args):
    """Run training and restore the caller's deterministic algorithm setting."""
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        return _train(args)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)


def _train(args):
    from tinyarch_lab.backends.speedups import (
        AsyncBatchPrefetcher,
        apply_speedups,
        parse_speedup_mode,
        supports_fused_adamw,
    )
    from tinyarch_lab.data.eval import evaluate_bpb_and_cdf
    from tinyarch_lab.diagnostics.hooks import DiagnosticsHookSession
    from tinyarch_lab.losses import accumulate_varlen_token_loss
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.models.registry import build_model, get_preset
    from tinyarch_lab.optim.optimizers import (
        SUPPORTED_OPTIMIZERS,
        MuonH,
        WSMCheckpointMerger,
        _collect_qk_clip_bounds,
        _ensure_qk_clip_monitor,
        apply_qk_clip,
        attach_toner_activation_hooks,
        build_optimizer,
    )
    from tinyarch_lab.optim.precision import precision_sim_context
    from tinyarch_lab.optim.telemetry import InternalHealthMonitor, SpikeForensicsTracker
    from tinyarch_lab.protocol.compute import LINEAR_MIXERS, OPTIMIZER_COST_KEYS, audit_model_cost
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint
    from tinyarch_lab.runtime.checkpoint import (
        _save_tensor,
        _signature,
        load_checkpoint,
        load_weights_for_transfer,
        resolve_checkpoint,
        save_checkpoint,
        verify_checkpoint,
    )
    from tinyarch_lab.runtime.site import configure_environment, load_site_config
    from tinyarch_lab.runtime.tracking import (
        ExperimentTracker,
        MetricsLogger,
        atomic_json,
        build_resolved_run_record,
        write_provenance,
        write_run_status,
    )

    optimizer_name = getattr(args, "optimizer", "adamw")
    adam_lr = getattr(args, "adam_lr", None)
    decay_steps = getattr(args, "decay_steps", None)
    min_lr_ratio = getattr(args, "min_lr_ratio", None)
    z_loss_coef = float(getattr(args, "z_loss_coef", 0.0))
    qk_clip_tau = float(getattr(args, "qk_clip_tau", 0.0))
    telemetry_every = int(getattr(args, "telemetry_every", 0))
    telemetry_profile = getattr(args, "telemetry_profile", "core")
    log_every = int(getattr(args, "log_every", 1))
    tpu_fsdp = int(getattr(args, "tpu_fsdp", 0))
    xla_cache_dir = str(getattr(args, "xla_cache_dir", "") or os.environ.get("TINYARCH_LAB_XLA_CACHE_DIR", "")).strip()
    pack_mode = getattr(args, "pack_mode", "concat")
    eos_id = getattr(args, "eos_id", None)
    doc_mask_ratio = float(getattr(args, "doc_mask_ratio", 0.0))
    wsm_merge_window = int(getattr(args, "wsm_merge_window", 0))
    data_mix = getattr(args, "data_mix", None)
    init_from = getattr(args, "init_from", None)
    rope_base = getattr(args, "rope_base", None)
    yarn_scale = getattr(args, "yarn_scale", None)
    speedups_mode = getattr(args, "speedups", "none")
    tokenizer_spec = getattr(args, "tokenizer", "byte") or "byte"
    meta_init = bool(getattr(args, "meta_init", False))
    activation_checkpointing = bool(getattr(args, "activation_checkpointing", False))
    speedup_spec = parse_speedup_mode(speedups_mode, formal=(args.mode == "formal"))

    for field in ("steps", "batch_size", "grad_accum", "eval_every", "save_every"):
        if getattr(args, field) < 1:
            raise ValueError(field + " must be positive")
    if (
        args.warmup_steps < 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or not math.isfinite(args.grad_clip)
        or args.grad_clip <= 0
    ):
        raise ValueError("Invalid learning rate, warmup or gradient clipping")
    if adam_lr is not None and (isinstance(adam_lr, bool) or not math.isfinite(adam_lr) or adam_lr < 0):
        raise ValueError("Invalid adam-lr")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight-decay must be finite and nonnegative")
    if args.max_wall_hours is not None and (not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        raise ValueError("max-wall-hours must be finite and positive")
    if optimizer_name not in SUPPORTED_OPTIMIZERS and optimizer_name not in OPTIMIZER_COST_KEYS:
        raise ValueError(f"Unknown optimizer: {optimizer_name!r}")
    if decay_steps is not None and decay_steps < 0:
        raise ValueError("decay-steps must be nonnegative")
    if min_lr_ratio is not None and (not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min-lr-ratio must lie in [0, 1]")
    if not math.isfinite(z_loss_coef) or z_loss_coef < 0:
        raise ValueError("z-loss-coef must be finite and nonnegative")
    if not math.isfinite(qk_clip_tau) or qk_clip_tau < 0:
        raise ValueError("qk-clip-tau must be finite and nonnegative")
    if telemetry_every < 0 or wsm_merge_window < 0:
        raise ValueError("telemetry-every and wsm-merge-window must be nonnegative")
    if telemetry_profile not in ("core", "full"):
        raise ValueError(f"Unknown telemetry-profile: {telemetry_profile!r}")
    if log_every < 1 or tpu_fsdp < 0:
        raise ValueError("log-every must be >= 1 and tpu-fsdp must be >= 0")
    if not math.isfinite(doc_mask_ratio) or not 0.0 <= doc_mask_ratio <= 1.0:
        raise ValueError("doc-mask-ratio must lie in [0, 1]")

    site = load_site_config(args.site_config, cli=args)
    configure_environment(site)
    args.data_dir = site["data_dir"]
    output = Path(site["output_dir"])
    backend = site["backend"]
    rank, world, local = (
        int(os.environ.get(k, d)) for k, d in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]
    )
    rank_output = output / f"rank-{rank}" if world > 1 else output
    if backend == "auto":
        backend = "ddp" if world > 1 or torch.cuda.is_available() else "cpu"
    if backend == "cpu" and world > 1:
        raise ValueError("Use --backend ddp for multi-process CPU training")
    if backend == "fsdp2" and pack_mode == "varlen":
        raise ValueError(
            'pack_mode="varlen" is unsupported with backend="fsdp2" (variable segment counts deadlock FSDP2 collectives)'
        )
    if backend == "tpu_xla" and pack_mode == "varlen":
        raise ValueError('pack_mode="varlen" is unsupported with backend="tpu_xla"')
    if meta_init and backend != "fsdp2":
        raise ValueError("--meta-init is only supported with --backend fsdp2")
    if backend == "fsdp2" and wsm_merge_window > 0:
        raise NotImplementedError("wsm-merge-window is not supported with sharded FSDP2 checkpoints")
    random.seed(args.seed)
    import numpy as np

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if backend == "cpu":
        torch.use_deterministic_algorithms(True)
    config = LMConfig.from_dict(json.loads(args.config.read_text())) if args.config else get_preset(args.preset)
    updates = {}
    if args.seq_len is not None:
        updates["seq_len"] = args.seq_len
    if args.width is not None:
        if args.width < 8 or args.width % config.n_heads:
            raise ValueError("width must be >= 8 and divisible by n_heads")
        updates.update(d_model=args.width, head_dim=args.width // config.n_heads, d_ff=round(2.75 * args.width))
    if rope_base is not None:
        updates["rope_base"] = float(rope_base)
    if yarn_scale is not None:
        updates["yarn_scale"] = float(yarn_scale)
    if z_loss_coef > 0 and hasattr(config, "lm_z_loss_coef"):
        updates["lm_z_loss_coef"] = z_loss_coef
    config = config.with_updates(**updates)
    from tinyarch_lab.core.sanitize import sanitize_for_json as _sanitize

    if _sanitize(config.to_dict()) != config.to_dict():
        raise ValueError("Model configuration contains nonportable identity or path metadata")
    config.validate()
    if eos_id is None:
        eos_id = getattr(_resolve_tokenizer(tokenizer_spec, config), "eos_id", None) or 0
    if not 0 <= eos_id < config.vocab_size:
        raise ValueError("eos-id must lie in [0, vocab_size)")

    tpu = controllers = None
    is_tpu_primary = True
    profile_dir = None
    profile_ranges = []
    if backend == "tpu_xla":
        import torch_xla.runtime as xr

        from tinyarch_lab.backends.tpu_kernels import tpu_kernel_dispatch_status
        from tinyarch_lab.backends.tpu_xla import (
            TPUPlan,
            apply_tpu_activation_checkpointing,
            audit_tpu_sharding_bytes,
            collect_xla_metrics,
            compute_tpu_roofline_summary,
            initialize_tpu,
            mark_step,
            optimizer_step,
            process_index,
            shard_model,
            shard_tensor,
            tpu_profiler_context,
            unwrap_tpu_activation_checkpointing,
        )

        profile_dir = getattr(args, "tpu_profile_dir", None)
        profile_steps = getattr(args, "tpu_profile_steps", "").strip()
        if profile_dir is not None and profile_steps:
            for selection in profile_steps.split(","):
                match = re.fullmatch(r"([1-9]\d*)(?:-([1-9]\d*))?", selection.strip())
                if match is None:
                    raise ValueError("tpu-profile-steps must contain positive steps or inclusive ranges")
                first, last = int(match[1]), int(match[2] or match[1])
                if last < first:
                    raise ValueError("tpu-profile-steps range ends before it starts")
                profile_ranges.append((first, last))
        if xla_cache_dir and callable(getattr(xr, "initialize_cache", None)):
            if not xla_cache_dir.startswith("gs://"):
                Path(xla_cache_dir).mkdir(parents=True, exist_ok=True)
            xr.initialize_cache(xla_cache_dir, readonly=False)
        xr.use_spmd()
        devices = xr.global_runtime_device_count()
        if world != 1:
            raise ValueError("TPU SPMD training requires one controller process")
        admitted_batch = os.environ.get("TINYARCH_LAB_TPU_ADMITTED_BATCH")
        if admitted_batch is not None and args.batch_size != int(admitted_batch):
            raise ValueError("TPU batch size disagrees with launcher admission")
        if tpu_fsdp > 0:
            if devices % tpu_fsdp != 0:
                raise ValueError(f"tpu-fsdp ({tpu_fsdp}) must divide TPU runtime device count ({devices})")
            fsdp_parallel = tpu_fsdp
        else:
            divisors = [d for d in range(devices, 0, -1) if devices % d == 0 and config.d_model % d == 0]
            fsdp_parallel = divisors[0] if divisors else devices
        data_parallel = devices // fsdp_parallel
        tpu = initialize_tpu(
            TPUPlan(
                num_devices=devices,
                data_parallel=data_parallel,
                fsdp_parallel=fsdp_parallel,
                global_batch_size=args.batch_size,
                seq_len=config.seq_len,
                gradient_accumulation_steps=args.grad_accum,
                precision="bf16" if args.bf16 else "fp32",
            )
        )
        device = tpu["device"]
        controller_index = getattr(xr, "host_index", None) or (lambda: process_index(tpu))
        controllers = _TPUControllers(tpu, controller_index())
        is_tpu_primary = controllers.index == 0
        tpu["xla_model"].set_rng_state(args.seed, device=device)
    else:
        device = torch.device("cuda", local) if backend != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cpu" and backend != "tpu_xla":
        torch.use_deterministic_algorithms(True)
    if backend == "fsdp2" and device.type != "cuda":
        raise ValueError("fsdp2 requires CUDA")
    distributed = backend in ("ddp", "fsdp2") and world > 1
    if device.type == "cuda":
        torch.cuda.set_device(local)
    if distributed:
        torch.distributed.init_process_group("nccl" if device.type == "cuda" else "gloo")

    state: dict[str, Any] = {"step": 0, "cumulative_flops": 0.0, "tokens": 0}
    prefetcher = None
    tracker = None
    tpu_checkpoint_model = None
    profiling = ExitStack()
    tracker_exit_code = 1
    destination_validated = False
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = None
    prev_sigusr1 = None

    try:
        if controllers:
            controllers.start()
            tpu_topology = {
                "controllers": controllers.count,
                "num_devices": devices,
                "data_parallel": data_parallel,
                "fsdp_parallel": fsdp_parallel,
                "global_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
            }
            corpus_path = Path(args.data_dir) / "manifest.json" if args.data_dir is not None else None
            corpus_digest = None
            corpus_error = None
            try:
                if args.dataset == "shards" and data_mix is None and corpus_path is not None and corpus_path.is_file():
                    corpus_digest = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
            except OSError as exc:
                corpus_error = str(exc)
            admission = (tpu_topology, corpus_digest, corpus_error)
            for topology, digest, error in controllers.values("topology", admission):
                if error is not None:
                    raise ValueError(f"TPU corpus manifest could not be read: {error}")
                if topology != tpu_topology or digest != corpus_digest:
                    raise ValueError("TPU controllers disagree on admitted batch, mesh topology, or corpus manifest")
        tokens_per_step = args.batch_size * config.seq_len * args.grad_accum * world
        audit = audit_model_cost(config, optimizer_step_tokens=tokens_per_step)
        cost_key = OPTIMIZER_COST_KEYS.get(
            optimizer_name,
            "hyperball_hybrid" if optimizer_name == "muonh" else optimizer_name,
        )
        per_step = audit["flops_per_token_by_optimizer"][cost_key] * tokens_per_step

        parent_sha256 = None
        if init_from is not None:
            init_path = Path(init_from)
            verify_checkpoint(init_path)
            parent_sha256 = _signature(init_path / "complete.json")["sha256"]

        binary_dtype = _resolve_binary_dtype(args)
        protocol = {
            key: getattr(args, key)
            for key in (
                "steps",
                "batch_size",
                "grad_accum",
                "seed",
                "lr",
                "lr_schedule",
                "warmup_steps",
                "weight_decay",
                "grad_clip",
                "bf16",
                "dataset",
            )
        }
        if optimizer_name != "adamw":
            protocol["optimizer"] = optimizer_name
        if adam_lr is not None:
            protocol["adam_lr"] = float(adam_lr)
        if decay_steps is not None:
            protocol["decay_steps"] = decay_steps
        if min_lr_ratio is not None:
            protocol["min_lr_ratio"] = min_lr_ratio
        if z_loss_coef > 0:
            protocol["z_loss_coef"] = z_loss_coef
        if qk_clip_tau > 0:
            protocol["qk_clip_tau"] = qk_clip_tau
        if pack_mode != "concat":
            protocol["pack_mode"] = pack_mode
            protocol["eos_id"] = eos_id
            protocol["doc_mask_ratio"] = doc_mask_ratio
        if data_mix is not None:
            protocol["data_mix"] = Path(data_mix).name
        if binary_dtype != "uint16":
            protocol["binary_dtype"] = binary_dtype
        if getattr(args, "muon_scale_mode", None) is not None:
            protocol["muon_scale_mode"] = args.muon_scale_mode
        if parent_sha256 is not None:
            protocol["parent_checkpoint_sha256"] = parent_sha256
        if speedups_mode != "none":
            protocol["speedups"] = speedups_mode
        if tokenizer_spec != "byte":
            tok_obj = _resolve_tokenizer(tokenizer_spec, config)
            protocol["tokenizer"] = getattr(tok_obj, "fingerprint", tokenizer_spec)
        protocol.update(world_size=world, model_hash=config.fingerprint)
        protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        compatibility = dict(model_hash=config.fingerprint, protocol_hash=protocol_hash, mode=args.mode)
        save_checkpoints_enabled = bool(getattr(args, "save_checkpoints", True))
        if controllers:
            contract = (
                protocol_hash,
                args.mode,
                log_every,
                args.eval_every,
                args.save_every if save_checkpoints_enabled else 0,
                telemetry_every,
                profile_dir is not None,
                profile_ranges,
            )
            if any(vote != contract for vote in controllers.values("training_contract", contract)):
                raise ValueError("TPU controllers disagree on the training protocol or sampling cadence")

        if backend == "fsdp2" and meta_init:
            with torch.device("meta"):
                model = build_model(config)
        elif tpu:
            model = build_model(config)
        else:
            model = build_model(config).to(device)
        model._activation_checkpointing = activation_checkpointing and not tpu

        def _validate_chunk_parity(parity_res: dict[str, Any]) -> None:
            cos_sim = parity_res.get("cosine_sim", 1.0)
            mae_val = parity_res.get("mae", parity_res["max_abs_diff"])
            bad = not (parity_res["finite"] and parity_res["max_abs_diff"] < 1e-4 and cos_sim >= 0.999)
            limit_desc = "required max_abs_diff < 1.0e-04"
            if bad:
                raise ValueError(
                    f"Chunk/recurrent preflight failed (max_abs_diff={parity_res['max_abs_diff']:.3e}, "
                    f"mae={mae_val:.3e}, cosine_sim={cos_sim:.6f}, {limit_desc})"
                )

        parity = None
        if LINEAR_MIXERS.intersection(config.resolved_layer_mixers()) and not (backend == "fsdp2" and meta_init):
            from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity

            parity_dev = torch.device("cpu") if tpu else device
            parity_len = (
                min(config.seq_len, max(2 * int(getattr(config, "chunk_size", 64)), 64)) if tpu else config.seq_len
            )
            ids = torch.arange(2 * parity_len, device=parity_dev).reshape(2, parity_len) % config.vocab_size
            parity = check_chunk_vs_recurrent_parity(model, ids)
            _validate_chunk_parity(parity)
        if tpu:
            shard_model(model, tpu)
            mark_step(tpu)
        if backend == "fsdp2":
            from tinyarch_lab.backends.gpu_distributed import FSDP2Plan, apply_fsdp2

            model = apply_fsdp2(
                model,
                FSDP2Plan(
                    world_size=world,
                    local_rank=local,
                    seq_len=config.seq_len,
                    micro_batch_size=args.batch_size,
                    gradient_accumulation_steps=args.grad_accum,
                    precision="bf16" if args.bf16 else "fp32",
                    meta_init=meta_init,
                ),
                meta_init=meta_init,
            )
            if LINEAR_MIXERS.intersection(config.resolved_layer_mixers()) and meta_init:
                from tinyarch_lab.optim.parity import check_chunk_vs_recurrent_parity

                ids = torch.arange(2 * config.seq_len, device=device).reshape(2, config.seq_len) % config.vocab_size
                parity = check_chunk_vs_recurrent_parity(model, ids)
                _validate_chunk_parity(parity)
        elif distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local] if device.type == "cuda" else None,
                find_unused_parameters=bool({"yoco", "yoco_pp", "retnet"}.intersection(config.resolved_layer_mixers())),
            )
        # Apply torch.compile/TF32 speedups AFTER FSDP2/DDP/XLA sharding so block-level FSDP hooks stay intact.
        model, speedup_report = apply_speedups(model, speedups_mode, device=device, formal=(args.mode == "formal"))
        dist_wrapper = getattr(model, "_orig_mod", model)
        base = _unwrap_model(model)
        base._activation_checkpointing = activation_checkpointing and not tpu
        if tpu and activation_checkpointing:
            tpu_checkpoint_model = base
            apply_tpu_activation_checkpointing(base)
        checkpoint_model = _CheckpointState(base, fsdp=backend == "fsdp2")
        stream = TrainingStream(config, args, rank, world)
        prefetcher = (
            AsyncBatchPrefetcher(stream, depth=2, pin_memory=speedup_spec["pin_memory"], device=device)
            if speedup_spec["prefetch_data"]
            else None
        )
        # Each rank owns its RNG and data cursor, including sharded optimizer state.
        tpu_multihost = controllers is not None and controllers.count > 1

        def agree_resume(tag, value, error):
            if tpu_multihost and controllers is not None:
                votes = controllers.values(tag, (value, error))
            elif distributed:
                votes = [None] * world
                torch.distributed.all_gather_object(votes, (value, error))
            else:
                votes = [(value, error)]
            for _, reason in votes:
                if reason is not None:
                    raise ValueError(reason)
            if any(candidate != value for candidate, _ in votes):
                raise ValueError(f"Unaligned checkpoints during {tag}; all hosts must restore the same step")

        @contextmanager
        def coordinated_write(tag):
            local_error = None
            try:
                yield
            except Exception as exc:
                local_error = exc
            if tpu_multihost and controllers is not None:
                errors = controllers.values(tag, str(local_error) if local_error is not None else None)
                for error in errors:
                    if error is not None:
                        raise RuntimeError(f"TPU {tag} failed: {error}") from local_error
            elif distributed:
                errors = [None] * world
                torch.distributed.all_gather_object(errors, str(local_error) if local_error is not None else None)
                for error in errors:
                    if error is not None:
                        raise RuntimeError(f"Distributed {tag} failed: {error}") from local_error
            elif local_error is not None:
                raise local_error

        checkpoint = None
        discovery_error = None
        identity: int | tuple[int, str] | None = None
        try:
            checkpoint = _resolve_distributed_checkpoint(
                rank_output,
                args.resume,
                distributed=distributed,
                world=world,
                save_every=args.save_every,
                verify_fn=verify_checkpoint,
                resolve_fn=resolve_checkpoint,
            )
            if checkpoint:
                checkpoint_step = int(json.loads((checkpoint / "trainer_state.json").read_text())["step"])
                if tpu_multihost:
                    identity = (checkpoint_step, _signature(checkpoint / "complete.json")["sha256"])
                else:
                    identity = checkpoint_step
        except Exception as exc:
            if not tpu_multihost and not distributed:
                raise
            discovery_error = f"{type(exc).__name__}: {exc}"
        if tpu_multihost and args.resume == "auto":
            checkpoint, identity = _common_tpu_checkpoint(
                controllers,
                rank_output,
                checkpoint,
                identity,
                discovery_error,
            )
        else:
            agree_resume("checkpoint_discovery", identity, discovery_error)
        provenance_path = rank_output / "provenance.json"
        record_path = rank_output / "run_record.json"
        previous_record = previous = None
        source_fingerprint = method_source_fingerprint(config)
        existing = any(
            (rank_output / name).exists()
            for name in (
                "metrics.jsonl",
                "metrics.csv",
                "checkpoints",
                "provenance.json",
                "run_record.json",
                "bpb_final.json",
            )
        )
        target_step = identity[0] if isinstance(identity, tuple) else identity or 0
        journal_schedule = None
        destination_error = None
        try:
            if existing:
                if args.resume == "never":
                    raise ValueError("Existing run requires resume or a new output directory")
                if not provenance_path.exists():
                    raise ValueError("Existing run lacks provenance")
                previous = json.loads(provenance_path.read_text())
                if (
                    any(previous.get(key) != value for key, value in compatibility.items())
                    or previous.get("source_fingerprint") != source_fingerprint
                    or previous.get("config") != config.to_dict()
                    or previous.get("protocol") != protocol
                ):
                    raise ValueError("Existing run compatibility mismatch")
                if checkpoint and checkpoint.parent.resolve() != (rank_output / "checkpoints").resolve():
                    local_marker = rank_output / "checkpoints" / checkpoint.name / "complete.json"
                    if not local_marker.is_file() or _signature(local_marker) != _signature(
                        checkpoint / "complete.json"
                    ):
                        raise ValueError("Explicit checkpoint does not belong to the existing destination run")
                if record_path.exists():
                    previous_record = json.loads(record_path.read_text())
                    if not isinstance(previous_record.get("restarts", []), list):
                        raise ValueError("Malformed restart history")
                    if previous_record["resolved"]["config_fingerprint"] != config.fingerprint:
                        raise ValueError("Existing run record config mismatch")
                from tinyarch_lab.runtime.checkpoint import verified_step

                for future in (rank_output / "checkpoints").glob("step-*"):
                    if not re.fullmatch(r"step-\d+", future.name) or int(future.name[5:]) <= target_step:
                        continue
                    try:
                        verified_step(future)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        continue
                    future_state = json.loads((future / "trainer_state.json").read_text())
                    if any(future_state.get(k) != v for k, v in compatibility.items()) or (
                        "config" in future_state and future_state["config"] != config.to_dict()
                    ):
                        raise ValueError("Future checkpoint compatibility mismatch")
            if backend == "fsdp2" and rank == 0:
                shared_output = output if world > 1 else output / "fsdp2-shared"
                _validate_shared_fsdp2_lineage(shared_output, rank_output, compatibility, target_step, existing)
            if checkpoint:
                saved_state = json.loads((checkpoint / "trainer_state.json").read_text())
                if "config" in saved_state and saved_state["config"] != config.to_dict():
                    raise ValueError("Checkpoint config mismatch")
                if any(saved_state.get(key) != value for key, value in compatibility.items()):
                    raise ValueError("Resume compatibility mismatch")
                if (
                    not 0 <= target_step <= args.steps
                    or type(saved_state["tokens"]) is not int
                    or saved_state["tokens"] != target_step * tokens_per_step
                    or not math.isclose(saved_state["cumulative_flops"], target_step * per_step, rel_tol=0.02)
                ):
                    raise ValueError("Checkpoint training accounting mismatch")
            if tpu:
                for src_record in (previous, saved_state if checkpoint else None):
                    old_topology = src_record.get("tpu_topology") if src_record is not None else None
                    if old_topology is not None and any(
                        old_topology.get(key) != tpu_topology[key]
                        for key in ("global_batch_size", "gradient_accumulation_steps")
                    ):
                        raise ValueError("Resume changes the admitted TPU batch")
                    if (
                        src_record is not None
                        and src_record.get("corpus_manifest_sha256", corpus_digest) != corpus_digest
                    ):
                        raise ValueError("TPU resume changes the corpus manifest")
                old_schedule = previous.get("journal_schedule") if previous else None
                journal_schedule = {
                    "version": 1,
                    "legacy_through": min(target_step, old_schedule["legacy_through"]) if old_schedule else target_step,
                    "log_every": log_every,
                    "eval_every": args.eval_every,
                    "save_every": args.save_every if save_checkpoints_enabled else 0,
                    "telemetry_every": telemetry_every,
                }
                if (
                    target_step
                    and is_tpu_primary
                    and old_schedule
                    and any(
                        old_schedule[key] != journal_schedule[key]
                        for key in journal_schedule
                        if key != "legacy_through"
                    )
                ):
                    raise ValueError("Resume changes the TPU journal sampling schedule")
            if existing and is_tpu_primary:
                _validate_retained_journal(
                    rank_output / "metrics.jsonl", target_step, args.steps, journal_schedule, tokens_per_step, per_step
                )
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            destination_error = str(exc)
        agree_resume("destination_validation", None, destination_error)
        transfer_info = None
        if checkpoint is None and init_from is not None:
            transfer_target = _CheckpointState(base, fsdp=backend == "fsdp2", full_state_dict=True)
            transfer_info = load_weights_for_transfer(
                init_from, transfer_target, map_location="cpu", target_config=config
            )
        opt_kwargs: dict[str, Any] = {}
        if optimizer_name == "muon_clip" and qk_clip_tau > 0:
            opt_kwargs["tau"] = qk_clip_tau
        elif optimizer_name == "schedule_free":
            opt_kwargs["warmup_steps"] = 0  # The shared learning_rate schedule already applies warmup.
        elif optimizer_name == "contra_soft_muon":
            opt_kwargs["total_steps"] = args.steps
        if getattr(args, "muon_scale_mode", None) is not None:
            opt_kwargs["scale_mode"] = args.muon_scale_mode
            if args.muon_scale_mode == "annealed_mup":
                opt_kwargs.setdefault("total_steps", args.steps)
        use_fused_adamw = bool(speedup_spec["fused_adamw"] and supports_fused_adamw(base, device=device))
        if use_fused_adamw:
            opt_kwargs["fused"] = True
        elif tpu is not None and "capturable" in inspect.signature(torch.optim.AdamW).parameters:
            opt_kwargs["capturable"] = True
        speedup_report["fused_adamw_active"] = use_fused_adamw
        if adam_lr is not None:
            opt_kwargs["adam_lr"] = float(adam_lr)
        optimizer = build_optimizer(base, name=optimizer_name, lr=args.lr, weight_decay=args.weight_decay, **opt_kwargs)
        if adam_lr is not None and optimizer_name == "adamw":
            for group in optimizer.param_groups:
                if "role" in group and group["role"] != "matrix_muon":
                    group["lr"] = float(adam_lr)
        for group in optimizer.param_groups:
            group["base_lr_scale"] = (float(group.get("lr", args.lr)) / float(args.lr)) if args.lr > 0 else 1.0
        base_lr_scales = [group["base_lr_scale"] for group in optimizer.param_groups]
        if optimizer_name in ("muont", "adamt"):
            attach_toner_activation_hooks(base)
        if backend == "fsdp2":
            _validate_fsdp2_optimizer(optimizer)
        checkpoint_optimizer = _CheckpointState(base, optimizer, fsdp=backend == "fsdp2")
        initial_group_lrs = [group.get("lr") for group in optimizer.param_groups]
        if checkpoint:
            if backend == "fsdp2":
                state = _load_fsdp2_checkpoint(
                    checkpoint,
                    base,
                    optimizer,
                    checkpoint_optimizer,
                    stream=stream,
                    compatibility=compatibility,
                    rank=rank,
                )
            else:
                load_error = None
                try:
                    state = load_checkpoint(
                        checkpoint,
                        checkpoint_model,
                        checkpoint_optimizer,
                        data_stream=stream,
                        map_location="cpu",
                        **compatibility,
                    )
                    if tpu and "xla_rng_state" not in state:
                        raise ValueError("Checkpoint lacks XLA RNG state")
                except Exception as exc:
                    if not tpu_multihost and not distributed:
                        raise
                    load_error = f"{type(exc).__name__}: {exc}"
                agree_resume("checkpoint_restore", state["step"], load_error)
            for group, scale in zip(optimizer.param_groups, base_lr_scales):
                group["base_lr_scale"] = scale
            base.set_step(int(state["step"]))
            if tpu:
                from tinyarch_lab.backends.tpu_kernels import restore_tpu_checkpoint_state

                restore_tpu_checkpoint_state(base, optimizer, tpu)
                tpu["xla_model"].set_rng_state(state["xla_rng_state"], device=device)
        elif init_from is not None and tpu:
            from tinyarch_lab.backends.tpu_kernels import restore_tpu_checkpoint_state

            restore_tpu_checkpoint_state(base, optimizer, tpu)
        if distributed:
            synced_steps: list[Any] = [None] * world
            torch.distributed.all_gather_object(synced_steps, int(state["step"]))
            if len(set(synced_steps)) != 1:
                raise ValueError(f"Multi-rank resume step mismatch after load: {synced_steps}")
        wsm_checkpoints: list[str] = list(state.get("wsm_checkpoints", ()))
        saved_forensics = state.pop("spike_forensics", None)
        saved_spike_counters = state.pop("spike_counters", None)
        saved_health_monitor = state.pop("health_monitor", None)
        public_config = config.to_dict()
        metadata = {
            **compatibility,
            "config": public_config,
            "protocol": protocol,
            "source_fingerprint": source_fingerprint,
            "backend": backend,
            "world_size": world,
            "parity": parity,
            "cost_audit": audit,
            "tier": "T0" if (args.dataset == "synthetic" and data_mix is None) else "unclassified",
        }
        if tpu:
            tpu_sharding_audit = audit_tpu_sharding_bytes(base, tpu)
            if is_tpu_primary and tpu_fsdp > 1 and not tpu_sharding_audit["fsdp_verified"]:
                print("TPU FSDP requested, but the sharding audit found no sharded parameter bytes.", file=sys.stderr)
            chip_type = getattr(args, "tpu_chip_type", "v6e")
            model_step_flops = tokens_per_step * (audit["forward_flops_per_token"] + audit["backward_flops_per_token"])
            tpu_roofline = compute_tpu_roofline_summary(
                config,
                tpu["plan"],
                chip_type=chip_type,
                step_flops=model_step_flops,
            )
            tpu_infra = {
                "sharding": tpu_sharding_audit,
                "roofline": tpu_roofline,
                "kernels": tpu_kernel_dispatch_status(),
            }
            metadata["tpu_infra"] = tpu_infra
            metadata["tpu_topology"] = tpu_topology
            metadata["journal_schedule"] = journal_schedule
            if corpus_digest is not None:
                metadata["corpus_manifest_sha256"] = corpus_digest
        if parent_sha256 is not None:
            metadata["parent_checkpoint_sha256"] = parent_sha256
        if transfer_info is not None:
            metadata["transfer"] = transfer_info
        elif checkpoint is not None:
            if previous is not None and previous.get("transfer") is not None:
                metadata["transfer"] = previous["transfer"]
            if "transfer" not in metadata and init_from is not None:
                metadata["transfer"] = load_weights_for_transfer(
                    init_from, None, map_location="cpu", target_config=config
                )
        if speedups_mode != "none":
            metadata["speedups"] = speedup_report
        validation = _validation_batches(config, args)
        if not validation:
            raise ValueError("Validation split contains no usable transitions")
        monitor = InternalHealthMonitor() if telemetry_every > 0 else None
        persistent_suite = None
        if monitor is not None and telemetry_profile == "full":
            from tinyarch_lab.diagnostics.monitors import MonitorSuite

            persistent_suite = MonitorSuite(base)
        if monitor is not None:
            if isinstance(saved_health_monitor, dict) and hasattr(monitor, "load_state_dict"):
                monitor.load_state_dict(saved_health_monitor)
            else:
                monitor.record_initial_anchors(base)
            if getattr(monitor, "_init_role_norms", None) is None:
                monitor.record_initial_anchors(base)
        forensics = SpikeForensicsTracker()
        if isinstance(saved_forensics, dict):
            forensics.load_state_dict(saved_forensics)
        grad_clip_hist: deque[float] = deque(maxlen=128)
        grad_spike_hist: deque[float] = deque(maxlen=128)
        olmo_spike_hist: deque[float] = deque(maxlen=1000)
        if isinstance(saved_spike_counters, dict):
            grad_clip_hist.extend(float(x) for x in saved_spike_counters.get("grad_clip_hist", ()))
            grad_spike_hist.extend(float(x) for x in saved_spike_counters.get("grad_spike_hist", ()))
            olmo_spike_hist.extend(float(x) for x in saved_spike_counters.get("olmo_spike_hist", ()))
        qk_clip_bounds = _ensure_qk_clip_monitor(base) if (qk_clip_tau > 0 and optimizer_name != "muon_clip") else None
        sim_ctx = (
            (lambda: precision_sim_context(base, config.precision_sim, stochastic_rounding=config.stochastic_rounding))
            if getattr(config, "precision_sim", "fp32") != "fp32"
            else nullcontext
        )
        destination_validated = True
        shared_output = output if world > 1 else output / "fsdp2-shared"
        logger = None
        with coordinated_write("initialize_journal"):
            if is_tpu_primary:
                if checkpoint or existing:
                    _rewind_future_checkpoints(rank_output, int(state["step"]), checkpoint_path=checkpoint)
                logger = MetricsLogger(rank_output)
                logger.rewind_events(state["step"])
                write_provenance(rank_output, metadata)
                write_run_status(rank_output, {"status": "running", "step": state["step"]})
            if backend == "fsdp2" and rank == 0 and (checkpoint or existing):
                _rewind_future_checkpoints(shared_output, int(state["step"]), shared=True)
        started = time.monotonic()

        preempted = False
        if is_main_thread:

            def _on_preempt(_signum, _frame):
                nonlocal preempted
                preempted = True

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_preempt)
            if hasattr(signal, "SIGUSR1"):
                prev_sigusr1 = signal.getsignal(signal.SIGUSR1)
                signal.signal(signal.SIGUSR1, _on_preempt)

        record: dict[str, Any] | None = None
        with coordinated_write("initialize_tracker"):
            if rank == 0 and is_tpu_primary:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                    try:
                        mixed_precision_active = torch.is_autocast_enabled(device.type)
                    except TypeError:
                        # Older PyTorch releases expose separate per-device queries.
                        query = getattr(torch, f"is_autocast_{device.type}_enabled", torch.is_autocast_enabled)
                        mixed_precision_active = query()
                record = build_resolved_run_record(
                    model=base,
                    optimizer=optimizer,
                    config=config,
                    args=args,
                    backend=backend,
                    world_size=world,
                    mixed_precision_active=mixed_precision_active,
                    config_fingerprint=config.fingerprint,
                    source_fingerprint=metadata["source_fingerprint"],
                )
                for group, initial_lr in zip(record["resolved"]["optimizer_param_groups"], initial_group_lrs):
                    group["lr"] = initial_lr if isinstance(initial_lr, (int, float)) else None
                if previous_record is not None or checkpoint is not None:
                    restart = {"step": int(state["step"]), "launch_args": record["provenance"]["launch_args"]}
                    if previous_record is not None:
                        record = previous_record
                    record.setdefault("restarts", []).append(restart)
                if tpu:
                    record["provenance"]["tpu_infra"] = tpu_infra
                    if state["step"] < args.steps or "tpu_infra" not in record:
                        record["tpu_infra"] = tpu_infra
                        record.pop("xla_metrics", None)
                        record.pop("achieved_mfu", None)
                atomic_json(record_path, record)
                tracker = ExperimentTracker(
                    rank_output,
                    backends=site["trackers"],
                    wandb_mode=site["wandb_mode"],
                    swanlab_mode=site["swanlab_mode"],
                    project=getattr(args, "tracker_project", "tinyarch_lab"),
                    run_name=getattr(args, "run_name", None),
                    config_record=record,
                    resume_step=int(state["step"]),
                    manage_jsonl=False,
                )

        def _sync_any_rank(flag: bool) -> bool:
            if not distributed:
                return bool(flag)
            t = torch.tensor(int(bool(flag)), dtype=torch.int32, device=device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
            return bool(t.item())

        def _set_tpu_telemetry(enabled: bool) -> None:
            if tpu:
                for mod in base.modules():
                    mod._collect_telemetry = enabled

        def close_tracker(exit_code):
            nonlocal tracker
            current, tracker = tracker, None
            if current is not None:
                current.close(exit_code=exit_code)

        def _opt_eval_ctx():
            if hasattr(optimizer, "eval_mode"):
                return optimizer.eval_mode()
            return nullcontext()

        def _run_validation_eval() -> dict:
            eval_ctx = _opt_eval_ctx()
            used_fallback = not hasattr(optimizer, "eval_mode")
            eval_autocast = (
                torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=args.bf16) if tpu else nullcontext()
            )
            with eval_ctx:
                if used_fallback and hasattr(optimizer, "eval"):
                    optimizer.eval()
                try:
                    _set_tpu_telemetry(False)
                    with sim_ctx(), eval_autocast:
                        metrics = evaluate_bpb_and_cdf(model, validation)
                finally:
                    if used_fallback and hasattr(optimizer, "train"):
                        optimizer.train()
            if distributed:
                # Every rank evaluates the same fixed corpus. Average NLL/counts
                # across ranks instead of summing world_size copies.
                totals = torch.tensor(
                    [metrics["val_loss"] * metrics["num_tokens"], metrics["num_tokens"], metrics["num_bytes"]],
                    dtype=torch.float64,
                    device=device,
                )
                torch.distributed.all_reduce(totals)
                nll, count, byte_count = (val / world for val in totals.tolist())
                metrics.update(
                    val_loss=nll / count,
                    val_bpb=nll / (byte_count * math.log(2)),
                    num_tokens=int(round(count)),
                    num_bytes=byte_count,
                )
            return metrics

        def _materialize_cpu_state(obj):
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu()
            if isinstance(obj, dict):
                return {k: _materialize_cpu_state(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_materialize_cpu_state(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_materialize_cpu_state(v) for v in obj)
            return obj

        class _StaticStateDict:
            def __init__(self, state_dict_payload):
                self._state_dict_payload = state_dict_payload

            def state_dict(self):
                return self._state_dict_payload

        last_saved_step = int(state["step"]) if checkpoint is not None else 0
        pending_nonfinite = None

        def checkpoint_now():
            nonlocal last_saved_step
            ctx = _opt_eval_ctx()
            used_fallback = not hasattr(optimizer, "eval_mode")
            with ctx:
                if used_fallback and hasattr(optimizer, "eval"):
                    optimizer.eval()
                try:
                    if wsm_merge_window > 0:
                        name = f"step-{state['step']}"
                        if not wsm_checkpoints or wsm_checkpoints[-1] != name:
                            wsm_checkpoints.append(name)
                        del wsm_checkpoints[:-wsm_merge_window]
                        state["wsm_checkpoints"] = list(wsm_checkpoints)
                    if tpu:
                        mark_step(tpu)
                        state["xla_rng_state"] = int(tpu["xla_model"].get_rng_state(device=device))
                    ckpt_state = {**state, "config": public_config}
                    if tpu:
                        ckpt_state["tpu_topology"] = tpu_topology
                        if corpus_digest is not None:
                            ckpt_state["corpus_manifest_sha256"] = corpus_digest
                    if monitor is not None and hasattr(monitor, "state_dict"):
                        ckpt_state["health_monitor"] = _json_safe(monitor.state_dict())
                    if forensics is not None:
                        ckpt_state["spike_forensics"] = _json_safe(forensics.state_dict())
                    ckpt_state["spike_counters"] = {
                        "grad_clip_hist": list(grad_clip_hist),
                        "grad_spike_hist": list(grad_spike_hist),
                        "olmo_spike_hist": list(olmo_spike_hist),
                    }
                    rank_ckpt_dir = rank_output / "checkpoints" / f"step-{state['step']}"
                    if backend == "fsdp2":
                        _save_fsdp2_checkpoint(
                            base,
                            optimizer,
                            shared_ckpt_dir=shared_output / "checkpoints" / f"step-{state['step']}",
                            rank_ckpt_dir=rank_ckpt_dir,
                            ckpt_state=ckpt_state,
                            stream=stream,
                            compatibility=compatibility,
                            rank=rank,
                        )
                    elif tpu:
                        # Collective TransferFromDevice across all TPU hosts before primary-only disk write.
                        model_cpu = _materialize_cpu_state(checkpoint_model.state_dict())
                        opt_cpu = _materialize_cpu_state(checkpoint_optimizer.state_dict())
                        with coordinated_write("checkpoint_write"):
                            if is_tpu_primary:
                                save_checkpoint(
                                    rank_ckpt_dir,
                                    _StaticStateDict(model_cpu),
                                    _StaticStateDict(opt_cpu),
                                    ckpt_state,
                                    data_stream=stream,
                                    **compatibility,
                                )
                    elif is_tpu_primary:
                        save_checkpoint(
                            rank_ckpt_dir,
                            checkpoint_model,
                            checkpoint_optimizer,
                            ckpt_state,
                            data_stream=stream,
                            **compatibility,
                        )
                finally:
                    if used_fallback and hasattr(optimizer, "train"):
                        optimizer.train()
            last_saved_step = int(state["step"])

        def _step_output_z_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            logits_f = logits.float()
            per_tok = logits_f.logsumexp(-1).square()
            if pack_mode == "varlen":
                valid_mask = targets.ne(-100)
                return (per_tok * valid_mask).sum() / valid_mask.sum().clamp_min(1)
            return per_tok.mean()

        last_val_metrics = None
        previous_log_step = int(state["step"])
        logged_training_time = 0.0
        tpu_training_time = 0.0
        profiling_active = False
        accounting = []
        from tinyarch_lab.audit_run import sample_training_step

        def set_tpu_profiling(active):
            nonlocal profiling_active
            if active == profiling_active:
                return
            with coordinated_write("tpu_profiling"):
                if is_tpu_primary:
                    if active:
                        profiling.enter_context(tpu_profiler_context(profile_dir))
                    else:
                        profiling.close()
            profiling_active = active

        def write_final_tpu_record():
            if tpu is None or record is None:
                return
            steps_run = int(state["step"]) - target_step
            if not steps_run and "xla_metrics" in record:
                return
            roofline = compute_tpu_roofline_summary(
                config,
                tpu["plan"],
                chip_type=chip_type,
                step_flops=model_step_flops,
                step_time_sec=tpu_training_time / steps_run if steps_run else None,
            )
            record["tpu_infra"] = {**tpu_infra, "roofline": roofline}
            record["xla_metrics"] = collect_xla_metrics()
            record["achieved_mfu"] = roofline["achieved_mfu"]
            atomic_json(record_path, record)

        for step in range(int(state["step"]) + 1, args.steps + 1):
            if not tpu and _sync_any_rank(preempted):
                cur_step = int(state["step"])
                if save_checkpoints_enabled and cur_step > last_saved_step:
                    checkpoint_now()
                if is_tpu_primary:
                    write_run_status(rank_output, {"status": "paused", "step": cur_step, "reason": "preempted"})
                tracker_exit_code = 3
                return {"status": "paused", "step": cur_step, "reason": "preempted", "exit_code": 3}
            if profile_dir is not None:
                set_tpu_profiling(not profile_ranges or any(first <= step <= last for first, last in profile_ranges))
            step_start = time.monotonic()
            model.train()
            if hasattr(optimizer, "train"):
                optimizer.train()
            base.set_step(step)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(
                step,
                args.steps,
                args.lr,
                args.warmup_steps,
                args.lr_schedule,
                decay_steps=decay_steps,
                min_lr_ratio=min_lr_ratio,
            )
            lr_ratio = (lr / args.lr) if args.lr > 0 else 1.0
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("base_lr_scale", 1.0)
                if "lr_ratio" in group:
                    group["lr_ratio"] = lr_ratio
            will_sync_step = (not tpu) or (
                journal_schedule is not None and sample_training_step(step, args.steps, journal_schedule)
            )
            collect_tele = (
                monitor is not None and telemetry_every > 0 and step % telemetry_every == 0 and will_sync_step
            )
            _set_tpu_telemetry(bool(collect_tele))
            loss_value = ce_value = aux_value = 0.0
            last_outputs = None
            last_targets = None
            if collect_tele and persistent_suite is not None:
                persistent_suite.reset(preserve_bias_history=True)
            hook_context = (
                DiagnosticsHookSession(
                    base,
                    include_extended_monitors=(telemetry_profile == "full"),
                    extended_suite=persistent_suite,
                )
                if collect_tele
                else nullcontext()
            )
            sampled_nll = []
            nll_quota, extra = divmod(65536, args.grad_accum)
            step_max_logits: dict[int, float] = {}
            if qk_clip_bounds is not None:
                qk_clip_bounds.clear()

            non_blocking = device.type == "cuda" and speedup_spec["pin_memory"]
            loss_acc = ce_acc = aux_acc = None
            if pack_mode == "varlen":
                microbatches = (
                    prefetcher.prefetch_step(args.grad_accum)
                    if prefetcher is not None
                    else [stream.batch() for _ in range(args.grad_accum)]
                )
                valid_counts = [int(mb[1].ne(-100).sum().item()) for mb in microbatches]
                local_valid = sum(valid_counts)
                if distributed:
                    v_tensor = torch.tensor([local_valid], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(v_tensor)
                    global_valid = float(v_tensor.item())
                    if global_valid <= 0:
                        raise ValueError("At least one valid token is required")
                    loss_denom = global_valid / world
                else:
                    if local_valid <= 0:
                        raise ValueError("At least one valid token is required")
                    global_valid = float(local_valid)
                    loss_denom = float(local_valid)
                micro_losses, micro_ces, micro_auxs = [], [], []
                with hook_context as hook_session:
                    for micro, ((x, y, cu_seqlens), valid_cnt) in enumerate(zip(microbatches, valid_counts)):
                        x = x.to(device, non_blocking=non_blocking)
                        y = y.to(device, non_blocking=non_blocking)
                        cu_seqlens = cu_seqlens.to(device, non_blocking=non_blocking)
                        sync = (
                            dist_wrapper.no_sync()
                            if distributed and backend == "ddp" and micro + 1 < args.grad_accum
                            else nullcontext()
                        )
                        if backend == "fsdp2":
                            dist_wrapper.set_requires_gradient_sync(micro + 1 == args.grad_accum)
                        with sync:
                            with (
                                sim_ctx(),
                                torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16),
                            ):
                                outputs = model(x, y, cu_seqlens=cu_seqlens, collect_telemetry=collect_tele)
                                raw_loss = outputs["loss"]
                                if z_loss_coef > 0 and not hasattr(config, "lm_z_loss_coef"):
                                    raw_loss = raw_loss + z_loss_coef * _step_output_z_loss(outputs["logits"], y)
                                scaled_loss = raw_loss * (valid_cnt / loss_denom)
                            if _sync_any_rank(not bool(torch.isfinite(scaled_loss))):
                                raise FloatingPointError("Non-finite training loss")
                            scaled_loss.backward()
                        last_outputs = outputs
                        if collect_tele and (limit := nll_quota + (micro < extra)):
                            sampled_nll.append(_sample_token_nll(outputs["logits"], y, limit))
                        last_targets = y
                        micro_losses.append(raw_loss.detach())
                        micro_ces.append(outputs["ce_loss"].detach())
                        micro_auxs.append(outputs["aux_loss"].detach())
                        if qk_clip_tau > 0 and optimizer_name != "muon_clip":
                            for k, v in _extract_max_logits_by_layer(base, outputs).items():
                                step_max_logits[k] = max(step_max_logits.get(k, float("-inf")), v)
                        if tpu and args.grad_accum > 1 and micro + 1 < args.grad_accum:
                            mark_step(tpu)
                if distributed:
                    w_loss = sum(float(val) * c for val, c in zip(micro_losses, valid_counts) if c > 0)
                    w_ce = sum(float(val) * c for val, c in zip(micro_ces, valid_counts) if c > 0)
                    w_aux = sum(float(val) * c for val, c in zip(micro_auxs, valid_counts) if c > 0)
                    sums = torch.tensor([w_loss, w_ce, w_aux], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(sums)
                    loss_value, ce_value, aux_value = (val / global_valid for val in sums.tolist())
                else:
                    loss_value = float(accumulate_varlen_token_loss(micro_losses, valid_counts))
                    ce_value = float(accumulate_varlen_token_loss(micro_ces, valid_counts))
                    aux_value = float(accumulate_varlen_token_loss(micro_auxs, valid_counts))
            else:
                microbatch_iter: Any = (
                    prefetcher.iter_batches(args.grad_accum)
                    if prefetcher is not None
                    else (stream.batch() for _ in range(args.grad_accum))
                )
                with closing(microbatch_iter), hook_context as hook_session:
                    for micro, (x, y) in enumerate(microbatch_iter):
                        if tpu:
                            x, y = shard_tensor(x, tpu, is_batch=True), shard_tensor(y, tpu, is_batch=True)
                        else:
                            x = x.to(device, non_blocking=non_blocking)
                            y = y.to(device, non_blocking=non_blocking)
                        sync = (
                            dist_wrapper.no_sync()
                            if distributed and backend == "ddp" and micro + 1 < args.grad_accum
                            else nullcontext()
                        )
                        if backend == "fsdp2":
                            dist_wrapper.set_requires_gradient_sync(micro + 1 == args.grad_accum)
                        with sync:
                            with (
                                sim_ctx(),
                                torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16),
                            ):
                                outputs = model(x, y, collect_telemetry=collect_tele)
                                raw_loss = outputs["loss"]
                                if z_loss_coef > 0 and not hasattr(config, "lm_z_loss_coef"):
                                    raw_loss = raw_loss + z_loss_coef * _step_output_z_loss(outputs["logits"], y)
                                loss = raw_loss / args.grad_accum
                            if not tpu and _sync_any_rank(not bool(torch.isfinite(loss))):
                                raise FloatingPointError("Non-finite training loss")
                            loss.backward()
                        last_outputs = outputs
                        if collect_tele and (limit := nll_quota + (micro < extra)):
                            sampled_nll.append(_sample_token_nll(outputs["logits"], y, limit))
                        last_targets = y
                        ce_step = outputs["ce_loss"].detach() / args.grad_accum
                        aux_step = outputs["aux_loss"].detach() / args.grad_accum
                        if tpu:
                            loss_acc = loss.detach() if loss_acc is None else (loss_acc + loss.detach())
                            ce_acc = ce_step if ce_acc is None else (ce_acc + ce_step)
                            aux_acc = aux_step if aux_acc is None else (aux_acc + aux_step)
                        else:
                            loss_value += float(loss.detach())
                            ce_value += float(ce_step)
                            aux_value += float(aux_step)
                        if qk_clip_tau > 0 and optimizer_name != "muon_clip":
                            for k, v in _extract_max_logits_by_layer(base, outputs).items():
                                step_max_logits[k] = max(step_max_logits.get(k, float("-inf")), v)
                        if tpu and args.grad_accum > 1 and micro + 1 < args.grad_accum:
                            mark_step(tpu)
                if distributed:
                    sums = torch.tensor([loss_value, ce_value, aux_value], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(sums)
                    loss_value, ce_value, aux_value = (val / world for val in sums.tolist())

            if monitor is not None and collect_tele:
                monitor.snapshot_weights(base)
            pre_clip_role_stats = _capture_pre_clip_role_stats(base) if collect_tele else None
            opt_children = getattr(optimizer, "optimizers", [optimizer])
            if any(isinstance(c, MuonH) for c in opt_children):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=False)
                non_hb = [
                    p
                    for c in opt_children
                    for p in (
                        c.non_hyperball_parameters()
                        if isinstance(c, MuonH)
                        else [param for g in c.param_groups for param in g["params"]]
                    )
                    if p.grad is not None
                ]
                if non_hb:
                    torch.nn.utils.clip_grad_norm_(non_hb, args.grad_clip, error_if_nonfinite=False)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=False)
            grad_norm_tensor = grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm

            def _build_tele_outputs(
                _collect=collect_tele,
                _last=last_outputs,
                _nll=sampled_nll,
                _session=hook_session,
            ):
                if not (_collect and _last is not None):
                    return None
                t_out = _session.merge_outputs(_last)
                if _nll:
                    t_out["nll"] = torch.cat(_nll)
                return t_out

            def _observe_forensics(
                _tele_outputs,
                _grad_norm_val,
                _step=step,
                _loss=loss_value,
                _lr=lr,
                _pre_clip_stats=pre_clip_role_stats,
            ):
                return forensics.observe_step(
                    base,
                    _step,
                    _loss,
                    outputs=_tele_outputs,
                    lr=_lr,
                    max_lr=args.lr,
                    weight_decay=args.weight_decay,
                    pre_clip_grad_norm=_grad_norm_val,
                    pre_clip_role_stats=_pre_clip_stats,
                )

            run_forensics = collect_tele or (step % log_every == 0)
            should_sync_tpu = will_sync_step
            if tpu:
                if loss_acc is None or ce_acc is None or aux_acc is None:
                    raise RuntimeError("No microbatches executed during TPU training step")
                bad = ~torch.stack([loss_acc, ce_acc, aux_acc, grad_norm_tensor]).detach().isfinite().all()
                pending_nonfinite = bad if pending_nonfinite is None else pending_nonfinite | bad
                base.update_moe_biases()
                optimizer_step(optimizer, tpu)
                grad_norm_val = 0.0
                tele_outputs = None
                forensics_report = None
                local_nonfinite = False
                if should_sync_tpu:
                    scalars = (
                        torch.stack(
                            [
                                loss_acc.float(),
                                ce_acc.float(),
                                aux_acc.float(),
                                grad_norm_tensor.float(),
                                pending_nonfinite.float(),
                            ]
                        )
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    loss_value, ce_value, aux_value, grad_norm_val, saw_nonfinite = scalars
                    local_nonfinite = bool(saw_nonfinite) or not all(math.isfinite(x) for x in scalars)
                    pending_nonfinite = None
                    if not local_nonfinite:
                        tele_outputs = _build_tele_outputs()
                        prev_grad_ema = forensics._grad_ema
                        forensics_report = _observe_forensics(tele_outputs, grad_norm_val) if run_forensics else None
            else:
                if _sync_any_rank(not bool(torch.isfinite(grad_norm_tensor))):
                    raise FloatingPointError("Non-finite gradient norm")
                grad_norm_val = float(grad_norm_tensor)
                tele_outputs = _build_tele_outputs()
                prev_grad_ema = forensics._grad_ema
                forensics_report = _observe_forensics(tele_outputs, grad_norm_val) if run_forensics else None
                optimizer.step()
                base.update_moe_biases()

            if not (tpu and (not should_sync_tpu or local_nonfinite)):
                grad_clip_hist.append(1.0 if grad_norm_val > args.grad_clip else 0.0)
                if forensics_report is not None:
                    grad_z = forensics_report.get("grad_mad_z")
                    is_grad_spike = (grad_z is not None and grad_z >= forensics.mad_z_thresh) or (
                        prev_grad_ema is not None
                        and math.isfinite(grad_norm_val)
                        and grad_norm_val > 1.8 * prev_grad_ema
                    )
                    is_olmo_spike = is_grad_spike or bool(forensics_report.get("spike_detected"))
                    grad_spike_hist.append(1.0 if is_grad_spike else 0.0)
                    olmo_spike_hist.append(1.0 if is_olmo_spike else 0.0)
            if qk_clip_tau > 0 and optimizer_name != "muon_clip":
                if qk_clip_bounds is not None:
                    for layer_idx, bound in _collect_qk_clip_bounds(qk_clip_bounds).items():
                        step_max_logits.setdefault(layer_idx, bound)
                    qk_clip_bounds.clear()
                apply_qk_clip(base, step_max_logits, tau=qk_clip_tau)
            state.update(
                step=step,
                cumulative_flops=state["cumulative_flops"] + per_step,
                tokens=state["tokens"] + tokens_per_step,
            )
            event = {
                "step": step,
                "train_loss": loss_value,
                "ce_loss": ce_value,
                "aux_loss": aux_value,
                "lr": lr,
                "grad_norm": grad_norm_val,
                "cumulative_flops": state["cumulative_flops"],
                "grad_clip_fraction": (sum(grad_clip_hist) / len(grad_clip_hist)) if grad_clip_hist else 0.0,
                "grad_spike_freq_128": (sum(grad_spike_hist) / len(grad_spike_hist)) if grad_spike_hist else 0.0,
                "olmo_spike_score_1000": (sum(olmo_spike_hist) / len(olmo_spike_hist)) if olmo_spike_hist else 0.0,
            }
            if monitor is not None and collect_tele and tele_outputs is not None:
                tele_dict = monitor.collect_step(
                    base,
                    tele_outputs,
                    step,
                    pre_clip_grad_norm=grad_norm_val,
                    loss=loss_value,
                    lr=lr,
                    optimizer=optimizer,
                    pre_clip_role_stats=pre_clip_role_stats,
                    targets=last_targets,
                )
                for key in ("input_rms", "output_rms", "ffn_dead_channel_frac", "replay_checkpoints"):
                    if key in tele_outputs and key not in tele_dict:
                        value = tele_outputs[key]
                        if isinstance(value, (tuple, list)):
                            if not value:
                                continue
                            value = max(value)
                        tele_dict[key] = value
                if forensics_report is not None:
                    tele_dict["spike_forensics"] = forensics_report
                event["telemetry"] = _json_safe(tele_dict)
            elif forensics_report is not None:
                event["spike_forensics"] = {
                    key: forensics_report[key] for key in ("spike_detected", "root_cause", "benign")
                }
            training_elapsed = time.monotonic() - step_start
            logged_training_time += training_elapsed
            if tpu:
                tpu_training_time += training_elapsed
            if step % args.eval_every == 0 or step == args.steps:
                last_val_metrics = _run_validation_eval()
                event["validation"] = last_val_metrics
            if tpu:
                accounting.append({key: state[key] for key in ("step", "tokens", "cumulative_flops")})
                if not should_sync_tpu:
                    continue
                xla_metrics = collect_xla_metrics()
                event.update(
                    tokens=state["tokens"],
                    accounting=accounting,
                    xla_compile_count=xla_metrics["compile_count"],
                    xla_compile_time_ms=xla_metrics["compile_time_ms"],
                )
                accounting = []
            write_error = None
            if logger is not None and not (tpu and local_nonfinite):
                try:
                    logger.log(event)
                    if tracker is not None:
                        step_time_sec = logged_training_time / (step - previous_log_step)
                        tracker.log(event, step_time_sec=step_time_sec, tokens_per_step=tokens_per_step)
                        previous_log_step, logged_training_time = step, 0.0
                    atomic_json(
                        rank_output / "budget.json",
                        {**state, "audited_flops_per_step": per_step, "optimizer": optimizer_name},
                    )
                except Exception as exc:
                    if not tpu_multihost:
                        raise
                    write_error = exc
            timed_out = args.max_wall_hours is not None and time.monotonic() - started >= args.max_wall_hours * 3600
            step_preempted = preempted
            if distributed:
                flags = torch.tensor([int(timed_out), int(step_preempted)], dtype=torch.int32, device=device)
                torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
                timed_out, step_preempted = (bool(flag) for flag in flags.tolist())
            elif tpu and controllers is not None:
                mask = (
                    step_preempted * _TPU_PREEMPTED
                    | timed_out * _TPU_WALL_BUDGET
                    | local_nonfinite * _TPU_NONFINITE
                    | (write_error is not None) * _TPU_WRITE_ERROR
                )
                for peer in controllers.values(f"step_control_{step}", mask):
                    mask |= peer
                if mask & _TPU_WRITE_ERROR:
                    raise RuntimeError("TPU step journal, tracker or budget write failed") from write_error
                if mask & _TPU_NONFINITE:
                    raise FloatingPointError("Non-finite training loss or gradient norm")
                step_preempted = bool(mask & _TPU_PREEMPTED)
                timed_out = bool(mask & _TPU_WALL_BUDGET)
            should_pause = timed_out or step_preempted
            if save_checkpoints_enabled and (step % args.save_every == 0 or step == args.steps or should_pause):
                checkpoint_now()
            if should_pause:
                reason = "preempted" if step_preempted else "wall_budget"
                status_payload = {"status": "paused", "step": step, "reason": reason}
                set_tpu_profiling(False)
                with coordinated_write("pause_status"):
                    close_tracker(3)
                    if is_tpu_primary:
                        if tpu:
                            write_final_tpu_record()
                        write_run_status(rank_output, status_payload)
                tracker_exit_code = 3
                return (
                    {**status_payload, "exit_code": 3}
                    if step_preempted
                    else {"status": "paused", "step": step, "exit_code": 3}
                )

        set_tpu_profiling(False)
        ran_steps = state["step"] > target_step
        if (tpu or distributed) and last_val_metrics is None:
            last_val_metrics = _run_validation_eval()
        with coordinated_write("final_artifacts"):
            wsm_summary = None
            if wsm_merge_window > 0 and wsm_checkpoints and is_tpu_primary:
                merger = WSMCheckpointMerger()
                for ckpt_name in wsm_checkpoints[-wsm_merge_window:]:
                    ckpt_dir = rank_output / "checkpoints" / ckpt_name
                    verify_checkpoint(ckpt_dir)
                    merger.update(torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
                _save_tensor(rank_output / "wsm_merged.pt", merger.merge())
                wsm_summary = {
                    "window": wsm_merge_window,
                    "num_checkpoints": merger.num_checkpoints,
                    "checkpoints": wsm_checkpoints[-wsm_merge_window:],
                    "artifact": "wsm_merged.pt",
                }

            if is_tpu_primary:
                if tpu:
                    write_final_tpu_record()
                last_val = last_val_metrics
                if last_val is None or not ran_steps:
                    metrics_path = rank_output / "metrics.jsonl"
                    if metrics_path.is_file():
                        lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        if lines:
                            last_val = json.loads(lines[-1]).get("validation", last_val)
                if last_val is None and (rank_output / "bpb_final.json").is_file():
                    last_val = json.loads((rank_output / "bpb_final.json").read_text(encoding="utf-8"))
                if last_val is None:
                    last_val = _run_validation_eval()
                atomic_json(rank_output / "bpb_final.json", last_val)
                if not ran_steps:
                    atomic_json(
                        rank_output / "budget.json",
                        {**state, "audited_flops_per_step": per_step, "optimizer": optimizer_name},
                    )
            final_status = {"status": "complete", **state}
            if parent_sha256 is not None:
                final_status["parent_checkpoint_sha256"] = parent_sha256
            if wsm_summary is not None:
                final_status["wsm_merged"] = wsm_summary
            close_tracker(0)
            if is_tpu_primary:
                write_run_status(rank_output, final_status)
        tracker_exit_code = 0
        return final_status
    except Exception as exc:
        is_nonfinite = isinstance(exc, FloatingPointError) or (
            isinstance(exc, RuntimeError) and "non-finite" in str(exc).lower()
        )
        if is_tpu_primary and destination_validated:
            try:
                write_run_status(
                    rank_output,
                    {
                        "status": "failed",
                        "step": state["step"],
                        "error_type": type(exc).__name__,
                        "nonfinite": is_nonfinite,
                    },
                )
            except Exception as status_error:
                print(f"Could not record training failure: {status_error}", file=sys.stderr)
        raise
    finally:
        try:
            if tpu_checkpoint_model is not None:
                unwrap_tpu_activation_checkpointing(tpu_checkpoint_model)
            profiling.close()
        finally:
            if controllers is not None:
                controllers.close()
            if tracker is not None:
                tracker.close(exit_code=tracker_exit_code)
            if is_main_thread:
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sigusr1 is not None and hasattr(signal, "SIGUSR1"):
                    signal.signal(signal.SIGUSR1, prev_sigusr1)
            if prefetcher is not None:
                prefetcher.close()
            if backend in ("ddp", "fsdp2") and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_train_arguments(parser)
    try:
        result = train(parser.parse_args(argv))
    except FloatingPointError as exc:
        print(f"FloatingPointError: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(result, allow_nan=False))
    return result.get("exit_code", 0)


if __name__ == "__main__":
    raise SystemExit(main())
