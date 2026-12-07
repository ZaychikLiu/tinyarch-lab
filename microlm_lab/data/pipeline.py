"""Deterministic local shard streaming, boundary-aware packing and split isolation."""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import IterableDataset

from .tokenizer import ByteTokenizer


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant in shard: {value}")


class _EncodedDocument(list):
    def __init__(self, ids, byte_lengths):
        super().__init__(ids)
        if len(ids) != len(byte_lengths) or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in byte_lengths
        ):
            raise ValueError("Source byte lengths must be nonnegative integers aligned with token IDs")
        self.byte_lengths = byte_lengths


class _FlatTokenChunk(list):
    """A contiguous token chunk without recoverable document boundaries."""

    def tolist(self):
        return self[:]

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return _FlatTokenChunk(value) if isinstance(key, slice) else value


class _FlatTokenArray(np.ndarray):
    """NumPy view for concatenation consumers, with the same boundary metadata as list chunks."""

    def tolist(self):
        return _FlatTokenChunk(super().tolist())


class ShardDataset(IterableDataset):
    """Re-iterable local documents in sorted shard order; no implicit shuffling.

    Text files stream one line/document at a time (newlines are preserved).
    JSONL/Parquet use ``text_key`` or a pre-tokenized ``tokens_key`` column.
    Headerless binary files require an explicit known uint16/uint32 layout;
    ``binary_dtype`` defaults to little-endian uint16. Binary chunk boundaries
    are storage boundaries, not known document boundaries. No EOS is inserted
    here. DataLoader workers partition shards deterministically; distributed
    ranks can use ``rank`` and ``world_size``.
    """

    def __init__(
        self,
        shards,
        tokenizer=None,
        *,
        binary_dtype="uint16",
        chunk_size=65536,
        text_key="text",
        tokens_key="input_ids",
        rank=0,
        world_size=1,
        return_numpy=False,
        with_byte_lengths=False,
    ):
        super().__init__()
        if isinstance(shards, (str, Path)):
            shards = [shards]
        self.shards = tuple(sorted((Path(p) for p in shards), key=str))
        if not self.shards:
            raise ValueError("At least one shard is required")
        if len({p.resolve() for p in self.shards}) != len(self.shards):
            raise ValueError("Duplicate shards")
        for path in self.shards:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix.lower() not in {".txt", ".jsonl", ".bin", ".parquet"}:
                raise ValueError(f"Unsupported shard format: {path.suffix}")
        dtypes = {"uint16": "<u2", "uint32": "<u4", "<u2": "<u2", "<u4": "<u4"}
        if binary_dtype not in dtypes:
            raise ValueError("binary_dtype must be uint16 or uint32 (little-endian)")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if (
            isinstance(world_size, bool)
            or isinstance(rank, bool)
            or not isinstance(world_size, int)
            or not isinstance(rank, int)
            or not 0 <= rank < world_size
        ):
            raise ValueError("Require world_size > 0 and 0 <= rank < world_size")
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self.binary_dtype, self.chunk_size = dtypes[binary_dtype], chunk_size
        self.text_key, self.tokens_key = text_key, tokens_key
        self.rank, self.world_size = rank, world_size
        self.return_numpy = bool(return_numpy)
        self.with_byte_lengths = bool(with_byte_lengths)
        self._stride_records = len(self.shards) < self.world_size
        self._local_shards = self.shards if self._stride_records else self.shards[self.rank :: self.world_size]
        self._cursor = 0
        self._shard_idx = 0
        self._byte_offset = 0
        self._record_offset = 0
        self._legacy_order = False
        self._identity = self._compute_stream_identity()

    def _encode_text(self, text):
        if self.with_byte_lengths and hasattr(self.tokenizer, "encode_with_byte_lengths"):
            ids, lengths = self.tokenizer.encode_with_byte_lengths(text)
            return _EncodedDocument(ids, lengths)
        return self.tokenizer.encode(text)

    def _record(self, record):
        if not isinstance(record, Mapping):
            raise ValueError("Each record must be a mapping")
        if self.tokens_key in record and record[self.tokens_key] is not None:
            tokens = record[self.tokens_key]
            if not isinstance(tokens, list) or any(
                isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in tokens
            ):
                raise ValueError("Pre-tokenized records must contain a list of nonnegative integers")
            ids = [int(t) for t in tokens]
            if self.with_byte_lengths and record.get("byte_lengths") is not None:
                return _EncodedDocument(ids, record["byte_lengths"])
            return ids
        text = record.get(self.text_key)
        if not isinstance(text, str):
            raise ValueError(f"Record requires string {self.text_key!r} or list {self.tokens_key!r}")
        return self._encode_text(text)

    def _compute_stream_identity(self, *, legacy=False):
        digest = hashlib.sha256()
        if not legacy:
            digest.update(f"total_shards={len(self.shards)};stride={int(self._stride_records)}".encode())
        for path in self.shards if legacy else self._local_shards:
            stat = path.stat()
            size = stat.st_size
            content = hashlib.sha256()
            if not legacy:
                content.update(f"{path.name}:{size}:".encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    content.update(block)
            after = path.stat()
            if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (size, stat.st_mtime_ns, stat.st_ctime_ns):
                raise ValueError("Shard changed while computing its content fingerprint")
            digest.update(content.digest())
        identity = {
            "shards_hash": digest.hexdigest(),
            "rank": self.rank,
            "world_size": self.world_size,
            "binary_dtype": self.binary_dtype,
            "chunk_size": self.chunk_size,
            "text_key": self.text_key,
            "tokens_key": self.tokens_key,
            "tokenizer_hash": getattr(self.tokenizer, "fingerprint", None),
        }
        if not legacy:
            identity["with_byte_lengths"] = self.with_byte_lengths
        return identity

    def _stream_identity(self):
        """Return the original v1 identity, which hashed all shards in path order."""
        return self._compute_stream_identity(legacy=True)

    def state_dict(self):
        """Persist O(1) seekable shard position for a single-process iterator.

        Checkpointable consumers must use num_workers=0; worker-local cursors
        cannot represent prefetched records owned by a parent DataLoader.
        """
        from torch.utils.data import get_worker_info

        if get_worker_info() is not None:
            raise RuntimeError("Checkpoint cursors require num_workers=0")
        payload = {
            "version": 2,
            "cursor": self._cursor,
            **self._identity,
        }
        if self._legacy_order:
            payload["legacy_order"] = True
        else:
            payload.update(
                shard_idx=self._shard_idx,
                byte_offset=self._byte_offset,
                record_offset=self._record_offset,
            )
        return payload

    def load_state_dict(self, state):
        if not isinstance(state, Mapping) or type(state.get("version")) is not int or state["version"] not in (1, 2):
            raise ValueError("Incompatible shard stream state")
        version = state["version"]
        identity = self._stream_identity() if version == 1 else self._compute_stream_identity()
        if any(k not in state or state[k] != v for k, v in identity.items()):
            raise ValueError("Incompatible shard stream state")
        cursor = state.get("cursor")
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            raise ValueError("Invalid shard stream cursor")
        legacy_order = state.get("legacy_order", False)
        if not isinstance(legacy_order, bool):
            raise ValueError("Invalid shard stream legacy_order")
        legacy_order = version == 1 or legacy_order
        if not legacy_order:
            shard_idx = state.get("shard_idx")
            byte_offset = state.get("byte_offset")
            record_offset = state.get("record_offset")
            for val, label in (
                (shard_idx, "shard_idx"),
                (byte_offset, "byte_offset"),
                (record_offset, "record_offset"),
            ):
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError(f"Invalid shard stream {label}")
            assert isinstance(shard_idx, int) and isinstance(byte_offset, int) and isinstance(record_offset, int)
            if shard_idx > len(self._local_shards):
                raise ValueError("Shard stream cursor exceeds available shards")
            if shard_idx == len(self._local_shards):
                if byte_offset != 0 or record_offset != 0:
                    raise ValueError("Invalid shard stream position past last shard")
            else:
                shard_path = self._local_shards[shard_idx]
                shard_size = shard_path.stat().st_size
                if byte_offset > shard_size:
                    raise ValueError("Shard byte_offset exceeds shard size")
                if shard_path.suffix.lower() == ".bin":
                    itemsize = np.dtype(self.binary_dtype).itemsize
                    if byte_offset % itemsize != 0:
                        raise ValueError("Invalid binary shard byte_offset")
            self._cursor = cursor
            self._shard_idx = shard_idx
            self._byte_offset = byte_offset
            self._record_offset = record_offset
        else:
            self._cursor = cursor
            self._shard_idx = 0
            self._byte_offset = 0
            self._record_offset = 0
        self._legacy_order = legacy_order

    def __iter__(self):
        from torch.utils.data import get_worker_info

        if get_worker_info() is not None:
            if self._legacy_order or self._cursor or self._shard_idx or self._byte_offset or self._record_offset:
                raise RuntimeError("Checkpoint cursors require num_workers=0")
            yield from self._records()
            return
        if self._legacy_order:
            # v1 assigned whole shards even when there were fewer shards than ranks.
            # Retain that ordering until this pass finishes, including nested checkpoints.
            start = self._cursor
            count = 0
            for count, (record, _, _, _) in enumerate(
                self._iter_shards(
                    self.shards[self.rank :: self.world_size],
                    legacy_text=True,
                ),
                1,
            ):
                if count <= start:
                    continue
                self._cursor = count
                yield record
            if start > count:
                raise ValueError("Shard stream cursor exceeds available records")
        else:
            stride = self.world_size if self._stride_records else 1
            stride_offset = self.rank if self._stride_records else 0
            for record, s_idx, next_byte, next_rec in self._iter_shards(
                self._local_shards,
                start_shard_idx=self._shard_idx,
                start_byte_offset=self._byte_offset,
                start_record_offset=self._record_offset,
                stride=stride,
                stride_offset=stride_offset,
            ):
                self._cursor += 1
                self._shard_idx = s_idx
                self._byte_offset = next_byte
                self._record_offset = next_rec
                yield record
        self._cursor = 0
        self._shard_idx = 0
        self._byte_offset = 0
        self._record_offset = 0
        self._legacy_order = False

    def _iter_shards(
        self,
        shards,
        *,
        start_shard_idx=0,
        start_byte_offset=0,
        start_record_offset=0,
        stride=1,
        stride_offset=0,
        legacy_text=False,
    ):
        import json

        for s_idx in range(start_shard_idx, len(shards)):
            path = shards[s_idx]
            init_byte = start_byte_offset if s_idx == start_shard_idx else 0
            init_rec = start_record_offset if s_idx == start_shard_idx else 0
            suffix = path.suffix.lower()
            if suffix == ".bin":
                dtype = np.dtype(self.binary_dtype)
                file_size = path.stat().st_size
                if file_size % dtype.itemsize:
                    raise ValueError(f"Binary shard size is not divisible by {dtype.itemsize}: {path.name}")
                token_count = file_size // dtype.itemsize
                first_byte = (token_count * stride_offset // stride) * dtype.itemsize
                end_byte = (token_count * (stride_offset + 1) // stride) * dtype.itemsize
                rec_idx = init_rec
                step_bytes = self.chunk_size * dtype.itemsize
                with path.open("rb") as stream:
                    stream.seek(max(init_byte, first_byte))
                    while stream.tell() < end_byte:
                        raw_bytes = stream.read(min(step_bytes, end_byte - stream.tell()))
                        if not raw_bytes:
                            raise ValueError(f"Truncated binary shard: {path.name}")
                        chunk = np.frombuffer(raw_bytes, dtype=dtype)
                        next_byte = stream.tell()
                        rec_idx += 1
                        arr = chunk.astype(np.int64, copy=False) if chunk.dtype != np.int64 else chunk.copy()
                        yield (
                            (arr.view(_FlatTokenArray) if self.return_numpy else _FlatTokenChunk(arr.tolist())),
                            s_idx,
                            next_byte,
                            rec_idx,
                        )
            elif suffix == ".parquet":
                try:
                    import pyarrow.parquet as pq
                except ImportError as exc:
                    raise ImportError(
                        "Parquet shards require optional package 'pyarrow' (pip install pyarrow)"
                    ) from exc
                with pq.ParquetFile(path) as parquet:
                    col_names = getattr(parquet, "schema_arrow", parquet.schema).names
                    columns = [k for k in (self.text_key, self.tokens_key) if k in col_names]
                    if self.with_byte_lengths and self.tokens_key in columns and "byte_lengths" in col_names:
                        columns.append("byte_lengths")
                    if not columns:
                        raise ValueError("Parquet shard has no text or token column")
                    seen_rows = 0
                    for batch in parquet.iter_batches(batch_size=self.chunk_size, columns=columns):
                        batch_len = len(batch)
                        if seen_rows + batch_len <= init_rec:
                            seen_rows += batch_len
                            continue
                        start_in_batch = max(0, init_rec - seen_rows)
                        rows = batch.to_pylist()[start_in_batch:]
                        seen_rows += start_in_batch
                        for record in rows:
                            cur_idx = seen_rows
                            seen_rows += 1
                            if stride > 1 and (cur_idx % stride) != stride_offset:
                                continue
                            yield self._record(record), s_idx, 0, seen_rows
            elif legacy_text:
                with path.open(encoding="utf-8") as stream:
                    for rec_idx, line in enumerate(stream, 1):
                        if suffix == ".txt":
                            yield self._encode_text(line), s_idx, 0, rec_idx
                        elif line.strip():
                            yield (
                                self._record(json.loads(line, parse_constant=_reject_json_constant)),
                                s_idx,
                                0,
                                rec_idx,
                            )
            else:
                rec_idx = init_rec
                with path.open("rb") as stream:
                    if init_byte:
                        stream.seek(init_byte)
                    while True:
                        raw_line = stream.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8")
                        if suffix == ".txt":
                            if not self.with_byte_lengths:
                                line = line.replace("\r\n", "\n")
                            if stride > 1 and (rec_idx % stride) != stride_offset:
                                rec_idx += 1
                                continue
                            next_byte = stream.tell()
                            rec_idx += 1
                            yield self._encode_text(line), s_idx, next_byte, rec_idx
                        elif line.strip():
                            if stride > 1 and (rec_idx % stride) != stride_offset:
                                rec_idx += 1
                                continue
                            next_byte = stream.tell()
                            rec_idx += 1
                            yield (
                                self._record(json.loads(line, parse_constant=_reject_json_constant)),
                                s_idx,
                                next_byte,
                                rec_idx,
                            )

    def _records(self):
        # torch is a core dependency, but avoid loading it just to import data.
        from torch.utils.data import get_worker_info

        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        if not self._stride_records:
            rank_shards = self.shards[self.rank :: self.world_size]
            if len(rank_shards) >= workers:
                shards = rank_shards[worker_id::workers]
                stride, stride_offset = 1, 0
            else:
                shards = rank_shards
                stride, stride_offset = workers, worker_id
        else:
            rank_shards = self.shards
            if workers == 1:
                shards = rank_shards
                stride, stride_offset = self.world_size, self.rank
            elif len(rank_shards) >= workers:
                shards = rank_shards[worker_id::workers]
                stride, stride_offset = self.world_size, self.rank
            else:
                shards = rank_shards
                stride, stride_offset = self.world_size * workers, self.rank * workers + worker_id
        for record, _, _, _ in self._iter_shards(shards, stride=stride, stride_offset=stride_offset):
            yield record


def pack_sequences_varlen(
    sequences: list[list[int]],
    max_seq_len: int,
    eos_id: int,
    doc_mask_ratio: float = 0.0,
    append_eos: bool | Sequence[bool] = True,
) -> dict:
    """Flatten aligned causal pairs with independent segments of at most max_seq_len.

    Each document gets a terminal EOS if absent when ``append_eos`` is True for
    that sequence (set False for prefix continuations of split documents).
    Chunking preserves every next-token transition (including the last token ->
    EOS), without predicting the next document's first token. ``cu_seqlens`` is
    int32 for varlen kernels; callers MUST pass it to a boundary-aware
    model/kernel to isolate attention. There is no padding or cross-document
    loss. Empty documents have no pairs. ``doc_mask_ratio`` independently inserts
    a block boundary before each interior input token with this probability,
    restricting causal attention to its block. Targets are preserved. Sampling
    uses the torch CPU RNG; zero consumes no RNG and retains the original
    packing. Callers must honor ``cu_seqlens``.
    """
    import torch

    if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool) or max_seq_len < 1:
        raise ValueError("max_seq_len must be a positive integer")
    if isinstance(eos_id, bool) or not isinstance(eos_id, Integral) or eos_id < 0:
        raise ValueError("eos_id must be a nonnegative integer")
    if (
        isinstance(doc_mask_ratio, bool)
        or not isinstance(doc_mask_ratio, (int, float))
        or not math.isfinite(doc_mask_ratio)
        or not 0.0 <= doc_mask_ratio <= 1.0
    ):
        raise ValueError("doc_mask_ratio must be in [0, 1]")
    seq_list = list(sequences)
    if isinstance(append_eos, bool):
        append_flags = [append_eos] * len(seq_list)
    elif isinstance(append_eos, Sequence) and not isinstance(append_eos, (str, bytes)):
        if len(append_eos) != len(seq_list) or any(not isinstance(flag, bool) for flag in append_eos):
            raise ValueError("append_eos sequence must match sequences length and contain only bools")
        append_flags = list(append_eos)
    else:
        raise ValueError("append_eos must be a bool or sequence of bools")
    inputs, targets, cumulative = [], [], [0]
    for sequence, add_eos in zip(seq_list, append_flags):
        if isinstance(sequence, (_FlatTokenChunk, _FlatTokenArray)):
            raise ValueError("varlen packing needs document boundaries; binary and flattened mixture chunks lack them")
        if any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in sequence):
            raise ValueError("Sequences must contain nonnegative integer token IDs")
        tokens = [int(t) for t in sequence]
        if not tokens:
            continue
        if add_eos and tokens[-1] != eos_id:
            tokens.append(int(eos_id))
        for start in range(0, len(tokens) - 1, max_seq_len):
            end = min(start + max_seq_len, len(tokens) - 1)
            offset = len(inputs)
            inputs.extend(tokens[start:end])
            targets.extend(tokens[start + 1 : end + 1])
            if doc_mask_ratio > 0:
                boundaries = torch.rand(end - start - 1) < doc_mask_ratio
                cumulative.extend(offset + i + 1 for i, split in enumerate(boundaries.tolist()) if split)
            cumulative.append(len(inputs))
    lengths = [b - a for a, b in zip(cumulative, cumulative[1:])]
    return {
        "input_ids": torch.tensor(inputs, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "cu_seqlens": torch.tensor(cumulative, dtype=torch.int32),
        "max_seqlen": max(lengths, default=0),
    }


class SplitManager:
    """Reject shared paths, symlinks/hardlinks and identical shard contents.

    This enforces shard-level separation, not semantic deduplication of documents
    across different shards. Manifests are mappings from the three split names
    to path iterables. Content hashing streams files and does not store paths in
    audit ledgers. Instances revalidate before returning a split to detect edits.
    """

    names = ("train", "dev", "heldout_val")

    def __init__(self, manifests=None, *, train=None, dev=None, heldout_val=None):
        if manifests is not None and any(v is not None for v in (train, dev, heldout_val)):
            raise ValueError("Supply either manifests or named split arguments")
        manifests = manifests if manifests is not None else dict(train=train, dev=dev, heldout_val=heldout_val)
        if set(manifests) != set(self.names):
            raise ValueError("Exactly train, dev and heldout_val manifests are required")
        self._manifests = {}
        for name in self.names:
            paths = manifests[name]
            if paths is None or isinstance(paths, (str, Path)):
                raise ValueError(f"{name} must be a nonempty iterable of shard paths")
            self._manifests[name] = tuple(sorted((Path(p).resolve() for p in paths), key=str))
            if not self._manifests[name]:
                raise ValueError(f"Empty {name} manifest")
        self._digest_cache = {}
        self.validate()

    def validate(self):
        seen_paths: dict[Any, str] = {}
        seen_inodes: dict[Any, str] = {}
        seen_hashes: dict[Any, str] = {}
        for name, paths in self._manifests.items():
            for path in paths:
                stat = path.stat()
                if not path.is_file():
                    raise ValueError("Shard must be a file")
                signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                cached = self._digest_cache.get(path)
                if cached is None or cached[0] != signature:
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                    after = path.stat()
                    if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                        raise ValueError("Shard changed during validation")
                    cached = (signature, digest.hexdigest())
                    self._digest_cache[path] = cached
                for seen, key in (
                    (seen_paths, path),
                    (seen_inodes, (stat.st_dev, stat.st_ino)),
                    (seen_hashes, cached[1]),
                ):
                    if key in seen:
                        raise ValueError(f"Shard overlap/duplicate between {seen[key]} and {name}")
                    seen[key] = name
        return True

    def get_shards(self, split):
        if split not in self.names:
            raise ValueError(f"Unknown split: {split}")
        self.validate()
        return self._manifests[split]

    def __getitem__(self, split):
        return self.get_shards(split)


class WeightedMixtureDataset(IterableDataset):
    """Deterministic weighted mixture over named token-sequence domains.

    Each domain maps to ``(source, weight)`` where ``source`` is an iterable of
    token sequences (e.g., ``ShardDataset``) or shard paths. Yields fixed-length
    ``seq_len`` token chunks, wraps exhausted domains while incrementing
    ``epochs_by_domain``, and supports exact deterministic checkpoint replay.
    """

    def __init__(
        self,
        domains: dict[str, tuple[Any, float]],
        seq_len: int,
        seed: int = 42,
        *,
        preserve_doc_boundaries: bool = False,
        eos_token_id: int | None = None,
        max_repeat_epochs: int | None = None,
        schedule_fn: Callable[[int], dict[str, float]] | None = None,
    ):
        super().__init__()
        if not isinstance(domains, Mapping) or not domains:
            raise ValueError("domains must be a nonempty mapping")
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
            raise ValueError("seq_len must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(preserve_doc_boundaries, bool):
            raise ValueError("preserve_doc_boundaries must be a bool")
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool) or not isinstance(eos_token_id, Integral) or int(eos_token_id) < 0
        ):
            raise ValueError("eos_token_id must be a nonnegative integer or None")
        if max_repeat_epochs is not None and (
            isinstance(max_repeat_epochs, bool) or not isinstance(max_repeat_epochs, int) or max_repeat_epochs < 1
        ):
            raise ValueError("max_repeat_epochs must be a positive integer or None")
        if schedule_fn is not None and not callable(schedule_fn):
            raise ValueError("schedule_fn must be callable or None")
        self.seq_len = seq_len
        self.seed = seed
        self.preserve_doc_boundaries = preserve_doc_boundaries
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        self.max_repeat_epochs = max_repeat_epochs
        self.schedule_fn = schedule_fn
        self._domain_names = tuple(sorted(domains))
        self._sources: dict[str, Any] = {}
        self._weights: dict[str, float] = {}
        for name in self._domain_names:
            if not isinstance(name, str) or not name:
                raise ValueError("Domain names must be nonempty strings")
            entry = domains[name]
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(f"Domain {name!r} must map to a (source, weight) pair")
            source, weight = entry
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(f"Domain {name!r} weight must be finite and positive")
            if isinstance(source, (str, Path)):
                source = ShardDataset([source])
            elif isinstance(source, (list, tuple)) and source and all(isinstance(x, (str, Path)) for x in source):
                source = ShardDataset(source)
            elif isinstance(source, (Iterator, bytes, Mapping)) or not isinstance(source, Iterable):
                raise ValueError(f"Domain {name!r} source must be a re-iterable Iterable or shard paths")
            self._sources[name] = source
            self._weights[name] = float(weight)

        self._cumulative_weights = list(itertools.accumulate(self._weights[n] for n in self._domain_names))
        self._rng = random.Random(self.seed)
        self.tokens_by_domain: dict[str, int] = {n: 0 for n in self._domain_names}
        self.epochs_by_domain: dict[str, int] = {n: 0 for n in self._domain_names}
        self.steps_yielded: int = 0
        self.repeat_warnings: list[dict[str, Any]] = []
        self.warnings = self.repeat_warnings
        self.max_repeat_exceeded_domains: set[str] = set()
        self._buffers: dict[str, list[int]] = {n: [] for n in self._domain_names}
        self._raw_cursors: dict[str, int] = {n: 0 for n in self._domain_names}
        self._iterators: dict[str, Any] = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_iterators"] = {}
        return state

    @staticmethod
    def _coerce_tokens(record: Any) -> list[int]:
        if hasattr(record, "tolist") and not isinstance(record, (list, tuple)):
            record = record.tolist()
        if not isinstance(record, Iterable) or isinstance(record, (str, bytes, Mapping)):
            raise ValueError("Domain records must be integer token sequences")
        tokens = []
        for t in record:
            if isinstance(t, bool) or not isinstance(t, Integral) or t < 0:
                raise ValueError("Domain tokens must be nonnegative integers")
            tokens.append(int(t))
        return tokens

    def _active_cum_weights(self, step_idx: int) -> list[float]:
        if self.schedule_fn is None:
            return self._cumulative_weights
        scheduled = self.schedule_fn(step_idx)
        if not isinstance(scheduled, Mapping):
            raise ValueError("schedule_fn must return a mapping of domain weights")
        weights: list[float] = []
        for name in self._domain_names:
            w = float(scheduled.get(name, self._weights[name]))
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Scheduled weight for {name!r} must be finite and nonnegative")
            weights.append(w)
        if sum(weights) <= 0.0:
            raise ValueError("Scheduled mixture weights must have positive sum")
        return list(itertools.accumulate(weights))

    def _record_domain_wrap(self, domain: str, count_stats: bool) -> None:
        if not count_stats:
            return
        self.epochs_by_domain[domain] += 1
        epochs = self.epochs_by_domain[domain]
        exceeded = self.max_repeat_epochs is not None and epochs >= self.max_repeat_epochs
        entry = {
            "domain": domain,
            "epochs_completed": epochs,
            "step": self.steps_yielded,
            "max_repeat_epochs": self.max_repeat_epochs,
            "exceeded_max_repeat_epochs": exceeded,
        }
        self.repeat_warnings.append(entry)
        if exceeded:
            self.max_repeat_exceeded_domains.add(domain)
            warnings.warn(
                f"Domain {domain!r} reached {epochs} completed epochs (max_repeat_epochs={self.max_repeat_epochs})",
                RuntimeWarning,
                stacklevel=3,
            )

    def _ensure_domain_iterator(self, domain: str, iterators: dict[str, Any], raw_cursors: dict[str, int]) -> None:
        if domain not in iterators:
            source = self._sources[domain]
            it = iter(source)
            if not hasattr(source, "load_state_dict"):
                for _ in range(raw_cursors[domain]):
                    next(it)
            iterators[domain] = it

    def _next_document(
        self, domain: str, iterators: dict[str, Any], raw_cursors: dict[str, int], count_stats: bool
    ) -> list[int]:
        self._ensure_domain_iterator(domain, iterators, raw_cursors)
        empty_passes = 0
        while True:
            try:
                record = next(iterators[domain])
            except StopIteration:
                empty_passes += 1
                if empty_passes > 1:
                    raise ValueError(f"Domain {domain!r} yielded no tokens") from None
                self._record_domain_wrap(domain, count_stats)
                raw_cursors[domain] = 0
                iterators[domain] = iter(self._sources[domain])
                continue
            raw_cursors[domain] += 1
            tokens = self._coerce_tokens(record)
            if tokens:
                doc = list(tokens)
                if self.eos_token_id is not None and doc[-1] != self.eos_token_id:
                    doc.append(self.eos_token_id)
                if count_stats:
                    self.tokens_by_domain[domain] += len(doc)
                    self.steps_yielded += 1
                return doc

    def _next_chunk(
        self,
        domain: str,
        iterators: dict[str, Any],
        buffers: dict[str, list[int]],
        raw_cursors: dict[str, int],
        count_stats: bool,
    ) -> list[int]:
        if self.preserve_doc_boundaries:
            return self._next_document(domain, iterators, raw_cursors, count_stats)
        self._ensure_domain_iterator(domain, iterators, raw_cursors)
        buf = buffers[domain]
        empty_passes = 0
        got_tokens_this_pass = False
        while len(buf) < self.seq_len:
            try:
                record = next(iterators[domain])
            except StopIteration:
                if not got_tokens_this_pass:
                    empty_passes += 1
                    if empty_passes > 1:
                        raise ValueError(f"Domain {domain!r} yielded no tokens") from None
                else:
                    empty_passes = 0
                self._record_domain_wrap(domain, count_stats)
                raw_cursors[domain] = 0
                iterators[domain] = iter(self._sources[domain])
                got_tokens_this_pass = False
                continue
            raw_cursors[domain] += 1
            tokens = self._coerce_tokens(record)
            if tokens:
                buf.extend(tokens)
                got_tokens_this_pass = True
                empty_passes = 0
        chunk = _FlatTokenChunk(buf[: self.seq_len])
        del buf[: self.seq_len]
        if count_stats:
            self.tokens_by_domain[domain] += len(chunk)
            self.steps_yielded += 1
        return chunk

    def state_dict(self) -> dict[str, Any]:
        from torch.utils.data import get_worker_info

        if get_worker_info() is not None:
            raise RuntimeError("Checkpoint cursors require num_workers=0")
        return {
            "version": 1,
            "seq_len": self.seq_len,
            "seed": self.seed,
            "weights": dict(self._weights),
            "rng_state": self._rng.getstate(),
            "tokens_by_domain": dict(self.tokens_by_domain),
            "epochs_by_domain": dict(self.epochs_by_domain),
            "steps_yielded": self.steps_yielded,
            "repeat_warnings": [dict(w) for w in self.repeat_warnings],
            "buffers": {k: list(v) for k, v in self._buffers.items()},
            "raw_cursors": dict(self._raw_cursors),
            "domain_states": {
                k: ds.state_dict() if hasattr(ds, "state_dict") else None for k, ds in self._sources.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, Mapping)
            or state.get("version") != 1
            or state.get("seq_len") != self.seq_len
            or state.get("seed") != self.seed
            or state.get("weights") != self._weights
        ):
            raise ValueError("Incompatible mixture dataset state")
        expected_domains = set(self._domain_names)
        for field in ("tokens_by_domain", "epochs_by_domain", "buffers", "raw_cursors", "domain_states"):
            mapping = state.get(field)
            if not isinstance(mapping, Mapping) or set(mapping) != expected_domains:
                raise ValueError(f"Invalid or incomplete {field!r} in mixture dataset state")

        def _nonneg_int(val: Any, label: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Invalid {label} in mixture dataset state")
            return int(val)

        new_tokens = {n: _nonneg_int(state["tokens_by_domain"][n], "tokens_by_domain") for n in self._domain_names}
        new_epochs = {n: _nonneg_int(state["epochs_by_domain"][n], "epochs_by_domain") for n in self._domain_names}
        new_cursors = {n: _nonneg_int(state["raw_cursors"][n], "raw_cursors") for n in self._domain_names}
        new_buffers: dict[str, list[int]] = {}
        for n in self._domain_names:
            raw_buf = state["buffers"][n]
            if not isinstance(raw_buf, list) or any(
                isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in raw_buf
            ):
                raise ValueError("Invalid domain token buffer in mixture dataset state")
            new_buffers[n] = [int(t) for t in raw_buf]

        probe_rng = random.Random()
        try:
            probe_rng.setstate(state["rng_state"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid RNG state in mixture dataset state") from exc

        new_iterators: dict[str, Any] = {}
        for name in self._domain_names:
            ds = self._sources[name]
            ds_state = state["domain_states"][name]
            if hasattr(ds, "load_state_dict"):
                ds.load_state_dict(ds_state)
                new_iterators[name] = iter(ds)
            else:
                it = iter(ds)
                try:
                    for _ in range(new_cursors[name]):
                        next(it)
                except StopIteration as exc:
                    raise ValueError(f"Cursor for domain {name!r} exceeds available records") from exc
                new_iterators[name] = it

        self._rng.setstate(state["rng_state"])
        self.tokens_by_domain = new_tokens
        self.epochs_by_domain = new_epochs
        self.steps_yielded = int(state.get("steps_yielded", sum(new_tokens.values()) // max(1, self.seq_len)))
        self.repeat_warnings = [dict(w) for w in state.get("repeat_warnings", [])]
        self.warnings = self.repeat_warnings
        self.max_repeat_exceeded_domains = {
            str(w["domain"]) for w in self.repeat_warnings if w.get("exceeded_max_repeat_epochs")
        }
        self._buffers = new_buffers
        self._raw_cursors = new_cursors
        self._iterators = new_iterators

    def __iter__(self):
        from torch.utils.data import get_worker_info

        worker = get_worker_info()
        if worker is not None:
            rng = random.Random(self.seed + worker.id)
            iterators = {n: iter(self._sources[n]) for n in self._domain_names}
            buffers: dict[str, list[int]] = {n: [] for n in self._domain_names}
            raw_cursors = {n: 0 for n in self._domain_names}
            worker_steps = 0
            while True:
                cum_w = self._active_cum_weights(worker_steps)
                domain = rng.choices(self._domain_names, cum_weights=cum_w, k=1)[0]
                worker_steps += 1
                yield self._next_chunk(domain, iterators, buffers, raw_cursors, count_stats=False)
        while True:
            cum_w = self._active_cum_weights(self.steps_yielded)
            domain = self._rng.choices(self._domain_names, cum_weights=cum_w, k=1)[0]
            yield self._next_chunk(domain, self._iterators, self._buffers, self._raw_cursors, count_stats=True)
