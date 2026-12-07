"""Deterministic dataset preparation, local shard validation, and pinned manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

CLIMBMIX_DATASET = "karpathy/climbmix-400b-shuffle"
CLIMBMIX_REVISION = "915333b4f8b8684f39aeaafea600fea6f43fb703"
CLIMBMIX_TARGET_TOKENS = 49_152_000_000
_SUPPORTED_LOCAL_SUFFIXES = frozenset({".bin", ".jsonl", ".txt", ".parquet"})
_SPLIT_BINS = (
    ("train", "train/train.bin"),
    ("dev", "dev/dev.bin"),
    ("heldout_val", "heldout_val/heldout_val.bin"),
)
_BINARY_DTYPES = {
    "uint16": ("uint16", "<u2", 65536),
    "<u2": ("uint16", "<u2", 65536),
    "uint32": ("uint32", "<u4", 2**32),
    "<u4": ("uint32", "<u4", 2**32),
}


def _normalize_binary_dtype(binary_dtype: str) -> tuple[str, np.dtype, int]:
    if not isinstance(binary_dtype, str) or binary_dtype not in _BINARY_DTYPES:
        raise ValueError("binary_dtype must be 'uint16' or 'uint32' (little-endian)")
    norm_name, np_spec, max_vocab = _BINARY_DTYPES[binary_dtype]
    return norm_name, np.dtype(np_spec), max_vocab


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    if out_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {out_dir.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tally_record(record: Any, *, idx: int, rel: str) -> tuple[int, bool]:
    if not isinstance(record, dict):
        raise ValueError(f"Record {idx} in {rel} is not an object")
    if "input_ids" in record and record["input_ids"] is not None:
        ids = record["input_ids"]
        if not isinstance(ids, list) or any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in ids):
            raise ValueError(f"Invalid input_ids on record {idx} in {rel}")
        return len(ids), True
    if isinstance(record.get("text"), str):
        return 0, False
    raise ValueError(f"Record {idx} in {rel} requires 'text' or 'input_ids'")


def _tabular_shard_entry(
    *,
    rel: str,
    fmt: str,
    size: int,
    records: int,
    token_records: int,
    text_records: int,
    tokens: int,
    path: Path,
) -> dict[str, Any]:
    if records == 0:
        raise ValueError(f"{fmt.upper()} shard has no records: {rel}")
    return {
        "file": rel,
        "format": fmt,
        "bytes": size,
        "num_records": records,
        "num_token_records": token_records,
        "num_text_records": text_records,
        "mixed_record_types": token_records > 0 and text_records > 0,
        "num_tokens": tokens if text_records == 0 else None,
        "pretokenized_tokens": tokens,
        "sha256": _sha256_file(path),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_layout_and_max_tokens(layout: str, max_tokens: int | None) -> None:
    if layout not in ("flat", "split"):
        raise ValueError(f"Unknown layout {layout!r}; choose 'flat' or 'split'")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
        raise ValueError("max_tokens must be a positive integer or None")


def _check_output_collisions(sources: list[Path], out_dir: Path, destinations: Iterable[str]) -> None:
    resolved_sources = {path.resolve() for path in sources}
    source_files = {(stat.st_dev, stat.st_ino) for stat in (path.stat() for path in resolved_sources)}
    for relative in (*destinations, "manifest.json"):
        destination = out_dir / relative
        stat = destination.stat() if destination.exists() else None
        if destination.resolve() in resolved_sources or (
            stat is not None and (stat.st_dev, stat.st_ino) in source_files
        ):
            raise ValueError(f"Output destination {relative!r} collides with a source shard")


def _emit_split_bins(
    out_dir: Path,
    tokens: np.ndarray,
    *,
    norm_dtype: str,
    dry_run: bool,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    total = int(len(tokens))
    if total < 3:
        raise ValueError("split layout requires at least 3 tokens for train/dev/heldout_val")
    heldout_tokens = max(1, min(total - 2, total // 10))
    dev_tokens = max(1, min(total - 1 - heldout_tokens, total // 10))
    train_tokens = total - dev_tokens - heldout_tokens
    train_arr = tokens[:train_tokens]
    dev_arr = tokens[train_tokens : train_tokens + dev_tokens]
    heldout_arr = tokens[train_tokens + dev_tokens :]
    if len({_sha256_bytes(arr.tobytes()) for arr in (train_arr, dev_arr, heldout_arr)}) != 3:
        raise ValueError("Identical split contents; supply more diverse input or a larger token budget")
    shards: list[dict[str, Any]] = []
    for (split_name, rel), arr in zip(_SPLIT_BINS, (train_arr, dev_arr, heldout_arr)):
        raw = arr.tobytes()
        shards.append(
            {
                "split": split_name,
                "filename": rel,
                "dtype": norm_dtype,
                "num_tokens": int(len(arr)),
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
            }
        )
        if not dry_run:
            target = out_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    counts = {
        "train_tokens": int(train_tokens),
        "dev_tokens": int(dev_tokens),
        "heldout_val_tokens": int(heldout_tokens),
        "val_tokens": int(dev_tokens + heldout_tokens),
    }
    return counts, shards


def _prepare_synthetic(
    out_dir: Path,
    *,
    num_tokens: int,
    vocab_size: int,
    seed: int,
    dry_run: bool,
    binary_dtype: str = "uint16",
    layout: str = "flat",
    max_tokens: int | None = None,
) -> dict[str, Any]:
    _validate_layout_and_max_tokens(layout, max_tokens)
    norm_dtype, np_dtype, max_vocab = _normalize_binary_dtype(binary_dtype)
    if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 2:
        raise ValueError("num_tokens must be an integer >= 2")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 2 <= vocab_size <= max_vocab:
        raise ValueError(f"vocab_size for {norm_dtype} shards must be in [2, {max_vocab}]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    effective_tokens = min(num_tokens, max_tokens) if max_tokens is not None else num_tokens
    if effective_tokens < (3 if layout == "split" else 2):
        raise ValueError(f"Effective token budget ({effective_tokens}) too small for {layout!r} layout")

    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=effective_tokens, dtype=np_dtype)

    if layout == "split":
        counts, shards = _emit_split_bins(
            out_dir,
            tokens,
            norm_dtype=norm_dtype,
            dry_run=dry_run,
        )
        manifest: dict[str, Any] = {
            "schema": "tinyarch-lab-data-manifest-v1",
            "source": "synthetic",
            "status": "dry_run" if dry_run else "prepared",
            "dry_run": bool(dry_run),
            "layout": "split",
            "dtype": norm_dtype,
            "vocab_size": int(vocab_size),
            "seed": int(seed),
            "num_tokens": int(effective_tokens),
            "max_tokens": int(max_tokens) if max_tokens is not None else None,
            **counts,
            "splits": {s["split"]: [s["filename"]] for s in shards},
            "shards": shards,
        }
        if not dry_run:
            _write_manifest(out_dir, manifest)
        return manifest

    val_tokens = max(1, min(effective_tokens - 1, effective_tokens // 10))
    train_tokens = effective_tokens - val_tokens

    train_bytes = tokens[:train_tokens].tobytes()
    val_bytes = tokens[train_tokens:].tobytes()

    shards = [
        {
            "split": "train",
            "filename": "train.bin",
            "dtype": norm_dtype,
            "num_tokens": int(train_tokens),
            "bytes": len(train_bytes),
            "sha256": _sha256_bytes(train_bytes),
        },
        {
            "split": "val",
            "filename": "val.bin",
            "dtype": norm_dtype,
            "num_tokens": int(val_tokens),
            "bytes": len(val_bytes),
            "sha256": _sha256_bytes(val_bytes),
        },
    ]

    manifest = {
        "schema": "tinyarch-lab-data-manifest-v1",
        "source": "synthetic",
        "status": "dry_run" if dry_run else "prepared",
        "dry_run": bool(dry_run),
        "layout": "flat",
        "dtype": norm_dtype,
        "vocab_size": int(vocab_size),
        "seed": int(seed),
        "num_tokens": int(effective_tokens),
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "shards": shards,
    }

    if not dry_run:
        _write_manifest(out_dir, manifest)
        (out_dir / "train.bin").write_bytes(train_bytes)
        (out_dir / "val.bin").write_bytes(val_bytes)
    return manifest


def _collect_local_shards(target_dir: Path) -> list[Path]:
    if target_dir.is_symlink():
        raise ValueError(f"Local data directory must not be a symlink: {target_dir.name}")
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Local data directory does not exist: {target_dir.name}")

    def _raise_walk_error(err: OSError) -> None:
        raise err

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target_dir, followlinks=False, onerror=_raise_walk_error):
        cur = Path(dirpath)
        for name in dirnames + filenames:
            entry = cur / name
            if entry.is_symlink():
                raise ValueError(
                    f"Symlinks are forbidden in local data directory: {entry.relative_to(target_dir).as_posix()}"
                )
        for name in filenames:
            path = cur / name
            if path.suffix.lower() in _SUPPORTED_LOCAL_SUFFIXES:
                candidates.append(path)
    candidates.sort(key=lambda p: p.relative_to(target_dir).as_posix())
    return candidates


def _validate_local(
    target_dir: Path,
    out_dir: Path,
    *,
    dry_run: bool,
    binary_dtype: str = "uint16",
    layout: str = "flat",
    max_tokens: int | None = None,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    _validate_layout_and_max_tokens(layout, max_tokens)
    norm_dtype, np_dtype, max_vocab = _normalize_binary_dtype(binary_dtype)
    if vocab_size is not None and (
        isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 2 <= vocab_size <= max_vocab
    ):
        raise ValueError(f"vocab_size for {norm_dtype} shards must be in [2, {max_vocab}]")
    candidates = _collect_local_shards(target_dir)
    if not candidates:
        raise ValueError(f"No .bin, .jsonl, .txt, or .parquet files found in {target_dir.name}")

    if layout == "split" or max_tokens is not None:
        if out_dir.resolve().is_relative_to(target_dir.resolve()):
            raise ValueError("Split or prefix preparation requires an output directory outside the source")
        if any(p.suffix.lower() != ".bin" for p in candidates):
            if max_tokens is not None:
                raise ValueError("max_tokens requires binary token shards")
            if len(candidates) < 3:
                raise ValueError("File-level split requires at least three shards")
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    total_tokens = 0
    bin_paths: list[Path] = []
    for path in candidates:
        rel = path.relative_to(target_dir).as_posix()
        size = path.stat().st_size
        if size == 0:
            raise ValueError(f"Shard file is empty: {rel}")
        suffix = path.suffix.lower()
        if suffix == ".bin":
            if size % np_dtype.itemsize != 0:
                raise ValueError(f"Binary {norm_dtype} shard size must be divisible by {np_dtype.itemsize}: {rel}")
            n_tokens = size // np_dtype.itemsize
            entries.append(
                {
                    "file": rel,
                    "format": f"bin_{norm_dtype}",
                    "dtype": norm_dtype,
                    "bytes": size,
                    "num_tokens": n_tokens,
                    "sha256": _sha256_file(path),
                }
            )
            total_tokens += n_tokens
            bin_paths.append(path)
        elif suffix == ".txt":
            records = 0
            try:
                with path.open("r", encoding="utf-8") as stream:
                    for _ in stream:
                        records += 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in text shard {rel}") from exc
            if records == 0:
                raise ValueError(f"Text shard has no lines: {rel}")
            entries.append(
                {
                    "file": rel,
                    "format": "txt",
                    "bytes": size,
                    "num_records": records,
                    "num_tokens": None,
                    "sha256": _sha256_file(path),
                }
            )
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError(
                    "Parquet validation requires optional package 'pyarrow' (pip install pyarrow)"
                ) from exc
            records = 0
            tokens = 0
            token_records = 0
            text_records = 0
            with pq.ParquetFile(path) as parquet:
                col_names = getattr(parquet, "schema_arrow", parquet.schema).names
                columns = [k for k in ("text", "input_ids") if k in col_names]
                if not columns:
                    raise ValueError(f"Parquet shard has no 'text' or 'input_ids' column: {rel}")
                for batch in parquet.iter_batches(batch_size=65536, columns=columns):
                    for record in batch.to_pylist():
                        records += 1
                        tok_count, is_tok = _tally_record(record, idx=records, rel=rel)
                        if is_tok:
                            tokens += tok_count
                            token_records += 1
                        else:
                            text_records += 1
            entries.append(
                _tabular_shard_entry(
                    rel=rel,
                    fmt="parquet",
                    size=size,
                    records=records,
                    token_records=token_records,
                    text_records=text_records,
                    tokens=tokens,
                    path=path,
                )
            )
            total_tokens += tokens
        else:
            records = 0
            tokens = 0
            token_records = 0
            text_records = 0

            def _reject_const(value, _rel=rel):
                raise ValueError(f"Non-finite JSON constant in {_rel}: {value}")

            try:
                with path.open("r", encoding="utf-8") as stream:
                    for lineno, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line, parse_constant=_reject_const)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"Invalid JSON on line {lineno} in {rel}: {exc.msg}") from exc
                        tok_count, is_tok = _tally_record(record, idx=lineno, rel=rel)
                        if is_tok:
                            tokens += tok_count
                            token_records += 1
                        else:
                            text_records += 1
                        records += 1
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in JSONL shard {rel}") from exc
            entries.append(
                _tabular_shard_entry(
                    rel=rel,
                    fmt="jsonl",
                    size=size,
                    records=records,
                    token_records=token_records,
                    text_records=text_records,
                    tokens=tokens,
                    path=path,
                )
            )
            total_tokens += tokens
        total_bytes += size

    manifest: dict[str, Any] = {
        "schema": "tinyarch-lab-data-manifest-v1",
        "source": "local",
        "status": "validated",
        "dry_run": bool(dry_run),
        "layout": layout,
        "dtype": norm_dtype,
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "files": entries,
    }

    if (layout == "split" or max_tokens is not None) and len(bin_paths) == len(candidates):
        destinations = [rel for _, rel in _SPLIT_BINS] if layout == "split" else ["train.bin", "val.bin"]
        _check_output_collisions(candidates, out_dir, destinations)
        prefix_budget = min(total_tokens, max_tokens) if max_tokens is not None else total_tokens
        manifest["effective_tokens"] = int(prefix_budget)
        remaining = prefix_budget
        chunks: list[np.ndarray] = []
        for bpath in bin_paths:
            if remaining <= 0:
                break
            arr = np.fromfile(bpath, dtype=np_dtype, count=remaining)
            chunks.append(arr)
            remaining -= int(len(arr))
        prefix_arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np_dtype)
        if layout == "split":
            counts, shards = _emit_split_bins(
                out_dir,
                prefix_arr,
                norm_dtype=norm_dtype,
                dry_run=dry_run,
            )
            manifest.update(counts)
            manifest["splits"] = {s["split"]: [s["filename"]] for s in shards}
            manifest["shards"] = shards
        elif max_tokens is not None:
            if len(prefix_arr) < 2:
                raise ValueError("max_tokens prefix requires at least 2 tokens for flat train/val split")
            val_tok = max(1, min(len(prefix_arr) - 1, len(prefix_arr) // 10))
            train_tok = len(prefix_arr) - val_tok
            train_bytes = prefix_arr[:train_tok].tobytes()
            val_bytes = prefix_arr[train_tok:].tobytes()
            shards = [
                {
                    "split": "train",
                    "filename": "train.bin",
                    "dtype": norm_dtype,
                    "num_tokens": int(train_tok),
                    "bytes": len(train_bytes),
                    "sha256": _sha256_bytes(train_bytes),
                },
                {
                    "split": "val",
                    "filename": "val.bin",
                    "dtype": norm_dtype,
                    "num_tokens": int(val_tok),
                    "bytes": len(val_bytes),
                    "sha256": _sha256_bytes(val_bytes),
                },
            ]
            manifest.update({"train_tokens": int(train_tok), "val_tokens": int(val_tok), "shards": shards})
            if not dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "train.bin").write_bytes(train_bytes)
                (out_dir / "val.bin").write_bytes(val_bytes)
    elif layout == "split":
        # Deterministic file-level partition across train / dev / heldout_val for non-bin local shards.
        split_assign = {
            "train": candidates[:-2],
            "dev": [candidates[-2]],
            "heldout_val": [candidates[-1]],
        }
        source_hashes = {entry["file"]: entry["sha256"] for entry in entries}
        seen_hashes: set[str] = set()
        for files in split_assign.values():
            hashes = {source_hashes[p.relative_to(target_dir).as_posix()] for p in files}
            if len(hashes) != len(files) or hashes & seen_hashes:
                raise ValueError("Identical shard contents in prepared dataset")
            seen_hashes.update(hashes)
        manifest["splits"] = {}
        copy_plan = []
        for split_name, files in split_assign.items():
            rels: list[str] = []
            seen_names: set[str] = set()
            for idx, src in enumerate(files):
                rel_src = src.relative_to(target_dir).as_posix()
                base_name = src.name if "/" not in rel_src else rel_src.replace("/", "__")
                while base_name in seen_names:
                    base_name = f"{idx:04d}_{base_name}"
                seen_names.add(base_name)
                rel = f"{split_name}/{base_name}"
                rels.append(rel)
                copy_plan.append((src, rel))
            manifest["splits"][split_name] = rels
        _check_output_collisions(candidates, out_dir, (rel for _, rel in copy_plan))
        if not dry_run:
            for src, rel in copy_plan:
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    else:
        _check_output_collisions(candidates, out_dir, ())

    if not dry_run:
        _write_manifest(out_dir, manifest)
    return manifest


def _climbmix_manifest(
    out_dir: Path,
    *,
    dry_run: bool,
    binary_dtype: str = "uint16",
    layout: str = "flat",
    max_tokens: int | None = None,
) -> dict[str, Any]:
    _validate_layout_and_max_tokens(layout, max_tokens)
    norm_dtype, _, _ = _normalize_binary_dtype(binary_dtype)
    target_tokens = min(CLIMBMIX_TARGET_TOKENS, max_tokens) if max_tokens is not None else CLIMBMIX_TARGET_TOKENS
    manifest: dict[str, Any] = {
        "schema": "tinyarch-lab-data-manifest-v1",
        "source": "climbmix",
        "status": "manifest_only",
        "dry_run": bool(dry_run),
        "download_skipped": True,
        "layout": layout,
        "dataset": CLIMBMIX_DATASET,
        "revision": CLIMBMIX_REVISION,
        "target_tokens": int(target_tokens),
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "dtype": norm_dtype,
        "sharding": {
            "source_format": "parquet",
            "output_format": f"bin_{norm_dtype}",
            "output_layout": "{train,dev,heldout_val}/*" if layout == "split" else "{train.bin,val.bin}",
            "deterministic_prefix_max_tokens": int(max_tokens) if max_tokens is not None else None,
            "recommended_shard_tokens": 100_000_000,
            "hub_url": f"https://huggingface.co/datasets/{CLIMBMIX_DATASET}/tree/{CLIMBMIX_REVISION}",
        },
        "note": "Pinned Climbmix revision manifest only; bulk 600 GB download is intentionally skipped.",
    }
    if not dry_run:
        _write_manifest(out_dir, manifest)
    return manifest


def prepare_dataset(
    source: str = "synthetic",
    out_dir: Path = Path("data/prepared"),
    *,
    num_tokens: int = 4096,
    vocab_size: int = 256,
    seed: int = 42,
    dry_run: bool = False,
    data_dir: Path | None = None,
    binary_dtype: str = "uint16",
    layout: str = "flat",
    max_tokens: int | None = None,
) -> dict:
    """Create synthetic uint16/uint32 shards, validate local data, or emit a Climbmix manifest."""
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a boolean")
    _normalize_binary_dtype(binary_dtype)
    _validate_layout_and_max_tokens(layout, max_tokens)
    if source not in ("synthetic", "local", "climbmix"):
        raise ValueError(f"Unknown dataset source {source!r}; choose 'synthetic', 'local', or 'climbmix'")
    out_dir = Path(out_dir)
    if source == "synthetic":
        return _prepare_synthetic(
            out_dir,
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            seed=seed,
            dry_run=dry_run,
            binary_dtype=binary_dtype,
            layout=layout,
            max_tokens=max_tokens,
        )
    if source == "local":
        target = Path(data_dir) if data_dir is not None else out_dir
        return _validate_local(
            target,
            out_dir,
            dry_run=dry_run,
            binary_dtype=binary_dtype,
            layout=layout,
            max_tokens=max_tokens,
            vocab_size=vocab_size,
        )
    return _climbmix_manifest(
        out_dir,
        dry_run=dry_run,
        binary_dtype=binary_dtype,
        layout=layout,
        max_tokens=max_tokens,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinyarch_lab.data.prepare", description=__doc__)
    parser.add_argument("--source", choices=("synthetic", "local", "climbmix"), default="synthetic")
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--binary-dtype", choices=("uint16", "uint32"), default="uint16")
    parser.add_argument("--layout", choices=("flat", "split"), default="split")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_dataset(
        source=args.source,
        out_dir=args.out_dir,
        num_tokens=args.num_tokens,
        vocab_size=args.vocab_size,
        seed=args.seed,
        dry_run=args.dry_run,
        data_dir=args.data_dir,
        binary_dtype=args.binary_dtype,
        layout=args.layout,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(manifest, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
