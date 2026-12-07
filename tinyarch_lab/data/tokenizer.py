"""Small tokenizer contract; third-party implementations are loaded on demand."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Mapping
from numbers import Integral
from typing import Any


def _build_byte_level_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_LEVEL_DECODER: dict[str, int] = _build_byte_level_decoder()


def _validate_flags(**flags):
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")


class ByteTokenizer:
    """UTF-8 bytes 0..255, followed by BOS=256, EOS=257 and PAD=258.

    Special tokens represent zero source bytes. ``decode_bytes`` is lossless even
    for slices that split a UTF-8 code point; ``decode`` defaults to strict UTF-8.
    """

    bos_id = bos_token_id = 256
    eos_id = eos_token_id = 257
    pad_id = pad_token_id = 258
    bos_token, eos_token, pad_token = "<bos>", "<eos>", "<pad>"

    def __init__(self, vocab_size: int = 259):
        if isinstance(vocab_size, bool) or vocab_size != 259:
            raise ValueError("ByteTokenizer has exactly 259 tokens; set model vocab_size accordingly")
        self.vocab_size = vocab_size

    @property
    def sha256_fingerprint(self) -> str:
        return hashlib.sha256(b"tinyarch-lab-byte-v1:utf8:0-255:bos256:eos257:pad258").hexdigest()

    @property
    def fingerprint(self) -> str:
        return self.sha256_fingerprint

    def encode(self, text: str | bytes, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        _validate_flags(add_bos=add_bos, add_eos=add_eos)
        if not isinstance(text, (str, bytes)):
            raise TypeError("encode expects str or bytes")
        ids = list(text.encode("utf-8") if isinstance(text, str) else text)
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def _validate(self, token: int) -> int:
        if isinstance(token, bool) or not isinstance(token, Integral) or not 0 <= token < self.vocab_size:
            raise ValueError(f"Invalid byte token ID: {token!r}")
        return int(token)

    def bytes_per_token(self, token_ids):
        """Exact source-byte lengths: integer for one ID, list for an iterable."""
        if isinstance(token_ids, bool):
            raise ValueError(f"Invalid byte token ID: {token_ids!r}")
        if isinstance(token_ids, Integral):
            return int(self._validate(int(token_ids)) < 256)
        return [int(self._validate(t) < 256) for t in token_ids]

    def decode_bytes(self, token_ids, *, skip_special_tokens: bool = True) -> bytes:
        _validate_flags(skip_special_tokens=skip_special_tokens)
        out = bytearray()
        for token in token_ids:
            token = self._validate(token)
            if token < 256:
                out.append(token)
            elif not skip_special_tokens:
                out.extend((self.bos_token, self.eos_token, self.pad_token)[token - 256].encode())
        return bytes(out)

    def decode(self, token_ids, *, skip_special_tokens: bool = True, errors: str = "strict") -> str:
        return self.decode_bytes(token_ids, skip_special_tokens=skip_special_tokens).decode("utf-8", errors)


class _TiktokenTokenizer:
    def __init__(self, encoding):
        self.encoding = encoding
        self.vocab_size = encoding.n_vocab
        self.eos_id = self.eos_token_id = encoding.eot_token
        self.bos_id = self.bos_token_id = None
        self.pad_id = self.pad_token_id = None
        self._special_ids = frozenset(int(v) for v in encoding._special_tokens.values())
        self._valid_ids = frozenset(int(v) for v in encoding._mergeable_ranks.values()) | self._special_ids
        # Hash the actual mapping, not a mutable model alias or package version.
        mapping = sorted((key.hex(), value) for key, value in encoding._mergeable_ranks.items())
        canonical = json.dumps([mapping, encoding._special_tokens, encoding._pat_str], sort_keys=True)
        self.sha256_fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        self.fingerprint = self.sha256_fingerprint

    def _validate(self, token: int) -> int:
        if isinstance(token, bool) or not isinstance(token, Integral):
            raise ValueError(f"Invalid tiktoken token ID: {token!r}")
        tid = int(token)
        if tid not in self._valid_ids:
            raise ValueError(f"Invalid tiktoken token ID: {token!r}")
        return tid

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects str")
        _validate_flags(add_bos=add_bos, add_eos=add_eos)
        if add_bos:
            raise ValueError("This tiktoken encoding has no BOS token")
        ids: list[int] = list(self.encoding.encode_ordinary(text))
        return ids + ([int(self.eos_id)] if add_eos else [])

    def decode(self, ids, errors: str = "replace", *, skip_special_tokens: bool = False) -> str:
        _validate_flags(skip_special_tokens=skip_special_tokens)
        token_list = [self._validate(t) for t in ids]
        if skip_special_tokens:
            token_list = [t for t in token_list if t not in self._special_ids]
        if errors == "replace":
            return str(self.encoding.decode(token_list))
        return str(self.encoding.decode(token_list, errors=errors))

    def bytes_per_token(self, token_ids):
        if isinstance(token_ids, bool):
            raise ValueError(f"Invalid tiktoken token ID: {token_ids!r}")

        def length(token):
            tid = self._validate(token)
            return 0 if tid in self._special_ids else len(self.encoding.decode_single_token_bytes(tid))

        return length(token_ids) if isinstance(token_ids, Integral) else [length(t) for t in token_ids]


def _detect_hf_byte_level(tokenizer) -> bool:
    if hasattr(tokenizer, "byte_decoder") and isinstance(getattr(tokenizer, "byte_decoder", None), Mapping):
        return True
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        decoder = getattr(backend, "decoder", None)
        if decoder is not None and "ByteLevel" in type(decoder).__name__:
            return True
        if callable(getattr(backend, "to_str", None)):
            try:
                spec = json.loads(backend.to_str())
                dec_spec = spec.get("decoder") or {}
                if dec_spec.get("type") == "ByteLevel":
                    return True
                for sub in dec_spec.get("decoders", ()) or ():
                    if isinstance(sub, Mapping) and sub.get("type") == "ByteLevel":
                        return True
            except (TypeError, ValueError):
                pass
    return False


class _HFTokenizerWrapper:
    """Wrap a Hugging Face tokenizer with deterministic hashing and byte queries."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else None
        self.bos_id = self.bos_token_id = getattr(tokenizer, "bos_token_id", None)
        self.eos_id = self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self.pad_id = self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
        for sid in (self.bos_id, self.eos_id, self.pad_id):
            if sid is not None:
                special_ids.add(int(sid))
        self._special_ids = frozenset(int(x) for x in special_ids)

        sizes: list[int] = []
        raw_vocab_size = getattr(tokenizer, "vocab_size", None)
        if not isinstance(raw_vocab_size, bool) and isinstance(raw_vocab_size, Integral) and int(raw_vocab_size) >= 0:
            sizes.append(int(raw_vocab_size))
        try:
            tok_len = len(tokenizer)
            if not isinstance(tok_len, bool) and isinstance(tok_len, Integral) and tok_len >= 0:
                sizes.append(int(tok_len))
        except TypeError:
            pass
        if isinstance(vocab, Mapping):
            sizes.append(len(vocab))
            int_ids = [
                int(v) for v in vocab.values() if not isinstance(v, bool) and isinstance(v, Integral) and int(v) >= 0
            ]
            if int_ids:
                sizes.append(max(int_ids) + 1)
        if self._special_ids:
            sizes.append(max(self._special_ids) + 1)
        self.vocab_size = max(sizes, default=0)
        self._is_byte_level = _detect_hf_byte_level(tokenizer)

        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and callable(getattr(backend, "to_str", None)):
            canonical = backend.to_str()
        elif isinstance(vocab, Mapping):
            canonical = json.dumps(
                {
                    "vocab": sorted((str(k), int(v)) for k, v in vocab.items()),
                    "special_ids": sorted(self._special_ids),
                    "bos": self.bos_id,
                    "eos": self.eos_id,
                    "pad": self.pad_id,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            canonical = json.dumps(
                {
                    "cls": type(tokenizer).__name__,
                    "vocab_size": self.vocab_size,
                    "special_ids": sorted(self._special_ids),
                    "bos": self.bos_id,
                    "eos": self.eos_id,
                    "pad": self.pad_id,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        canonical = json.dumps(
            {
                "implementation": canonical,
                "special_ids": sorted(self._special_ids),
                "roles": {
                    role: getattr(tokenizer, role + "_token_id", None)
                    for role in ("bos", "eos", "pad", "unk", "mask", "cls", "sep")
                },
                "flags": {
                    key: getattr(tokenizer, key, None)
                    for key in (
                        "add_prefix_space",
                        "do_lower_case",
                        "clean_up_tokenization_spaces",
                        "add_bos_token",
                        "add_eos_token",
                        "split_special_tokens",
                    )
                },
            },
            sort_keys=True,
        )
        self.sha256_fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.fingerprint = self.sha256_fingerprint

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "tokenizer"), name)

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def _validate(self, token: int) -> int:
        if isinstance(token, bool) or not isinstance(token, Integral) or token < 0:
            raise ValueError(f"Invalid token ID: {token!r}")
        tid = int(token)
        if self.vocab_size > 0 and tid >= self.vocab_size:
            raise ValueError(f"Invalid token ID: {token!r}")
        return tid

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        add_special_tokens: bool = False,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects str")
        _validate_flags(add_bos=add_bos, add_eos=add_eos, add_special_tokens=add_special_tokens)
        if add_special_tokens and (add_bos or add_eos):
            raise ValueError("Use either automatic or explicit special-token insertion")
        try:
            params = inspect.signature(self.tokenizer.encode).parameters
        except (TypeError, ValueError):
            params = None
        if (
            params is None
            or "add_special_tokens" in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        ):
            ids = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        else:
            if add_special_tokens:
                raise ValueError("Underlying tokenizer cannot apply add_special_tokens")
            ids = self.tokenizer.encode(text)
        out = [self._validate(t) for t in ids]
        if add_bos:
            if self.bos_id is None:
                raise ValueError("This HF tokenizer has no BOS token")
            out = [int(self.bos_id)] + out
        if add_eos:
            if self.eos_id is None:
                raise ValueError("This HF tokenizer has no EOS token")
            out = out + [int(self.eos_id)]
        return out

    def decode(self, ids, **kwargs) -> str:
        if "skip_special_tokens" in kwargs:
            _validate_flags(skip_special_tokens=kwargs["skip_special_tokens"])
        token_list = [self._validate(t) for t in ids]
        if not kwargs:
            return str(self.tokenizer.decode(token_list))
        try:
            params = inspect.signature(self.tokenizer.decode).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None:
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if not accepts_var_kw and "skip_special_tokens" in kwargs and "skip_special_tokens" not in params:
                call_kwargs = dict(kwargs)
                skip = bool(call_kwargs.pop("skip_special_tokens"))
                if skip:
                    token_list = [t for t in token_list if t not in self._special_ids]
                return str(self.tokenizer.decode(token_list, **call_kwargs))
            return str(self.tokenizer.decode(token_list, **kwargs))
        try:
            return str(self.tokenizer.decode(token_list, **kwargs))
        except TypeError as exc:
            if "skip_special_tokens" in kwargs and "skip_special_tokens" in str(exc):
                call_kwargs = dict(kwargs)
                skip = bool(call_kwargs.pop("skip_special_tokens"))
                if skip:
                    token_list = [t for t in token_list if t not in self._special_ids]
                return str(self.tokenizer.decode(token_list, **call_kwargs))
            raise

    def encode_with_byte_lengths(self, text: str) -> tuple[list[int], list[int]]:
        """Measure UTF-8 bytes on original text, including normalization and whitespace gaps."""
        if not isinstance(text, str):
            raise TypeError("encode expects str")
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(encoded["input_ids"])
        offsets = encoded["offset_mapping"]
        if len(ids) != len(offsets) or (text and not ids):
            raise ValueError("Exact source-byte counts require aligned source offsets")
        previous = 0
        lengths = []
        for tid, (start, end) in zip(ids, offsets):
            if not 0 <= start <= end <= len(text):
                raise ValueError("Invalid source offsets")
            if tid in self._special_ids and start == end:
                lengths.append(0)
                continue
            # Byte-level tokenizers can share offsets for fragments of one codepoint.
            # Their intrinsic byte widths handle that case without double counting.
            if start < previous:
                if self._is_byte_level:
                    widths = self.bytes_per_token(ids)
                    if sum(widths) == len(text.encode("utf-8")):
                        return ids, widths
                raise ValueError("Overlapping source offsets cannot establish exact byte lengths")
            lengths.append(len(text[previous:end].encode("utf-8")))
            previous = end
        if lengths:
            lengths[-1] += len(text[previous:].encode("utf-8"))
        return ids, lengths

    def _single_token_bytes(self, token: int) -> int:
        tid = self._validate(token)
        if tid in self._special_ids:
            return 0
        tok_str = None
        if hasattr(self.tokenizer, "convert_ids_to_tokens"):
            tok_str = self.tokenizer.convert_ids_to_tokens(tid)
            if isinstance(tok_str, str) and len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                try:
                    int(tok_str[3:5], 16)
                    return 1
                except ValueError:
                    pass
            if (
                self._is_byte_level
                and isinstance(tok_str, str)
                and tok_str
                and all(ch in _BYTE_LEVEL_DECODER for ch in tok_str)
            ):
                return len(tok_str)
        raise ValueError(
            "Exact source-byte counts for context-dependent tokenizers require "
            "explicit num_bytes or target_byte_lengths from the original text"
        )

    def bytes_per_token(self, token_ids):
        if isinstance(token_ids, bool):
            raise ValueError(f"Invalid token ID: {token_ids!r}")
        if isinstance(token_ids, Integral):
            return self._single_token_bytes(int(token_ids))
        return [self._single_token_bytes(t) for t in token_ids]


def _encode_no_special(tokenizer, text: str) -> list[int]:
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(tokenizer.encode).parameters
    except (TypeError, ValueError):
        params = {}
    if "add_special_tokens" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def _decode_clean(tokenizer, ids: list[int]) -> str:
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(tokenizer.decode).parameters
    except (TypeError, ValueError):
        params = {}
    if "skip_special_tokens" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return str(tokenizer.decode(ids, skip_special_tokens=True))
    return str(tokenizer.decode(ids))


def _decode_token_piece(tokenizer, tid: int) -> str:
    try:
        return _decode_clean(tokenizer, [tid])
    except UnicodeDecodeError:
        return ""


def audit_tokenizer(tokenizer, samples_by_domain: dict[str, list[str]]) -> dict:
    """Audit compression, domain parity, roundtrip fidelity, and multiword tokens."""
    if not isinstance(samples_by_domain, Mapping) or not samples_by_domain:
        raise ValueError("samples_by_domain must be a nonempty mapping")

    by_domain: dict[str, dict[str, float | int]] = {}
    token_text_cache: dict[int, str] = {}
    total_bytes = 0
    total_tokens = 0
    total_words = 0
    total_exact = 0
    total_samples = 0
    total_multiword = 0

    for domain, texts in samples_by_domain.items():
        if not isinstance(domain, str) or not domain:
            raise ValueError("Domain names must be nonempty strings")
        if not isinstance(texts, (list, tuple)) or not texts or any(not isinstance(t, str) for t in texts):
            raise ValueError(f"Domain {domain!r} must contain a nonempty list of strings")

        d_bytes = 0
        d_tokens = 0
        d_words = 0
        d_exact = 0
        d_multiword = 0
        for text in texts:
            ids = _encode_no_special(tokenizer, text)
            d_bytes += len(text.encode("utf-8"))
            d_tokens += len(ids)
            d_words += len(text.split())
            decoded = _decode_clean(tokenizer, ids)
            if decoded == text:
                d_exact += 1
            for tid in ids:
                piece = token_text_cache.get(tid)
                if piece is None:
                    piece = _decode_token_piece(tokenizer, tid)
                    token_text_cache[tid] = piece
                if len(piece.split()) >= 2:
                    d_multiword += 1

        if d_tokens == 0 or d_bytes == 0:
            raise ValueError(f"Domain {domain!r} produced zero tokens or zero bytes")

        by_domain[domain] = {
            "bytes": d_bytes,
            "tokens": d_tokens,
            "words": d_words,
            "samples": len(texts),
            "bytes_per_token": d_bytes / d_tokens,
            "tokens_per_word": (d_tokens / d_words) if d_words > 0 else float(d_tokens),
            "roundtrip_exact_rate": d_exact / len(texts),
            "multiword_token_frac": d_multiword / d_tokens,
        }
        total_bytes += d_bytes
        total_tokens += d_tokens
        total_words += d_words
        total_exact += d_exact
        total_samples += len(texts)
        total_multiword += d_multiword

    ref_domain = "en" if "en" in by_domain else ("english" if "english" in by_domain else next(iter(by_domain)))
    ref_tpb = by_domain[ref_domain]["tokens"] / by_domain[ref_domain]["bytes"]
    domain_parity_vs_en = {domain: (stats["tokens"] / stats["bytes"]) / ref_tpb for domain, stats in by_domain.items()}
    overall_bpt = total_bytes / total_tokens
    overall_tpw = (total_tokens / total_words) if total_words > 0 else float(total_tokens)
    result: dict[str, Any] = {
        "bytes_per_token": overall_bpt,
        "tokens_per_word": overall_tpw,
        "domain_parity_vs_en": domain_parity_vs_en,
        "roundtrip_exact_rate": total_exact / total_samples,
        "multiword_token_frac": total_multiword / total_tokens,
        "by_domain": by_domain,
        "parity_reference_domain": ref_domain,
        "tokenizer_fingerprint": getattr(tokenizer, "sha256_fingerprint", getattr(tokenizer, "fingerprint", None)),
    }
    for key in ("bytes_per_token", "tokens_per_word", "roundtrip_exact_rate", "multiword_token_frac"):
        if not math.isfinite(result[key]):
            raise ValueError(f"Non-finite tokenizer audit metric: {key}")
    return result


def load_tokenizer(kind: str = "byte", name_or_path: str | None = None):
    """Load byte, tiktoken encoding, or a wrapped Hugging Face AutoTokenizer.

    HF tokenizers are wrapped with ``_HFTokenizerWrapper`` while retaining their
    native API. For exact BPB provide source-byte metadata with evaluation
    batches: arbitrary HF token decoding is not additive. Loading an HF
    tokenizer may download files when they are not cached.
    """
    if kind == "byte":
        if name_or_path is not None:
            raise ValueError("ByteTokenizer does not take a name_or_path")
        return ByteTokenizer()
    if kind == "tiktoken":
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("tiktoken tokenizer requires optional package 'tiktoken' (pip install tiktoken)") from exc
        return _TiktokenTokenizer(tiktoken.get_encoding(name_or_path or "cl100k_base"))
    if kind == "hf":
        if not name_or_path:
            raise ValueError("HF tokenizer requires name_or_path")
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HF tokenizer requires optional package 'transformers' (pip install transformers)"
            ) from exc
        return _HFTokenizerWrapper(AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=False))
    raise ValueError(f"Unknown tokenizer kind: {kind!r}")
