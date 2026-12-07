"""Lightweight adapters for EleutherAI lm-evaluation-harness and HuggingFace config export.

Designed with zero hard runtime dependency on `lm_eval` so TinyArch Lab models can
be evaluated both directly via Python calls and inside `lm_eval.evaluator.simple_evaluate`
using a common `loglikelihood` / `loglikelihood_rolling` / `generate_until` interface.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import torch
import torch.nn.functional as F

from tinyarch_lab.data.tokenizer import ByteTokenizer, load_tokenizer
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.models.serialization import load_pretrained

if TYPE_CHECKING:
    _LMEvalBase: type[Any] = object

    def _register_model(_name: str) -> Any:
        def _identity(cls: type[Any]) -> type[Any]:
            return cls

        return _identity
else:
    try:
        from lm_eval.api.model import LM as _LMEvalBase
        from lm_eval.api.registry import register_model as _register_model
    except ImportError:
        _LMEvalBase = object

        def _register_model(_name: str) -> Any:
            def _identity(cls: type[Any]) -> type[Any]:
                return cls

            return _identity


_ALLOWED_ARG_KEYS = frozenset(
    {
        "pretrained",
        "preset",
        "device",
        "dtype",
        "verify_checksum",
        "batch_size",
        "max_batch_size",
        "max_gen_toks",
        "max_length",
        "rolling_stride",
        "tokenizer",
        "tokenizer_backend",
        "d_model",
        "n_layers",
        "seq_len",
        "vocab_size",
    }
)

_DTYPE_ALIASES: dict[str, torch.dtype | None] = {
    "auto": None,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal tokenizer protocol required by `TinyArchEvalAdapter`."""

    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


def _resolve_tokenizer(
    tokenizer: TokenizerLike | str | os.PathLike[str] | None,
    vocab_size: int,
    *,
    tokenizer_backend: str | None = None,
) -> Any:
    if tokenizer_backend is not None and tokenizer_backend not in {"byte", "tiktoken", "hf"}:
        raise ValueError(f"Unsupported tokenizer_backend: {tokenizer_backend!r}")
    if tokenizer is None:
        if tokenizer_backend == "byte":
            return load_tokenizer("byte")
        if tokenizer_backend in {"tiktoken", "hf"}:
            raise ValueError(f"tokenizer_backend={tokenizer_backend!r} requires a tokenizer name or path")
        if vocab_size == 259:
            return ByteTokenizer(259)
        return _FallbackByteModTokenizer(vocab_size)
    if isinstance(tokenizer, (str, os.PathLike)):
        spec = os.fspath(tokenizer)
        if tokenizer_backend == "byte" or (tokenizer_backend is None and spec == "byte"):
            return load_tokenizer("byte")
        if tokenizer_backend == "tiktoken":
            return load_tokenizer("tiktoken", spec.removeprefix("tiktoken:"))
        if tokenizer_backend == "hf":
            return load_tokenizer("hf", spec.removeprefix("hf:"))
        if spec.startswith("tiktoken:"):
            return load_tokenizer("tiktoken", spec.split(":", 1)[1])
        return load_tokenizer("hf", spec.removeprefix("hf:"))
    return tokenizer


class _FallbackByteModTokenizer:
    """Minimal byte-level fallback tokenizer bounded to arbitrary model vocab sizes."""

    def __init__(self, vocab_size: int) -> None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = int(vocab_size)
        self.eos_token_id = min(257, self.vocab_size - 1) if self.vocab_size > 2 else 0
        self.bos_token_id = min(256, self.vocab_size - 1) if self.vocab_size > 1 else 0

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        return [b % self.vocab_size for b in raw]

    def decode(self, token_ids: Sequence[int]) -> str:
        byte_vals = [int(t) for t in token_ids if 0 <= int(t) < 256]
        return bytes(byte_vals).decode("utf-8", errors="replace")


def _extract_args(req: Any) -> tuple[Any, ...]:
    if hasattr(req, "args"):
        return tuple(req.args)
    if isinstance(req, (tuple, list)):
        return tuple(req)
    raise TypeError(f"Unsupported lm-eval request type: {type(req).__name__}")


def _parse_arg_string(arg_string: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in (part.strip() for part in arg_string.split(",")):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected key=value pair in arg_string, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def _parse_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes"}:
            return True
        if norm in {"false", "0", "no"}:
            return False
    raise ValueError(f"Invalid boolean value for {field}: {value!r}")


def _parse_dtype(value: Any) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key]
    raise ValueError(f"Unsupported dtype: {value!r}")


def to_hf_config_dict(config: LMConfig) -> dict[str, Any]:
    """Export an `LMConfig` into a HuggingFace-style config dictionary."""
    return {
        "model_type": "tinyarch_lab",
        "architectures": ["ModularLM"],
        "vocab_size": config.vocab_size,
        "hidden_size": config.d_model,
        "num_hidden_layers": config.n_layers,
        "num_attention_heads": config.n_heads,
        "num_key_value_heads": config.n_kv_heads,
        "head_dim": config.head_dim,
        "intermediate_size": config.d_ff,
        "max_position_embeddings": config.seq_len,
        "tie_word_embeddings": bool(config.tie_embeddings and not config.mup_enabled),
        "rms_norm_eps": config.norm_eps,
        "tinyarch_preset": config.name,
        "tinyarch_family": config.family,
        "tinyarch_fingerprint": config.fingerprint,
        "tinyarch_config": config.to_dict(),
    }


def to_hf_config(config: LMConfig) -> Any:
    """Export an `LMConfig` as a `transformers.PretrainedConfig` when `transformers` is installed."""
    try:
        from transformers import PretrainedConfig
    except ImportError as exc:
        raise ImportError(
            "transformers is required for to_hf_config(); use to_hf_config_dict() for a dependency-free dict"
        ) from exc
    return PretrainedConfig(**to_hf_config_dict(config))


@_register_model("tinyarch_lab")
class TinyArchEvalAdapter(_LMEvalBase):
    """Zero-hard-dependency EleutherAI `lm-evaluation-harness` compatible wrapper."""

    def __init__(
        self,
        model: ModularLM,
        tokenizer: TokenizerLike | str | os.PathLike[str] | None = None,
        *,
        tokenizer_backend: str | None = None,
        device: str | torch.device = "cpu",
        batch_size: int = 1,
        max_gen_toks: int = 64,
        max_length: int | None = None,
        rolling_stride: int | None = None,
    ) -> None:
        """Initialize an evaluation adapter around a `ModularLM` instance and tokenizer."""
        if _LMEvalBase is not object:
            super().__init__()
        if not isinstance(model, ModularLM):
            raise TypeError(f"Expected ModularLM instance, got {type(model).__name__}")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_gen_toks < 1:
            raise ValueError("max_gen_toks must be >= 1")
        model_max_len = int(model.config.seq_len)
        if max_length is not None:
            if isinstance(max_length, bool) or max_length < 2 or max_length > model_max_len:
                raise ValueError(f"max_length must be in [2, {model_max_len}], got {max_length!r}")
            eff_max_len = int(max_length)
        else:
            eff_max_len = model_max_len
        default_stride = max(1, eff_max_len // 2)
        if rolling_stride is not None:
            max_stride = max(1, eff_max_len - 1)
            if isinstance(rolling_stride, bool) or not 1 <= rolling_stride <= max_stride:
                raise ValueError(f"rolling_stride must be in [1, {max_stride}], got {rolling_stride!r}")
            eff_stride = int(rolling_stride)
        else:
            eff_stride = min(default_stride, max(1, eff_max_len - 1))

        self._device = torch.device(device)
        self.model = model.to(self._device).eval()
        self.tokenizer = _resolve_tokenizer(
            tokenizer,
            model.config.vocab_size,
            tokenizer_backend=tokenizer_backend,
        )
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        self._max_length = eff_max_len
        self._rolling_stride = eff_stride
        self.rank = 0
        self.world_size = 1

    @property
    def eot_token_id(self) -> int:
        """Return the end-of-text / EOS token ID bounded to `config.vocab_size`."""
        for attr in ("eos_token_id", "eos_id", "eot_token"):
            val = getattr(self.tokenizer, attr, None)
            if isinstance(val, int) and 0 <= val < self.model.config.vocab_size:
                return val
        return min(257, self.model.config.vocab_size - 1) if self.model.config.vocab_size > 2 else 0

    @property
    def max_length(self) -> int:
        """Return the maximum sequence length used for evaluation windows."""
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        """Return the default maximum generation token budget."""
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        """Return the configured evaluation batch size."""
        return self._batch_size

    @property
    def device(self) -> torch.device:
        """Return the torch device on which the wrapped model runs."""
        return self._device

    def tok_encode(self, string: str, **_: Any) -> list[int]:
        """Encode `string` into token IDs and reject any ID outside `[0, vocab_size)`."""
        ids = [int(t) for t in self.tokenizer.encode(string)]
        vocab = self.model.config.vocab_size
        invalid = [t for t in ids if t < 0 or t >= vocab]
        if invalid:
            raise ValueError(f"Tokenizer emitted token IDs outside model vocab_size={vocab}: sample={invalid[:5]}")
        return ids

    def tok_decode(self, tokens: Sequence[int], **_: Any) -> str:
        """Decode a sequence of token IDs back into text."""
        if isinstance(self.tokenizer, ByteTokenizer):
            return self.tokenizer.decode(list(tokens), errors="replace")
        try:
            return str(self.tokenizer.decode(list(tokens), errors="replace"))
        except TypeError:
            return str(self.tokenizer.decode(list(tokens)))

    def to_hf_config(self) -> Any:
        """Export the wrapped model's configuration as a `transformers.PretrainedConfig`."""
        return to_hf_config(self.model.config)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_dir: str | os.PathLike[str],
        *,
        tokenizer: TokenizerLike | str | os.PathLike[str] | None = None,
        tokenizer_backend: str | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        verify_checksum: bool = True,
        batch_size: int = 1,
        max_gen_toks: int = 64,
        max_length: int | None = None,
        rolling_stride: int | None = None,
    ) -> TinyArchEvalAdapter:
        """Load a `save_pretrained` checkpoint and wrap it in `TinyArchEvalAdapter`."""
        model = load_pretrained(
            pretrained_dir,
            device=device,
            dtype=dtype,
            verify_checksum=verify_checksum,
        )
        return cls(
            model,
            tokenizer=tokenizer,
            tokenizer_backend=tokenizer_backend,
            device=device,
            batch_size=batch_size,
            max_gen_toks=max_gen_toks,
            max_length=max_length,
            rolling_stride=rolling_stride,
        )

    @classmethod
    def create_from_arg_string(
        cls,
        arg_string: str,
        additional_config: dict[str, Any] | None = None,
    ) -> TinyArchEvalAdapter:
        """Construct an adapter from an `lm_eval`-style `key=value,...` argument string."""
        opts = _parse_arg_string(arg_string)
        unknown = set(opts) - _ALLOWED_ARG_KEYS
        if unknown:
            raise ValueError(f"Unknown arg_string keys: {sorted(unknown)}")
        extra = dict(additional_config or {})
        unknown_extra = set(extra) - _ALLOWED_ARG_KEYS
        if unknown_extra:
            raise ValueError(f"Unknown additional_config keys: {sorted(unknown_extra)}")

        def _get(key: str, default: Any = None) -> Any:
            return opts[key] if key in opts else extra.get(key, default)

        device = str(_get("device", "cpu"))
        raw_batch_size = _get("batch_size")
        if raw_batch_size is None or (
            isinstance(raw_batch_size, str) and raw_batch_size.strip().lower() in {"auto", "none", ""}
        ):
            batch_size = 1
        elif isinstance(raw_batch_size, bool):
            raise ValueError("batch_size must be a positive integer, 'auto', or None")
        else:
            batch_size = int(raw_batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        raw_max_batch = _get("max_batch_size")
        if raw_max_batch is not None and not (
            isinstance(raw_max_batch, str) and raw_max_batch.strip().lower() in {"none", ""}
        ):
            if isinstance(raw_max_batch, bool):
                raise ValueError("max_batch_size must be a positive integer")
            max_batch_size = int(raw_max_batch)
            if max_batch_size < 1:
                raise ValueError("max_batch_size must be >= 1")
            batch_size = min(batch_size, max_batch_size)
        max_gen_toks = int(_get("max_gen_toks", 64))
        raw_max_length = _get("max_length")
        max_length = int(raw_max_length) if raw_max_length is not None else None
        raw_stride = _get("rolling_stride")
        rolling_stride = int(raw_stride) if raw_stride is not None else None
        dtype = _parse_dtype(_get("dtype"))
        raw_verify = _get("verify_checksum", True)
        verify_checksum = _parse_bool(raw_verify, field="verify_checksum")
        tokenizer = _get("tokenizer")
        tokenizer_backend_raw = _get("tokenizer_backend")
        tokenizer_backend = str(tokenizer_backend_raw) if tokenizer_backend_raw is not None else None

        pretrained = _get("pretrained")
        if pretrained is not None:
            return cls.from_pretrained(
                pretrained,
                tokenizer=tokenizer,
                tokenizer_backend=tokenizer_backend,
                device=device,
                dtype=dtype,
                verify_checksum=verify_checksum,
                batch_size=batch_size,
                max_gen_toks=max_gen_toks,
                max_length=max_length,
                rolling_stride=rolling_stride,
            )
        preset = _get("preset")
        if not preset:
            raise ValueError("Specify either pretrained=<dir> or preset=<name>")
        cfg_kwargs: dict[str, Any] = {}
        for int_key in ("d_model", "n_layers", "seq_len", "vocab_size"):
            val = _get(int_key)
            if val is not None:
                cfg_kwargs[int_key] = int(val)
        model = build_model(get_preset(str(preset), **cfg_kwargs))
        if dtype is not None:
            model = model.to(dtype=dtype)
        return cls(
            model,
            tokenizer=tokenizer,
            tokenizer_backend=tokenizer_backend,
            device=device,
            batch_size=batch_size,
            max_gen_toks=max_gen_toks,
            max_length=max_length,
            rolling_stride=rolling_stride,
        )

    def _prepare_pair(self, prefix_ids: list[int], cont_ids: list[int]) -> tuple[list[int], list[int]]:
        if not cont_ids:
            return [], []
        context = prefix_ids if prefix_ids else [self.eot_token_id]
        if len(cont_ids) >= self.max_length:
            cont_ids = cont_ids[-max(1, self.max_length - 1) :]
        max_ctx = max(1, self.max_length - len(cont_ids))
        if len(context) > max_ctx:
            context = context[-max_ctx:]
        full = context + cont_ids
        if len(full) > self.max_length:
            overflow = len(full) - self.max_length
            context = context[overflow:] if overflow < len(context) else [self.eot_token_id]
            full = (context + cont_ids)[-self.max_length :]
        return full[:-1], cont_ids

    @torch.no_grad()
    def _score_batch(self, pairs: list[tuple[list[int], list[int]]]) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool] | None] = [None] * len(pairs)
        nonempty: list[tuple[int, list[int], list[int]]] = []
        for idx, (prefix_ids, cont_ids) in enumerate(pairs):
            seq_in, trimmed_cont = self._prepare_pair(prefix_ids, cont_ids)
            if not trimmed_cont:
                results[idx] = (0.0, True)
            else:
                nonempty.append((idx, seq_in, trimmed_cont))

        was_training = self.model.training
        self.model.eval()
        try:
            for start in range(0, len(nonempty), self._batch_size):
                chunk = nonempty[start : start + self._batch_size]
                max_in_len = max(len(seq_in) for _, seq_in, _ in chunk)
                pad_id = self.eot_token_id
                if len(chunk) == 1:
                    input_tensor = torch.tensor([chunk[0][1]], dtype=torch.long, device=self._device)
                    logits = self.model(input_tensor, collect_telemetry=False)["logits"].float()
                else:
                    padded_rows = [seq_in + [pad_id] * (max_in_len - len(seq_in)) for _, seq_in, _ in chunk]
                    mask_rows = [[1] * len(seq_in) + [0] * (max_in_len - len(seq_in)) for _, seq_in, _ in chunk]
                    input_tensor = torch.tensor(padded_rows, dtype=torch.long, device=self._device)
                    attn_mask = torch.tensor(mask_rows, dtype=torch.bool, device=self._device)
                    logits = self.model(
                        input_tensor,
                        attention_mask=attn_mask,
                        collect_telemetry=False,
                    )["logits"].float()

                for row_i, (orig_idx, seq_in, cont_ids) in enumerate(chunk):
                    in_len = len(seq_in)
                    cont_len = len(cont_ids)
                    slice_logits = logits[row_i, in_len - cont_len : in_len]
                    log_probs = F.log_softmax(slice_logits, dim=-1)
                    targets = torch.tensor(cont_ids, dtype=torch.long, device=self._device)
                    token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    greedy_tokens = log_probs.argmax(dim=-1)
                    results[orig_idx] = (
                        float(token_lps.sum().item()),
                        bool(torch.equal(greedy_tokens, targets)),
                    )
        finally:
            self.model.train(was_training)

        return [item if item is not None else (0.0, True) for item in results]

    def loglikelihood(self, requests: Iterable[Any]) -> list[tuple[float, bool]]:
        """Score conditional `(context, continuation)` log-likelihoods and exact greedy match."""
        pairs: list[tuple[list[int], list[int]]] = []
        for req in requests:
            args = _extract_args(req)
            if len(args) != 2:
                raise ValueError(f"loglikelihood expects (context, continuation), got {len(args)} args")
            ctx, cont = str(args[0]), str(args[1])
            pairs.append((self.tok_encode(ctx), self.tok_encode(cont)))
        return cast(list[tuple[float, bool]], self._score_batch(pairs))

    def loglikelihood_rolling(self, requests: Iterable[Any]) -> list[float]:
        """Score full-text log-likelihood using sliding context windows preserving up to `max_length` tokens."""
        window_pairs: list[tuple[list[int], list[int]]] = []
        req_slices: list[tuple[int, int]] = []
        first_chunk_limit = max(1, self.max_length - 1)

        for req in requests:
            args = _extract_args(req)
            if len(args) < 1:
                raise ValueError("loglikelihood_rolling expects at least 1 argument")
            toks = self.tok_encode(str(args[0]))
            start_idx = len(window_pairs)
            if toks:
                end = min(len(toks), first_chunk_limit)
                window_pairs.append(([self.eot_token_id], toks[:end]))
                pos = end
                while pos < len(toks):
                    end = min(len(toks), pos + self._rolling_stride)
                    chunk = toks[pos:end]
                    ctx_len = max(1, self.max_length - len(chunk))
                    prefix = toks[max(0, pos - ctx_len) : pos]
                    window_pairs.append((prefix, chunk))
                    pos = end
            req_slices.append((start_idx, len(window_pairs)))

        scored = self._score_batch(window_pairs)
        return [sum(scored[idx][0] for idx in range(start_i, end_i)) for start_i, end_i in req_slices]

    def generate_until(self, requests: Iterable[Any]) -> list[str]:
        """Generate continuations up to stop strings using batched execution when kwargs match."""
        parsed: list[tuple[list[int], list[str], int, float, int | None, float | None, int | None]] = []
        for req in requests:
            args = _extract_args(req)
            if len(args) != 2:
                raise ValueError(f"generate_until expects (context, gen_kwargs), got {len(args)} args")
            context = str(args[0])
            gen_kwargs = dict(args[1] or {}) if isinstance(args[1], dict) else {}
            until_raw = gen_kwargs.get("until", [])
            until = [until_raw] if isinstance(until_raw, str) else [str(u) for u in until_raw]
            max_tokens = int(gen_kwargs.get("max_gen_toks", self._max_gen_toks))
            temperature = float(gen_kwargs.get("temperature", 0.0))
            if gen_kwargs.get("do_sample") is False:
                temperature = 0.0
            top_k_raw = gen_kwargs.get("top_k")
            top_k = int(top_k_raw) if top_k_raw is not None else None
            top_p_raw = gen_kwargs.get("top_p")
            top_p = float(top_p_raw) if top_p_raw is not None else None
            seed_raw = gen_kwargs.get("seed", 0 if temperature > 0 else None)
            seed = int(seed_raw) if seed_raw is not None else None

            prompt_ids = self.tok_encode(context)
            if not prompt_ids:
                prompt_ids = [self.eot_token_id]
            prompt_ids = prompt_ids[-self.max_length :]
            parsed.append((prompt_ids, until, max_tokens, temperature, top_k, top_p, seed))

        outputs: list[str] = [""] * len(parsed)
        idx = 0
        while idx < len(parsed):
            _, _, max_tokens, temperature, top_k, top_p, seed = parsed[idx]
            key = (max_tokens, temperature, top_k, top_p, seed)
            end = idx + 1
            while end < len(parsed) and (end - idx) < self._batch_size:
                other = parsed[end]
                if (other[2], other[3], other[4], other[5], other[6]) != key:
                    break
                end += 1

            batch = parsed[idx:end]
            max_prompt_len = max(len(item[0]) for item in batch)
            pad_id = self.eot_token_id
            if len(batch) == 1:
                prompt_tensor = torch.tensor([batch[0][0]], dtype=torch.long, device=self._device)
                attn_mask = None
            else:
                padded_rows = [[pad_id] * (max_prompt_len - len(item[0])) + item[0] for item in batch]
                mask_rows = [[0] * (max_prompt_len - len(item[0])) + [1] * len(item[0]) for item in batch]
                prompt_tensor = torch.tensor(padded_rows, dtype=torch.long, device=self._device)
                attn_mask = torch.tensor(mask_rows, dtype=torch.bool, device=self._device)

            generated_tensor = self.model.generate(
                prompt_tensor,
                attention_mask=attn_mask,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.eot_token_id,
                seed=seed,
            )
            eos_id = self.eot_token_id
            for offset, item in enumerate(batch):
                new_tokens = generated_tensor[offset, max_prompt_len:].tolist()
                if eos_id in new_tokens:
                    new_tokens = new_tokens[: new_tokens.index(eos_id)]
                text = self.tok_decode(new_tokens)
                earliest: int | None = None
                for stop in item[1]:
                    if stop:
                        pos = text.find(stop)
                        if pos != -1 and (earliest is None or pos < earliest):
                            earliest = pos
                if earliest is not None:
                    text = text[:earliest]
                outputs[idx + offset] = text
            idx = end
        return outputs


__all__ = [
    "TinyArchEvalAdapter",
    "TokenizerLike",
    "to_hf_config",
    "to_hf_config_dict",
]
