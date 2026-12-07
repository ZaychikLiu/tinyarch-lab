"""Immutable, fingerprinted benchmark budgets (token counts are decimal)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Protocol:
    name: str
    version: str
    seq_len: int
    vocab_size: int
    global_batch_tokens: int
    total_tokens: int
    optimizer: str = "muon_hybrid"
    precision: str = "fp32"
    preflight_flops_tol: float = 0.01
    cumulative_flops_tol: float = 0.02
    seed: int = 42
    eval_metrics: tuple[str, ...] = ("loss", "perplexity", "bits_per_byte")
    lr: float = 1e-3
    lr_schedule: str = "constant"
    momentum_schedule: str = "fixed"
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    data_hash: str = ""
    eval_schedule: str = "periodic"
    unique_tokens: int | None = None
    max_epochs: float | None = None
    tie_embeddings: bool | None = None
    tpp_basis: str = "active"
    iwd_mode: str = "standard"
    update_rms_target: float | None = None
    eval_cot_max_tokens: int | None = None
    per_byte_flops_aligned: bool = False
    grad_norm_threshold: float = 100.0

    def __post_init__(self):
        object.__setattr__(self, "eval_metrics", tuple(self.eval_metrics))
        object.__setattr__(self, "betas", tuple(self.betas))
        for key in ("seq_len", "vocab_size", "global_batch_tokens", "total_tokens"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.global_batch_tokens % self.seq_len:
            raise ValueError("global_batch_tokens must be divisible by seq_len")
        if not 0 <= self.preflight_flops_tol < 1 or not 0 <= self.cumulative_flops_tol < 1:
            raise ValueError("FLOPs tolerances must lie in [0, 1)")
        if self.unique_tokens is not None and (isinstance(self.unique_tokens, bool) or self.unique_tokens <= 0):
            raise ValueError("unique_tokens must be a positive integer")
        if self.max_epochs is not None and (
            isinstance(self.max_epochs, bool) or not math.isfinite(self.max_epochs) or self.max_epochs <= 0
        ):
            raise ValueError("max_epochs must be finite and positive")
        if self.tie_embeddings is not None and not isinstance(self.tie_embeddings, bool):
            raise ValueError("tie_embeddings must be None or bool")
        if self.tpp_basis not in (
            "active",
            "total",
            "non_embedding",
            "active_non_embedding",
            "total_non_embedding",
            "dense_equiv",
        ):
            raise ValueError(f"Unknown tpp_basis: {self.tpp_basis!r}")
        if not isinstance(self.iwd_mode, str) or not self.iwd_mode:
            raise ValueError("iwd_mode must be a nonempty string")
        if self.update_rms_target is not None and (
            isinstance(self.update_rms_target, bool)
            or not math.isfinite(self.update_rms_target)
            or self.update_rms_target <= 0
        ):
            raise ValueError("update_rms_target must be finite and positive")
        if self.eval_cot_max_tokens is not None and (
            isinstance(self.eval_cot_max_tokens, bool) or self.eval_cot_max_tokens <= 0
        ):
            raise ValueError("eval_cot_max_tokens must be a positive integer")
        if not isinstance(self.per_byte_flops_aligned, bool):
            raise ValueError("per_byte_flops_aligned must be a boolean")
        if (
            isinstance(self.grad_norm_threshold, bool)
            or not math.isfinite(self.grad_norm_threshold)
            or self.grad_norm_threshold <= 0
        ):
            raise ValueError("grad_norm_threshold must be finite and positive")

    @property
    def fingerprint(self) -> str:
        payload = asdict(self)
        for key, default_val in _DEFAULT_OMITTED_PROTOCOL_FIELDS.items():
            if payload.get(key) == default_val:
                payload.pop(key, None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


_DEFAULT_OMITTED_PROTOCOL_FIELDS: dict[str, Any] = {
    "unique_tokens": None,
    "max_epochs": None,
    "tie_embeddings": None,
    "tpp_basis": "active",
    "iwd_mode": "standard",
    "update_rms_target": None,
    "eval_cot_max_tokens": None,
    "per_byte_flops_aligned": False,
    "grad_norm_threshold": 100.0,
}


def cumulative_decay_exposure(lrs: Sequence[float], wds: Sequence[float] | float) -> float:
    """Return sum(lr * weight_decay); schedules must have matching lengths."""
    if isinstance(wds, (int, float)):
        return math.fsum(float(lr) * float(wds) for lr in lrs)
    if len(lrs) != len(wds):
        raise ValueError("Learning-rate and weight-decay schedules must have matching lengths")
    return math.fsum(float(lr) * float(wd) for lr, wd in zip(lrs, wds))


# The scaling ladder applies this same per-rung token budget to widths
# 128, 256, 512, 1024; changing a rung's model still changes its config hash.
SCALING_LADDER_WIDTHS = (128, 256, 512, 1024)
PROTOCOLS: dict[str, Protocol] = {
    "local-micro-v1": Protocol("local-micro-v1", "1", 128, 256, 1024, 32768),
    "lab-mps-v1": Protocol("lab-mps-v1", "1", 512, 4096, 4096, 1_000_000),
    "formal-50b-v1": Protocol("formal-50b-v1", "1", 2048, 50304, 524288, 49_152_000_000, precision="bf16"),
    "longctx-32k-v1": Protocol("longctx-32k-v1", "1", 32768, 4096, 32768, 16_777_216, precision="bf16"),
    "longctx-32k-batch-v1": Protocol("longctx-32k-batch-v1", "1", 32768, 4096, 131_072, 16_777_216, precision="bf16"),
    "scaling-ladder-v1": Protocol("scaling-ladder-v1", "1", 512, 4096, 4096, 1_000_000),
    "tinyarch-reference-50b-v1": Protocol(
        "tinyarch-reference-50b-v1", "1", 2048, 32768, 1_048_576, 49_152_000_000, precision="bf16"
    ),
    "tinyarch-scale-2k-v1": Protocol(
        "tinyarch-scale-2k-v1", "1", 2048, 32768, 524_288, 10_000_000_000, precision="bf16"
    ),
    "t3-isoflop-v1": Protocol(
        "t3-isoflop-v1", "1", 2048, 32768, 524_288, 10_000_000_000, precision="bf16", lr_schedule="cosine"
    ),
    "t1-bridge-real-corpus-v1": Protocol(
        "t1-bridge-real-corpus-v1",
        "1",
        2048,
        32768,
        262_144,
        500_000_000,
        optimizer="muon_hybrid",
        precision="bf16",
        lr_schedule="cosine",
    ),
    # Fixed-TPP protocols: total_tokens encodes the 125M reference rung budget;
    # larger ladder rungs scale per-rung tokens as target_tpp_active * active_params_target.
    "fixed-tpp-20-v1": Protocol(
        "fixed-tpp-20-v1", "1", 2048, 32768, 524_288, 2_500_000_000, precision="bf16", lr_schedule="cosine"
    ),
    "fixed-tpp-100-v1": Protocol(
        "fixed-tpp-100-v1", "1", 2048, 32768, 524_288, 12_500_000_000, precision="bf16", lr_schedule="wsd_linear"
    ),
}

PROTOCOL_METADATA: dict[str, dict[str, Any]] = {
    "fixed-tpp-20-v1": {
        "token_budget_scope": "per_rung",
        "target_tpp_active": 20,
        "reference_rung": "125M",
        "reference_rung_total_tokens": 2_500_000_000,
        "per_rung_tokens": {
            "125M": 2_500_000_000,
            "350M": 7_000_000_000,
            "1B": 20_000_000_000,
            "2.5B": 50_000_000_000,
        },
        "description": "Fixed 20x active-parameter tokens-per-parameter per rung with cosine LR schedule.",
    },
    "fixed-tpp-100-v1": {
        "token_budget_scope": "per_rung",
        "target_tpp_active": 100,
        "reference_rung": "125M",
        "reference_rung_total_tokens": 12_500_000_000,
        "per_rung_tokens": {
            "125M": 12_500_000_000,
            "350M": 35_000_000_000,
            "1B": 100_000_000_000,
            "2.5B": 250_000_000_000,
        },
        "description": "Fixed 100x active-parameter tokens-per-parameter per rung with WSD-linear LR schedule.",
    },
    "t1-bridge-real-corpus-v1": {
        "token_budget_scope": "per_rung",
        "target_tpp_active": 20,
        "reference_rung": "25M",
        "reference_rung_total_tokens": 500_000_000,
        "per_rung_tokens": {
            "25M": 500_000_000,
            "85M": 1_700_000_000,
        },
        "description": "Single-GPU real-corpus bridge protocol (20x active-parameter TPP at 25M and 85M rungs) with cosine LR schedule.",
    },
}
