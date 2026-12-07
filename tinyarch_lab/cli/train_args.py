"""Stdlib-only training CLI argument definitions (zero torch imports)."""

from __future__ import annotations

import argparse
from pathlib import Path

from tinyarch_lab.optim.registry import CORE_OPTIMIZERS, FRONTIER_OPTIMIZER_NAMES

SUPPORTED_OPTIMIZERS: tuple[str, ...] = CORE_OPTIMIZERS
ALL_OPTIMIZER_NAMES: tuple[str, ...] = CORE_OPTIMIZERS + FRONTIER_OPTIMIZER_NAMES

LR_SCHEDULES = (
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


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_train_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register all ``tinyarch-lab train`` flags grouped logically without importing torch."""
    model_group = parser.add_argument_group("Model")
    source = model_group.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="Path to a serialized LMConfig JSON file")
    source.add_argument("--preset", default="dense_gqa", help="Registered preset or plugin name (default: dense_gqa)")
    model_group.add_argument(
        "--init-from", type=Path, default=None, help="Initialize weights from an existing checkpoint"
    )
    model_group.add_argument("--seq-len", type=_positive, default=None, help="Override preset sequence length")
    model_group.add_argument("--width", type=_positive, default=None, help="Override preset model width (d_model)")
    model_group.add_argument("--rope-base", type=float, default=None, help="Override RoPE base frequency theta")
    model_group.add_argument("--yarn-scale", type=float, default=None, help="Override YaRN context scaling factor")
    model_group.add_argument("--meta-init", action="store_true", help="Construct model on meta device before sharding")

    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--dataset",
        choices=("synthetic", "shards"),
        default="synthetic",
        help="Training data source (default: synthetic)",
    )
    data_group.add_argument("--data-dir", type=Path, help="Directory containing binary token shards")
    data_group.add_argument("--data-mix", type=Path, default=None, help="Path to multi-source data mix JSON manifest")
    data_group.add_argument("--tokenizer", default="byte", help="Tokenizer mode for shard preparation (default: byte)")
    data_group.add_argument(
        "--binary-dtype",
        choices=("uint16", "uint32"),
        default=None,
        help="Token dtype for binary shards (auto-detected if omitted)",
    )
    data_group.add_argument(
        "--pack-mode",
        choices=("concat", "varlen"),
        default="concat",
        help="Sequence packing mode across documents (default: concat)",
    )
    data_group.add_argument(
        "--eos-id", type=int, default=None, help="End-of-sequence token ID for varlen document boundaries"
    )
    data_group.add_argument(
        "--doc-mask-ratio", type=float, default=0.0, help="Fraction of batches using intra-document causal masks"
    )
    data_group.add_argument("--batch-size", type=_positive, default=8, help="Per-rank micro-batch size (default: 8)")
    data_group.add_argument(
        "--grad-accum",
        type=_positive,
        default=1,
        help="Gradient accumulation micro-steps per optimizer step (default: 1)",
    )

    opt_group = parser.add_argument_group("Optimization")
    opt_group.add_argument("--steps", type=_positive, default=60, help="Total optimizer steps to execute (default: 60)")
    opt_group.add_argument(
        "--optimizer",
        choices=ALL_OPTIMIZER_NAMES,
        metavar="OPTIMIZER",
        default="adamw",
        help="Optimizer family or hybrid matrix/AdamW split across 41 core + 21 frontier optimizers (default: adamw)",
    )
    opt_group.add_argument(
        "--muon-scale-mode",
        choices=("moonlight", "spectral_mup", "annealed_mup"),
        default=None,
        help="Width/aspect scaling rule for matrix optimizers",
    )
    opt_group.add_argument(
        "--lr", type=float, default=1e-3, help="Peak learning rate for primary/matrix parameters (default: 1e-3)"
    )
    opt_group.add_argument(
        "--adam-lr", type=float, default=None, help="Optional separate LR for AdamW-protected parameter roles"
    )
    opt_group.add_argument("--min-lr-ratio", type=float, default=None, help="Minimum LR ratio at end of decay schedule")
    opt_group.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default="cosine",
        help="Learning-rate decay schedule (default: cosine)",
    )
    opt_group.add_argument("--warmup-steps", type=int, default=5, help="Linear warmup steps (default: 5)")
    opt_group.add_argument("--decay-steps", type=int, default=None, help="Explicit decay phase steps for WSD schedules")
    opt_group.add_argument(
        "--weight-decay", type=float, default=0.01, help="Decoupled weight decay coefficient (default: 0.01)"
    )
    opt_group.add_argument(
        "--grad-clip", type=float, default=1.0, help="Global gradient L2 norm clip threshold (default: 1.0)"
    )
    opt_group.add_argument(
        "--z-loss-coef", type=float, default=0.0, help="Output log-Z stabilization auxiliary loss weight (default: 0.0)"
    )
    opt_group.add_argument(
        "--qk-clip-tau",
        type=float,
        default=0.0,
        help="MuonClip attention logit threshold tau; 0 disables (default: 0.0)",
    )
    opt_group.add_argument(
        "--wsm-merge-window", type=int, default=0, help="WSM trailing checkpoint merge window; 0 disables (default: 0)"
    )
    opt_group.add_argument(
        "--seed", type=int, default=42, help="PRNG seed for model init and synthetic data (default: 42)"
    )

    dist_group = parser.add_argument_group("Distributed & TPU")
    dist_group.add_argument(
        "--backend",
        choices=("auto", "cpu", "ddp", "fsdp2", "tpu_xla"),
        help="Execution backend (default: auto-detected)",
    )
    dist_group.add_argument(
        "--mode",
        choices=("research", "formal"),
        default="research",
        help="Run admission mode: research allows diagnostics; formal enforces full audit (default: research)",
    )
    dist_group.add_argument(
        "--speedups",
        choices=("none", "exact", "fast"),
        default="none",
        help="Kernel speedup mode (default: none)",
    )
    dist_group.add_argument("--bf16", action="store_true", help="Enable bfloat16 mixed-precision compute")
    dist_group.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable transformer block activation checkpointing (default: False)",
    )
    dist_group.add_argument("--tpu-fsdp", type=int, default=0, help="TPU FSDP sharding degree; 0 disables (default: 0)")
    dist_group.add_argument(
        "--tpu-chip-type", default="v6e", help="Target TPU chip profile for XLA compilation (default: v6e)"
    )
    dist_group.add_argument("--xla-cache-dir", default="", help="Persistent XLA compilation cache directory")
    dist_group.add_argument("--tpu-profile-dir", type=Path, default=None, help="Output directory for TPU XProf traces")
    dist_group.add_argument(
        "--tpu-profile-steps",
        default="",
        help="Comma-separated one-based TPU steps or inclusive ranges to trace (default: all)",
    )

    tele_group = parser.add_argument_group("Telemetry & Checkpointing")
    tele_group.add_argument("--site-config", type=Path, help="Path to local site config JSON (runtime/cache roots)")
    tele_group.add_argument(
        "--output", type=Path, help="Run output directory for checkpoints, metrics, and audit provenance"
    )
    tele_group.add_argument("--run-name", help="Human-readable run name for experiment trackers")
    tele_group.add_argument(
        "--resume", default="auto", help="Resume policy: auto, never, or explicit checkpoint path (default: auto)"
    )
    tele_group.add_argument(
        "--save-every", type=_positive, default=10, help="Checkpoint interval in steps (default: 10)"
    )
    tele_group.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist step checkpoints to disk (default: True)",
    )
    tele_group.add_argument(
        "--eval-every", type=_positive, default=10, help="Validation evaluation interval in steps (default: 10)"
    )
    tele_group.add_argument(
        "--log-every", type=_positive, default=1, help="Metric logging interval in steps (default: 1)"
    )
    tele_group.add_argument(
        "--telemetry-every", type=int, default=0, help="Internal health telemetry interval; 0 disables (default: 0)"
    )
    tele_group.add_argument(
        "--telemetry-profile",
        choices=("core", "full"),
        default="core",
        help="Internal telemetry collection detail profile (default: core)",
    )
    tele_group.add_argument(
        "--max-wall-hours", type=float, default=None, help="Soft wallclock limit in hours for clean preemption pause"
    )
    tele_group.add_argument("--trackers", help="Comma-separated tracking backends")
    tele_group.add_argument(
        "--tracker-project", default="tinyarch-lab", help="Project name for experiment trackers (default: tinyarch-lab)"
    )
    tele_group.add_argument(
        "--wandb-mode", choices=("disabled", "offline", "online"), help="Weights & Biases sync mode"
    )
    tele_group.add_argument(
        "--swanlab-mode", choices=("disabled", "local", "offline", "cloud"), help="SwanLab tracking mode"
    )

    return parser
