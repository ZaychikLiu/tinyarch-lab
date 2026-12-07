"""Command-line entry points for reproducible local experiments and cost models."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import textwrap
from collections.abc import Sequence
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from tinyarch_lab import __version__

from .train_args import _positive, add_train_arguments

_HELP_SECTIONS = (
    ("Core Workflows", ("list", "audit", "diff", "train", "eval", "generate", "doctor")),
    ("Models & Plugins", ("model", "plugins", "new-method", "calibrate", "parity")),
    ("Diagnostics & Verification", ("lenses", "monitor", "diagnose-run", "audit-run", "export-run", "check-public")),
    ("Systems & Scaling", ("systems", "bench", "ablate", "conjectures", "core-eval", "throughput")),
    (
        "Demos & Maintainer",
        (
            "export-site",
            "prepare",
            "merge-checkpoints",
            "dlm-demo",
            "rl-demo",
            "gym-demo",
            "gym-serve",
            "gym-trial",
            "gym-verify-submission",
            "multimodal-demo",
            "check-speedups",
        ),
    ),
)

_HIDDEN_FLAT_ALIASES = frozenset(
    {
        "roofline",
        "parallelism",
        "mup-check",
        "universal-fit",
        "transfer-diag",
        "megatron-export",
        "backends",
    }
)


class _GroupedHelpFormatter(argparse.HelpFormatter):
    """Render top-level CLI subcommands under clean functional sections."""

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction) and action.dest == "command":
            help_by_name = {sub.dest: (sub.help or "") for sub in action._get_subactions()}
            seen: set[str] = set()
            lines: list[str] = []
            width = max(72, self._width)
            col_width = 20
            for section_title, names in _HELP_SECTIONS:
                present = [name for name in names if name in help_by_name]
                if not present:
                    continue
                if lines:
                    lines.append("")
                lines.append(f"  {section_title}:")
                for name in present:
                    seen.add(name)
                    desc = help_by_name[name]
                    wrapped = textwrap.wrap(desc, width=max(32, width - (4 + col_width))) if desc else [""]
                    lines.append(f"    {name:{col_width}s}{wrapped[0]}")
                    for cont in wrapped[1:]:
                        lines.append(f"    {'':{col_width}s}{cont}")
            extras = [name for name in help_by_name if name not in seen and name not in _HIDDEN_FLAT_ALIASES]
            if extras:
                lines.append("")
                lines.append("  Other:")
                for name in extras:
                    lines.append(f"    {name:{col_width}s}{help_by_name[name]}")
            return "\n".join(lines) + "\n"
        return super()._format_action(action)


_FAMILIES = (
    "baseline",
    "linear",
    "sparse",
    "kv_friendly",
    "hybrid",
    "residual",
    "moe",
    "looped",
    "memory",
    "others",
)

_HOOK_CHOICES = ("mixer", "ffn", "block", "model", "config_overrides")

HARDWARE_IDS = (
    "a100_80gb",
    "apple_m3_ultra",
    "apple_m4_max",
    "b200_sxm",
    "gb200_nvl72",
    "gb300_nvl144",
    "h100_sxm",
    "h200_sxm",
    "h20_96gb",
    "mi300x",
    "mi355x",
    "rtx_5090",
    "tpu_v5p",
    "tpu_v6e",
    "tpu_v7_ironwood",
    "vera_rubin_nvl72",
)

KV_ARCHITECTURES = (
    "mha",
    "gqa",
    "mqa",
    "mla",
    "gva_kv",
    "swa",
    "gdn",
    "kda",
    "hybrid_3_1_gdn_full",
    "hybrid_3_1_kda_mla",
    "hybrid_5_1_swa_full",
    "yoco",
)


def _add_format_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--format",
        choices=("auto", "table", "json"),
        default="auto",
        help="Output format (auto: table on TTY or for list, json when piped)",
    )
    sub.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output (shorthand for --format json)",
    )


def _resolve_output_format(args: argparse.Namespace, *, table_on_non_tty: bool = False) -> str:
    if getattr(args, "json", False):
        return "json"
    fmt = getattr(args, "format", "auto")
    if fmt in ("table", "json"):
        return fmt
    if table_on_non_tty:
        return "table"
    return "table" if sys.stdout.isatty() else "json"


def _add_list_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--family", choices=_FAMILIES, help="Filter presets by architecture family")
    _add_format_args(sub)


def _add_diff_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("preset_a", help="Anchor preset name")
    sub.add_argument("preset_b", help="Second preset name to compare")
    sub.add_argument("preset_c", nargs="?", help="Optional third preset name to compare")
    sub.add_argument("--seq-len", type=_positive, help="Sequence length override for cost comparison")
    _add_format_args(sub)


def _add_plugins_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--audit", action="store_true", help="Validate every plugin contract")
    sub.add_argument("--name", help="Filter plugins by exact plugin name")
    sub.add_argument(
        "--check-unknown-ops",
        action="store_true",
        help="Require unknown_ops == {} under cost tracing during --audit",
    )
    _add_format_args(sub)


def _add_new_method_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("slug", help="Lowercase snake_case plugin identifier")
    sub.add_argument("--family", required=True, choices=_FAMILIES, help="Target architecture family")
    sub.add_argument("--hook", required=True, choices=_HOOK_CHOICES, help="Plugin extension hook type")
    sub.add_argument(
        "--out-dir", type=Path, default=Path("tinyarch_lab/methods"), help="Parent directory for plugin package"
    )
    sub.add_argument("--with-test", action="store_true", help="Generate contract and cost-audit pytest smoke test")


def _add_mup_check_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--preset", default="dense_gqa", help="Preset name for muP/SP coordinate check")


def _add_roofline_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--preset", help="Populate architecture geometry from a registered preset")
    sub.add_argument("--hw", choices=HARDWARE_IDS, default="h100_sxm", help="Hardware profile ID")
    sub.add_argument("--arch", choices=KV_ARCHITECTURES, default="gqa", help="Attention/cache layout family")
    sub.add_argument("--seq-len", type=_positive, default=None, help="Sequence length override")
    sub.add_argument("--params-total", type=float, default=7, help="Total parameters in billions")
    sub.add_argument("--params-active", type=float, default=7, help="Active parameters in billions")
    sub.add_argument("--n-layers", type=_positive, default=32, help="Number of transformer layers")
    sub.add_argument("--n-heads", type=_positive, default=32, help="Number of query heads")
    sub.add_argument("--n-kv-heads", type=_positive, default=8, help="Number of KV heads")
    sub.add_argument("--head-dim", type=_positive, default=128, help="Head dimension")
    sub.add_argument("--batch-size", type=_positive, default=1, help="Inference batch size")
    sub.add_argument("--precision", choices=("bf16", "fp16", "fp8", "fp4"), default="bf16", help="Compute precision")


def _add_parallelism_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--preset", help="Populate model dimensions from a registered preset")
    sub.add_argument("--params-total", type=float, default=None, help="Total parameters in billions")
    sub.add_argument("--params-active", type=float, default=None, help="Active parameters in billions")
    for name in (
        "n-gpus",
        "gpus-per-node",
        "n-layers",
        "d-model",
        "n-heads",
        "n-kv-heads",
        "seq-len",
        "global-batch-tokens",
        "tp",
        "pp",
        "ep",
        "cp",
    ):
        sub.add_argument("--" + name, type=_positive, default=None, help=f"Override {name}")
    sub.add_argument("--hw", choices=HARDWARE_IDS, default="h100_sxm", help="Hardware profile ID")
    sub.add_argument(
        "--cp-mode", choices=("ring", "ulysses"), default="ring", help="Context-parallel communication mode"
    )
    sub.add_argument(
        "--optimizer",
        choices=("muon_hybrid", "adamw", "adam", "sgd"),
        default="muon_hybrid",
        help="Optimizer state memory profile",
    )
    sub.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Account for activation checkpointing",
    )
    sub.add_argument("--dualpipe", action="store_true", help="Use DualPipe bidirectional pipeline schedule")


def _add_universal_fit_args(sub: argparse.ArgumentParser) -> None:
    ufit_src = sub.add_mutually_exclusive_group(required=True)
    ufit_src.add_argument("--input", type=Path, help="Input scaling trajectory JSON file")
    ufit_src.add_argument("--demo", action="store_true", help="Run built-in synthetic scaling family demo")
    sub.add_argument("--schedule", default="cosine", help="LR schedule assumed in trajectory fit")
    sub.add_argument(
        "--horizon-rule",
        choices=("wd_only", "sqrt_t", "completep"),
        default="wd_only",
        help="Companion horizon LR/WD scaling rule",
    )


def _add_transfer_diag_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--input", type=Path, required=True, help="JSON file of cross-scale source/target scores")
    sub.add_argument("--min-spearman", type=float, default=0.7, help="Minimum Spearman rho threshold")
    sub.add_argument("--higher-is-better", action="store_true", help="Rank higher metric values first")


def _add_megatron_export_args(sub: argparse.ArgumentParser) -> None:
    megatron_src = sub.add_mutually_exclusive_group()
    megatron_src.add_argument("--preset", default="t3_moe_relu2", help="Preset to export")
    megatron_src.add_argument("--config", type=Path, help="Serialized LMConfig JSON to export")
    for flag in ("tp", "pp", "ep", "cp"):
        sub.add_argument("--" + flag, type=_positive, default=1, help=f"{flag.upper()} parallelism degree")
    sub.add_argument("--global-batch-tokens", type=_positive, default=1_048_576, help="Global batch size in tokens")
    sub.add_argument("--seq-len", type=_positive, default=None, help="Sequence length override")
    sub.add_argument("--fp32", action="store_true", help="Export FP32 recipe instead of bf16")


def build_parser() -> argparse.ArgumentParser:
    """Build the TinyArch Lab CLI parser without importing torch or training modules."""
    parser = argparse.ArgumentParser(
        prog="tinyarch-lab",
        description=__doc__,
        formatter_class=_GroupedHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(
        title="Commands",
        dest="command",
        required=True,
        metavar="<command>",
    )

    listing = commands.add_parser("list", help="List architecture presets")
    _add_list_args(listing)
    listing.set_defaults(_resolved_command="list")

    audit_help = {
        "audit": "Audit model FLOPs, parameters, and KV/state footprint",
        "calibrate": "Calibrate preset width/depth to match anchor FLOPs/token",
        "parity": "Verify FP32 chunkwise-vs-recurrent and batch-invariance parity",
        "mup-check": "Run muP/SP width-scaling coordinate check",
    }
    for command in ("audit", "calibrate", "parity", "mup-check"):
        sub = commands.add_parser(command, help=audit_help[command])
        sub.set_defaults(_resolved_command=command)
        if command == "mup-check":
            _add_mup_check_args(sub)
        else:
            sub.add_argument(
                "--preset", default="dense_gqa", help="Registered preset or plugin name (default: dense_gqa)"
            )
            if command == "audit":
                sub.add_argument("--seq-len", type=_positive, help="Override sequence length for cost trace")
                sub.add_argument(
                    "--verbose", action="store_true", help="Include full optimizer and ATen op breakdowns in table mode"
                )
                _add_format_args(sub)
            elif command == "calibrate":
                sub.add_argument("--anchor", default="dense_gqa", help="Reference anchor preset (default: dense_gqa)")
                sub.add_argument("--tol", type=float, default=0.01, help="Relative FLOPs/token calibration tolerance")

    roof = commands.add_parser("roofline", help="Analytical inference roofline (not a measured benchmark)")
    _add_roofline_args(roof)
    roof.set_defaults(_resolved_command="roofline")

    parallel = commands.add_parser("parallelism", help="Analytical TP/PP/EP/CP/FSDP planner")
    _add_parallelism_args(parallel)
    parallel.set_defaults(_resolved_command="parallelism")

    bench = commands.add_parser("bench", help="Run all six deterministic micro benchmark suites")
    bench.add_argument("--fast", action="store_true", help="Run reduced-step smoke benchmark")
    bench.add_argument("--workers", type=_positive, default=1, help="Parallel worker processes")
    bench.add_argument("--out", type=Path, default=Path("results/bench.json"), help="Output JSON path")
    bench.set_defaults(_resolved_command="bench")

    export = commands.add_parser("export-site", help="Write benchmark and research atlas JSON")
    export.add_argument("--fast", action="store_true", help="Run reduced-step fast export")
    export.add_argument("--workers", type=_positive, default=None, help="Parallel worker processes")
    export.add_argument("--out-dir", type=Path, default=Path("website/src/data"), help="Output directory")
    export.set_defaults(_resolved_command="export-site")

    for name, selector, help_text in (
        ("ablate", "suite", "Run CPU ablation suites"),
        ("conjectures", "lab", "Run CPU conjecture verification labs"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(_resolved_command=name)
        selection = sub.add_mutually_exclusive_group(required=True)
        selection.add_argument("--" + selector, help=f"Run a single {selector} by ID")
        selection.add_argument("--all", action="store_true", help=f"Run all registered {name}")
        selection.add_argument(
            "--list",
            action="store_true",
            help=(
                "List core and extended ablation suite names"
                if name == "ablate"
                else "List core and frontier conjecture lab IDs"
            ),
        )
        if name == "ablate":
            sub.add_argument("--include-extended", action="store_true", help="Include extended suites with --all")
            sub.add_argument("--strict-triple-alignment", action="store_true", help="Enforce strict triple alignment")
            sub.add_argument("--per-arm-hpo", action="store_true", help="Enable bounded per-arm HPO sweep")
        sub.add_argument("--fast", action="store_true", help="Use fast micro-step settings")
        sub.add_argument("--workers", type=_positive, default=1, help="Parallel worker processes")

    plugins = commands.add_parser("plugins", help="List method plugin metadata")
    _add_plugins_args(plugins)
    plugins.set_defaults(_resolved_command="plugins")

    dlm = commands.add_parser("dlm-demo", help="Run the toy multi-epoch AR/DLM study")
    dlm.add_argument("--fast", action="store_true", help="Run reduced-step smoke demo")
    dlm.set_defaults(_resolved_command="dlm-demo")

    rl = commands.add_parser("rl-demo", help="Run the toy parity RLVR study")
    rl.add_argument(
        "--algorithm",
        default="grpo",
        choices=(
            "grpo",
            "dapo",
            "reinforce_pp",
            "rloo",
            "maxrl",
            "gspo",
            "cispo",
            "sapo",
            "reinforce_zero",
            "vimco",
            "dr_grpo",
            "gmpo",
        ),
        help="RLVR policy optimization algorithm",
    )
    rl.add_argument("--mismatch-noise", type=float, default=0.0, help="Synthetic rollout-policy mismatch noise")
    rl.set_defaults(_resolved_command="rl-demo")

    gym = commands.add_parser("gym-demo", help="Submit a bounded micro run and verify signed evidence")
    gym.set_defaults(_resolved_command="gym-demo")

    gym_serve = commands.add_parser("gym-serve", help="Start the TinyArch Lab Arena MCP stdio or HTTP server")
    gym_serve.add_argument("--transport", choices=("stdio", "http"), default="stdio", help="Server transport mode")
    gym_serve.add_argument("--host", default="127.0.0.1", help="Loopback HTTP bind host")
    gym_serve.add_argument("--port", type=int, default=0, help="HTTP port (0 chooses an ephemeral port)")
    gym_serve.add_argument("--db", default=":memory:", help="SQLite ledger and Arena store path")
    gym_serve.add_argument("--profile", default="micro_synthetic", help="Default Arena execution profile")
    gym_serve.add_argument("--resources", type=Path, default=None, help="Optional GPU or TPU resource manifest JSON")
    gym_serve.add_argument("--data-dir", type=Path, default=None, help="Optional tokenized dataset directory")
    gym_serve.add_argument("--auth-token", default=None, help="Optional explicit HTTP bearer token")
    gym_serve.add_argument(
        "--isolation",
        choices=("auto", "subprocess_rlimit", "bwrap", "docker", "none"),
        default="auto",
        help="Sandbox isolation mode",
    )
    gym_serve.set_defaults(_resolved_command="gym-serve")

    gym_trial = commands.add_parser("gym-trial", help="Run an end-to-end Agent Arena trial from a TOML session spec")
    gym_trial.add_argument("--config", type=Path, required=True, help="TOML session config path")
    gym_trial.add_argument(
        "--dry-run", action="store_true", help="Inspect resolved trial configuration without running"
    )
    gym_trial.add_argument("--profile", default=None, help="Override execution profile")
    gym_trial.add_argument("--resources", type=Path, default=None, help="Optional GPU or TPU resource manifest JSON")
    gym_trial.add_argument("--data-dir", type=Path, default=None, help="Optional tokenized dataset directory")
    gym_trial.add_argument("--output-dir", type=Path, default=None, help="Directory for trial ledger and artifacts")
    gym_trial.add_argument("--agent-cmd", default=None, help="Override coding-agent command")
    gym_trial.set_defaults(_resolved_command="gym-trial")

    gym_verify = commands.add_parser(
        "gym-verify-submission", help="Verify an exported Arena submission bundle, trajectory, or card"
    )
    gym_verify.add_argument("path", type=Path, help="Path to submission bundle, trajectory, or card JSON")
    gym_verify.add_argument("--secret-key", default=None, help="Optional HMAC secret key for bundle verification")
    gym_verify.set_defaults(_resolved_command="gym-verify-submission")

    diagnose = commands.add_parser("diagnose-run", help="Inspect training telemetry and health history")
    diagnose.add_argument("run_dir", type=Path, help="Training run directory")
    diagnose.add_argument("--rank", type=int, help="Specific distributed rank to inspect")
    diagnose.add_argument("--policy", choices=("default",), default="default", help="Health alert policy")
    diagnose.add_argument("--verify-audit", action="store_true", help="Also verify run audit integrity")
    diagnose.set_defaults(_resolved_command="diagnose-run")

    audit_run = commands.add_parser("audit-run", help="Verify a completed training run without modifying it")
    audit_run.add_argument("run_dir", nargs="?", type=Path, help="Training run directory")
    audit_run.add_argument("--run-dir", dest="run_dir_option", type=Path, help="Training run directory (flag form)")
    audit_run.add_argument("--output", type=Path, help="Optional path to write audit report JSON")
    audit_run.set_defaults(_resolved_command="audit-run")

    export_run = commands.add_parser("export-run", help="Create or verify immutable public result ledgers")
    selection = export_run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--check", action="store_true", help="Verify all committed public evidence ledgers")
    selection.add_argument("--run-dir", type=Path, help="Run directory to export into a sealed ledger")
    export_run.add_argument("--root", type=Path, default=Path("."), help="Repository root for --check")
    export_run.add_argument("--run-id", help="Immutable run ledger ID")
    export_run.add_argument("--title", help="Human-readable ledger title")
    export_run.add_argument("--method-id", help="Registered method or preset ID")
    export_run.add_argument("--audit-path", type=Path, help="Path to audit-run JSON output")
    export_run.add_argument(
        "--out-dir", type=Path, default=Path("results/runs"), help="Output directory for run ledger"
    )
    export_run.add_argument("--tier", help="Benchmark tier label (e.g. T0)")
    export_run.add_argument(
        "--integrity-only",
        action="store_true",
        help="Verify ledger seals and schema integrity without re-tracing model costs",
    )
    export_run.set_defaults(_resolved_command="export-run")

    public = commands.add_parser("check-public", help="Check repository files for private data")
    public.add_argument("--root", type=Path, default=Path("."), help="Repository root directory")
    public.set_defaults(_resolved_command="check-public")

    doctor = commands.add_parser("doctor", help="Diagnose config traps, runtime environment, and public hygiene")
    doctor_target = doctor.add_mutually_exclusive_group()
    doctor_target.add_argument("--preset", help="Preset name to diagnose")
    doctor_target.add_argument("--config", type=Path, help="Config JSON file to diagnose")
    doctor_target.add_argument("--all", action="store_true", help="Diagnose all registered presets")
    doctor.add_argument(
        "--determinism",
        action="store_true",
        help="Verify seeded forward/backward determinism and checkpoint round-trip parity",
    )
    doctor.add_argument(
        "--determinism-suite",
        action="store_true",
        help="Run determinism checks across representative dense, linear, MoE, and looped presets",
    )
    doctor.add_argument(
        "--presets",
        nargs="+",
        default=None,
        help="Preset list for --determinism-suite or multi-preset --determinism",
    )
    doctor.add_argument(
        "--require-safetensors",
        action="store_true",
        help="Fail determinism check if safetensors is not installed",
    )
    doctor.add_argument("--seed", type=int, default=2026, help="Seed used with --determinism")
    _add_format_args(doctor)
    doctor.set_defaults(_resolved_command="doctor")

    diff_cmd = commands.add_parser("diff", help="Compare 2 or 3 presets across axes, modifiers, and audited cost")
    _add_diff_args(diff_cmd)
    diff_cmd.set_defaults(_resolved_command="diff")

    new_method = commands.add_parser("new-method", help="Scaffold a zero-edit method plugin")
    _add_new_method_args(new_method)
    new_method.set_defaults(_resolved_command="new-method")

    merge_cmd = commands.add_parser("merge-checkpoints", help="Merge verified checkpoints via WSMCheckpointMerger")
    merge_cmd.add_argument("--checkpoints", nargs="+", required=True, type=Path, help="Checkpoint paths to merge")
    merge_cmd.add_argument("--weights", nargs="+", type=float, help="Optional positive weights per checkpoint")
    merge_cmd.add_argument("--out", required=True, type=Path, help="Output checkpoint file or directory")
    merge_cmd.set_defaults(_resolved_command="merge-checkpoints")

    train_cmd = commands.add_parser("train", help="Run resumable training")
    add_train_arguments(train_cmd)
    train_cmd.set_defaults(_resolved_command="train")

    evaluation = commands.add_parser("eval", help="Evaluate a verified checkpoint")
    evaluation.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint directory or file")
    evaluation.add_argument(
        "--dataset", choices=("synthetic", "shards"), default="synthetic", help="Evaluation data source"
    )
    evaluation.add_argument("--data-dir", type=Path, help="Directory containing binary token shards")
    evaluation.add_argument("--batch-size", type=_positive, default=8, help="Evaluation batch size")
    evaluation.add_argument("--seed", type=int, default=42, help="Evaluation PRNG seed")
    evaluation.add_argument("--probes", action="store_true", help="Run MQAR and induction probes")
    evaluation.add_argument("--run-audits", action="store_true", help="Run diagnostic evaluation audits")
    evaluation.add_argument("--max-docs", type=_positive, default=256, help="Maximum shard documents to evaluate")
    evaluation.add_argument("--output", type=Path, help="Optional output JSON path")
    evaluation.set_defaults(_resolved_command="eval")

    generation = commands.add_parser("generate", help="Generate token IDs with reference decoding")
    source = generation.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Verified checkpoint path")
    source.add_argument("--preset", default="dense_gqa", help="Preset name when no checkpoint is supplied")
    generation.add_argument("--prompt", default="", help="UTF-8 prompt string for byte-level generation")
    generation.add_argument("--tokens", help="Comma-separated token IDs")
    generation.add_argument("--max-new-tokens", type=_positive, default=16, help="Maximum tokens to generate")
    generation.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy)")
    generation.add_argument("--seed", type=int, default=42, help="PRNG seed for sampling")
    generation.set_defaults(_resolved_command="generate")

    backends_cmd = commands.add_parser("backends", help="Probe optional kernel and accelerator capabilities")
    backends_cmd.set_defaults(_resolved_command="backends")

    core_eval = commands.add_parser("core-eval", help="Run CORE-22 evaluation or synthetic smoke scaffold")
    core_source = core_eval.add_mutually_exclusive_group()
    core_source.add_argument("--preset", default="dense_gqa", help="Preset name")
    core_source.add_argument("--checkpoint", type=Path, help="Verified checkpoint path")
    core_eval.add_argument("--tasks-dir", type=Path, help="Directory with CORE-22 task files")
    core_eval.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke evaluation")
    core_eval.add_argument("--long-context", action="store_true", help="Run long-context needle/multikey evaluation")
    core_eval.add_argument(
        "--long-context-mode",
        choices=("random", "natural_multikey"),
        default="random",
        help="Long-context probe mode",
    )
    core_eval.add_argument("--strict-length", action="store_true", help="Enforce full configured sequence length")
    core_eval.add_argument("--generative-em", action="store_true", help="Run generative exact-match evaluation")
    core_eval.add_argument("--seed", type=int, default=42, help="PRNG seed")
    core_eval.set_defaults(_resolved_command="core-eval")

    prepare = commands.add_parser(
        "prepare", help="Prepare synthetic shards, validate local data, or emit pinned Climbmix manifest"
    )
    prepare.add_argument(
        "--source", choices=("synthetic", "local", "climbmix"), default="synthetic", help="Dataset source"
    )
    prepare.add_argument("--out-dir", type=Path, default=Path("data/prepared"), help="Output directory")
    prepare.add_argument("--data-dir", type=Path, help="Input directory for local validation")
    prepare.add_argument("--num-tokens", type=_positive, default=4096, help="Token count for synthetic shards")
    prepare.add_argument("--vocab-size", type=_positive, default=256, help="Vocabulary size for synthetic shards")
    prepare.add_argument("--seed", type=int, default=42, help="PRNG seed")
    prepare.add_argument(
        "--binary-dtype", choices=("uint16", "uint32"), default="uint16", help="Shard binary integer dtype"
    )
    prepare.add_argument("--layout", choices=("flat", "split"), default="split", help="Shard directory layout")
    prepare.add_argument("--max-tokens", type=_positive, default=None, help="Optional token cap")
    prepare.add_argument("--dry-run", action="store_true", help="Validate/plan without writing shards")
    prepare.set_defaults(_resolved_command="prepare")

    multimodal = commands.add_parser("multimodal-demo", help="Run compact multimodal prefix-embedding verification")
    multimodal.add_argument("--preset", default="dense_gqa", help="Preset name")
    multimodal.add_argument("--fast", action="store_true", help="Run reduced-step demo")
    multimodal.add_argument("--seed", type=int, default=42, help="PRNG seed")
    multimodal.set_defaults(_resolved_command="multimodal-demo")

    check_sp = commands.add_parser("check-speedups", help="Verify deterministic numerical parity of --speedups modes")
    check_sp.add_argument("--preset", default="dense_gqa", help="Preset name")
    check_sp.add_argument("--mode", choices=("exact", "fast"), default="exact", help="Speedup mode to verify")
    check_sp.add_argument("--steps", type=_positive, default=2, help="Verification steps")
    check_sp.add_argument("--seed", type=int, default=42, help="PRNG seed")
    check_sp.set_defaults(_resolved_command="check-speedups")

    megatron = commands.add_parser(
        "megatron-export", help="Export a Megatron-Core TransformerConfig recipe for a preset or config"
    )
    _add_megatron_export_args(megatron)
    megatron.set_defaults(_resolved_command="megatron-export")

    throughput_cmd = commands.add_parser(
        "throughput",
        help="Measure local-host synthetic micro-throughput (not cluster wallclock)",
    )
    throughput_cmd.add_argument("--preset", default="dense_gqa", help="Preset name")
    throughput_cmd.add_argument("--batch-size", type=_positive, default=2, help="Micro-batch size")
    throughput_cmd.add_argument("--seq-len", type=_positive, default=None, help="Sequence length override")
    throughput_cmd.add_argument("--steps", type=_positive, default=3, help="Timed steps")
    throughput_cmd.add_argument("--no-backward", action="store_true", help="Measure forward pass only")
    throughput_cmd.set_defaults(_resolved_command="throughput")

    ufit = commands.add_parser(
        "universal-fit",
        help="Fit universal scaling law collapse and companion horizon LR/WD scaling",
    )
    _add_universal_fit_args(ufit)
    ufit.set_defaults(_resolved_command="universal-fit")

    tdiag = commands.add_parser(
        "transfer-diag",
        help="Fail-closed n>=5 cross-scale Spearman rank-inversion diagnostic for T1-Bridge/T2 telemetry",
    )
    _add_transfer_diag_args(tdiag)
    tdiag.set_defaults(_resolved_command="transfer-diag")

    lenses_cmd = commands.add_parser(
        "lenses",
        help="Run 4-in-1 mechanistic lenses (LogitLens, TunedLens, CodaLens, JLens)",
    )
    lenses_src = lenses_cmd.add_mutually_exclusive_group()
    lenses_src.add_argument("--preset", default="loop_prc", help="Preset name")
    lenses_src.add_argument("--checkpoint", type=Path, help="Verified checkpoint path")
    lenses_cmd.add_argument(
        "--mode", choices=("logit", "tuned", "coda", "jlens", "all"), default="all", help="Lens mode"
    )
    lenses_cmd.add_argument("--seq-len", type=_positive, default=16, help="Probe sequence length")
    lenses_cmd.add_argument("--top-k", type=_positive, default=5, help="Top-k predicted tokens per layer")
    lenses_cmd.add_argument("--fit-steps", type=int, default=15, help="TunedLens fitting steps")
    lenses_cmd.add_argument("--position", type=int, default=-1, help="Token position for JLens Jacobian probe")
    lenses_cmd.add_argument("--seed", type=int, default=42, help="PRNG seed")
    lenses_cmd.add_argument("--output", type=Path, help="Optional output JSON path")
    _add_format_args(lenses_cmd)
    lenses_cmd.set_defaults(_resolved_command="lenses")

    monitor_cmd = commands.add_parser(
        "monitor",
        help="Run pluggable specialist monitoring components or inspect a run directory",
    )
    monitor_src = monitor_cmd.add_mutually_exclusive_group()
    monitor_src.add_argument("--preset", default=None, help="Preset name for live forward monitoring")
    monitor_src.add_argument("--checkpoint", type=Path, help="Verified checkpoint path")
    monitor_src.add_argument("--run-dir", type=Path, help="Existing training run directory to inspect")
    monitor_cmd.add_argument(
        "--components",
        default="all",
        help="Comma-separated monitor names (moe, loop, depth_residual, mixers, precision_rlvr) or 'all'",
    )
    monitor_cmd.add_argument("--seq-len", type=_positive, default=16, help="Sequence length")
    monitor_cmd.add_argument("--seed", type=int, default=42, help="PRNG seed")
    monitor_cmd.add_argument("--depthbench", action="store_true", help="Include real DepthBench probe")
    monitor_cmd.add_argument("--rank", type=int, default=None, help="Distributed rank for --run-dir inspection")
    monitor_cmd.add_argument("--output", type=Path, help="Optional output JSON path")
    _add_format_args(monitor_cmd)
    monitor_cmd.set_defaults(_resolved_command="monitor")

    # Grouped namespace aliases (preserve all flat subcommands above).
    model_group = commands.add_parser("model", help="Model preset, diff, plugin, and scaffolding commands")
    model_sub = model_group.add_subparsers(dest="model_command", required=True, metavar="<subcommand>")
    m_list = model_sub.add_parser("list", help="List architecture presets")
    _add_list_args(m_list)
    m_list.set_defaults(_resolved_command="list")
    m_diff = model_sub.add_parser("diff", help="Compare 2 or 3 presets across axes, modifiers, and audited cost")
    _add_diff_args(m_diff)
    m_diff.set_defaults(_resolved_command="diff")
    m_plugins = model_sub.add_parser("plugins", help="List method plugin metadata")
    _add_plugins_args(m_plugins)
    m_plugins.set_defaults(_resolved_command="plugins")
    m_new = model_sub.add_parser("new", help="Scaffold a zero-edit method plugin")
    _add_new_method_args(m_new)
    m_new.set_defaults(_resolved_command="new-method")

    systems_group = commands.add_parser("systems", help="Systems roofline, parallelism, scaling, and backend commands")
    systems_sub = systems_group.add_subparsers(dest="systems_command", required=True, metavar="<subcommand>")
    s_roof = systems_sub.add_parser("roofline", help="Analytical inference roofline (not a measured benchmark)")
    _add_roofline_args(s_roof)
    s_roof.set_defaults(_resolved_command="roofline")
    s_par = systems_sub.add_parser("parallelism", help="Analytical TP/PP/EP/CP/FSDP planner")
    _add_parallelism_args(s_par)
    s_par.set_defaults(_resolved_command="parallelism")
    s_mup = systems_sub.add_parser("mup", help="Run muP/SP width-scaling coordinate check")
    _add_mup_check_args(s_mup)
    s_mup.set_defaults(_resolved_command="mup-check")
    s_fit = systems_sub.add_parser(
        "scaling-fit", help="Fit universal scaling law collapse and companion horizon LR/WD scaling"
    )
    _add_universal_fit_args(s_fit)
    s_fit.set_defaults(_resolved_command="universal-fit")
    s_tdiag = systems_sub.add_parser("transfer", help="Fail-closed n>=5 cross-scale Spearman rank-inversion diagnostic")
    _add_transfer_diag_args(s_tdiag)
    s_tdiag.set_defaults(_resolved_command="transfer-diag")
    s_meg = systems_sub.add_parser("megatron-export", help="Export a Megatron-Core TransformerConfig recipe")
    _add_megatron_export_args(s_meg)
    s_meg.set_defaults(_resolved_command="megatron-export")
    s_back = systems_sub.add_parser("backends", help="Probe optional kernel and accelerator capabilities")
    s_back.set_defaults(_resolved_command="backends")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = getattr(args, "_resolved_command", args.command)

    if command == "list":
        from tinyarch_lab.models.plugins import discover_plugins
        from tinyarch_lab.models.registry import PRESET_META, list_presets

        from .render import render_list

        plugins = discover_plugins()
        rows = []
        for name in list_presets(args.family):
            in_core = name in PRESET_META
            meta = PRESET_META.get(name) or plugins.get(name) or {"family": "others", "title": name}
            rows.append(
                {
                    "name": name,
                    "family": meta.get("family", "others"),
                    "source": "core" if in_core else "plugin",
                    "title": meta.get("title") or name,
                }
            )
        if _resolve_output_format(args, table_on_non_tty=True) == "json":
            core_count = sum(1 for r in rows if r["source"] == "core")
            plugin_count = sum(1 for r in rows if r["source"] == "plugin")
            payload = {
                "schema": "tinyarch-lab-list-v1",
                "family": args.family,
                "count": len(rows),
                "core_count": core_count,
                "plugin_count": plugin_count,
                "presets": rows,
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(render_list(rows, family=args.family))
        return 0

    try:
        config_path = getattr(args, "config", None)
        if config_path is not None:
            raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                raise ValueError(f"--config JSON must be an object, got {type(raw_cfg).__name__}")
        if command == "train":
            from tinyarch_lab.train import train

            result = train(args)
            print(json.dumps(result, allow_nan=False))
            return int(result.get("exit_code", 0))
        elif command == "diagnose-run":
            from tinyarch_lab.diagnostics.run import diagnose_run

            result = diagnose_run(args.run_dir, rank=args.rank, policy=args.policy, verify_audit=args.verify_audit)
            print(json.dumps(result, allow_nan=False, indent=2))
            accepted = result["status"] in ("healthy", "alerts", "insufficient_data")
            return 0 if accepted and (not args.verify_audit or result["audit"]["passed"]) else 1
        elif command == "audit-run":
            from tinyarch_lab.audit_run import audit_run

            directory = args.run_dir_option or args.run_dir
            if directory is None or (args.run_dir_option and args.run_dir):
                raise ValueError("Specify one run directory")
            if args.output and args.output.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Audit output must be outside the run directory")
            result = audit_run(directory)
            if args.output:
                from tinyarch_lab.runtime.tracking import atomic_json

                atomic_json(args.output, result)
        elif command == "export-run":
            from tinyarch_lab.export_run import check, record

            if args.check:
                if "integrity_only" in inspect.signature(check).parameters:
                    result = check(args.root, integrity_only=args.integrity_only)
                elif args.integrity_only:
                    raise ValueError("--integrity-only is not supported by tinyarch_lab.export_run.check")
                else:
                    result = check(args.root)
            else:
                if not all((args.run_id, args.title, args.method_id, args.audit_path)):
                    raise ValueError("Recording requires --run-id, --title, --method-id and --audit-path")
                result = record(
                    args.run_dir,
                    run_id=args.run_id,
                    title=args.title,
                    method_id=args.method_id,
                    audit_path=args.audit_path,
                    out_dir=args.out_dir,
                    tier=args.tier,
                )
        elif command == "check-public":
            from tinyarch_lab.checks.public import check_public_repo

            result = check_public_repo(args.root)
        elif command == "doctor":
            if getattr(args, "determinism_suite", False) or (
                getattr(args, "determinism", False) and getattr(args, "presets", None)
            ):
                from tinyarch_lab.checks.doctor import DEFAULT_DETERMINISM_SUITE, check_determinism_suite, run_doctor

                suite_presets = tuple(args.presets) if getattr(args, "presets", None) else DEFAULT_DETERMINISM_SUITE
                suite_report = check_determinism_suite(
                    presets=suite_presets,
                    seed=args.seed,
                    require_safetensors=bool(getattr(args, "require_safetensors", False)),
                )
                if args.preset is not None or args.config is not None or args.all:
                    result = run_doctor(preset=args.preset, config_path=args.config, check_all=args.all)
                    result["determinism_suite"] = suite_report
                    result["passed"] = bool(result["passed"] and suite_report["passed"])
                else:
                    base_doc = run_doctor()
                    suite_report["environment"] = base_doc["environment"]
                    suite_report["public_check"] = base_doc["public_check"]
                    suite_report["passed"] = bool(suite_report["passed"] and base_doc["passed"])
                    result = suite_report
            elif getattr(args, "determinism", False):
                from tinyarch_lab.checks.doctor import check_determinism, run_doctor

                det_report = check_determinism(
                    preset=args.preset or "dense_gqa",
                    seed=args.seed,
                    require_safetensors=bool(getattr(args, "require_safetensors", False)),
                )
                if args.preset is not None or args.config is not None or args.all:
                    result = run_doctor(preset=args.preset, config_path=args.config, check_all=args.all)
                    result["determinism"] = det_report
                    result["passed"] = bool(result["passed"] and det_report["passed"])
                else:
                    base_doc = run_doctor()
                    det_report["environment"] = base_doc["environment"]
                    det_report["public_check"] = base_doc["public_check"]
                    det_report["passed"] = bool(det_report["passed"] and base_doc["passed"])
                    result = det_report
            else:
                from tinyarch_lab.checks.doctor import run_doctor

                result = run_doctor(preset=args.preset, config_path=args.config, check_all=args.all)
        elif command == "diff":
            from .helpers import _diff_presets

            names = [args.preset_a, args.preset_b] + ([args.preset_c] if args.preset_c else [])
            result = _diff_presets(names, args.seq_len)
        elif command == "new-method":
            from .helpers import _scaffold_new_method

            result = _scaffold_new_method(args.slug, args.family, args.hook, args.out_dir, args.with_test)
        elif command == "merge-checkpoints":
            from .helpers import _merge_checkpoints

            result = _merge_checkpoints(args.checkpoints, args.weights, args.out)
        elif command == "eval":
            from tinyarch_lab.evaluate import evaluate

            result = evaluate(args)
        elif command == "generate":
            from tinyarch_lab.evaluate import generate

            result = generate(args)
        elif command == "audit":
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.protocol.compute import audit_model_cost

            result = audit_model_cost(get_preset(args.preset), seq_len=args.seq_len)
        elif command == "calibrate":
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.protocol.calibrate import calibrate_to_anchor
            from tinyarch_lab.protocol.compute import audit_model_cost

            anchor = get_preset(args.anchor)
            candidate = get_preset(args.preset, seq_len=anchor.seq_len, vocab_size=anchor.vocab_size)
            config, report = calibrate_to_anchor(
                candidate, audit_model_cost(anchor)["flops_per_token"], tolerance=args.tol
            )
            result = {"config": config.to_dict(), "config_fingerprint": config.fingerprint, "calibration": report}
        elif command == "parity":
            from tinyarch_lab.experiments.runner import run_parity_matrix
            from tinyarch_lab.models.registry import get_preset

            get_preset(args.preset)
            result = run_parity_matrix(presets=(args.preset,))
            result["passed"] = all(
                probe.get("skipped") or (probe["finite"] and probe["max_abs_diff"] < 1e-4)
                for row in result["results"]
                for probe in (row["batch_invariance"], row["chunk_vs_recurrent"])
            )
        elif command == "mup-check":
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.scaling.mup import run_coordinate_check

            get_preset(args.preset)
            result = run_coordinate_check(preset=args.preset)
        elif command == "roofline":
            from tinyarch_lab.systems.roofline import analyze_lm_config_systems, analyze_roofline

            if args.preset:
                from tinyarch_lab.models.registry import get_preset

                cfg = get_preset(args.preset)
                result = analyze_lm_config_systems(
                    cfg,
                    hardware_id=args.hw,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    precision=args.precision,
                )
            else:
                seq_len = 8192 if args.seq_len is None else args.seq_len
                result = analyze_roofline(
                    args.hw,
                    args.arch,
                    args.params_active,
                    args.params_total,
                    args.n_layers,
                    args.n_heads,
                    args.n_kv_heads,
                    args.head_dim,
                    seq_len,
                    batch_size=args.batch_size,
                    precision=args.precision,
                )
        elif command == "parallelism":
            from tinyarch_lab.systems.parallelism import plan_3d_parallelism

            kwargs = vars(args).copy()
            for meta_key in ("command", "model_command", "systems_command", "_resolved_command"):
                kwargs.pop(meta_key, None)
            preset_name = kwargs.pop("preset", None)
            if preset_name:
                from tinyarch_lab.models.registry import get_preset
                from tinyarch_lab.protocol.compute import audit_model_cost

                cfg = get_preset(preset_name)
                cost = audit_model_cost(cfg)
                if kwargs["params_total"] is None:
                    kwargs["params_total"] = cost["params_total"] / 1e9
                if kwargs["params_active"] is None:
                    kwargs["params_active"] = cost["params_active"] / 1e9
                if kwargs["n_layers"] is None:
                    kwargs["n_layers"] = cfg.n_layers
                if kwargs["d_model"] is None:
                    kwargs["d_model"] = cfg.d_model
                if kwargs["n_heads"] is None:
                    kwargs["n_heads"] = cfg.n_heads
                if kwargs["n_kv_heads"] is None:
                    kwargs["n_kv_heads"] = cfg.n_kv_heads
                if kwargs["seq_len"] is None:
                    kwargs["seq_len"] = cfg.seq_len
                if kwargs["ep"] is None:
                    kwargs["ep"] = 8 if cfg.ffn in ("moe", "latent_moe") else 1
                kwargs["vocab_size"] = cfg.vocab_size
                if cfg.moe_top_k >= 1:
                    kwargs["top_k"] = cfg.moe_top_k
            defaults = {
                "params_total": 671.0,
                "params_active": 37.0,
                "n_gpus": 64,
                "gpus_per_node": 8,
                "n_layers": 64,
                "d_model": 7168,
                "n_heads": 56,
                "n_kv_heads": 8,
                "seq_len": 8192,
                "global_batch_tokens": 1048576,
                "tp": 1,
                "pp": 1,
                "ep": 8,
                "cp": 1,
            }
            for k, v in defaults.items():
                if kwargs[k] is None:
                    kwargs[k] = v
            kwargs["params_total_b"] = kwargs.pop("params_total")
            kwargs["params_active_b"] = kwargs.pop("params_active")
            kwargs["hw_id"] = kwargs.pop("hw")
            result = plan_3d_parallelism(**kwargs)
        elif command == "bench":
            from tinyarch_lab.experiments.runner import run_full_benchmark

            result = run_full_benchmark(fast=args.fast, workers=args.workers)
            serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(serialized, encoding="utf-8")
            print(str(args.out))
            return 0
        elif command == "ablate":
            from tinyarch_lab.experiments.ablations import (
                ABLATION_SUITES,
                EXTENDED_ABLATION_SUITES,
                list_ablation_suites,
                run_ablation_suite,
                run_all_ablation_suites,
            )

            if args.list:
                result = {
                    "core": list_ablation_suites(include_extended=False),
                    "extended": list(EXTENDED_ABLATION_SUITES),
                    "all": list_ablation_suites(include_extended=True),
                    "core_count": len(ABLATION_SUITES),
                    "extended_count": len(EXTENDED_ABLATION_SUITES),
                }
            elif args.all:
                result = run_all_ablation_suites(
                    fast=args.fast,
                    workers=args.workers,
                    include_extended=bool(args.include_extended),
                )
            else:
                kwargs = {}
                if args.strict_triple_alignment:
                    kwargs["strict_triple_alignment"] = True
                if args.per_arm_hpo:
                    kwargs["per_arm_hpo"] = True
                result = run_ablation_suite(args.suite, fast=args.fast, workers=args.workers, **kwargs)
        elif command == "conjectures":
            from tinyarch_lab.experiments.conjectures import (
                CONJECTURE_LABS,
                FRONTIER_LABS,
                run_all_conjectures,
                run_conjecture,
            )

            if args.list:
                core_ids = sorted(CONJECTURE_LABS)
                frontier_ids = sorted(FRONTIER_LABS)
                all_ids = sorted({*core_ids, *frontier_ids})
                result = {
                    "core": core_ids,
                    "frontier": frontier_ids,
                    "all": all_ids,
                    "core_count": len(core_ids),
                    "frontier_count": len(frontier_ids),
                    "total_count": len(all_ids),
                }
            else:
                result = (
                    run_all_conjectures(fast=args.fast, workers=args.workers)
                    if args.all
                    else run_conjecture(args.lab, fast=args.fast)
                )
        elif command == "plugins":
            import math

            from tinyarch_lab.core.sanitize import sanitize_for_json as _sanitize
            from tinyarch_lab.models.plugins import discover_plugin_errors, discover_plugins, validate_plugin_contract

            plugins = discover_plugins()
            entry_point_errors = discover_plugin_errors()
            if args.name:
                if args.name not in plugins:
                    raise KeyError(f"Unknown plugin {args.name!r}")
                plugins = {args.name: plugins[args.name]}
            result = {
                "plugins": _sanitize(plugins),
                "plugin_count": len(plugins),
                "entry_point_errors": _sanitize(entry_point_errors),
            }
            if args.audit:
                import torch

                from tinyarch_lab.models.registry import get_preset
                from tinyarch_lab.protocol.compute import audit_model_cost

                threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    audits = []
                    for name in plugins:
                        entry = validate_plugin_contract(name)
                        if args.check_unknown_ops:
                            base_cfg = get_preset(name)
                            plugin_opts = (
                                getattr(base_cfg, "plugin_options", None) or plugins[name].get("options") or {}
                            )
                            plugin_groups = int(plugin_opts.get("groups", 1) or 1)
                            n_layers = (
                                len(base_cfg.layer_mixers)
                                if base_cfg.layer_mixers
                                else max(4, base_cfg.n_layers, getattr(base_cfg, "attnres_blocks", 1), plugin_groups)
                            )
                            layer_mult = int(plugins[name].get("layer_multiple", 1) or 1)
                            if n_layers % layer_mult:
                                n_layers = math.lcm(n_layers, layer_mult)
                            cfg = get_preset(
                                name,
                                vocab_size=32,
                                seq_len=8,
                                d_model=32,
                                n_heads=2,
                                n_kv_heads=2,
                                head_dim=16,
                                d_ff=64,
                                n_layers=n_layers,
                            )
                            unknown = audit_model_cost(cfg)["unknown_ops"]
                            entry["unknown_ops"] = unknown
                            entry["unknown_ops_empty"] = unknown == {}
                            entry["checked_n_layers"] = n_layers
                            if unknown != {}:
                                raise ValueError(f"Plugin {name}: unknown ops {unknown}")
                        audits.append(entry)
                    result["audits"] = audits
                finally:
                    torch.set_num_threads(threads)
        elif command == "dlm-demo":
            from tinyarch_lab.dlm.diffusion import run_dlm_vs_ar_multiepoch

            result = run_dlm_vs_ar_multiepoch(steps=2 if args.fast else 30, epochs=2 if args.fast else 6)
        elif command == "rl-demo":
            import math

            from tinyarch_lab.rl.trainer import run_rlvr_demo

            if not math.isfinite(args.mismatch_noise):
                raise ValueError("mismatch-noise must be finite")
            result = run_rlvr_demo(algorithm=args.algorithm, mismatch_noise=args.mismatch_noise)
        elif command == "gym-demo":
            from tinyarch_lab.experiments.export_data import run_gym_demo

            result = run_gym_demo()
        elif command == "gym-serve":
            from tinyarch_lab.gym import (
                ExecutionSandbox,
                GymController,
                SubprocessTrainExecutor,
                get_execution_profile,
                validate_gpu_resources,
                validate_tpu_resources,
            )

            gpu_res = tpu_res = None
            if args.resources is not None:
                res_doc = json.loads(args.resources.read_text(encoding="utf-8"))
                if res_doc.get("schema") == "tinyarch-lab-gym-gpu-resources-v1":
                    gpu_res = validate_gpu_resources(res_doc)
                elif res_doc.get("schema") == "tinyarch-lab-gym-tpu-resources-v1":
                    tpu_res = validate_tpu_resources(res_doc)
                else:
                    raise ValueError(f"Unsupported resource manifest schema: {res_doc.get('schema')!r}")

            prof = get_execution_profile(args.profile)
            hooks = {}
            if prof.backend in ("local_shards", "gpu_host", "tpu_xla_host"):
                backend_name = (
                    "tpu_xla" if prof.backend == "tpu_xla_host" else ("ddp" if prof.backend == "gpu_host" else "cpu")
                )
                hooks[prof.name] = SubprocessTrainExecutor(
                    data_dir=args.data_dir,
                    trainer_backend=backend_name,
                    tpu_chip_type=(tpu_res or {}).get("tpu_type") if tpu_res else None,
                    xla_cache_dir=(tpu_res or {}).get("xla_cache_dir") if tpu_res else None,
                    tpu_fsdp=int((tpu_res or {}).get("fsdp_parallel", 0)) if tpu_res else 0,
                )
            sandbox = None if args.isolation == "auto" else ExecutionSandbox(args.isolation)
            controller = GymController(
                db_path=args.db,
                sandbox=sandbox,
                allow_unisolated=(args.isolation == "none"),
                auth_token=args.auth_token,
                default_profile=prof.name,
                gpu_resources=gpu_res,
                tpu_resources=tpu_res,
                executor_hooks=hooks,
            )
            try:
                if args.transport == "stdio":
                    controller.serve_stdio()
                    return 0
                srv = controller.start_http_server(
                    host=args.host,
                    port=args.port,
                    auth_token=controller.auth_token,
                    require_auth="all",
                )
                info = {
                    "status": "listening",
                    "endpoint": f"http://{args.host}:{srv.server_address[1]}",
                    "auth_token": controller.auth_token,
                    "profile": prof.name,
                }
                print(json.dumps(info, allow_nan=False), flush=True)
                try:
                    import time as _time

                    while True:
                        _time.sleep(1.0)
                except KeyboardInterrupt:
                    pass
                return 0
            finally:
                controller.close()
        elif command == "gym-trial":
            from tinyarch_lab.gym.run_trial import run_trial

            result = run_trial(
                config_path=args.config,
                dry_run=bool(args.dry_run),
                profile_override=args.profile,
                resources_path=args.resources,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                agent_cmd=args.agent_cmd,
            )
        elif command == "gym-verify-submission":
            from tinyarch_lab.gym.verify_submission import verify_submission_file

            result = verify_submission_file(args.path, secret_key=args.secret_key)
        elif command == "backends":
            from tinyarch_lab.backends.kernels import detect_kernel_capabilities

            result = detect_kernel_capabilities()
        elif command == "core-eval":
            from tinyarch_lab.data.core_eval import evaluate_core22, evaluate_generative_em, evaluate_long_context

            if args.checkpoint:
                from tinyarch_lab.evaluate import checkpoint_model

                model, _ = checkpoint_model(args.checkpoint)
            else:
                from tinyarch_lab.models.registry import build_model, get_preset

                model = build_model(get_preset(args.preset)).eval()
            lc_kwargs = {"seed": args.seed, "mode": args.long_context_mode, "strict_length": bool(args.strict_length)}
            if args.tasks_dir is not None or args.smoke or not args.long_context:
                result = evaluate_core22(model, tasks_dir=args.tasks_dir, smoke=args.smoke, seed=args.seed)
                if args.long_context:
                    result["long_context"] = evaluate_long_context(model, **lc_kwargs)
            else:
                result = evaluate_long_context(model, **lc_kwargs)
            if args.generative_em:
                result["generative_em"] = evaluate_generative_em(
                    model, tasks_dir=args.tasks_dir, smoke=bool(args.smoke or args.tasks_dir is None), seed=args.seed
                )
        elif command == "prepare":
            from tinyarch_lab.data.prepare import prepare_dataset

            result = prepare_dataset(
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
        elif command == "multimodal-demo":
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.multimodal import run_multimodal_demo

            get_preset(args.preset)
            result = run_multimodal_demo(preset=args.preset, fast=args.fast, seed=args.seed)
        elif command == "check-speedups":
            from tinyarch_lab.backends.speedups import verify_speedups_parity
            from tinyarch_lab.models.registry import get_preset

            get_preset(args.preset)
            result = verify_speedups_parity(args.preset, mode=args.mode, steps=args.steps, seed=args.seed)
        elif command == "megatron-export":
            from tinyarch_lab.models.config import LMConfig
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.scaling.megatron_bridge import export_megatron_recipe

            cfg = (
                LMConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
                if args.config
                else get_preset(args.preset)
            )
            result = export_megatron_recipe(
                cfg,
                tp=args.tp,
                pp=args.pp,
                ep=args.ep,
                cp=args.cp,
                global_batch_tokens=args.global_batch_tokens,
                seq_len=args.seq_len,
                bf16=not args.fp32,
            )
        elif command == "throughput":
            from tinyarch_lab.models.registry import get_preset
            from tinyarch_lab.systems.throughput import benchmark_model_throughput

            get_preset(args.preset)
            result = benchmark_model_throughput(
                args.preset,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                measure_steps=args.steps,
                include_backward=not args.no_backward,
            )
        elif command == "universal-fit":
            from tinyarch_lab.scaling.batch_lr import scale_lr_wd_for_batch_and_horizon
            from tinyarch_lab.scaling.universal import (
                fit_universal_scaling_law,
                make_synthetic_scaling_family,
                predict_early_stop_trajectory,
            )

            def _jsonable(value):
                if isinstance(value, dict):
                    return {str(k): _jsonable(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return [_jsonable(v) for v in value]
                if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
                    return _jsonable(value.tolist())
                return value

            raw_payload: dict[str, Any] | None = None
            if args.demo:
                runs = make_synthetic_scaling_family(schedule=args.schedule)
            else:
                raw = json.loads(args.input.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    runs = raw
                elif isinstance(raw, dict) and "runs" in raw:
                    raw_payload = raw
                    runs = raw["runs"]
                else:
                    raise ValueError("Input JSON must be a list of runs or a dict containing 'runs'")
            fit_result = fit_universal_scaling_law(runs, schedule=args.schedule)
            lr_wd_example = scale_lr_wd_for_batch_and_horizon(
                1e-3,
                0.1,
                4096,
                4096,
                base_steps=1000,
                target_steps=4000,
                horizon_rule=args.horizon_rule,
            )
            result = _jsonable(
                {
                    "schema": "tinyarch-lab-universal-fit-v1",
                    "demo": bool(args.demo),
                    "schedule": args.schedule,
                    "horizon_rule": args.horizon_rule,
                    "num_runs": len(runs),
                    "fit": fit_result,
                    "lr_wd_horizon_example": lr_wd_example,
                }
            )
            if isinstance(raw_payload, dict) and ("target_scale" in raw_payload or "early_stop" in raw_payload):
                raw_early = raw_payload.get("early_stop")
                early_cfg: dict[str, Any] = raw_early if isinstance(raw_early, dict) else {}
                target_scale = early_cfg.get("target_scale", raw_payload.get("target_scale"))
                if target_scale is not None:
                    early_kwargs: dict[str, Any] = {}
                    for key in ("observed_steps", "observed_losses", "total_steps"):
                        val = early_cfg.get(key, raw_payload.get(key))
                        if val is not None:
                            early_kwargs[key] = val
                    result["early_stop_prediction"] = _jsonable(
                        predict_early_stop_trajectory(fit_result, target_scale, **early_kwargs)
                    )
        elif command == "export-site":
            from tinyarch_lab.experiments.export_data import export_observatory_data

            workers = args.workers if args.workers is not None else (1 if args.fast else min(12, os.cpu_count() or 1))
            paths = export_observatory_data(args.out_dir, fast=args.fast, workers=workers)
            for path in paths:
                print(str(path))
            return 0
        elif command == "transfer-diag":
            from .helpers import _transfer_diag

            result = _transfer_diag(
                args.input,
                min_spearman=args.min_spearman,
                higher_is_better=args.higher_is_better,
            )
        elif command == "lenses":
            import torch

            from tinyarch_lab.diagnostics.lenses import (
                fit_tuned_lens,
                probe_coda_lens,
                probe_jacobian_lens,
                probe_logit_lens,
                probe_tuned_lens,
            )
            from tinyarch_lab.models.macro.looped import PRC_LOOP_MODES
            from tinyarch_lab.models.registry import get_preset

            if args.fit_steps < 0:
                raise ValueError("--fit-steps must be nonnegative")
            if args.checkpoint is not None:
                from tinyarch_lab.core.sanitize import sanitize_for_json as _sanitize
                from tinyarch_lab.evaluate import checkpoint_model

                model, cfg = checkpoint_model(args.checkpoint)
                source_meta = {"checkpoint": _sanitize(str(args.checkpoint)), "preset": cfg.name}
            else:
                from tinyarch_lab.models.registry import build_model

                torch.manual_seed(args.seed)
                cfg = get_preset(args.preset, seq_len=args.seq_len)
                model = build_model(cfg).eval()
                source_meta = {"preset": args.preset}

            seq_len = min(int(args.seq_len), int(cfg.seq_len))
            vocab_size = int(cfg.vocab_size)
            rng = torch.Generator(device="cpu").manual_seed(args.seed)
            input_ids = torch.randint(0, vocab_size, (1, seq_len), generator=rng, dtype=torch.long)

            lens_report: dict[str, Any] = {
                "schema": "tinyarch-lab-lenses-cli-v1",
                "mode": args.mode,
                "seed": int(args.seed),
                "seq_len": seq_len,
                "top_k": int(args.top_k),
                **source_meta,
            }
            if args.mode in ("logit", "all"):
                lens_report["logit_lens"] = probe_logit_lens(model, input_ids, top_k=args.top_k)
            if args.mode in ("tuned", "all"):
                fit_batches = [
                    torch.randint(0, vocab_size, (2, seq_len), generator=rng, dtype=torch.long) for _ in range(2)
                ]
                fitted_lens, fit_summary = fit_tuned_lens(model, fit_batches, steps=args.fit_steps)
                lens_report["tuned_lens"] = {
                    "fit": fit_summary,
                    "probe": probe_tuned_lens(model, fitted_lens, input_ids, top_k=args.top_k),
                }
            if args.mode in ("coda", "all"):
                coda_layers = int(getattr(model, "coda_layers", cfg.loop_coda_layers))
                has_coda = coda_layers > 0 and (
                    hasattr(model, "_visit") or hasattr(model, "coda_diagonal") or cfg.loop_mode in PRC_LOOP_MODES
                )
                if args.mode == "coda" or has_coda:
                    lens_report["coda_lens"] = probe_coda_lens(model, input_ids, top_k=args.top_k)
                else:
                    lens_report["coda_lens"] = {"skipped": True, "reason": "model lacks a PRC/coda stage"}
            if args.mode in ("jlens", "all"):
                lens_report["jacobian_lens"] = probe_jacobian_lens(
                    model,
                    input_ids,
                    position=args.position,
                    top_k=args.top_k,
                )
            if args.output is not None:
                from tinyarch_lab.runtime.tracking import atomic_json

                atomic_json(args.output, lens_report)
            result = lens_report
        elif command == "monitor":
            from tinyarch_lab.core.sanitize import sanitize_for_json as _sanitize

            if args.run_dir is not None:
                from tinyarch_lab.diagnostics.run import diagnose_run

                report = {
                    "schema": "tinyarch-lab-monitor-cli-v1",
                    "mode": "run_dir",
                    "run_dir": _sanitize(str(args.run_dir)),
                    "diagnostics": diagnose_run(args.run_dir, rank=args.rank),
                }
            else:
                import torch

                from tinyarch_lab.diagnostics.monitors import MONITOR_REGISTRY, MonitorSuite, run_real_depthbench
                from tinyarch_lab.models.registry import get_preset

                if args.checkpoint is not None:
                    from tinyarch_lab.evaluate import checkpoint_model

                    model, cfg = checkpoint_model(args.checkpoint)
                    source_meta = {"checkpoint": _sanitize(str(args.checkpoint)), "preset": cfg.name}
                else:
                    from tinyarch_lab.models.registry import build_model

                    preset_name = args.preset or "loop_prc"
                    torch.manual_seed(args.seed)
                    cfg = get_preset(preset_name, seq_len=args.seq_len)
                    model = build_model(cfg).eval()
                    source_meta = {"preset": preset_name}
                if args.components.strip().lower() == "all":
                    components = tuple(MONITOR_REGISTRY)
                else:
                    components = tuple(part.strip() for part in args.components.split(",") if part.strip())
                seq_len = min(int(args.seq_len), int(cfg.seq_len))
                vocab_size = int(cfg.vocab_size)
                rng = torch.Generator(device="cpu").manual_seed(args.seed)
                input_ids = torch.randint(0, vocab_size, (2, seq_len), generator=rng, dtype=torch.long)
                with MonitorSuite(model, components=components) as suite:
                    with torch.no_grad():
                        model(input_ids, collect_telemetry=True)
                    summary = suite.summarize()
                    alerts = suite.evaluate()
                report = {
                    "schema": "tinyarch-lab-monitor-cli-v1",
                    "mode": "live_model",
                    "components": list(components),
                    "seed": int(args.seed),
                    "seq_len": seq_len,
                    **source_meta,
                    "metrics": summary,
                    "alerts": alerts,
                }
                if args.depthbench:
                    report["depthbench"] = run_real_depthbench(model, input_ids)
            if args.output is not None:
                from tinyarch_lab.runtime.tracking import atomic_json

                atomic_json(args.output, report)
            result = report
        else:
            raise ValueError(f"Unknown command: {command}")

        if (
            command in ("audit", "diff", "doctor", "lenses", "monitor", "plugins")
            and _resolve_output_format(args) == "table"
        ):
            from .render import (
                render_audit,
                render_diff,
                render_doctor,
                render_lenses,
                render_monitor,
                render_plugins,
            )

            if command == "audit":
                print(render_audit(result, preset=args.preset, verbose=bool(getattr(args, "verbose", False))))
            elif command == "diff":
                print(render_diff(result))
            elif command == "doctor":
                print(render_doctor(result))
            elif command == "lenses":
                print(render_lenses(result))
            elif command == "plugins":
                print(render_plugins(result))
            else:
                print(render_monitor(result))
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if (
            command
            in (
                "parity",
                "audit-run",
                "export-run",
                "check-public",
                "doctor",
                "check-speedups",
                "transfer-diag",
                "gym-verify-submission",
            )
            and result.get("passed") is False
        ):
            return 1
        if command == "gym-demo" and not result["smoke_passed"]:
            return 1
        if (
            command == "monitor"
            and args.run_dir is not None
            and result["diagnostics"]["status"] not in ("healthy", "alerts", "insufficient_data")
        ):
            return 1
    except FloatingPointError as exc:
        print(f"FloatingPointError: {exc}", file=sys.stderr)
        return 4
    except OSError as exc:
        print(f"OSError: {exc}", file=sys.stderr)
        return 1
    except NotImplementedError as exc:
        print(f"NotImplementedError: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError) as exc:
        if isinstance(exc, KeyError) and exc.args:
            msg = str(exc.args[0]).strip('"')
        else:
            msg = str(exc)
        if isinstance(exc, KeyError):
            match = re.match(r"Unknown preset '([^']+)'", msg)
            if match and "did you mean" not in msg.lower():
                bad_name = match.group(1)
                from tinyarch_lab.models.registry import list_presets

                candidates = get_close_matches(bad_name, list_presets(), n=3, cutoff=0.5)
                if candidates:
                    msg = f"Unknown preset {bad_name!r}. Did you mean: {', '.join(candidates)}?"
                else:
                    msg = f"Unknown preset {bad_name!r}. Run 'tinyarch-lab list' to list available presets."
        print(f"tinyarch-lab {command}: error: {msg}", file=sys.stderr)
        return 2
    return 0
