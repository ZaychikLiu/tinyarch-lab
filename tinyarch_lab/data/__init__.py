"""Local tokenization and streaming utilities with optional format dependencies."""

from .core_eval import CORE_22_TASKS, center_core_score, evaluate_core22, evaluate_long_context
from .diagnostics import MDS6_AXES, run_mds6_diagnostics
from .eval import (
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
from .frontier_data import (
    BytePiece090_BoundaryCalibrator,
    ConvexTok_SharedBudget,
    CorpusDedupCollisionAudit,
    FastMix_Hypergradient,
    GCLLM_CascadeAudit,
    audit_benchmark_leakage,
    audit_multilingual_fertility,
    calibrate_blackbox_contamination,
    check_tokenizer_parity,
    exact_mcnemar_matched_items,
    fit_mixeval_bradley_terry,
)
from .pipeline import ShardDataset, SplitManager, pack_sequences_varlen
from .tokenizer import ByteTokenizer, audit_tokenizer, load_tokenizer

__all__ = [
    "ByteTokenizer",
    "BytePiece090_BoundaryCalibrator",
    "CORE_22_TASKS",
    "ConvexTok_SharedBudget",
    "CorpusDedupCollisionAudit",
    "FastMix_Hypergradient",
    "GCLLM_CascadeAudit",
    "MDS6_AXES",
    "ShardDataset",
    "SplitManager",
    "audit_benchmark_leakage",
    "audit_multilingual_fertility",
    "audit_tokenizer",
    "calibrate_blackbox_contamination",
    "center_core_score",
    "check_tokenizer_parity",
    "compare_against_noise_floor",
    "compute_pass_at_k_and_pass_pow_k",
    "evaluate_bpb_and_cdf",
    "evaluate_core22",
    "evaluate_long_context",
    "evaluate_long_ppl_slope",
    "evaluate_phonebook",
    "evaluate_ruler_micro",
    "evaluate_state_tracking_nc1",
    "exact_mcnemar_matched_items",
    "fit_mixeval_bradley_terry",
    "load_tokenizer",
    "min_k_percent_pp",
    "pack_sequences_varlen",
    "paired_clustered_bootstrap",
    "run_mds6_diagnostics",
]
