"""Deterministic synthetic benchmarks and website data export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ablations import ABLATION_SUITES, run_ablation_suite, run_all_ablation_suites
    from .conjectures import ALL_LABS, CONJECTURE_LABS, run_all_conjectures, run_conjecture
    from .export_data import export_observatory_data, run_gym_demo, run_vertical_tracks
    from .frontier_labs import (
        run_agent_latency_and_olmicro_labs,
        run_architecture_optimization_prior_lab,
        run_depthbench_and_monitors_lab,
        run_formal_automata_and_grokking_labs,
        run_generative_curation_and_elr_geometry_labs,
        run_jlens_causal_depth_lab,
        run_loss_curve_bench_lab,
        run_pisa_consensus_lab,
        run_pretraining_representation_lottery_lab,
        run_real_model_lenses_lab,
        run_retrieval_vs_recall_lab,
        run_rude_discordance_lab,
        run_unembedding_lar_lab,
    )
    from .runner import (
        make_multitask_dataset,
        run_full_benchmark,
        run_isoflop_shootout,
        run_optimizer_shootout,
        run_parity_matrix,
        run_scaling_ladder_demo,
        run_systems_sweeps,
    )

_RUNNER_EXPORTS = frozenset(
    {
        "make_multitask_dataset",
        "run_isoflop_shootout",
        "run_optimizer_shootout",
        "run_parity_matrix",
        "run_scaling_ladder_demo",
        "run_systems_sweeps",
        "run_full_benchmark",
    }
)

_FRONTIER_LABS = (
    "run_pretraining_representation_lottery_lab",
    "run_unembedding_lar_lab",
    "run_rude_discordance_lab",
    "run_retrieval_vs_recall_lab",
    "run_jlens_causal_depth_lab",
    "run_formal_automata_and_grokking_labs",
    "run_loss_curve_bench_lab",
    "run_pisa_consensus_lab",
    "run_architecture_optimization_prior_lab",
    "run_agent_latency_and_olmicro_labs",
    "run_generative_curation_and_elr_geometry_labs",
    "run_real_model_lenses_lab",
    "run_depthbench_and_monitors_lab",
)

__all__ = [
    "make_multitask_dataset",
    "run_isoflop_shootout",
    "run_optimizer_shootout",
    "run_parity_matrix",
    "run_scaling_ladder_demo",
    "run_systems_sweeps",
    "run_full_benchmark",
    "CONJECTURE_LABS",
    "ALL_LABS",
    "run_conjecture",
    "run_all_conjectures",
    "ABLATION_SUITES",
    "run_ablation_suite",
    "run_all_ablation_suites",
    "export_observatory_data",
    "run_vertical_tracks",
    "run_gym_demo",
    "run_pretraining_representation_lottery_lab",
    "run_unembedding_lar_lab",
    "run_rude_discordance_lab",
    "run_retrieval_vs_recall_lab",
    "run_jlens_causal_depth_lab",
    "run_formal_automata_and_grokking_labs",
    "run_loss_curve_bench_lab",
    "run_pisa_consensus_lab",
    "run_architecture_optimization_prior_lab",
    "run_agent_latency_and_olmicro_labs",
    "run_generative_curation_and_elr_geometry_labs",
    "run_real_model_lenses_lab",
    "run_depthbench_and_monitors_lab",
]


def __getattr__(name: str) -> Any:
    # Keep benchmark imports usable while optional experiment modules are loaded lazily.
    if name in _RUNNER_EXPORTS:
        from . import runner

        return getattr(runner, name)
    if name in {"CONJECTURE_LABS", "ALL_LABS", "run_conjecture", "run_all_conjectures"}:
        from . import conjectures

        return getattr(conjectures, name)
    if name in {"ABLATION_SUITES", "run_ablation_suite", "run_all_ablation_suites"}:
        from . import ablations

        return getattr(ablations, name)
    if name in {"export_observatory_data", "run_vertical_tracks", "run_gym_demo"}:
        from . import export_data

        return getattr(export_data, name)
    if name in _FRONTIER_LABS:
        from . import frontier_labs

        return getattr(frontier_labs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
