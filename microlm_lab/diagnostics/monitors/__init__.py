"""Pluggable specialist diagnostic monitors and MonitorSuite orchestrator."""

from __future__ import annotations

from .base import SpecialistMonitor
from .depth_residual import DepthResidualMonitor, run_real_depthbench
from .loop import (
    LoopMonitor,
    PerLoopTranscoderProbe,
    compute_halting_calibration,
    compute_latent_overthinking_metrics,
    compute_layer_cka_matrix,
    probe_loop_kv_tim,
)
from .mixers import LinearAndAttentionMonitor
from .moe import MoEMonitor
from .precision_rlvr import PrecisionAndRLVRMonitor
from .suite import MONITOR_REGISTRY, MonitorSuite, find_batched_experts

__all__ = [
    "DepthResidualMonitor",
    "LinearAndAttentionMonitor",
    "LoopMonitor",
    "MONITOR_REGISTRY",
    "MoEMonitor",
    "MonitorSuite",
    "PerLoopTranscoderProbe",
    "PrecisionAndRLVRMonitor",
    "SpecialistMonitor",
    "compute_halting_calibration",
    "compute_latent_overthinking_metrics",
    "compute_layer_cka_matrix",
    "find_batched_experts",
    "probe_loop_kv_tim",
    "run_real_depthbench",
]
