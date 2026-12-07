"""Offline run diagnostics and mechanistic interpretability lenses."""

from .history import iter_run_steps, to_health_history
from .hooks import DiagnosticsHookSession
from .lenses import (
    TunedLens,
    capture_layer_states,
    fit_tuned_lens,
    probe_coda_lens,
    probe_jacobian_lens,
    probe_logit_lens,
    probe_tuned_lens,
    project_hidden_to_logits,
)
from .monitors import (
    MONITOR_REGISTRY,
    DepthResidualMonitor,
    LinearAndAttentionMonitor,
    LoopMonitor,
    MoEMonitor,
    MonitorSuite,
    PerLoopTranscoderProbe,
    PrecisionAndRLVRMonitor,
    SpecialistMonitor,
    compute_halting_calibration,
    compute_latent_overthinking_metrics,
    compute_layer_cka_matrix,
    probe_loop_kv_tim,
    run_real_depthbench,
)
from .rules import evaluate_health
from .run import diagnose_run

__all__ = [
    "DepthResidualMonitor",
    "DiagnosticsHookSession",
    "LinearAndAttentionMonitor",
    "LoopMonitor",
    "MONITOR_REGISTRY",
    "MoEMonitor",
    "MonitorSuite",
    "PerLoopTranscoderProbe",
    "PrecisionAndRLVRMonitor",
    "SpecialistMonitor",
    "TunedLens",
    "capture_layer_states",
    "compute_halting_calibration",
    "compute_latent_overthinking_metrics",
    "compute_layer_cka_matrix",
    "diagnose_run",
    "evaluate_health",
    "fit_tuned_lens",
    "iter_run_steps",
    "probe_coda_lens",
    "probe_jacobian_lens",
    "probe_logit_lens",
    "probe_loop_kv_tim",
    "probe_tuned_lens",
    "project_hidden_to_logits",
    "run_real_depthbench",
    "to_health_history",
]
