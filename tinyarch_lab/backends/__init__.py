"""Optional execution adapters; runtime packages are loaded only on demand."""

from .dispatch import BACKEND_TABLE, BackendCapabilities, probe_backend, resolve_backend
from .gpu_distributed import FSDP2Plan, apply_fsdp2, build_fsdp2_plan, validate_fsdp2_plan
from .speedups import SPEEDUP_MODES, AsyncBatchPrefetcher, apply_speedups, parse_speedup_mode, verify_speedups_parity
from .tpu_xla import TPUPlan, build_tpu_plan, initialize_tpu, validate_tpu_plan

__all__ = [
    "BACKEND_TABLE",
    "BackendCapabilities",
    "probe_backend",
    "resolve_backend",
    "FSDP2Plan",
    "apply_fsdp2",
    "build_fsdp2_plan",
    "validate_fsdp2_plan",
    "AsyncBatchPrefetcher",
    "SPEEDUP_MODES",
    "apply_speedups",
    "parse_speedup_mode",
    "verify_speedups_parity",
    "TPUPlan",
    "build_tpu_plan",
    "initialize_tpu",
    "validate_tpu_plan",
]

from .dispatch import select_verified_backend

__all__ += ["select_verified_backend"]
