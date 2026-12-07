"""CPU-only analytical hardware, cache, roofline, and serving tools."""

from .hardware import HARDWARE_CATALOG, HardwareSpec
from .kv_cache import ArchMemoryProfile, compute_cache_bytes, sweep_kv_wall
from .parallelism import plan_3d_parallelism
from .roofline import analyze_roofline, linear_vs_full_crossover
from .serving import simulate_pd_disaggregation, simulate_speculative_decoding
from .throughput import benchmark_model_throughput

__all__ = [
    "HardwareSpec",
    "HARDWARE_CATALOG",
    "ArchMemoryProfile",
    "compute_cache_bytes",
    "sweep_kv_wall",
    "analyze_roofline",
    "linear_vs_full_crossover",
    "simulate_speculative_decoding",
    "simulate_pd_disaggregation",
    "plan_3d_parallelism",
    "benchmark_model_throughput",
]

from .frontier_serving import (
    AgentElasticPD_Simulator,
    CrossModelKVTransfer,
    DifferentialKernelOracle,
    EP_FSDP_ContentionModel,
    FlashStates_Allocator,
    ForgeV2_Scheduler,
    Jenga_HeteroAllocator,
    LASP2_HybridCP_Compose,
    Marconi_PrefixCache,
    MFlashKV_OffloadSim,
    MiniCPM5_ExpertPrefetchCache,
    PDMux_And_ShiftParallelism,
    TurboQuantPhysicalKV,
    VarlenMoE_LoadBalancer,
)

__all__ += [
    "AgentElasticPD_Simulator",
    "CrossModelKVTransfer",
    "DifferentialKernelOracle",
    "EP_FSDP_ContentionModel",
    "FlashStates_Allocator",
    "ForgeV2_Scheduler",
    "Jenga_HeteroAllocator",
    "LASP2_HybridCP_Compose",
    "MFlashKV_OffloadSim",
    "Marconi_PrefixCache",
    "MiniCPM5_ExpertPrefetchCache",
    "PDMux_And_ShiftParallelism",
    "TurboQuantPhysicalKV",
    "VarlenMoE_LoadBalancer",
]
