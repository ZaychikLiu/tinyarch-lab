"""Unified optimizer registry covering both core and frontier optimizers."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from torch.optim import Optimizer

OptimizerTier = Literal["core", "frontier"]


@dataclass(frozen=True)
class OptimizerSpec:
    """Metadata and lazy class resolver for a registered TinyArch Lab optimizer."""

    name: str
    tier: OptimizerTier
    module: str
    class_name: str
    zero_weight_decay: bool = False
    supports_dtensor: bool = True
    supports_annealed_mup: bool = False
    requires_activation_hooks: bool = False

    def resolve(self) -> type[Optimizer]:
        """Lazily import and return the underlying optimizer class."""
        mod = importlib.import_module(self.module)
        return cast("type[Optimizer]", getattr(mod, self.class_name))


_CORE = "tinyarch_lab.optim.optimizers"
_FRONTIER = "tinyarch_lab.optim.frontier_optimizers"

_SPECS: tuple[OptimizerSpec, ...] = (
    # Core optimizers (41 entries — preserved in SUPPORTED_OPTIMIZERS).
    OptimizerSpec("adamw", "core", "torch.optim", "AdamW"),
    OptimizerSpec("muon_hybrid", "core", _CORE, "Muon", supports_annealed_mup=True),
    OptimizerSpec("normuon_hybrid", "core", _CORE, "Muon", supports_annealed_mup=True),
    OptimizerSpec("anvil_hybrid", "core", _CORE, "Anvil"),
    OptimizerSpec("streaming_muon", "core", _CORE, "StreamingMuon"),
    OptimizerSpec("cautious_adamw", "core", _CORE, "CautiousAdamW"),
    OptimizerSpec("hyperball_hybrid", "core", _CORE, "HyperballOptimizer", zero_weight_decay=True),
    OptimizerSpec("soap_hybrid", "core", _CORE, "SOAP"),
    OptimizerSpec("dion_hybrid", "core", _CORE, "Dion"),
    OptimizerSpec("mars_hybrid", "core", _CORE, "MARS"),
    OptimizerSpec("sso_hybrid", "core", _CORE, "SSO", zero_weight_decay=True),
    OptimizerSpec("galore_hybrid", "core", _CORE, "GaLoreOptimizer"),
    OptimizerSpec("lion", "core", _CORE, "Lion"),
    OptimizerSpec("schedule_free", "core", _CORE, "ScheduleFreeAdamW"),
    OptimizerSpec("contra_soft_muon", "core", _CORE, "ScheduledMuon"),
    OptimizerSpec("transport_muon", "core", _CORE, "TransportMuon"),
    OptimizerSpec("muonr_hybrid", "core", _CORE, "MuonR", zero_weight_decay=True),
    OptimizerSpec("polar_adamw", "core", _CORE, "PolarAdamW"),
    OptimizerSpec("scion_hybrid", "core", _CORE, "Scion", zero_weight_decay=True),
    OptimizerSpec("echelon_hybrid", "core", _CORE, "Echelon"),
    OptimizerSpec("adam_atan2", "core", _CORE, "AdamAtan2"),
    OptimizerSpec("muon_clip", "core", _CORE, "MuonClip", supports_annealed_mup=True),
    OptimizerSpec("cautious_muon", "core", _CORE, "CautiousMuon", supports_annealed_mup=True),
    OptimizerSpec("ademamix", "core", _CORE, "AdEMAMix"),
    OptimizerSpec("psgd_kron", "core", _CORE, "PSGDKron"),
    OptimizerSpec("shampoo_hybrid", "core", _CORE, "Shampoo"),
    OptimizerSpec("polar_express_hybrid", "core", _CORE, "Muon", supports_annealed_mup=True),
    OptimizerSpec("newton_muon", "core", _CORE, "NewtonMuon"),
    OptimizerSpec("muonh", "core", _CORE, "MuonH"),
    OptimizerSpec("pion", "core", _CORE, "Pion", zero_weight_decay=True),
    OptimizerSpec("muonc", "core", _CORE, "MuonC", supports_annealed_mup=True),
    OptimizerSpec("muonc_hybrid", "core", _CORE, "MuonC", supports_annealed_mup=True),
    OptimizerSpec("stiefel_muon", "core", _CORE, "StiefelMuon", zero_weight_decay=True, supports_dtensor=False),
    OptimizerSpec("muont", "core", _CORE, "Toner", requires_activation_hooks=True),
    OptimizerSpec("adamt", "core", _CORE, "Toner", requires_activation_hooks=True),
    OptimizerSpec("muon_soda", "core", _CORE, "MuonSODA", zero_weight_decay=True),
    OptimizerSpec("kl_psgd", "core", _CORE, "KLPSGD", supports_dtensor=False),
    OptimizerSpec("feature_newton_muon", "core", _CORE, "FeatureNewtonMuon", supports_dtensor=False),
    OptimizerSpec("conic_lifting", "core", _CORE, "ConicLiftingOptimizer", zero_weight_decay=True),
    OptimizerSpec("spectral_sphere_muon", "core", _CORE, "SpectralSphereMuon", zero_weight_decay=True),
    OptimizerSpec(
        "row_spectral_muon", "core", _CORE, "RowSpectralMuon", supports_dtensor=False, supports_annealed_mup=True
    ),
    # Frontier optimizers (21 entries — preserved in FRONTIER_OPTIMIZERS).
    OptimizerSpec("dion3", "frontier", _FRONTIER, "Dion3"),
    OptimizerSpec("auon", "frontier", _FRONTIER, "AuON"),
    OptimizerSpec("magma", "frontier", _FRONTIER, "Magma"),
    OptimizerSpec("kl_shampoo", "frontier", _FRONTIER, "KLShampoo"),
    OptimizerSpec("kl_soap", "frontier", _FRONTIER, "KLSOAP"),
    OptimizerSpec("okls", "frontier", _FRONTIER, "OKLS"),
    OptimizerSpec("independent_wd", "frontier", _FRONTIER, "IndependentWD", zero_weight_decay=True),
    OptimizerSpec("amuse", "frontier", _FRONTIER, "AMUSE"),
    OptimizerSpec("low_bit_muon_momentum", "frontier", _FRONTIER, "LowBitMuonMomentum"),
    OptimizerSpec("muloco", "frontier", _FRONTIER, "MuLoCo"),
    OptimizerSpec("aurora", "frontier", _FRONTIER, "Aurora"),
    OptimizerSpec("unormuon", "frontier", _FRONTIER, "UNorMuon"),
    OptimizerSpec("aro", "frontier", _FRONTIER, "ARO"),
    OptimizerSpec("bam", "frontier", _FRONTIER, "BAM"),
    OptimizerSpec("conda", "frontier", _FRONTIER, "Conda"),
    OptimizerSpec("adamuon", "frontier", _FRONTIER, "AdaMuon"),
    OptimizerSpec("pisa", "frontier", _FRONTIER, "PISA"),
    OptimizerSpec("nexus_sgd", "frontier", _FRONTIER, "NexusSGD"),
    OptimizerSpec("dimuon", "frontier", _FRONTIER, "Dimuon"),
    OptimizerSpec(
        "feature_newton_muon_cov", "frontier", _FRONTIER, "FeatureNewtonMuonCov", requires_activation_hooks=True
    ),
    OptimizerSpec("spectral_switch_muonr", "frontier", _FRONTIER, "SpectralSwitchMuonR", zero_weight_decay=True),
)

ALL_OPTIMIZERS: Mapping[str, OptimizerSpec] = MappingProxyType({spec.name: spec for spec in _SPECS})
CORE_OPTIMIZERS: tuple[str, ...] = tuple(name for name, spec in ALL_OPTIMIZERS.items() if spec.tier == "core")
FRONTIER_OPTIMIZER_NAMES: tuple[str, ...] = tuple(
    name for name, spec in ALL_OPTIMIZERS.items() if spec.tier == "frontier"
)


def get_optimizer_spec(name: str) -> OptimizerSpec:
    """Look up an optimizer specification by exact name or normalized frontier alias."""
    if name in ALL_OPTIMIZERS:
        return ALL_OPTIMIZERS[name]
    normalized = name.lower().replace("-", "_")
    if normalized in ALL_OPTIMIZERS and ALL_OPTIMIZERS[normalized].tier == "frontier":
        return ALL_OPTIMIZERS[normalized]
    raise ValueError(f"Unknown optimizer {name!r}; expected one of {tuple(ALL_OPTIMIZERS)}")


def list_optimizers(tier: OptimizerTier | None = None) -> tuple[str, ...]:
    """Return registered optimizer names, optionally filtered by tier."""
    if tier is None:
        return tuple(ALL_OPTIMIZERS)
    if tier == "core":
        return CORE_OPTIMIZERS
    if tier == "frontier":
        return FRONTIER_OPTIMIZER_NAMES
    raise ValueError(f"Unknown optimizer tier {tier!r}; expected 'core', 'frontier', or None")


__all__ = [
    "ALL_OPTIMIZERS",
    "CORE_OPTIMIZERS",
    "FRONTIER_OPTIMIZER_NAMES",
    "OptimizerSpec",
    "OptimizerTier",
    "get_optimizer_spec",
    "list_optimizers",
]
