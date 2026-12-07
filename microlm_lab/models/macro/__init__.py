"""Composable macro-architecture primitives."""

from .looped import LoopController
from .memory import (
    CartridgePrefix,
    EngramMemory,
    MemoryAttentionValueAug,
    OverEmbeddingMemory,
    PLEStemMemory,
    ProductKeyMemory,
    XGramMemory,
)
from .moe import DenseFFN, LatentMoE, MoEFFN, build_ffn
from .residual import AttnResAggregator, HyperConnectionRouter, sinkhorn_knopp

__all__ = [
    "AttnResAggregator",
    "HyperConnectionRouter",
    "sinkhorn_knopp",
    "DenseFFN",
    "MoEFFN",
    "LatentMoE",
    "build_ffn",
    "LoopController",
    "EngramMemory",
    "MemoryAttentionValueAug",
    "XGramMemory",
    "ProductKeyMemory",
    "PLEStemMemory",
    "CartridgePrefix",
    "OverEmbeddingMemory",
]
