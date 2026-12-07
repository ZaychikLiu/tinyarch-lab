"""Composable token mixers with a uniform output/auxiliary/extras contract."""

from .attention import HySparse2Mixer, MLAMixer, StandardAttentionMixer, YOCOCrossAttentionMixer, flashbias_absorb
from .hybrid import build_mixer
from .linear import LinearAttentionMixer, neumann_triangular_inverse
from .modifiers import DiffAttnV2, DynamicShortConv1d, TiedKVShortConv
from .sparse import SparseAttentionMixer

__all__ = [
    "build_mixer",
    "StandardAttentionMixer",
    "MLAMixer",
    "YOCOCrossAttentionMixer",
    "LinearAttentionMixer",
    "SparseAttentionMixer",
    "HySparse2Mixer",
    "flashbias_absorb",
    "neumann_triangular_inverse",
    "DynamicShortConv1d",
    "TiedKVShortConv",
    "DiffAttnV2",
]
