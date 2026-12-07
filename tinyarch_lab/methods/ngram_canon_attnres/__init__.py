"""Signed bigram hash memory into b0 with Full AttnRes and full Canon sites."""

import math

from tinyarch_lab.methods.attnres_canon_abcd import (
    block as block,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    ffn as ffn,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    frozen as frozen,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    init as init,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    mixer as mixer,
)


def check(config):
    gain = config.option("gain")
    cap = config.option("logit_softcap")
    if not isinstance(gain, (int, float)) or isinstance(gain, bool) or not math.isfinite(gain) or gain <= 0:
        raise ValueError("gain must be positive and finite")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap < 0:
        raise ValueError("logit_softcap must be non-negative and finite")


def config_overrides(config):
    return {
        "residual": "attnres",
        "canon_abcd": True,
        "ffn": "relu2",
        "use_ngram_memory": True,
        "ngram_orders": (2,),
        "ngram_sign": True,
        "ngram_gain": float(config.option("gain")),
        "ngram_inject": "embed",
        "ngram_heads": 2,
        "ngram_dim": 16,
        "canon_write": True,
        "canon_embed": True,
        "canon_readout": True,
        "canon_ve": True,
        "use_value_embed": True,
        "logit_softcap": float(config.option("logit_softcap")),
    }
