"""Gated AttnRes-Canon: Full AttnRes multi-head depth reads, Canon A-D, and zero-init head gates."""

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
    depth_heads = config.option("depth_heads")
    if type(depth_heads) is not int or depth_heads < 1 or config.d_model % depth_heads:
        raise ValueError("depth_heads must be a positive integer dividing d_model")
    if config.option("granularity") not in {"sublayer", "block"}:
        raise ValueError("granularity must be 'sublayer' or 'block'")
    if not isinstance(config.option("zero_init_gate"), bool):
        raise ValueError("zero_init_gate must be a boolean")


def config_overrides(config):
    return {
        "residual": "attnres",
        "canon_abcd": True,
        "ffn": "relu2",
        "output_gate": "headwise",
        "attn_head_gate_zero_init": bool(config.option("zero_init_gate")),
        "attnres_depth_heads": int(config.option("depth_heads")),
        "attnres_granularity": str(config.option("granularity")),
    }
