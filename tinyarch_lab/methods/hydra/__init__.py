"""Hydra: Full AttnRes, Canon A-D, depth N-gram hash memory, and Canon-D/MoE FFN."""

from tinyarch_lab.methods.attnres_canon_abcd import (
    CanonAttention,
    CanonMLP,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    block as block,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    frozen as frozen,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    init as init,
)
from tinyarch_lab.models.macro.moe import MoEFFN


def check(config):
    experts = config.option("experts")
    if type(experts) is not int or experts < 0:
        raise ValueError("experts must be a non-negative integer")


def config_overrides(config):
    experts = config.option("experts")
    updates = {
        "residual": "attnres",
        "canon_abcd": True,
        "hydra_causal_capacity_moe": True,
        "use_ngram_memory": True,
        "ngram_orders": (2, 3),
        "ngram_inject": "source",
        "ngram_heads": 2,
        "ngram_dim": 16,
    }
    if experts >= 1:
        updates.update(
            {
                "ffn": "moe",
                "moe_num_experts": experts,
                "moe_top_k": min(2, experts),
                "moe_num_shared": 1,
            }
        )
    else:
        updates.update({"ffn": "relu2", "moe_num_experts": 0})
    return updates


def mixer(config, layer):
    return CanonAttention(config, layer)


def ffn(config, layer):
    if config.option("experts") >= 1:
        return MoEFFN(config, layer)
    return CanonMLP(config)
