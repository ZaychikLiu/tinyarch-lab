"""Multi-head latent attention without positional embeddings and with QK RMSNorm."""

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["config_overrides", "init"]

config_overrides = {
    "mixer": "mla",
    "pe": "nope",
    "qk_norm": True,
    "mla_qk_norm": True,
    "mla_absorb_decode": False,
    "rope_head_dim": 0,
}
