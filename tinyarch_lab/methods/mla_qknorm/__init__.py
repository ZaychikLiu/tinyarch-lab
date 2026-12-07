"""Multi-head latent attention with decoupled RoPE and QK RMSNorm."""

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["config_overrides", "init"]

config_overrides = {
    "mixer": "mla",
    "pe": "rope",
    "qk_norm": True,
    "mla_qk_norm": True,
    "mla_absorb_decode": False,
    "rope_head_dim": 16,
}
