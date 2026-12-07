"""Zero-initialized causal depthwise ShortConv on K, V, attention output, and MLP output."""

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["check", "config_overrides", "init"]


def check(config):
    k = config.option("kernel_size")
    if type(k) is not int or k < 1:
        raise ValueError("kernel_size must be a positive integer")


def config_overrides(config):
    return {
        "conv_kernel_size": config.option("kernel_size"),
        "conv_on_attn_kv": True,
        "conv_on_k": True,
        "conv_on_v": True,
        "conv_on_attn_out": True,
        "conv_on_mlp_out": True,
        "use_dynamic_short_conv": False,
    }
