"""Multi-stream attention residuals using the TinyArch Lab macro implementation."""

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.config import LMConfig

__all__ = ["check", "config_overrides", "init"]


def config_overrides(config):
    result = {"residual": "msar"}
    if "msar_block_size_layers" in LMConfig.__dataclass_fields__:
        result["msar_block_size_layers"] = config.option("block_size_layers")
    return result


def check(config):
    if type(config.option("block_size_layers")) is not int or config.option("block_size_layers") < 1:
        raise ValueError("block_size_layers must be a positive integer")
