"""Identity Hyper-Connections (Hy4) over parallel residual streams."""

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["check", "config_overrides", "init"]


def check(config):
    streams = config.option("streams")
    if type(streams) is not int or streams < 2:
        raise ValueError("streams must be an integer >= 2")


def config_overrides(config):
    return {"residual": "ihc", "hc_streams": config.option("streams")}
