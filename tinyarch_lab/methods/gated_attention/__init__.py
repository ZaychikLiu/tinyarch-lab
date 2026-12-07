"""Bias-free sigmoid gating of attention heads before their output projection."""

from torch import nn

from tinyarch_lab.models.mixers.attention import StandardAttentionMixer


def config_overrides(config):
    return {"output_gate": config.option("granularity")}


def check(config):
    if config.option("granularity") not in ("elementwise", "headwise"):
        raise ValueError("granularity must be elementwise or headwise")


def mixer(config, layer):
    result = StandardAttentionMixer(config, layer, "gqa", config.pe)
    channels = config.n_heads * (config.head_dim if config.output_gate == "elementwise" else 1)
    result.output_gate.proj = nn.Linear(config.d_model, channels, bias=False)
    result.output_gate.proj.weight._tinyarch_role = "gate_1d"
    return result


def init(model):
    from tinyarch_lab.methods import freeze_unused_shell

    freeze_unused_shell(model)
    for block in model.blocks:
        for parameter in block.mixer.output_gate.parameters():
            parameter._tinyarch_role = "gate_1d"
