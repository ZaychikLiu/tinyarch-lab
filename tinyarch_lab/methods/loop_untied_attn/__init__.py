"""Untied-Core-Attention / Counterfactual PRC Loop plugin."""

from __future__ import annotations

import functools
from typing import Any

from torch import nn

from tinyarch_lab.methods import freeze_unused_shell as init
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM, _build_norm
from tinyarch_lab.models.macro.looped import PRC_LOOP_MODES
from tinyarch_lab.models.mixers.hybrid import build_mixer

__all__ = ["LoopUntiedAttnLM", "check", "config_overrides", "init", "model"]


def config_overrides(config: Any) -> dict[str, Any]:
    return dict(
        loop_mode="prc",
        loop_repeats=config.option("repeats"),
        loop_prelude_layers=config.option("prelude_layers"),
        loop_coda_layers=config.option("coda_layers"),
    )


def check(config: LMConfig) -> None:
    repeats = config.option("repeats")
    pre = config.option("prelude_layers")
    coda = config.option("coda_layers")
    for label, val in (("repeats", repeats), ("prelude_layers", pre), ("coda_layers", coda)):
        if type(val) is not int or val < 0:
            raise ValueError(f"loop_untied_attn {label} must be a non-negative integer")
    if repeats < 1:
        raise ValueError("loop_untied_attn repeats must be >= 1")
    if config.loop_mode not in PRC_LOOP_MODES:
        raise ValueError(f"loop_untied_attn requires a PRC loop_mode, got {config.loop_mode!r}")
    if config.loop_prelude_layers + config.loop_coda_layers >= config.n_layers:
        raise ValueError("loop_untied_attn requires n_layers > prelude_layers + coda_layers")


class LoopUntiedAttnLM(ModularLM):
    """Share core experts, with configurable pass untying for attn/ffn_down/norm1/norm2."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__(config)
        repeats = int(config.loop_repeats)
        core_start = int(config.loop_prelude_layers)
        core_end = int(config.n_layers) - int(config.loop_coda_layers)
        mixers = config.resolved_layer_mixers()
        pes = config.resolved_layer_pes()
        untie_target = str(getattr(config, "loop_untie_target", "attn") or "attn")
        if untie_target not in {"attn", "ffn_down", "none"}:
            raise ValueError(f"Unknown loop_untie_target: {untie_target!r}")
        untie_norm1 = bool(getattr(config, "loop_untie_norm1", True))
        untie_norm2 = bool(getattr(config, "loop_untie_norm2", False))

        for layer_idx in range(core_start, core_end):
            block = self.blocks[layer_idx]
            if repeats <= 1:
                continue
            pass_mixers = nn.ModuleList([block.mixer]) if untie_target == "attn" else None
            pass_downs = None
            if untie_target == "ffn_down":
                w = getattr(block.ffn, "w_down", None)
                if not isinstance(w, nn.Linear):
                    raise ValueError(
                        f"loop_untie_target='ffn_down' requires nn.Linear block.ffn.w_down at layer {layer_idx}"
                    )
                pass_downs = nn.ModuleList([w])
                for _ in range(1, repeats):
                    dup = nn.Linear(w.in_features, w.out_features, bias=w.bias is not None)
                    nn.init.normal_(dup.weight, mean=0.0, std=float(config.init_std))
                    if dup.bias is not None:
                        nn.init.zeros_(dup.bias)
                    dup.weight._tinyarch_role = getattr(w.weight, "_tinyarch_role", "matrix_muon")
                    pass_downs.append(dup)
                block.untied_pass_w_downs = pass_downs

            if pass_mixers is not None:
                for _ in range(1, repeats):
                    pass_mixers.append(build_mixer(config, layer_idx, mixers[layer_idx], pes[layer_idx]))
                block.untied_pass_mixers = pass_mixers

            pass_norm1s = nn.ModuleList([block.norm1]) if untie_norm1 else None
            if pass_norm1s is not None:
                for _ in range(1, repeats):
                    pass_norm1s.append(_build_norm(config, config.d_model))
                block.untied_pass_norm1s = pass_norm1s

            pass_norm2s = nn.ModuleList([block.norm2]) if untie_norm2 else None
            if pass_norm2s is not None:
                for _ in range(1, repeats):
                    pass_norm2s.append(_build_norm(config, config.d_model))
                block.untied_pass_norm2s = pass_norm2s

            orig_fwd = block.forward

            @functools.wraps(orig_fwd)
            def _untied_block_fwd(
                *args,
                _blk=block,
                _orig=orig_fwd,
                _rep=repeats,
                _pm=pass_mixers,
                _pd=pass_downs,
                _pn1=pass_norm1s,
                _pn2=pass_norm2s,
                **kwargs,
            ):
                step_idx = min(max(int(kwargs.get("step", 0) or 0), 0), _rep - 1)
                orig_mixer, orig_norm1, orig_norm2 = _blk.mixer, _blk.norm1, _blk.norm2
                orig_down = getattr(_blk.ffn, "w_down", None)
                if _pm is not None:
                    _blk.mixer = _pm[step_idx]
                if _pd is not None:
                    _blk.ffn.w_down = _pd[step_idx]
                if _pn1 is not None:
                    _blk.norm1 = _pn1[step_idx]
                if _pn2 is not None:
                    _blk.norm2 = _pn2[step_idx]
                try:
                    return _orig(*args, **kwargs)
                finally:
                    _blk.mixer = orig_mixer
                    if _pd is not None:
                        _blk.ffn.w_down = orig_down
                    _blk.norm1 = orig_norm1
                    _blk.norm2 = orig_norm2

            block.forward = _untied_block_fwd


model = LoopUntiedAttnLM
