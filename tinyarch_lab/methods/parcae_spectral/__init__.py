"""Parcae's prelude, spectrally constrained middle recurrence, and coda."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM, _is_fake
from tinyarch_lab.models.norms import RMSNorm


def config_overrides(config):
    return {
        "loop_mode": "fixed_recursive",
        "loop_repeats": config.option("repeats"),
        "loop_prelude_layers": config.option("prelude_layers"),
        "loop_coda_layers": config.option("coda_layers"),
        "loop_input_injection": False,
        "residual": "prenorm",
    }


def check(config):
    if config.loop_mode != "fixed_recursive" or config.residual != "prenorm":
        raise ValueError("Parcae requires a repeated pre-norm core")
    if (
        config.loop_iter_adaln
        or config.loop_final_mixture_branches != 1
        or config.loopres_window
        or config.alf_feedback
    ):
        raise ValueError("Parcae uses its own recurrent state injection")
    if type(config.loop_repeats) is not int or config.loop_repeats < 1:
        raise ValueError("loop_repeats must be a positive integer")
    if min(config.loop_prelude_layers, config.loop_coda_layers) < 0:
        raise ValueError("Prelude and coda layer counts must be nonnegative")
    if type(config.option("sample_depth")) is not bool:
        raise ValueError("sample_depth must be a boolean")
    init_std = config.option("state_init_std")
    if not math.isfinite(init_std) or init_std < 0:
        raise ValueError("state_init_std must be finite and nonnegative")


class ParcaeLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        dim = config.d_model
        self.prelude_norm = RMSNorm(dim, config.norm_eps)
        self.spectral_diag = nn.Parameter(torch.zeros(dim))
        self.injection_delta = nn.Parameter(torch.zeros(dim))
        self.input_diagonal = nn.Parameter(torch.ones(dim))
        self.coda_diagonal = nn.Parameter(torch.ones(dim))
        self.sample_depth = config.option("sample_depth")
        self.state_init_std = config.option("state_init_std")
        self.prelude_layers = config.loop_prelude_layers
        self.coda_layers = config.loop_coda_layers
        if self.prelude_layers == self.coda_layers == 0:
            self.prelude_layers = self.coda_layers = config.n_layers // 3

    def spectral_decay(self, delta=None):
        """Discretized negative diagonal, one eigenvalue per hidden channel."""
        if delta is None:
            delta = F.softplus(self.injection_delta.float())
        return (-delta * self.spectral_diag.float().exp()).exp()

    def _stack(
        self,
        embedded,
        ids,
        v_aug,
        exec_mode,
        collect,
        single_pass=False,
        layer_indices=None,
        initial_bridges=None,
        apply_backout=True,
        extra_sources=None,
        terminal_kv_cache=None,
        active_mask=None,
    ):
        if extra_sources is not None or terminal_kv_cache is not None:
            raise ValueError("Parcae expects full token sequences")
        x = embedded
        aux = x.new_zeros((), dtype=torch.float32)
        start, stop = self.prelude_layers, len(self.blocks) - self.coda_layers
        for block in self.blocks[:start]:
            x, loss, _ = block(x, token_ids=ids, v_aug=v_aug, exec_mode=exec_mode)
            aux = aux + loss

        delta = F.softplus(self.injection_delta.float())
        decay = self.spectral_decay(delta).to(x.dtype)
        injection = delta * self.input_diagonal.float()
        drive = self.prelude_norm(x) * injection.to(x.dtype)
        stochastic = self.training and not _is_fake(x)
        state = torch.randn_like(x) * self.state_init_std if stochastic and self.state_init_std else torch.zeros_like(x)
        repeats = self.config.loop_repeats
        depth = None
        if stochastic and self.sample_depth:
            rate = x.new_full((x.shape[0], 1, 1), repeats, dtype=torch.float32)
            depth = torch.poisson(rate).clamp_min(1)
            repeats = int(depth.max().item())

        core = self.blocks[start:stop]
        for step in range(repeats):
            candidate = decay * state + drive
            # Align each sequence's final recurrence with the batch's last step.
            active = None if depth is None else step >= repeats - depth
            active_tokens = None if active is None else active.squeeze(-1).expand_as(ids)
            for block in core:
                candidate, loss, _ = block(
                    candidate, token_ids=ids, v_aug=v_aug, exec_mode=exec_mode, active_mask=active_tokens
                )
                aux = aux + loss
            state = candidate if active is None else torch.where(active, candidate, state)

        state = state * self.coda_diagonal.to(state.dtype)
        for block in self.blocks[stop:]:
            state, loss, _ = block(state, token_ids=ids, v_aug=v_aug, exec_mode=exec_mode)
            aux = aux + loss
        rms = [state.detach().float().square().mean().sqrt()] if collect else []
        return {"hidden": state, "aux": aux, "telemetry": {}, "rms": rms, "states": []}


def init(model):
    freeze_unused_shell(model)


model = ParcaeLM
