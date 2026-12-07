"""BeNice! §4 on a small, fully looped pre-norm attention backbone.

Stochastic training picks per-sequence depths from a Poisson distribution with
mean `repeats`, clipped to [1, repeats]. Masking retains each sequence's sampled
terminal state and KV while keeping the executed depth fixed for tracing and
distributed training. Set gamma=0 for stochastic-depth pretraining or its
fixed-depth control, then enable gamma for the post-training objective.
"""

from __future__ import annotations

import math
import random

import torch
from torch import Tensor

from tinyarch_lab.losses import compute_lm_loss
from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["BeNiceKVShareLM", "check", "config_overrides", "init", "model"]
from tinyarch_lab.models.lm import ModularLM, _is_fake


def config_overrides(config):
    return dict(
        loop_mode="fixed_recursive",
        loop_repeats=config.option("repeats"),
        loop_prelude_layers=0,
        loop_coda_layers=0,
        loop_core_input="embedding",
    )


def check(config):
    repeats, gamma = config.option("repeats"), config.option("gamma")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("BeNice repeats must be a positive integer")
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("BeNice gamma must be finite and nonnegative")
    if type(config.option("stochastic_depth")) is not bool or type(config.option("depth_seed")) is not int:
        raise ValueError("BeNice stochastic_depth and depth_seed must be a boolean and integer")
    if set(config.resolved_layer_mixers()) - {"mha", "gqa", "mqa"}:
        raise ValueError("BeNice requires standard causal multi-head attention")
    if (
        config.loop_mode != "fixed_recursive"
        or config.loop_prelude_layers
        or config.loop_coda_layers
        or config.loop_share_global_kv
        or config.loop_terminal_kv_share
        or config.loop_iter_adaln
        or config.loop_final_mixture_branches != 1
        or config.loopres_window
        or config.alf_feedback
    ):
        raise ValueError("BeNice requires a fully repeated block stack")
    if (
        config.residual != "prenorm"
        or config.kv_share_mode != "none"
        or config.kv_share_tail_layers
        or config.kv_mirror
        or config.kv_equal_global_only
        or config.carving_gates
        or config.ffn in {"moe", "latent_moe"}
        or config.memory_aug != "none"
        or config.use_ngram_memory
        or config.use_hnet_chunk
        or config.use_smear
        or config.use_backout
        or config.use_sps_stream
        or config.ar_continuous_hidden
        or config.canon_embed
        or config.use_mtp_heads
        or config.lm_loss_mode != "cross_entropy"
        or config.lm_z_loss_coef
        or config.precision_sim != "fp32"
    ):
        raise ValueError("BeNice requires the pre-norm attention/FFN backbone and cross-entropy objective")


class BeNiceKVShareLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.gamma = config.option("gamma")
        self.stochastic_depth = config.option("stochastic_depth")
        self.depth_seed = config.option("depth_seed")
        self._depth_rng = random.Random(self.depth_seed)

    def set_step(self, step: int) -> None:
        super().set_step(step)
        self._depth_rng.seed(self.depth_seed + step)

    def sample_depths(self, batch_size: int, *, seed: int | None = None) -> tuple[int, ...]:
        """Sample a clipped Poisson depth per batch row using a CPU RNG."""
        rng = random.Random(seed) if seed is not None else self._depth_rng
        max_depth = self.loop.repeats
        # A Poisson process reaches its cap after the first max_depth arrivals.
        depths = []
        for _ in range(batch_size):
            count = 0
            arrival = rng.expovariate(1.0)
            while arrival <= max_depth and count < max_depth:
                count += 1
                if count < max_depth:
                    arrival += rng.expovariate(1.0)
            depths.append(max(1, count))
        return tuple(depths)

    def _run_loop(self, hidden, embedded, input_ids, step, exec_mode, shared_kv=None):
        cache = []
        hidden = self.loop.step_input(hidden, embedded, step)
        for layer, block in enumerate(self.blocks):
            kv = None if shared_kv is None else shared_kv[layer]
            args = dict(token_ids=input_ids, embedded=embedded, step=step, exec_mode=exec_mode, shared_kv=kv)
            if self._activation_checkpointing and self.training and not _is_fake(hidden):
                hidden, _, extras = torch.utils.checkpoint.checkpoint(block, hidden, use_reentrant=False, **args)
            else:
                hidden, _, extras = block(hidden, **args)
            cache.append(extras["kv"])
        return hidden, tuple(cache)

    def _ce(self, logits, targets):
        return compute_lm_loss(
            logits.float().reshape(-1, self.config.vocab_size),
            targets.reshape(-1),
            reduction="sum",
            stable_cancellation=self.config.stable_ce_cancellation_fix,
        ) / targets.ne(-100).sum().clamp_min(1)

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
        cu_seqlens: Tensor | None = None,
        prev_hidden: Tensor | None = None,
        terminal_kv_cache=None,
        depth_seed: int | None = None,
        return_shared_logits: bool = False,
    ):
        if cu_seqlens is not None:
            if return_shared_logits or depth_seed is not None:
                raise ValueError("Packed BeNice forward does not expose auxiliary logits or a seed override")
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)

        repeats = self.loop.repeats
        depths = (repeats,) * input_ids.shape[0]
        sampled = self.training and self.stochastic_depth
        if sampled:
            depths = self.sample_depths(input_ids.shape[0], seed=depth_seed)
        embedded = self.token_embedding(input_ids)
        hidden = embedded
        terminal_kv = None
        truncate = self.config.loop_truncate_bptt if self.training else 0
        need_shared = return_shared_logits or (targets is not None and self.gamma > 0)
        depth_tensor = torch.tensor(depths, device=input_ids.device) if sampled else None

        for step in range(repeats):
            if truncate > 0 and step > 0:
                if depth_tensor is not None:
                    boundary = (depth_tensor == step + truncate).view(-1, 1, 1)
                    hidden = torch.where(boundary, hidden.detach(), hidden)
                elif step == repeats - truncate:
                    hidden = hidden.detach()
            next_hidden, next_kv = self._run_loop(hidden, embedded, input_ids, step, exec_mode)
            if step > 0 and depth_tensor is not None:
                active = (depth_tensor > step).view(-1, 1, 1)
                hidden = torch.where(active, next_hidden, hidden)
                if need_shared and terminal_kv is not None:
                    terminal_kv = tuple(
                        tuple(torch.where(active.unsqueeze(-1), new, old) for new, old in zip(current, prior))
                        for current, prior in zip(next_kv, terminal_kv)
                    )
            else:
                hidden = next_hidden
                terminal_kv = next_kv

        logits = self._logits(hidden, input_ids)
        ce_loss = self._ce(logits, targets) if targets is not None else None
        aux_loss = logits.new_zeros((), dtype=torch.float32)
        result = dict(
            logits=logits,
            ce_loss=ce_loss,
            token_ce_loss=None,
            telemetry={},
            hidden_rms=[],
            final_states=[],
            recurrence_depths=depths,
        )
        if need_shared:
            shared_hidden, _ = self._run_loop(embedded, embedded, input_ids, 0, exec_mode, terminal_kv)
            shared_logits = self._logits(shared_hidden, input_ids)
            result["shared_logits"] = shared_logits
            if targets is not None:
                shared_ce_loss = self._ce(shared_logits, targets)
                result["shared_ce_loss"] = shared_ce_loss
                aux_loss = self.gamma * shared_ce_loss if self.gamma else aux_loss
        result.update(aux_loss=aux_loss, loss=None if ce_loss is None else ce_loss + aux_loss)
        if collect_telemetry and not _is_fake(hidden):
            values = hidden.detach().float()
            ratio = values.abs().max() / values.square().mean().sqrt().clamp_min(1e-30)
            result["hidden_absmax_to_rms"] = float(ratio)
        return result


model = BeNiceKVShareLM
