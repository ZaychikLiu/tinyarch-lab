"""Final-loop probability mixtures, arXiv:2612.04683 §3 and Appendices A–C.

This TinyArch Lab reference uses its standard causal attention and FFN blocks.
The shared trunk runs once per loop until the last iteration, where the
branches are packed in the batch dimension and read out independently.
Training uses the paper's progressive loop weights. Evaluation returns the
final likelihood. Cached inference stores a KV per loop and layer, with a
separate batch row per branch in the final loop.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM, _is_fake
from tinyarch_lab.models.mixers.attention import _heads
from tinyarch_lab.models.norms import RMSNorm
from tinyarch_lab.models.pe import apply_rotary_emb


def config_overrides(config):
    return dict(
        loop_mode="fixed_recursive",
        loop_repeats=config.option("repeats"),
        loop_prelude_layers=0,
        loop_coda_layers=0,
        loop_core_input="embedding",
    )


def check(config):
    repeats, branches = config.option("repeats"), config.option("branches")
    rms = config.option("offset_rms")
    if type(repeats) is not int or repeats < 1 or type(branches) is not int or branches < 1:
        raise ValueError("Final-loop repeats and branches must be positive integers")
    if type(rms) not in (int, float) or not math.isfinite(rms) or rms <= 0:
        raise ValueError("Final-loop offset_rms must be finite and positive")
    if set(config.resolved_layer_mixers()) - {"mha", "gqa", "mqa"}:
        raise ValueError("Final-loop mixtures require standard causal multi-head attention")
    if set(config.resolved_layer_pes()) - {"rope", "partial_rope", "yarn", "nope", "alibi"}:
        raise ValueError("Final-loop cache requires RoPE, YaRN, ALiBi, or no positional transform")
    if (
        config.loop_mode != "fixed_recursive"
        or config.loop_prelude_layers
        or config.loop_coda_layers
        or config.loop_share_global_kv
        or config.loop_terminal_kv_share
        or config.loop_iter_adaln
        or config.loop_truncate_bptt
        or config.loop_final_mixture_branches != 1
        or config.loopres_window
        or config.alf_feedback
    ):
        raise ValueError("Final-loop mixtures require a fully repeated block stack")
    if (
        config.residual != "prenorm"
        or config.kv_share_mode != "none"
        or config.kv_share_tail_layers
        or config.kv_mirror
        or config.loom_drop_qkv_proj
        or config.carving_gates
        or config.ffn in {"moe", "latent_moe", "conv_swiglu"}
        or config.conv_on_attn_kv
        or config.conv_on_attn_out
        or config.conv_on_mlp_out
        or config.canon_abcd
        or config.canon_write
        or config.canon_embed
        or config.canon_readout
        or config.use_value_embed
        or config.use_xsa
        or config.use_softdelta
        or config.use_diff_attn_v2
        or config.paired_heads
        or config.use_pko
        or config.key_offset
        or config.attn_temp_mode != "none"
        or config.kv_quant_mode != "none"
        or config.memory_aug != "none"
        or config.use_ngram_memory
        or config.use_hnet_chunk
        or config.use_smear
        or config.use_backout
        or config.use_sps_stream
        or config.ar_continuous_hidden
        or config.use_cplm_head
        or config.use_mtp_heads
        or config.lm_z_loss_coef
        or config.lm_loss_mode != "cross_entropy"
        or config.precision_sim != "fp32"
    ):
        raise ValueError("Final-loop mixtures require a cache-compatible pre-norm backbone and cross-entropy")


def _append_cache(attention, args, kwargs):
    """Give standard attention the projected prefix plus the current segment."""
    cache = kwargs.get("shared_kv")
    if cache is None:
        return None
    past_k, past_v = cache
    x = args[0]
    v = attention.v_norm(_heads(attention.v_proj(x), attention.n_kv_heads))
    k = attention.k_norm(v if attention.k_proj is None else _heads(attention.k_proj(x), attention.n_kv_heads))
    if attention.rotary is not None:
        cos, sin = attention.rotary(x.shape[1], device=x.device, dtype=k.dtype, offset=past_k.shape[-2])
        k = apply_rotary_emb(k, cos, sin)
    # The mixer treats shared keys as already rotated and uses their length
    # to align the new queries with the end of the cached prefix.
    combined = torch.cat((past_k, k), dim=-2), torch.cat((past_v, v), dim=-2)
    return args, {**kwargs, "shared_kv": combined}


class FinalLoopProbabilityMixLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.branches = config.option("branches")
        self.offset_rms = config.option("offset_rms")

    def _run_loop(self, hidden, embedded, token_ids, step, exec_mode, past_kv):
        hidden = self.loop.step_input(hidden, embedded, step)
        current_kv = []
        for layer, block in enumerate(self.blocks):
            kv = None if past_kv is None else past_kv[layer]
            args = dict(token_ids=token_ids, embedded=embedded, step=step, shared_kv=kv, exec_mode=exec_mode)
            if self._activation_checkpointing and self.training and not _is_fake(hidden):
                hidden, _, extra = torch.utils.checkpoint.checkpoint(block, hidden, use_reentrant=False, **args)
            else:
                hidden, _, extra = block(hidden, **args)
            current_kv.append(extra["kv"])
        return hidden, tuple(current_kv)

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
        use_cache: bool = False,
        past_kv=None,
    ):
        if cu_seqlens is not None:
            if use_cache or past_kv is not None:
                raise ValueError("Packed final-loop forward cannot use KV caches")
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)
        batch, length = input_ids.shape
        repeats, branches = self.loop.repeats, self.branches
        if past_kv is not None:
            if len(past_kv) != repeats or any(len(loop_cache) != len(self.blocks) for loop_cache in past_kv):
                raise ValueError("Final-loop KV cache must have one entry per loop and layer")
        embedded = self.token_embedding(input_ids)
        hidden = embedded
        new_cache = []
        earlier_loss = hidden.new_zeros((), dtype=torch.float32)
        progressive = self.training and targets is not None
        if targets is not None:
            labels = targets.reshape(-1)
            valid = labels.ne(-100).sum().clamp_min(1)
        weight_unit = 2.0 / (repeats * (repeats + 1))
        for step in range(repeats - 1):
            loop_cache = None if past_kv is None else past_kv[step]
            hidden, kv = self._run_loop(hidden, embedded, input_ids, step, exec_mode, loop_cache)
            new_cache.append(kv)
            if progressive:
                early_logits = self._logits(hidden, input_ids).float()
                early_ce = F.cross_entropy(early_logits.flatten(0, 1), labels, reduction="sum") / valid
                earlier_loss = earlier_loss + weight_unit * (step + 1) * early_ce

        final_cache = None if past_kv is None else past_kv[-1]
        if branches == 1:
            branch_hidden, kv = self._run_loop(hidden, embedded, input_ids, repeats - 1, exec_mode, final_cache)
            branch_states = branch_hidden.unsqueeze(2)
            branch_logits = self._logits(branch_hidden, input_ids).unsqueeze(2)
            log_probs = F.log_softmax(branch_logits.squeeze(2).float(), dim=-1)
            log_gate = log_probs.new_zeros((batch, length, 1))
        else:
            normalized = self.branch_norm(hidden)
            offset_features = F.silu(self.offset_in(normalized))
            branch_inputs = torch.stack([hidden] + [hidden + proj(offset_features) for proj in self.offset_out], dim=1)
            # Packing into distinct batch rows gives each branch its own causal attention history.
            branch_embeds = embedded.unsqueeze(1).expand(-1, branches, -1, -1).flatten(0, 1)
            branch_ids = input_ids.unsqueeze(1).expand(-1, branches, -1).flatten(0, 1)
            branch_hidden, kv = self._run_loop(
                branch_inputs.flatten(0, 1), branch_embeds, branch_ids, repeats - 1, exec_mode, final_cache
            )
            branch_states = branch_hidden.reshape(batch, branches, length, -1).transpose(1, 2)
            branch_logits = self._logits(branch_hidden, branch_ids).reshape(batch, branches, length, -1).transpose(1, 2)
            log_gate = F.log_softmax(self.branch_gate(normalized).float(), dim=-1)
            log_probs = torch.logsumexp(log_gate.unsqueeze(-1) + F.log_softmax(branch_logits.float(), dim=-1), dim=2)
        new_cache.append(kv)

        loss = ce_loss = None
        if targets is not None:
            ce_loss = F.nll_loss(log_probs.flatten(0, 1), labels, reduction="sum") / valid
            loss = ce_loss * (weight_unit * repeats) + earlier_loss if progressive else ce_loss
        result = dict(
            logits=log_probs,
            loss=loss,
            ce_loss=ce_loss,
            token_ce_loss=None,
            aux_loss=earlier_loss,
            telemetry={},
            hidden_rms=[],
            final_states=[],
            branch_logits=branch_logits,
            branch_states=branch_states,
            gate_weights=log_gate.exp(),
        )
        if use_cache or past_kv is not None:
            result["past_kv"] = tuple(new_cache)
        if collect_telemetry and not _is_fake(branch_states):
            values = branch_states.detach().float()
            result["hidden_absmax_to_rms"] = float(values.abs().max() / values.square().mean().sqrt().clamp_min(1e-30))
        return result


def init(model):
    freeze_unused_shell(model)
    for block in model.blocks:
        block.mixer.register_forward_pre_hook(_append_cache, with_kwargs=True)
    if model.branches == 1:
        return
    config = model.config
    dim = config.d_model
    model.branch_norm = RMSNorm(dim, config.norm_eps)
    model.offset_in = nn.Linear(dim, dim, bias=False)
    model.offset_out = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(model.branches - 1))
    model.branch_gate = nn.Linear(dim, model.branches)
    nn.init.normal_(model.offset_in.weight, std=dim**-0.5)
    out_std = model.offset_rms / math.sqrt(dim * 0.356)
    for proj in model.offset_out:
        nn.init.normal_(proj.weight, std=out_std)
    nn.init.zeros_(model.branch_gate.weight)
    nn.init.zeros_(model.branch_gate.bias)
    model.branch_gate.weight._tinyarch_role = "router"
    model.branch_gate.bias._tinyarch_role = "router"


model = FinalLoopProbabilityMixLM
