"""Promote terminal-pass cache state, then append one traversal per decode chunk.

A reference computation for mixed-depth inference is full recurrence on the
prompt followed by one traversal of the continuation. Re-running full
recurrence on the continuation computes a different depth schedule.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import ResidualShortConv1d
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer, _heads


def config_overrides(config):
    return {
        "loop_mode": "fixed_recursive",
        "loop_repeats": config.option("repeats"),
        "loop_prelude_layers": config.option("prelude_layers"),
        "loop_coda_layers": config.option("coda_layers"),
        "loop_terminal_kv_share": True,
        "loop_input_injection": False,
        "mixer": "inkling_rel",
        "layer_mixers": (),
        "pe": "nope",
        "residual": "prenorm",
        "ffn": "swiglu",
        "use_short_conv": True,
        "conv_kernel_size": config.option("kernel_size"),
        "conv_on_k": True,
        "conv_on_v": True,
        "conv_on_attn_kv": True,
        "conv_on_attn_out": True,
        "conv_on_mlp_out": False,
        "inkling_rel_extent": max(config.seq_len, 2048),
    }


def check(config):
    if (
        config.loop_mode != "fixed_recursive"
        or config.residual != "prenorm"
        or config.pe != "nope"
        or config.ffn != "swiglu"
        or set(config.resolved_layer_mixers()) != {"inkling_rel"}
    ):
        raise ValueError("Inkling terminal sharing requires pre-norm REL attention and SwiGLU")
    if (
        not (
            config.use_short_conv
            and config.conv_on_attn_kv
            and config.conv_on_attn_out
            and config.conv_on_k
            and config.conv_on_v
        )
        or config.conv_on_mlp_out
        or config.use_dynamic_short_conv
        or config.kv_share_mode != "none"
        or config.kv_share_tail_layers
        or config.kv_equal
        or config.kv_equal_global_only
        or config.kv_mirror
        or config.loom_drop_qkv_proj
    ):
        raise ValueError("Inkling terminal sharing requires separate K/V projections and static ShortConv")
    if (
        config.use_smear
        or config.canon_abcd
        or config.canon_embed
        or config.canon_readout
        or config.canon_write
        or config.use_cplm_head
        or config.use_ngram_memory
        or config.memory_aug != "none"
        or config.ar_continuous_hidden
    ):
        raise ValueError("Inkling terminal sharing owns the temporal state of its token stream")
    for option in ("loop_repeats", "conv_kernel_size"):
        value = getattr(config, option)
        if type(value) is not int or value < 1:
            raise ValueError(f"{option} must be a positive integer")
    if min(config.loop_prelude_layers, config.loop_coda_layers) < 0:
        raise ValueError("Prelude and coda layer counts must be nonnegative")


def _convolve(conv: ResidualShortConv1d, x: Tensor, history: Tensor | None):
    """Run the causal filter on [B, T, D] and keep its raw input tail."""
    joined = x if history is None else torch.cat((history, x), dim=1)
    keep = conv.kernel_size - 1
    tail = joined[:, max(0, joined.shape[1] - keep) :].clone()
    return conv(joined)[:, -x.shape[1] :], tail


class TerminalShareLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        self.ffn_output_conv = nn.ModuleList(
            ResidualShortConv1d(config.d_model, config.conv_kernel_size) for _ in self.blocks
        )

    def _visit(self, layer: int, x: Tensor, ids: Tensor, cache):
        block = self.blocks[layer]
        attention: StandardAttentionMixer = block.mixer
        if (
            attention.q_proj is None
            or attention.k_proj is None
            or attention.v_proj is None
            or attention.attn_out_conv is None
        ):
            raise RuntimeError("TerminalShareLM requires attention Q/K/V projections and attn_out_conv")
        history = {} if cache is None else cache["final_states"]["conv"]
        branch = block.norm1(x)
        q = attention.q_norm(_heads(attention.q_proj(branch), attention.n_heads))
        key, key_history = _convolve(attention.k_conv, attention.k_proj(branch), history.get("key"))
        value, value_history = _convolve(attention.v_conv, attention.v_proj(branch), history.get("value"))
        k = attention.k_norm(_heads(key, attention.n_kv_heads))
        v = attention.v_norm(_heads(value, attention.n_kv_heads))
        if cache is not None:
            past_k, past_v = cache["kv"]
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        attended = attention._attend(branch, q * attention.q_scale, k, v)
        attended = attention.output_gate(branch, attended)
        attended = attention.out_proj(attended.transpose(1, 2).reshape(*x.shape[:2], -1))
        attended, attention_history = _convolve(attention.attn_out_conv, attended, history.get("attention"))
        x = x + block.dropout(attended)
        ffn_out, aux = block.ffn(block.norm2(x), token_ids=ids)
        ffn_out, ffn_history = _convolve(self.ffn_output_conv[layer], ffn_out, history.get("ffn"))
        x = x + block.dropout(ffn_out)
        return (
            x,
            aux,
            {
                "kv": (k, v),
                "final_states": {
                    "conv": {
                        "key": key_history,
                        "value": value_history,
                        "attention": attention_history,
                        "ffn": ffn_history,
                    }
                },
            },
        )

    def _encode(self, input_ids, exec_mode=None, collect_telemetry=False, *, prev_hidden=None, terminal_kv_cache=None):
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("Inkling expects a nonempty [batch, time] token tensor")
        if prev_hidden is not None:
            raise ValueError("Inkling continuation uses terminal_kv_cache")
        if terminal_kv_cache is not None and terminal_kv_cache.keys() != set(range(len(self.blocks))):
            raise ValueError("Inkling requires one terminal cache entry per layer")

        x = self.token_embedding(input_ids)
        aux = x.new_zeros((), dtype=torch.float32)
        start = self.config.loop_prelude_layers
        stop = len(self.blocks) - self.config.loop_coda_layers
        repeats = self.config.loop_repeats if terminal_kv_cache is None else 1
        core = list(range(start, stop))
        plan = [*range(start), *(core * repeats), *range(stop, len(self.blocks))]
        terminal = {}
        for layer in plan:
            past = None if terminal_kv_cache is None else terminal_kv_cache[layer]
            x, loss, terminal[layer] = self._visit(layer, x, input_ids, past)
            aux = aux + loss
        rms = [x.detach().float().square().mean().sqrt()] if collect_telemetry else []
        return x, {"aux": aux, "telemetry": {}, "rms": rms, "states": [], "terminal_kv_cache": terminal}

    @torch.no_grad()
    def prefill(self, input_ids: Tensor):
        """Run the full recurrence budget and return logits and terminal state."""
        return self(input_ids)

    @torch.no_grad()
    def decode_step(self, input_ids: Tensor, cache):
        """Append exactly one token per stream using all terminal layer states."""
        if input_ids.ndim != 2 or input_ids.shape[1] != 1 or cache is None:
            raise ValueError("decode_step requires [batch, 1] tokens and a prefill cache")
        return self(input_ids, terminal_kv_cache=cache)


def init(model):
    freeze_unused_shell(model)


model = TerminalShareLM
