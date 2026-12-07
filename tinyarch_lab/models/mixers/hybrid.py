"""Mixer construction for explicit and hybrid layer schedules."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..config import LMConfig
from .attention import MLAMixer, StandardAttentionMixer, TPAMixer, YOCOCrossAttentionMixer
from .linear import LinearAttentionMixer
from .sparse import SparseAttentionMixer


def build_mixer(config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str) -> nn.Module:
    mixer_type = {"cobs_sparse": "cobs", "ham_lola": "ham", "mom_sse": "mom"}.get(mixer_type, mixer_type)
    if mixer_type in {
        "mha",
        "gqa",
        "mqa",
        "swa",
        "chunk_attn",
        "fox",
        "gva",
        "inkling_rel",
        "wall_attn",
        "multimax",
        "lfm2_conv",
        "fix",
        "entmax_attn",
        "gau_relu2",
        "row_l2_attn",
        "mova",
        "kv_mirror",
        "csa2",
        "ksa",
        "orthros",
        "maglev",
        "nha",
        "stickbreaking_attn",
        "parallax",
        "flash_bias",
    }:
        return StandardAttentionMixer(config, layer_idx, mixer_type, pe_type)
    if mixer_type == "tpa":
        return TPAMixer(config, layer_idx, pe_type)
    if mixer_type == "hymba":
        return HymbaMixer(config, layer_idx, pe_type)
    if mixer_type == "hysparse2":
        from .attention import HySparse2Mixer

        return HySparse2Mixer(config, layer_idx, pe_type)
    if mixer_type == "mla":
        return MLAMixer(config, layer_idx, pe_type)
    if mixer_type in {"yoco", "yoco_pp"}:
        return YOCOCrossAttentionMixer(
            config.with_updates(mixer=mixer_type, layer_mixers=(), hybrid_global_every=0), layer_idx, pe_type
        )
    if mixer_type in LinearAttentionMixer.TYPES:
        return LinearAttentionMixer(config, layer_idx, mixer_type)
    if mixer_type in {
        "nsa",
        "moba",
        "dsa",
        "qsa",
        "seer",
        "cobs",
        "cumulant_sparse",
        "cat_attn",
        "dosa",
        "infllm_v2",
        "twilight",
    }:
        return SparseAttentionMixer(config, layer_idx, mixer_type, pe_type)
    raise ValueError(f"Unknown mixer type: {mixer_type}")


class HymbaMixer(nn.Module):
    """Parallel attention/state-space reference with causal prefix meta tokens.

    Implements hybrid-head fusion from arXiv:2411.13676 using portable branches.
    Each branch projects to head channels before the learned per-head mixture.
    """

    def __init__(self, config: LMConfig, layer_idx: int, pe_type: str):
        super().__init__()
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        count = max(0, getattr(config, "hymba_meta_tokens", 2))
        self.meta_tokens = nn.Parameter(torch.randn(count, config.d_model) * config.init_std) if count else None
        self.attention = StandardAttentionMixer(config, layer_idx, "gqa", pe_type)
        self.ssm = LinearAttentionMixer(config, layer_idx, "mamba2")
        width = self.n_heads * self.head_dim
        self.attention.out_proj = nn.Linear(width, width, bias=False)
        self.ssm.out_proj = nn.Linear(width, width, bias=False)
        self.head_gate = nn.Parameter(torch.zeros(self.n_heads))
        self.head_gate._tinyarch_role = "gate_1d"
        self.out_proj = nn.Linear(width, config.d_model, bias=False)
        self.last_telemetry: dict[str, Any] = {}

    def set_step(self, step: int) -> None:
        self.attention.set_step(step)

    def forward(
        self,
        x,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode=None,
        initial_state=None,
        k_in=None,
        v_in=None,
    ):
        if initial_state is not None:
            raise NotImplementedError("HymbaMixer does not support initial_state continuation")
        count = 0 if self.meta_tokens is None else self.meta_tokens.shape[0]
        prefix = (
            x[:, :0]
            if self.meta_tokens is None
            else self.meta_tokens.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
        )
        extended = torch.cat((prefix, x), dim=1)
        if shared_kv is not None:
            k_cached = shared_kv[0] if isinstance(shared_kv, (tuple, list)) else None
            if k_cached is not None and k_cached.shape[-2] != extended.shape[1]:
                raise NotImplementedError("HymbaMixer does not support t != s incremental decode")

        def extend_value(value):
            if value is None:
                return None
            axis = 1 if value.ndim == 3 else 2
            shape = list(value.shape)
            shape[axis] = count
            return torch.cat((value.new_zeros(shape), value), dim=axis)

        ids = None if token_ids is None else torch.cat((token_ids.new_zeros(x.shape[0], count), token_ids), 1)
        ext_k = None if k_in is None else torch.cat((prefix.to(k_in.dtype), k_in), dim=1)
        ext_v = None if v_in is None else torch.cat((prefix.to(v_in.dtype), v_in), dim=1)
        attn, a_aux, extras = self.attention(
            extended,
            shared_kv=shared_kv,
            v0=extend_value(v0),
            v_aug=extend_value(v_aug),
            token_ids=ids,
            exec_mode=exec_mode,
            k_in=ext_k,
            v_in=ext_v,
        )
        state, s_aux, _ = self.ssm(extended, exec_mode=exec_mode)
        shape = (x.shape[0], extended.shape[1], self.n_heads, self.head_dim)
        gate = self.head_gate.to(attn.dtype).sigmoid()[None, None, :, None]
        fused = gate * attn.reshape(shape) + (1 - gate) * state.reshape(shape)
        out = self.out_proj(fused.flatten(-2)[:, count:])
        self.last_telemetry = self.attention.last_telemetry
        extras["v"] = extras["v"][:, :, count:]
        return out, a_aux + s_aux, extras
