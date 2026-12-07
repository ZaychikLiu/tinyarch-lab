"""Token-level SSA feature alignment with a differentiable SAS selector."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models._utils import safe_autocast_disabled
from tinyarch_lab.models.mixers.attention import (
    StandardAttentionMixer,
    _apply_softcap,
    _expand_heads,
    _heads,
    _value_like,
    build_alibi_bias,
)
from tinyarch_lab.models.mixers.modifiers import apply_xsa
from tinyarch_lab.models.pe import HCAAnchorRoPE


def config_overrides(config):
    return {"mixer": "gqa", "layer_mixers": (), "sparse_topk": config.option("top_k")}


def check(config):
    for name in ("top_k", "selector_dim"):
        value = config.option(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    weight = config.option("alignment_weight")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("alignment_weight must be finite and nonnegative")
    if type(config.option("uniform_gate")) is not bool:
        raise ValueError("uniform_gate must be boolean")
    if (
        config.use_diff_attn_v2
        or config.use_softdelta
        or config.paired_heads
        or config.talking_heads
        or config.learnable_sink
        or config.dynamic_sink
        or getattr(config, "use_flashbias", False)
        or config.kv_quant_mode != "none"
        or config.continuous_softmax
        or config.attn_beta_max_scale != 1
    ):
        raise ValueError("SSA/SAS requires standard scaled dot-product attention scores")


class SSASASSparseAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        super().__init__(config, layer, "gqa", config.pe)
        self.top_k = config.option("top_k")
        self.selector_dim = config.option("selector_dim")
        self.alignment_weight = config.option("alignment_weight")
        self.uniform_gate = config.option("uniform_gate")
        self.selector_q = nn.Linear(self.head_dim, self.selector_dim, bias=False)
        self.selector_k = nn.Linear(self.head_dim, self.selector_dim, bias=False)
        self.selector_q.weight.requires_grad_(not self.uniform_gate)
        self.selector_k.weight.requires_grad_(not self.uniform_gate)
        self.selector_q.weight._tinyarch_role = "router"
        self.selector_k.weight._tinyarch_role = "router"

    def log_gate_and_selection(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return [B,H,T,S] log gates and selection, and [T,S] causal mask."""
        queries, keys = q.shape[-2], k.shape[-2]
        q_pos = torch.arange(keys - queries, keys, device=q.device)[:, None]
        k_pos = torch.arange(keys, device=q.device)
        historical, current = k_pos < q_pos, k_pos == q_pos
        causal = historical | current
        q_sel = F.linear(q.float(), self.selector_q.weight.float())
        k_sel = F.linear(k.float(), self.selector_k.weight.float())
        ranking = q_sel @ k_sel.transpose(-1, -2) / math.sqrt(self.selector_dim)
        ranked = ranking.masked_fill(~historical, -torch.inf)
        top = ranked.detach().argsort(dim=-1, descending=True, stable=True)[..., : self.top_k]
        selected = torch.zeros_like(ranking, dtype=torch.bool).scatter(-1, top, True)
        selected = (selected & historical) | current
        # The current token has a unit gate and provides a finite dummy only
        # for the first query, which has no historical normalization domain.
        normalizer = historical | (current & (q_pos == 0))
        log_gate = ranking.masked_fill(~normalizer, -torch.inf).log_softmax(-1)
        return log_gate.masked_fill(~historical, 0.0), selected, causal

    def _attend_with_alignment(self, x, q, k, v):
        queries, keys = q.shape[-2], k.shape[-2]
        if queries > keys:
            raise ValueError("Query length cannot exceed key/value length")
        if self.uniform_gate:
            return super()._attend(x, q, k, v), x.new_zeros((), dtype=torch.float32)
        with safe_autocast_disabled(x.device.type):
            k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads).float()
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, keys, x.device, torch.float32)[..., -queries:, :]
            scores = _apply_softcap(scores, self.config)
            log_gate, selected, causal = self.log_gate_and_selection(q, k)
            gated = scores + log_gate
            sparse_weights = gated.masked_fill(~selected, -torch.inf).softmax(-1)
            loss = x.new_zeros((), dtype=torch.float32)
            if self.training:
                sparse = sparse_weights @ v
                soft_weights = gated.masked_fill(~causal, -torch.inf).softmax(-1)
                dense_weights = scores.masked_fill(~causal, -torch.inf).softmax(-1)
                dense = dense_weights @ v
                # Both feature-alignment directions get a fixed target while
                # the other branch adapts to it.
                sparsity = (dense - sparse.detach()).square().mean()
                commitment = (sparse - dense.detach()).square().mean()
                loss = self.alignment_weight * (sparsity + commitment) / 2
                # Preserve hard top-k in the forward pass and use the full
                # gated softmax for the main-loss gradient to every causal key.
                sparse_weights = sparse_weights.detach() + (soft_weights - soft_weights.detach())
            output = F.dropout(sparse_weights, self.config.dropout, self.training) @ v
            if self.config.use_xsa:
                output = apply_xsa(output, v[..., -queries:, :])
        return output.to(x.dtype), loss

    def forward(
        self,
        x,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode: str | None = None,
        k_in=None,
        v_in=None,
    ):
        q, k, v = self._project(x, shared_kv, k_in=k_in, v_in=v_in)
        queries, keys = q.shape[-2], k.shape[-2]
        if queries != keys and (self.conv_on_attn_out or self.conv_on_attn_kv):
            raise NotImplementedError("ShortConv attention requires a full sequence")
        base_kv = (k, v)
        if self.value_embed is not None:
            if queries != keys:
                raise NotImplementedError("Value embeddings require a full sequence")
            if token_ids is not None:
                if token_ids.shape != (x.shape[0], v.shape[-2]):
                    raise ValueError("Value embedding IDs must cover the entire KV sequence")
                embedded = self.value_embed(token_ids)
                if self.ve_canon is not None:
                    embedded = self.ve_canon(embedded)
                v = v + _expand_heads(_heads(embedded, self.n_kv_heads), v.shape[1]).to(v.dtype)
        v = _expand_heads(v, self.n_heads)
        if v0 is not None:
            amount = self.value_mix_logit.sigmoid().to(v.dtype) if self.value_mix_logit is not None else 0.5
            v = (1 - amount) * v + amount * _value_like(v0, v).to(v.dtype)
        if v_aug is not None:
            v = v + _value_like(v_aug, v).to(v.dtype)
        out, loss = self._attend_with_alignment(x, q, k, v)
        if isinstance(self.rotary, HCAAnchorRoPE) and self.rotary.rotate_output:
            out = self.rotary.inverse_output(out)
        out = self.output_gate(x, out)
        out = self.out_proj(out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))
        if self.attn_out_conv is not None:
            out = self.attn_out_conv(out)
        extras = {"kv": base_kv, "v": v, "telemetry": self.last_telemetry}
        if self.uses_kv_mirror:
            extras["kv_mirror_h"] = x
        return out, loss, extras


def mixer(config, layer):
    return SSASASSparseAttention(config, layer)


init = freeze_unused_shell
HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
