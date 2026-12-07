"""Block AttnRes with identity-initialized causal Canon taps A, B, C and D.

The hooks use TinyArch Lab's GQA shell and depth aggregation. They preserve its
normalization and initialization conventions rather than importing another
project's training shell or fused kernels.
"""

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.models.macro.moe import DenseFFN
from tinyarch_lab.models.mixers.attention import StandardAttentionMixer, _heads


class Canon(nn.Module):
    """Residual depthwise causal convolution on B,T,D; identity at initialization."""

    def __init__(self, width, size=4):
        super().__init__()
        self.size = size
        self.weight = nn.Parameter(torch.zeros(width, 1, size))
        self.weight._tinyarch_role = "gate_1d"

    def forward(self, x):
        y = F.conv1d(F.pad(x.transpose(1, 2), (self.size - 1, 0)), self.weight.to(x.dtype), groups=x.shape[-1])
        return x + y.transpose(1, 2)


def group_starts(layers, groups):
    whole, extra = divmod(layers, groups)
    sizes = (whole + 1,) * extra + (whole,) * (groups - extra)
    starts = [0]
    for size in sizes[:-1]:
        starts.append(starts[-1] + size)
    return tuple(starts)


class CanonAttention(StandardAttentionMixer):
    def __init__(self, config, layer):
        pe_type = config.resolved_layer_pes()[layer] if layer < config.n_layers else config.pe
        super().__init__(config, layer, "gqa", pe_type)
        ksize = config.conv_kernel_size
        q_canon = Canon(self.query_heads * self.head_dim, size=ksize)
        if self.is_shared_kv_consumer:
            self.canon_qkv = nn.ModuleList([q_canon])
        else:
            self.canon_qkv = nn.ModuleList(
                [
                    q_canon,
                    Canon(self.n_kv_heads * self.head_dim, size=ksize),
                    Canon(self.n_kv_heads * self.head_dim, size=ksize),
                ]
            )

    def _project(self, x, shared_kv=None, *, k_in=None, v_in=None):
        if self.q_proj is None or self.v_proj is None:
            raise RuntimeError("CanonAttention requires q_proj and v_proj")
        q = self.canon_qkv[0](self.q_proj(x))
        q = self.q_norm(_heads(q, self.query_heads))
        if self.is_shared_kv_consumer and shared_kv is None:
            raise ValueError(f"Shared KV consumer layer {self.layer_idx} requires shared_kv")
        if shared_kv is None:
            x_k = x if k_in is None else k_in
            x_v = x if v_in is None else v_in
            k = self.canon_qkv[1](self.v_proj(x_k) if self.k_proj is None else self.k_proj(x_k))
            v = self.canon_qkv[2](self.v_proj(x_v))
            k = self.k_norm(_heads(k, self.n_kv_heads))
            v = self.v_norm(_heads(v, self.n_kv_heads))
        else:
            k, v = shared_kv
        return self._finalize_qkv(q, k, v, has_shared_kv=shared_kv is not None)


class CanonMLP(DenseFFN):
    def __init__(self, config):
        super().__init__(config)
        self.canon = Canon(config.d_ff, size=config.conv_kernel_size)

    def forward(self, x, token_ids=None, *, step=0, active_mask=None):
        up = self.w_up(x)
        if active_mask is not None:
            mask = active_mask.to(up.dtype)
            while mask.ndim < up.ndim:
                mask = mask.unsqueeze(-1)
            up = self.canon(up * mask) * mask
        else:
            up = self.canon(up)
        return self._forward_from_up(x, up, active_mask=active_mask)


def config_overrides(config):
    return {"residual": "block_attnres", "canon_abcd": True, "attnres_blocks": config.option("groups"), "ffn": "relu2"}


def mixer(config, layer):
    return CanonAttention(config, layer)


def ffn(config, layer):
    return CanonMLP(config)


def block(block, config, layer):
    # The plugin places B on Q/K/V and D before the FFN activation. Place A/C in
    # block.canon before pre-norm so depth-source normalization and MoR active masks
    # handle all four Canon sites uniformly.
    ksize = config.conv_kernel_size
    block.canon = nn.ModuleList(
        [
            Canon(config.d_model, size=ksize),
            nn.Identity(),
            Canon(config.d_model, size=ksize),
            nn.Identity(),
        ]
    )
    return block


frozen = ()


@torch.no_grad()
def init(model):
    for module in model.modules():
        if isinstance(module, Canon):
            nn.init.zeros_(module.weight)
    from tinyarch_lab.methods import freeze_unused_shell

    freeze_unused_shell(model)


def check(config):
    groups = config.option("groups")
    if type(groups) is not int or not 1 <= groups <= config.n_layers:
        raise ValueError("groups must be between one and the layer count")
