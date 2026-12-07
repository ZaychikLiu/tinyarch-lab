"""Dual residual streams and Loom attention from arXiv:2611.30634v2 §3.2.

The [B,T,S,Dh] matrix stream is indexed by token and slot. The per-head
memory reads mix slots within a token and the horizontal attention mixes
tokens strictly to its left. MShift also permits a causal read of the
preceding token's matrix before forming the four head-specific reads.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["LoomFormerV2", "check", "config_overrides", "init", "model"]
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.norms import _rms
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb

config_overrides = {"residual": "prenorm", "loop_mode": "none", "mixer": "gqa"}


def check(config):
    for name in ("memory_slots", "port_width"):
        option = config.option(name)
        if type(option) is not int or option < 0:
            raise ValueError(f"{name} must be a non-negative integer (0 selects the derived width)")
    if config.residual != "prenorm" or config.loop_mode != "none":
        raise ValueError("LoomFormer v2 requires the unlooped pre-norm shell")
    if config.pe not in ("rope", "nope"):
        raise ValueError("LoomFormer v2 supports RoPE and NoPE")
    if (
        config.use_hnet_chunk
        or config.canon_abcd
        or config.canon_write
        or config.use_backout
        or config.use_sps_stream
        or config.use_layer_scalar
        or config.use_resid_x0_lambdas
    ):
        raise ValueError("LoomFormer v2 owns both residual stream updates")


def strict_prefix_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Attend to j < i in [B,H,T,D] layout with a zero output at position 0."""
    pos = torch.arange(q.shape[-2], device=q.device)
    allowed = pos[None, :] < pos[:, None]
    scores = (q @ k.transpose(-2, -1)).float() * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).masked_fill(~allowed, 0.0)
    return weights.to(v.dtype) @ v


class MWrite(nn.Module):
    def __init__(self, config, slots: int, port_width: int):
        super().__init__()
        self.heads, self.slots, self.eps = config.n_heads, slots, config.norm_eps
        self.features = nn.Linear(config.d_model, port_width, bias=False)
        self.ports = nn.Linear(port_width, self.heads * slots, bias=False)
        self.gates = nn.Linear(config.d_model, self.heads, bias=False)

    def forward(self, x: Tensor, values: Tensor) -> Tensor:
        """Write [B,T,H,Dh] values into [B,T,S,Dh] by summing head outer products."""
        keys = self.ports(F.gelu(self.features(x))).unflatten(-1, (self.heads, self.slots))
        keys = _rms(keys, self.eps) * self.gates(x).sigmoid().unsqueeze(-1)
        return keys.transpose(-2, -1) @ values


class MRead(nn.Module):
    def __init__(self, config, slots: int, port_width: int, *, value: bool = False):
        super().__init__()
        self.heads, self.slots, self.eps = config.n_heads, slots, config.norm_eps
        self.ports = nn.Linear(port_width, self.heads * slots, bias=False)
        self.gates = nn.Linear(config.d_model, 2 * self.heads, bias=False)
        self.value = value
        self.static = nn.Parameter(torch.empty(self.heads, slots))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.value:
            nn.init.normal_(self.static, std=self.slots**-0.5)
        else:
            nn.init.zeros_(self.static)

    def forward(self, x: Tensor, features: Tensor, memory: Tensor) -> Tensor:
        """Read [B,T,S,Dh] memory into [B,T,H,Dh]."""
        dynamic = self.ports(features).unflatten(-1, (self.heads, self.slots))
        g_dynamic, g_static = self.gates(x).sigmoid().chunk(2, dim=-1)
        ports = _rms(dynamic, self.eps) * g_dynamic.unsqueeze(-1) + self.static.to(dynamic.dtype) * g_static.unsqueeze(
            -1
        )
        return ports @ memory


class LoomAttention(nn.Module):
    def __init__(self, config, slots: int, port_width: int, *, write: bool):
        super().__init__()
        self.heads, self.head_dim, self.eps = config.n_heads, config.head_dim, config.norm_eps
        d_model = config.d_model
        self.shift_gate = nn.Linear(d_model, slots, bias=False)
        self.read_features = nn.Linear(d_model, port_width, bias=False)
        self.query = MRead(config, slots, port_width)
        self.key = MRead(config, slots, port_width)
        self.value = MRead(config, slots, port_width, value=True)
        self.bypass = MRead(config, slots, port_width)
        # A quarter-head RoPE channel is rounded down to whole complex pairs.
        self.rope_dim = 2 * (self.head_dim // 8)
        self.rotary = (
            RotaryEmbedding(self.rope_dim, config.rope_base) if config.pe == "rope" and self.rope_dim else None
        )
        if self.rotary is not None:
            self.rope_qk = nn.Linear(d_model, 2 * self.heads * self.rope_dim, bias=False)
        self.out_proj = nn.Linear(self.heads * self.head_dim, d_model, bias=False)
        self.writer = MWrite(config, slots, port_width) if write else None
        if config.zero_init_residual:
            nn.init.zeros_(self.out_proj.weight)

    def read(self, x: Tensor, memory: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return Q, K, V and the same-token bypass in [B,H,T,*] layout."""
        previous = F.pad(memory[:, :-1], (0, 0, 0, 0, 1, 0))
        gate = self.shift_gate(x).sigmoid().unsqueeze(-1)
        shifted = gate * previous + (1.0 - gate) * memory
        shifted = _rms(shifted.flatten(-2), self.eps).reshape_as(shifted)
        features = F.gelu(self.read_features(x))
        q, k, v, bypass = (
            reader(x, features, shifted).transpose(1, 2) for reader in (self.query, self.key, self.value, self.bypass)
        )
        if self.rotary is not None:
            cos, sin = self.rotary(x.shape[1], device=x.device, dtype=q.dtype)
            side_q, side_k = self.rope_qk(x).chunk(2, dim=-1)
            side_q = side_q.unflatten(-1, (self.heads, self.rope_dim)).transpose(1, 2)
            side_k = side_k.unflatten(-1, (self.heads, self.rope_dim)).transpose(1, 2)
            q = torch.cat((apply_rotary_emb(side_q, cos, sin), q), dim=-1)
            k = torch.cat((apply_rotary_emb(side_k, cos, sin), k), dim=-1)
        return q, k, v, bypass

    def forward(self, x: Tensor, memory: Tensor) -> tuple[Tensor, Tensor | None]:
        q, k, v, bypass = self.read(x, memory)
        heads = (bypass + strict_prefix_attention(q, k, v)).transpose(1, 2)
        delta = self.writer(x, _rms(heads, self.eps)) if self.writer is not None else None
        return self.out_proj(heads.flatten(-2)), delta


class MemoryFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = max(1, config.d_ff // 2)
        self.up_gate = nn.Linear(config.d_model, 2 * width, bias=False)
        self.down = nn.Linear(width, config.n_heads * config.head_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        up, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(up * F.silu(gate))


class LoomBlock(nn.Module):
    def __init__(self, base, config, slots: int, port_width: int, *, write: bool):
        super().__init__()
        self.mixer = LoomAttention(config, slots, port_width, write=write)
        self.ffn, self.norm1, self.norm2, self.dropout = base.ffn, base.norm1, base.norm2, base.dropout
        self.head_shape = (config.n_heads, config.head_dim)
        self.ffn_writer: MWrite | None
        if write:
            self.memory_ffn = MemoryFFN(config)
            self.ffn_writer = MWrite(config, slots, port_width)
        else:
            self.ffn_writer = None

    def forward(self, x: Tensor, memory: Tensor, input_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        out, delta = self.mixer(self.norm1(x), memory)
        x = x + self.dropout(out)
        branch = self.norm2(x)
        out, aux = self.ffn(branch, token_ids=input_ids)
        if self.ffn_writer is not None:
            values = self.memory_ffn(branch).unflatten(-1, self.head_shape)
            memory = memory + delta + self.ffn_writer(branch, values)
        return x + self.dropout(out), memory, aux


class LoomFormerV2(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        slots = config.option("memory_slots") or 2 * config.n_heads
        port_width = config.option("port_width") or max(1, min(config.n_heads * slots // 2, config.d_model // 4))
        self.head_shape = (config.n_heads, config.head_dim)
        self.embedding_values = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.embedding_writer = MWrite(config, slots, port_width)
        self.blocks = nn.ModuleList(
            LoomBlock(base, config, slots, port_width, write=i < len(self.blocks) - 1)
            for i, base in enumerate(self.blocks)
        )

    def initial_memory(self, embedded: Tensor) -> Tensor:
        values = self.embedding_values(embedded).unflatten(-1, self.head_shape)
        return self.embedding_writer(embedded, values)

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
        if v_aug is not None or extra_sources is not None or terminal_kv_cache is not None:
            raise ValueError("LoomFormer v2 reads context from its own matrix memory")
        x = embedded
        memory = self.initial_memory(embedded)
        aux = x.new_zeros((), dtype=torch.float32)
        rms = []
        for block in self.blocks:
            if self._activation_checkpointing and self.training and torch.is_grad_enabled():
                x, memory, loss = checkpoint(block, x, memory, ids, use_reentrant=False)
            else:
                x, memory, loss = block(x, memory, ids)
            aux = aux + loss
            if collect:
                rms.append(x.detach().float().square().mean().sqrt())
        return {"hidden": x, "matrix_memory": memory, "aux": aux, "rms": rms, "states": [], "telemetry": {}}


model = LoomFormerV2
