"""Zamba weight-tied shared global attention block with per-invocation LoRA adapters and concatenated projection."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.moe import DenseFFN
from tinyarch_lab.models.norms import RMSNorm
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb


def config_overrides(config):
    return {"mixer": "mamba2", "pe": "nope", "residual": "prenorm", "loop_mode": "none"}


def check(config):
    if config.residual != "prenorm" or config.loop_mode != "none":
        raise ValueError("zamba_shared_hybrid requires residual='prenorm' and loop_mode='none'")
    for k in ("share_every", "lora_rank"):
        if type(config.option(k)) is not int or config.option(k) < 1:
            raise ValueError(f"{k} must be a positive integer")


class _LoRAAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, init_std: float):
        super().__init__()
        self.a = nn.Linear(in_dim, rank, bias=False)
        self.b = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.a.weight, std=init_std)
        nn.init.normal_(self.b.weight, std=init_std * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        return self.b(self.a(x))


class _InvocationLoRAs(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, rank: int, init_std: float):
        super().__init__()
        self.q = _LoRAAdapter(d_model, n_heads * head_dim, rank, init_std)
        self.k = _LoRAAdapter(d_model, n_kv_heads * head_dim, rank, init_std)
        self.v = _LoRAAdapter(d_model, n_kv_heads * head_dim, rank, init_std)
        self.o = _LoRAAdapter(n_heads * head_dim, d_model, rank, init_std)


class ZambaSharedBlock(nn.Module):
    """Single weight-tied global attention + MLP block invoked periodically."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.concat_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_base)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = DenseFFN(config.with_updates(ffn="swiglu"))

    def forward(self, hidden: Tensor, embedded: Tensor, lora: _InvocationLoRAs) -> tuple[Tensor, Tensor]:
        b, t, _ = hidden.shape
        x_cat = self.concat_proj(torch.cat((hidden, embedded), dim=-1))
        h = self.norm1(x_cat)
        q = self.q_norm((self.q_proj(h) + lora.q(h)).reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm((self.k_proj(h) + lora.k(h)).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = (self.v_proj(h) + lora.v(h)).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary(t, device=hidden.device, dtype=q.dtype)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        pos = torch.arange(t, device=hidden.device)
        causal = pos[None, :] <= pos[:, None]
        scores = scores.masked_fill(~causal, -torch.inf)
        attn_in = (scores.softmax(dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(b, t, -1)
        x_cat = x_cat + self.out_proj(attn_in) + lora.o(attn_in)
        f_out, f_loss = self.ffn(self.norm2(x_cat))
        return hidden + x_cat + f_out, f_loss


class ZambaSharedHybridLM(ModularLM):
    def __init__(self, config):
        super().__init__(config)
        share_every = int(config.option("share_every"))
        lora_rank = int(config.option("lora_rank"))
        layers = [i for i in range(config.n_layers) if (i + 1) % share_every == 0]
        if not layers:
            layers = [config.n_layers - 1]
        self.invocation_map = {layer_idx: inv_idx for inv_idx, layer_idx in enumerate(layers)}
        self.shared_attn = ZambaSharedBlock(config)
        self.lora_adapters = nn.ModuleList(
            _InvocationLoRAs(
                config.d_model, config.n_heads, config.n_kv_heads, config.head_dim, lora_rank, config.init_std
            )
            for _ in layers
        )

    def _stack(
        self,
        embedded: Tensor,
        ids: Tensor,
        v_aug: Tensor | None,
        exec_mode: str | None,
        collect: bool,
        single_pass: bool = False,
        layer_indices: range | None = None,
        initial_bridges: dict[int, Tensor] | None = None,
        apply_backout: bool = True,
        extra_sources: list[Tensor] | None = None,
        terminal_kv_cache: Any = None,
        active_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        x = embedded
        aux = embedded.new_zeros((), dtype=torch.float32)
        states: list[Tensor] = []
        rms: list[float] = []
        telemetry: dict[str, Any] = {}
        for idx, block in enumerate(self.blocks):
            x, loss, extra = block(x, token_ids=ids, v_aug=v_aug, exec_mode=exec_mode)
            aux = aux + loss
            if isinstance(extra.get("final_state"), Tensor):
                states.append(extra["final_state"])
            if idx in self.invocation_map:
                inv_idx = self.invocation_map[idx]
                x, s_loss = self.shared_attn(x, embedded, self.lora_adapters[inv_idx])
                aux = aux + s_loss
            if collect:
                if not type(x).__name__.endswith("FakeTensor") and x.device.type != "meta":
                    rms.append(float(x.detach().float().square().mean().sqrt()))
                telemetry[f"layer_{idx}/step_0"] = {
                    **extra.get("telemetry", {}),
                    **getattr(block.ffn, "last_telemetry", {}),
                }
        return {
            "hidden": x,
            "aux": aux,
            "states": states,
            "midpoint": None,
            "rms": rms,
            "telemetry": telemetry,
            "exits": [],
            "halts": [],
        }


def init(model):
    freeze_unused_shell(model)


model = ZambaSharedHybridLM
