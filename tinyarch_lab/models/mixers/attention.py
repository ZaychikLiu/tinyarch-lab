"""Portable dense attention, latent attention and shared-KV reference mixers."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._utils import safe_autocast_disabled
from ..config import LMConfig
from ..macro.moe import ResidualShortConv1d
from ..norms import ParamFreeRMSNorm, RMSNorm, build_norm
from ..pe import (
    DroPE,
    GRAPERotaryEmbedding,
    HCAAnchorRoPE,
    InklingRelPosBias,
    RePOEmbedding,
    RIRoPEEmbedding,
    RoPE2D,
    RotaryEmbedding,
    SelectiveRoPEEmbedding,
    apply_rotary_emb,
    build_alibi_bias,
)
from .modifiers import CausalShortConv1d, DiffAttnV2, OutputGate, _safe_float, apply_learnable_sink, apply_xsa


def _is_fake(x: Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return isinstance(x, FakeTensor) or x.device.type == "meta"


def _should_collect_telemetry(module: nn.Module, x: Tensor) -> bool:
    return x.device.type != "xla" or bool(getattr(module, "_collect_telemetry", False))


_XLA_FLASH_READY: bool | None = None


def _has_xla_flash_attention() -> bool:
    global _XLA_FLASH_READY
    if _XLA_FLASH_READY is None:
        import importlib.util

        try:
            _XLA_FLASH_READY = (
                importlib.util.find_spec("torch_xla.experimental.custom_kernel") is not None
                and importlib.util.find_spec("jax") is not None
                and callable(
                    getattr(
                        __import__("torch_xla.experimental.custom_kernel", fromlist=["flash_attention"]),
                        "flash_attention",
                        None,
                    )
                )
            )
        except (ImportError, OSError, RuntimeError, ValueError):
            _XLA_FLASH_READY = False
    return _XLA_FLASH_READY


def _build_qk_norm(config: LMConfig, dim: int) -> nn.Module:
    if getattr(config, "qk_norm_param_free", False):
        return ParamFreeRMSNorm(dim, config.norm_eps)
    norm_type = "gated_norm" if config.norm == "gatednorm" else config.norm
    return build_norm(norm_type, dim, config.norm_eps, group_size=getattr(config, "norm_group_size", 64))


def effective_swa_window(cfg: LMConfig, seq_len_s: int) -> int:
    """Resolve sliding-window span, scaling nominal >= seq_len windows at sub-context."""
    w = int(cfg.window_size)
    if getattr(cfg, "swa_scale_to_seq", False) and cfg.seq_len <= w:
        scaled = max(2, round(cfg.seq_len * min(0.5, w / 2048.0)))
        if cfg.seq_len >= 3:
            scaled = min(scaled, cfg.seq_len - 1)
        w = min(w, scaled)
    return max(1, min(w, seq_len_s))


class DynamicKVShortConv(nn.Module):
    """Static causal depthwise ShortConv plus head-shared input-conditioned dynamic lag taps in FP32."""

    def __init__(self, kv_width: int, n_kv_heads: int, cond_width: int, kernel_size: int = 4) -> None:
        super().__init__()
        if min(kv_width, n_kv_heads, cond_width, kernel_size) < 1 or kv_width % n_kv_heads:
            raise ValueError("DynamicKVShortConv dimensions must be positive and divisible by n_kv_heads")
        self.kv_width = kv_width
        self.n_kv_heads = n_kv_heads
        self.head_dim = kv_width // n_kv_heads
        self.kernel_size = kernel_size
        self.static_conv = ResidualShortConv1d(kv_width, kernel_size)
        self.dyn_proj = nn.Linear(cond_width, n_kv_heads * kernel_size, bias=False)
        nn.init.zeros_(self.dyn_proj.weight)
        self.dyn_proj.weight._tinyarch_role = "router"

    def forward(self, z: Tensor, cond: Tensor | None = None) -> Tensor:
        b, t, _ = z.shape
        static_out = self.static_conv(z)
        cond_in = z if cond is None else cond
        taps = self.dyn_proj(cond_in).reshape(b, t, self.n_kv_heads, self.kernel_size)
        with safe_autocast_disabled(z.device.type):
            z_heads = z.float().reshape(b, t, self.n_kv_heads, self.head_dim)
            history = F.pad(z_heads, (0, 0, 0, 0, self.kernel_size - 1, 0))
            dyn_out = torch.zeros_like(z_heads, dtype=torch.float32)
            for lag in range(self.kernel_size):
                start = self.kernel_size - 1 - lag
                dyn_out = dyn_out + taps[:, :, :, lag : lag + 1].float() * history[:, start : start + t]
        return static_out + dyn_out.reshape(b, t, self.kv_width).to(z.dtype)


def flashbias_absorb(q: Tensor, k: Tensor, u: Tensor, v: Tensor, scale: float):
    """Return Q', K' with Q'K'^T = scale QK^T + UV^T (no bias matrix).

    The caller must use unit score scale on the augmented dot product.
    """
    if scale < 0:
        raise ValueError("score scale must be nonnegative")
    root = math.sqrt(scale)
    return torch.cat((q * root, u), -1), torch.cat((k * root, v), -1)


def _entmax_bisect(scores: Tensor, mask: Tensor, alpha: float) -> Tensor:
    """Alpha-entmax threshold solved by fixed bisection, including exact zeros."""
    if not 1 < alpha <= 2:
        raise ValueError("entmax_alpha must be in (1, 2]")
    z = (alpha - 1) * scores
    z = z.masked_fill(~mask, -torch.inf)
    hi = z.amax(-1, keepdim=True)
    lo = hi - 1
    for _ in range(50):
        mid = (lo + hi) * 0.5
        mass = (z - mid).clamp_min(0).pow(1 / (alpha - 1)).sum(-1, keepdim=True)
        lo, hi = torch.where(mass > 1, mid, lo), torch.where(mass > 1, hi, mid)
    p = (z - (lo + hi) * 0.5).clamp_min(0).pow(1 / (alpha - 1))
    return p / p.sum(-1, keepdim=True).clamp_min(1e-20)


class _Entmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask, alpha):
        p = _entmax_bisect(scores, mask, alpha)
        ctx.save_for_backward(p)
        ctx.alpha = alpha
        return p

    @staticmethod
    def backward(ctx, grad):
        (p,) = ctx.saved_tensors
        support = torch.where(p > 0, p.clamp_min(1e-30).pow(2 - ctx.alpha), 0)
        mean = (grad * support).sum(-1, keepdim=True) / support.sum(-1, keepdim=True).clamp_min(1e-20)
        return support * (grad - mean), None, None


def _entmax(scores, mask, alpha):
    return _Entmax.apply(scores, mask, alpha)


def _heads(x: Tensor, n_heads: int) -> Tensor:
    return x.reshape(x.shape[0], x.shape[1], n_heads, -1).transpose(1, 2)


def _expand_heads(x: Tensor, heads: int) -> Tensor:
    if heads % x.shape[1]:
        raise ValueError("KV head count must divide query head count")
    return x.repeat_interleave(heads // x.shape[1], dim=1)


def _value_like(value: Tensor, target: Tensor) -> Tensor:
    """Accept either projected BH TD values or flattened BTD memory values."""
    if value.ndim == 3:
        value = _heads(value, target.shape[1])
    if value.shape[1] != target.shape[1]:
        value = _expand_heads(value, target.shape[1])
    if value.shape != target.shape:
        raise ValueError(f"Value shape {value.shape} does not match {target.shape}")
    return value


def _has_value_embed(config: LMConfig, layer_idx: int) -> bool:
    if not config.use_value_embed:
        return False
    if getattr(config, "value_embed_pattern", "all") == "all":
        return True
    if config.n_layers >= 6:
        return layer_idx < 3 or layer_idx >= config.n_layers - 3
    return layer_idx == 0 or layer_idx == config.n_layers - 1


def _param_dtype(layer: nn.Module) -> torch.dtype:
    for param in layer.parameters():
        return param.dtype
    return torch.float32


def _is_global_layer(config: LMConfig, layer_idx: int, mixer_type: str) -> bool:
    if mixer_type in ("swa", "chunk_attn"):
        return False
    if not config.layer_mixers and config.hybrid_global_every > 0:
        return (layer_idx + 1) % config.hybrid_global_every == 0
    return True


def _effective_rope_base(config: LMConfig, layer_idx: int, mixer_type: str) -> float:
    global_base = getattr(config, "hybrid_global_rope_base", 0.0)
    if global_base > 0 and _is_global_layer(config, layer_idx, mixer_type):
        return float(global_base)
    return float(config.rope_base)


_NON_STD_KV_MIXERS = frozenset(
    {
        "lfm2_conv",
        "mla",
        "tpa",
        "hymba",
        "yoco",
        "yoco_pp",
        "hysparse2",
        "kv_mirror",
    }
)


def _is_kv_producer(config: LMConfig, idx: int) -> bool:
    from .linear import LINEAR_MIXER_TYPES

    resolved = config.resolved_layer_mixers()
    if idx < 0 or idx >= len(resolved):
        return False
    kind = resolved[idx]
    return kind not in _NON_STD_KV_MIXERS and kind not in LINEAR_MIXER_TYPES


def _kv_share_producer_idx(config: LMConfig, layer_idx: int) -> int | None:
    kv_share_mode = getattr(config, "kv_share_mode", "none")
    tail_layers = max(0, int(getattr(config, "kv_share_tail_layers", 0) or 0))
    n = config.n_layers
    tail_cutoff = max(1, n - tail_layers) if tail_layers > 0 else n
    in_tail = (tail_layers == 0) or (layer_idx >= tail_cutoff)
    if kv_share_mode == "cla" and layer_idx % 2 == 1 and layer_idx > 0 and in_tail:
        return layer_idx - 1
    if kv_share_mode == "ced":
        ced_cutoff = max(1, n - tail_layers) if tail_layers > 0 else max(1, n // 2)
        if layer_idx >= ced_cutoff:
            return ced_cutoff - 1
    if kv_share_mode == "none" and tail_layers > 0 and layer_idx >= tail_cutoff:
        return tail_cutoff - 1
    return None


def _attn_softcap(cfg: LMConfig) -> float:
    softcap = getattr(cfg, "attn_logit_softcap", None)
    return float(cfg.logit_softcap if softcap is None else softcap)


def _apply_softcap(scores: Tensor, cfg: LMConfig) -> Tensor:
    cap = _attn_softcap(cfg)
    if cap <= 0:
        return scores
    if getattr(cfg, "softcap_mode", "tanh") == "isru":
        return cap * scores * torch.rsqrt(scores.square() + cap * cap)
    return cap * torch.tanh(scores / cap)


def _rope(config: LMConfig, dim: int, pe_type: str, rope_base: float | None = None):
    if pe_type in ("nope", "alibi"):
        return None
    base = float(config.rope_base if rope_base is None else rope_base)
    if pe_type == "pope":
        from ..pe import PoPEEmbedding

        return PoPEEmbedding(dim, base=base)
    if pe_type == "half_truncated_rope":
        return RotaryEmbedding(
            dim, base=base, yarn_scale=config.yarn_scale, half_truncated=True, reference_length=config.seq_len
        )
    if pe_type == "rope_2d":
        return RoPE2D(dim, base=base, grid_width=max(1, config.window_size))
    if pe_type == "grape":
        return GRAPERotaryEmbedding(dim, base=base)
    if pe_type == "drope":
        return DroPE(dim, config.drope_drop_step, base=base, reference_length=config.seq_len)
    if pe_type == "rirope":
        return RIRoPEEmbedding(dim, base=base)
    if pe_type == "hca_anchor":
        return HCAAnchorRoPE(
            dim,
            base=base,
            anchor_stride=max(1, int(getattr(config, "sparse_block_size", 16))),
            rotate_output=bool(getattr(config, "use_qkvo_rope", False)),
        )
    if pe_type == "repo":
        return RePOEmbedding(dim, base=base)
    if pe_type == "selective_rope":
        return SelectiveRoPEEmbedding(dim, n_heads=config.n_heads, base=base)
    return RotaryEmbedding(
        dim,
        base=base,
        yarn_scale=config.yarn_scale if pe_type == "yarn" else 1.0,
        partial_ratio=config.partial_rope_ratio if pe_type == "partial_rope" else 1.0,
        fope=pe_type == "fope",
        reference_length=config.seq_len,
    )


def _apply_position(rotary, q, k, shared=False):
    if rotary is None:
        return q, k
    if isinstance(rotary, GRAPERotaryEmbedding):
        return rotary(q, offset=k.shape[-2] - q.shape[-2]), k if shared else rotary(k)
    if isinstance(rotary, (HCAAnchorRoPE, RePOEmbedding, SelectiveRoPEEmbedding)):
        return rotary.apply_qk(q, k, shared=shared)
    if type(rotary).__name__ == "PoPEEmbedding":
        return rotary(q, k, offset=0, q_only=shared)
    cos, sin = rotary(k.shape[-2], device=q.device, dtype=q.dtype)
    return (
        apply_rotary_emb(q, cos[-q.shape[-2] :], sin[-q.shape[-2] :]),
        k if shared else apply_rotary_emb(k, cos, sin),
    )


def _apply_attn_temp(
    q: Tensor, k_len: int, config: LMConfig, pe_type: str, ssmax_scale: nn.Parameter | None = None
) -> Tensor:
    mode = getattr(config, "attn_temp_mode", "none")
    if mode == "none":
        return q
    t = q.shape[-2]
    if mode == "irope":
        if pe_type != "nope":
            return q
        pos = torch.arange(t, device=q.device, dtype=torch.float32) + (k_len - t)
        floor = float(getattr(config, "attn_temp_floor", 8192.0))
        scale = float(getattr(config, "attn_temp_scale", 0.1))
        factor = 1.0 + scale * torch.log(torch.floor(pos / floor) + 1.0)
        return q * factor[None, None, :, None].to(q.dtype)
    if mode == "ssmax":
        if ssmax_scale is None:
            return q
        pos = torch.arange(t, device=q.device, dtype=torch.float32) + (k_len - t)
        s = ssmax_scale.float()
        if s.numel() != q.shape[1]:
            s = s.repeat_interleave(q.shape[1] // s.numel())
        factor = s[None, :, None, None] * torch.log(pos + 2.0)[None, None, :, None]
        return q * factor.to(q.dtype)
    if mode == "yarn_mscale":
        mscale = 0.1 * math.log(max(1.0, float(config.yarn_scale))) + 1.0
        return q * mscale
    raise ValueError(f"Unknown attn_temp_mode: {mode}")


class StandardAttentionMixer(nn.Module):
    """Explicit FP32 attention and portable mechanism-level variants.

    CSA2 routes completed compressed blocks; KSA reads all completed summaries;
    Maglev adds evicted-block memory to a sliding window; NHA combines causal
    normalized slots with local attention. Orthros uses a preceding-token cache
    when no shared temporal cache is supplied. These are reference mechanisms,
    not upstream checkpoint-compatible reproductions or optimized kernels.
    """

    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str, pe_type: str, *, use_flashbias: bool = False):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.mixer_type, self.pe_type = mixer_type, pe_type
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        self.use_flashbias = bool(
            use_flashbias or getattr(config, "use_flashbias", False) or mixer_type == "flash_bias"
        )
        self.loom_drop_qkv_proj = bool(getattr(config, "loom_drop_qkv_proj", False))
        if getattr(config, "paired_heads", False) and self.n_heads % 2:
            raise ValueError("Paired-head attention requires an even number of heads")
        if mixer_type == "lfm2_conv":
            self.conv_in = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.short_conv = CausalShortConv1d(config.d_model, config.conv_kernel_size)
            self.conv_out = nn.Linear(config.d_model, config.d_model, bias=False)
            self.rotary = None
            self.last_telemetry: dict[str, Any] = {}
            return
        self.n_kv_heads = (
            1 if mixer_type == "mqa" else config.n_heads if mixer_type in ("mha", "gva") else config.n_kv_heads
        )
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")
        self.diff_mode = getattr(config, "diff_attn_v2_mode", "split_gn")
        self.query_heads = self.n_heads * (2 if config.use_diff_attn_v2 and self.diff_mode == "published" else 1)
        self.q_proj = (
            None if self.loom_drop_qkv_proj else nn.Linear(config.d_model, self.query_heads * self.head_dim, bias=False)
        )
        producer_idx = _kv_share_producer_idx(config, layer_idx)
        self.is_shared_kv_consumer = (
            mixer_type in {"gqa", "mha", "mqa", "swa", "chunk_attn", "fox"}
            and not getattr(config, "kv_mirror", False)
            and producer_idx is not None
            and _is_kv_producer(config, producer_idx)
        )
        self.uses_kv_mirror = (mixer_type == "kv_mirror") or (
            bool(getattr(config, "kv_mirror", False))
            and not self.is_shared_kv_consumer
            and mixer_type not in _NON_STD_KV_MIXERS
        )
        self.conv_on_attn_kv = bool(getattr(config, "conv_on_attn_kv", False))
        self.conv_on_attn_out = bool(getattr(config, "conv_on_attn_out", False))
        self.q_scale = float(getattr(config, "q_scale", 1.0))
        if self.is_shared_kv_consumer:
            self.k_proj = None
            self.v_proj = None
            self.k_conv = nn.Identity()
            self.v_conv = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()
        else:
            self.v_proj = (
                None
                if (mixer_type == "mova" or self.loom_drop_qkv_proj)
                else nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
            )
            # kv_equal ties the content projection; positional K rotation and key
            # normalization remain separate from the value representation.
            kv_equal = getattr(config, "kv_equal", False) or (
                getattr(config, "kv_equal_global_only", False) and _is_global_layer(config, layer_idx, mixer_type)
            )
            self.k_proj = (
                None
                if (mixer_type == "gva" or kv_equal or self.loom_drop_qkv_proj)
                else nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
            )
            if mixer_type == "gva":
                self.v_to_k = nn.Parameter(torch.eye(self.head_dim).repeat(self.n_heads, 1, 1))
            if self.conv_on_attn_kv and config.use_short_conv and mixer_type != "mova":
                kv_width = self.n_kv_heads * self.head_dim
                if getattr(config, "use_dynamic_short_conv", False):
                    self.k_conv = (
                        DynamicKVShortConv(kv_width, self.n_kv_heads, config.d_model, config.conv_kernel_size)
                        if config.conv_on_k
                        else nn.Identity()
                    )
                    self.v_conv = (
                        DynamicKVShortConv(kv_width, self.n_kv_heads, config.d_model, config.conv_kernel_size)
                        if config.conv_on_v
                        else nn.Identity()
                    )
                else:
                    self.k_conv = (
                        ResidualShortConv1d(kv_width, config.conv_kernel_size) if config.conv_on_k else nn.Identity()
                    )
                    self.v_conv = (
                        ResidualShortConv1d(kv_width, config.conv_kernel_size) if config.conv_on_v else nn.Identity()
                    )
            else:
                self.k_conv = nn.Identity()
                self.v_conv = nn.Identity()
            self.k_norm = (
                _build_qk_norm(config, self.head_dim)
                if config.qk_norm or config.key_norm_only or mixer_type == "gva"
                else nn.Identity()
            )
            self.v_norm = _build_qk_norm(config, self.head_dim) if config.v_norm else nn.Identity()
        self.q_norm = (
            _build_qk_norm(config, self.head_dim) if config.qk_norm and not config.key_norm_only else nn.Identity()
        )
        self.r_proj = (
            nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False) if mixer_type == "parallax" else None
        )
        if getattr(config, "talking_heads", False):
            self.talking_pre = nn.Parameter(torch.eye(self.n_heads))
            self.talking_post = nn.Parameter(torch.eye(self.n_heads))
            self.talking_pre._tinyarch_role = "gate_1d"
            self.talking_post._tinyarch_role = "gate_1d"
        else:
            self.talking_pre = None
            self.talking_post = None
        if getattr(config, "attn_temp_mode", "none") == "ssmax":
            self.ssmax_scale = nn.Parameter(
                torch.full((self.n_heads,), float(getattr(config, "attn_temp_scale", 0.1)), dtype=torch.float32)
            )
            self.ssmax_scale._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("ssmax_scale", None)
        self.rotary = _rope(
            config, self.head_dim, pe_type, rope_base=_effective_rope_base(config, layer_idx, mixer_type)
        )
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.attn_out_conv = (
            ResidualShortConv1d(config.d_model, config.conv_kernel_size) if self.conv_on_attn_out else None
        )
        self.output_gate = OutputGate(config.d_model, self.n_heads, self.head_dim, config.output_gate)
        if getattr(config, "attn_head_gate_zero_init", False) and self.output_gate.proj is not None:
            nn.init.zeros_(self.output_gate.proj.weight)
            if self.output_gate.proj.bias is not None:
                nn.init.zeros_(self.output_gate.proj.bias)
        self.value_mix_logit = nn.Parameter(torch.zeros(())) if config.residual == "value_residual" else None
        self.sink_bias = nn.Parameter(torch.zeros(self.n_heads)) if config.learnable_sink else None
        self.sink_proj = (
            nn.Linear(config.d_model, self.n_heads, bias=True) if getattr(config, "dynamic_sink", False) else None
        )
        if self.sink_proj is not None:
            self.sink_proj.weight._tinyarch_role = "router"
            self.sink_proj.bias._tinyarch_role = "router"
        if self.use_flashbias:
            self.flashbias_rank = max(1, min(int(getattr(config, "tpa_rank", 4)), self.head_dim))
            self.flashbias_u = nn.Linear(config.d_model, self.n_heads * self.flashbias_rank, bias=False)
            self.flashbias_v = nn.Linear(config.d_model, self.n_heads * self.flashbias_rank, bias=False)
        else:
            self.flashbias_rank = 0
            self.flashbias_u = None
            self.flashbias_v = None
        self.forget_proj = nn.Linear(config.d_model, self.n_heads) if mixer_type == "fox" else None
        self.q2_proj = (
            nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False) if config.use_softdelta else None
        )
        self.delta_logit = nn.Parameter(torch.zeros(self.n_heads)) if config.use_softdelta else None
        self.value_embed = (
            nn.Embedding(config.vocab_size, self.n_kv_heads * self.head_dim)
            if _has_value_embed(config, layer_idx)
            else None
        )
        if self.value_embed is not None:
            nn.init.normal_(self.value_embed.weight, mean=0.0, std=config.init_std)
        self.ve_canon = (
            ResidualShortConv1d(self.n_kv_heads * self.head_dim, config.conv_kernel_size)
            if getattr(config, "canon_ve", False) and self.value_embed is not None
            else None
        )
        self.inkling = (
            InklingRelPosBias(
                config.d_model,
                self.n_heads,
                d_rel=getattr(config, "inkling_d_rel", 16),
                rel_extent=getattr(config, "inkling_rel_extent", 128),
                scale_by_sqrt_d=getattr(config, "inkling_scale_by_sqrt_d", False),
            )
            if mixer_type == "inkling_rel"
            else None
        )
        self.diff_attn = (
            DiffAttnV2(
                self.head_dim,
                mode=self.diff_mode,
                d_model=config.d_model if self.diff_mode == "published" else None,
                n_heads=self.n_heads if self.diff_mode == "published" else None,
            )
            if config.use_diff_attn_v2
            else None
        )
        self.wall_gate = nn.Linear(config.d_model, self.n_heads * self.head_dim) if mixer_type == "wall_attn" else None
        if mixer_type == "multimax":
            self.multimax_slopes = nn.Parameter(torch.zeros(3))
            self.multimax_bounds = nn.Parameter(torch.tensor([-1.0, 1.0]))
        if mixer_type == "fix":
            self.fine_forget = nn.Linear(config.d_model, self.n_heads * self.head_dim)
            self.post_norm = RMSNorm(self.head_dim, config.norm_eps)
        if mixer_type == "gau_relu2":
            self.gau_gate = nn.Linear(config.d_model, self.n_heads * self.head_dim)
        if mixer_type == "mova":
            self.value_experts = nn.ModuleList(
                [
                    nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
                    for _ in range(config.moe_num_experts)
                ]
            )
            self.value_router = nn.Linear(config.d_model, config.moe_num_experts, bias=False)
        if mixer_type in {"csa2", "ksa", "maglev", "nha"}:
            self.branch_gate = nn.Linear(config.d_model, self.n_heads)
        if mixer_type == "nha":
            self.slot_proj = nn.Linear(config.d_model, self.n_kv_heads * config.gsa_num_slots)
        self.last_telemetry = {}

    def set_step(self, step: int) -> None:
        if isinstance(self.rotary, DroPE):
            self.rotary.set_step(step)

    def _is_pko_active(self) -> bool:
        if not getattr(self.config, "use_pko", False):
            return False
        mod = max(1, int(getattr(self.config, "pko_long_layer_mod", 4)))
        return (self.layer_idx % mod == mod - 1) or (self.layer_idx == self.config.n_layers - 1)

    def _finalize_qkv(
        self, q: Tensor, k: Tensor, v: Tensor, *, has_shared_kv: bool = False
    ) -> tuple[Tensor, Tensor, Tensor]:
        q, k = _apply_position(self.rotary, q, k, has_shared_kv)
        if self.q_scale != 1.0:
            q = q * self.q_scale
        q = _apply_attn_temp(q, k.shape[-2], self.config, self.pe_type, self.ssmax_scale)
        if (getattr(self.config, "key_offset", False) or self._is_pko_active()) and not has_shared_kv:
            rotary_dim = getattr(self.rotary, "rotary_dim", self.head_dim) if self.rotary is not None else self.head_dim
            split = rotary_dim if 0 < rotary_dim < self.head_dim else (self.head_dim // 2)
            k_tail_shifted = F.pad(k[..., :-1, split:], (0, 0, 1, 0))
            k = torch.cat((k[..., :split], k_tail_shifted), dim=-1)
        return q, k, v

    @staticmethod
    def _slice_proj(x: Tensor, target_dim: int) -> Tensor:
        if x.shape[-1] >= target_dim:
            return x[..., :target_dim]
        reps = (target_dim + x.shape[-1] - 1) // x.shape[-1]
        return x.repeat(*([1] * (x.ndim - 1)), reps)[..., :target_dim]

    def _project(self, x: Tensor, shared_kv=None, *, k_in: Tensor | None = None, v_in: Tensor | None = None):
        q_raw = self._slice_proj(x, self.query_heads * self.head_dim) if self.q_proj is None else self.q_proj(x)
        q = self.q_norm(_heads(q_raw, self.query_heads))
        source = x
        if self.uses_kv_mirror and isinstance(shared_kv, dict) and "kv_mirror_h" in shared_kv:
            source = shared_kv["kv_mirror_h"]
            shared_kv = None
        if self.mixer_type == "orthros":
            if shared_kv is not None:
                if shared_kv[0].shape[-2] != x.shape[1]:
                    raise NotImplementedError("orthros does not support t != s incremental decode")
            else:
                # Temporal encoder cache: only the preceding hidden state is visible.
                source = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)
        if self.mixer_type == "gva":
            # K = KeyNorm(V) W^T; move W to the query to avoid a K projection.
            q = torch.einsum("bhti,hij->bhtj", q, self.v_to_k.repeat_interleave(self.query_heads // self.n_heads, 0))
        if self.is_shared_kv_consumer and shared_kv is None:
            raise ValueError(f"Shared KV consumer layer {self.layer_idx} requires shared_kv")
        k_source = source if k_in is None else k_in
        v_source = source if v_in is None else v_in
        if shared_kv is None:
            if self.mixer_type == "mova":
                with safe_autocast_disabled(k_source.device.type):
                    logits = F.linear(v_source.float(), self.value_router.weight.float())
                    top = logits.topk(min(self.config.moe_top_k, len(self.value_experts)), -1).indices
                    route = logits.masked_fill(
                        ~torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top, True), -torch.inf
                    ).softmax(-1)
                values = torch.stack([expert(v_source) for expert in self.value_experts], -2)
                v = self.v_norm(_heads((values.float() * route[..., None]).sum(-2).to(x.dtype), self.n_kv_heads))
                k = self.k_norm(v if self.k_proj is None else _heads(self.k_proj(k_source), self.n_kv_heads))
            else:
                v_raw = (
                    self._slice_proj(v_source, self.n_kv_heads * self.head_dim)
                    if self.v_proj is None
                    else self.v_proj(v_source)
                )
                v_conv = (
                    self.v_conv(v_raw, cond=v_source)
                    if isinstance(self.v_conv, DynamicKVShortConv)
                    else self.v_conv(v_raw)
                )
                v = self.v_norm(_heads(v_conv, self.n_kv_heads))
                if self.loom_drop_qkv_proj:
                    k_raw = self._slice_proj(k_source, self.n_kv_heads * self.head_dim)
                    k_conv = (
                        self.k_conv(k_raw, cond=k_source)
                        if isinstance(self.k_conv, DynamicKVShortConv)
                        else self.k_conv(k_raw)
                    )
                    k = self.k_norm(_heads(k_conv, self.n_kv_heads))
                elif self.k_proj is None:
                    k_src_raw = self.v_proj(k_source) if (k_in is not None and self.v_proj is not None) else v_raw
                    if isinstance(self.k_conv, nn.Identity) and k_in is None:
                        k = self.k_norm(v)
                    else:
                        k_conv = (
                            self.k_conv(k_src_raw, cond=k_source)
                            if isinstance(self.k_conv, DynamicKVShortConv)
                            else self.k_conv(k_src_raw)
                        )
                        k = self.k_norm(_heads(k_conv, self.n_kv_heads))
                else:
                    k_raw = self.k_proj(k_source)
                    k_conv = (
                        self.k_conv(k_raw, cond=k_source)
                        if isinstance(self.k_conv, DynamicKVShortConv)
                        else self.k_conv(k_raw)
                    )
                    k = self.k_norm(_heads(k_conv, self.n_kv_heads))
        else:
            k, v = shared_kv
        return self._finalize_qkv(q, k, v, has_shared_kv=shared_kv is not None)

    def _summary_attention(self, x, q, k, v, scores, causal):
        """Dense reference for compressed history and independent local softmax.

        Only completed blocks are summarized. NHA instead maintains causal
        normalized slots. These mechanisms do not emulate upstream kernels or
        cross-layer CSA2 index reuse.
        """
        b, h, t, d = q.shape
        s = k.shape[-2]
        if t != s:
            raise NotImplementedError("Summary references require aligned full sequences")
        pos = torch.arange(t, device=x.device)
        w = effective_swa_window(self.config, s)
        local = causal & (pos[None, :] > pos[:, None] - w)
        local_probs = scores.masked_fill(~local, -torch.inf).softmax(-1)
        local_out = local_probs @ v
        with torch.no_grad():
            self._summary_entropy = -(local_probs * local_probs.clamp_min(1e-30).log()).sum(-1).mean()
        if self.mixer_type == "nha":
            slots = self.config.gsa_num_slots
            assignment = F.linear(x.float(), self.slot_proj.weight.float(), self.slot_proj.bias.float())
            assignment = assignment.reshape(b, t, self.n_kv_heads, slots).transpose(1, 2).softmax(-1)
            assignment = _expand_heads(assignment, h)
            mass = assignment.cumsum(-2, dtype=torch.float32).clamp_min(1e-6)
            sk = (assignment[..., None] * k.unsqueeze(-2)).cumsum(2, dtype=torch.float32) / mass[..., None]
            sv = (assignment[..., None] * v.unsqueeze(-2)).cumsum(2, dtype=torch.float32) / mass[..., None]
            p = (q.unsqueeze(-2) * sk).sum(-1).div(math.sqrt(d)).softmax(-1)
            memory_out = (p.unsqueeze(-1) * sv).sum(-2)
        else:
            block = max(1, self.config.sparse_block_size)
            count = (t + block - 1) // block
            padding = count * block - t

            def pool(z):
                padded = F.pad(z, (0, 0, 0, padding))
                return padded.reshape(b, h, count, block, d).mean(-2)

            sk, sv = pool(k), pool(v)
            ends = (torch.arange(count, device=x.device) + 1) * block - 1
            valid = ends[None, :] <= pos[:, None]
            if self.mixer_type == "maglev":
                valid = valid & (ends[None, :] <= pos[:, None] - w)
            logits = q @ sk.transpose(-1, -2) / math.sqrt(d)
            logits = logits.masked_fill(~valid, -torch.inf)
            if self.mixer_type == "csa2":
                from .sparse import effective_sparse_topk

                indices = logits.topk(effective_sparse_topk(self.config, count, block_size=block), -1).indices
                chosen = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, indices, True)
                valid = valid & chosen
            present = valid.any(-1, keepdim=True)
            logits = torch.where(present, logits.masked_fill(~valid, -torch.inf), torch.zeros_like(logits))
            p = logits.softmax(-1) * valid
            memory_out = p @ sv
        gate = (
            F.linear(x.float(), self.branch_gate.weight.float(), self.branch_gate.bias.float())
            .transpose(1, 2)
            .sigmoid()
            .unsqueeze(-1)
        )
        return local_out * (1 - gate) + memory_out * gate

    def _attend_paired(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor):
        """Adjacent heads share attention over both heads of each causal token."""
        cfg = self.config
        b, h, t, d = q.shape
        if h != self.n_heads or k.shape != q.shape or v.shape != q.shape:
            raise ValueError("Paired-head attention requires matching expanded Q/K/V shapes")
        pairs = h // 2

        def interleave(z):
            return z.reshape(b, pairs, 2, t, d).transpose(2, 3).reshape(b, pairs, 2 * t, d)

        with safe_autocast_disabled(x.device.type):
            qp, kp, vp = (interleave(z.float()) for z in (q, k, v))
            scores = qp @ kp.transpose(-1, -2) / math.sqrt(d)
            token = torch.arange(2 * t, device=q.device) // 2
            distance = token[:, None] - token[None, :]
            mask = distance >= 0
            if self.mixer_type == "swa":
                w = effective_swa_window(cfg, t)
                mask = mask & (distance < w)
            elif self.mixer_type == "chunk_attn":
                w = max(1, min(int(cfg.window_size), t))
                mask = mask & ((token[:, None] // w) == (token[None, :] // w))
            scores = _apply_softcap(scores, cfg).masked_fill(~mask, -torch.inf)
            probs = scores.softmax(-1)
            out_p = F.dropout(probs, cfg.dropout, self.training) @ vp
            out = out_p.reshape(b, pairs, t, 2, d).transpose(2, 3).reshape(b, h, t, d)
            if cfg.use_xsa:
                out = apply_xsa(out, v.float())
            with torch.no_grad():
                if _should_collect_telemetry(self, x):
                    self.last_telemetry = {
                        "max_attn_logit": _safe_float(scores.max()),
                        "attn_entropy": _safe_float(-(probs * probs.clamp_min(1e-30).log()).sum(-1).mean()),
                        "qk_norm_rms": _safe_float(
                            ((q.float().square().mean() + k.float().square().mean()) / 2).sqrt()
                        ),
                    }
                else:
                    self.last_telemetry = {}
        return out.to(x.dtype)

    def _attend(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor, r: Tensor | None = None):
        cfg = self.config
        t, s = q.shape[-2], k.shape[-2]
        if t > s:
            raise ValueError("Query length cannot exceed key/value length")
        kv_quant = getattr(cfg, "kv_quant_mode", "none")
        if kv_quant != "none" and not _is_fake(k):
            from ...optim.precision import quantize_kv_cache

            if k.shape[:-1] == v.shape[:-1]:
                kq, vq = quantize_kv_cache(k, v, kv_quant, group_size=min(16, s))
            else:
                kq = quantize_kv_cache(k, kv_quant, group_size=min(16, s))
                _, vq = quantize_kv_cache(v, v, kv_quant, group_size=min(16, s))
            k = k + (kq - k).detach()
            v = v + (vq - v).detach()
        k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
        if t != s and (getattr(cfg, "key_offset", False) or self._is_pko_active()):
            raise NotImplementedError("key_offset and PKO do not support un-cached t != s incremental decode")
        if getattr(cfg, "paired_heads", False):
            if self.n_heads % 2:
                raise ValueError("Paired-head attention requires an even number of heads")
            if t != s:
                raise NotImplementedError("Paired-head attention does not support t != s incremental decode")
            return self._attend_paired(x, q, k, v)
        can_use_sdpa = (
            self.mixer_type in {"mha", "gqa", "mqa", "swa", "chunk_attn"}
            and self.pe_type != "alibi"
            and self.inkling is None
            and not cfg.learnable_sink
            and not getattr(cfg, "dynamic_sink", False)
            and not getattr(cfg, "continuous_softmax", False)
            and getattr(cfg, "attn_beta_max_scale", 1.0) == 1.0
            and not self.use_flashbias
            and not cfg.use_softdelta
            and not cfg.use_diff_attn_v2
            and _attn_softcap(cfg) == 0
            and kv_quant == "none"
            and not getattr(cfg, "paired_heads", False)
            and not getattr(cfg, "talking_heads", False)
        )
        standard_non_xla = (
            can_use_sdpa
            and self.mixer_type in {"mha", "gqa", "mqa"}
            and t == s
            and not cfg.use_xsa
            and cfg.output_gate == "none"
            and cfg.backend not in {"reference", "reference_cpu", "eager"}
        )
        use_xla_sdpa = (
            x.device.type == "xla"
            and not _is_fake(x)
            and can_use_sdpa
            and cfg.backend not in {"reference_cpu", "eager"}
            and not getattr(self, "_collect_telemetry", False)
        )
        if standard_non_xla or use_xla_sdpa:
            dropout_p = cfg.dropout if self.training else 0.0
            k_sdpa = k.to(q.dtype) if k.dtype != q.dtype else k
            v_sdpa = v.to(q.dtype) if v.dtype != q.dtype else v
            if (
                x.device.type == "xla"
                and dropout_p == 0.0
                and t == s
                and self.mixer_type in {"mha", "gqa", "mqa"}
                and t >= 128
                and q.shape[-1] >= 64
                and q.shape[-1] % 64 == 0
                and _has_xla_flash_attention()
            ):
                from ...backends.tpu_kernels import tpu_splash_attention

                out = tpu_splash_attention(q, k_sdpa, v_sdpa, causal=True)
            elif self.mixer_type in {"mha", "gqa", "mqa"} and t == s:
                out = F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, dropout_p=dropout_p, is_causal=True)
            else:
                row = torch.arange(t, device=x.device) + s - t
                col = torch.arange(s, device=x.device)
                mask = col[None, :] <= row[:, None]
                if self.mixer_type == "swa":
                    w = effective_swa_window(cfg, s)
                    mask = mask & (col[None, :] > row[:, None] - w)
                elif self.mixer_type == "chunk_attn":
                    w = max(1, min(int(cfg.window_size), s))
                    mask = mask & ((col[None, :] // w) == (row[:, None] // w))
                out = F.scaled_dot_product_attention(
                    q, k_sdpa, v_sdpa, attn_mask=mask, dropout_p=dropout_p, is_causal=False
                )
            if cfg.use_xsa:
                out = apply_xsa(out, v[..., -t:, :].float())
            # Full score diagnostics would defeat the fused kernel's memory use.
            self.last_telemetry = {}
            return out.to(x.dtype)
        # Autocast must not silently downcast attention scores or gate cumsums.
        with safe_autocast_disabled(x.device.type):
            score_q = (
                q.reshape(q.shape[0], self.n_heads, 2, q.shape[2], q.shape[3])[:, :, 0]
                if self.query_heads != self.n_heads
                else q
            )
            if self.use_flashbias and self.wall_gate is None:
                if t != s:
                    raise NotImplementedError("FlashBias attention requires full sequence")
                u_fb = _heads(self.flashbias_u(x), self.n_heads)
                v_fb = _heads(self.flashbias_v(x), self.n_heads)
                q_aug, k_aug = flashbias_absorb(
                    score_q.float(),
                    k.float(),
                    u_fb.float(),
                    v_fb.float(),
                    scale=1.0 / math.sqrt(self.head_dim),
                )
                scores = q_aug @ k_aug.transpose(-1, -2)
            else:
                scores = (
                    score_q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
                    if self.wall_gate is None
                    else None
                )
            row = torch.arange(t, device=x.device) + s - t
            col = torch.arange(s, device=x.device)
            mask = col[None, :] <= row[:, None]
            if self.mixer_type == "swa":
                w = effective_swa_window(cfg, s)
                mask = mask & (col[None, :] > row[:, None] - w)
            elif self.mixer_type == "chunk_attn":
                w = max(1, min(int(cfg.window_size), s))
                mask = mask & ((col[None, :] // w) == (row[:, None] // w))
            if self.forget_proj is not None:
                log_f = F.logsigmoid(
                    F.linear(x.float(), self.forget_proj.weight.float(), self.forget_proj.bias.float())
                ).transpose(1, 2)
                prefix = log_f.cumsum(-1, dtype=torch.float32)
                if t != s:
                    raise NotImplementedError("Forgetting attention requires a full sequence")
                scores = scores + prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
            bias = self.inkling(x.to(_param_dtype(self.inkling.query)), s) if self.inkling is not None else None
            if bias is not None:
                scores = scores + bias
            if self.wall_gate is not None:
                if t != s:
                    raise NotImplementedError("Wall attention requires full-sequence gates")
                g = _heads(
                    F.linear(x.float(), self.wall_gate.weight.float(), self.wall_gate.bias.float()), self.n_heads
                )
                prefix = F.logsigmoid(g).cumsum(-2, dtype=torch.float32)
                # Clamp future differences before exp; those entries are masked.
                decay = (prefix.unsqueeze(-2) - prefix.unsqueeze(-3)).clamp(max=0).exp()
                scores = (score_q.float().unsqueeze(-2) * decay * k.float().unsqueeze(-3)).sum(-1) / math.sqrt(
                    self.head_dim
                )
            if self.mixer_type == "multimax":
                slopes = self.multimax_slopes.float().exp()
                low, high = self.multimax_bounds.float().sort().values.unbind()
                scores = (
                    slopes[1] * scores
                    + (slopes[0] - slopes[1]) * (scores - low).clamp(max=0)
                    + (slopes[2] - slopes[1]) * (scores - high).clamp(min=0)
                )
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, s, x.device, torch.float32)[..., -t:, :]
            scores = _apply_softcap(scores, cfg)
            if self.talking_pre is not None:
                scores = torch.einsum("bkij,kh->bhij", scores, self.talking_pre.float())
            sb_scores = scores if self.mixer_type == "stickbreaking_attn" else None
            scores = scores.masked_fill(~mask, -torch.inf)
            has_sink = (self.sink_bias is not None) or (self.sink_proj is not None)
            lse = torch.logsumexp(scores, dim=-1, keepdim=True) if has_sink else None
            beta_scale = float(getattr(cfg, "attn_beta_max_scale", 1.0))
            tie_max_frac = None
            if beta_scale > 1.0:
                s_max = scores.detach().masked_fill(~mask, -torch.finfo(torch.float32).max).amax(dim=-1, keepdim=True)
                near_ties = (
                    ((scores.to(torch.bfloat16) == s_max.to(torch.bfloat16)) | ((s_max - scores).abs() <= 1e-3)) & mask
                ).sum(dim=-1)
                tie_max_frac = (near_ties > 1).float().mean()
            summary = self.mixer_type in {"csa2", "ksa", "maglev", "nha"}
            needs_probs = (
                self.q2_proj is not None
                or self.mixer_type == "entmax_attn"
                or (
                    self.diff_attn is None and not summary and self.mixer_type not in {"stickbreaking_attn", "parallax"}
                )
            )
            probs = (
                (
                    _entmax(scores, mask, getattr(cfg, "entmax_alpha", 1.5))
                    if self.mixer_type == "entmax_attn"
                    else torch.softmax(scores, dim=-1)
                )
                if needs_probs
                else None
            )
            if beta_scale > 1.0 and probs is not None and self.diff_attn is None and self.mixer_type != "entmax_attn":
                shifted = (scores - beta_scale * s_max).masked_fill(~mask, -80.0).clamp(-80.0, 80.0)
                exp_q = shifted.to(torch.bfloat16).exp().float().masked_fill(~mask, 0.0)
                z_q = exp_q.sum(dim=-1, keepdim=True)
                probs_q = torch.where(z_q > 0, exp_q / z_q.clamp_min(1e-30), probs)
                probs = probs + (probs_q - probs).detach()
            if getattr(cfg, "continuous_softmax", False) and probs is not None and self.diff_attn is None:
                a_masked = probs * mask.to(probs.dtype)
                a_left = F.pad(a_masked[..., :-1], (1, 0))
                a_right = F.pad(a_masked[..., 1:], (0, 1))
                a_cont = (a_masked + (a_left + a_right - 2.0 * a_masked) / 6.0) * mask.to(probs.dtype)
                probs = a_cont.clamp_min(0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            weights = probs if self.diff_attn is None else self.diff_attn.weights(q, k, mask, bias, x=x)
            if self.mixer_type == "stickbreaking_attn":
                if sb_scores is None:
                    raise RuntimeError("Stickbreaking attention scores missing")
                z = sb_scores.masked_fill(~mask, 0.0)
                log_s = F.logsigmoid(z)
                log_1ms = F.logsigmoid(-z).masked_fill(~mask, 0.0)
                prefix = log_1ms.cumsum(-1, dtype=torch.float32)
                diag_prefix = prefix[..., :, s - t :].diagonal(dim1=-2, dim2=-1)[..., :, None]
                log_rem = (diag_prefix - prefix).clamp(max=0.0)
                weights = (log_s + log_rem).exp().masked_fill(~mask, 0.0)
            elif self.mixer_type == "parallax":
                if r is None:
                    raise ValueError("Parallax attention requires residual query projection r")
                p1 = torch.softmax(scores, dim=-1)
                s2 = (r.float() @ k.float().transpose(-1, -2)).masked_fill(~mask, 0.0)
                p2 = p1 * s2
                d2 = p2.sum(-1, keepdim=True)
                o1 = F.dropout(p1, cfg.dropout, self.training) @ v.float()
                o2 = F.dropout(p2, cfg.dropout, self.training) @ v.float()
                out = o1 * (1.0 + d2) - o2
                probs = p1
            if self.q2_proj is not None:
                q2 = _heads(self.q2_proj(x.to(_param_dtype(self.q2_proj))), self.n_heads).float()
                scores2 = q2 @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
                # Branch two is shifted strictly into the past: diagonal is zero.
                past = col[None, :] < row[:, None]
                scores2 = scores2.masked_fill(~(mask & past), -torch.inf)
                valid = (mask & past).any(-1, keepdim=True)
                p2 = torch.softmax(torch.where(valid, scores2, torch.zeros_like(scores2)), -1)
                p2 = p2 * (mask & past)
                weights = probs - torch.sigmoid(self.delta_logit)[None, :, None, None] * p2
            if self.mixer_type == "gau_relu2":
                weights = scores.masked_fill(~mask, 0).relu().square() / (row + 1).clamp_min(1)[:, None]
            elif self.mixer_type == "row_l2_attn":
                signed = scores.masked_fill(~mask, 0)
                weights = signed / (signed.norm(dim=-1, keepdim=True) + cfg.norm_eps)
            if self.talking_post is not None and weights is not None:
                weights = torch.einsum("bkij,kh->bhij", weights, self.talking_post.float())
            if self.mixer_type not in {"fix", "parallax"} and not summary:
                out = F.dropout(weights, cfg.dropout, self.training) @ v.float()
            if self.mixer_type == "fix":
                if t != s:
                    raise NotImplementedError("FiX requires full-sequence gates")
                gates = _heads(
                    F.linear(x.float(), self.fine_forget.weight.float(), self.fine_forget.bias.float()), self.n_heads
                )
                prefix = F.logsigmoid(gates).cumsum(-2, dtype=torch.float32)
                decay = (prefix.unsqueeze(-2) - prefix.unsqueeze(-3)).clamp(max=0).exp()
                if weights is None:
                    raise RuntimeError("FiX attention weights missing")
                out = (weights.unsqueeze(-1) * decay * v.float().unsqueeze(-3)).sum(-2)
                out = self.post_norm(out)
            if self.mixer_type == "gau_relu2":
                gate = _heads(
                    F.linear(x.float(), self.gau_gate.weight.float(), self.gau_gate.bias.float()), self.n_heads
                )
                out = out * F.silu(gate)
            if self.mixer_type in {"csa2", "ksa", "maglev", "nha"}:
                out = self._summary_attention(x, score_q.float(), k.float(), v.float(), scores, mask)
            if self.diff_attn is not None:
                out = self.diff_attn.normalize(out)
            if has_sink:
                sink_val = self.sink_bias[None, :, None, None].float() if self.sink_bias is not None else None
                if self.sink_proj is not None:
                    dyn_sink = (
                        F.linear(x.float(), self.sink_proj.weight.float(), self.sink_proj.bias.float())
                        .transpose(1, 2)
                        .unsqueeze(-1)
                    )
                    sink_val = dyn_sink if sink_val is None else (sink_val + dyn_sink)
                out = apply_learnable_sink(out, lse, sink_val)
            if cfg.use_xsa:
                out = apply_xsa(out, v[..., -t:, :].float())
            with torch.no_grad():
                if _should_collect_telemetry(self, x):
                    # Signed differential weights use normalized absolute mass.
                    diagnostic = probs if probs is not None else weights
                    if diagnostic is not None:
                        diagnostic = diagnostic.abs()
                        diagnostic = diagnostic / diagnostic.sum(-1, keepdim=True).clamp_min(1e-30)
                    self.last_telemetry = {
                        "max_attn_logit": _safe_float(scores.max()),
                        "attn_entropy": (
                            _safe_float(self._summary_entropy)
                            if diagnostic is None
                            else _safe_float(-(diagnostic * diagnostic.clamp_min(1e-30).log()).sum(-1).mean())
                        ),
                        "qk_norm_rms": _safe_float(
                            ((q.float().square().mean() + k.float().square().mean()) / 2).sqrt()
                        ),
                    }
                    if tie_max_frac is not None:
                        self.last_telemetry["attn_tie_max_frac"] = _safe_float(tie_max_frac)
                else:
                    self.last_telemetry = {}
        return out.to(x.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode: str | None = None,
        k_in: Tensor | None = None,
        v_in: Tensor | None = None,
    ):
        if self.mixer_type == "lfm2_conv":
            if shared_kv is not None:
                raise NotImplementedError("lfm2_conv does not support shared_kv / incremental decode")
            a, b, c = self.conv_in(x).chunk(3, -1)
            out = self.conv_out(a.sigmoid() * self.short_conv(b.sigmoid() * c))
            return out, x.new_zeros(()), {"kv": None, "v": None, "telemetry": {}}
        if k_in is None and v_in is None:
            q, k, v = self._project(x, shared_kv)
        else:
            q, k, v = self._project(x, shared_kv, k_in=k_in, v_in=v_in)
        t, s = q.shape[-2], k.shape[-2]
        if t != s and (self.conv_on_attn_out or self.conv_on_attn_kv):
            raise NotImplementedError("ShortConv attention does not support un-cached t != s incremental decode")
        base_kv = (k, v)
        r = None
        if self.r_proj is not None:
            r = _heads(self.r_proj(x), self.n_heads)
            if type(self.rotary).__name__ != "PoPEEmbedding":
                r, _ = _apply_position(self.rotary, r, k, shared=True)
        if self.value_embed is not None:
            if t != s:
                raise NotImplementedError("value_embed does not support t != s incremental decode")
            if token_ids is not None:
                if token_ids.shape != (x.shape[0], v.shape[-2]):
                    raise ValueError("Value embedding IDs must cover the entire KV sequence")
                ve = self.value_embed(token_ids)
                if self.ve_canon is not None:
                    ve = self.ve_canon(ve)
                v = v + _expand_heads(_heads(ve, self.n_kv_heads), v.shape[1]).to(v.dtype)
        # Expand values before residual mixing, allowing shared GQA/MQA caches.
        v = _expand_heads(v, self.n_heads)
        if v0 is not None:
            a = self.value_mix_logit.sigmoid().to(v.dtype) if self.value_mix_logit is not None else 0.5
            v = (1 - a) * v + a * _value_like(v0, v).to(v.dtype)
        if v_aug is not None:
            v = v + _value_like(v_aug, v).to(v.dtype)
        attn_out = self._attend(x, q, k, v, r=r) if r is not None else self._attend(x, q, k, v)
        if isinstance(self.rotary, HCAAnchorRoPE) and getattr(self.rotary, "rotate_output", False):
            attn_out = self.rotary.inverse_output(attn_out)
        out = self.output_gate(x, attn_out)
        out = self.out_proj(out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))
        if self.attn_out_conv is not None:
            out = self.attn_out_conv(out)
        extras = {"kv": base_kv, "v": v, "telemetry": self.last_telemetry}
        if self.uses_kv_mirror:
            extras["kv_mirror_h"] = x
        return out, x.new_zeros(()), extras


class MLAMixer(nn.Module):
    """DeepSeek-style latent KV with normalized bottlenecks and decoupled RoPE.

    For one-token decode, the content key projection is absorbed into Q and
    the value projection is applied after latent attention. Per-head QK norm
    requires materialized keys and therefore uses the expanded reference path.
    """

    def __init__(self, config: LMConfig, layer_idx: int, pe_type: str):
        super().__init__()
        self.config, self.layer_idx, self.pe_type = config, layer_idx, pe_type
        h, d, r = config.n_heads, (getattr(config, "mla_qk_nope_dim", 0) or config.head_dim), config.rope_head_dim
        r = 0 if pe_type == "nope" else r
        vd = getattr(config, "mla_v_head_dim", 0) or config.head_dim
        self.value_dim = vd
        self.n_heads, self.head_dim, self.rope_dim = h, d, r
        self.q_down = nn.Linear(config.d_model, config.q_lora_rank, bias=False)
        self.q_latent_norm = RMSNorm(config.q_lora_rank, config.norm_eps)
        self.q_up = nn.Linear(config.q_lora_rank, h * (d + r), bias=False)
        self.kv_down = nn.Linear(config.d_model, config.kv_lora_rank, bias=False)
        self.kv_latent_norm = RMSNorm(config.kv_lora_rank, config.norm_eps)
        self.k_up = nn.Linear(config.kv_lora_rank, h * d, bias=False)
        self.v_up = nn.Linear(config.kv_lora_rank, h * vd, bias=False)
        self.k_rope = nn.Linear(config.d_model, r, bias=False) if r else None
        self.rotary = _rope(config, r, pe_type, rope_base=_effective_rope_base(config, layer_idx, "mla")) if r else None
        if getattr(config, "attn_temp_mode", "none") == "ssmax":
            self.ssmax_scale = nn.Parameter(
                torch.full((h,), float(getattr(config, "attn_temp_scale", 0.1)), dtype=torch.float32)
            )
            self.ssmax_scale._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("ssmax_scale", None)
        self.q_scale = float(getattr(config, "q_scale", 1.0))
        self.q_norm = _build_qk_norm(config, d) if config.mla_qk_norm else nn.Identity()
        self.k_norm = _build_qk_norm(config, d) if config.mla_qk_norm else nn.Identity()
        self.out_proj = nn.Linear(h * vd, config.d_model, bias=False)
        self.output_gate = OutputGate(config.d_model, h, vd, config.output_gate)
        if getattr(config, "attn_head_gate_zero_init", False) and self.output_gate.proj is not None:
            nn.init.zeros_(self.output_gate.proj.weight)
            if self.output_gate.proj.bias is not None:
                nn.init.zeros_(self.output_gate.proj.bias)
        self.value_embed = (
            nn.Embedding(config.vocab_size, config.n_kv_heads * vd) if _has_value_embed(config, layer_idx) else None
        )
        if self.value_embed is not None:
            nn.init.normal_(self.value_embed.weight, mean=0.0, std=config.init_std)
        self.ve_canon = (
            ResidualShortConv1d(config.n_kv_heads * vd, config.conv_kernel_size)
            if getattr(config, "canon_ve", False) and self.value_embed is not None
            else None
        )
        self.last_telemetry: dict[str, Any] = {}

    def set_step(self, step: int) -> None:
        if isinstance(self.rotary, DroPE):
            self.rotary.set_step(step)

    def forward(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, token_ids=None, exec_mode: str | None = None):
        cfg = self.config
        b, t, _ = x.shape
        cq = self.q_latent_norm(self.q_down(x))
        q = _heads(self.q_up(cq), self.n_heads)
        qr = kr = None
        if shared_kv is not None:
            # Latent cache contract: (normalized c_kv [B,S,R], rotated k_R [B,1,S,Dr]).
            ckv, kr = shared_kv
            if self.rope_dim > 0:
                q, qr = q.split((self.head_dim, self.rope_dim), -1)
        else:
            ckv = self.kv_latent_norm(self.kv_down(x))
            if self.rope_dim > 0:
                q, qr = q.split((self.head_dim, self.rope_dim), -1)
                if self.k_rope is None:
                    raise RuntimeError("MLA k_rope projection is not initialized")
                kr = self.k_rope(x).unsqueeze(1)
        if self.rope_dim > 0:
            qr, kr = _apply_position(self.rotary, qr, kr, shared_kv is not None)
        s = ckv.shape[1]
        if t > s:
            raise ValueError("Query length cannot exceed key/value length")
        if self.value_embed is not None and t != s:
            raise NotImplementedError("MLA value_embed does not support t != s incremental decode")
        absorbed = (
            cfg.mla_absorb_decode
            and t == 1
            and not cfg.mla_qk_norm
            and v0 is None
            and v_aug is None
            and not (self.value_embed is not None and token_ids is not None)
            and "forward" not in self.k_up.__dict__
            and "forward" not in self.v_up.__dict__
        )
        if not absorbed:
            q = self.q_norm(q)
        q = _apply_attn_temp(q, s, cfg, self.pe_type, self.ssmax_scale)
        if qr is not None:
            qr = _apply_attn_temp(qr, s, cfg, self.pe_type, self.ssmax_scale)
        if self.q_scale != 1.0:
            q = q * self.q_scale
            if qr is not None:
                qr = qr * self.q_scale
        with safe_autocast_disabled(x.device.type):
            if absorbed:
                wk = self.k_up.weight.float().reshape(self.n_heads, self.head_dim, -1)
                qa = torch.einsum("bhtd,hdr->bhtr", q.float(), wk)
                scores = torch.einsum("bhtr,bsr->bhts", qa, ckv.float())
                k = None
            else:
                k = self.k_norm(_heads(self.k_up(ckv.to(_param_dtype(self.k_up))), self.n_heads))
                scores = q.float() @ k.float().transpose(-1, -2)
            if self.rope_dim > 0 and qr is not None and kr is not None:
                scores = scores + qr.float() @ kr.float().transpose(-1, -2)
            scores = scores / math.sqrt(self.head_dim + self.rope_dim)
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, s, x.device, torch.float32)[..., -t:, :]
            scores = _apply_softcap(scores, cfg)
            causal = torch.arange(s, device=x.device)[None, :] <= (torch.arange(t, device=x.device) + s - t)[:, None]
            scores = scores.masked_fill(~causal, -torch.inf)
            p = torch.softmax(scores, -1)
            pd = F.dropout(p, cfg.dropout, self.training)
            if absorbed:
                latent_out = torch.einsum("bhts,bsr->bhtr", pd, ckv.float())
                wv = self.v_up.weight.float().reshape(self.n_heads, self.value_dim, -1)
                out = torch.einsum("bhtr,hdr->bhtd", latent_out, wv)
                # Values are supplied for the common residual contract; they do
                # not participate in the absorbed attention computation.
                v = _heads(F.linear(ckv.float(), self.v_up.weight.float()), self.n_heads)
            else:
                v = _heads(self.v_up(ckv.to(_param_dtype(self.v_up))), self.n_heads)
                if self.value_embed is not None and token_ids is not None:
                    if token_ids.shape != (b, s):
                        raise ValueError("Value embedding IDs must cover the entire KV sequence")
                    ve = self.value_embed(token_ids)
                    if self.ve_canon is not None:
                        ve = self.ve_canon(ve)
                    v = v + _expand_heads(_heads(ve, cfg.n_kv_heads), self.n_heads).to(v.dtype)
                if v0 is not None:
                    v = (v + _value_like(v0, v).to(v.dtype)) * 0.5
                if v_aug is not None:
                    augmentation = v_aug
                    if augmentation.ndim == 3:
                        augmentation = _heads(augmentation, self.n_heads)
                    augmentation = _expand_heads(augmentation, self.n_heads)
                    if augmentation.shape[-1] != self.value_dim:
                        augmentation = F.pad(augmentation, (0, max(0, self.value_dim - augmentation.shape[-1])))
                        augmentation = augmentation[..., : self.value_dim]
                    v = v + _value_like(augmentation, v).to(v.dtype)
                out = pd @ v.float()
            with torch.no_grad():
                if _should_collect_telemetry(self, x):
                    self.last_telemetry = {
                        "max_attn_logit": _safe_float(scores.max()),
                        "attn_entropy": _safe_float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean()),
                        "qk_norm_rms": _safe_float(q.float().square().mean().sqrt()),
                        "absorbed_decode": absorbed,
                    }
                else:
                    self.last_telemetry = {}
        out = self.output_gate(x, out.to(x.dtype))
        out = self.out_proj(out.transpose(1, 2).reshape(b, t, -1))
        return out, x.new_zeros(()), {"kv": (ckv, kr), "v": v.to(x.dtype), "telemetry": self.last_telemetry}


class YOCOCrossAttentionMixer(StandardAttentionMixer):
    """Cross decoder consuming the already encoded midpoint KV cache.

    A missing cache uses local KV, allowing standalone layer execution. YOCO++
    adds learned residual local KV contributions to the shared midpoint cache.
    """

    def __init__(self, config: LMConfig, layer_idx: int, pe_type: str):
        kind = config.resolved_layer_mixers()[layer_idx] if layer_idx < config.n_layers else config.mixer
        local_cfg = config.with_updates(kv_share_mode="none", kv_share_tail_layers=0, kv_mirror=False)
        super().__init__(local_cfg, layer_idx, "gqa", pe_type)
        self.config = config
        self.mixer_type = "yoco_pp" if kind == "yoco_pp" else "yoco"
        self.kv_residual_weight = nn.Parameter(torch.zeros(2)) if self.mixer_type == "yoco_pp" else None

    def forward(
        self,
        x: Tensor,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode: str | None = None,
        k_in: Tensor | None = None,
        v_in: Tensor | None = None,
    ):
        if shared_kv is not None and self.kv_residual_weight is not None:
            _, local_k, local_v = self._project(x)
            k, v = shared_kv
            local_k = _expand_heads(local_k, k.shape[1])
            local_v = _expand_heads(local_v, v.shape[1])
            if local_k.shape[-2] != k.shape[-2]:
                raise NotImplementedError("YOCO++ residual KV requires aligned cached sequence")
            shared_kv = (
                k + self.kv_residual_weight[0].tanh() * local_k,
                v + self.kv_residual_weight[1].tanh() * local_v,
            )
        return super().forward(
            x,
            shared_kv=shared_kv,
            v0=v0,
            v_aug=v_aug,
            token_ids=token_ids,
            exec_mode=exec_mode,
            k_in=k_in,
            v_in=v_in,
        )


class HySparse2Mixer(nn.Module):
    """Global KV bridge plus independently projected per-layer window KV.

    ``shared_kv`` accepts a full-layer KV tuple or this mixer's extras dict.
    Only ``full_kv`` crosses layers; ``swa_kv`` is never reused.
    """

    def __init__(self, config: LMConfig, layer_idx: int, pe_type: str):
        super().__init__()
        local_cfg = config.with_updates(kv_share_mode="none", kv_share_tail_layers=0, kv_mirror=False)
        self.full = StandardAttentionMixer(local_cfg, layer_idx, "gqa", pe_type)
        self.local = StandardAttentionMixer(local_cfg, layer_idx, "swa", pe_type)
        resolved = config.resolved_layer_mixers()
        first_hysparse2 = resolved.index("hysparse2") if "hysparse2" in resolved else layer_idx
        if layer_idx > first_hysparse2 and not (config.loop_mode == "circle" and not config.loop_share_global_kv):
            self.full.k_proj = None
            self.full.v_proj = None
            self.full.k_conv = nn.Identity()
            self.full.k_norm = nn.Identity()
            self.full.v_norm = nn.Identity()
            self.full.is_shared_kv_consumer = True
        self.mix_logit = nn.Parameter(torch.zeros(()))

    def set_step(self, step: int) -> None:
        self.full.set_step(step)
        self.local.set_step(step)

    def forward(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, token_ids=None, exec_mode=None):
        swa_kv = None
        if isinstance(shared_kv, dict):
            swa_kv = shared_kv.get("swa_kv")
            shared_kv = shared_kv["full_kv"]
        if shared_kv is not None and shared_kv[0].shape[-2] != x.shape[1] and swa_kv is None:
            raise NotImplementedError("HySparse2Mixer incremental decode requires cached swa_kv for the local branch")
        full, aux, extra = self.full(
            x, shared_kv=shared_kv, v0=v0, v_aug=v_aug, token_ids=token_ids, exec_mode=exec_mode
        )
        local, local_aux, local_extra = self.local(
            x, shared_kv=swa_kv, v0=v0, v_aug=v_aug, token_ids=token_ids, exec_mode=exec_mode
        )
        mix = self.mix_logit.sigmoid()
        return (
            mix * full + (1 - mix) * local,
            aux + local_aux,
            {**extra, "full_kv": extra["kv"], "swa_kv": local_extra["kv"]},
        )


class TPAMixer(nn.Module):
    """Contextual tensor-product attention reference (arXiv:2501.06425).

    Cache only unrotated head and feature factors; reconstruct dense heads for
    portable attention. Factor storage is 2*rank*(heads+head_dim) per token;
    compression depends on the selected rank and model dimensions.
    """

    def __init__(self, config: LMConfig, layer_idx: int, pe_type: str):
        super().__init__()
        self.config, self.layer_idx, self.pe_type = config, layer_idx, pe_type
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        self.rank = max(1, getattr(config, "tpa_rank", 4))
        self.a_proj = nn.ModuleDict(
            {name: nn.Linear(config.d_model, self.rank * self.n_heads, bias=False) for name in ("q", "k", "v")}
        )
        self.b_proj = nn.ModuleDict(
            {name: nn.Linear(config.d_model, self.rank * self.head_dim, bias=False) for name in ("q", "k", "v")}
        )
        self.rotary = _rope(config, self.head_dim, pe_type, rope_base=_effective_rope_base(config, layer_idx, "tpa"))
        if getattr(config, "attn_temp_mode", "none") == "ssmax":
            self.ssmax_scale = nn.Parameter(
                torch.full((self.n_heads,), float(getattr(config, "attn_temp_scale", 0.1)), dtype=torch.float32)
            )
            self.ssmax_scale._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("ssmax_scale", None)
        self.output_gate = OutputGate(config.d_model, self.n_heads, self.head_dim, config.output_gate)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.last_telemetry: dict[str, Any] = {}

    def set_step(self, step: int) -> None:
        if isinstance(self.rotary, DroPE):
            self.rotary.set_step(step)

    def _factors(self, x, name):
        b, t, _ = x.shape
        return (
            self.a_proj[name](x).reshape(b, t, self.rank, self.n_heads),
            self.b_proj[name](x).reshape(b, t, self.rank, self.head_dim),
        )

    def _expand(self, a, b):
        return torch.einsum("btrh,btrd->bhtd", a, b) / self.rank

    def forward(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, token_ids=None, exec_mode: str | None = None):
        q = self._expand(*self._factors(x, "q"))
        if shared_kv is None:
            ka, kb = self._factors(x, "k")
            va, vb = self._factors(x, "v")
            cache = {"kv_a": torch.stack((ka, va)), "kv_b": torch.stack((kb, vb))}
        else:
            cache = shared_kv
        if isinstance(cache, dict):
            ka, va = cache["kv_a"].unbind(0)
            kb, vb = cache["kv_b"].unbind(0)
            k, v = self._expand(ka, kb), self._expand(va, vb)
            q, k = _apply_position(self.rotary, q, k)
        else:
            k, v = cache
            k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
            q, k = _apply_position(self.rotary, q, k, shared=True)
        q = _apply_attn_temp(q, k.shape[-2], self.config, self.pe_type, self.ssmax_scale)
        if v0 is not None:
            v = (v + _value_like(v0, v)) * 0.5
        if v_aug is not None:
            v = v + _value_like(v_aug, v)
        t, s = q.shape[-2], k.shape[-2]
        if t > s:
            raise ValueError("Query length cannot exceed key/value length")
        with safe_autocast_disabled(x.device.type):
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.pe_type == "alibi":
                scores = scores + build_alibi_bias(self.n_heads, s, x.device, torch.float32)[..., -t:, :]
            scores = _apply_softcap(scores, self.config)
            mask = torch.arange(s, device=x.device)[None, :] <= (torch.arange(t, device=x.device) + s - t)[:, None]
            scores = scores.masked_fill(~mask, -torch.inf)
            weights = scores.softmax(-1)
            out = F.dropout(weights, self.config.dropout, self.training) @ v.float()
        out = self.output_gate(x, out.to(x.dtype))
        out = self.out_proj(out.transpose(1, 2).reshape(x.shape[0], t, -1))
        with torch.no_grad():
            if _should_collect_telemetry(self, x):
                self.last_telemetry = {
                    "attn_entropy": _safe_float(-(weights * weights.clamp_min(1e-30).log()).sum(-1).mean()),
                    "max_attn_logit": _safe_float(scores.max()),
                }
            else:
                self.last_telemetry = {}
        return out, x.new_zeros(()), {"kv": cache, "v": v, "telemetry": self.last_telemetry}
