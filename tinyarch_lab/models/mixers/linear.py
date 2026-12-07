"""Portable FP32 recurrent and chunk-parallel linear-memory references.

State layout is (batch, heads, key_dim, value_dim). Delta chunks solve the
unit-lower-triangular WY system directly, without inverse cumulative decays;
this avoids overflow for KDA's strongly decaying channels.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._utils import safe_autocast_disabled
from ..config import LMConfig
from ..norms import GroupRMSNorm, RMSNorm
from ..pe import RotaryEmbedding, apply_qkvo_rotary, inverse_rotary
from .modifiers import CausalShortConv1d, DynamicShortConv1d, OutputGate, ReplaySSMCache, TiedKVShortConv, _safe_float


def neumann_triangular_inverse(A: Tensor) -> Tensor:
    """Inverse of I+A for strictly lower-triangular A, by finite doubling.

    The caller supplies a strictly lower-triangular square matrix. Preserve
    float64 for numerical verification; half inputs accumulate in float32.
    """
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be square")
    with safe_autocast_disabled(A.device.type):
        a = A if A.dtype in (torch.float32, torch.float64) else A.float()
        eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
        result, power = eye.expand_as(a), -a
        for _ in range((max(1, a.shape[-1]) - 1).bit_length()):
            result = result @ (eye + power)
            power = power @ power
        return result


LINEAR_MIXER_TYPES: tuple[str, ...] = (
    "retnet",
    "gla",
    "deltanet",
    "gdn",
    "kda",
    "gdn2",
    "stable_gdn2",
    "efla",
    "m2rnn",
    "hla2",
    "mamba2",
    "mamba3",
    "rwkv7",
    "hgrn2",
    "deltaproduct",
    "path",
    "mesanet",
    "log_linear",
    "elu_linear",
    "elu_norm",
    "elu_qknorm",
    "gsa",
    "ttt_linear",
    "ttt_mlp",
    "titans",
    "lact",
    "mom",
    "comba",
    "rodimus",
    "ham",
    "cyfa",
    "gsa2",
    "kla",
    "eda",
    "lightning",
    "deltaformer",
    "mlstm",
    "abc",
    "based",
    "rebased",
    "simple_gla",
    "lightnet",
    "hgrn",
    "mamba1",
    "rwkv6",
    "precond_gdn",
    "precond_kda",
    "momentum_deltanet",
    "gka",
    "raven",
    "gated_oja",
)

_UNSUPPORTED_INITIAL_STATE_MIXERS = frozenset(
    {
        "mom",
        "rodimus",
        "ham",
        "cyfa",
        "gsa2",
        "kla",
        "eda",
        "deltaformer",
        "mlstm",
        "deltaproduct",
        "path",
        "gsa",
        "elu_linear",
        "elu_norm",
        "elu_qknorm",
        "log_linear",
        "mesanet",
        "mamba3",
        "rwkv6",
        "abc",
        "lightnet",
        "ttt_mlp",
        "lact",
    }
)


class _HeadRMSNorm(nn.Module):
    def __init__(self, heads: int, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, heads, 1, dim))
        self.weight._tinyarch_role = "norm_1d"

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _apply_conv1d_step(conv_layer: nn.Conv1d, x: Tensor, prev_buf: Tensor | None, ksize: int) -> tuple[Tensor, Tensor]:
    b, t, d = x.shape
    buf_len = max(0, ksize - 1)
    if prev_buf is not None:
        if prev_buf.shape != (b, buf_len, d):
            raise ValueError(f"Expected conv buffer {(b, buf_len, d)}, got {prev_buf.shape}")
        cat = torch.cat((prev_buf.to(device=x.device, dtype=x.dtype), x), dim=1)
    else:
        cat = x
    prev_len = cat.shape[1] - t
    y = F.silu(conv_layer(cat.transpose(1, 2))[..., : cat.shape[1]].transpose(1, 2))[:, prev_len:]
    if buf_len == 0:
        new_buf = cat[:, :0].detach()
    elif cat.shape[1] >= buf_len:
        new_buf = cat[:, -buf_len:].detach()
    else:
        new_buf = F.pad(cat, (0, 0, buf_len - cat.shape[1], 0)).detach()
    return y, new_buf


def _apply_conv_module_step(
    conv_mod: nn.Module, x: Tensor, prev_buf: Tensor | None, ksize: int
) -> tuple[Tensor, Tensor]:
    if isinstance(conv_mod, CausalShortConv1d):
        return _apply_conv1d_step(conv_mod.conv, x, prev_buf, ksize)
    b, t, d = x.shape
    buf_len = max(0, ksize - 1)
    if prev_buf is not None:
        if prev_buf.shape != (b, buf_len, d):
            raise ValueError(f"Expected conv buffer {(b, buf_len, d)}, got {prev_buf.shape}")
        cat = torch.cat((prev_buf.to(device=x.device, dtype=x.dtype), x), dim=1)
    else:
        cat = x
    y = conv_mod(cat)[:, -t:]
    if buf_len == 0:
        new_buf = cat[:, :0].detach()
    elif cat.shape[1] >= buf_len:
        new_buf = cat[:, -buf_len:].detach()
    else:
        new_buf = F.pad(cat, (0, 0, buf_len - cat.shape[1], 0)).detach()
    return y, new_buf


class LinearAttentionMixer(nn.Module):
    TYPES = set(LINEAR_MIXER_TYPES)
    _SPECIAL = TYPES - {
        "retnet",
        "gla",
        "simple_gla",
        "deltanet",
        "gdn",
        "kda",
        "gdn2",
        "stable_gdn2",
        "efla",
        "mamba2",
        "hgrn2",
        "ttt_linear",
        "titans",
        "lightning",
    }

    def __init__(self, config: LMConfig, layer_idx: int, mixer_type: str, *, inplace_ttt: bool = False):
        super().__init__()
        if mixer_type not in self.TYPES:
            raise ValueError(f"Unknown linear mixer: {mixer_type}")
        if config.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not 0 < config.beta_max <= 1.95:
            raise ValueError("beta_max must lie in (0, 1.95]")
        if config.gsa_num_slots < 1 or config.deltaproduct_householder < 1:
            raise ValueError("slot count and Householder degree must be positive")
        if mixer_type == "kda" and config.chunk_size > 32:
            raise ValueError("KDA chunk_size must be <= 32")
        self.config, self.layer_idx, self.mixer_type = config, layer_idx, mixer_type
        self.inplace_ttt = bool(inplace_ttt or getattr(config, "inplace_ttt", False))
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        self.v_head_dim = max(1, int(round(config.head_dim * float(getattr(config, "linear_expand_v", 1.0)))))
        width = config.n_heads * config.head_dim
        v_width = config.n_heads * self.v_head_dim
        self.q_proj = None if mixer_type in {"hgrn", "mamba1"} else nn.Linear(config.d_model, width, bias=False)
        self.k_proj = None if mixer_type in {"hgrn", "mamba1"} else nn.Linear(config.d_model, width, bias=False)
        self.v_proj = nn.Linear(config.d_model, v_width, bias=False)
        self.out_proj = nn.Linear(v_width, config.d_model, bias=False)
        out_norm_mode = getattr(config, "linear_out_norm", "default")
        self.rwkv7_full_gates = bool(mixer_type == "rwkv7" and getattr(config, "rwkv7_full_gates", False))
        if self.rwkv7_full_gates and out_norm_mode == "default":
            self.out_norm = nn.GroupNorm(config.n_heads, v_width, eps=config.norm_eps)
            self.out_norm.weight._tinyarch_role = "norm_1d"
            self.out_norm.bias._tinyarch_role = "norm_1d"
        elif out_norm_mode == "head_rmsnorm":
            self.out_norm = _HeadRMSNorm(config.n_heads, self.v_head_dim, config.norm_eps)
        elif out_norm_mode == "group_rmsnorm":
            self.out_norm = GroupRMSNorm(
                self.v_head_dim, config.norm_eps, group_size=getattr(config, "norm_group_size", 64)
            )
            self.out_norm.weight._tinyarch_role = "norm_1d"
        elif out_norm_mode == "none":
            self.out_norm = nn.Identity()
        else:
            self.out_norm = RMSNorm(self.v_head_dim, config.norm_eps)
        self.output_gate = OutputGate(config.d_model, self.n_heads, self.v_head_dim, config.output_gate)
        no_beta = {
            "mamba1",
            "mamba2",
            "abc",
            "based",
            "rebased",
            "simple_gla",
            "lightnet",
            "hgrn",
            "rwkv6",
            "gka",
            "raven",
        }
        self.beta_proj = (
            None if (mixer_type in no_beta or self.rwkv7_full_gates) else nn.Linear(config.d_model, config.n_heads)
        )
        if mixer_type in {"mamba1", "mamba2"}:
            self.mamba_D = nn.Parameter(torch.ones(config.n_heads))
            self.mamba_D._tinyarch_role = "gate_1d"
            self.mamba_z_proj = nn.Linear(config.d_model, v_width, bias=False)
        channels = (
            config.head_dim if mixer_type in {"gla", "kda", "rwkv7", "hgrn2", "hgrn", "mamba1", "precond_kda"} else 1
        )
        self.decay_channels = channels
        no_decay = {
            "abc",
            "based",
            "rebased",
            "rwkv6",
            "raven",
            "retnet",
            "lightning",
            "deltanet",
            "ttt_linear",
            "efla",
        }
        self.decay_proj = (
            None
            if (mixer_type in no_decay or self.rwkv7_full_gates)
            else nn.Linear(config.d_model, config.n_heads * channels)
        )
        no_a_log = no_decay | {
            "simple_gla",
            "lightnet",
            "hgrn",
            "mamba1",
            "precond_gdn",
            "precond_kda",
            "momentum_deltanet",
            "gka",
            "gated_oja",
        }
        if mixer_type not in no_a_log and not self.rwkv7_full_gates:
            self.A_log = nn.Parameter(torch.zeros(config.n_heads, channels, dtype=torch.float32))
            self.A_log._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("A_log", None)
        self.j_proj = nn.Linear(config.d_model, width, bias=False) if mixer_type in {"gdn2", "stable_gdn2"} else None
        if mixer_type == "stable_gdn2" and getattr(config, "stable_gdn2_mode", "symmetric") == "ellipsoid":
            self.ellipsoid_theta = nn.Parameter(torch.zeros(config.n_heads, config.head_dim))
            self.ellipsoid_theta._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("ellipsoid_theta", None)
        if mixer_type == "m2rnn":
            self.m2rnn_A = nn.Parameter(
                torch.eye(config.head_dim).unsqueeze(0).expand(config.n_heads, -1, -1).clone() * 0.9
            )
            self.m2rnn_A._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("m2rnn_A", None)
        if mixer_type == "rwkv7":
            self.rate_proj = None if self.rwkv7_full_gates else nn.Linear(config.d_model, width)
            self.replace_proj = nn.Linear(config.d_model, width, bias=False)
            if self.rwkv7_full_gates:
                lora_dim = max(8, min(32, config.d_model // 2))
                self.rwkv7_mu = nn.Parameter(torch.full((6, config.d_model), 0.5))
                self.rwkv7_mu._tinyarch_role = "gate_1d"
                self.rwkv7_w0 = nn.Parameter(torch.full((config.n_heads, config.head_dim), -0.5, dtype=torch.float32))
                self.rwkv7_w0._tinyarch_role = "gate_1d"
                self.rwkv7_w1 = nn.Linear(config.d_model, lora_dim, bias=False)
                self.rwkv7_w2 = nn.Linear(lora_dim, width)
                self.rwkv7_a0 = nn.Parameter(torch.zeros(config.n_heads, config.head_dim, dtype=torch.float32))
                self.rwkv7_a0._tinyarch_role = "gate_1d"
                self.rwkv7_a1 = nn.Linear(config.d_model, lora_dim, bias=False)
                self.rwkv7_a2 = nn.Linear(lora_dim, width)
                self.rwkv7_g1 = nn.Linear(config.d_model, lora_dim, bias=False)
                self.rwkv7_g2 = nn.Linear(lora_dim, v_width, bias=False)
                if layer_idx > 0:
                    self.rwkv7_v0 = nn.Parameter(torch.zeros(config.n_heads, self.v_head_dim, dtype=torch.float32))
                    self.rwkv7_v0._tinyarch_role = "gate_1d"
                    self.rwkv7_v1 = nn.Linear(config.d_model, lora_dim, bias=False)
                    self.rwkv7_v2 = nn.Linear(lora_dim, v_width)
        self.titans_persistent = (
            nn.Parameter(
                torch.randn(int(getattr(config, "titans_persistent_tokens", 0)), config.d_model) * config.init_std
            )
            if mixer_type == "titans" and int(getattr(config, "titans_persistent_tokens", 0)) > 0
            else None
        )
        self.titans_variant = getattr(config, "titans_variant", "memory")
        self.titans_gate = (
            nn.Linear(config.d_model, v_width, bias=False)
            if mixer_type == "titans" and self.titans_variant != "memory"
            else None
        )
        if mixer_type == "mamba3":
            self.angle_proj = nn.Linear(config.d_model, config.n_heads * (config.head_dim // 2))
        if mixer_type == "hgrn2":
            self.lower_bound = nn.Parameter(torch.zeros(config.n_heads, config.head_dim))
        if mixer_type == "deltaproduct":
            rank = config.deltaproduct_householder
            self.reflect_proj = nn.Linear(config.d_model, width * rank, bias=False)
            self.reflect_beta_proj = nn.Linear(config.d_model, config.n_heads * rank)
        if mixer_type == "path":
            self.reflect_proj = nn.Linear(config.d_model, width, bias=False)
        if mixer_type in {"gsa", "gsa2"}:
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * config.gsa_num_slots)
        if mixer_type == "elu_qknorm":
            self.log_temperature = nn.Parameter(torch.zeros(config.n_heads, 1, 1))
        if mixer_type == "mesanet":
            self.ridge_log = nn.Parameter(torch.zeros(config.n_heads))
        if mixer_type == "log_linear":
            # Levels share projections, but have independent learned read weights.
            self.scale_logits = nn.Parameter(torch.zeros(config.n_heads, max(1, config.seq_len.bit_length())))
            self.scale_logits._tinyarch_role = "gate_1d"
        if mixer_type in {"ttt_mlp", "lact"}:
            self.fast_w1 = nn.Parameter(
                torch.randn(config.n_heads, config.head_dim, 2 * config.head_dim) * config.init_std
            )
            self.fast_w2 = nn.Parameter(torch.randn(config.n_heads, config.head_dim, config.head_dim) * config.init_std)
        if mixer_type == "mom":
            self.num_memories = getattr(config, "mom_num_memories", 4)
            self.memory_top_k = getattr(config, "mom_top_k", 2)
            if not 1 <= self.memory_top_k <= self.num_memories:
                raise ValueError("MoM top-k must lie within the memory count")
            self.memory_router = nn.Linear(config.d_model, config.n_heads * self.num_memories)
        if mixer_type == "eda":
            self.write_proj = nn.Linear(config.d_model, width, bias=False)
        if mixer_type == "comba":
            self.feedback_proj = nn.Linear(config.d_model, config.n_heads)
            self.output_feedback = nn.Parameter(torch.full((config.n_heads, 1, 1), 0.02))
        if mixer_type == "gsa2":
            self.slot_keys = nn.Parameter(
                torch.randn(config.n_heads, config.gsa_num_slots, config.head_dim) * config.init_std
            )
        if mixer_type in {"rodimus", "mlstm"}:
            self.secondary_gate = nn.Linear(config.d_model, config.n_heads)
        if mixer_type == "cyfa":
            # Odd active dimension avoids the unpaired real Nyquist frequency.
            self.clock_slots = max(1, config.gsa_num_slots - (config.gsa_num_slots % 2 == 0))
            self.clock_readout = nn.Parameter(torch.eye(self.clock_slots).expand(config.n_heads, -1, -1).clone())
            self.clock_proj = nn.Linear(config.d_model, config.n_heads)
        if mixer_type == "kla":
            self.noise_proj = nn.Linear(config.d_model, config.n_heads * 2)
        if mixer_type == "abc":
            self.abc_slots = min(16, max(4, config.gsa_num_slots // 2))
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * self.abc_slots)
        if mixer_type == "based":
            self.based_dim = min(8, config.head_dim)
            self.based_q_proj = nn.Linear(config.head_dim, self.based_dim, bias=False)
            self.based_k_proj = nn.Linear(config.head_dim, self.based_dim, bias=False)
        if mixer_type == "rebased":
            self.rebased_gamma = nn.Parameter(torch.ones(config.n_heads, 1, config.head_dim))
            self.rebased_beta = nn.Parameter(torch.zeros(config.n_heads, 1, config.head_dim))
            self.rebased_gamma._tinyarch_role = "gate_1d"
            self.rebased_beta._tinyarch_role = "gate_1d"
        if mixer_type in {"lightnet", "hgrn", "raven"}:
            self.gate_proj = nn.Linear(config.d_model, v_width, bias=False)
            self.gate_proj.weight._tinyarch_role = "router"
        if mixer_type == "mamba1":
            self.mamba1_d_state = min(16, config.head_dim)
            a_init = torch.arange(1, self.mamba1_d_state + 1, dtype=torch.float32).log()
            self.mamba1_A_log = nn.Parameter(a_init.view(1, -1).expand(config.n_heads, -1).clone())
            self.mamba1_A_log._tinyarch_role = "gate_1d"
            self.mamba1_B_proj = nn.Linear(config.d_model, config.n_heads * self.mamba1_d_state, bias=False)
            self.mamba1_C_proj = nn.Linear(config.d_model, config.n_heads * self.mamba1_d_state, bias=False)
            has_v_conv = config.use_short_conv and config.conv_on_v
            self.mamba1_conv = None if has_v_conv else CausalShortConv1d(width, config.conv_kernel_size)
        if mixer_type == "rwkv6":
            self.rwkv6_mu = nn.Parameter(torch.full((5, config.d_model), 0.5))
            self.rwkv6_mu._tinyarch_role = "gate_1d"
            self.rwkv6_w_base = nn.Parameter(torch.full((config.n_heads, config.head_dim), -0.5, dtype=torch.float32))
            self.rwkv6_w_base._tinyarch_role = "gate_1d"
            lora_dim = max(8, min(32, config.d_model // 2))
            self.rwkv6_w1 = nn.Linear(config.d_model, lora_dim, bias=False)
            self.rwkv6_w2 = nn.Linear(lora_dim, width)
            self.rwkv6_u = nn.Parameter(torch.zeros(config.n_heads, config.head_dim, dtype=torch.float32))
            self.rwkv6_u._tinyarch_role = "gate_1d"
            self.rwkv6_g_proj = nn.Linear(config.d_model, width, bias=False)
            self.rwkv6_g_proj.weight._tinyarch_role = "router"
        if mixer_type in {"precond_gdn", "precond_kda"}:
            self.atk_decay_proj = nn.Linear(config.d_model, config.n_heads)
            self.atk_beta_proj = nn.Linear(config.d_model, config.n_heads)
            self.log_atk_scale = nn.Parameter(torch.zeros(config.n_heads, 1, dtype=torch.float32))
            self.log_atk_scale._tinyarch_role = "gate_1d"
        if mixer_type == "momentum_deltanet":
            self.momentum_p_proj = nn.Linear(config.d_model, width, bias=False)
            self.momentum_mu_proj = nn.Linear(config.d_model, config.n_heads)
            self.momentum_eta_proj = nn.Linear(config.d_model, config.n_heads)
            for proj in (self.momentum_mu_proj, self.momentum_eta_proj):
                proj.weight._tinyarch_role = "router"
                proj.bias._tinyarch_role = "router"
        if mixer_type == "gka":
            self.gka_gk_proj = nn.Linear(config.d_model, config.n_heads)
            self.gka_gk_proj.weight._tinyarch_role = "router"
            self.gka_gk_proj.bias._tinyarch_role = "router"
            ridge_init = math.log(max(config.gka_ridge_ratio, 1e-4))
            self.gka_ridge_logit = nn.Parameter(torch.full((config.n_heads,), ridge_init, dtype=torch.float32))
            self.gka_ridge_logit._tinyarch_role = "gate_1d"
        if mixer_type == "raven":
            self.raven_slots = min(16, config.head_dim)
            self.raven_top_k = min(2, self.raven_slots)
            self.slot_proj = nn.Linear(config.d_model, config.n_heads * self.raven_slots)
            self.raven_router = nn.Linear(config.d_model, config.n_heads * self.raven_slots)
        conv_cls = DynamicShortConv1d if getattr(config, "use_dynamic_short_conv", False) else CausalShortConv1d
        tied = (
            config.use_short_conv
            and getattr(config, "conv_tie_kv", False)
            and self.k_proj is not None
            and self.v_proj is not None
            and v_width == width
        )
        self.tied_kv_conv = TiedKVShortConv(width, config.conv_kernel_size) if tied else None
        self.qkvo_rope = (
            RotaryEmbedding(config.head_dim, base=config.rope_base) if getattr(config, "use_qkvo_rope", False) else None
        )
        has_proj = {"q": self.q_proj is not None, "k": self.k_proj is not None, "v": self.v_proj is not None}
        conv_widths = {"q": width, "k": width, "v": v_width}
        self.convs = nn.ModuleDict(
            {
                name: conv_cls(conv_widths[name], config.conv_kernel_size)
                for name, enabled in (("q", config.conv_on_q), ("k", config.conv_on_k), ("v", config.conv_on_v))
                if config.use_short_conv and enabled and has_proj[name] and not (tied and name in {"k", "v"})
            }
        )
        self.replay_cache = (
            ReplaySSMCache(checkpoint_interval=max(1, config.chunk_size))
            if getattr(config, "replay_ssm", False)
            else None
        )
        self.last_telemetry: dict[str, float] = {}

    def set_step(self, step: int) -> None:
        if self.qkvo_rope is not None and callable(getattr(self.qkvo_rope, "set_step", None)):
            self.qkvo_rope.set_step(step)

    def _apply(self, fn, recurse=True):
        # Module.bfloat16()/half() must not quantize the decay parameter island,
        # while meta -> to_empty() and DTensor/FakeTensor transforms must remain intact.
        result = super()._apply(fn, recurse=recurse)
        from torch._subclasses.fake_tensor import is_fake

        for attr in ("A_log", "mamba1_A_log"):
            param = getattr(self, attr, None)
            if param is None:
                continue
            if (
                not param.is_meta
                and not is_fake(param)
                and not hasattr(param, "to_local")
                and param.dtype != torch.float32
            ):
                param.data = param.data.to(dtype=torch.float32)
            grad = param.grad
            if (
                grad is not None
                and not grad.is_meta
                and not is_fake(grad)
                and not hasattr(grad, "to_local")
                and grad.dtype != torch.float32
            ):
                grad.data = grad.data.to(dtype=torch.float32)
        return result

    @staticmethod
    def _param_dtype(layer):
        for param in layer.parameters():
            return param.dtype
        return torch.float32

    @classmethod
    def _project(cls, layer, x):
        return layer(x.to(cls._param_dtype(layer)))

    def _rms(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config.norm_eps)

    @staticmethod
    def _rotate_state(state, angle):
        """Real representation of complex rotations on pairs of key channels."""
        pairs = angle.shape[-1]
        paired = state[..., : 2 * pairs, :].reshape(*state.shape[:-2], pairs, 2, state.shape[-1])
        a, b = paired.unbind(-2)
        c, s = angle.cos().unsqueeze(-1), angle.sin().unsqueeze(-1)
        rotated = torch.stack((c * a - s * b, s * a + c * b), -2).flatten(-3, -2)
        return torch.cat((rotated, state[..., 2 * pairs :, :]), -2)

    @staticmethod
    def _rotate_vec(vec, angle):
        """Rotate pairs along the feature dimension matching _rotate_state on key channels."""
        pairs = angle.shape[-1]
        paired = vec[..., : 2 * pairs].reshape(*vec.shape[:-1], pairs, 2)
        a, b = paired.unbind(-1)
        c, s = angle.cos(), angle.sin()
        rotated = torch.stack((c * a - s * b, s * a + c * b), -1).flatten(-2, -1)
        return torch.cat((rotated, vec[..., 2 * pairs :]), -1)

    def _mamba3_chunkwise(self, q, k, v, log_a, dt, mix, angles, initial_state=None):
        """Exact chunkwise parallel Mamba-3 scan with O(log nc) Hillis-Steele inter-chunk composition."""
        b, h, t, d = q.shape
        vd = v.shape[-1]
        state = q.new_zeros(b, h, d, vd) if initial_state is None else initial_state.float()
        if t == 0:
            return v.new_empty(b, h, 0, vd), state
        k_prev = torch.cat([torch.zeros_like(k[:, :, :1]), k[:, :, :-1]], dim=2)
        v_prev = torch.cat([torch.zeros_like(v[:, :, :1]), v[:, :, :-1]], dim=2)
        chunk = max(1, int(self.config.chunk_size))
        rem = t % chunk
        pad = (chunk - rem) % chunk
        if pad:
            q, k, v, k_prev, v_prev, log_a, dt, mix, angles = (
                F.pad(tensor, (0, 0, 0, pad)) for tensor in (q, k, v, k_prev, v_prev, log_a, dt, mix, angles)
            )
        t_pad = t + pad
        nc, n = t_pad // chunk, chunk
        q_c = q.reshape(b, h, nc, n, d)
        k_c = k.reshape(b, h, nc, n, d)
        v_c = v.reshape(b, h, nc, n, vd)
        kp_c = k_prev.reshape(b, h, nc, n, d)
        vp_c = v_prev.reshape(b, h, nc, n, vd)
        log_a_c = log_a.reshape(b, h, nc, n, 1)
        dt_c = dt.reshape(b, h, nc, n, 1)
        mix_c = mix.reshape(b, h, nc, n, 1)
        ang_c = angles.reshape(b, h, nc, n, angles.shape[-1])

        phi = ang_c.cumsum(dim=3, dtype=torch.float32)
        phi_prev = phi - ang_c
        g = log_a_c.cumsum(dim=3, dtype=torch.float32)

        q_rot = self._rotate_vec(q_c, -phi)
        k1 = (dt_c * mix_c) * self._rotate_vec(k_c, -phi)
        k2 = (dt_c * (1.0 - mix_c) * log_a_c.exp()) * self._rotate_vec(kp_c, -phi_prev)

        causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
        diff = (g.unsqueeze(4) - g.unsqueeze(3)).squeeze(-1)
        w2d = diff.masked_fill(~causal, 0.0).exp() * causal
        out_intra = ((q_rot @ k1.transpose(-1, -2)) * w2d) @ v_c + ((q_rot @ k2.transpose(-1, -2)) * w2d) @ vp_c

        g_last = g[:, :, :, -1:, :]
        w_end = (g_last - g).exp()
        u_frame0 = (k1 * w_end).transpose(-1, -2) @ v_c + (k2 * w_end).transpose(-1, -2) @ vp_c
        theta_scan = phi[:, :, :, -1, :]
        a_scan = g_last.exp()
        s_scan = self._rotate_state(u_frame0, theta_scan)
        if initial_state is not None:
            s0_step0 = (
                a_scan[:, :, :1] * self._rotate_state(state.unsqueeze(2), theta_scan[:, :, :1]) + s_scan[:, :, :1]
            )
            s_scan = torch.cat([s0_step0, s_scan[:, :, 1:]], dim=2)
        step = 1
        while step < nc:
            a_prev, th_prev, s_prev = a_scan[:, :, :-step], theta_scan[:, :, :-step], s_scan[:, :, :-step]
            a_curr, th_curr, s_curr = a_scan[:, :, step:], theta_scan[:, :, step:], s_scan[:, :, step:]
            a_scan = torch.cat([a_scan[:, :, :step], a_curr * a_prev], dim=2)
            theta_scan = torch.cat([theta_scan[:, :, :step], th_curr + th_prev], dim=2)
            s_scan = torch.cat([s_scan[:, :, :step], a_curr * self._rotate_state(s_prev, th_curr) + s_curr], dim=2)
            step *= 2
        prev_states = torch.cat([state.unsqueeze(2), s_scan[:, :, :-1]], dim=2)
        out_inter = g.exp() * (q_rot @ prev_states)
        out = (out_intra + out_inter).reshape(b, h, t_pad, vd)[:, :, :t]
        return out, s_scan[:, :, -1]

    def _affine_scan(self, q, keys, rates, values, mode, *, append=None):
        """Apply rank-one affine transitions in O(T * rank * D * V).

        Both execution modes carry the same exact state across chunk boundaries.
        Keys have shape B,H,T,rank,D; values have shape B,H,T,V.
        """
        b, h, t, d = q.shape
        state = q.new_zeros(b, h, d, values.shape[-1])
        outputs = []
        chunk = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, chunk):
            for i in range(start, min(t, start + chunk)):
                for r in range(keys.shape[-2]):
                    u = keys[:, :, i, r]
                    read = (u.unsqueeze(-2) @ state).squeeze(-2)
                    error = values[:, :, i] - read if append is None else -read
                    state = state + rates[:, :, i, r, None, None] * u.unsqueeze(-1) * error.unsqueeze(-2)
                if append is not None:
                    state = state + append[:, :, i]
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
        return (torch.stack(outputs, 2) if outputs else values.new_empty(b, h, 0, values.shape[-1])), state

    @staticmethod
    def _orthogonalize(update):
        """Five Newton-Schulz polar iterations, in FP32 including normalization."""
        z = update / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        # Use the smaller Gram matrix for the rectangular first layer.
        transposed = z.shape[-2] > z.shape[-1]
        if transposed:
            z = z.transpose(-1, -2)
        for _ in range(5):
            z = 1.5 * z - 0.5 * (z @ z.transpose(-1, -2)) @ z
        return z.transpose(-1, -2) if transposed else z

    @staticmethod
    def _mlp_read(key, w1, w2):
        pre = (key.unsqueeze(-2) @ w1).squeeze(-2)
        gate, up = pre.chunk(2, -1)
        hidden = F.silu(gate) * up
        return (hidden.unsqueeze(-2) @ w2).squeeze(-2), (gate, up, hidden)

    def _mlp_gradient(self, key, value, w1, w2, negative_dot=False):
        prediction, (gate, up, hidden) = self._mlp_read(key, w1, w2)
        error = -value if negative_dot else prediction - value
        grad2 = hidden.unsqueeze(-1) * error.unsqueeze(-2)
        dh = (error.unsqueeze(-2) @ w2.transpose(-1, -2)).squeeze(-2)
        sig = gate.sigmoid()
        dgate = dh * up * sig * (1.0 + gate * (1.0 - sig))
        dup = dh * F.silu(gate)
        grad1 = key.unsqueeze(-1) * torch.cat((dgate, dup), -1).unsqueeze(-2)
        return grad1, grad2

    @staticmethod
    def _pack_state(state):
        if isinstance(state, Tensor):
            return state.float()
        if all(s.shape == state[0].shape for s in state):
            return torch.stack([s.float() for s in state], dim=2)
        b, h = state[0].shape[:2]
        return torch.cat([s.float().reshape(b, h, -1) for s in state], dim=-1)

    @staticmethod
    def _unpack_state(initial_state, shapes, device):
        if initial_state is None:
            return tuple(torch.zeros(shape, device=device, dtype=torch.float32) for shape in shapes)
        if isinstance(initial_state, (tuple, list)):
            if len(initial_state) != len(shapes):
                raise ValueError(f"Expected {len(shapes)} state tensors, got {len(initial_state)}")
            return tuple(
                s.to(device=device, dtype=torch.float32).reshape(shape) for s, shape in zip(initial_state, shapes)
            )
        packed = initial_state.to(device=device, dtype=torch.float32)
        if len(shapes) == 1:
            return (packed.reshape(shapes[0]),)
        if all(s == shapes[0] for s in shapes):
            return tuple(packed.unbind(dim=2))
        b, h = shapes[0][:2]
        flat = packed.reshape(b, h, -1)
        sizes = [math.prod(shape[2:]) for shape in shapes]
        return tuple(chunk.reshape(shape) for chunk, shape in zip(flat.split(sizes, dim=-1), shapes))

    @staticmethod
    def _state_norm(state):
        if isinstance(state, Tensor):
            return state.float().norm()
        return sum((s.float().square().sum() for s in state), state[0].new_zeros((), dtype=torch.float32)).sqrt()

    @staticmethod
    def _solve_chebyshev(gram: Tensor, lamb: Tensor, rhs: Tensor, n_iters: int) -> Tensor:
        """Solve (gram + lamb * I) x = rhs via Chebyshev semi-iterative steps in FP32."""
        fro = gram.square().sum(dim=(-2, -1)).clamp_min(1e-12).sqrt()
        c = 0.5 * fro.unsqueeze(-1)
        d = (lamb + 0.5 * fro).unsqueeze(-1).clamp_min(1e-6)
        c_over_d_sq = (c / d).square()
        x_prev = torch.zeros_like(rhs)
        x_curr = rhs / d
        nu = torch.ones_like(d)
        for _step in range(1, max(1, n_iters)):
            ax = torch.einsum("bhij,bhj->bhi", gram, x_curr) + lamb.unsqueeze(-1) * x_curr
            residual = rhs - ax
            nu = (2.0 - c_over_d_sq / nu).clamp_min(1e-6)
            gamma = 2.0 / nu
            x_next = gamma * (x_curr + residual / d) + (1.0 - gamma) * x_prev
            x_prev, x_curr = x_curr, x_next
        return x_curr

    def _slot_gsa(self, x, mode, q, k, v, initial_state=None):
        """Two-pass bounded-slot recurrence for ABC and Raven."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        kind = self.mixer_type
        m = self.abc_slots if kind == "abc" else self.raven_slots
        (h_k, h_v) = self._unpack_state(initial_state, ((b, h, d, m), (b, h, m, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (h_k, h_v)
        s_logits = self._project(self.slot_proj, x).float().reshape(b, t, h, m).transpose(1, 2)
        if kind == "abc":
            z = s_logits.logcumsumexp(dim=2)
            z_prev = torch.cat((z[:, :, :1], z[:, :, :-1]), dim=2)
            decay = (z_prev - z).exp()
            s_write = (s_logits - z).exp()
        else:
            # Raven slot recurrence with top-k gated forgetting.
            f = -F.softplus(s_logits)
            router = self._project(self.raven_router, x).float().reshape(b, t, h, m).transpose(1, 2).sigmoid()
            topk_idx = router.topk(self.raven_top_k, dim=-1).indices
            mask = torch.zeros_like(router).scatter(-1, topk_idx, 1.0)
            s_multihot = router * mask
            f_gated = f * s_multihot
            decay = f_gated.exp()
            s_write = 1.0 - decay
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        inv_sqrt_d = d**-0.5
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                dec_i = decay[:, :, i]
                sw_i = s_write[:, :, i]
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                h_k = dec_i.unsqueeze(-2) * h_k + ki.unsqueeze(-1) * sw_i.unsqueeze(-2)
                if kind == "abc":
                    o_k = torch.einsum("bhd,bhdm->bhm", qi, h_k)
                    q_v = o_k.softmax(dim=-1)
                    h_v = dec_i.unsqueeze(-1) * h_v + sw_i.unsqueeze(-1) * vi.unsqueeze(-2)
                    o_v = torch.einsum("bhm,bhmv->bhv", q_v, h_v)
                else:
                    h_v = dec_i.unsqueeze(-1) * h_v + sw_i.unsqueeze(-1) * vi.unsqueeze(-2)
                    o_k = torch.einsum("bhd,bhdm->bhm", qi, h_k) * inv_sqrt_d
                    q_v = o_k.softmax(dim=-1)
                    o_v = torch.einsum("bhm,bhmv->bhv", q_v, h_v)
                outputs.append(o_v)
        return torch.stack(outputs, dim=2), (h_k, h_v)

    def _poly_linear_attn(self, q, k, v, mode, initial_state=None):
        """Causal normalized linear attention for Based and ReBased."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        if self.mixer_type == "based":
            qf = self._rms(F.linear(q, self.based_q_proj.weight.float()))
            kf = self._rms(F.linear(k, self.based_k_proj.weight.float()))
            f_dim = self.based_dim
            s1 = f_dim**-0.5
            s2 = (2.0**-0.5) / f_dim

            def phi(z):
                ones = z.new_ones(*z.shape[:-1], 1)
                quad = (z.unsqueeze(-1) * z.unsqueeze(-2)).flatten(-2)
                return torch.cat((ones, z * s1, quad * s2), dim=-1)

            phi_q, phi_k = phi(qf), phi(kf)
        else:
            gamma = self.rebased_gamma.float()[None]
            beta_p = self.rebased_beta.float()[None]
            phi_q = (gamma * self._rms(q) + beta_p).square()
            phi_k = (gamma * self._rms(k) + beta_p).square()
        p = phi_q.shape[-1]
        (state, z_vec) = self._unpack_state(initial_state, ((b, h, p, v_dim), (b, h, p)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, z_vec)
        outputs = []
        if mode == "chunkwise":
            chunk = self.config.chunk_size
            for start in range(0, t, chunk):
                stop = min(start + chunk, t)
                pqc = phi_q[:, :, start:stop]
                pkc = phi_k[:, :, start:stop]
                vc = v[:, :, start:stop]
                n = stop - start
                causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
                attn = torch.einsum("bhip,bhjp->bhij", pqc, pkc).masked_fill(~causal, 0.0)
                num = attn @ vc + torch.einsum("bhip,bhpv->bhiv", pqc, state)
                den = (
                    attn.sum(dim=-1, keepdim=True) + torch.einsum("bhip,bhp->bhi", pqc, z_vec).unsqueeze(-1)
                ).clamp_min(1e-6)
                outputs.append(num / den)
                state = state + torch.einsum("bhjp,bhjv->bhpv", pkc, vc)
                z_vec = z_vec + pkc.sum(dim=2)
            return torch.cat(outputs, dim=2), (state, z_vec)
        for i in range(t):
            pqi, pki, vi = phi_q[:, :, i], phi_k[:, :, i], v[:, :, i]
            state = state + pki.unsqueeze(-1) * vi.unsqueeze(-2)
            z_vec = z_vec + pki
            num = torch.einsum("bhp,bhpv->bhv", pqi, state)
            den = (pqi * z_vec).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            outputs.append(num / den)
        return torch.stack(outputs, dim=2), (state, z_vec)

    def _lightnet(self, x, mode, q, k, v, initial_state=None):
        """Multiplicative logcumsumexp decay recurrence."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state,) = self._unpack_state(initial_state, ((b, h, d, v_dim),), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), state
        s = self._project(self.decay_proj, x).float().reshape(b, t, h, 1).transpose(1, 2)
        z = s.logcumsumexp(dim=2)
        z_prev = torch.cat((z[:, :, :1], z[:, :, :-1]), dim=2)
        decay = (z_prev - z).exp()
        u_weight = (s - z).exp()
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                state = decay[:, :, i].unsqueeze(-1) * state + u_weight[:, :, i].unsqueeze(-1) * outer[:, :, i]
                outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, i], state))
        return torch.stack(outputs, dim=2), state

    def _hgrn(self, x, mode, v, log_a, initial_state=None):
        """Hierarchical gated vector RNN (v1)."""
        b, h, t, d = v.shape
        (state,) = self._unpack_state(initial_state, ((b, h, d),), v.device)
        if t == 0:
            return v.new_empty(b, h, 0, d), state
        f = log_a.exp()
        v_act = F.silu(v)
        g = self._project(self.gate_proj, x).float().reshape(b, t, h, d).transpose(1, 2).sigmoid()
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                fi = f[:, :, i]
                state = fi * state + (1.0 - fi) * v_act[:, :, i]
                outputs.append(g[:, :, i] * state)
        return torch.stack(outputs, dim=2), state

    def _mamba1(self, x, mode, v, log_a, initial_state=None, mamba1_conv_buf=None):
        """Selective diagonal SSM (Mamba-1)."""
        b, h, t, d = v.shape
        n_state = self.mamba1_d_state
        (state,) = self._unpack_state(initial_state, ((b, h, d, n_state),), v.device)
        new_conv_buf = None
        if t == 0:
            return v.new_empty(b, h, 0, d), state, new_conv_buf
        x_ssm = v
        if t > 0 and self.mamba1_conv is not None:
            flat = x_ssm.transpose(1, 2).reshape(b, t, h * d).to(self.mamba1_conv.conv.weight.dtype)
            conv_out, new_conv_buf = _apply_conv1d_step(
                self.mamba1_conv.conv, flat, mamba1_conv_buf, self.config.conv_kernel_size
            )
            x_ssm = conv_out.reshape(b, t, h, d).transpose(1, 2).float()
        dt = -log_a
        a_diag = -self.mamba1_A_log.float().exp()[None, :, None, :]
        b_proj = self._project(self.mamba1_B_proj, x).float().reshape(b, t, h, n_state).transpose(1, 2)
        c_proj = self._project(self.mamba1_C_proj, x).float().reshape(b, t, h, n_state).transpose(1, 2)
        d_skip = self.mamba_D.float()[None, :, None]
        z_gate = F.silu(self._project(self.mamba_z_proj, x).float().reshape(b, t, h, d).transpose(1, 2))
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                dt_i = dt[:, :, i].unsqueeze(-1)
                xi = x_ssm[:, :, i]
                decay = (dt_i * a_diag).exp()
                inp = (dt_i * b_proj[:, :, i].unsqueeze(-2)) * xi.unsqueeze(-1)
                state = decay * state + inp
                y = (state * c_proj[:, :, i].unsqueeze(-2)).sum(dim=-1) + d_skip * xi
                outputs.append(y * z_gate[:, :, i])
        return torch.stack(outputs, dim=2), state, new_conv_buf

    def _rwkv6(self, x, mode, v0=None, v_aug=None, initial_state=None):
        """RWKV-6 Finch: token-shifted projections, dynamic LoRA decay, and u-bonus."""
        b, t, _ = x.shape
        h, d = self.n_heads, self.head_dim
        (state,) = self._unpack_state(initial_state, ((b, h, d, d),), x.device)
        if t == 0:
            empty = x.new_empty(b, h, 0, d, dtype=torch.float32)
            return empty, state, empty, empty, empty
        xf = x.float()
        x_prev = torch.cat((xf.new_zeros(b, 1, xf.shape[-1]), xf[:, :-1]), dim=1)
        x_r, x_k, x_v, x_w, x_g = (torch.lerp(xf, x_prev, self.rwkv6_mu[idx].float()) for idx in range(5))

        def proj_head(layer, src, conv_name):
            z = self._project(layer, src)
            if t > 0 and conv_name in self.convs:
                z = self.convs[conv_name](z)
            return z.reshape(b, t, h, d).transpose(1, 2).float()

        r = proj_head(self.q_proj, x_r, "q")
        k = proj_head(self.k_proj, x_k, "k")
        v = proj_head(self.v_proj, x_v, "v")
        if t > 0 and self.tied_kv_conv is not None:

            def flat(z):
                return z.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim).to(self._param_dtype(self.k_proj))

            k_c, v_c = self.tied_kv_conv(flat(k), flat(v))
            k = k_c.reshape(b, t, h, d).transpose(1, 2).float()
            v = v_c.reshape(b, t, h, d).transpose(1, 2).float()
        r, k = F.normalize(r, dim=-1), F.normalize(k, dim=-1)
        if v0 is not None:
            vv0 = v0.reshape(b, t, h, d).transpose(1, 2).float() if v0.ndim == 3 else v0.float()
            v = (v + vv0) * 0.5
        if v_aug is not None:
            vva = v_aug.reshape(b, t, h, d).transpose(1, 2).float() if v_aug.ndim == 3 else v_aug.float()
            v = v + vva
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(t, device=x.device, dtype=torch.float32)
            r, k, v = apply_qkvo_rotary(r, k, v, cos, sin)
        w_lora = self._project(self.rwkv6_w2, torch.tanh(self._project(self.rwkv6_w1, x_w).float()))
        w_lora = w_lora.float().reshape(b, t, h, d).transpose(1, 2)
        w_exp = (self.rwkv6_w_base.float()[None, :, None, :] + w_lora).clamp(-10.0, 5.0)
        w = (-w_exp.exp()).exp()
        g = self._project(self.rwkv6_g_proj, x_g).float().reshape(b, t, h, d).transpose(1, 2)
        u_bonus = self.rwkv6_u.float()[None]
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                ri, ki, vi, wi = r[:, :, i], k[:, :, i], v[:, :, i], w[:, :, i]
                u_kv = (u_bonus * ki).unsqueeze(-1) * vi.unsqueeze(-2)
                outputs.append(torch.einsum("bhd,bhdv->bhv", ri, state + u_kv))
                state = wi.unsqueeze(-1) * state + ki.unsqueeze(-1) * vi.unsqueeze(-2)
        return torch.stack(outputs, dim=2), state, w, v, g

    def _rwkv7_full(self, x, mode, v0=None, v_aug=None, initial_state=None, prev_x=None, conv_state=None):
        """RWKV-7 Goose: per-projection token shift, LoRA decay/rate/v0/g gates, and vector-gated delta."""
        b, t, _ = x.shape
        h, d, vd = self.n_heads, self.head_dim, self.v_head_dim
        (state,) = self._unpack_state(initial_state, ((b, h, d, vd),), x.device)
        new_conv_state: dict[str, Tensor] = {}
        if t == 0:
            empty = x.new_empty(b, h, 0, vd, dtype=torch.float32)
            return empty, state, empty, empty, empty, new_conv_state
        xf = x.float()
        x_p0 = xf.new_zeros(b, 1, xf.shape[-1]) if prev_x is None else prev_x.to(device=x.device, dtype=torch.float32)
        x_prev = torch.cat((x_p0, xf[:, :-1]), dim=1)
        x_r, x_k, x_v, x_w, x_a, x_g = (torch.lerp(xf, x_prev, self.rwkv7_mu[idx].float()) for idx in range(6))
        ksize = self.config.conv_kernel_size

        def proj_head(layer, src, conv_name, out_dim):
            z = self._project(layer, src)
            if t > 0 and conv_name in self.convs:
                prev_buf = None if conv_state is None else conv_state.get(conv_name)
                z, new_conv_state[conv_name] = _apply_conv_module_step(self.convs[conv_name], z, prev_buf, ksize)
            return z.reshape(b, t, h, out_dim).transpose(1, 2).float()

        r = proj_head(self.q_proj, x_r, "q", d)
        k = proj_head(self.k_proj, x_k, "k", d)
        v = proj_head(self.v_proj, x_v, "v", vd)
        if t > 0 and self.tied_kv_conv is not None:

            def flat(z):
                return z.transpose(1, 2).reshape(b, t, h * d).to(self._param_dtype(self.k_proj))

            k_flat, new_conv_state["k"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(k), None if conv_state is None else conv_state.get("k"), ksize
            )
            v_flat, new_conv_state["v"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(v), None if conv_state is None else conv_state.get("v"), ksize
            )
            k = k_flat.reshape(b, t, h, d).transpose(1, 2).float()
            v = v_flat.reshape(b, t, h, vd).transpose(1, 2).float()
        qk_mode = getattr(self.config, "linear_qk_norm", "default")
        if qk_mode in ("default", "l2"):
            r, k = F.normalize(r, dim=-1), F.normalize(k, dim=-1)
        elif qk_mode == "rmsnorm":
            r, k = self._rms(r), self._rms(k)
        if v0 is not None:
            vv0 = v0.reshape(b, t, h, -1).transpose(1, 2).float() if v0.ndim == 3 else v0.float()
            if vv0.shape[-1] != vd:
                vv0 = F.pad(vv0, (0, max(0, vd - vv0.shape[-1])))[..., :vd]
            if hasattr(self, "rwkv7_v1"):
                v_gate = (
                    self.rwkv7_v0.float()[None, :, None, :]
                    + self._project(self.rwkv7_v2, self._project(self.rwkv7_v1, x_v))
                    .float()
                    .reshape(b, t, h, vd)
                    .transpose(1, 2)
                ).sigmoid()
                v = torch.lerp(v, vv0, v_gate)
            else:
                v = (v + vv0) * 0.5
        if v_aug is not None:
            vva = v_aug.reshape(b, t, h, -1).transpose(1, 2).float() if v_aug.ndim == 3 else v_aug.float()
            if vva.shape[-1] != vd:
                vva = F.pad(vva, (0, max(0, vd - vva.shape[-1])))[..., :vd]
            v = v + vva
        w_lora = self._project(self.rwkv7_w2, torch.tanh(self._project(self.rwkv7_w1, x_w).float())).float()
        w_lora = w_lora.reshape(b, t, h, d).transpose(1, 2)
        w = (-(self.rwkv7_w0.float()[None, :, None, :] + w_lora).clamp(-10.0, 5.0).exp()).exp()
        a_lora = self._project(self.rwkv7_a2, self._project(self.rwkv7_a1, x_a).float()).float()
        a_lora = a_lora.reshape(b, t, h, d).transpose(1, 2)
        a = (self.rwkv7_a0.float()[None, :, None, :] + a_lora).sigmoid()
        g = self._project(self.rwkv7_g2, torch.sigmoid(self._project(self.rwkv7_g1, x_g).float())).float()
        g = g.reshape(b, t, h, vd).transpose(1, 2)
        replacement = F.normalize(
            self._project(self.replace_proj, x_k).float().reshape(b, t, h, d).transpose(1, 2), dim=-1
        )
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                u = replacement[:, :, i]
                read = ((a[:, :, i] * u).unsqueeze(-2) @ state).squeeze(-2)
                state = w[:, :, i].unsqueeze(-1) * state - u.unsqueeze(-1) * read.unsqueeze(-2) + outer[:, :, i]
                outputs.append((r[:, :, i, None, :] @ state).squeeze(-2))
        return torch.stack(outputs, dim=2), state, w, a, v, g, new_conv_state

    def _precond_delta(self, x, mode, q, k, v, log_a, beta, initial_state=None):
        """Diagonal ATK preconditioner with GDN or KDA delta-rule update."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state, atk) = self._unpack_state(initial_state, ((b, h, d, v_dim), (b, h, d)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, atk)
        g_atk = -F.softplus(self._project(self.atk_decay_proj, x).float().reshape(b, t, h, 1).transpose(1, 2))
        beta_atk = self._project(self.atk_beta_proj, x).float().reshape(b, t, h, 1).transpose(1, 2).sigmoid()
        squash_x = max(1.0 + 1e-6, float(getattr(self.config, "precond_squash_x", 1.5)))
        log_squash_x = math.log(squash_x)
        if mode == "chunkwise":
            chunk = min(self.config.chunk_size, 32) if self.mixer_type == "precond_kda" else self.config.chunk_size
            nc = (t + chunk - 1) // chunk
            t_pad = nc * chunk
            pad_t = t_pad - t
            g_pad = F.pad(g_atk, (0, 0, 0, pad_t)) if pad_t else g_atk
            u = beta_atk * k.square()
            u_pad = F.pad(u, (0, 0, 0, pad_t)) if pad_t else u
            g_c = g_pad.reshape(b, h, nc, chunk, 1)
            u_c = u_pad.reshape(b, h, nc, chunk, d)
            p = g_c.cumsum(dim=3, dtype=torch.float32)
            causal = torch.ones(chunk, chunk, device=q.device, dtype=torch.bool).tril()
            diff = (p.unsqueeze(4) - p.unsqueeze(3)).squeeze(-1)
            w = diff.masked_fill(~causal[None, None, None], 0).exp() * causal[None, None, None]
            local = w @ u_c
            a_scan = p[:, :, :, -1, :].exp()
            s_scan = local[:, :, :, -1, :]
            s_scan = torch.cat([a_scan[:, :, :1] * atk.unsqueeze(2) + s_scan[:, :, :1], s_scan[:, :, 1:]], dim=2)
            step = 1
            while step < nc:
                a_prev, s_prev = a_scan[:, :, :-step], s_scan[:, :, :-step]
                a_curr, s_curr = a_scan[:, :, step:], s_scan[:, :, step:]
                a_scan = torch.cat([a_scan[:, :, :step], a_curr * a_prev], dim=2)
                s_scan = torch.cat([s_scan[:, :, :step], a_curr * s_prev + s_curr], dim=2)
                step *= 2
            prev_atk = torch.cat([atk.unsqueeze(2), s_scan[:, :, :-1]], dim=2)
            atk_all = (p.exp() * prev_atk.unsqueeze(3) + local).reshape(b, h, t_pad, d)[:, :, :t]
            atk_final = atk_all[:, :, -1]
            log_scale = self.log_atk_scale.float()[None, :, None, :]
            ell = (atk_all + 1e-6).log()
            r = ell - log_scale
            s = r / (1.0 + r.abs())
            m_pre = (-log_squash_x * s).exp()
            k_pre = k * m_pre
            out, state_out = self._chunkwise(
                q, k, v, log_a, beta, k_pre, initial_state=state if initial_state is not None else None
            )
            return out, (state_out, atk_final)
        log_scale = self.log_atk_scale.float()[None]
        outputs = []
        block = 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                atk = g_atk[:, :, i].exp() * atk + beta_atk[:, :, i] * ki.square()
                ell = (atk + 1e-6).log()
                r = ell - log_scale
                s = r / (1.0 + r.abs())
                m_pre = (-log_squash_x * s).exp()
                k_pre = ki * m_pre
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                err = vi - torch.einsum("bhd,bhdv->bhv", ki, state)
                state = state + k_pre.unsqueeze(-1) * (beta[:, :, i] * err).unsqueeze(-2)
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), (state, atk)

    def _momentum_deltanet(self, x, mode, q, k, v, log_a, beta, initial_state=None):
        """Momentum DeltaNet (arXiv:2605.05838) with dual matrix state (S, M)."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state, mom) = self._unpack_state(initial_state, ((b, h, d, v_dim), (b, h, d, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (state, mom)
        p = F.normalize(self._project(self.momentum_p_proj, x).float().reshape(b, t, h, d).transpose(1, 2), dim=-1)
        mu = (
            (-F.softplus(self._project(self.momentum_mu_proj, x).float().reshape(b, t, h, 1).transpose(1, 2)))
            .clamp_min(-2.0)
            .exp()
        )
        eta_raw = self._project(self.momentum_eta_proj, x).float().reshape(b, t, h, 1).transpose(1, 2).sigmoid() * 1.5
        eta = torch.minimum(eta_raw, float(self.config.beta_max) / beta.clamp_min(1e-6))
        alpha = log_a.exp()
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi, pi = q[:, :, i], k[:, :, i], v[:, :, i], p[:, :, i]
                w = torch.einsum("bhd,bhdv->bhv", pi, state) - vi
                mom = mu[:, :, i].unsqueeze(-1) * mom + (eta[:, :, i] * ki).unsqueeze(-1) * w.unsqueeze(-2)
                state = alpha[:, :, i].unsqueeze(-1) * state - beta[:, :, i].unsqueeze(-1) * mom
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), (state, mom)

    def _gka(self, x, mode, q, k, v, log_a, initial_state=None):
        """Gated KalmaNet solving (H_kk + lamb * I) x = q via Chebyshev steps."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (h_kk, h_kv) = self._unpack_state(initial_state, ((b, h, d, d), (b, h, d, v_dim)), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), (h_kk, h_kv)
        gk = -F.softplus(self._project(self.gka_gk_proj, x).float().reshape(b, t, h, 1).transpose(1, 2))
        ridge_ratio = self.gka_ridge_logit.float().sigmoid()[None, :]
        n_iters = int(getattr(self.config, "gka_cheb_iters", 8))
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                h_kk = gk[:, :, i].exp().unsqueeze(-1) * h_kk + ki.unsqueeze(-1) * ki.unsqueeze(-2)
                h_kv = log_a[:, :, i].exp().unsqueeze(-1) * h_kv + ki.unsqueeze(-1) * vi.unsqueeze(-2)
                fro = h_kk.square().sum(dim=(-2, -1)).clamp_min(1e-12).sqrt()
                lamb = ridge_ratio * fro + 1e-3
                x_sol = self._solve_chebyshev(h_kk, lamb, qi, n_iters)
                outputs.append(torch.einsum("bhd,bhdm->bhm", x_sol, h_kv))
        return torch.stack(outputs, dim=2), (h_kk, h_kv)

    def _gated_oja(self, mode, q, k, v, log_a, beta, initial_state=None):
        """Normalized Gated Oja Rule."""
        b, h, t, d = q.shape
        v_dim = v.shape[-1]
        (state,) = self._unpack_state(initial_state, ((b, h, d, v_dim),), q.device)
        if t == 0:
            return v.new_empty(b, h, 0, v_dim), state
        v_hat = F.normalize(v, p=2, dim=-1)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v_hat[:, :, i]
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                err_k = ki - torch.einsum("bhdv,bhv->bhd", state, vi)
                state = state + beta[:, :, i].unsqueeze(-1) * (err_k.unsqueeze(-1) * vi.unsqueeze(-2))
                outputs.append(torch.einsum("bhd,bhdv->bhv", qi, state))
        return torch.stack(outputs, dim=2), state

    def _special(self, x, mode, q, k, v, log_a, beta, j, initial_state=None):
        """Portable algorithmic references, all states and inner updates FP32.

        Mamba-3 uses the SISO exponential-trapezoidal/complex recurrence
        (arXiv:2603.15569). LaCT uses completed-chunk negative-dot updates
        (arXiv:2505.23884); local attention belongs in the hybrid schedule.
        These are reference parameterizations, not upstream checkpoint loaders.
        """
        b, h, t, d = v.shape
        kind = self.mixer_type
        if initial_state is not None and kind in _UNSUPPORTED_INITIAL_STATE_MIXERS:
            raise NotImplementedError(f"{kind} does not support initial_state continuation")
        if kind in {"abc", "raven"}:
            return self._slot_gsa(x, mode, q, k, v, initial_state)
        if kind in {"based", "rebased"}:
            return self._poly_linear_attn(q, k, v, mode, initial_state)
        if kind == "lightnet":
            return self._lightnet(x, mode, q, k, v, initial_state)
        if kind == "hgrn":
            return self._hgrn(x, mode, v, log_a, initial_state)
        if kind == "mamba1":
            out, st, _ = self._mamba1(x, mode, v, log_a, initial_state)
            return out, st
        if kind == "rwkv6":
            out, st, _, _, _ = self._rwkv6(x, mode, initial_state=initial_state)
            return out, st
        if kind in {"precond_gdn", "precond_kda"}:
            return self._precond_delta(x, mode, q, k, v, log_a, beta, initial_state)
        if kind == "momentum_deltanet":
            return self._momentum_deltanet(x, mode, q, k, v, log_a, beta, initial_state)
        if kind == "gka":
            return self._gka(x, mode, q, k, v, log_a, initial_state)
        if kind == "gated_oja":
            return self._gated_oja(mode, q, k, v, log_a, beta, initial_state)
        if kind == "m2rnn":
            vd = v.shape[-1]
            state = q.new_zeros(b, h, d, vd) if initial_state is None else initial_state.float()
            if t == 0:
                return v.new_empty(b, h, 0, vd), state
            outer = k.unsqueeze(-1) * v.unsqueeze(-2)
            a_mat = self.m2rnn_A.float()[None, :, :, :]
            a_norm = a_mat / a_mat.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0)
            alpha = log_a.exp().unsqueeze(-1)
            outputs = []
            block = self.config.chunk_size if mode == "chunkwise" else 1
            for start in range(0, t, block):
                for i in range(start, min(t, start + block)):
                    dec_a = alpha[:, :, i] * a_norm
                    state = torch.tanh(state @ dec_a) + beta[:, :, i].unsqueeze(-1) * outer[:, :, i]
                    outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
            return torch.stack(outputs, 2), state
        if kind == "hla2":
            vd = v.shape[-1]
            state1, state2 = self._unpack_state(initial_state, ((b, h, d, vd), (b, h, d, vd)), q.device)
            if t == 0:
                return v.new_empty(b, h, 0, vd), (state1, state2)
            fn = self._chunkwise if mode == "chunkwise" else self._recurrent
            z, state1_out = fn(k, q, v, log_a, beta, q, initial_state=state1)
            out, state2_out = fn(q, k, z, log_a, beta, k, initial_state=state2)
            return out, (state1_out, state2_out)

        def projected(layer, channels):
            return self._project(layer, x).float().reshape(b, t, h, channels).transpose(1, 2)

        if kind == "mamba3" and mode == "chunkwise":
            angles = projected(self.angle_proj, d // 2)
            dt = -log_a / self.A_log.float().exp()[None, :, None]
            mix = beta / self.config.beta_max
            return self._mamba3_chunkwise(q, k, v, log_a, dt, mix, angles, initial_state=initial_state)
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        state = q.new_zeros(b, h, d, d) if initial_state is None else initial_state.float()
        outputs = []
        if kind == "comba":
            # arXiv:2506.02475 Eq. 5: independent SPLR feedback and q-d*k read.
            r = beta / self.config.beta_max
            feedback = projected(self.feedback_proj, 1).sigmoid() * r
            reads = q - self.output_feedback.float()[None] * k
            for i in range(t):
                ki = k[:, :, i]
                prediction = (ki.unsqueeze(-2) @ state).squeeze(-2)
                state = log_a[:, :, i].exp().unsqueeze(-1) * state - feedback[:, :, i].unsqueeze(-1) * ki.unsqueeze(
                    -1
                ) * prediction.unsqueeze(-2)
                state = state + r[:, :, i].unsqueeze(-1) * outer[:, :, i]
                outputs.append((reads[:, :, i, None, :] @ state).squeeze(-2))
            return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state
        if kind in {"mom", "rodimus", "ham", "cyfa", "gsa2", "kla", "eda", "deltaformer", "mlstm"}:
            return self._extended_memory(x, mode, q, k, v, log_a, beta)
        if kind in {"rwkv7", "mamba3", "deltaproduct", "path"}:
            if kind == "rwkv7":
                rate = projected(self.rate_proj, d).sigmoid()
                replacement = F.normalize(projected(self.replace_proj, d), dim=-1)
            elif kind == "mamba3":
                angles = projected(self.angle_proj, d // 2)
                dt = -log_a / self.A_log.float().exp()[None, :, None]
                mix = beta / self.config.beta_max
            else:
                rank = self.config.deltaproduct_householder if kind == "deltaproduct" else 1
                keys = F.normalize(projected(self.reflect_proj, d * rank).reshape(b, h, t, rank, d), dim=-1)
                rates = (
                    projected(self.reflect_beta_proj, rank).sigmoid() * self.config.beta_max
                    if kind == "deltaproduct"
                    else beta
                )
                return self._affine_scan(q, keys, rates, v, mode, append=outer if kind == "path" else None)
            # Apply structured transitions directly: each rank-one update costs
            # O(D*V), without composing or multiplying dense D-by-D matrices.
            for i in range(t):
                if kind == "rwkv7":
                    u = replacement[:, :, i]
                    read = ((rate[:, :, i] * u).unsqueeze(-2) @ state).squeeze(-2)
                    state = (
                        log_a[:, :, i].exp().unsqueeze(-1) * state
                        - u.unsqueeze(-1) * read.unsqueeze(-2)
                        + outer[:, :, i]
                    )
                elif kind == "mamba3":
                    decay = log_a[:, :, i].exp().unsqueeze(-1)
                    state = decay * self._rotate_state(state, angles[:, :, i])
                    previous = outer[:, :, i - 1] if i else torch.zeros_like(state)
                    transported = decay * self._rotate_state(previous, angles[:, :, i])
                    state = state + dt[:, :, i].unsqueeze(-1) * (
                        mix[:, :, i].unsqueeze(-1) * outer[:, :, i] + (1 - mix[:, :, i]).unsqueeze(-1) * transported
                    )
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
            return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state
        if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
            if t == 0:
                return v.new_empty(b, h, 0, d), state
            kv_cum = outer.cumsum(dim=2)
            state = kv_cum[:, :, -1]
            out = (q.unsqueeze(-2) @ kv_cum).squeeze(-2)
            if kind == "elu_linear":
                denom = (q * k.cumsum(dim=2)).sum(-1, keepdim=True) + self.config.norm_eps
                out = out / denom
            return out, state
        elif kind == "gsa":
            slots = self.config.gsa_num_slots
            mk, mv = q.new_zeros(b, h, slots, d), q.new_zeros(b, h, slots, d)
            assignment = projected(self.slot_proj, slots).softmax(-1)
            for i in range(t):
                decay = log_a[:, :, i].exp().unsqueeze(-1)
                write = (1.0 - decay) * assignment[:, :, i, :, None]
                mk = decay * mk + write * k[:, :, i, None, :]
                mv = decay * mv + write * v[:, :, i, None, :]
                logits = (mk * q[:, :, i, None, :]).sum(-1) / d**0.5
                outputs.append((logits.softmax(-1).unsqueeze(-1) * mv).sum(-2))
            state = torch.stack((mk, mv), 2)
        elif kind == "mesanet":
            # Exact causal regularized least squares: (lambda I + K^T K) W=K^T V.
            ridge = F.softplus(self.ridge_log.float()) + self.config.norm_eps
            gram = torch.eye(d, device=q.device, dtype=torch.float32)[None, None] * ridge[None, :, None, None]
            gram = gram.expand(b, h, d, d)
            for i in range(t):
                ki = k[:, :, i]
                gram = gram + ki.unsqueeze(-1) * ki.unsqueeze(-2)
                state = state + outer[:, :, i]
                weights = torch.linalg.solve(gram, state)
                outputs.append((q[:, :, i, None, :] @ weights).squeeze(-2))
        elif kind == "log_linear":
            # Binary carries maintain disjoint dyadic blocks of the causal prefix.
            # Unlike an ordinary prefix sum, each scale has a learned read weight.
            levels: list[Tensor | None] = []
            for i in range(t):
                carry, level = outer[:, :, i], 0
                while level < len(levels) and levels[level] is not None:
                    carry = levels[level] + carry
                    levels[level] = None
                    level += 1
                if level == len(levels):
                    levels.append(carry)
                else:
                    levels[level] = carry
                state = torch.zeros_like(state)
                for lvl, lvl_block in enumerate(levels):
                    if lvl_block is not None:
                        index = min(lvl, self.scale_logits.shape[-1] - 1)
                        weight = 2.0 * self.scale_logits[:, index].float().sigmoid()
                        state = state + weight[None, :, None, None] * lvl_block
                outputs.append((q[:, :, i, None, :] @ state).squeeze(-2))
        elif kind in {"ttt_mlp", "lact"}:
            w1 = self.fast_w1.float().unsqueeze(0).expand(b, -1, -1, -1)
            w2 = self.fast_w2.float().unsqueeze(0).expand(b, -1, -1, -1)
            grad1, grad2 = torch.zeros_like(w1), torch.zeros_like(w2)
            for i in range(t):
                g1, g2 = self._mlp_gradient(k[:, :, i], v[:, :, i], w1, w2, negative_dot=kind == "lact")
                if kind == "ttt_mlp":
                    # Both gradients use the SAME pre-update weights.
                    w1 = w1 - self.config.ttt_lr * self.config.ttt_mlp_layer1_lr_scale * g1
                    w2 = w2 - self.config.ttt_lr * g2
                    outputs.append(self._mlp_read(q[:, :, i], w1, w2)[0])
                else:
                    outputs.append(self._mlp_read(q[:, :, i], w1, w2)[0])
                    grad1, grad2 = grad1 + g1, grad2 + g2
                    if (i + 1) % self.config.chunk_size == 0:
                        w1 = w1 - self.config.ttt_lr * self._orthogonalize(grad1 / self.config.chunk_size)
                        w2 = w2 - self.config.ttt_lr * self._orthogonalize(grad2 / self.config.chunk_size)
                        grad1, grad2 = torch.zeros_like(w1), torch.zeros_like(w2)
            state = torch.cat((w1, w2), -1)
        else:
            raise ValueError(f"No reference recurrence for {kind}")
        return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state

    def _extended_memory(self, x, mode, q, k, v, log_a, beta):
        """Small portable mechanism references, not upstream checkpoint replicas.

        Non-affine memories run exact online updates within chunk boundaries;
        chunk mode is a scheduling reference, not a parallel-kernel speed claim.
        HAM uses a dense masked buffer to avoid data-dependent shapes. KLA uses
        a diagonal covariance approximation. CyFA uses real Fourier fractional
        cyclic transport (arXiv:2609.36259, Eqs. 12, 15, 18).
        """
        b, h, t, d = q.shape
        kind = self.mixer_type

        def proj(layer, width):
            return self._project(layer, x).float().reshape(b, t, h, width).transpose(1, 2)

        state = q.new_zeros(b, h, d, d)
        rate = beta / self.config.beta_max
        if kind == "mom":
            state = q.new_zeros(b, h, self.num_memories, d, d)
            logits = proj(self.memory_router, self.num_memories)
            selected = logits.topk(self.memory_top_k, dim=-1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, selected, True)
            route = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        if kind == "eda":
            write = F.normalize(proj(self.write_proj, d), dim=-1)
        if kind in {"rodimus", "mlstm"}:
            second = proj(self.secondary_gate, 1)
        if kind == "rodimus":
            semantic = q.new_zeros(b, h, d)
        if kind in {"gsa2", "cyfa"}:
            slots = self.clock_slots if kind == "cyfa" else self.config.gsa_num_slots
            mk, mv = q.new_zeros(b, h, slots, d), q.new_zeros(b, h, slots, d)
            if kind == "gsa2":
                mk = F.normalize(self.slot_keys.float(), dim=-1)[None].expand(b, -1, -1, -1)
                assignment = proj(self.slot_proj, slots).softmax(-1)
            else:
                clock = proj(self.clock_proj, 1).sigmoid()
                positions = torch.arange(slots, device=q.device, dtype=torch.float32)
                distance = positions[:, None] - positions[None, :]
                frequency = torch.arange(1, (slots + 1) // 2, device=q.device, dtype=torch.float32) * (
                    2 * torch.pi / slots
                )
                age_zero = F.one_hot(torch.zeros((), dtype=torch.long, device=q.device), slots).to(q.dtype)
        if kind == "kla":
            covariance = q.new_ones(b, h, d)
            noise = F.softplus(proj(self.noise_proj, 2)) + self.config.norm_eps
        if kind == "ham":
            admitted = []
            threshold = getattr(self.config, "ham_surprise_threshold", 1.0)
        if kind == "mlstm":
            normalizer = q.new_zeros(b, h, d)
            stabilizer = q.new_zeros(b, h, 1)
        outputs = []
        block = self.config.chunk_size if mode == "chunkwise" else 1
        for start in range(0, t, block):
            for i in range(start, min(t, start + block)):
                qi, ki, vi = q[:, :, i], k[:, :, i], v[:, :, i]
                a, r = log_a[:, :, i].exp(), rate[:, :, i]
                if kind == "mom":
                    prediction = torch.einsum("bhd,bhedv->bhev", ki, state)
                    delta = ki[:, :, None, :, None] * (vi[:, :, None, :] - prediction).unsqueeze(-2)
                    # Nonselected memories are untouched, including their decay.
                    candidate = a[:, :, None, :, None] * state + r[:, :, None, :, None] * delta
                    state = torch.where(mask[:, :, i, :, None, None], candidate, state)
                    reads = torch.einsum("bhd,bhedv->bhev", qi, state)
                    y = (route[:, :, i, :, None] * reads).sum(-2)
                elif kind == "eda":
                    state = a.unsqueeze(-1) * state
                    prediction = torch.einsum("bhd,bhdv->bhv", ki, state)
                    error = vi - prediction
                    wi = write[:, :, i]
                    state = state + r.unsqueeze(-1) * wi.unsqueeze(-1) * error.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "rodimus":
                    semantic_gate = second[:, :, i].sigmoid()
                    semantic = semantic_gate * semantic + (1 - semantic_gate) * vi
                    # Compression and semantic-memory integration have separate timescales.
                    state = a.unsqueeze(-1) * state + (1 - a).unsqueeze(-1) * ki.unsqueeze(-1) * semantic.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "ham":
                    prediction = torch.einsum("bhd,bhdv->bhv", ki, state)
                    error = vi - prediction
                    admitted.append(error.norm(dim=-1) > threshold)
                    state = a.unsqueeze(-1) * state + r.unsqueeze(-1) * ki.unsqueeze(-1) * error.unsqueeze(-2)
                    approximate = torch.einsum("bhd,bhdv->bhv", qi, state)
                    valid = torch.stack(admitted, -1)
                    scores = torch.einsum("bhd,bhtd->bht", qi, k[:, :, : i + 1]) / d**0.5
                    probs = scores.masked_fill(~valid, -torch.finfo(scores.dtype).max).softmax(-1) * valid
                    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
                    exact = torch.einsum("bht,bhtv->bhv", probs, v[:, :, : i + 1])
                    y = torch.where(valid.any(-1, keepdim=True), exact, approximate)
                elif kind == "gsa2":
                    eta = r.unsqueeze(-1) * assignment[:, :, i, :, None]
                    response = (mk * ki.unsqueeze(-2)).sum(-1, keepdim=True)
                    # Gated Oja key learning and delta value learning share slots.
                    mk = mk + eta * response * (ki.unsqueeze(-2) - response * mk)
                    mk = F.normalize(mk, dim=-1)
                    mv = mv + eta * (vi.unsqueeze(-2) - mv)
                    weights = (mk * qi.unsqueeze(-2)).sum(-1).softmax(-1)
                    y = (weights.unsqueeze(-1) * mv).sum(-2)
                    state = torch.stack((mk, mv), 2)
                elif kind == "cyfa":
                    phase = (distance - clock[:, :, i, :, None])[..., None] * frequency
                    transport = (1 + 2 * phase.cos().sum(-1)) / slots
                    mk = a.unsqueeze(-1) * (transport @ mk) + r.unsqueeze(-1) * age_zero[
                        None, None, :, None
                    ] * ki.unsqueeze(-2)
                    mv = a.unsqueeze(-1) * (transport @ mv) + r.unsqueeze(-1) * age_zero[
                        None, None, :, None
                    ] * vi.unsqueeze(-2)
                    read_keys = self.clock_readout.float()[None] @ mk
                    read_values = self.clock_readout.float()[None] @ mv
                    weights = ((read_keys * qi.unsqueeze(-2)).sum(-1) / d**0.5).softmax(-1)
                    y = (weights.unsqueeze(-1) * read_values).sum(-2)
                    state = torch.stack((mk, mv), 2)
                elif kind == "kla":
                    covariance = a.square() * covariance + noise[:, :, i, :1]
                    pk = covariance * ki
                    gain = pk / ((ki * pk).sum(-1, keepdim=True) + noise[:, :, i, 1:])
                    state = a.unsqueeze(-1) * state
                    error = vi - torch.einsum("bhd,bhdv->bhv", ki, state)
                    state = state + gain.unsqueeze(-1) * error.unsqueeze(-2)
                    covariance = (covariance - gain * pk).clamp_min(self.config.norm_eps)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state)
                elif kind == "deltaformer":
                    qs, ks = qi.softmax(-1), ki.softmax(-1)
                    state = a.unsqueeze(-1) * state
                    error = vi - torch.einsum("bhd,bhdv->bhv", ks, state)
                    state = state + r.unsqueeze(-1) * ks.unsqueeze(-1) * error.unsqueeze(-2)
                    y = torch.einsum("bhd,bhdv->bhv", qs, state)
                elif kind == "mlstm":
                    log_input = second[:, :, i]
                    log_forget = log_a[:, :, i]
                    new_stabilizer = torch.maximum(log_forget + stabilizer, log_input)
                    forget = (log_forget + stabilizer - new_stabilizer).exp()
                    ingate = (log_input - new_stabilizer).exp()
                    state = forget.unsqueeze(-1) * state + ingate.unsqueeze(-1) * ki.unsqueeze(-1) * vi.unsqueeze(-2)
                    normalizer = forget * normalizer + ingate * ki
                    log_denominator = (
                        (normalizer * qi).sum(-1, keepdim=True).abs().clamp_min(self.config.norm_eps).log()
                    )
                    log_denominator = torch.maximum(log_denominator, -new_stabilizer)
                    y = torch.einsum("bhd,bhdv->bhv", qi, state) * (-log_denominator).exp()
                    stabilizer = new_stabilizer
                outputs.append(y)
        return (torch.stack(outputs, 2) if outputs else v.new_empty(b, h, 0, d)), state

    def _prepare_with_state(
        self, x: Tensor, v0=None, v_aug=None, conv_state: dict | None = None, offset: int = 0
    ) -> tuple[tuple[Any, Any, Any, Any, Any, Any], dict[str, Tensor]]:
        b, t, _ = x.shape
        new_conv_state: dict[str, Tensor] = {}
        ksize = self.config.conv_kernel_size

        def project(name):
            layer = getattr(self, name + "_proj")
            if layer is None:
                return None
            out_dim = self.v_head_dim if name == "v" else self.head_dim
            z = self._project(layer, x)
            if t > 0 and name in self.convs:
                prev_buf = None if conv_state is None else conv_state.get(name)
                z, new_conv_state[name] = _apply_conv_module_step(self.convs[name], z, prev_buf, ksize)
            return z.reshape(b, t, self.n_heads, out_dim).transpose(1, 2).float()

        q, k, v = (project(name) for name in ("q", "k", "v"))
        if t > 0 and self.tied_kv_conv is not None and k is not None:

            def flat(z):
                return z.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim).to(self._param_dtype(self.k_proj))

            k_flat, new_conv_state["k"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(k), None if conv_state is None else conv_state.get("k"), ksize
            )
            v_flat, new_conv_state["v"] = _apply_conv1d_step(
                self.tied_kv_conv.conv, flat(v), None if conv_state is None else conv_state.get("v"), ksize
            )
            k = k_flat.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2).float()
            v = v_flat.reshape(b, t, self.n_heads, self.v_head_dim).transpose(1, 2).float()
        kind = self.mixer_type
        qk_mode = getattr(self.config, "linear_qk_norm", "default")
        if qk_mode == "default":
            if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
                if kind == "elu_qknorm":
                    temperature = self.log_temperature.float().exp()
                    q, k = (self._rms(z) * temperature for z in (q, k))
                q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
            elif kind == "gsa":
                if self.config.qk_norm:
                    q, k = self._rms(q), self._rms(k)
            elif kind == "efla":
                # EFLA (kexue.fm/11486): continuous ODE exact step without forced L2 key norm.
                pass
            else:
                if q is not None:
                    q = F.normalize(q, dim=-1)
                if k is not None:
                    k = F.normalize(k, dim=-1)
        else:
            if qk_mode == "l2":
                if q is not None:
                    q = F.normalize(q, dim=-1)
                if k is not None:
                    k = F.normalize(k, dim=-1)
            elif qk_mode == "rmsnorm":
                if q is not None:
                    q = self._rms(q)
                if k is not None:
                    k = self._rms(k)
            if kind in {"elu_linear", "elu_norm", "elu_qknorm"}:
                q, k = F.elu(q) + 1.0, F.elu(k) + 1.0

        def value_shape(z):
            if z.ndim == 3:
                z = z.reshape(b, t, self.n_heads, -1).transpose(1, 2)
            zf = z.float()
            if zf.shape[-1] != self.v_head_dim:
                zf = F.pad(zf, (0, max(0, self.v_head_dim - zf.shape[-1])))[..., : self.v_head_dim]
            return zf

        if v0 is not None:
            v = (v + value_shape(v0)) * 0.5
        if v_aug is not None:
            v = v + value_shape(v_aug)
        if self.beta_proj is None:
            beta = v.new_ones(b, self.n_heads, t, 1)
        elif self.mixer_type == "efla":
            eta = F.softplus(self._project(self.beta_proj, x).float()).transpose(1, 2).unsqueeze(-1)
            k_sq = k.square().sum(dim=-1, keepdim=True)
            beta = -torch.expm1(-eta * k_sq) / (k_sq + self.config.norm_eps)
        else:
            beta_sig = torch.sigmoid(self._project(self.beta_proj, x).float()).transpose(1, 2).unsqueeze(-1)
            if self.mixer_type == "gated_oja":
                beta = beta_sig
            elif self.mixer_type == "momentum_deltanet":
                beta = beta_sig * min(1.5, float(self.config.beta_max))
            else:
                beta = beta_sig * self.config.beta_max
        kind = self.mixer_type
        if kind in {"retnet", "lightning"}:
            h = torch.arange(self.n_heads, device=x.device, dtype=torch.float32)
            log_a = torch.log1p(-torch.pow(2.0, -5.0 - h)).view(1, -1, 1, 1).expand(b, -1, t, 1)
        elif self.decay_proj is None or kind in {"deltanet", "ttt_linear", "efla"}:
            log_a = v.new_zeros(b, self.n_heads, t, 1)
        else:
            raw = (
                self._project(self.decay_proj, x)
                .float()
                .reshape(b, t, self.n_heads, self.decay_channels)
                .transpose(1, 2)
                .contiguous()
            )
            if kind in {"simple_gla", "lightnet", "gated_oja", "precond_gdn", "momentum_deltanet", "gka"}:
                log_a = -F.softplus(raw)
            elif kind == "precond_kda":
                log_a = (-F.softplus(raw)).clamp_min(self.config.kda_log_decay_floor)
            elif kind == "mamba1":
                log_a = -F.softplus(raw).clamp_max(2.0)
            elif kind == "hgrn":
                lb = 1.0 - math.exp(-float(self.layer_idx) / max(1, self.config.n_layers))
                f = lb + (1.0 - lb) * raw.sigmoid()
                log_a = f.clamp_min(torch.finfo(torch.float32).tiny).log()
            else:
                dt = F.softplus(raw)
                log_a = -self.A_log.float().exp()[None, :, None, :] * dt
                if kind == "mamba2":
                    v = v * dt
                if kind == "kda":
                    log_a = log_a.clamp_min(self.config.kda_log_decay_floor)
        j = k
        if kind == "hgrn2":
            # The first layer has no floor; higher layers retain longer memory.
            floor = (self.layer_idx / max(1, self.config.n_layers)) * self.lower_bound.float().sigmoid()
            decay = floor[None, :, None] + (1.0 - floor[None, :, None]) * log_a.exp()
            log_a = decay.clamp_min(torch.finfo(torch.float32).tiny).log()
            j = (1.0 - decay) * k
        if kind == "gdn2":
            delta = self._project(self.j_proj, x).float().reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            # Project the independently learned write vector into the unit ball
            # centered at the normalized erase key (ellipsoid before whitening).
            delta = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1.0)
            j = k + delta
            beta = beta / self.config.beta_max
        if kind == "stable_gdn2":
            mode = getattr(self.config, "stable_gdn2_mode", "symmetric")
            if mode not in ("symmetric", "d_clamp", "j_proj", "ellipsoid"):
                raise ValueError(f"Unknown stable_gdn2_mode: {mode}")
            if mode == "symmetric":
                j = F.normalize(project("j"), p=2, dim=-1)
                beta = beta.clamp_max(1.95)
            elif mode == "ellipsoid":
                # Generalized Ellipsoid GDN2 (kexue.fm/12029): metric D = softplus(theta)
                d_metric = F.softplus(self.ellipsoid_theta.float()) + self.config.norm_eps
                d_sqrt = d_metric.sqrt()[None, :, None, :]
                d_inv_sqrt = d_sqrt.reciprocal()
                k_w = F.normalize(k * d_sqrt, p=2, dim=-1)
                j_w = F.normalize(project("j") * d_inv_sqrt, p=2, dim=-1)
                beta_val = beta.clamp_max(self.config.beta_max)
                lam = log_a.exp().clamp_min(1e-6)
                inverse_lam = lam.reciprocal()
                u = beta_val * j_w
                c = (u * k_w).sum(-1, keepdim=True)
                c_eff = torch.minimum(torch.maximum(c, 1.0 - inverse_lam), 1.0 + inverse_lam)
                tau = ((c_eff - 1.0) * lam + inverse_lam).clamp_min(c_eff.abs())
                u_perp = u - c * k_w
                u_perp_sq = u_perp.square().sum(-1, keepdim=True)
                slack = (tau.square() - c_eff.square()).clamp_min(0.0)
                scale_t = (slack / ((slack + 1e-3).sqrt() * (u_perp_sq + 1e-6).sqrt())).clamp_max(1.0)
                u_star = c_eff * k_w + scale_t * u_perp
                k = k_w * d_inv_sqrt
                j = (u_star / beta_val.clamp_min(1e-6)) * d_sqrt
                beta = beta_val
            else:
                # Closed-form rank-one contraction: https://spaces.ac.cn/archives/11945
                j_unit = F.normalize(project("j"), p=2, dim=-1)
                k = F.normalize(k, p=2, dim=-1)
                beta_val = beta.clamp_max(self.config.beta_max)
                u = beta_val * j_unit
                c = (u * k).sum(-1, keepdim=True)
                u_norm = (u.square().sum(-1, keepdim=True) + 1e-12).sqrt()
                if mode == "d_clamp":
                    rho = 0.5 * (u_norm + (u_norm.square() - 4.0 * c + 4.0).clamp_min(1e-12).sqrt())
                    rho = rho.clamp_min(1.0)
                    log_a = torch.minimum(log_a, -rho.log())
                    j = j_unit
                    beta = beta_val
                else:
                    lam = log_a.exp().clamp_min(1e-6)
                    inverse_lam = lam.reciprocal()
                    # Preserving c is feasible only when |1-c| <= 1/lam.
                    # Negative c can violate this even with beta <= 1.95.
                    c_eff = torch.minimum(torch.maximum(c, 1.0 - inverse_lam), 1.0 + inverse_lam)
                    tau = ((c_eff - 1.0) * lam + inverse_lam).clamp_min(c_eff.abs())
                    u_perp = u - c * k
                    u_perp_sq = u_perp.square().sum(-1, keepdim=True)
                    slack = (tau.square() - c_eff.square()).clamp_min(0.0)
                    # Smooth strictly-contractive radial scaling avoids the
                    # infinite derivative of sqrt(slack) near slack -> 0+.
                    scale_t = (slack / ((slack + 1e-3).sqrt() * (u_perp_sq + 1e-6).sqrt())).clamp_max(1.0)
                    u_star = c_eff * k + scale_t * u_perp
                    j = u_star / beta_val.clamp_min(1e-6)
                    beta = beta_val
        if kind == "ttt_linear":
            beta = torch.full_like(beta, self.config.ttt_lr)
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(t, device=x.device, dtype=torch.float32, offset=offset)
            if q is not None and k is not None:
                q, k, v = apply_qkvo_rotary(q, k, v, cos, sin)
            else:
                from ..pe import apply_rotary_emb

                if q is not None:
                    q = apply_rotary_emb(q, cos, sin)
                if k is not None:
                    k = apply_rotary_emb(k, cos, sin)
                v = apply_rotary_emb(v, cos, sin)
            if kind not in {"gdn2", "stable_gdn2", "hgrn2"}:
                j = k
            else:
                from ..pe import apply_rotary_emb

                j = apply_rotary_emb(j, cos, sin)
        return (q, k, v, log_a, beta, j), new_conv_state

    def _prepare(self, x: Tensor, v0=None, v_aug=None):
        prepared, _ = self._prepare_with_state(x, v0=v0, v_aug=v_aug)
        return prepared

    def _quantize_state_ste(self, state: Tensor) -> Tensor:
        qmode = getattr(self.config, "recurrent_state_quant", "none")
        if qmode == "none" or self.mixer_type not in {"gdn", "kda"}:
            return state
        try:
            from ...optim.precision import quantize_recurrent_state

            q_state = quantize_recurrent_state(state, qmode)
        except ImportError:
            from ...optim.precision import quantize_int_group

            bits = 8 if qmode == "int8" else 4
            q_state = quantize_int_group(state, bits=bits, group_size=min(16, state.shape[-1]), symmetric=True)
        return state + (q_state - state).detach()

    @staticmethod
    def _unpack_titans_state(initial_state, b: int, h: int, d: int, vd: int, device) -> tuple[Tensor, Tensor]:
        if initial_state is None:
            state = torch.zeros((b, h, d, vd), device=device, dtype=torch.float32)
            return state, torch.zeros_like(state)
        if isinstance(initial_state, (tuple, list)):
            if len(initial_state) != 2:
                raise ValueError(f"Expected 2 state tensors for titans, got {len(initial_state)}")
            state = initial_state[0].to(device=device, dtype=torch.float32).reshape(b, h, d, vd)
            momentum = initial_state[1].to(device=device, dtype=torch.float32).reshape(b, h, d, vd)
            return state, momentum
        t_state = initial_state.to(device=device, dtype=torch.float32)
        if t_state.ndim == 5 and t_state.shape[2] == 2:
            return t_state[:, :, 0].reshape(b, h, d, vd), t_state[:, :, 1].reshape(b, h, d, vd)
        state = t_state.reshape(b, h, d, vd)
        return state, torch.zeros_like(state)

    def _titans_chunkwise(self, q, k, v, initial_state=None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Exact chunkwise-parallel momentum & decay recurrence for Titans."""
        b, h, t, d = q.shape
        vd = v.shape[-1]
        state, momentum = self._unpack_titans_state(initial_state, b, h, d, vd, q.device)
        if t == 0:
            return v.new_empty(b, h, 0, vd), (state, momentum)
        eta = float(self.config.ttt_lr)
        theta = float(self.config.titans_momentum)
        alpha = 1.0 - float(self.config.titans_decay)
        chunk = max(1, int(self.config.chunk_size))
        outputs = []
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            n = stop - start
            qc, kc, vc = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
            w_vals = [1.0]
            for m in range(1, n):
                w_vals.append(alpha * w_vals[-1] + (theta**m))
            a_vals = [alpha**m for m in range(n + 1)]
            b_vals = [0.0] + [theta * w_vals[m] for m in range(n)]
            a_t = torch.tensor(a_vals, device=q.device, dtype=torch.float32)
            b_t = torch.tensor(b_vals, device=q.device, dtype=torch.float32)
            idx = torch.arange(n, device=q.device)
            diff = idx[:, None] - idx[None, :]
            w_table = torch.tensor(w_vals, device=q.device, dtype=torch.float32)
            w_mat = torch.where(diff >= 0, w_table[diff.clamp_min(0)], 0.0)
            l_mat = torch.where(diff > 0, w_table[(diff - 1).clamp_min(0)], 0.0)
            k_state = torch.einsum("bhnd,bhdv->bhnv", kc, state)
            k_mom = torch.einsum("bhnd,bhdv->bhnv", kc, momentum)
            rhs = eta * (vc - a_t[:n][None, None, :, None] * k_state - b_t[:n][None, None, :, None] * k_mom)
            a_sys = eta * l_mat[None, None, :, :] * (kc @ kc.transpose(-1, -2))
            if q.device.type in ("mps", "xla"):
                g_sol = neumann_triangular_inverse(a_sys) @ rhs
            else:
                eye = torch.eye(n, device=q.device, dtype=torch.float32)
                g_sol = torch.linalg.solve_triangular(a_sys + eye, rhs, upper=False, unitriangular=True)
            q_state = torch.einsum("bhnd,bhdv->bhnv", qc, state)
            q_mom = torch.einsum("bhnd,bhdv->bhnv", qc, momentum)
            qk_w = (qc @ kc.transpose(-1, -2)) * w_mat[None, None, :, :]
            out_c = a_t[1:][None, None, :, None] * q_state + b_t[1:][None, None, :, None] * q_mom + qk_w @ g_sol
            outputs.append(out_c)
            prev_mom = momentum
            theta_pow = torch.tensor([theta ** (n - 1 - j) for j in range(n)], device=q.device, dtype=torch.float32)
            momentum = (theta**n) * prev_mom + torch.einsum("j,bhjd,bhjv->bhdv", theta_pow, kc, g_sol)
            state = (alpha**n) * state + b_vals[n] * prev_mom + torch.einsum("j,bhjd,bhjv->bhdv", w_mat[-1], kc, g_sol)
        return torch.cat(outputs, dim=2), (state, momentum)

    def _recurrent(self, q, k, v, log_a, beta, j, initial_state=None):
        b, h, t, d = q.shape
        vd = v.shape[-1]
        if self.mixer_type == "titans":
            state, momentum = self._unpack_titans_state(initial_state, b, h, d, vd, q.device)
        else:
            state = q.new_zeros(b, h, d, vd) if initial_state is None else initial_state.float()
            momentum = torch.zeros_like(state)
        outputs = []
        delta_rule = self.mixer_type in {"deltanet", "gdn", "kda", "gdn2", "stable_gdn2", "efla", "ttt_linear"}
        stable_symmetric = (
            self.mixer_type == "stable_gdn2" and getattr(self.config, "stable_gdn2_mode", "symmetric") == "symmetric"
        )
        qmode = getattr(self.config, "recurrent_state_quant", "none")
        use_state_quant = qmode != "none" and self.mixer_type in {"gdn", "kda"}
        chunk = min(self.config.chunk_size, 32) if self.mixer_type in {"kda", "precond_kda"} else self.config.chunk_size
        for i in range(t):
            if self.mixer_type == "titans":
                error = v[:, :, i] - torch.einsum("bhd,bhdv->bhv", k[:, :, i], state)
                grad = k[:, :, i, :, None] * error[:, :, None, :]
                momentum = self.config.titans_momentum * momentum + self.config.ttt_lr * grad
                state = (1.0 - self.config.titans_decay) * state + momentum
            else:
                state = log_a[:, :, i].exp().unsqueeze(-1) * state
                value = v[:, :, i]
                if stable_symmetric:
                    # Symmetric erase is non-expansive; independent writes consume
                    # the decay budget. For bounded values, ||S_T|| <= M sqrt(T).
                    erase = beta[:, :, i] * torch.einsum("bhd,bhdv->bhv", k[:, :, i], state)
                    state = state - k[:, :, i, :, None] * erase[:, :, None, :]
                    u_decay = -torch.expm1(2 * log_a[:, :, i])
                    scale = torch.where(u_decay > 0, u_decay.clamp_min(1e-12).sqrt(), torch.zeros_like(u_decay))
                    value = value * scale * (beta[:, :, i] / self.config.beta_max)
                elif delta_rule:
                    value = beta[:, :, i] * (value - torch.einsum("bhd,bhdv->bhv", k[:, :, i], state))
                state = state + j[:, :, i, :, None] * value[:, :, None, :]
            outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, i], state))
            if use_state_quant and (((i + 1) % max(1, chunk) == 0) or i == t - 1):
                state = self._quantize_state_ste(state)
        out = torch.stack(outputs, dim=2) if outputs else v.new_empty(b, h, 0, vd)
        return out, ((state, momentum) if self.mixer_type == "titans" else state)

    def _chunkwise(self, q, k, v, log_a, beta, j, initial_state=None) -> tuple[Tensor, Any]:
        if self.mixer_type == "titans":
            return self._titans_chunkwise(q, k, v, initial_state=initial_state)
        b, h, t, d = q.shape
        vd = v.shape[-1]
        state = q.new_zeros(b, h, d, vd) if initial_state is None else initial_state.float()
        chunk = min(self.config.chunk_size, 32) if self.mixer_type in {"kda", "precond_kda"} else self.config.chunk_size
        delta_rule = self.mixer_type in {
            "deltanet",
            "gdn",
            "kda",
            "gdn2",
            "stable_gdn2",
            "efla",
            "ttt_linear",
            "precond_gdn",
            "precond_kda",
        }
        stable_symmetric = (
            self.mixer_type == "stable_gdn2" and getattr(self.config, "stable_gdn2_mode", "symmetric") == "symmetric"
        )
        qmode = getattr(self.config, "recurrent_state_quant", "none")
        use_state_quant = qmode != "none" and self.mixer_type in {"gdn", "kda"}
        if t > 0 and t % chunk == 0 and not stable_symmetric and not use_state_quant:
            nc, n = t // chunk, chunk
            qc = q.reshape(b, h, nc, n, d)
            kc = k.reshape(b, h, nc, n, d)
            vc = v.reshape(b, h, nc, n, vd)
            jc = j.reshape(b, h, nc, n, d)
            bc = beta.reshape(b, h, nc, n, -1)
            prefix = log_a.reshape(b, h, nc, n, -1).cumsum(dim=3, dtype=torch.float32)
            prefix_exp = prefix.exp()
            causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
            diff = prefix.unsqueeze(4) - prefix.unsqueeze(3)
            weights = (
                diff.masked_fill(~causal[None, None, None, :, :, None], 0).exp() * causal[None, None, None, :, :, None]
            )
            if weights.shape[-1] == 1:
                w2d = weights.squeeze(-1)
                attention = (qc @ jc.transpose(-1, -2)) * w2d
                if delta_rule:
                    interaction = (kc @ jc.transpose(-1, -2)) * w2d
            else:
                attention = torch.einsum("bhcid,bhcijd,bhcjd->bhcij", qc, weights, jc)
                if delta_rule:
                    interaction = torch.einsum("bhcid,bhcijd,bhcjd->bhcij", kc, weights, jc)
            if delta_rule:
                lower = (interaction * bc).tril(diagonal=-1)
                use_neumann = q.device.type in ("mps", "xla")
                if use_neumann:
                    inv = neumann_triangular_inverse(lower)
                else:
                    tri_lhs = lower + torch.eye(n, device=q.device, dtype=torch.float32)
            kc_dec = kc * prefix_exp
            qc_dec = qc * prefix_exp
            term_keys = (weights[:, :, :, -1] * jc).transpose(-1, -2)
            term_decay = prefix_exp[:, :, :, -1].unsqueeze(-1)
            if delta_rule and bc.shape[-1] == 1:
                u_0 = (
                    (inv @ (bc * vc))
                    if use_neumann
                    else torch.linalg.solve_triangular(tri_lhs, bc * vc, upper=False, unitriangular=True)
                )
                W = (
                    (inv @ (bc * kc_dec))
                    if use_neumann
                    else torch.linalg.solve_triangular(tri_lhs, bc * kc_dec, upper=False, unitriangular=True)
                )
                decay_vec = term_decay.squeeze(-1)
                if decay_vec.shape[-1] == 1:
                    decay_diag = torch.eye(d, device=q.device, dtype=torch.float32)[
                        None, None, None
                    ] * decay_vec.unsqueeze(-1)
                else:
                    decay_diag = torch.diag_embed(decay_vec)
                a_scan = decay_diag - term_keys @ W
                s_scan = term_keys @ u_0
                if initial_state is not None:
                    s_scan = torch.cat(
                        [a_scan[:, :, :1] @ state.unsqueeze(2) + s_scan[:, :, :1], s_scan[:, :, 1:]], dim=2
                    )
                step = 1
                while step < nc:
                    a_prev, s_prev = a_scan[:, :, :-step], s_scan[:, :, :-step]
                    a_curr, s_curr = a_scan[:, :, step:], s_scan[:, :, step:]
                    a_scan = torch.cat([a_scan[:, :, :step], a_curr @ a_prev], dim=2)
                    s_scan = torch.cat([s_scan[:, :, :step], a_curr @ s_prev + s_curr], dim=2)
                    step *= 2
                prev_states = torch.cat([state.unsqueeze(2), s_scan[:, :, :-1]], dim=2)
                writes = u_0 - W @ prev_states
                out = qc_dec @ prev_states + attention @ writes
                return out.reshape(b, h, t, vd), s_scan[:, :, -1]
            if not delta_rule:
                writes = vc
                a_scan = term_decay
                s_scan = term_keys @ writes
                if initial_state is not None:
                    s_scan = torch.cat(
                        [a_scan[:, :, :1] * state.unsqueeze(2) + s_scan[:, :, :1], s_scan[:, :, 1:]], dim=2
                    )
                step = 1
                while step < nc:
                    a_prev, s_prev = a_scan[:, :, :-step], s_scan[:, :, :-step]
                    a_curr, s_curr = a_scan[:, :, step:], s_scan[:, :, step:]
                    a_scan = torch.cat([a_scan[:, :, :step], a_curr * a_prev], dim=2)
                    s_scan = torch.cat([s_scan[:, :, :step], a_curr * s_prev + s_curr], dim=2)
                    step *= 2
                prev_states = torch.cat([state.unsqueeze(2), s_scan[:, :, :-1]], dim=2)
                out = qc_dec @ prev_states + attention @ writes
                return out.reshape(b, h, t, vd), s_scan[:, :, -1]
            outputs = []
            for c in range(nc):
                rhs = bc[:, :, c] * (vc[:, :, c] - kc_dec[:, :, c] @ state)
                writes = (
                    (inv[:, :, c] @ rhs)
                    if use_neumann
                    else torch.linalg.solve_triangular(tri_lhs[:, :, c], rhs, upper=False, unitriangular=True)
                )
                outputs.append(qc_dec[:, :, c] @ state + attention[:, :, c] @ writes)
                state = term_decay[:, :, c] * state + term_keys[:, :, c] @ writes
            return torch.cat(outputs, dim=2), state
        outputs = []
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            qc, kc, vc, jc = (z[:, :, start:stop] for z in (q, k, v, j))
            bc = beta[:, :, start:stop]
            prefix = log_a[:, :, start:stop].cumsum(dim=2, dtype=torch.float32)
            n = stop - start
            causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
            # P_i-P_j only occurs for i >= j, hence every exponent is <= 0.
            diff = prefix.unsqueeze(3) - prefix.unsqueeze(2)
            weights = diff.masked_fill(~causal[None, None, :, :, None], 0).exp()
            weights = weights * causal[None, None, :, :, None]
            propagated = prefix.exp().unsqueeze(-1) * state.unsqueeze(2)
            if stable_symmetric:
                u_decay = -torch.expm1(2 * log_a[:, :, start:stop])
                scale = torch.where(u_decay > 0, u_decay.clamp_min(1e-12).sqrt(), torch.zeros_like(u_decay))
                external = vc * scale * (bc / self.config.beta_max)
                # Known j-writes form the forcing term; only symmetric k-erases
                # participate in the SAME unit-lower-triangular WY solve.
                write_keys = jc
                jc = kc
            if delta_rule:
                interaction = torch.einsum("bhid,bhijd,bhjd->bhij", kc, weights, jc)
                lower = (interaction * bc).tril(diagonal=-1)
                identity = torch.eye(n, device=q.device, dtype=torch.float32)
                rhs = bc * (vc - torch.einsum("bhid,bhidv->bhiv", kc, propagated))
                if stable_symmetric:
                    cross = torch.einsum("bhid,bhijd,bhjd->bhij", kc, weights, write_keys)
                    rhs = -bc * (torch.einsum("bhid,bhidv->bhiv", kc, propagated) + cross.tril(diagonal=-1) @ external)
                # WY/UT representation: residual writes satisfy (I+L) r = rhs.
                if q.device.type in ("mps", "xla"):
                    writes = neumann_triangular_inverse(lower) @ rhs
                else:
                    writes = torch.linalg.solve_triangular(lower + identity, rhs, upper=False, unitriangular=True)
            else:
                writes = vc
            attention = torch.einsum("bhid,bhijd,bhjd->bhij", qc, weights, jc)
            outputs.append(torch.einsum("bhid,bhidv->bhiv", qc, propagated) + attention @ writes)
            if stable_symmetric:
                direct = torch.einsum("bhid,bhijd,bhjd->bhij", qc, weights, write_keys)
                outputs[-1] = outputs[-1] + direct @ external
            terminal_keys = weights[:, :, -1] * jc
            state = propagated[:, :, -1] + torch.einsum("bhjd,bhjv->bhdv", terminal_keys, writes)
            if stable_symmetric:
                state = state + torch.einsum("bhjd,bhjv->bhdv", weights[:, :, -1] * write_keys, external)
            if use_state_quant:
                state = self._quantize_state_ste(state)
        return (torch.cat(outputs, dim=2) if outputs else v.new_empty(b, h, 0, v.shape[-1])), state

    def _forward_mode(
        self, x, mode, *, shared_kv=None, v0=None, v_aug=None, initial_state=None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        if initial_state is not None and self.mixer_type in _UNSUPPORTED_INITIAL_STATE_MIXERS:
            raise NotImplementedError(f"{self.mixer_type} does not support initial_state continuation")
        needs_conv = bool(len(self.convs) > 0 or self.tied_kv_conv or getattr(self, "mamba1_conv", None) is not None)
        needs_offset = self.qkvo_rope is not None
        conv_state = None
        prev_x = None
        offset = 0
        rec_initial = initial_state
        if isinstance(initial_state, dict):
            if "state" not in initial_state:
                raise ValueError("Structured initial_state dict must contain 'state'")
            rec_initial = initial_state["state"]
            conv_state = initial_state.get("conv")
            prev_x = initial_state.get("x_prev")
            offset = int(initial_state.get("offset", 0))
        if initial_state is not None:
            if needs_conv and conv_state is None:
                raise NotImplementedError(
                    "Incremental decode with short_conv/mamba1_conv requires conv buffers in initial_state dict"
                )
            if needs_offset and (not isinstance(initial_state, dict) or "offset" not in initial_state):
                raise NotImplementedError("Incremental decode with qkvo_rope requires offset in initial_state dict")
        # Autocast must not silently downcast the matrix-state accumulations.
        rwkv6_g = None
        rwkv7_g = None
        new_conv_state: dict[str, Tensor] = {}
        with safe_autocast_disabled(x.device.type):
            if self.mixer_type == "rwkv6":
                result, state, decay_gate, v, rwkv6_g = self._rwkv6(
                    x, mode, v0=v0, v_aug=v_aug, initial_state=rec_initial
                )
                beta_mean = x.new_zeros(())
                mean_decay_gate = decay_gate.mean()
            elif self.rwkv7_full_gates:
                result, state, decay_gate, rate_gate, v, rwkv7_g, new_conv_state = self._rwkv7_full(
                    x,
                    mode,
                    v0=v0,
                    v_aug=v_aug,
                    initial_state=rec_initial,
                    prev_x=prev_x,
                    conv_state=conv_state,
                )
                beta_mean = rate_gate.mean()
                mean_decay_gate = decay_gate.mean()
            else:
                p_count = 0
                x_in, v0_in, v_aug_in = x, v0, v_aug
                if self.titans_persistent is not None and rec_initial is None:
                    p_count = self.titans_persistent.shape[0]
                    prefix = self.titans_persistent.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
                    x_in = torch.cat((prefix, x), dim=1)

                    def _pad_prefix(val):
                        if val is None:
                            return None
                        axis = 1 if val.ndim == 3 else 2
                        shape = list(val.shape)
                        shape[axis] = p_count
                        return torch.cat((val.new_zeros(shape), val), dim=axis)

                    v0_in = _pad_prefix(v0)
                    v_aug_in = _pad_prefix(v_aug)
                prepared, new_conv_state = self._prepare_with_state(
                    x_in, v0=v0_in, v_aug=v_aug_in, conv_state=conv_state, offset=offset
                )
                if self.mixer_type == "mamba1":
                    _, _, v_p, log_a_p, _, _ = prepared
                    m1_buf = None if conv_state is None else conv_state.get("mamba1")
                    result, state, new_m1_buf = self._mamba1(
                        x_in, mode, v_p, log_a_p, initial_state=rec_initial, mamba1_conv_buf=m1_buf
                    )
                    if new_m1_buf is not None:
                        new_conv_state["mamba1"] = new_m1_buf
                elif self.mixer_type in self._SPECIAL:
                    result, state = self._special(x_in, mode, *prepared, initial_state=rec_initial)
                else:
                    fn = self._chunkwise if mode == "chunkwise" else self._recurrent
                    result, state = fn(*prepared, initial_state=rec_initial)
                _, _, v, log_a, beta, _ = prepared
                if p_count > 0:
                    result = result[:, :, p_count:]
                    v = v[:, :, p_count:]
                beta_mean = beta.mean()
                mean_decay_gate = log_a.exp().mean()
        with torch.no_grad():
            if x.device.type != "xla" or getattr(self, "_collect_telemetry", False):
                self.last_telemetry = {
                    "state_norm": _safe_float(self._state_norm(state)),
                    "mean_decay_gate": _safe_float(mean_decay_gate),
                    "beta_mean": _safe_float(beta_mean),
                }
            else:
                self.last_telemetry = {}
            if self.replay_cache is not None and not type(x).__name__.endswith("FakeTensor"):
                self.replay_cache = ReplaySSMCache(checkpoint_interval=max(1, self.config.chunk_size))
                for t_idx in range(x.shape[1]):
                    self.replay_cache.push(x[:, t_idx].detach())
                self.last_telemetry["replay_checkpoints"] = float(len(self.replay_cache.checkpoints))
        if self.qkvo_rope is not None:
            cos, sin = self.qkvo_rope(x.shape[1], device=x.device, dtype=torch.float32, offset=offset)
            result = inverse_rotary(result, cos, sin)
        if self.mixer_type == "mamba2":
            z = self._project(self.mamba_z_proj, x).float()
            z = z.reshape(x.shape[0], x.shape[1], self.n_heads, self.v_head_dim).transpose(1, 2)
            skip = self._project(self.v_proj, x).float()
            skip = skip.reshape(x.shape[0], x.shape[1], self.n_heads, self.v_head_dim).transpose(1, 2)
            result = (result + self.mamba_D.float()[None, :, None, None] * skip) * F.silu(z)
        out_norm_mode = getattr(self.config, "linear_out_norm", "default")
        if out_norm_mode != "none" and not (out_norm_mode == "default" and self.mixer_type == "elu_linear"):
            if isinstance(self.out_norm, nn.GroupNorm):
                res_flat = result.transpose(1, 2).reshape(x.shape[0] * x.shape[1], self.n_heads * self.v_head_dim)
                result = (
                    self.out_norm(res_flat.to(self.out_norm.weight.dtype))
                    .float()
                    .reshape(x.shape[0], x.shape[1], self.n_heads, self.v_head_dim)
                    .transpose(1, 2)
                )
            else:
                result = self.out_norm(result)
        if self.mixer_type in {"lightnet", "raven"}:
            g = self._project(self.gate_proj, x).float()
            g = g.reshape(x.shape[0], x.shape[1], self.n_heads, self.v_head_dim).transpose(1, 2)
            result = result * F.silu(g)
        elif rwkv6_g is not None:
            result = result * F.silu(rwkv6_g)
        elif rwkv7_g is not None:
            result = result * rwkv7_g
        if self.titans_gate is not None:
            tg = (
                self._project(self.titans_gate, x)
                .float()
                .reshape(x.shape[0], x.shape[1], self.n_heads, self.v_head_dim)
                .transpose(1, 2)
            )
            result = result * F.silu(tg)
        result = self.output_gate(x, result.to(x.dtype))
        result = result.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.n_heads * self.v_head_dim)
        result = result.to(self._param_dtype(self.out_proj))
        packed_state = self._pack_state(state)
        if self.rwkv7_full_gates:
            final_states = {
                "state": state,
                "x_prev": x[:, -1:].detach(),
                "conv": new_conv_state,
                "offset": offset + x.shape[1],
            }
        elif needs_conv or needs_offset:
            final_states = {"state": state, "conv": new_conv_state, "offset": offset + x.shape[1]}
        else:
            final_states = state
        extras = {
            "final_state": packed_state,
            "final_states": final_states,
            "v": v.to(x.dtype),
            "telemetry": self.last_telemetry,
        }
        if self.inplace_ttt and self.mixer_type in {"ttt_linear", "ttt_mlp"}:
            out = self._inplace_ttt_project(result, x)
        else:
            out = self.out_proj(result)
        return out, x.new_zeros(()), extras

    def _inplace_ttt_project(self, h_flat: Tensor, target: Tensor) -> Tensor:
        """Functional in-place projection adaptation reusing out_proj.weight across chunks."""
        b, t, _ = h_flat.shape
        chunk = max(1, int(self.config.chunk_size))
        w = self.out_proj.weight.float().unsqueeze(0).expand(b, -1, -1)
        lr = float(self.config.ttt_lr)
        outputs = []
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            hc = h_flat[:, start:stop].float()
            tc = target[:, start:stop].float().detach()
            pred = torch.bmm(hc, w.transpose(-1, -2))
            outputs.append(pred.to(h_flat.dtype))
            err = pred - tc
            grad_w = torch.bmm(err.transpose(-1, -2), hc) / max(1, stop - start)
            w = w - lr * grad_w
        return torch.cat(outputs, dim=1) if outputs else h_flat.new_empty(b, 0, self.out_proj.out_features)

    def forward_recurrent(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode=None, initial_state=None):
        return self._forward_mode(x, "recurrent", shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)

    def forward_chunkwise(self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode=None, initial_state=None):
        return self._forward_mode(x, "chunkwise", shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)

    def forward(
        self, x: Tensor, *, shared_kv=None, v0=None, v_aug=None, exec_mode: str | None = None, initial_state=None
    ) -> tuple[Tensor, Tensor, dict]:
        mode = exec_mode or self.config.linear_exec_mode
        if mode not in {"recurrent", "chunkwise"}:
            raise ValueError(f"Unknown linear execution mode: {mode}")
        return self._forward_mode(x, mode, shared_kv=shared_kv, v0=v0, v_aug=v_aug, initial_state=initial_state)


def context_parallel_gdn_chunkwise(
    mixer: LinearAttentionMixer,
    q: Tensor,
    k: Tensor | None = None,
    v: Tensor | None = None,
    log_a: Tensor | None = None,
    beta: Tensor | None = None,
    j: Tensor | None = None,
    *,
    cp_ranks: int = 2,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sequence-chunk state handoff across context-parallel ranks (arXiv:2611.32039)."""
    if isinstance(cp_ranks, bool) or not isinstance(cp_ranks, int) or cp_ranks < 1:
        raise ValueError("cp_ranks must be a positive integer")
    if k is None:
        q, k, v, log_a, beta, j = mixer._prepare(q)
    elif v is None or log_a is None or beta is None:
        raise ValueError("Provide either 3D hidden states or prepared (q, k, v, log_a, beta)")
    if j is None:
        j = k
    seq_len = q.shape[-2]
    if cp_ranks == 1 or seq_len <= 1:
        y_single, single_state = mixer._chunkwise(q, k, v, log_a, beta, j, initial_state=initial_state)
        if not isinstance(single_state, Tensor):
            raise TypeError("context_parallel_gdn_chunkwise expects a single tensor state")
        return y_single, single_state
    q_shards = torch.tensor_split(q, cp_ranks, dim=2)
    k_shards = torch.tensor_split(k, cp_ranks, dim=2)
    v_shards = torch.tensor_split(v, cp_ranks, dim=2)
    la_shards = torch.tensor_split(log_a, cp_ranks, dim=2)
    b_shards = torch.tensor_split(beta, cp_ranks, dim=2)
    j_shards = torch.tensor_split(j, cp_ranks, dim=2)
    state = initial_state
    outputs: list[Tensor] = []
    for qs, ks, vs, las, bs, js in zip(q_shards, k_shards, v_shards, la_shards, b_shards, j_shards):
        if qs.shape[2] == 0:
            continue
        ys, state = mixer._chunkwise(qs, ks, vs, las, bs, js, initial_state=state)
        outputs.append(ys)
    if state is None:
        state = q.new_zeros(q.shape[0], q.shape[1], q.shape[3], v.shape[3], dtype=torch.float32)
    return (torch.cat(outputs, dim=2) if outputs else v.new_empty(q.shape[0], q.shape[1], 0, v.shape[3])), state


@torch.no_grad()
def linearize_softmax_to_gdn(attn_mod: nn.Module, gdn_mod: LinearAttentionMixer) -> LinearAttentionMixer:
    """Project softmax attention projections into GDN-family linear mixer weights (kexue.fm/11823)."""
    if getattr(attn_mod, "head_dim", None) != gdn_mod.head_dim or getattr(attn_mod, "n_heads", None) != gdn_mod.n_heads:
        raise ValueError("Attention and GDN modules must match n_heads and head_dim")
    n_heads = gdn_mod.n_heads
    head_dim = gdn_mod.head_dim
    n_kv_heads = getattr(attn_mod, "n_kv_heads", n_heads)
    if gdn_mod.q_proj is not None and getattr(attn_mod, "q_proj", None) is not None:
        q_w = attn_mod.q_proj.weight[: n_heads * head_dim]
        gdn_mod.q_proj.weight.copy_(q_w.to(gdn_mod.q_proj.weight.dtype))

    def _expand_kv_weight(src_w: Tensor) -> Tensor:
        if n_kv_heads == n_heads:
            return src_w
        rep = n_heads // n_kv_heads
        return src_w.reshape(n_kv_heads, head_dim, -1).repeat_interleave(rep, dim=0).reshape(n_heads * head_dim, -1)

    src_k = getattr(attn_mod, "k_proj", None)
    if src_k is None:
        src_k = getattr(attn_mod, "v_proj", None)
    if gdn_mod.k_proj is not None and src_k is not None:
        gdn_mod.k_proj.weight.copy_(_expand_kv_weight(src_k.weight).to(gdn_mod.k_proj.weight.dtype))
    src_v = getattr(attn_mod, "v_proj", None)
    if gdn_mod.v_proj is not None and src_v is not None:
        gdn_mod.v_proj.weight.copy_(_expand_kv_weight(src_v.weight).to(gdn_mod.v_proj.weight.dtype))
    if getattr(attn_mod, "out_proj", None) is not None:
        gdn_mod.out_proj.weight.copy_(attn_mod.out_proj.weight.to(gdn_mod.out_proj.weight.dtype))
    if gdn_mod.beta_proj is not None:
        gdn_mod.beta_proj.weight.zero_()
        if gdn_mod.beta_proj.bias is not None:
            gdn_mod.beta_proj.bias.zero_()
    if gdn_mod.decay_proj is not None:
        gdn_mod.decay_proj.weight.zero_()
        if gdn_mod.decay_proj.bias is not None:
            gdn_mod.decay_proj.bias.fill_(-1.0)
    if gdn_mod.A_log is not None:
        gdn_mod.A_log.zero_()
    return gdn_mod
