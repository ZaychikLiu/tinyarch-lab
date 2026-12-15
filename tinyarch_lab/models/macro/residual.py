"""Depth aggregation and stream routing for modular residual networks."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

HC_MODES = {"hc", "mhc", "ihc", "simple_hc", "mhc_lite", "go_mhc", "xhc", "loom_hc"}
DEPTH_MODES = {
    "denseformer",
    "attnres",
    "block_attnres",
    "mhar",
    "lr_attnres",
    "moda",
    "msar",
    "whitematter",
    "mudd",
    "ldm",
    "temporal_residual",
}


def sinkhorn_knopp(logits: Tensor, n_iters: int = 10, eps: float = 1e-6) -> Tensor:
    """Differentiable finite-iteration projection of square logits onto Birkhoff.

    Normalization is performed in FP32 (FP64 inputs retain their precision).
    Like any finite Sinkhorn iteration, row sums converge approximately to one;
    the last column normalization is exact to numerical precision.
    """
    if logits.shape[-1] != logits.shape[-2]:
        raise ValueError("Sinkhorn routing requires a square matrix")
    if n_iters < 1 or eps <= 0:
        raise ValueError("n_iters and eps must be positive")
    work = logits.double() if logits.dtype == torch.float64 else logits.float()
    matrix = (work - work.amax(dim=(-2, -1), keepdim=True)).exp().clamp_min(eps)
    for _ in range(n_iters):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(eps)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(eps)
    return matrix.to(logits.dtype)


class HyperConnectionRouter(nn.Module):
    """Read and write ``(..., streams, width)`` residual streams.

    SimpleHC callers pass the same block-start ``gate_src`` to both sublayers.
    The returned context contains residual and post maps; it preserves gradients.
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int = 4,
        mode: str = "mhc",
        sinkhorn_iters: int = 10,
        active_streams: int | None = None,
        loom_streams: int = 0,
        n_heads: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in HC_MODES:
            raise ValueError(f"Unknown hyperconnection mode: {mode}")
        if n_streams < 1:
            raise ValueError("n_streams must be positive")
        eff_streams = max(n_streams, int(loom_streams)) if (mode == "loom_hc" and loom_streams > 0) else n_streams
        self.d_model, self.n_streams = d_model, eff_streams
        self.mode, self.sinkhorn_iters = mode, sinkhorn_iters
        self.active_streams = min(self.n_streams, 2) if active_streams is None else active_streams
        if not 1 <= self.active_streams <= self.n_streams:
            raise ValueError("active_streams must be between 1 and n_streams")
        self.fixed_eye_residual = mode in {"ihc", "simple_hc", "xhc"}
        if mode == "loom_hc":
            if n_heads is not None and n_heads > 0 and d_model % n_heads == 0:
                self.loom_heads = int(n_heads)
            elif d_model % 4 == 0:
                self.loom_heads = 4
            elif d_model % 2 == 0:
                self.loom_heads = 2
            else:
                self.loom_heads = 1
            self.loom_head_dim = d_model // self.loom_heads
            self.loom_q = nn.Linear(d_model, d_model, bias=False)
            self.loom_gate = nn.Linear(d_model, 3 * self.n_streams * self.loom_heads, bias=True)
            self.loom_q.weight._tinyarch_role = "router"
            self.loom_gate.weight._tinyarch_role = "router"
            self.loom_gate.bias._tinyarch_role = "gate_1d"
            self.register_parameter("alpha", None)
            self.register_parameter("static", None)
        elif mode == "ihc":
            self.dynamic = nn.Linear(self.n_streams * d_model, 2 * self.n_streams, bias=False)
            self.alpha = nn.Parameter(torch.full((2,), 0.01))
            self.alpha._tinyarch_role = "gate_1d"
            self.static = nn.Parameter(torch.zeros(2 * self.n_streams))
            self.static._tinyarch_role = "gate_1d"
        else:
            gate_dim = (
                2 * self.n_streams if self.fixed_eye_residual else self.n_streams * self.n_streams + 2 * self.n_streams
            )
            self.dynamic = nn.Linear(d_model, gate_dim, bias=False)
            self.register_parameter("alpha", None)
            self.static = nn.Parameter(torch.zeros(gate_dim))
            self.static._tinyarch_role = "gate_1d"
        self.reset_parameters()

    def reset_parameters(self) -> None:
        n = self.n_streams
        with torch.no_grad():
            if self.mode == "loom_hc":
                self.loom_q.reset_parameters()
                self.loom_gate.weight.zero_()
                b = self.loom_gate.bias.reshape(3, n, self.loom_heads)
                b[0].zero_()
                b[1].fill_(2.0)
                b[2].fill_(-1.0)
            elif self.mode == "ihc":
                nn.init.normal_(self.dynamic.weight, std=0.006)
                self.alpha.fill_(0.01)
                self.static.zero_()
                if n > 1:
                    self.static[:n].fill_(-math.log(n - 1))
            else:
                nn.init.zeros_(self.dynamic.weight)
                self.static.zero_()
                if not self.fixed_eye_residual:
                    self.static[: n * n].copy_(
                        torch.eye(n, dtype=self.static.dtype, device=self.static.device).flatten()
                    )
                if self.mode == "hc":
                    self.static[n * n : n * n + n].fill_(1 / n)
                    self.static[-n:].fill_(1)

    def read(self, streams: Tensor, gate_src: Tensor | None = None) -> tuple[Tensor, Tensor]:
        n = self.n_streams
        if streams.shape[-2:] != (n, self.d_model):
            raise ValueError("Expected (..., n_streams, d_model) residual streams")
        if self.mode == "loom_hc":
            source = streams.mean(dim=-2) if gate_src is None else gate_src
            if source.ndim == streams.ndim:
                source = source.mean(dim=-2)
            sf = source.float()
            source_norm = sf * torch.rsqrt(sf.square().mean(-1, keepdim=True) + 1e-6)
            streams_h = streams.float().reshape(*streams.shape[:-2], n, self.loom_heads, self.loom_head_dim)
            keys = streams_h * torch.rsqrt(streams_h.square().mean(-1, keepdim=True) + 1e-6)
            q = F.linear(source_norm, self.loom_q.weight.float()).reshape(
                *source.shape[:-1], self.loom_heads, self.loom_head_dim
            )
            q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
            gates = F.linear(source_norm, self.loom_gate.weight.float(), self.loom_gate.bias.float()).reshape(
                *source.shape[:-1], 3, n, self.loom_heads
            )
            read_gate, decay_logits, write_logits = gates.unbind(dim=-3)
            attn_logits = (keys * q.unsqueeze(-3)).sum(-1) / math.sqrt(self.loom_head_dim) + read_gate
            alpha = attn_logits.softmax(dim=-2)
            value = (alpha.unsqueeze(-1) * streams_h).sum(dim=-3).flatten(-2).to(streams.dtype)
            gamma = torch.sigmoid(decay_logits)
            beta = 2.0 * torch.sigmoid(write_logits)
            ctx = torch.cat((gamma.flatten(-2), beta.flatten(-2)), dim=-1)
            return value, ctx
        if self.mode == "ihc":
            flat = streams.reshape(*streams.shape[:-2], n * self.d_model).float()
            flat_norm = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
            proj = F.linear(flat_norm, self.dynamic.weight.float()).reshape(*streams.shape[:-2], 2, n)
            logits = self.alpha.float().unsqueeze(-1) * proj + self.static.float().reshape(2, n)
            pre = (logits[..., 0, :].sigmoid() + 1e-6).to(streams.dtype)
            post = (2.0 * logits[..., 1, :].sigmoid() + 1e-6).to(streams.dtype)
            value = (streams * pre.unsqueeze(-1)).sum(-2)
            return value, post
        source = streams.mean(dim=-2) if gate_src is None else gate_src
        if source.ndim == streams.ndim:
            source = source.mean(dim=-2)
        source = source * torch.rsqrt(source.float().square().mean(-1, keepdim=True) + 1e-6).to(source.dtype)
        gates = self.dynamic(source) + self.static
        if self.fixed_eye_residual:
            pre = gates[..., :n].float().softmax(-1).to(streams.dtype)
            post = (2 * gates[..., -n:].float().sigmoid()).to(streams.dtype)
            if self.mode == "xhc":
                chosen = post.topk(self.active_streams, dim=-1).indices
                mask = torch.zeros_like(post).scatter(-1, chosen, 1)
                post = post * mask
            value = (streams * pre.unsqueeze(-1)).sum(-2)
            return value, post
        residual = gates[..., : n * n].reshape(*streams.shape[:-2], n, n)
        pre, post = gates[..., n * n : n * n + n], gates[..., -n:]
        if self.mode != "hc":
            pre = pre.float().softmax(-1).to(streams.dtype)
            post = (2 * post.float().sigmoid()).to(streams.dtype)
            if self.mode == "mhc":
                residual = sinkhorn_knopp(residual, self.sinkhorn_iters)
            elif self.mode == "mhc_lite":
                # Cyclic permutations form a tractable exact Birkhoff subset.
                mixture = residual.float().mean(-2).softmax(-1)
                row = torch.arange(n, device=streams.device)[:, None]
                col = torch.arange(n, device=streams.device)[None, :]
                residual = mixture[..., (col - row).remainder(n)].to(streams.dtype)
            elif self.mode == "go_mhc":
                skew = residual.float() - residual.float().transpose(-2, -1)
                eye = torch.eye(n, device=streams.device, dtype=torch.float32)
                residual = torch.linalg.solve(eye + skew, eye - skew).to(streams.dtype)
            else:
                residual = torch.eye(n, device=streams.device, dtype=streams.dtype).expand_as(residual)
        value = (streams * pre.unsqueeze(-1)).sum(-2)
        context = torch.cat((residual.flatten(-2), post), dim=-1)
        return value, context

    def write(self, streams: Tensor, sublayer_out: Tensor, ctx: Tensor) -> Tensor:
        n = self.n_streams
        if self.mode == "loom_hc":
            half = n * self.loom_heads
            gamma = ctx[..., :half].reshape(*streams.shape[:-2], n, self.loom_heads, 1)
            beta = ctx[..., half:].reshape(*streams.shape[:-2], n, self.loom_heads, 1)
            streams_h = streams.float().reshape(*streams.shape[:-2], n, self.loom_heads, self.loom_head_dim)
            out_h = sublayer_out.float().reshape(*sublayer_out.shape[:-1], self.loom_heads, self.loom_head_dim)
            updated = gamma * streams_h + beta * out_h.unsqueeze(-3)
            return updated.flatten(-2).to(streams.dtype)
        if self.fixed_eye_residual:
            return streams + ctx.unsqueeze(-1) * sublayer_out.unsqueeze(-2)
        residual = ctx[..., : n * n].reshape(*streams.shape[:-2], n, n)
        post = ctx[..., -n:]
        return torch.matmul(residual.to(streams.dtype), streams) + post.unsqueeze(-1) * sublayer_out.unsqueeze(-2)


class HyperConnectionReadMerge(nn.Module):
    """Learned read-only final merge for Identity Hyper-Connections (Hy4)."""

    def __init__(self, d_model: int, n_streams: int = 4) -> None:
        super().__init__()
        if n_streams < 1:
            raise ValueError("n_streams must be positive")
        self.d_model, self.n_streams = d_model, n_streams
        self.dynamic = nn.Linear(n_streams * d_model, n_streams, bias=False)
        self.dynamic.weight._tinyarch_role = "router"
        self.alpha = nn.Parameter(torch.tensor(0.01))
        self.alpha._tinyarch_role = "gate_1d"
        self.static = nn.Parameter(torch.zeros(n_streams))
        self.static._tinyarch_role = "gate_1d"
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.dynamic.weight, std=0.006)
            self.alpha.fill_(0.01)
            bias_read = -math.log(self.n_streams - 1) if self.n_streams > 1 else 0.0
            self.static.fill_(bias_read)

    def forward(self, streams: Tensor) -> Tensor:
        if streams.shape[-2:] != (self.n_streams, self.d_model):
            raise ValueError("Expected (..., n_streams, d_model) residual streams")
        flat = streams.reshape(*streams.shape[:-2], self.n_streams * self.d_model).float()
        flat_norm = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
        proj = F.linear(flat_norm, self.dynamic.weight.float())
        logits = self.alpha.float() * proj + self.static.float()
        weights = (logits.sigmoid() + 1e-6).to(streams.dtype)
        return (streams * weights.unsqueeze(-1)).sum(-2)


class AttnResAggregator(nn.Module):
    """Attend over depth using RMS-normalized keys and an initially zero query.

    Sources contain the embedding followed by sublayer *updates*. Block mode
    sums updates within each block, retaining the current partial block as a
    source. No source is detached, so gradients cross all depth boundaries.
    """

    def __init__(
        self,
        d_model: int,
        max_sources: int,
        block_size: int | None = None,
        eps: float = 1e-6,
        *,
        include_embed: bool = True,
        init_mode: str = "zero",
        separate_sublayers: bool = True,
        depth_heads: int = 1,
        scale_sqrt_d: bool = False,
    ) -> None:
        super().__init__()
        if max_sources < 1 or (block_size is not None and block_size < 1):
            raise ValueError("Source and block counts must be positive")
        if depth_heads < 1 or d_model % depth_heads != 0:
            raise ValueError("depth_heads must be positive and divide d_model")
        self.max_sources, self.block_size, self.eps = max_sources, block_size, eps
        if init_mode not in {"zero", "prev_focus"}:
            raise ValueError("Unknown AttnRes initialization")
        self.include_embed = include_embed
        self.init_mode = init_mode
        self.separate_sublayers = separate_sublayers
        self.depth_heads = depth_heads
        self.scale_sqrt_d = bool(scale_sqrt_d)
        bias_val = 4.0 if init_mode == "prev_focus" else 0.0
        if depth_heads > 1:
            self.previous_bias = nn.Parameter(torch.full((depth_heads,), bias_val))
            self.query = nn.Parameter(torch.zeros(depth_heads, d_model // depth_heads))
        else:
            self.previous_bias = nn.Parameter(torch.tensor(bias_val))
            self.query = nn.Parameter(torch.zeros(d_model))
        self.previous_bias._tinyarch_role = "gate_1d"
        self.query._tinyarch_role = "gate_1d"
        self._use_fast_depth_attention = False

    def reset_parameters(self) -> None:
        bias_val = 4.0 if self.init_mode == "prev_focus" else 0.0
        with torch.no_grad():
            if getattr(self, "previous_bias", None) is not None:
                self.previous_bias.fill_(bias_val)
            if getattr(self, "query", None) is not None:
                self.query.zero_()

    def source_values(self, sources: list[Tensor] | Tensor, extra_sources: list[Tensor] | None = None) -> Tensor:
        if isinstance(sources, Tensor):
            grouped = list(sources.unbind(-2))
        else:
            grouped = list(sources)
        if not grouped:
            raise ValueError("AttnRes needs at least one source")
        embedding, updates = grouped[0], grouped[1:]
        if not self.separate_sublayers:
            updates = [torch.stack(updates[i : i + 2], -2).sum(-2) for i in range(0, len(updates), 2)]
        if self.block_size is not None:
            updates = [
                torch.stack(updates[i : i + self.block_size], -2).sum(-2)
                for i in range(0, len(updates), self.block_size)
            ]
        extras = list(extra_sources) if extra_sources else []
        grouped = ([embedding] if self.include_embed else []) + extras + updates
        # The first sublayer has no previous update: the embedding is its input.
        if not grouped:
            grouped = [embedding]
        values = torch.stack(grouped, -2)
        if values.shape[-2] > self.max_sources:
            raise ValueError("AttnRes source capacity exceeded")
        return values

    def forward(self, sources: list[Tensor] | Tensor, extra_sources: list[Tensor] | None = None) -> Tensor:
        values = self.source_values(sources, extra_sources=extra_sources)
        if self.depth_heads == 1:
            if getattr(self, "_use_fast_depth_attention", False) and not getattr(self, "scale_sqrt_d", False):
                from ...backends.depth_attention_triton import fast_depth_attention

                return fast_depth_attention(values, self.query, self.previous_bias, eps=self.eps)
            keys = values.float() * torch.rsqrt(values.float().square().mean(-1, keepdim=True) + self.eps)
            logits = (keys * self.query.float()).sum(-1)
            if getattr(self, "scale_sqrt_d", False):
                logits = logits / math.sqrt(values.shape[-1])
            last = torch.arange(values.shape[-2], device=values.device) == values.shape[-2] - 1
            logits = logits + last * self.previous_bias.float()
            weights = logits.softmax(-1).to(values.dtype)
            return (weights.unsqueeze(-1) * values).sum(-2)
        head_dim = values.shape[-1] // self.depth_heads
        v_heads = values.reshape(*values.shape[:-1], self.depth_heads, head_dim)
        vf = v_heads.float()
        keys = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + self.eps)
        logits = (keys * self.query.float()).sum(-1)
        if getattr(self, "scale_sqrt_d", False):
            logits = logits / math.sqrt(head_dim)
        last = (torch.arange(values.shape[-2], device=values.device) == values.shape[-2] - 1).unsqueeze(-1)
        logits = logits + last * self.previous_bias.float()
        weights = logits.softmax(-2).to(values.dtype)
        return (weights.unsqueeze(-1) * v_heads).sum(-3).flatten(-2)


class DepthResidualAggregator(AttnResAggregator):
    """Depth mixing variants; temporal pooling uses left padding exclusively."""

    def __init__(self, config, max_sources: int, block_size: int | None = None):
        separate = config.attnres_separate_sublayers and (
            getattr(config, "attnres_granularity", "sublayer") == "sublayer"
        )
        super().__init__(
            config.d_model,
            max_sources,
            block_size,
            config.norm_eps,
            include_embed=config.attnres_include_embed,
            init_mode=config.attnres_init_mode,
            separate_sublayers=separate,
            depth_heads=getattr(config, "attnres_depth_heads", 1),
            scale_sqrt_d=bool(getattr(config, "attnres_scale_sqrt_d", False)),
        )
        self.mode, self.width = config.residual, config.d_model
        self.heads = config.n_heads
        self.init_std = float(config.init_std)
        if self.mode == "denseformer":
            # DWA reference (arXiv:2402.02622) on reconstructed hidden states.
            del self.query, self.previous_bias
            self.depth_weights = nn.Parameter(torch.zeros(max_sources))
            self.depth_weights._tinyarch_role = "gate_1d"
        if self.mode == "mudd":
            del self.query, self.previous_bias
            self.mudd_proj = nn.Linear(self.width, max_sources, bias=False)
            nn.init.zeros_(self.mudd_proj.weight)
            self.mudd_bias = nn.Parameter(torch.zeros(max_sources))
            self.mudd_bias._tinyarch_role = "gate_1d"
        if self.mode == "mhar":
            self.depth_queries = nn.Parameter(torch.zeros(self.heads, self.width // self.heads))
        elif self.mode == "lr_attnres":
            rank = max(1, self.width // 4)
            self.depth_keys = nn.Linear(self.width, rank, bias=False)
            self.depth_queries = nn.Parameter(torch.zeros(rank))
        elif self.mode == "moda":
            self.depth_queries = nn.Parameter(torch.randn(4, self.width) * config.init_std)
            self.branch_gate = nn.Linear(self.width, 4, bias=False)
        elif self.mode == "msar":
            self.pool_scales = (1, 2, max(3, config.msar_block_size_layers))
            self.scale_gate = nn.Parameter(torch.zeros(len(self.pool_scales)))
            self.temporal_convs = nn.ModuleList(
                nn.Conv1d(self.width, self.width, scale, groups=self.width, bias=False) for scale in self.pool_scales
            )
            for conv, scale in zip(self.temporal_convs, self.pool_scales):
                nn.init.constant_(conv.weight, 1.0 / scale)
        elif self.mode == "whitematter":
            self.compress_depth = nn.Parameter(torch.zeros(max_sources, max(1, config.attnres_blocks)))
            self.depth_queries = nn.Parameter(torch.zeros(max(1, config.attnres_blocks)))
        elif self.mode == "ldm":
            del self.query, self.previous_bias
            self.ldm_q_proj = nn.Linear(self.width, self.width, bias=False)
            self.ldm_k_proj = nn.Linear(self.width, self.width, bias=False)
            self.ldm_gate = nn.Linear(self.width, 2 * self.heads, bias=True)
            self.ldm_q_proj.weight._tinyarch_role = "router"
            self.ldm_k_proj.weight._tinyarch_role = "router"
            self.ldm_gate.weight._tinyarch_role = "router"
            self.ldm_gate.bias._tinyarch_role = "gate_1d"
            with torch.no_grad():
                self.ldm_gate.weight.zero_()
                self.ldm_gate.bias[: self.heads].fill_(1.0)
                self.ldm_gate.bias[self.heads :].zero_()
        elif self.mode == "temporal_residual":
            self.temporal_gate = nn.Linear(self.width, 2 * self.width, bias=True)
            self.temporal_gate.weight._tinyarch_role = "router"
            self.temporal_gate.bias._tinyarch_role = "gate_1d"
            with torch.no_grad():
                self.temporal_gate.weight.zero_()
                self.temporal_gate.bias[: self.width].fill_(2.0)
                self.temporal_gate.bias[self.width :].fill_(-2.0)

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            if self.mode == "denseformer":
                self.depth_weights.zero_()
            elif self.mode == "mudd":
                nn.init.zeros_(self.mudd_proj.weight)
                self.mudd_bias.zero_()
            elif self.mode == "mhar":
                self.depth_queries.zero_()
            elif self.mode == "lr_attnres":
                self.depth_keys.reset_parameters()
                self.depth_queries.zero_()
            elif self.mode == "moda":
                nn.init.normal_(self.depth_queries, std=self.init_std)
                self.branch_gate.reset_parameters()
            elif self.mode == "msar":
                self.scale_gate.zero_()
                for conv, scale in zip(self.temporal_convs, self.pool_scales):
                    conv.weight.fill_(1.0 / scale)
            elif self.mode == "whitematter":
                self.compress_depth.zero_()
                self.depth_queries.zero_()
            elif self.mode == "ldm":
                self.ldm_q_proj.reset_parameters()
                self.ldm_k_proj.reset_parameters()
                self.ldm_gate.weight.zero_()
                self.ldm_gate.bias[: self.heads].fill_(1.0)
                self.ldm_gate.bias[self.heads :].zero_()
            elif self.mode == "temporal_residual":
                self.temporal_gate.weight.zero_()
                self.temporal_gate.bias[: self.width].fill_(2.0)
                self.temporal_gate.bias[self.width :].fill_(-2.0)

    def forward(
        self,
        sources: list[Tensor] | Tensor,
        extra_sources: list[Tensor] | None = None,
        *,
        query_or_state: Any = None,
        layer_or_step: Any = None,
    ) -> Tensor:
        if self.mode in {"attnres", "block_attnres"}:
            return super().forward(sources, extra_sources=extra_sources)
        if self.mode == "temporal_residual":
            cur = super().forward(sources, extra_sources=extra_sources)
            prev = F.pad(cur[..., :-1, :], (0, 0, 1, 0)) if cur.ndim >= 3 else torch.zeros_like(cur)
            mix_logits = F.linear(
                cur.float(), self.temporal_gate.weight.float(), self.temporal_gate.bias.float()
            ).reshape(*cur.shape[:-1], 2, self.width)
            mix = mix_logits.softmax(dim=-2)
            return (mix[..., 0, :] * cur.float() + mix[..., 1, :] * prev.float()).to(cur.dtype)
        if self.mode in {"denseformer", "mudd"}:
            states = torch.stack(sources, -2) if not isinstance(sources, Tensor) else sources
            if not self.separate_sublayers:
                indices = list(range(0, states.shape[-2], 2))
                if indices[-1] != states.shape[-2] - 1:
                    indices.append(states.shape[-2] - 1)
                states = states[..., indices, :]
            if not self.include_embed and states.shape[-2] > 1:
                states = states[..., 1:, :]
            count = states.shape[-2]
            if count > self.max_sources:
                raise ValueError("Depth source capacity exceeded")
            if self.mode == "mudd":
                h = states[..., -1, :].float()
                h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
                weights = F.linear(h, self.mudd_proj.weight[:count].float()) + self.mudd_bias[:count].float()
                return (states[..., -1, :].float() + (weights.unsqueeze(-1) * states.float()).sum(-2)).to(states.dtype)
            weights = self.depth_weights[:count].to(states.dtype)
            # Identity initialization selects the latest reconstructed state.
            return states[..., -1, :] + (weights.unsqueeze(-1) * states).sum(-2)
        values = self.source_values(sources, extra_sources=extra_sources)
        work = values.float()
        keys = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        if self.mode == "mhar":
            v = work.reshape(*work.shape[:-1], self.heads, self.width // self.heads)
            k = keys.reshape_as(v)
            scores = (k * self.depth_queries.float()).sum(-1)
            return (scores.softmax(-2).unsqueeze(-1) * v).sum(-3).flatten(-2).to(values.dtype)
        if self.mode == "lr_attnres":
            projected = F.linear(keys, self.depth_keys.weight.float())
            weights = (projected * self.depth_queries.float()).sum(-1).softmax(-1)
            return (weights.unsqueeze(-1) * work).sum(-2).to(values.dtype)
        if self.mode == "moda":
            weights = torch.einsum("...sd,hd->...hs", keys, self.depth_queries.float()).softmax(-1)
            branches = torch.einsum("...hs,...sd->...hd", weights, work)
            mixture = F.linear(work[..., -1, :], self.branch_gate.weight.float()).softmax(-1)
            return (branches * mixture.unsqueeze(-1)).sum(-2).to(values.dtype)
        if self.mode == "msar":
            # Each scale pools causal temporal context before depth attention.
            b, t, depth, d = work.shape
            temporal = work.permute(0, 2, 3, 1).reshape(b * depth, d, t)
            pools = [
                F.conv1d(F.pad(temporal, (scale - 1, 0)), conv.weight.float(), groups=d)
                for scale, conv in zip(self.pool_scales, self.temporal_convs)
            ]
            pooled = sum(w * p for w, p in zip(self.scale_gate.float().softmax(0), pools))
            pooled = pooled.reshape(b, depth, d, t).permute(0, 3, 1, 2)
            if self.depth_heads > 1:
                p_heads = pooled.reshape(b, t, depth, self.depth_heads, d // self.depth_heads)
                scores = (p_heads * self.query.float()).sum(-1).softmax(-2)
                return (scores.unsqueeze(-1) * p_heads).sum(-3).flatten(-2).to(values.dtype)
            scores = (pooled * self.query.float()).sum(-1).softmax(-1)
            return (scores.unsqueeze(-1) * pooled).sum(-2).to(values.dtype)
        if self.mode == "whitematter":
            compression = self.compress_depth[: values.shape[-2]].float().softmax(0)
            compressed = torch.einsum("...sd,sk->...kd", work, compression)
            return (compressed * self.depth_queries.float().softmax(-1).unsqueeze(-1)).sum(-2).to(values.dtype)
        if self.mode == "ldm":
            d_h = self.width // self.heads
            k_all = F.linear(work, self.ldm_k_proj.weight.float()).reshape(*work.shape[:-1], self.heads, d_h)
            k_all = k_all * torch.rsqrt(k_all.square().mean(-1, keepdim=True) + self.eps)
            v_all = work.reshape(*work.shape[:-1], self.heads, d_h)
            gates = F.linear(work, self.ldm_gate.weight.float(), self.ldm_gate.bias.float()).reshape(
                *work.shape[:-1], 2, self.heads
            )
            alpha = torch.sigmoid(gates[..., 0, :])
            beta = torch.sigmoid(gates[..., 1, :])
            mem = torch.zeros((*work.shape[:-2], self.heads, d_h, d_h), device=work.device, dtype=torch.float32)
            for s_idx in range(work.shape[-2]):
                mem = alpha[..., s_idx, :, None, None] * mem + beta[..., s_idx, :, None, None] * (
                    k_all[..., s_idx, :, :, None] * v_all[..., s_idx, :, None, :]
                )
            q_cur = F.linear(work[..., -1, :], self.ldm_q_proj.weight.float()).reshape(
                *work.shape[:-2], self.heads, d_h
            )
            q_cur = q_cur * torch.rsqrt(q_cur.square().mean(-1, keepdim=True) + self.eps)
            mem_read = torch.einsum("...hd,...hdv->...hv", q_cur, mem).flatten(-2)
            return (work[..., -1, :] + mem_read).to(values.dtype)
        raise ValueError(f"Unknown depth residual: {self.mode}")


class ResidualUpdate(nn.Module):
    """Per-sublayer residual update; bridge is the matched encoder state."""

    def __init__(self, config):
        super().__init__()
        self.mode, self.eps = config.residual, config.norm_eps
        if self.mode not in {
            "prenorm",
            "postnorm",
            "deepnorm",
            "perinorm",
            "value_residual",
            "ngpt",
            "dual_stream_norm",
            "post_ln_revival",
            "sandwich",
            "ddl",
            "unet_skip",
            "laurel",
        }:
            raise ValueError(f"Unknown per-sublayer residual: {self.mode}")
        d = config.d_model
        if self.mode == "laurel":
            # Low-rank augmented residual, arXiv:2411.07501.
            self.alpha = nn.Parameter(torch.ones(d))
            self.alpha._tinyarch_role = "gate_1d"
            self.down = nn.Linear(d, max(1, d // 4), bias=False)
            self.up = nn.Linear(max(1, d // 4), d, bias=False)
        if self.mode == "ngpt":
            self.eigen_lr = nn.Parameter(torch.full((d,), 0.1))
        if self.mode in {"dual_stream_norm", "post_ln_revival", "sandwich"}:
            self.post_norm = nn.LayerNorm(d, eps=self.eps)
        if self.mode == "dual_stream_norm":
            self.branch_norm = nn.LayerNorm(d, eps=self.eps)
        if self.mode == "post_ln_revival":
            self.branch_gate = nn.Parameter(torch.tensor(-2.0))
        if self.mode == "unet_skip":
            self.bridge_gate = nn.Parameter(torch.tensor(0.0))
        if self.mode == "ddl":
            self.key_proj = nn.Linear(d, d, bias=False)
            self.beta_proj = nn.Linear(d, 1)

    def forward(self, x: Tensor, out: Tensor, bridge: Tensor | None = None) -> Tensor:
        if self.mode == "laurel":
            return self.alpha.to(x.dtype) * x + self.up(self.down(x)) + out
        if self.mode == "ngpt":
            base = F.normalize(x.float(), dim=-1, eps=self.eps)
            target = F.normalize(out.float(), dim=-1, eps=self.eps)
            mixed = base + self.eigen_lr.float().abs() * (target - base)
            return F.normalize(mixed, dim=-1, eps=self.eps).to(x.dtype)
        if self.mode == "dual_stream_norm":
            return self.post_norm(x) + self.branch_norm(out)
        if self.mode == "post_ln_revival":
            return x + self.branch_gate.sigmoid() * (self.post_norm(x + out) - x)
        if self.mode == "sandwich":
            return x + self.post_norm(out)
        if self.mode == "unet_skip":
            return x + out if bridge is None else x + out + self.bridge_gate.sigmoid() * bridge
        if self.mode == "ddl":
            key = F.normalize(self.key_proj(x).float(), dim=-1, eps=self.eps)
            # Beta in (0, 2) spans identity, projection, and reflection.
            beta = 2.0 * self.beta_proj(x).float().sigmoid()
            prediction = (key * x.float()).sum(-1, keepdim=True)
            value = (key * out.float()).sum(-1, keepdim=True)
            return (x.float() - beta * key * (prediction - value)).to(x.dtype)
        return x + out


LoomAttentionRouter = HyperConnectionRouter
