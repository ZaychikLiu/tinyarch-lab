"""Composable language model with residual, recurrent-depth and memory routing."""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn

from ..losses import apply_softcap, compute_lm_loss, output_z_loss
from .config import LMConfig
from .macro.looped import (
    PRC_LOOP_MODES,
    ALFAggregator,
    FinalLoopMixtureGate,
    LoopController,
    LoopResAggregator,
    MoLAAggregator,
    shift_prefix_memory,
)
from .macro.memory import (
    CartridgePrefix,
    EngramMemory,
    HashedNgramMemory,
    MemoryAttentionValueAug,
    OverEmbeddingMemory,
    PLEStemMemory,
    ProductKeyMemory,
    XGramMemory,
)
from .macro.moe import DenseFFN, MoEFFN, ResidualShortConv1d, build_ffn
from .macro.residual import (
    DEPTH_MODES,
    HC_MODES,
    DepthResidualAggregator,
    HyperConnectionReadMerge,
    HyperConnectionRouter,
    ResidualUpdate,
)
from .mixers.attention import _kv_share_producer_idx
from .mixers.hybrid import build_mixer
from .mixers.modifiers import CanonABCD, CopyPasteLMHead
from .norms import _rms, build_norm


class RankGatedNorm(nn.Module):
    """Low-rank GatedNorm: y = weight * rms(x) * 2 * sigmoid(silu(rms(x) W_down) W_up)."""

    def __init__(self, dim: int, rank: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        eff_rank = max(1, min(rank, max(8, dim // 4), dim)) if dim >= 2 else 1
        self.weight = nn.Parameter(torch.ones(dim))
        self.weight._tinyarch_role = "norm_1d"
        self.w_down = nn.Linear(dim, eff_rank, bias=False)
        self.w_up = nn.Linear(eff_rank, dim, bias=False)
        nn.init.zeros_(self.w_up.weight)
        self.w_down.weight._tinyarch_role = "gate_1d"
        self.w_up.weight._tinyarch_role = "gate_1d"

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)
        self.w_down.reset_parameters()
        nn.init.zeros_(self.w_up.weight)

    def forward(self, x: Tensor) -> Tensor:
        rms = _rms(x, self.eps)
        gate = 2.0 * torch.sigmoid(self.w_up(F.silu(self.w_down(rms))))
        return rms * self.weight.to(x.dtype) * gate.to(x.dtype)


def _build_norm(config: LMConfig, dim: int) -> nn.Module:
    if config.norm == "gatednorm":
        return RankGatedNorm(dim, rank=getattr(config, "gated_norm_rank", 64), eps=config.norm_eps)
    return build_norm(config.norm, dim, config.norm_eps, group_size=getattr(config, "norm_group_size", 64))


def _is_fake(x: Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return isinstance(x, FakeTensor) or x.device.type == "meta"


class _Sparse24(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        width = weight.shape[-1]
        padded = F.pad(weight, (0, (-width) % 4)).reshape(weight.shape[0], -1, 4)
        chosen = padded.detach().abs().topk(2, dim=-1).indices
        mask = torch.zeros_like(padded).scatter(-1, chosen, 1)
        sparse = (padded * mask).reshape(weight.shape[0], -1)[:, :width]
        return weight + (sparse - weight).detach()


class _BitNet158Weight(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        if _is_fake(weight):
            return weight
        scale = weight.float().abs().mean().clamp_min(1e-5)
        w_q = ((weight.float() / scale).round().clamp(-1.0, 1.0) * scale).to(weight.dtype)
        return weight + (w_q - weight).detach()


class ModularBlock(nn.Module):
    """Two sublayers with independently parameterized residual routing."""

    def __init__(
        self,
        config: LMConfig,
        layer_idx: int,
        mixer_type: str,
        pe_type: str,
        shared_experts_pool: nn.ModuleList | None = None,
    ):
        super().__init__()
        self.config, self.layer_idx, self.mixer_type = config, layer_idx, mixer_type
        self.mixer = build_mixer(config, layer_idx, mixer_type, pe_type)
        self.ffn = build_ffn(config, layer_idx, shared_experts_pool)
        self.norm1 = _build_norm(config, config.d_model)
        self.norm2 = _build_norm(config, config.d_model)
        self.post1 = _build_norm(config, config.d_model) if config.residual == "perinorm" else nn.Identity()
        self.post2 = _build_norm(config, config.d_model) if config.residual == "perinorm" else nn.Identity()
        self.dropout = nn.Dropout(config.dropout)
        self.carving_weights = nn.Parameter(torch.full((2,), 0.95)) if config.carving_gates else None
        self.alpha = (2 * config.n_layers) ** 0.25 if config.residual == "deepnorm" else 1.0
        self.hc = config.residual in HC_MODES
        self.attnres = config.residual in DEPTH_MODES
        update_config = config
        if config.residual == "unet_skip" and layer_idx < (config.n_layers + 1) // 2:
            update_config = config.with_updates(residual="prenorm")
        self.residual_update = ResidualUpdate(update_config) if not (self.hc or self.attnres) else None
        self.canon = (
            nn.ModuleList(CanonABCD(config.d_model, config.conv_kernel_size) for _ in range(4))
            if config.canon_abcd
            else None
        )
        self.canon_writes = (
            nn.ModuleList(ResidualShortConv1d(config.d_model, config.conv_kernel_size) for _ in range(2))
            if getattr(config, "canon_write", False)
            else None
        )
        self.x0_lambdas = nn.Parameter(torch.zeros(2)) if config.use_resid_x0_lambdas else None
        if getattr(config, "use_layer_scalar", False):
            self.layer_scalar = nn.Parameter(torch.ones(()))
            self.layer_scalar._tinyarch_role = "gate_1d"
        else:
            self.register_parameter("layer_scalar", None)
        sig_params = inspect.signature(self.mixer.forward).parameters
        self.mixer_keywords = frozenset(sig_params)
        self.mixer_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if self.hc:
            self.routes = nn.ModuleList(
                [
                    HyperConnectionRouter(
                        config.d_model,
                        config.hc_streams,
                        config.residual,
                        config.mhc_sinkhorn_iters,
                        active_streams=config.xhc_active_streams,
                        loom_streams=config.loom_streams,
                        n_heads=config.n_heads,
                    )
                    for _ in range(2)
                ]
            )
        if self.hc and config.residual == "simple_hc":
            self.routes[1] = self.routes[0]
        if self.attnres:
            plan = LoopController.plan(config)
            depth = len(plan)
            separate_sublayers = config.attnres_separate_sublayers and (
                getattr(config, "attnres_granularity", "sublayer") == "sublayer"
            )
            extra_depth_sources = (
                1
                if (getattr(config, "use_ngram_memory", False) and getattr(config, "ngram_inject", "embed") == "source")
                else 0
            )
            sublayer_sources = 2 * depth if separate_sublayers else depth
            size = (
                max(1, (sublayer_sources + config.attnres_blocks - 1) // config.attnres_blocks)
                if config.residual == "block_attnres"
                else None
            )
            max_sources = 1 + extra_depth_sources + 2 * depth

            def _make_depth_agg() -> DepthResidualAggregator:
                module = DepthResidualAggregator(config, max_sources, size)
                if config.residual in ("mhar", "lr_attnres", "moda", "whitematter", "mudd"):
                    module.register_parameter("query", None)
                if config.residual in ("mhar", "lr_attnres", "moda", "msar", "whitematter", "mudd"):
                    module.register_parameter("previous_bias", None)
                return module

            def pair():
                modules = nn.ModuleList(_make_depth_agg() for _ in range(2))
                if not separate_sublayers:
                    modules[1] = modules[0]
                return modules

            if config.loop_untie_attnres_queries:
                executed_steps = sorted({step for layer, step in plan if layer == layer_idx})
                self.loop_step_indices = {step: index for index, step in enumerate(executed_steps)}
                self.loop_aggregators = nn.ModuleList(pair() for _ in executed_steps)
                if getattr(config, "attnres_qkv_split", False):
                    self.loop_aggregators_k = nn.ModuleList(_make_depth_agg() for _ in executed_steps)
                    self.loop_aggregators_v = nn.ModuleList(_make_depth_agg() for _ in executed_steps)
            else:
                self.aggregators = pair()
                if getattr(config, "attnres_qkv_split", False):
                    self.aggregators_k = _make_depth_agg()
                    self.aggregators_v = _make_depth_agg()

    def forward(
        self,
        x: Tensor,
        *,
        token_ids: Tensor | None = None,
        shared_kv: Any = None,
        v0: Tensor | None = None,
        v_aug: Tensor | None = None,
        exec_mode: str | None = None,
        sources: list[Tensor] | None = None,
        extra_sources: list[Tensor] | None = None,
        residual_scale: float = 1.0,
        step: int = 0,
        embedded: Tensor | None = None,
        bridge: Tensor | None = None,
        shared_indexer_logits: Tensor | None = None,
        mirror_h: Tensor | None = None,
        active_mask: Tensor | None = None,
        loop_repeats: int | None = None,
        initial_state: Any = None,
        alf_agg: ALFAggregator | None = None,
        alf_prev_sublayers: list[Tensor] | None = None,
        alf_sublayer_base: int = 0,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        if v_aug is not None and v_aug.ndim == 3:
            b, t, _ = v_aug.shape
            v_aug = v_aug.reshape(b, t, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
            v_aug = v_aug.repeat_interleave(self.config.n_heads // self.config.n_kv_heads, dim=1)
        aux = x.new_zeros((), dtype=torch.float32)
        if self.carving_weights is not None:
            aux = aux + self.config.carving_l1_coef * self.carving_weights.clamp(0.0, 1.0).mean()
        extras: dict[str, Any] = {}
        sublayer_outputs: list[Tensor] = []
        active_bool = None
        if active_mask is not None:
            ab = active_mask.bool()
            if ab.ndim == 3 and ab.shape[-1] == 1:
                ab = ab.squeeze(-1)
            active_bool = ab.unsqueeze(-1)
        active_hc = active_bool.unsqueeze(-2) if (active_bool is not None and self.hc) else active_bool
        gate_src = x.mean(dim=-2) if self.hc else x
        for idx, norm in enumerate((self.norm1, self.norm2)):
            before_sub = x
            ctx = None
            k_in = v_in = None
            if self.hc:
                branch, ctx = self.routes[idx].read(
                    x, gate_src=gate_src if self.config.residual == "simple_hc" else None
                )
            elif self.attnres:
                if sources is None:
                    raise ValueError("Attention residuals require a shared depth-source list")
                agg = (
                    self.loop_aggregators[self.loop_step_indices[step]]
                    if hasattr(self, "loop_aggregators")
                    else self.aggregators
                )[idx]
                branch = agg(sources, extra_sources=extra_sources)
                if idx == 0 and (hasattr(self, "aggregators_k") or hasattr(self, "loop_aggregators_k")):
                    agg_k = (
                        self.loop_aggregators_k[self.loop_step_indices[step]]
                        if hasattr(self, "loop_aggregators_k")
                        else self.aggregators_k
                    )
                    agg_v = (
                        self.loop_aggregators_v[self.loop_step_indices[step]]
                        if hasattr(self, "loop_aggregators_v")
                        else self.aggregators_v
                    )
                    k_in = agg_k(sources, extra_sources=extra_sources)
                    v_in = agg_v(sources, extra_sources=extra_sources)
            else:
                branch = x
            if alf_agg is not None:
                sub_depth = alf_sublayer_base + idx
                if alf_prev_sublayers and sub_depth < len(alf_prev_sublayers):
                    candidates = alf_prev_sublayers[sub_depth:]
                elif embedded is not None and sub_depth > 0:
                    candidates = [embedded, branch]
                else:
                    candidates = [branch]
                alf_delta = alf_agg(branch, candidates)
                branch = branch + (alf_delta * active_bool.to(branch.dtype) if active_bool is not None else alf_delta)
            residual_input = branch
            if self.canon is not None:
                if active_bool is not None:
                    canon_in = branch * active_bool.to(branch.dtype)
                    branch = torch.where(active_bool, self.canon[2 * idx](canon_in), branch)
                else:
                    branch = self.canon[2 * idx](branch)
            if self.config.residual not in ("postnorm", "deepnorm"):
                if active_bool is not None and isinstance(norm, nn.Sequential):
                    for sub_op in norm:
                        if hasattr(sub_op, "size") or isinstance(sub_op, nn.Conv1d):
                            branch = torch.where(active_bool, sub_op(branch * active_bool.to(branch.dtype)), branch)
                        else:
                            branch = sub_op(branch)
                else:
                    branch = norm(branch)
            if idx == 0:
                kwargs = dict(
                    shared_kv=shared_kv,
                    v0=v0,
                    v_aug=v_aug,
                    exec_mode=exec_mode,
                    token_ids=token_ids,
                    shared_indexer_logits=shared_indexer_logits,
                    mirror_h=mirror_h,
                    initial_state=initial_state,
                )
                if k_in is not None:
                    kwargs["k_in"] = k_in
                if v_in is not None:
                    kwargs["v_in"] = v_in
                out, loss, extras = self.mixer(
                    branch, **{k: v for k, v in kwargs.items() if self.mixer_var_kwargs or k in self.mixer_keywords}
                )
            else:
                if isinstance(self.ffn, MoEFFN):
                    out, loss = self.ffn(branch, token_ids=token_ids, step=step, active_mask=active_mask)
                    if self.config.loop_mode == "circle" and loop_repeats is not None and loop_repeats > 0:
                        loss = loss * (self.ffn.aux_repeats / loop_repeats)
                else:
                    ffn_sig = inspect.signature(self.ffn.forward).parameters
                    if "active_mask" in ffn_sig:
                        out, loss = self.ffn(branch, token_ids=token_ids, active_mask=active_mask)
                    else:
                        out, loss = self.ffn(branch, token_ids=token_ids)
            aux = aux + loss
            if active_bool is not None:
                out = out * active_bool.to(out.dtype)
            if self.canon is not None:
                out = self.canon[2 * idx + 1](out)
                if active_bool is not None:
                    out = out * active_bool.to(out.dtype)
            if self.canon_writes is not None:
                out = self.canon_writes[idx](out, active_mask=active_mask)
            if self.x0_lambdas is not None and embedded is not None:
                out = out + self.x0_lambdas[idx].to(out.dtype) * embedded
            if self.config.residual == "perinorm":
                out = (self.post1 if idx == 0 else self.post2)(out)
            if self.carving_weights is not None:
                out = out * self.carving_weights[idx].clamp(0.0, 1.0)
            out = self.dropout(out) * residual_scale
            if active_bool is not None:
                out = out * active_bool.to(out.dtype)
            if self.hc:
                x = self.routes[idx].write(x, out, ctx)
            elif self.attnres:
                if sources is None:
                    raise ValueError("Attention residuals require a shared depth-source list")
                masked_out = out if active_bool is None else out * active_bool.to(out.dtype)
                x = residual_input + masked_out
                sources.append(x if self.config.residual in ("denseformer", "mudd") else masked_out)
            else:
                if self.residual_update is None:
                    raise RuntimeError("ResidualUpdate is required for standard residual mode")
                x = self.residual_update(self.alpha * x, out, bridge=bridge)
                if self.config.residual in ("postnorm", "deepnorm"):
                    x = norm(x)
            if active_hc is not None:
                x = torch.where(active_hc, x, before_sub)
            if alf_agg is not None:
                sublayer_outputs.append(x.mean(-2) if self.hc else x)
        if self.layer_scalar is not None:
            scalar_x = x * self.layer_scalar.to(x.dtype)
            x = torch.where(active_hc, scalar_x, x) if active_hc is not None else scalar_x
        if alf_agg is not None:
            extras["sublayer_outputs"] = sublayer_outputs
        return x, aux, extras


class _SequentialMTPStage(nn.Module):
    """Single DeepSeek-V3 style sequential MTP block."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.hidden_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.embed_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.ffn_norm = build_norm("rmsnorm", config.d_model, config.norm_eps)
        self.ffn = DenseFFN(config.with_updates(ffn="swiglu"))

    def forward(self, hidden: Tensor, token_embeds: Tensor) -> Tensor:
        combined = torch.cat((self.hidden_norm(hidden), self.embed_norm(token_embeds)), dim=-1)
        h = self.proj(combined)
        ffn_out, _ = self.ffn(self.ffn_norm(h))
        return h + ffn_out


class SequentialMTPModule(nn.Module):
    """Chained DeepSeek-V3 Multi-Token Prediction stages sharing token_embedding & lm_head."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.stages = nn.ModuleList(_SequentialMTPStage(config) for _ in range(int(config.use_mtp_heads)))

    def forward(
        self,
        hidden: Tensor,
        targets: Tensor,
        token_embedding: nn.Embedding,
        final_norm: nn.Module,
        lm_head: nn.Linear,
    ) -> list[Tensor]:
        losses: list[Tensor] = []
        h = hidden
        seq_len = targets.shape[1]
        for offset, stage in enumerate(self.stages, 1):
            if offset >= seq_len:
                break
            step_tokens = targets[:, offset - 1 : seq_len - 1]
            valid_tok = step_tokens.ne(-100)
            safe_tok = torch.where(valid_tok, step_tokens, 0)
            tok_emb = token_embedding(safe_tok).to(h.dtype) * valid_tok.unsqueeze(-1).to(h.dtype)
            h = stage(h[:, :-1], tok_emb)
            future = targets[:, offset:]
            logits = apply_softcap(
                lm_head(final_norm(h)),
                self.config.logit_softcap,
                self.config.softcap_mode,
            ).float()
            loss = compute_lm_loss(
                logits.reshape(-1, self.config.vocab_size),
                future.reshape(-1),
                mode=self.config.lm_loss_mode,
                alpha=self.config.lm_loss_alpha,
                reduction="sum",
                **({"stable_cancellation": True} if getattr(self.config, "stable_ce_cancellation_fix", False) else {}),
            ) / future.ne(-100).sum().clamp_min(1)
            losses.append(loss)
        return losses


class ModularLM(nn.Module):
    """Composable causal language model combining attention, FFN, residual, loop, and memory axes."""

    def __init__(self, config: LMConfig):
        super().__init__()
        config.validate()
        self.config = config
        self._activation_checkpointing = False
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        memory_types: dict[str, type[nn.Module]] = {
            "engram": EngramMemory,
            "xgram": XGramMemory,
            "pkm": ProductKeyMemory,
            "ple_stem": PLEStemMemory,
            "cartridge": CartridgePrefix,
            "oe": OverEmbeddingMemory,
        }
        self.memory: nn.Module | None = (
            memory_types[config.memory_aug](config) if config.memory_aug in memory_types else None
        )
        if isinstance(self.memory, ProductKeyMemory):
            # Hidden-state lookup uses the model embedding, not a second token stem.
            self.memory.token_stem = None
        self.value_memory = MemoryAttentionValueAug(config) if config.memory_aug == "memory_attn" else None
        self.ngram_memory = HashedNgramMemory(config) if getattr(config, "use_ngram_memory", False) else None
        self.canon_embed = (
            ResidualShortConv1d(config.d_model, config.conv_kernel_size)
            if getattr(config, "canon_embed", False)
            else None
        )
        self.canon_readout = (
            ResidualShortConv1d(config.d_model, config.conv_kernel_size)
            if getattr(config, "canon_readout", False)
            else None
        )
        self.ihc_final_merge = (
            HyperConnectionReadMerge(config.d_model, config.hc_streams) if config.residual == "ihc" else None
        )
        self.blocks = nn.ModuleList()
        shared_pool = None
        block_config = (
            config.with_updates(ffn="moe")
            if config.loop_mode == "foil" and config.ffn not in ("moe", "latent_moe")
            else config
        )
        for i, (mixer, pe) in enumerate(zip(config.resolved_layer_mixers(), config.resolved_layer_pes())):
            block = ModularBlock(block_config, i, mixer, pe, shared_pool)
            self.blocks.append(block)
            if config.moe_shared_pool and isinstance(block.ffn, MoEFFN):
                shared_pool = block.ffn.experts
        if config.loop_mode == "foil":
            shared = next(b.ffn for b in self.blocks if isinstance(b.ffn, MoEFFN))
            for block in self.blocks:
                if isinstance(block.ffn, MoEFFN):
                    block.ffn = shared
        if config.residual == "simple_hc":
            for i, block in enumerate(self.blocks):
                block.routes = self.blocks[i - i % config.simplehc_group].routes
        self.hnet_gate = nn.Linear(config.d_model, 1) if config.use_hnet_chunk and config.n_layers >= 3 else None
        if self.hnet_gate is not None:
            for parameter in self.hnet_gate.parameters():
                parameter._tinyarch_role = "router"
        self.loop = LoopController(config)
        self.mola_agg = (
            MoLAAggregator(config.d_model, max(1, self.loop.repeats), eps=config.norm_eps, init_std=config.init_std)
            if config.loop_mode in ("molt_r", "molt_kv", "u_molt")
            else None
        )
        final_branches = int(getattr(config, "loop_final_mixture_branches", 1))
        self.final_loop_mixture = (
            FinalLoopMixtureGate(config.d_model, final_branches, init_std=config.init_std)
            if final_branches >= 2
            else None
        )
        use_loopres = config.loop_mode == "loopres" or int(getattr(config, "loopres_window", 0)) > 0
        lr_window = int(getattr(config, "loopres_window", 0))
        eff_lr_window = lr_window if lr_window > 0 else max(2, self.loop.repeats)
        self.loopres_agg = (
            LoopResAggregator(
                config.d_model, max(1, self.loop.repeats), eff_lr_window, eps=config.norm_eps, init_std=config.init_std
            )
            if use_loopres
            else None
        )
        use_alf = config.loop_mode == "alf" or bool(getattr(config, "alf_feedback", False))
        self.alf_agg = (
            ALFAggregator(config.d_model, max(1, 2 * config.n_layers), eps=config.norm_eps, init_std=config.init_std)
            if use_alf
            else None
        )
        self.ar_hidden_bridge = (
            nn.Linear(config.d_model, config.d_model, bias=False)
            if getattr(config, "ar_continuous_hidden", False)
            else None
        )
        if self.ar_hidden_bridge is not None:
            nn.init.normal_(self.ar_hidden_bridge.weight, std=config.init_std)
        self.final_norm = _build_norm(config, config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.normal_(self.token_embedding.weight, std=config.init_std)
        if config.tie_embeddings and not config.mup_enabled:
            self.lm_head.weight = self.token_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.init_std)
        already_inited_embeddings = {id(self.token_embedding.weight)}
        if self.loop.step_embeddings is not None:
            already_inited_embeddings.add(id(self.loop.step_embeddings.weight))
        if self.loop.iter_adaln is not None:
            already_inited_embeddings.add(id(self.loop.iter_adaln.weight))
        if self.ngram_memory is not None:
            already_inited_embeddings.update(id(t.weight) for t in self.ngram_memory.tables)
        for mod_name, module in self.named_modules():
            if isinstance(module, nn.Embedding) and id(module.weight) not in already_inited_embeddings:
                if (
                    not mod_name.endswith(".value_embed")
                    and not _is_fake(module.weight)
                    and torch.count_nonzero(module.weight) != 0
                ):
                    nn.init.normal_(module.weight, mean=0.0, std=config.init_std)

        self.copy_head = CopyPasteLMHead(config.d_model, config.vocab_size) if config.use_cplm_head else None
        if self.copy_head is not None:
            self.copy_head.lm_head = self.lm_head
        n_mtp = int(config.use_mtp_heads)
        self.mtp_module: SequentialMTPModule | None
        if n_mtp > 0 and getattr(config, "mtp_mode", "parallel_linear") == "sequential_block":
            self.mtp_heads = nn.ModuleList()
            self.mtp_module = SequentialMTPModule(config)
        else:
            self.mtp_heads = nn.ModuleList(
                nn.Linear(config.d_model, config.vocab_size, bias=False) for _ in range(n_mtp)
            )
            self.mtp_module = None
        self.smear_gate = nn.Parameter(torch.zeros(config.d_model)) if config.use_smear else None
        self.backout = nn.Parameter(torch.zeros(config.d_model)) if config.use_backout else None
        self.sps_token = nn.Parameter(torch.zeros(config.d_model)) if config.use_sps_stream else None
        if config.mup_enabled:
            roles = self.parameter_groups_by_role()
            with torch.no_grad():
                for p in roles["embedding"]:
                    nn.init.normal_(p, std=0.25)
                for p in roles["matrix_muon"]:
                    if p.ndim == 2:
                        nn.init.normal_(p, std=p.shape[1] ** -0.5)
                for p in roles["lm_head"]:
                    nn.init.normal_(p, std=math.sqrt(config.mup_base_width) / config.d_model)
        if config.zero_init_residual:
            residual_proj_names = ("out_proj", "o_proj", "w_down", "down_proj")
            for block in self.blocks:
                mixer_out = getattr(block.mixer, "out_proj", None)
                if isinstance(mixer_out, nn.Linear):
                    nn.init.zeros_(mixer_out.weight)
                else:
                    for name, module in block.mixer.named_modules():
                        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in residual_proj_names:
                            nn.init.zeros_(module.weight)
                ffn_out = getattr(block.ffn, "out_proj", None)
                if isinstance(block.ffn, MoEFFN) and isinstance(ffn_out, nn.Linear):
                    nn.init.zeros_(ffn_out.weight)
                else:
                    for name, module in block.ffn.named_modules():
                        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in residual_proj_names:
                            nn.init.zeros_(module.weight)
        use_sparse_2_4 = bool(config.weight_sparsity_2_4)
        use_bitnet = bool(getattr(config, "bitnet_ternary", False))
        if use_sparse_2_4 or use_bitnet:
            from torch.nn.utils import parametrize

            matrix_ids = {id(p) for p in self.parameter_groups_by_role()["matrix_muon"]}
            target_linears = [
                module for module in self.modules() if isinstance(module, nn.Linear) and id(module.weight) in matrix_ids
            ]
            for module in target_linears:
                if use_sparse_2_4:
                    parametrize.register_parametrization(module, "weight", _Sparse24())
                if use_bitnet:
                    parametrize.register_parametrization(module, "weight", _BitNet158Weight())

    def set_step(self, step: int) -> None:
        """Propagate the current training step to child modules that track step schedules."""
        for module in self.modules():
            if module is not self and callable(getattr(module, "set_step", None)):
                module.set_step(step)

    def _shift_depth_sources(self, sources: list[Tensor], delta: Tensor) -> list[Tensor]:
        separate = self.config.attnres_separate_sublayers and (
            getattr(self.config, "attnres_granularity", "sublayer") == "sublayer"
        )
        if self.config.residual in ("denseformer", "mudd", "block_attnres") or not separate:
            return [*sources[:-1], sources[-1] + delta]
        return [source + delta for source in sources]

    @staticmethod
    def _checkpoint_block_xla(
        xla_checkpoint: Any, run_block: Any, inputs: Any
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Run one block under torch_xla activation checkpointing with explicit tensor boundaries."""

        def _pack_tensors(obj: Any, tensors: list[Tensor]) -> Any:
            if isinstance(obj, Tensor) and obj.is_floating_point():
                idx = len(tensors)
                tensors.append(obj)
                return ("T", idx)
            if isinstance(obj, dict):
                return ("D", [(k, _pack_tensors(v, tensors)) for k, v in obj.items()])
            if isinstance(obj, tuple):
                return ("U", [_pack_tensors(v, tensors) for v in obj])
            if isinstance(obj, list):
                return ("L", [_pack_tensors(v, tensors) for v in obj])
            return ("V", obj)

        def _unpack_tensors(spec: Any, tensors: tuple[Tensor, ...]) -> Any:
            kind, payload = spec
            if kind == "T":
                return tensors[payload]
            if kind == "D":
                return {k: _unpack_tensors(v, tensors) for k, v in payload}
            if kind == "U":
                return tuple(_unpack_tensors(v, tensors) for v in payload)
            if kind == "L":
                return [_unpack_tensors(v, tensors) for v in payload]
            return payload

        unpack_args = isinstance(inputs, tuple)
        in_tensors: list[Tensor] = []
        in_spec = _pack_tensors(inputs, in_tensors)
        spec_box: list[Any] = []
        side_box: list[dict[str, Any]] = []

        def _run_xla(*flat_in: Tensor) -> tuple[Tensor, ...]:
            unpacked_in = _unpack_tensors(in_spec, flat_in)
            out_x, out_loss, out_extra = run_block(*unpacked_in) if unpack_args else run_block(unpacked_in)
            if not side_box:
                detached_extra: dict[str, Any] = {}
                if isinstance(out_extra.get("final_state"), Tensor):
                    detached_extra["final_state"] = out_extra["final_state"].detach()
                if out_extra.get("final_states") is not None:
                    detached_extra["final_states"] = (
                        _unpack_tensors(_pack_tensors(out_extra["final_states"], []), ())
                        if False
                        else (
                            [s.detach() if isinstance(s, Tensor) else s for s in out_extra["final_states"]]
                            if isinstance(out_extra["final_states"], list)
                            else out_extra["final_states"].detach()
                            if isinstance(out_extra["final_states"], Tensor)
                            else out_extra["final_states"]
                        )
                    )
                if "telemetry" in out_extra:
                    detached_extra["telemetry"] = out_extra["telemetry"]
                side_box.append(detached_extra)
            grad_extra = {k: v for k, v in out_extra.items() if k not in ("final_state", "final_states", "telemetry")}
            tensors: list[Tensor] = []
            spec = _pack_tensors((out_x, out_loss, grad_extra), tensors)
            spec_box[:] = [spec]
            return tuple(tensors)

        flat_outputs = xla_checkpoint(_run_xla, *in_tensors)
        out_x, out_loss, grad_extra = _unpack_tensors(spec_box[0], flat_outputs)
        extra = {**grad_extra, **(side_box[0] if side_box else {})}
        return out_x, out_loss, extra

    @staticmethod
    def compress_terminal_loop_cache(past_kv: Any) -> Any:
        """Promote terminal-pass KV / ShortConv states into pass-0 slots for 1-pass decode."""
        if past_kv is None:
            return None
        if isinstance(past_kv, (list, tuple)):
            merged: dict[int, Any] = {}
            for step_entry in past_kv:
                if isinstance(step_entry, dict):
                    merged.update(step_entry)
                elif isinstance(step_entry, (list, tuple)):
                    for layer_idx, item in enumerate(step_entry):
                        if item is not None:
                            merged[layer_idx] = item
            return [merged]
        if isinstance(past_kv, dict):
            if not past_kv:
                return {}
            sample_key = next(iter(past_kv))
            if isinstance(sample_key, tuple) and len(sample_key) == 2:
                by_layer: dict[int, tuple[int, Any]] = {}
                for (step_idx, layer_idx), val in past_kv.items():
                    prev = by_layer.get(layer_idx)
                    if prev is None or step_idx >= prev[0]:
                        by_layer[layer_idx] = (step_idx, val)
                return {(0, layer_idx): val for layer_idx, (_, val) in sorted(by_layer.items())}
            if all(isinstance(v, dict) and isinstance(k, int) for k, v in past_kv.items()):
                # Distinguish {step: {layer_idx: payload}} from flat {layer_idx: {"kv": ..., "final_states": ...}}.
                if any(isinstance(sub_k, int) for sub in past_kv.values() for sub_k in sub):
                    merged = {}
                    for step_idx in sorted(past_kv):
                        merged.update(past_kv[step_idx])
                    return {0: merged}
            return dict(past_kv)
        return past_kv

    @staticmethod
    def _normalize_terminal_cache(terminal_kv_cache: Any) -> dict[int, dict[str, Any]]:
        compressed = ModularLM.compress_terminal_loop_cache(terminal_kv_cache)
        if isinstance(compressed, list):
            raw = compressed[0] if compressed else {}
        elif isinstance(compressed, dict):
            if 0 in compressed and isinstance(compressed[0], dict) and any(isinstance(k, int) for k in compressed[0]):
                raw = compressed[0]
            elif compressed and isinstance(next(iter(compressed)), tuple):
                raw = {layer_idx: val for (_, layer_idx), val in compressed.items()}
            else:
                raw = compressed
        else:
            raw = {}
        out: dict[int, dict[str, Any]] = {}
        for layer_idx, val in raw.items():
            if not isinstance(layer_idx, int) or val is None:
                continue
            if isinstance(val, dict) and ("kv" in val or "final_states" in val or "full_kv" in val):
                entry = dict(val)
                if "full_kv" in entry and "kv" not in entry:
                    entry["kv"] = {"full_kv": entry.pop("full_kv")}
                out[layer_idx] = entry
            else:
                out[layer_idx] = {"kv": val}
        return out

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
        decode_cache_by_layer: dict[int, dict[str, Any]] = {}
        if terminal_kv_cache is not None:
            single_pass = True
            decode_cache_by_layer = self._normalize_terminal_cache(terminal_kv_cache)
        x = embedded
        hc = self.config.residual in HC_MODES
        if hc:
            eff_streams = (
                max(self.config.hc_streams, int(self.config.loom_streams))
                if (self.config.residual == "loom_hc" and self.config.loom_streams > 0)
                else self.config.hc_streams
            )
            x = x.unsqueeze(-2).expand(*x.shape[:-1], eff_streams, x.shape[-1])
        sources = [embedded]
        aux = embedded.new_zeros((), dtype=torch.float32)
        shared_kv = v0 = None
        producer_kv: dict[int, Any] = {}
        index_cache = mirror_h = None
        layer_bridges: dict[int, Tensor] = dict(initial_bridges or {})
        loop_kv: dict[int, Any] = {}
        midpoint = None
        prediction = embedded + self.sps_token if self.sps_token is not None else None
        if prediction is not None and hc:
            prediction = prediction.unsqueeze(-2).expand_as(x)
        prediction_sources = [embedded + self.sps_token if self.sps_token is not None else embedded]
        cumulative = None
        pred_cumulative = None
        step_start = x
        pred_step_start = prediction
        states: list[Tensor] = []
        rms: list[float] = []
        telemetry: dict[str, Any] = {}
        exits: list[Tensor] = []
        halts: list[Tensor] = []
        previous_step = -1
        active = torch.ones_like(ids, dtype=embedded.dtype).unsqueeze(-1)
        prelude_out = embedded
        prediction_prelude = prediction
        truncated_steps: set[int] = set()
        molt_memories: list[Tensor] = []
        mola_used = False
        loopres_history: list[tuple[int, Tensor]] = []
        loopres_used = False
        alf_prev_sublayers: list[Tensor] = []
        alf_cur_sublayers: list[Tensor] = []
        step_sublayer_base = 0
        per_step_caches: dict[int, dict[int, dict[str, Any]]] = {}
        branch_states: list[Tensor] | None = None
        branch_sources: list[list[Tensor]] | None = None
        branch_query: Tensor | None = None
        plan = [(i, 0) for i in range(len(self.blocks))] if single_pass else self.loop.execution_plan()
        if layer_indices is not None:
            plan = [(i, 0) for i in layer_indices]
        total_steps = max(step for _, step in plan) + 1
        final_step = total_steps - 1
        is_prc_style = self.config.loop_mode in PRC_LOOP_MODES
        is_molt = self.config.loop_mode in ("molt_r", "molt_kv", "u_molt")
        if is_prc_style:
            core_start = self.config.loop_prelude_layers
            core_end = self.config.n_layers - self.config.loop_coda_layers
        elif self.config.loop_mode == "yoco_u":
            core_start = 0
            core_end = self.config.n_layers // 2
        else:
            core_start = 0
            core_end = self.config.n_layers
        truncate = self.config.loop_truncate_bptt
        step_order: dict[int, list[int]] = {}
        for l_idx, s_idx in plan:
            step_order.setdefault(s_idx, []).append(l_idx)
        resolved_mixers = self.config.resolved_layer_mixers()
        first_dsa = resolved_mixers.index("dsa") if "dsa" in resolved_mixers else -1

        def _snapshot(value: Any) -> Any:
            if isinstance(value, Tensor):
                return value.clone()
            if isinstance(value, dict):
                return {k: _snapshot(v) for k, v in value.items()}
            if isinstance(value, tuple):
                return tuple(_snapshot(v) for v in value)
            return value

        initial_active_mask = active_mask

        def _exec_block(
            blk: ModularBlock,
            inp: Tensor,
            *,
            blk_cache: Any,
            blk_v0: Tensor | None,
            blk_v_aug: Tensor | None,
            blk_step: int,
            blk_bridge: Tensor | None,
            blk_dsa: Tensor | None,
            blk_mirror: Tensor | None,
            blk_sources: list[Tensor],
            blk_extra_sources: list[Tensor] | None,
            blk_active: Tensor | None,
            blk_init_state: Any,
            blk_alf_agg: ALFAggregator | None,
            blk_alf_prev: list[Tensor],
            blk_alf_base: int,
        ) -> tuple[Tensor, Tensor, dict[str, Any]]:
            if (
                getattr(self, "_activation_checkpointing", False)
                and self.training
                and not _is_fake(inp)
                and not hc
                and not blk.attnres
                and blk_alf_agg is None
            ):

                def _run_block(
                    cur_inp: Tensor,
                    _cache: Any = blk_cache,
                    _v0: Tensor | None = blk_v0,
                    _v_aug: Tensor | None = blk_v_aug,
                    _embedded: Tensor = embedded,
                    _bridge: Tensor | None = blk_bridge,
                    _dsa: Tensor | None = blk_dsa,
                    _mirror: Tensor | None = blk_mirror,
                    _sources: list[Tensor] = blk_sources,
                    _extra_sources: list[Tensor] | None = blk_extra_sources,
                    _active: Tensor | None = blk_active,
                    _block: ModularBlock = blk,
                    _step: int = blk_step,
                    _init_state: Any = blk_init_state,
                    _alf_prev: list[Tensor] = blk_alf_prev,
                ) -> tuple[Tensor, Tensor, dict[str, Any]]:
                    return cast(
                        tuple[Tensor, Tensor, dict[str, Any]],
                        _block(
                            cur_inp,
                            token_ids=ids,
                            shared_kv=_cache,
                            v0=_v0,
                            v_aug=_v_aug,
                            exec_mode=exec_mode,
                            step=_step,
                            embedded=_embedded,
                            bridge=_bridge,
                            shared_indexer_logits=_dsa,
                            mirror_h=_mirror,
                            sources=_sources,
                            extra_sources=_extra_sources,
                            residual_scale=self.loop.residual_scale,
                            active_mask=_active,
                            loop_repeats=self.loop.repeats,
                            initial_state=_init_state,
                            alf_agg=blk_alf_agg,
                            alf_prev_sublayers=_alf_prev,
                            alf_sublayer_base=blk_alf_base,
                        ),
                    )

                if inp.device.type == "xla":
                    try:
                        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint
                    except ImportError:
                        xla_checkpoint = None
                    if xla_checkpoint is None:
                        return _run_block(inp)
                    tensor_inputs = (
                        inp,
                        blk_cache,
                        blk_v0,
                        blk_v_aug,
                        embedded,
                        blk_bridge,
                        blk_dsa,
                        blk_mirror,
                        blk_sources,
                        blk_extra_sources,
                        blk_active,
                        blk_init_state,
                        blk_alf_prev,
                    )
                    return self._checkpoint_block_xla(xla_checkpoint, _run_block, tensor_inputs)
                return cast(
                    tuple[Tensor, Tensor, dict[str, Any]],
                    torch.utils.checkpoint.checkpoint(_run_block, inp, use_reentrant=False),
                )
            return cast(
                tuple[Tensor, Tensor, dict[str, Any]],
                blk(
                    inp,
                    token_ids=ids,
                    shared_kv=blk_cache,
                    v0=blk_v0,
                    v_aug=blk_v_aug,
                    exec_mode=exec_mode,
                    step=blk_step,
                    embedded=embedded,
                    bridge=blk_bridge,
                    shared_indexer_logits=blk_dsa,
                    mirror_h=blk_mirror,
                    sources=blk_sources,
                    extra_sources=blk_extra_sources,
                    residual_scale=self.loop.residual_scale,
                    active_mask=blk_active,
                    loop_repeats=self.loop.repeats,
                    initial_state=blk_init_state,
                    alf_agg=blk_alf_agg,
                    alf_prev_sublayers=blk_alf_prev,
                    alf_sublayer_base=blk_alf_base,
                ),
            )

        for pos, (layer_idx, step) in enumerate(plan):
            block = self.blocks[layer_idx]
            if step != previous_step:
                if cumulative is not None and "recurrence" in cumulative:
                    recurrence = cumulative["recurrence"]
                    x = x + (recurrence - x.mean(-2)).unsqueeze(-2) if hc else recurrence
                if pred_cumulative is not None and "recurrence" in pred_cumulative and prediction is not None:
                    pred_rec = pred_cumulative["recurrence"]
                    prediction = prediction + (pred_rec - prediction.mean(-2)).unsqueeze(-2) if hc else pred_rec
                huginn_boundary = (
                    self.config.loop_mode == "huginn"
                    and self.training
                    and self.loop.repeats > self.config.huginn_backprop_loops
                    and step > 0
                    and step == self.loop.repeats - self.config.huginn_backprop_loops
                )
                if step not in truncated_steps and (
                    (0 < truncate < total_steps and step == total_steps - truncate) or huginn_boundary
                ):
                    truncated_steps.add(step)
                    x = x.detach()
                    sources = [source.detach() for source in sources]
                    if extra_sources is not None:
                        extra_sources = [source.detach() for source in extra_sources]
                    prediction_sources = [source.detach() for source in prediction_sources]
                    prediction = prediction.detach() if prediction is not None else None
                    aux = aux.detach()

                    def detach(value):
                        if isinstance(value, Tensor):
                            return value.detach()
                        if isinstance(value, dict):
                            return {k: detach(v) for k, v in value.items()}
                        if isinstance(value, (tuple, list)):
                            return type(value)(detach(v) for v in value)
                        return value

                    loop_kv, shared_kv, v0 = detach(loop_kv), detach(shared_kv), detach(v0)
                    producer_kv = detach(producer_kv)
                    index_cache, layer_bridges = detach(index_cache), detach(layer_bridges)
                    mirror_h, midpoint, cumulative = detach(mirror_h), detach(midpoint), detach(cumulative)
                    pred_cumulative = detach(pred_cumulative)
                    molt_memories = detach(molt_memories)
                    loopres_history = [(s_i, detach(h_i)) for s_i, h_i in loopres_history]
                    alf_prev_sublayers = detach(alf_prev_sublayers)
                    alf_cur_sublayers = detach(alf_cur_sublayers)
                    active = active.detach()
                step_sublayer_base = 0
                step_start = x
                pred_step_start = prediction
                flat = x.mean(-2) if hc else x
                if self.loopres_agg is not None and not single_pass and step > 0 and loopres_history:
                    agg_h = self.loopres_agg(flat, loopres_history)
                    delta_lr = agg_h - flat
                    x = x + (delta_lr.unsqueeze(-2) if hc else delta_lr)
                    flat = agg_h
                    loopres_used = True
                    if block.attnres:
                        sources = self._shift_depth_sources(sources, delta_lr)
                if self.mola_agg is not None and not single_pass and step > 0 and molt_memories:
                    if self.config.loop_mode == "molt_r":
                        mem_delta = self.mola_agg(flat, molt_memories, causal_shift=self.config.loop_block_coarsen)
                        x = x + (mem_delta.unsqueeze(-2) if hc else mem_delta)
                        flat = x.mean(-2) if hc else x
                        mola_used = True
                        if block.attnres:
                            sources = self._shift_depth_sources(sources, mem_delta)
                    elif self.config.loop_mode == "molt_kv":
                        kv_shift = self.config.loop_block_coarsen if self.config.loop_block_coarsen > 0 else 1
                        restart_src = embedded if self.config.loop_core_input == "embedding" else prelude_out
                        mem_delta = self.mola_agg(restart_src, molt_memories, causal_shift=kv_shift)
                        new_flat = restart_src + mem_delta
                        delta_kv = new_flat - flat
                        x = new_flat.unsqueeze(-2).expand_as(x) if hc else new_flat
                        flat = new_flat
                        mola_used = True
                        if block.attnres:
                            sources = self._shift_depth_sources(sources, delta_kv)
                loop_input = (
                    self.loop.reembed(flat, self.token_embedding.weight)
                    if self.config.loop_mode == "discoloop" and step > 0
                    else flat
                )
                if (
                    self.config.loop_mode in ("prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt", "loopres", "alf")
                    and self.config.loop_core_input == "embedding"
                ):
                    injection = embedded
                elif self.config.loop_mode in PRC_LOOP_MODES:
                    injection = prelude_out
                else:
                    injection = embedded
                stepped = self.loop.step_input(loop_input, injection, step)
                delta = stepped - flat
                if self.config.loop_mode == "mor":
                    delta = delta * active
                if self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                    delta = delta * (step < cumulative["steps"])
                x = x + delta.unsqueeze(-2) if hc else x + delta
                if block.attnres:
                    sources = self._shift_depth_sources(sources, delta)
                if prediction is not None:
                    pred_flat = prediction.mean(-2) if hc else prediction
                    if self.config.loop_mode == "molt_kv" and step > 0 and molt_memories and self.mola_agg is not None:
                        kv_shift = self.config.loop_block_coarsen if self.config.loop_block_coarsen > 0 else 1
                        if self.config.loop_core_input == "embedding":
                            pred_restart = embedded
                        else:
                            assert prediction_prelude is not None
                            pred_restart = prediction_prelude.mean(-2) if hc else prediction_prelude
                        pred_mem = self.mola_agg(pred_restart, molt_memories, causal_shift=kv_shift)
                        new_pred_flat = pred_restart + pred_mem
                        pred_kv_delta = new_pred_flat - pred_flat
                        prediction = new_pred_flat.unsqueeze(-2).expand_as(prediction) if hc else new_pred_flat
                        pred_flat = new_pred_flat
                        if block.attnres:
                            prediction_sources = self._shift_depth_sources(prediction_sources, pred_kv_delta)
                    pred_input = (
                        self.loop.reembed(pred_flat, self.token_embedding.weight)
                        if self.config.loop_mode == "discoloop" and step > 0
                        else pred_flat
                    )
                    if (
                        self.config.loop_mode
                        in ("prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt", "loopres", "alf")
                        and self.config.loop_core_input == "embedding"
                    ):
                        pred_injection = embedded
                    elif self.config.loop_mode in PRC_LOOP_MODES:
                        assert prediction_prelude is not None
                        pred_injection = prediction_prelude.mean(-2) if hc else prediction_prelude
                    else:
                        pred_injection = embedded
                    pred_delta = self.loop.step_input(pred_input, pred_injection, step) - pred_flat
                    if self.config.loop_mode == "mor":
                        pred_delta = pred_delta * active
                    if self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                        pred_delta = pred_delta * (step < cumulative["steps"])
                    prediction = prediction + (pred_delta.unsqueeze(-2) if hc else pred_delta)
                    if block.attnres:
                        prediction_sources = self._shift_depth_sources(prediction_sources, pred_delta)
                if self.config.loop_mode != "none" and self.config.loop_mode != "aabbcc":
                    if (not self.config.loop_share_global_kv) and not (
                        block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= max(1, self.config.n_layers // 2)
                    ):
                        shared_kv = None
                    if not (self.config.loop_mode == "plt" or self.config.loop_share_global_kv):
                        loop_kv.clear()
                        layers_in_step = step_order.get(step, ())
                        first_pos_in_step = {layer: idx for idx, layer in enumerate(layers_in_step)}
                        for l_cur in layers_in_step:
                            p_idx = _kv_share_producer_idx(self.config, l_cur)
                            if (
                                p_idx is not None
                                and p_idx in first_pos_in_step
                                and first_pos_in_step[p_idx] < first_pos_in_step[l_cur]
                            ):
                                producer_kv.pop(p_idx, None)
                        if first_dsa >= 0 and first_dsa in first_pos_in_step and first_pos_in_step[first_dsa] == 0:
                            index_cache = None
                        elif first_dsa >= 0 and self.config.loop_mode == "circle":
                            index_cache = None
                previous_step = step
            if (
                self.mola_agg is not None
                and not single_pass
                and step == final_step
                and layer_idx == core_end
                and molt_memories
                and (self.config.loop_mode == "u_molt" or not mola_used)
            ):
                flat_pre_coda = x.mean(-2) if hc else x
                u_shift = (
                    (self.config.loop_block_coarsen if self.config.loop_block_coarsen > 0 else 1)
                    if self.config.loop_mode == "molt_kv"
                    else self.config.loop_block_coarsen
                )
                u_mem = self.mola_agg(flat_pre_coda, molt_memories, causal_shift=u_shift)
                x = x + (u_mem.unsqueeze(-2) if hc else u_mem)
                mola_used = True
                if block.attnres:
                    sources = self._shift_depth_sources(sources, u_mem)
            if is_prc_style or self.config.loop_mode == "yoco_u":
                in_final_core = (step == final_step) and (core_start <= layer_idx < core_end)
                is_final_core_start = (step == final_step) and (layer_idx == core_start)
                is_final_core_end = (step == final_step) and (layer_idx == core_end - 1)
            else:
                final_layers = step_order.get(final_step, [])
                in_final_core = (step == final_step) and bool(final_layers) and self.config.loop_mode != "aabbcc"
                is_final_core_start = in_final_core and layer_idx == final_layers[0]
                is_final_core_end = in_final_core and layer_idx == final_layers[-1]
            if self.final_loop_mixture is not None and not single_pass and is_final_core_start:
                branch_query = x.mean(-2) if hc else x
                branch_states = self.final_loop_mixture.make_branches(x)
                if block.attnres:
                    branch_sources = [
                        list(sources)
                        if b == 0
                        else self._shift_depth_sources(
                            sources,
                            (branch_states[b] - x).mean(-2) if hc else (branch_states[b] - x),
                        )
                        for b in range(self.final_loop_mixture.branches)
                    ]
                x = branch_states[0]
            cross = block.mixer_type in ("yoco", "yoco_pp") and layer_idx >= self.config.n_layers // 2
            active_mask = initial_active_mask
            if self.config.loop_mode == "mor":
                active_mask = active.squeeze(-1)
            elif self.config.loop_mode == "huginn" and cumulative is not None and "steps" in cumulative:
                active_mask = (step < cumulative["steps"]).squeeze(-1).expand_as(ids)
            before_block = x
            before_prediction = prediction
            if isinstance(self.memory, PLEStemMemory):
                addition = self.memory(ids, x.mean(-2) if hc else x, layer_idx=layer_idx)
                if active_mask is not None:
                    addition = addition * active_mask.unsqueeze(-1)
                x = x + (addition.unsqueeze(-2) if hc else addition)
                if block.attnres:
                    sources = self._shift_depth_sources(sources, addition)
                if prediction is not None:
                    pred_addition = self.memory(ids, prediction.mean(-2) if hc else prediction, layer_idx=layer_idx)
                    if active_mask is not None:
                        pred_addition = pred_addition * active_mask.unsqueeze(-1)
                    prediction = prediction + (pred_addition.unsqueeze(-2) if hc else pred_addition)
                    if block.attnres:
                        prediction_sources = self._shift_depth_sources(prediction_sources, pred_addition)
            uses_mirror = getattr(block.mixer, "uses_kv_mirror", block.mixer_type == "kv_mirror")
            cache = shared_kv if cross or block.mixer_type == "hysparse2" else None
            if (
                (self.config.loop_mode == "plt" or self.config.loop_share_global_kv)
                and step > 0
                and block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp")
            ):
                cache = loop_kv.get(layer_idx, cache)
            if uses_mirror and mirror_h is not None:
                cache = {"kv_mirror_h": mirror_h}
            producer_idx = _kv_share_producer_idx(self.config, layer_idx)
            if cache is None and getattr(block.mixer, "is_shared_kv_consumer", False) and producer_idx is not None:
                cache = producer_kv.get(producer_idx)
            init_state = None
            if decode_cache_by_layer:
                t_entry = decode_cache_by_layer.get(layer_idx, {})
                if "kv" in t_entry:
                    cache = t_entry["kv"]
                init_state = t_entry.get("final_states")
            bridge = layer_bridges.get(self.config.n_layers - 1 - layer_idx)
            dsa_logits = (
                index_cache
                if (
                    block.mixer_type == "dsa"
                    and (
                        getattr(block.mixer, "is_shared_indexer_consumer", False)
                        or (self.config.dsa_share_indexer and index_cache is not None)
                    )
                )
                else None
            )
            if branch_states is not None and in_final_core:
                snap_cache = _snapshot(cache)
                snap_v0 = _snapshot(v0)
                snap_mirror = _snapshot(mirror_h)
                snap_dsa = _snapshot(dsa_logits)
            x, loss, extra = _exec_block(
                block,
                x,
                blk_cache=cache,
                blk_v0=v0,
                blk_v_aug=v_aug,
                blk_step=step,
                blk_bridge=bridge,
                blk_dsa=dsa_logits,
                blk_mirror=mirror_h,
                blk_sources=sources,
                blk_extra_sources=extra_sources,
                blk_active=active_mask,
                blk_init_state=init_state,
                blk_alf_agg=(self.alf_agg if not single_pass else None),
                blk_alf_prev=alf_prev_sublayers,
                blk_alf_base=step_sublayer_base,
            )
            if branch_states is not None and in_final_core:
                assert self.final_loop_mixture is not None
                branch_states[0] = x
                for b_idx in range(1, self.final_loop_mixture.branches):
                    b_sources = branch_sources[b_idx] if (block.attnres and branch_sources is not None) else sources
                    b_x, b_loss, _ = _exec_block(
                        block,
                        branch_states[b_idx],
                        blk_cache=_snapshot(snap_cache),
                        blk_v0=_snapshot(snap_v0),
                        blk_v_aug=v_aug,
                        blk_step=step,
                        blk_bridge=bridge,
                        blk_dsa=_snapshot(snap_dsa),
                        blk_mirror=_snapshot(snap_mirror),
                        blk_sources=b_sources,
                        blk_extra_sources=extra_sources,
                        blk_active=active_mask,
                        blk_init_state=init_state,
                        blk_alf_agg=(self.alf_agg if not single_pass else None),
                        blk_alf_prev=alf_prev_sublayers,
                        blk_alf_base=step_sublayer_base,
                    )
                    branch_states[b_idx] = b_x
                    loss = loss + b_loss
                if is_final_core_end:
                    x = self.final_loop_mixture(branch_query, branch_states)
                    if block.attnres and branch_sources is not None:
                        bw = self.final_loop_mixture.weights(branch_query).to(branch_sources[0][0].dtype)
                        sources = [
                            sum(
                                bw[..., b_idx : b_idx + 1] * branch_sources[b_idx][k]
                                for b_idx in range(self.final_loop_mixture.branches)
                            )
                            for k in range(len(branch_sources[0]))
                        ]
                    branch_states = None
                    branch_sources = None
            if self.alf_agg is not None and not single_pass and "sublayer_outputs" in extra:
                alf_cur_sublayers.extend(extra["sublayer_outputs"])
            step_sublayer_base += 2
            if step == 0 and layer_idx == self.config.loop_prelude_layers - 1:
                prelude_out = x.mean(-2) if hc else x
            if layer_idx < self.config.n_layers // 2:
                layer_bridges[layer_idx] = x
            if layer_idx == self.config.n_layers // 2:
                midpoint = x.mean(-2) if hc else x
            if self.config.dsa_share_indexer and "shared_indexer_logits" in extra:
                index_cache = extra["shared_indexer_logits"]
            if uses_mirror:
                mirror_h = extra.get(
                    "kv_mirror_h", extra.get("mirror_h", before_block.mean(-2) if hc else before_block)
                )
            if "full_kv" in extra:
                shared_kv = {"full_kv": extra["full_kv"]}
            if block.mixer_type not in ("swa", "chunk_attn", "yoco", "yoco_pp"):
                loop_kv[layer_idx] = {"full_kv": extra["full_kv"]} if "full_kv" in extra else extra.get("kv")
            if self.config.loop_terminal_kv_share or terminal_kv_cache is not None:
                c_entry: dict[str, Any] = {}
                if "full_kv" in extra:
                    c_entry["kv"] = {"full_kv": extra["full_kv"]}
                    if "swa_kv" in extra:
                        c_entry["kv"]["swa_kv"] = extra["swa_kv"]
                elif extra.get("kv") is not None:
                    c_entry["kv"] = extra["kv"]
                if extra.get("final_states") is not None:
                    c_entry["final_states"] = extra["final_states"]
                if c_entry:
                    per_step_caches.setdefault(step, {})[layer_idx] = c_entry
            if prediction is not None:
                # Prediction branches only consume owned snapshots; their cache is discarded.
                pred_kv = loop_kv.get(layer_idx)
                pred_cache = _snapshot(cache if (uses_mirror and mirror_h is not None) or pred_kv is None else pred_kv)
                prediction, pred_loss, _ = block(
                    prediction,
                    token_ids=ids,
                    shared_kv=pred_cache,
                    v0=v0,
                    v_aug=v_aug,
                    exec_mode=exec_mode,
                    sources=prediction_sources,
                    extra_sources=extra_sources,
                    step=step,
                    embedded=embedded,
                    bridge=bridge,
                    shared_indexer_logits=_snapshot(dsa_logits),
                    mirror_h=_snapshot(mirror_h),
                    residual_scale=self.loop.residual_scale,
                    active_mask=active_mask,
                    loop_repeats=self.loop.repeats,
                )
                if active_mask is not None:
                    pred_mask = active_mask.unsqueeze(-1).unsqueeze(-1) if hc else active_mask.unsqueeze(-1)
                    pred_mask = pred_mask.to(prediction.dtype)
                    prediction = pred_mask * prediction + (1 - pred_mask) * before_prediction
                if step == 0 and layer_idx == self.config.loop_prelude_layers - 1:
                    prediction_prelude = prediction
                loss = loss + pred_loss
            if self.config.loop_mode == "mor":
                mask = active.unsqueeze(-1) if hc else active
                x = mask * x + (1 - mask) * before_block
            aux = aux + loss
            if block.mixer_type in ("yoco", "yoco_pp") and not cross and "kv" in extra:
                shared_kv = extra["kv"]
            if "kv" in extra:
                producer_kv[layer_idx] = extra["kv"]
            if v0 is None and self.config.residual == "value_residual":
                v0 = extra.get("v")
            if isinstance(extra.get("final_state"), Tensor):
                states.append(extra["final_state"])
            if is_molt and not single_pass and layer_idx == core_end - 1:
                molt_memories.append(x.mean(-2) if hc else x)
            flat = x.mean(-2) if hc else x
            if collect:
                if not _is_fake(flat):
                    rms_val = flat.detach().float().square().mean().sqrt()
                    if flat.device.type == "xla" and not getattr(self, "_collect_telemetry", False):
                        rms.append(rms_val)
                    else:
                        rms.append(float(rms_val))
                telemetry[f"layer_{layer_idx}/step_{step}"] = {
                    **extra.get("telemetry", {}),
                    **getattr(block.ffn, "last_telemetry", {}),
                }
            end_step = pos == len(plan) - 1 or plan[pos + 1][1] != step
            pre_complete_flat = flat
            if end_step and not single_pass:
                before = step_start.mean(-2) if hc else step_start
                completed, loop_aux, cumulative = self.loop.complete_step(before, flat, step, cumulative)
                x = x + (completed - flat).unsqueeze(-2) if hc else completed
                flat = completed
                aux = aux + loop_aux
                if self.loopres_agg is not None:
                    loopres_history.append((step, flat))
                    if len(loopres_history) > self.loopres_agg.window:
                        loopres_history = loopres_history[-self.loopres_agg.window :]
                if self.alf_agg is not None:
                    alf_prev_sublayers = alf_cur_sublayers
                    alf_cur_sublayers = []
                if prediction is not None:
                    assert pred_step_start is not None
                    pred_before = pred_step_start.mean(-2) if hc else pred_step_start
                    pred_flat = prediction.mean(-2) if hc else prediction
                    if cumulative is not None and "steps" in cumulative:
                        pred_cumulative = (
                            {"steps": cumulative["steps"]}
                            if pred_cumulative is None
                            else {**pred_cumulative, "steps": cumulative["steps"]}
                        )
                    pred_completed, pred_loop_aux, pred_cumulative = self.loop.complete_step(
                        pred_before, pred_flat, step, pred_cumulative
                    )
                    prediction = prediction + (pred_completed - pred_flat).unsqueeze(-2) if hc else pred_completed
                    aux = aux + pred_loop_aux
            if (
                end_step
                and not single_pass
                and self.config.loop_mode in ("ouro", "mor", "ut_act", "circle", "benice", "huginn")
            ):
                exit_flat = (prediction.mean(-2) if hc else prediction) if prediction is not None else flat
                if self.config.loop_mode == "mor":
                    p = torch.sigmoid(self.loop.halting_logits(exit_flat)).unsqueeze(-1)
                    aux = aux + self.config.act_ponder_weight * (active * (1 - p)).mean()
                    active = self.loop.recursion_mask(exit_flat, active.squeeze(-1)).unsqueeze(-1)
                exits.append(exit_flat)
                if self.config.loop_mode in ("ouro", "mor"):
                    halts.append(self.loop.halting_logits(exit_flat))
                elif self.config.loop_mode in ("ut_act", "benice"):
                    halts.append(self.loop.halting_logits(pre_complete_flat))
                elif self.config.loop_mode == "circle":
                    assert self.loop.delta_halter is not None
                    halts.append(self.loop.delta_halter(step_start.mean(-2) if hc else step_start, pre_complete_flat))
                elif self.config.loop_mode == "huginn":
                    steps_t = (
                        cumulative["steps"]
                        if cumulative is not None and "steps" in cumulative
                        else exit_flat.new_full((exit_flat.shape[0], 1, 1), self.loop.repeats)
                    )
                    halted = (step + 1 >= steps_t.squeeze(-1)).expand(exit_flat.shape[0], exit_flat.shape[1])
                    halts.append(
                        torch.where(
                            halted,
                            exit_flat.new_full((), 10.0, dtype=torch.float32),
                            exit_flat.new_full((), -10.0, dtype=torch.float32),
                        )
                    )
        if (
            self.config.loop_mode == "huginn"
            and self.training
            and self.config.huginn_backprop_loops == 0
            and not single_pass
        ):
            x = x.detach()
            if prediction is not None:
                prediction = prediction.detach()
            if midpoint is not None:
                midpoint = midpoint.detach()
            aux = aux.detach()
            states = [s.detach() for s in states]
            exits = [e.detach() for e in exits]
            halts = [h.detach() for h in halts]
        if self.ihc_final_merge is not None:
            hidden = self.ihc_final_merge(x)
            if prediction is not None:
                hidden = self.ihc_final_merge(prediction)
        else:
            hidden = (x.sum(-2) if self.config.residual_combine == "sum" else x.mean(-2)) if hc else x
            if prediction is not None:
                hidden = (
                    (prediction.sum(-2) if self.config.residual_combine == "sum" else prediction.mean(-2))
                    if hc
                    else prediction
                )
        if self.loopres_agg is not None and not single_pass and not loopres_used and loopres_history:
            hidden = self.loopres_agg(hidden, loopres_history)
        if apply_backout and self.backout is not None and midpoint is not None:
            hidden = hidden - self.backout.to(hidden.dtype) * midpoint
        if self.config.loop_mode == "deq" and not exits:
            exits.append(hidden)
            res_norm = (hidden.float() - embedded.float()).square().mean(-1).sqrt()
            halts.append((1.0 - res_norm).clamp(-10.0, 10.0))
        out_dict: dict[str, Any] = {
            "hidden": hidden,
            "aux": aux,
            "states": states,
            "midpoint": midpoint,
            "rms": rms,
            "telemetry": telemetry,
            "exits": exits,
            "halts": halts,
        }
        if self.config.loop_terminal_kv_share or terminal_kv_cache is not None:
            compressed = self.compress_terminal_loop_cache(per_step_caches)
            out_dict["terminal_kv_cache"] = compressed.get(0, {}) if isinstance(compressed, dict) else {}
        return out_dict

    def _hnet_stack(
        self, embedded: Tensor, ids: Tensor, v_aug: Tensor | None, exec_mode: str | None, collect: bool
    ) -> dict[str, Any]:
        """Causal soft-boundary hierarchy inspired by arXiv:2507.07955.

        EMA summaries are sampled at positions 0, stride, ...; left-held decoding
        only reads summaries already available at that token. This fixed-grid
        reference is a differentiable approximation to learned hard segmentation.
        """
        prelude = self._stack(
            embedded, ids, v_aug, exec_mode, collect, single_pass=True, layer_indices=range(1), apply_backout=False
        )
        fast = prelude["hidden"]
        assert self.hnet_gate is not None
        probability = self.hnet_gate(fast).float().sigmoid()
        if getattr(self.config, "hnet_dynamic_boundary", False):
            b_hard = (probability > 0.5).to(probability.dtype)
            b_hard = torch.cat((torch.ones_like(b_hard[:, :1]), b_hard[:, 1:]), dim=1)
            b_ste = torch.cat((b_hard[:, :1], b_hard[:, 1:] + probability[:, 1:] - probability[:, 1:].detach()), dim=1)
            seg_sum = torch.zeros_like(fast[:, 0], dtype=torch.float32)
            seg_count = fast.new_zeros((fast.shape[0], 1), dtype=torch.float32)
            pooled = []
            for t in range(fast.shape[1]):
                seg_sum = seg_sum + fast[:, t].float()
                seg_count = seg_count + 1.0
                pooled.append((seg_sum / seg_count.clamp_min(1.0)).to(fast.dtype))
                keep = 1.0 - b_ste[:, t]
                seg_sum = keep * seg_sum
                seg_count = keep * seg_count
            seg_pool = torch.stack(pooled, dim=1)
            seg_id = b_hard.squeeze(-1).long().cumsum(dim=1) - 1
            chunk_embeds = torch.zeros_like(fast)
            chunk_embeds.scatter_add_(
                1, seg_id.unsqueeze(-1).expand_as(fast), (b_hard * seg_pool.float()).to(fast.dtype)
            )
            chunk_ids = torch.zeros_like(ids)
            chunk_ids.scatter_add_(1, seg_id, ids * b_hard.squeeze(-1).long())
            chunk_v_aug = None
            if v_aug is not None:
                if v_aug.ndim == 3:
                    chunk_v_aug = torch.zeros_like(v_aug)
                    chunk_v_aug.scatter_add_(
                        1, seg_id.unsqueeze(-1).expand_as(v_aug), (b_hard * v_aug.float()).to(v_aug.dtype)
                    )
                else:
                    chunk_v_aug = torch.zeros_like(v_aug)
                    idx_v = seg_id[:, None, :, None].expand_as(v_aug)
                    chunk_v_aug.scatter_add_(2, idx_v, (b_hard.unsqueeze(1) * v_aug.float()).to(v_aug.dtype))
            chunk_active = torch.arange(fast.shape[1], device=fast.device).unsqueeze(0) <= seg_id[:, -1:]
            middle = self._stack(
                chunk_embeds,
                chunk_ids,
                chunk_v_aug,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(1, len(self.blocks) - 1),
                initial_bridges={0: chunk_embeds},
                apply_backout=False,
                active_mask=chunk_active,
            )
            slow = middle["hidden"].gather(1, seg_id.unsqueeze(-1).expand_as(fast))
            conf = torch.where(b_hard > 0.5, probability, 1.0 - probability)
            dechunked = []
            z_prev = slow[:, 0].float()
            dechunked.append(z_prev.to(fast.dtype))
            for t in range(1, fast.shape[1]):
                alpha_t = probability[:, t]
                z_prev = alpha_t * slow[:, t].float() + (1.0 - alpha_t) * z_prev
                dechunked.append(z_prev.to(fast.dtype))
            z_slow = torch.stack(dechunked, dim=1)
            fused = fast + conf.to(fast.dtype) * (z_slow - fast)
            coda = self._stack(
                fused,
                ids,
                v_aug,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(len(self.blocks) - 1, len(self.blocks)),
                initial_bridges={0: fast},
                apply_backout=False,
            )
            midpoint = (
                middle["midpoint"].gather(1, seg_id.unsqueeze(-1).expand_as(fast))
                if middle["midpoint"] is not None
                else coda["midpoint"]
                if coda["midpoint"] is not None
                else prelude["midpoint"]
            )
        else:
            state = torch.zeros_like(fast[:, 0], dtype=torch.float32)
            pooled = []
            for t in range(fast.shape[1]):
                p = probability[:, t]
                state = (1 - p) * state + p * fast[:, t].float()
                pooled.append(state.to(fast.dtype))
            stride = self.config.hnet_chunk_stride
            summaries = torch.stack(pooled, 1)[:, ::stride]
            middle = self._stack(
                summaries,
                ids[:, ::stride],
                v_aug[:, ::stride] if v_aug is not None else None,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(1, len(self.blocks) - 1),
                initial_bridges={0: summaries},
                apply_backout=False,
            )
            positions = torch.arange(ids.shape[1], device=ids.device) // stride
            slow = middle["hidden"].index_select(1, positions)
            fused = fast + probability.to(fast.dtype) * (slow - fast)
            coda = self._stack(
                fused,
                ids,
                v_aug,
                exec_mode,
                collect,
                single_pass=True,
                layer_indices=range(len(self.blocks) - 1, len(self.blocks)),
                initial_bridges={0: fast},
                apply_backout=False,
            )
            midpoint = (
                middle["midpoint"].index_select(1, positions)
                if middle["midpoint"] is not None
                else coda["midpoint"]
                if coda["midpoint"] is not None
                else prelude["midpoint"]
            )
        if self.backout is not None and midpoint is not None:
            coda["hidden"] = coda["hidden"] - self.backout.to(coda["hidden"].dtype) * midpoint
        coda["aux"] = coda["aux"] + prelude["aux"] + middle["aux"]
        coda["states"] = prelude["states"] + middle["states"] + coda["states"]
        coda["rms"] = prelude["rms"] + middle["rms"] + coda["rms"]
        coda["telemetry"] = {**prelude["telemetry"], **middle["telemetry"], **coda["telemetry"]}
        return coda

    def _logits(self, hidden: Tensor, input_ids: Tensor | None = None) -> Tensor:
        if self.canon_readout is not None:
            hidden = self.canon_readout(hidden)
        normalized = self.final_norm(hidden)
        logits = self.lm_head(normalized)
        if self.copy_head is not None:
            logits = self.copy_head(normalized, input_ids, logits)
        cap = self.config.logit_softcap
        return apply_softcap(logits, cap, self.config.softcap_mode)

    def _packed_forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None,
        cu_seqlens: Tensor,
        exec_mode: str | None,
        collect_telemetry: bool,
    ) -> dict[str, Any]:
        """Block-diagonal causal execution with all temporal state reset per block.

        Executing blocks separately also isolates convolutions, recurrent mixers,
        copy heads and memory augmentations, which an attention mask alone cannot
        isolate. A 1-D boundary vector applies to every row of a batched input.
        """
        flat = input_ids.ndim == 1
        ids = input_ids.unsqueeze(0) if flat else input_ids
        labels = targets.unsqueeze(0) if flat and targets is not None else targets
        if ids.ndim != 2 or (labels is not None and labels.shape != ids.shape):
            raise ValueError("Packed inputs and targets must have matching token shapes")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1-D integer boundary tensor")
        boundaries = cu_seqlens.detach().cpu().tolist()
        if (
            len(boundaries) < 2
            or boundaries[0] != 0
            or boundaries[-1] != ids.shape[1]
            or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
        ):
            raise ValueError("cu_seqlens must strictly partition the entire token sequence")
        if (
            not _is_fake(ids)
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
            and any(hasattr(m, "set_requires_gradient_sync") or hasattr(m, "_fsdp_state") for m in self.modules())
        ):
            n_segs = ids.new_tensor([len(boundaries) - 1], dtype=torch.int64)
            min_segs = n_segs.clone()
            max_segs = n_segs.clone()
            torch.distributed.all_reduce(min_segs, op=torch.distributed.ReduceOp.MIN)
            torch.distributed.all_reduce(max_segs, op=torch.distributed.ReduceOp.MAX)
            if int(min_segs.item()) != int(max_segs.item()):
                raise RuntimeError(
                    "Multi-rank FSDP2 _packed_forward requires equal cu_seqlens segment counts across ranks; "
                    "align segments or handle varlen packing in caller/train.py."
                )
        outputs, weights = [], []
        for start, end in zip(boundaries, boundaries[1:]):
            target = labels[:, start:end] if labels is not None else None
            outputs.append(
                self.forward(ids[:, start:end], target, exec_mode=exec_mode, collect_telemetry=collect_telemetry)
            )
            weights.append(
                target.ne(-100).sum() if target is not None else ids.new_tensor((end - start) * ids.shape[0])
            )
        total = torch.stack(weights).sum().clamp_min(1)

        def average(key):
            return sum(output[key] * weight / total for output, weight in zip(outputs, weights))

        logits = torch.cat([output["logits"] for output in outputs], dim=1)
        result = {
            "logits": logits.squeeze(0) if flat else logits,
            "loss": average("loss") if labels is not None else None,
            "ce_loss": average("ce_loss") if labels is not None else None,
            "aux_loss": average("aux_loss"),
            "telemetry": {
                f"segment_{i}/{key}": value
                for i, output in enumerate(outputs)
                for key, value in output["telemetry"].items()
            },
            "hidden_rms": [value for output in outputs for value in output["hidden_rms"]],
            "final_states": [value for output in outputs for value in output["final_states"]],
        }
        if collect_telemetry:
            # Report the worst segment ratio without retaining hidden tensors.
            vals = [output["hidden_absmax_to_rms"] for output in outputs if "hidden_absmax_to_rms" in output]
            if vals:
                result["hidden_absmax_to_rms"] = (
                    torch.stack(
                        [v if isinstance(v, Tensor) else ids.new_tensor(v, dtype=torch.float32) for v in vals]
                    ).max()
                    if any(isinstance(v, Tensor) for v in vals)
                    else max(vals)
                )
        return result

    def _encode(
        self,
        input_ids: Tensor,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
        *,
        prev_hidden: Tensor | None = None,
        terminal_kv_cache: Any = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        embedded = self.token_embedding(input_ids)
        if self.smear_gate is not None:
            shifted = F.pad(embedded[:, :-1], (0, 0, 1, 0))
            embedded = embedded + self.smear_gate.sigmoid().to(embedded.dtype) * shifted
        if self.memory is not None and not isinstance(self.memory, PLEStemMemory):
            embedded = embedded + self.memory(input_ids, embedded)
        v_aug = self.value_memory(input_ids) if self.value_memory is not None else None
        extra_sources: list[Tensor] | None = None
        if self.ngram_memory is not None:
            ngram_val = self.ngram_memory(input_ids)
            if self.config.ngram_inject == "embed":
                embedded = embedded + ngram_val
            elif self.config.ngram_inject == "source":
                if self.config.residual in DEPTH_MODES:
                    extra_sources = [ngram_val]
                else:
                    embedded = embedded + ngram_val
            elif self.config.ngram_inject == "none":
                v_aug = ngram_val if v_aug is None else (v_aug + ngram_val)
        if self.canon_embed is not None:
            embedded = self.canon_embed(embedded)
        pass0_aux: Tensor | None = None
        if self.ar_hidden_bridge is not None and self.config.loop_mode != "shift1_fbt":
            if prev_hidden is not None:
                prev_h = (
                    prev_hidden[:, -1:]
                    if (input_ids.shape[1] == 1 and prev_hidden.shape[1] >= 1)
                    else shift_prefix_memory(prev_hidden, 1)
                )
                embedded = embedded + self.ar_hidden_bridge(prev_h.to(embedded.dtype))
            else:
                pass0 = self._stack(
                    embedded,
                    input_ids,
                    v_aug,
                    exec_mode,
                    False,
                    extra_sources=extra_sources,
                    terminal_kv_cache=terminal_kv_cache,
                )
                pass0_aux = pass0.get("aux")
                shifted_prev = shift_prefix_memory(pass0["hidden"], 1)
                embedded = embedded + self.ar_hidden_bridge(shifted_prev.to(embedded.dtype))
        if self.hnet_gate is not None:
            result = self._hnet_stack(embedded, input_ids, v_aug, exec_mode, collect_telemetry)
            hidden = result["hidden"]
        elif self.config.loop_mode == "deq":

            def fixed_map(state):
                nonlocal result
                result = self._stack(
                    embedded + state,
                    input_ids,
                    v_aug,
                    exec_mode,
                    collect_telemetry,
                    single_pass=True,
                    extra_sources=extra_sources,
                    terminal_kv_cache=terminal_kv_cache,
                )
                return result["hidden"].tanh()

            result = {}
            hidden = self.loop.solve_fixed_point(fixed_map, torch.zeros_like(embedded))
        elif self.config.loop_mode == "shift1_fbt":
            # Exact causal feedback: each prefix consumes the previous token's top state.
            feedback_inputs: list[Tensor] = []
            outputs: list[Tensor] = []
            top = torch.zeros_like(embedded[:, :1])
            for t in range(input_ids.shape[1]):
                assert self.loop.W_fb is not None
                fb_t = self.loop.W_fb(top)
                if self.ar_hidden_bridge is not None:
                    fb_t = fb_t + self.ar_hidden_bridge(top.to(embedded.dtype))
                feedback_inputs.append(embedded[:, t : t + 1] + fb_t)
                t_extra = [s[:, : t + 1] for s in extra_sources] if extra_sources is not None else None
                result = self._stack(
                    torch.cat(feedback_inputs, dim=1),
                    input_ids[:, : t + 1],
                    v_aug[:, : t + 1] if v_aug is not None else None,
                    exec_mode,
                    collect_telemetry,
                    extra_sources=t_extra,
                    terminal_kv_cache=terminal_kv_cache,
                )
                top = result["hidden"][:, -1:]
                outputs.append(top)
            hidden = torch.cat(outputs, dim=1)
        else:
            result = self._stack(
                embedded,
                input_ids,
                v_aug,
                exec_mode,
                collect_telemetry,
                extra_sources=extra_sources,
                terminal_kv_cache=terminal_kv_cache,
            )
            hidden = result["hidden"]
        if pass0_aux is not None and isinstance(result, dict) and "aux" in result:
            result["aux"] = result["aux"] + pass0_aux
        return hidden, result

    @torch.no_grad()
    def draft_mtp(self, input_ids: Tensor, num_drafts: int | None = None) -> tuple[Tensor, Tensor]:
        """Draft greedy speculative tokens and logits using parallel or sequential MTP."""
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("draft_mtp requires nonempty [batch, seq_len] input_ids")
        max_heads = int(self.config.use_mtp_heads)
        if max_heads < 1:
            raise ValueError("draft_mtp requires use_mtp_heads > 0")
        n_drafts = max_heads if num_drafts is None else int(num_drafts)
        if not 1 <= n_drafts <= max_heads:
            raise ValueError(f"num_drafts must lie in [1, {max_heads}]")
        was_training = self.training
        self.eval()
        try:
            hidden, result = self._encode(input_ids)
            last_hidden = result["exits"][-1] if self.config.loop_mode == "ouro" else hidden
            main_logits = self._logits(last_hidden, input_ids)
            h = last_hidden[:, -1:]
            next_tok = main_logits[:, -1].argmax(dim=-1)
            tokens: list[Tensor] = []
            logits_list: list[Tensor] = []
            if self.mtp_module is not None:
                for stage in self.mtp_module.stages[:n_drafts]:
                    tok_emb = self.token_embedding(next_tok.unsqueeze(1)).to(h.dtype)
                    h = stage(h, tok_emb)
                    logits_i = apply_softcap(
                        self.lm_head(self.final_norm(h[:, 0])),
                        self.config.logit_softcap,
                        self.config.softcap_mode,
                    )
                    next_tok = logits_i.argmax(dim=-1)
                    tokens.append(next_tok)
                    logits_list.append(logits_i)
            else:
                normed_h = self.final_norm(h[:, 0])
                for head in list(self.mtp_heads)[:n_drafts]:
                    logits_i = apply_softcap(
                        head(normed_h),
                        self.config.logit_softcap,
                        self.config.softcap_mode,
                    )
                    next_tok = logits_i.argmax(dim=-1)
                    tokens.append(next_tok)
                    logits_list.append(logits_i)
            return torch.stack(tokens, dim=1), torch.stack(logits_list, dim=1)
        finally:
            self.train(was_training)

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
        terminal_kv_cache: Any = None,
    ) -> dict[str, Any]:
        """Run a forward pass through the modular stack and return logits, losses, and telemetry."""
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor) or attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must be a tensor with the same shape as input_ids")
            mask_bool = attention_mask.bool()
            if not bool(mask_bool.all()):
                if cu_seqlens is not None:
                    raise ValueError("attention_mask with padding cannot be combined with cu_seqlens")
                if not bool(mask_bool.any(dim=1).all()):
                    raise ValueError("Each sequence in attention_mask must contain at least one valid token")
                return self._masked_forward(
                    input_ids,
                    mask_bool,
                    targets=targets,
                    exec_mode=exec_mode,
                    collect_telemetry=collect_telemetry,
                    prev_hidden=prev_hidden,
                    terminal_kv_cache=terminal_kv_cache,
                )
        if cu_seqlens is not None:
            return self._packed_forward(input_ids, targets, cu_seqlens, exec_mode, collect_telemetry)
        import contextlib

        sim_ctx: Any = contextlib.nullcontext()
        if (
            getattr(self.config, "precision_sim", "fp32") != "fp32"
            and not bool(getattr(self, "_disable_precision_sim", False))
            and not _is_fake(input_ids)
        ):
            already_hooked = any(
                getattr(m, "_precision_sim_active", False)
                or any(getattr(fn, "__name__", "") == "simulate" for fn in getattr(m, "_forward_hooks", {}).values())
                for m in self.modules()
                if isinstance(m, nn.Linear)
            )
            if not already_hooked:
                from ..optim.precision import precision_sim_context

                sim_ctx = precision_sim_context(
                    self,
                    self.config.precision_sim,
                    stochastic_rounding=bool(getattr(self.config, "stochastic_rounding", False)),
                )
        ce_loss = None
        token_ce_loss = None
        ce_kwargs = {"stable_cancellation": True} if getattr(self.config, "stable_ce_cancellation_fix", False) else {}
        with sim_ctx:
            hidden, result = self._encode(
                input_ids,
                exec_mode=exec_mode,
                collect_telemetry=collect_telemetry,
                prev_hidden=prev_hidden,
                terminal_kv_cache=terminal_kv_cache,
            )
            exit_logits = (
                [self._logits(h, input_ids) for h in result["exits"]] if self.config.loop_mode == "ouro" else []
            )
            weights = None
            if exit_logits:
                weights = (
                    self.loop.exit_distribution(result["halts"])
                    if self.config.ouro_exit_mode == "survival"
                    else self.loop.exit_weights(result["halts"])
                )
                logits = (torch.stack(exit_logits, dim=-1) * weights.unsqueeze(-2).to(exit_logits[0].dtype)).sum(-1)
            else:
                logits = self._logits(hidden, input_ids)
            aux = result["aux"]
            if targets is not None:
                if self.config.loop_mode == "ouro":
                    per_exit = [
                        compute_lm_loss(
                            exit_logit.float().reshape(-1, self.config.vocab_size),
                            targets.reshape(-1),
                            mode=self.config.lm_loss_mode,
                            alpha=self.config.lm_loss_alpha,
                            reduction="none",
                            **ce_kwargs,
                        ).reshape_as(targets)
                        for exit_logit in exit_logits
                    ]
                    losses = torch.stack(per_exit, dim=-1)
                    valid = targets.ne(-100)
                    token_ce_loss = (weights * losses).sum(-1)
                    ce_loss = token_ce_loss.sum() / valid.sum().clamp_min(1)
                    assert weights is not None
                    entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1)
                    aux = aux - self.config.ouro_entropy_weight * (entropy * valid).sum() / valid.sum().clamp_min(1)
                else:
                    losses = compute_lm_loss(
                        logits.float().reshape(-1, self.config.vocab_size),
                        targets.reshape(-1),
                        mode=self.config.lm_loss_mode,
                        alpha=self.config.lm_loss_alpha,
                        reduction="sum",
                        **ce_kwargs,
                    )
                    ce_loss = losses / targets.ne(-100).sum().clamp_min(1)
                if self.mtp_module is not None:
                    mtp_losses = self.mtp_module(hidden, targets, self.token_embedding, self.final_norm, self.lm_head)
                    if mtp_losses:
                        aux = aux + (self.config.mtp_loss_weight / len(mtp_losses)) * sum(mtp_losses)
                elif self.mtp_heads and getattr(self.config, "mtp_mode", "parallel_linear") == "top_soft":
                    k_order = int(getattr(self.config, "top_soft_order_k", 0))
                    k_order = k_order if k_order > 0 else len(self.mtp_heads)
                    seq_len = targets.shape[1]
                    normed_hidden = self.final_norm(hidden)
                    pad_targets = F.pad(targets, (0, k_order), value=-100)
                    top_losses: list[Tensor] = []
                    for head_idx, head in enumerate(self.mtp_heads):
                        soft_target = hidden.new_zeros((*targets.shape, self.config.vocab_size), dtype=torch.float32)
                        start_d = head_idx if head_idx < k_order else 0
                        for d in range(start_d, k_order):
                            tok_d = pad_targets[:, d : d + seq_len]
                            valid_d = tok_d.ne(-100)
                            safe_d = torch.where(valid_d, tok_d, 0)
                            weight_d = math.exp(-(d - start_d)) * valid_d.float()
                            soft_target.scatter_add_(-1, safe_d.unsqueeze(-1), weight_d.unsqueeze(-1))
                        mass = soft_target.sum(dim=-1, keepdim=True)
                        has_valid = (mass > 0).squeeze(-1)
                        target_dist = soft_target / mass.clamp_min(1e-12)
                        top_logits = apply_softcap(
                            head(normed_hidden),
                            self.config.logit_softcap,
                            self.config.softcap_mode,
                        ).float()
                        log_probs = F.log_softmax(top_logits, dim=-1)
                        token_loss = -(target_dist * log_probs).sum(dim=-1)
                        top_losses.append((token_loss * has_valid.float()).sum() / has_valid.sum().clamp_min(1))
                    if top_losses:
                        aux = aux + (self.config.mtp_loss_weight / len(top_losses)) * sum(top_losses)
                elif self.mtp_heads:
                    mtp_losses = []
                    for offset, head in enumerate(self.mtp_heads, 1):
                        if offset < hidden.shape[1]:
                            future = targets[:, offset:]
                            mtp_logits = apply_softcap(
                                head(self.final_norm(hidden[:, :-offset])),
                                self.config.logit_softcap,
                                self.config.softcap_mode,
                            ).float()
                            mtp_losses.append(
                                compute_lm_loss(
                                    mtp_logits.reshape(-1, self.config.vocab_size),
                                    future.reshape(-1),
                                    mode=self.config.lm_loss_mode,
                                    alpha=self.config.lm_loss_alpha,
                                    reduction="sum",
                                    **ce_kwargs,
                                )
                                / future.ne(-100).sum().clamp_min(1)
                            )
                    if mtp_losses:
                        aux = aux + (self.config.mtp_loss_weight / len(mtp_losses)) * sum(mtp_losses)
        if targets is not None:
            z_coef = float(getattr(self.config, "lm_z_loss_coef", 0.0))
            if z_coef > 0:
                aux = aux + z_coef * output_z_loss(logits, targets)
        output = {
            "logits": logits,
            "loss": ce_loss + aux if ce_loss is not None else None,
            "ce_loss": ce_loss,
            "token_ce_loss": token_ce_loss,
            "aux_loss": aux,
            "telemetry": result["telemetry"],
            "hidden_rms": result["rms"],
            "final_states": result["states"],
        }
        if result.get("exits"):
            output["loop_exits"] = result["exits"]
        if result.get("halts"):
            output["loop_halts"] = result["halts"]
        if collect_telemetry and not _is_fake(hidden) and result.get("halts"):
            halts_stack = torch.stack([h.detach().float() for h in result["halts"]], dim=-1)
            halt_probs = halts_stack.sigmoid()
            result["telemetry"]["loop_exit_count"] = float(len(result["exits"]))
            result["telemetry"]["loop_halt_prob_mean"] = float(halt_probs.mean())
            result["telemetry"]["loop_halt_prob_final"] = float(halt_probs[..., -1].mean())
            if weights is not None:
                steps_idx = torch.arange(1, weights.shape[-1] + 1, device=weights.device, dtype=torch.float32)
                result["telemetry"]["loop_expected_steps"] = float(
                    (weights.detach().float() * steps_idx).sum(-1).mean()
                )
            else:
                p_eff = torch.cat((halt_probs[..., :-1], torch.ones_like(halt_probs[..., -1:])), dim=-1)
                surv = torch.cat((torch.ones_like(p_eff[..., :1]), (1.0 - p_eff[..., :-1]).cumprod(dim=-1)), dim=-1)
                steps_idx = torch.arange(1, p_eff.shape[-1] + 1, device=p_eff.device, dtype=torch.float32)
                result["telemetry"]["loop_expected_steps"] = float(((surv * p_eff) * steps_idx).sum(-1).mean())
        if "terminal_kv_cache" in result:
            output["terminal_kv_cache"] = result["terminal_kv_cache"]
        if self.ar_hidden_bridge is not None:
            output["prev_hidden"] = hidden.detach()
        if collect_telemetry and not _is_fake(hidden):
            values = hidden.detach().float()
            ratio = values.abs().max() / values.square().mean().sqrt().clamp_min(1e-30)
            if hidden.device.type == "xla" and not getattr(self, "_collect_telemetry", False):
                output["hidden_absmax_to_rms"] = ratio
            else:
                output["hidden_absmax_to_rms"] = float(ratio)
        return output

    def parameter_groups_by_role(self) -> dict[str, list[nn.Parameter]]:
        """Partition all model parameters into optimizer role buckets."""
        groups: dict[str, list[nn.Parameter]] = {
            key: [] for key in ("matrix_muon", "embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd")
        }
        embedding_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Embedding)}
        for name, p in self.named_parameters():
            tag = getattr(p, "_tinyarch_role", None)
            if tag in groups:
                role = tag
            elif id(p) in embedding_ids or ("inkling." in name and name.endswith(".table")):
                role = "embedding"
            elif name.endswith("scale_logits"):
                role = "gate_1d"
            elif name.startswith(("lm_head.", "mtp_heads.")):
                role = "lm_head"
            elif any(
                k in name
                for k in (
                    "router",
                    "routes.",
                    "halting",
                    "aggregators.",
                    "aggregators_k.",
                    "aggregators_v.",
                    "loop_aggregators.",
                    "loop_aggregators_k.",
                    "loop_aggregators_v.",
                    "final_loop_mixture.gate.",
                    "output_gate",
                    "beta_proj",
                    "decay_proj",
                    "index_",
                    "branch_gate",
                    "slot_proj",
                    "alpha_proj",
                    "dt_proj",
                    "dt_bias",
                    "compress_",
                    "residual_maps",
                    "depth_queries",
                    "depth_keys",
                    "halter",
                    "p_copy",
                    ".gate.",
                    "forget_proj",
                    "feedback_proj",
                    "secondary_gate",
                    "clock_proj",
                    "noise_proj",
                    "angle_proj",
                    "rate_proj",
                    "fine_forget",
                    "wall_gate",
                    "gau_gate",
                    "hnet_gate",
                )
            ):
                role = "router"
            elif p.ndim != 2:
                role = "norm_1d" if "norm" in name or ".post" in name else "gate_1d"
            else:
                role = "matrix_muon"
            groups[role].append(p)
        ids = [id(p) for group in groups.values() for p in group]
        assert len(ids) == len(set(ids)) == len(list(self.parameters()))
        assert sum(p.numel() for group in groups.values() for p in group) == sum(p.numel() for p in self.parameters())
        return groups

    def count_params(self) -> dict[str, int]:
        """Count stored, per-token active, and untied active-depth equivalents.

        ``dense_equiv`` materializes each repeated block with its active expert
        footprint; embeddings and final projections remain shared. These are
        parameter counts, not a promise about reference-kernel compute cost.
        """
        total = sum(p.numel() for p in self.parameters())
        embeddings = {id(m.weight): m.weight for m in self.modules() if isinstance(m, nn.Embedding)}
        non_embedding = total - sum(p.numel() for p in embeddings.values())

        def expert_fraction(module: MoEFFN) -> float:
            if module.config.moe_balance in ("relu_routing", "zero_expert_top_p", "expert_choice"):
                observed = module.last_telemetry.get("moe_active_frac")
                if observed is not None and not _is_fake(observed):
                    return float(observed)
                if module.config.moe_balance == "expert_choice":
                    return module.top_k / module.num_experts
                if module.config.moe_balance == "zero_expert_top_p":
                    return float(module.config.moe_top_p)
                return 1.0
            return module.top_k / module.num_experts

        inactive = 0
        counted_experts: set[int] = set()
        for module in self.modules():
            if isinstance(module, MoEFFN):
                routed = sum(
                    p.numel() for expert in module.experts for p in expert.parameters() if id(p) not in counted_experts
                )
                counted_experts.update(id(p) for expert in module.experts for p in expert.parameters())
                inactive += round(routed * (1 - expert_fraction(module)))
        active = total - inactive
        uses = [0] * len(self.blocks)
        for layer_idx, _ in self.loop.execution_plan():
            uses[layer_idx] += 1
        if self.config.loop_mode == "shift1_fbt":
            # Prefix replay computes an average of (T+1)/2 block uses per token.
            uses = [max(2, (self.config.seq_len + 1) // 2)] * len(self.blocks)
        block_ids = {id(p) for block in self.blocks for p in block.parameters()}
        unique_non_block_active = sum(p.numel() for p in self.parameters() if id(p) not in block_ids)
        dense_equiv = unique_non_block_active
        for block, count in zip(self.blocks, uses):
            block_active = sum(p.numel() for p in block.parameters())
            if isinstance(block.ffn, MoEFFN):
                routed = sum(p.numel() for expert in block.ffn.experts for p in expert.parameters())
                block_active -= round(routed * (1 - expert_fraction(block.ffn)))
            dense_equiv += count * block_active
        sparse_embeddings = {id(self.token_embedding.weight): self.token_embedding.weight}
        for memory in (self.memory, self.value_memory, self.ngram_memory):
            if memory is not None:
                sparse_embeddings.update(
                    {id(m.weight): m.weight for m in memory.modules() if isinstance(m, nn.Embedding)}
                )
        active_non_embedding = active - sum(p.numel() for p in sparse_embeddings.values())
        # Depth counts sequential blocks, not the reduced number of token positions.
        return {
            "total": total,
            "active": active,
            "non_embedding": non_embedding,
            "dense_equiv": dense_equiv,
            "effective_depth": len(self.loop.execution_plan()),
            "params_active_non_embedding": active_non_embedding,
        }

    def update_moe_biases(self) -> None:
        """Update auxiliary-loss-free load-balancing biases across all `MoEFFN` modules."""
        for module in self.modules():
            if isinstance(module, MoEFFN):
                module.update_load_balance_bias()

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
        *,
        safe_serialization: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save model config, weights, and SHA-256 manifest atomically."""
        from .serialization import save_pretrained

        return save_pretrained(
            self,
            save_directory,
            safe_serialization=safe_serialization,
            metadata=metadata,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_dir: str | os.PathLike[str],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        verify_checksum: bool = True,
        extra_paths: Sequence[str | Path] | str | os.PathLike[str] | None = None,
    ) -> ModularLM:
        """Load a checksum-verified `ModularLM` saved by `save_pretrained`."""
        from .serialization import load_pretrained

        model = load_pretrained(
            pretrained_dir,
            device=device,
            dtype=dtype,
            verify_checksum=verify_checksum,
            extra_paths=extra_paths,
        )
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model

    def _can_use_kv_cache(self) -> bool:
        """Return True when every block supports step-wise attention KV caching."""
        from .mixers.attention import StandardAttentionMixer
        from .pe import RotaryEmbedding

        if self.config.plugin or self.config.loop_mode != "none":
            return False
        if self.config.residual not in ("prenorm", "postnorm", "deepnorm", "perinorm", "rescaled", "unet_skip"):
            return False
        if self.memory is not None or self.value_memory is not None or self.ngram_memory is not None:
            return False
        if (
            self.canon_embed is not None
            or self.canon_readout is not None
            or self.config.canon_abcd
            or getattr(self.config, "canon_write", False)
        ):
            return False
        if (
            self.config.use_smear
            or self.config.use_backout
            or self.config.use_sps_stream
            or self.config.use_cplm_head
            or getattr(self.config, "ar_continuous_hidden", False)
            or self.hnet_gate is not None
        ):
            return False
        if (
            self.config.kv_share_mode != "none"
            or self.config.kv_share_tail_layers != 0
            or getattr(self.config, "kv_mirror", False)
            or getattr(self.config, "use_pko", False)
            or getattr(self.config, "key_offset", False)
        ):
            return False
        if getattr(self.config, "precision_sim", "fp32") != "fp32" and not bool(
            getattr(self, "_disable_precision_sim", False)
        ):
            return False
        for block in self.blocks:
            assert isinstance(block, ModularBlock)
            mixer = block.mixer
            if not isinstance(mixer, StandardAttentionMixer):
                return False
            if block.mixer_type not in ("mha", "gqa", "mqa", "swa"):
                return False
            if mixer.loom_drop_qkv_proj or mixer.is_shared_kv_consumer or mixer.uses_kv_mirror:
                return False
            if mixer.conv_on_attn_kv or mixer.conv_on_attn_out or mixer.value_embed is not None:
                return False
            if (
                mixer.use_flashbias
                or mixer.wall_gate is not None
                or mixer.forget_proj is not None
                or mixer.q2_proj is not None
                or mixer.inkling is not None
            ):
                return False
            if (
                mixer.diff_attn is not None
                or getattr(block.config, "paired_heads", False)
                or getattr(block.config, "talking_heads", False)
                or getattr(block.config, "kv_quant_mode", "none") != "none"
                or getattr(block.config, "continuous_softmax", False)
                or getattr(block.config, "attn_beta_max_scale", 1.0) != 1.0
                or getattr(block.config, "attn_temp_mode", "none") != "none"
                or mixer.pe_type == "alibi"
            ):
                return False
            if mixer.rotary is not None and type(mixer.rotary) is not RotaryEmbedding:
                return False
            if not isinstance(block.ffn, (DenseFFN, MoEFFN)):
                return False
            if (
                getattr(block.ffn, "conv", None) is not None
                or getattr(block.ffn, "canon_d", None) is not None
                or getattr(block.ffn, "mlp_out_conv", None) is not None
            ):
                return False
        return True

    def _kv_cache_forward(
        self,
        input_ids: Tensor,
        *,
        past_kv: list[tuple[Tensor, Tensor]] | None = None,
        attention_mask: Tensor | None = None,
        kv_mask: Tensor | None = None,
        pos_ids: Tensor | None = None,
        past_pos_ids: Tensor | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """Run prefill or incremental decode using per-layer `(K, V)` caches."""
        from ._utils import safe_autocast_disabled
        from .mixers.attention import _apply_softcap, _attn_softcap, _expand_heads, _heads, effective_swa_window
        from .mixers.modifiers import apply_learnable_sink, apply_xsa
        from .pe import apply_rotary_emb

        x = self.token_embedding(input_ids)
        embedded = x
        b_size, t_len = input_ids.shape
        effective_kv_mask = kv_mask if kv_mask is not None else attention_mask
        if effective_kv_mask is not None:
            effective_kv_mask = effective_kv_mask.bool()
            if pos_ids is None:
                pos_ids = (effective_kv_mask.long().cumsum(dim=1) - 1).clamp_min(0)
            if past_pos_ids is None:
                past_pos_ids = pos_ids
        offset = int(past_kv[0][0].shape[2]) if past_kv is not None else 0
        new_kv: list[tuple[Tensor, Tensor]] = []
        bridges: dict[int, Tensor] = {}

        for layer_idx, block in enumerate(self.blocks):
            assert isinstance(block, ModularBlock)
            mixer = block.mixer
            bridge = bridges.get(self.config.n_layers - 1 - layer_idx)
            for idx, norm in enumerate((block.norm1, block.norm2)):
                branch = x if block.config.residual in ("postnorm", "deepnorm") else norm(x)
                if idx == 0:
                    q = mixer.q_norm(_heads(mixer.q_proj(branch), mixer.query_heads))
                    v_new = mixer.v_norm(_heads(mixer.v_proj(branch), mixer.n_kv_heads))
                    k_new = mixer.k_norm(
                        v_new if mixer.k_proj is None else _heads(mixer.k_proj(branch), mixer.n_kv_heads)
                    )
                    if mixer.rotary is not None:
                        if pos_ids is not None:
                            max_pos = int(pos_ids.max().item()) + 1
                            cos_tab, sin_tab = mixer.rotary(max_pos, device=q.device, dtype=q.dtype, offset=0)
                            cos_b = cos_tab[pos_ids].unsqueeze(1)
                            sin_b = sin_tab[pos_ids].unsqueeze(1)
                            q = apply_rotary_emb(q, cos_b, sin_b)
                            k_new = apply_rotary_emb(k_new, cos_b, sin_b)
                        else:
                            cos, sin = mixer.rotary(t_len, device=q.device, dtype=q.dtype, offset=offset)
                            q = apply_rotary_emb(q, cos, sin)
                            k_new = apply_rotary_emb(k_new, cos, sin)
                    if mixer.q_scale != 1.0:
                        q = q * mixer.q_scale
                    if past_kv is not None:
                        k_prev, v_prev = past_kv[layer_idx]
                        k_all = torch.cat((k_prev, k_new), dim=2)
                        v_all = torch.cat((v_prev, v_new), dim=2)
                    else:
                        k_all, v_all = k_new, v_new
                    new_kv.append((k_all, v_all))

                    if effective_kv_mask is None:
                        attn_out = mixer._attend(branch, q, k_all, v_all)
                    else:
                        assert pos_ids is not None and past_pos_ids is not None
                        s_all = k_all.shape[2]
                        k_exp = _expand_heads(k_all, mixer.n_heads)
                        v_exp = _expand_heads(v_all, mixer.n_heads)
                        row_idx = torch.arange(t_len, device=branch.device) + (s_all - t_len)
                        col_idx = torch.arange(s_all, device=branch.device)
                        causal = col_idx[None, :] <= row_idx[:, None]
                        attn_mask = causal[None, None, :, :] & effective_kv_mask[:, None, None, :]
                        if mixer.mixer_type == "swa":
                            w = effective_swa_window(mixer.config, s_all)
                            q_pos = pos_ids[:, None, :, None]
                            k_pos = past_pos_ids[:, None, None, :]
                            attn_mask = attn_mask & (k_pos > q_pos - w)
                        empty_rows = ~attn_mask.any(dim=-1, keepdim=True)
                        if bool(empty_rows.any()):
                            diag = (col_idx[None, :] == row_idx[:, None])[None, None, :, :]
                            attn_mask = attn_mask | (empty_rows & diag)
                        has_sink = (mixer.sink_bias is not None) or (mixer.sink_proj is not None)
                        can_sdpa = (
                            _attn_softcap(mixer.config) == 0
                            and not has_sink
                            and mixer.config.backend not in {"reference", "reference_cpu", "eager"}
                        )
                        if can_sdpa:
                            attn_out = F.scaled_dot_product_attention(
                                q,
                                k_exp.to(q.dtype),
                                v_exp.to(q.dtype),
                                attn_mask=attn_mask,
                                dropout_p=0.0,
                                is_causal=False,
                            )
                        else:
                            with safe_autocast_disabled(branch.device.type):
                                scores = q.float() @ k_exp.float().transpose(-1, -2) / math.sqrt(mixer.head_dim)
                                scores = _apply_softcap(scores, mixer.config)
                                scores = scores.masked_fill(~attn_mask, -torch.inf)
                                lse = torch.logsumexp(scores, dim=-1, keepdim=True) if has_sink else None
                                probs = torch.softmax(scores, dim=-1)
                                attn_out = probs @ v_exp.float()
                                if has_sink:
                                    sink_val = (
                                        mixer.sink_bias[None, :, None, None].float()
                                        if mixer.sink_bias is not None
                                        else None
                                    )
                                    if mixer.sink_proj is not None:
                                        dyn_sink = (
                                            F.linear(
                                                branch.float(),
                                                mixer.sink_proj.weight.float(),
                                                mixer.sink_proj.bias.float(),
                                            )
                                            .transpose(1, 2)
                                            .unsqueeze(-1)
                                        )
                                        sink_val = dyn_sink if sink_val is None else (sink_val + dyn_sink)
                                    attn_out = apply_learnable_sink(attn_out, lse, sink_val)
                                attn_out = attn_out.to(branch.dtype)
                        if mixer.config.use_xsa:
                            attn_out = apply_xsa(attn_out, v_exp[..., -t_len:, :].float()).to(branch.dtype)
                    gated = mixer.output_gate(branch, attn_out)
                    out = mixer.out_proj(gated.transpose(1, 2).reshape(b_size, t_len, -1))
                else:
                    out, _ = block.ffn(branch, token_ids=input_ids)

                if block.x0_lambdas is not None:
                    out = out + block.x0_lambdas[idx].to(out.dtype) * embedded
                if block.config.residual == "perinorm":
                    out = (block.post1 if idx == 0 else block.post2)(out)
                if block.carving_weights is not None:
                    out = out * block.carving_weights[idx].clamp(0.0, 1.0)
                out = block.dropout(out)
                assert block.residual_update is not None
                x = block.residual_update(block.alpha * x, out, bridge=bridge)
                if block.config.residual in ("postnorm", "deepnorm"):
                    x = norm(x)
            if block.layer_scalar is not None:
                x = x * block.layer_scalar.to(x.dtype)
            if layer_idx < self.config.n_layers // 2:
                bridges[layer_idx] = x

        return self._logits(x, input_ids), new_kv

    def _masked_forward(
        self,
        input_ids: Tensor,
        mask_bool: Tensor,
        *,
        targets: Tensor | None = None,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
        prev_hidden: Tensor | None = None,
        terminal_kv_cache: Any = None,
    ) -> dict[str, Any]:
        """Evaluate padded batches while keeping position IDs and causal state exact per sequence."""
        if (
            targets is None
            and not collect_telemetry
            and prev_hidden is None
            and terminal_kv_cache is None
            and exec_mode is None
            and self._can_use_kv_cache()
            and not _is_fake(input_ids)
        ):
            logits, _ = self._kv_cache_forward(input_ids, attention_mask=mask_bool)
            return {
                "logits": logits,
                "loss": None,
                "ce_loss": None,
                "token_ce_loss": None,
                "aux_loss": logits.new_zeros((), dtype=torch.float32),
                "telemetry": {},
                "hidden_rms": [],
                "final_states": [],
            }

        batch_size, seq_len = input_ids.shape
        out_logits: Tensor | None = None
        losses: list[Tensor] = []
        ce_losses: list[Tensor] = []
        aux_losses: list[Tensor] = []
        weights: list[Tensor] = []
        all_rms: list[float] = []
        all_states: list[Tensor] = []
        telemetry: dict[str, Any] = {}

        for row_idx in range(batch_size):
            row_mask = mask_bool[row_idx]
            row_ids = input_ids[row_idx, row_mask].unsqueeze(0)
            row_targets = targets[row_idx, row_mask].unsqueeze(0) if targets is not None else None
            row_out = self.forward(
                row_ids,
                row_targets,
                exec_mode=exec_mode,
                collect_telemetry=collect_telemetry,
                prev_hidden=prev_hidden[row_idx : row_idx + 1] if prev_hidden is not None else None,
                terminal_kv_cache=terminal_kv_cache,
            )
            row_logits = row_out["logits"][0]
            if out_logits is None:
                out_logits = row_logits.new_zeros((batch_size, seq_len, row_logits.shape[-1]))
            out_logits[row_idx, row_mask] = row_logits
            weight = (
                row_targets.ne(-100).sum()
                if row_targets is not None
                else input_ids.new_tensor(int(row_mask.sum().item()))
            )
            weights.append(weight)
            if row_out["loss"] is not None:
                losses.append(row_out["loss"])
            if row_out["ce_loss"] is not None:
                ce_losses.append(row_out["ce_loss"])
            aux_losses.append(row_out["aux_loss"])
            all_rms.extend(row_out["hidden_rms"])
            all_states.extend(row_out["final_states"])
            for k, v in row_out["telemetry"].items():
                telemetry[f"row_{row_idx}/{k}"] = v

        assert out_logits is not None
        total_w = torch.stack(weights).sum().clamp_min(1)
        avg_loss = sum(loss_val * w / total_w for loss_val, w in zip(losses, weights)) if losses else None
        avg_ce = sum(ce_val * w / total_w for ce_val, w in zip(ce_losses, weights)) if ce_losses else None
        avg_aux = sum(a * w / total_w for a, w in zip(aux_losses, weights))
        return {
            "logits": out_logits,
            "loss": avg_loss,
            "ce_loss": avg_ce,
            "token_ce_loss": None,
            "aux_loss": avg_aux,
            "telemetry": telemetry,
            "hidden_rms": all_rms,
            "final_states": all_states,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        seed: int | None = None,
        use_cache: bool = True,
    ) -> Tensor:
        """Autoregressively decode continuation tokens from `input_ids`.

        Supports greedy decoding (`temperature=0.0`), top-k and nucleus (`top_p`)
        sampling, seeded reproducibility, `eos_token_id` early termination,
        optional `attention_mask` for left- or right-padded prompt batches,
        incremental KV caching (`use_cache=True`) for compatible attention blocks,
        and transparent sliding-window slicing when length exceeds `config.seq_len`.
        """
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be a 2D tensor with shape [batch, seq_len >= 1]")
        mask: Tensor | None = None
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor) or attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must be a 2D tensor with the same shape as input_ids")
            mask = attention_mask.bool()
            if not bool(mask.any(dim=1).all()):
                raise ValueError("Each sequence in attention_mask must contain at least one valid token")
        if isinstance(max_new_tokens, bool) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and >= 0.0")
        if top_k is not None and (isinstance(top_k, bool) or top_k < 1):
            raise ValueError("top_k must be None or >= 1")
        if top_p is not None and (isinstance(top_p, bool) or not 0.0 < top_p <= 1.0):
            raise ValueError("top_p must be None or in (0.0, 1.0]")
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool) or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id must be None or a valid token ID in [0, vocab_size)")
        if max_new_tokens == 0:
            return input_ids.clone()

        generator: torch.Generator | None = None
        if seed is not None:
            gen_device = "cpu" if input_ids.device.type == "mps" else input_ids.device
            generator = torch.Generator(device=gen_device)
            generator.manual_seed(int(seed))

        was_training = self.training
        self.eval()
        out = input_ids
        finished = torch.zeros(out.shape[0], dtype=torch.bool, device=out.device)
        max_ctx = int(self.config.seq_len)
        has_padding = mask is not None and not bool(mask.all())
        can_cache = bool(use_cache and self._can_use_kv_cache())
        past_kv: list[tuple[Tensor, Tensor]] | None = None
        cur_mask = mask if has_padding else None
        kv_mask: Tensor | None = None
        past_pos_ids: Tensor | None = None
        valid_counts = cur_mask.long().sum(dim=1) if cur_mask is not None else None
        if has_padding and out.shape[1] > max_ctx:
            can_cache = False

        try:
            for _ in range(max_new_tokens):
                if cur_mask is None:
                    if can_cache:
                        if past_kv is None:
                            ctx = out[:, -max_ctx:] if out.shape[1] > max_ctx else out
                            logits, past_kv = self._kv_cache_forward(ctx)
                            next_logits = logits[:, -1, :].float()
                        elif past_kv[0][0].shape[2] < max_ctx:
                            logits, past_kv = self._kv_cache_forward(out[:, -1:], past_kv=past_kv)
                            next_logits = logits[:, -1, :].float()
                        else:
                            past_kv = None
                            can_cache = False
                            ctx = out[:, -max_ctx:]
                            next_logits = self(ctx, collect_telemetry=False)["logits"][:, -1, :].float()
                    else:
                        ctx = out[:, -max_ctx:] if out.shape[1] > max_ctx else out
                        next_logits = self(ctx, collect_telemetry=False)["logits"][:, -1, :].float()
                else:
                    assert valid_counts is not None
                    if can_cache:
                        if past_kv is None:
                            pos_ids = (cur_mask.long().cumsum(dim=1) - 1).clamp_min(0)
                            logits, past_kv = self._kv_cache_forward(out, attention_mask=cur_mask, pos_ids=pos_ids)
                            past_pos_ids = pos_ids
                            kv_mask = cur_mask
                            last_idx = (
                                torch.where(cur_mask, torch.arange(out.shape[1], device=out.device), -1)
                                .max(dim=1)
                                .values
                            )
                            next_logits = logits[torch.arange(out.shape[0], device=out.device), last_idx].float()
                        elif int(valid_counts.max().item()) <= max_ctx:
                            assert kv_mask is not None and past_pos_ids is not None
                            step_pos = (valid_counts - 1).unsqueeze(1)
                            ones = torch.ones((out.shape[0], 1), dtype=torch.bool, device=out.device)
                            kv_mask = torch.cat((kv_mask, ones), dim=1)
                            past_pos_ids = torch.cat((past_pos_ids, step_pos), dim=1)
                            logits, past_kv = self._kv_cache_forward(
                                out[:, -1:],
                                past_kv=past_kv,
                                kv_mask=kv_mask,
                                pos_ids=step_pos,
                                past_pos_ids=past_pos_ids,
                            )
                            next_logits = logits[:, -1, :].float()
                        else:
                            past_kv = None
                            can_cache = False
                    if not can_cache:
                        row_logits = [
                            self(out[row_i][cur_mask[row_i]][-max_ctx:].unsqueeze(0), collect_telemetry=False)[
                                "logits"
                            ][0, -1, :].float()
                            for row_i in range(out.shape[0])
                        ]
                        next_logits = torch.stack(row_logits, dim=0)

                if temperature == 0.0:
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    if top_k is not None and top_k < scaled.shape[-1]:
                        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
                        scaled = scaled.masked_fill(scaled < kth, -torch.inf)
                    if top_p is not None and top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cumulative = probs.cumsum(dim=-1)
                        remove = (cumulative - probs) >= float(top_p)
                        remove[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
                        scaled = torch.full_like(scaled, -torch.inf).scatter(-1, sorted_indices, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    if generator is not None and probs.device.type == "mps":
                        sampled = torch.multinomial(probs.cpu(), num_samples=1, generator=generator)
                        next_token = sampled.to(probs.device)
                    else:
                        next_token = torch.multinomial(probs, num_samples=1, generator=generator)
                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_token, int(eos_token_id))
                    next_token = torch.where(finished.unsqueeze(-1), eos_fill, next_token)
                    finished = finished | next_token.squeeze(-1).eq(int(eos_token_id))
                out = torch.cat((out, next_token), dim=1)
                if cur_mask is not None:
                    assert valid_counts is not None
                    cur_mask = torch.cat(
                        (cur_mask, torch.ones((out.shape[0], 1), dtype=torch.bool, device=out.device)),
                        dim=1,
                    )
                    valid_counts = valid_counts + 1
                if eos_token_id is not None and bool(finished.all()):
                    break
            return out
        finally:
            self.train(was_training)
