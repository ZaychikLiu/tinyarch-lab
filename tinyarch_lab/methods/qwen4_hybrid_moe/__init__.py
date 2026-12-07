"""Qwen4 text-decoder reference with a trainable sparse indexer.

The local scale uses TinyArch Lab's Gated DeltaNet, SwiGLU experts and hashed
n-gram tables. QSA materializes a dense attention mask and distills max-pooled
causal attention probabilities into the hard block selector at micro scale.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell as init

__all__ = ["QwenSparseAttention", "block", "check", "config_overrides", "init", "mixer"]
from tinyarch_lab.models.macro.memory import HashedNgramMemory
from tinyarch_lab.models.mixers.attention import _apply_position, _effective_rope_base, _rope
from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer, _fp32_matmul, _masked_probs
from tinyarch_lab.models.norms import RMSNorm
from tinyarch_lab.models.pe import apply_rotary_emb


class QwenSparseAttention(SparseAttentionMixer):
    """Score pooled history with four index queries and a single index key."""

    def __init__(self, config, layer):
        super().__init__(config, layer, "qsa", config.resolved_layer_pes()[layer])
        self.index_heads = 4
        self.index_dim = config.option("qsa_index_dim")
        self.top_blocks = config.option("qsa_top_blocks")
        self.index_q = nn.Linear(config.d_model, self.index_heads * self.index_dim, bias=False)
        self.index_k = nn.Linear(config.d_model, self.index_dim, bias=False)
        self.index_q_norm = RMSNorm(self.index_dim, config.norm_eps)
        self.index_k_norm = RMSNorm(self.index_dim, config.norm_eps)
        self.index_rope = _rope(
            config, self.index_dim, "partial_rope", rope_base=_effective_rope_base(config, layer, "qsa")
        )
        self.indexer_aux_loss_coef = config.option("qsa_aux_loss_coef")
        if config.zero_init_residual:
            nn.init.zeros_(self.out_proj.weight)

    def _index_blocks(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.index_q is None or self.index_k is None:
            raise RuntimeError("QSA indexer projections are not initialized")
        batch, length, _ = x.shape
        index_input = x.detach()
        q = self.index_q(index_input).reshape(batch, length, self.index_heads, self.index_dim).transpose(1, 2)
        q = self.index_q_norm(q)
        k = self.index_k(index_input).unsqueeze(1)
        pooled_k, _ = self._block_data(k, k)
        pooled_k = self.index_k_norm(pooled_k)
        # Each pooled key uses its block's first token position (QSA Eq. 14).
        cos, sin = self.index_rope(length, device=q.device)
        q = apply_rotary_emb(q, cos, sin)
        pooled_k = apply_rotary_emb(pooled_k, cos[:: self.block_size], sin[:: self.block_size])
        logits = _fp32_matmul(q, pooled_k.transpose(-1, -2)).relu().sum(1) / math.sqrt(self.index_dim)
        positions = torch.arange(length, device=x.device)
        token_blocks = positions // self.block_size
        blocks = torch.arange(pooled_k.shape[-2], device=x.device)
        # Route completed history. The current block uses its raw causal prefix.
        history = blocks[None, :] < token_blocks[:, None]
        candidates = logits.masked_fill(~history, -torch.inf)
        chosen = candidates.argsort(dim=-1, descending=True, stable=True)[..., : self.top_blocks]
        selected = torch.zeros_like(candidates, dtype=torch.bool).scatter(-1, chosen, True) & history
        current = token_blocks[:, None] == token_blocks[None, :]
        causal = positions[None, :] <= positions[:, None]
        mask = (selected.index_select(-1, token_blocks) | current) & causal
        return logits, history, mask

    def forward(
        self,
        x: Tensor,
        *,
        shared_kv=None,
        v0=None,
        v_aug=None,
        token_ids=None,
        exec_mode: str | None = None,
        shared_indexer_logits=None,
    ) -> tuple[Tensor, Tensor, dict]:
        batch, length, _ = x.shape
        q = self.q_norm(self._heads(self.q_proj(x)))
        k = self.k_norm(self._heads(self.k_proj(x)))
        v = self.v_norm(self._heads(self.v_proj(x)))
        q, k = _apply_position(self.rope, q, k)
        kv = (k, v)
        groups = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = _fp32_matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        index_logits, history, mask = self._index_blocks(x)
        probs = _masked_probs(scores, mask[:, None])
        out = _fp32_matmul(F.dropout(probs, self.config.dropout, self.training), v)
        out = self.output_gate(x, out.to(v.dtype))
        out = self.out_proj(out.transpose(1, 2).reshape(batch, length, -1))

        block_count = index_logits.shape[-1]
        pad = block_count * self.block_size - length
        causal = torch.ones((length, length), device=x.device, dtype=torch.bool).tril()
        token_probs = _masked_probs(scores.detach(), causal).mean(1)
        block_probs = (
            F.pad(token_probs, (0, pad))
            .reshape(
                batch,
                length,
                block_count,
                self.block_size,
            )
            .amax(-1)
            .masked_fill(~history, 0)
        )
        mass = block_probs.sum(-1, keepdim=True)
        teacher = block_probs / mass.masked_fill(mass == 0, 1)
        student = _masked_probs(index_logits, history)
        kl = teacher * (teacher.clamp_min(1e-20).log() - student.clamp_min(1e-20).log())
        aux = self.indexer_aux_loss_coef * kl.sum(-1).mean()
        return out, aux, {"kv": kv, "v": v}


class QwenResidualGate(nn.Module):
    """Dynamically read and write four identity-carried residual streams."""

    def __init__(self, config):
        super().__init__()
        rank = config.option("residual_rank")
        width = 4 * config.d_model
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.inject = nn.Linear(width, 4, bias=False)
        nn.init.normal_(self.up.weight, std=config.init_std)
        nn.init.normal_(self.inject.weight, std=config.init_std)

    def read(self, streams: Tensor, gate_src: Tensor | None = None) -> tuple[Tensor, Tensor]:
        normed = self.norm(streams)
        flat = normed.flatten(-2)
        read = self.up(F.silu(self.down(flat) / 4.0)).sigmoid().reshape_as(streams)
        write = 2.0 * (self.inject(flat) / 4.0).sigmoid()
        return (normed * read).mean(-2), write

    def write(self, streams: Tensor, output: Tensor, gate: Tensor) -> Tensor:
        return streams + gate.unsqueeze(-1) * output.unsqueeze(-2)


def _inject_ngrams(module, args, kwargs):
    token_ids = kwargs.get("token_ids")
    if token_ids is None:
        raise ValueError("Qwen4's layer-2 n-gram injection requires token_ids")
    memory = module.ngram_memory(token_ids).unsqueeze(-2)
    if args:
        return (args[0] + memory.to(args[0].dtype), *args[1:]), kwargs
    x = kwargs["x"]
    return args, {**kwargs, "x": x + memory.to(x.dtype)}


def block(block, config, layer):
    if layer % 4 == 3:
        block.mixer = QwenSparseAttention(config, layer)
    block.routes = nn.ModuleList(QwenResidualGate(config) for _ in range(2))
    if layer == 1:  # Qwen's PLE layer IDs are one-based.
        block.ngram_memory = HashedNgramMemory(config.with_updates(ngram_inject="embed"))
        block.register_forward_pre_hook(_inject_ngrams, with_kwargs=True)
    return block


def config_overrides(config):
    return {
        "mixer": "gdn",
        "layer_mixers": (),
        "hybrid_global_every": 4,
        "hybrid_global_mixer": "qsa",
        "hybrid_global_pe": "rope",
        "pe": "nope",
        "residual": "ihc",
        "hc_streams": 4,
        "output_gate": "elementwise",
        "ffn": "moe",
        "moe_dense_prefix_layers": 0,
        "moe_expert_ffn": "swiglu",
        "moe_shared_gate": True,
        "moe_balance": "aux_loss",
        "use_ngram_memory": False,
        "ngram_orders": (2, 3),
    }


def check(config):
    for key in ("qsa_index_dim", "qsa_top_blocks", "residual_rank"):
        value = config.option(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    coef = config.option("qsa_aux_loss_coef")
    if type(coef) not in (int, float) or not math.isfinite(coef) or coef <= 0:
        raise ValueError("qsa_aux_loss_coef must be positive and finite")
    if config.residual != "ihc" or config.hc_streams != 4:
        raise ValueError("Qwen4 Hybrid MoE requires four identity-carried residual streams")
    if config.resolved_layer_mixers() != ("gdn", "gdn", "gdn", "qsa") * (config.n_layers // 4):
        raise ValueError("Qwen4 Hybrid MoE requires three GDN layers followed by one QSA layer")
    if (
        config.ffn != "moe"
        or config.moe_dense_prefix_layers != 0
        or config.moe_num_shared < 1
        or config.ngram_orders != (2, 3)
        or config.use_ngram_memory
    ):
        raise ValueError("Qwen4 Hybrid MoE requires routed and shared experts plus layer-2 bigram/trigram memory")
