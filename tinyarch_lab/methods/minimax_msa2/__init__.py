"""Per-layer MSA2 reference with compressed indexing and exact gathered attention.

The mixer implements the within-layer attention and index distillation equations.
Its block scores are shared across main heads. A query always reads the initial
and current block, so ranking only needs summaries of completed blocks.
"""

import torch
from torch import nn
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.mixers.attention import _heads
from tinyarch_lab.models.pe import RotaryEmbedding, apply_rotary_emb


class MiniMaxMSA2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.block_size = config.block_size
        self.top_blocks = config.top_blocks
        self.index_heads = config.index_heads
        self.index_dim = config.index_dim
        self.pool_size = config.index_pool_size
        dim = config.head_dim
        self.q_proj = nn.Linear(config.d_model, self.n_heads * dim, bias=False)
        self.kv_proj = nn.Linear(config.d_model, dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * dim, config.d_model, bias=False)
        self.index_q = nn.Linear(config.d_model, self.index_heads * self.index_dim, bias=False)
        self.index_k = nn.Linear(config.d_model, self.index_dim, bias=False)
        self.pool_query = nn.Parameter(torch.zeros(self.index_dim))
        self.rope = RotaryEmbedding(max(1, min(dim, config.rope_head_dim)), config.rope_base)
        self.index_rope = RotaryEmbedding(max(1, min(self.index_dim, config.rope_head_dim)), config.rope_base)

    def index_blocks(self, x):
        """Return per-index-head block logits and the selected block IDs."""
        batch, length, _ = x.shape
        block_count = (length + self.block_size - 1) // self.block_size
        padded_length = block_count * self.block_size
        positions = torch.arange(length, device=x.device)
        cos, sin = self.index_rope(length, x.device)
        q = apply_rotary_emb(_heads(self.index_q(x), self.index_heads), cos, sin)
        k = apply_rotary_emb(self.index_k(x), cos, sin)
        windows = F.pad(k, (0, 0, 0, padded_length - length))
        windows = windows.reshape(batch, -1, self.pool_size, self.index_dim)
        valid = torch.arange(padded_length, device=x.device).reshape(-1, self.pool_size) < length
        pool_logits = (windows * self.pool_query.to(windows.dtype)).sum(-1) * self.index_dim**-0.5
        # Entirely padded windows contribute no candidate score.
        pool_weights = pool_logits.masked_fill(~valid, torch.finfo(pool_logits.dtype).min).softmax(-1)
        pooled = (pool_weights.unsqueeze(-1) * windows).sum(-2)
        similarity = (q @ pooled.unsqueeze(1).transpose(-1, -2)) * self.index_dim**-0.5
        similarity = similarity.masked_fill(~valid.any(-1), -torch.inf)
        logits = similarity.reshape(batch, self.index_heads, length, block_count, -1).amax(-1)

        blocks = torch.arange(block_count, device=x.device)
        current = positions // self.block_size
        # A block summary can contain later keys from the current block.
        # Use the current token's index score for its mandatory block.
        current_score = (q * k.unsqueeze(1)).sum(-1, keepdim=True) * self.index_dim**-0.5
        logits = torch.where(blocks == current[:, None], current_score, logits)
        logits = logits.masked_fill(blocks > current[:, None], -torch.inf)
        scores = logits.detach().amax(1).masked_fill((blocks == 0) | (blocks == current[:, None]), torch.inf)
        selected = scores.topk(min(self.top_blocks, block_count), dim=-1).indices.sort(dim=-1).values
        return logits, selected

    def forward(self, x):
        batch, length, _ = x.shape
        index_logits, blocks = self.index_blocks(x.detach())
        positions = torch.arange(length, device=x.device)
        offsets = torch.arange(self.block_size, device=x.device)
        token_ids = (blocks.unsqueeze(-1) * self.block_size + offsets).flatten(-2)
        causal = token_ids <= positions[None, :, None]
        safe_ids = token_ids.clamp_max(length - 1)

        cos, sin = self.rope(length, x.device)
        q = apply_rotary_emb(_heads(self.q_proj(x), self.n_heads), cos, sin)
        v = self.kv_proj(x)
        k = apply_rotary_emb(v, cos, sin)
        batch_ids = torch.arange(batch, device=x.device)[:, None, None]
        keys, values = k[batch_ids, safe_ids], v[batch_ids, safe_ids]
        logits = (q.transpose(1, 2) @ keys.transpose(-1, -2)) * q.shape[-1] ** -0.5
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        weights = logits.masked_fill(~causal.unsqueeze(-2), -torch.inf).softmax(-1)
        y = weights.to(values.dtype) @ values

        # Distill grouped main-head attention mass per selected block.
        # KL over block mass leaves the backbone and the gathered output intact.
        teacher = weights.detach().reshape(
            batch,
            length,
            self.index_heads,
            self.n_heads // self.index_heads,
            blocks.shape[-1],
            self.block_size,
        )
        teacher = teacher.sum(-1).mean(-2).transpose(1, 2)
        chosen = blocks.unsqueeze(1).expand(-1, self.index_heads, -1, -1)
        valid_blocks = causal.reshape(batch, length, blocks.shape[-1], self.block_size).any(-1).unsqueeze(1)
        predicted = index_logits.gather(-1, chosen).to(weights.dtype).masked_fill(~valid_blocks, -torch.inf)
        log_prediction = predicted.log_softmax(-1).masked_fill(~valid_blocks, 0)
        log_teacher = teacher.clamp_min(torch.finfo(teacher.dtype).tiny).log()
        aux = (teacher * (log_teacher - log_prediction)).sum(-1).mean()
        return self.out_proj(y.flatten(-2)), aux, {}


def mixer(config, layer):
    return MiniMaxMSA2(config)


def init(model):
    freeze_unused_shell(model)


def check(config):
    options = (config.block_size, config.top_blocks, config.index_pool_size, config.index_heads, config.index_dim)
    if any(type(value) is not int or value < 1 for value in options):
        raise ValueError("MSA2 index options must be positive integers")
    if config.top_blocks < 2 or config.block_size % config.index_pool_size:
        raise ValueError("MSA2 requires two block slots and pooling windows that divide a block")
    if config.n_heads % config.index_heads:
        raise ValueError("MSA2 index heads must divide the number of main query heads")


config_overrides = {"mixer": "mqa", "n_kv_heads": 1, "pe": "rope"}
HOOKS = {"mixer": mixer, "init": init, "check": check, "config_overrides": config_overrides}
