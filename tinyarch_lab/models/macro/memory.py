"""Causal hashed n-gram memory and token-indexed attention value memory."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._utils import safe_autocast_disabled
from ..config import LMConfig


def _rms(x: Tensor, eps: float) -> Tensor:
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class EngramMemory(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        if config.engram_ngram < 1 or config.engram_table_size < 1:
            raise ValueError("Engram n-gram order and table size must be positive")
        self.ngram = config.engram_ngram
        self.table_size = config.engram_table_size
        self.n_heads = config.n_heads
        self.tables = nn.ModuleList(nn.Embedding(self.table_size, config.engram_dim) for _ in range(self.n_heads))
        for table in self.tables:
            table.weight._tinyarch_role = "memory_no_wd"
        self.proj = nn.Linear(self.n_heads * config.engram_dim, config.d_model, bias=False)
        self.gate = nn.Linear(config.d_model, config.d_model)
        self.kernel_size = config.conv_kernel_size
        self.conv = nn.Conv1d(config.d_model, config.d_model, self.kernel_size, groups=config.d_model, bias=False)

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError("EngramMemory expects token IDs shaped [batch, time]")
        memories = []
        tok = token_ids.to(torch.int64)
        length = tok.shape[1]
        for head, table in enumerate(self.tables):
            hashes = torch.zeros_like(tok, dtype=torch.int64)
            for lag in range(self.ngram):
                # Zero is the boundary sentinel; actual token zero maps to one.
                shifted = F.pad(tok + 1, (lag, 0))[:, :length]
                hashes = (hashes * (31 + 2 * head) + shifted).remainder(self.table_size)
            memories.append(table(hashes))
        value = self.proj(torch.cat(memories, dim=-1))
        context = value if hidden is None else hidden
        gated = value * torch.sigmoid(self.gate(context))
        causal = self.conv(F.pad(gated.transpose(1, 2), (self.kernel_size - 1, 0))).transpose(1, 2)
        return gated + F.silu(causal)


class MemoryAttentionValueAug(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.eps = config.norm_eps
        self.embedding = nn.Embedding(config.vocab_size, config.engram_dim)
        self.embedding.weight._tinyarch_role = "memory_no_wd"
        self.proj = nn.Linear(config.engram_dim, config.n_kv_heads * config.head_dim, bias=False)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.proj(_rms(self.embedding(token_ids), self.eps))


class XGramMemory(nn.Module):
    """Independently gated causal memories for all n-gram orders up to N."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.orders = nn.ModuleList(
            EngramMemory(config.with_updates(engram_ngram=n)) for n in range(1, config.engram_ngram + 1)
        )
        self.order_gate = nn.Linear(config.d_model, len(self.orders), bias=False)
        self.order_gate.weight._tinyarch_role = "router"

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None) -> Tensor:
        values = torch.stack([memory(token_ids, hidden) for memory in self.orders], -2)
        context = values.mean(-2) if hidden is None else hidden
        weights = self.order_gate(context).float().softmax(-1).to(values.dtype)
        return (values * weights.unsqueeze(-1)).sum(-2)


class ProductKeyMemory(nn.Module):
    """Top-k lookup over Cartesian sums of two independently scored key sets."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.key_dim = max(1, config.engram_dim // 2)
        self.num_keys = config.pkm_num_keys
        self.top_k = min(config.moe_top_k, self.num_keys**2)
        self.query = nn.Linear(config.d_model, 2 * self.key_dim, bias=False)
        self.keys1 = nn.Embedding(self.num_keys, self.key_dim)
        self.keys2 = nn.Embedding(self.num_keys, self.key_dim)
        self.values = nn.Embedding(self.num_keys**2, config.d_model)
        self.token_stem = nn.Embedding(config.vocab_size, config.d_model)
        for table in (self.keys1, self.keys2, self.values, self.token_stem):
            table.weight._tinyarch_role = "memory_no_wd"

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None) -> Tensor:
        if hidden is None and self.token_stem is None:
            raise ValueError("Product-key lookup requires hidden states when the token stem is disabled")
        context = self.token_stem(token_ids) if hidden is None else hidden
        q1, q2 = self.query(context).float().chunk(2, -1)
        with safe_autocast_disabled(context.device.type):
            a = F.linear(q1, self.keys1.weight.float())
            b = F.linear(q2, self.keys2.weight.float())
            scores = (a.unsqueeze(-1) + b.unsqueeze(-2)).flatten(-2) / self.key_dim**0.5
        scores, indices = scores.topk(self.top_k, -1)
        values = self.values(indices)
        return (values * scores.softmax(-1).to(values.dtype).unsqueeze(-1)).sum(-2)


class PLEStemMemory(nn.Module):
    """One token embedding stem, with a distinct projection at each depth."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.stem = nn.Embedding(config.vocab_size, config.engram_dim)
        self.stem.weight._tinyarch_role = "memory_no_wd"
        self.projections = nn.ModuleList(
            nn.Linear(config.engram_dim, config.d_model, bias=False) for _ in range(config.n_layers)
        )

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None, layer_idx: int = 0) -> Tensor:
        return self.projections[layer_idx](self.stem(token_ids))


class CartridgePrefix(nn.Module):
    """Trainable static prefix, also exposable as KV or recurrent initial state.

    The hidden-state interface performs attention to the static prefix only;
    it can be added to any causal mixer without altering token positions.
    """

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.keys = nn.Embedding(config.cartridge_len, config.d_model)
        self.values = nn.Embedding(config.cartridge_len, config.d_model)
        self.state = nn.Parameter(torch.zeros(config.n_heads, config.head_dim, config.head_dim))
        for weight in (self.keys.weight, self.values.weight, self.state):
            weight._tinyarch_role = "memory_no_wd"

    def kv_cache(self, batch_size: int) -> tuple[Tensor, Tensor]:
        return (
            self.keys.weight.unsqueeze(0).expand(batch_size, -1, -1),
            self.values.weight.unsqueeze(0).expand(batch_size, -1, -1),
        )

    def initial_state(self, batch_size: int) -> Tensor:
        return self.state.unsqueeze(0).expand(batch_size, -1, -1, -1).float()

    def freeze_backbone(self, backbone: nn.Module) -> nn.Module:
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in self.parameters():
            parameter.requires_grad_(True)
        return backbone

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None) -> Tensor:
        if hidden is None:
            return self.values.weight.mean(0).expand(*token_ids.shape, -1)
        with safe_autocast_disabled(hidden.device.type):
            scores = F.linear(hidden.float(), self.keys.weight.float()) / hidden.shape[-1] ** 0.5
            out = scores.softmax(-1) @ self.values.weight.float()
            nh, hd, _ = self.state.shape
            width = nh * hd
            proj_in = hidden.float()
            if proj_in.shape[-1] < width:
                proj_in = F.pad(proj_in, (0, width - proj_in.shape[-1]))
            else:
                proj_in = proj_in[..., :width]
            head_in = proj_in.view(*hidden.shape[:-1], nh, hd)
            state_out = torch.einsum("...hd,hdv->...hv", head_in, self.state.float()).reshape(*hidden.shape[:-1], width)
            if state_out.shape[-1] < out.shape[-1]:
                state_out = F.pad(state_out, (0, out.shape[-1] - state_out.shape[-1]))
            else:
                state_out = state_out[..., : out.shape[-1]]
            return (out + state_out).to(hidden.dtype)


class OverEmbeddingMemory(nn.Module):
    """Hashed causal n-gram vocabulary with one independent table per order."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.table_size = config.engram_table_size
        self.tables = nn.ModuleList(
            nn.Embedding(self.table_size, config.engram_dim) for _ in range(config.engram_ngram)
        )
        for table in self.tables:
            table.weight._tinyarch_role = "memory_no_wd"
        self.proj = nn.Linear(config.engram_dim * config.engram_ngram, config.d_model, bias=False)

    def forward(self, token_ids: Tensor, hidden: Tensor | None = None) -> Tensor:
        tok = token_ids.to(torch.int64)
        hashes = torch.zeros_like(tok, dtype=torch.int64)
        values = []
        for lag, table in enumerate(self.tables):
            shifted = F.pad(tok + 1, (lag, 0))[:, : tok.shape[1]]
            hashes = (hashes * 65599 + shifted).remainder(self.table_size)
            values.append(table(hashes))
        return self.proj(torch.cat(values, -1))


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _distinct_primes_le(cap: int, count: int) -> list[int]:
    """Select distinct primes <= cap (falling back to distinct odds >= 3 if cap is tiny)."""
    primes: list[int] = []
    cand = cap
    while cand >= 2 and len(primes) < count:
        if _is_prime(cand):
            primes.append(cand)
        cand -= 1
    fallback = cap if cap % 2 == 1 else max(3, cap - 1)
    while len(primes) < count:
        if fallback not in primes and fallback >= 2:
            primes.append(fallback)
        fallback = max(2, fallback - 2) if fallback > 2 else primes[-1]
        if len(primes) < count and fallback == primes[-1]:
            primes.append(max(2, cap))
    return primes


class HashedNgramMemory(nn.Module):
    """Causal multi-order hashed n-gram memory with distinct prime tables and optional signed lookup."""

    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.orders = tuple(config.ngram_orders)
        self.heads = int(config.ngram_heads)
        self.dim = int(config.ngram_dim)
        self.sign = bool(config.ngram_sign)
        self.gain = float(config.ngram_gain)
        self.eps = float(config.norm_eps)
        self.inject = config.ngram_inject
        cap = min(int(config.ngram_rows), max(257, int(config.vocab_size) * 2))
        num_tables = len(self.orders) * self.heads
        self.table_primes = tuple(_distinct_primes_le(cap, num_tables))
        self.tables = nn.ModuleList(nn.Embedding(p, self.dim) for p in self.table_primes)
        for table in self.tables:
            nn.init.normal_(table.weight, std=config.init_std)
            table.weight._tinyarch_role = "memory_no_wd"
        out_dim = config.n_kv_heads * config.head_dim if self.inject == "none" else config.d_model
        self.proj = nn.Linear(num_tables * self.dim, out_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=config.init_std)

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError("HashedNgramMemory expects token IDs shaped [batch, time]")
        tok = token_ids.to(torch.int64)
        length = tok.shape[1]
        lookups: list[Tensor] = []
        idx = 0
        for order_idx, n in enumerate(self.orders):
            for head_idx in range(self.heads):
                table = self.tables[idx]
                prime = self.table_primes[idx]
                idx += 1
                mult = 65599 + 2 * (order_idx * self.heads + head_idx)
                hashes = torch.zeros_like(tok, dtype=torch.int64)
                for lag in range(n):
                    shifted = F.pad(tok + 1, (lag, 0))[:, :length]
                    hashes = (hashes * mult + shifted).remainder(prime)
                val = table(hashes)
                if self.sign:
                    sign_mult = 1103515245 + 2 * (order_idx * self.heads + head_idx)
                    sh = torch.zeros_like(tok, dtype=torch.int64)
                    for lag in range(n):
                        shifted = F.pad(tok + 1, (lag, 0))[:, :length]
                        sh = (sh * sign_mult + shifted).remainder(2147483647)
                    sign = (1 - 2 * (sh & 1)).to(val.dtype).unsqueeze(-1)
                    val = val * sign
                lookups.append(val)
        cat = torch.cat(lookups, dim=-1)
        normed = _rms(cat, self.eps)
        return self.proj(normed) * self.gain
