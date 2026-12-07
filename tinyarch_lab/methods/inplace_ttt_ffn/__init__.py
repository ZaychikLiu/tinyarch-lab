"""In-place TTT on the down projection with a one-token lookahead target.

An update uses the next token within the completed chunk and is visible
only to later chunks. The last token of each chunk has no local successor.
Fast deltas are per-request tensors. The checkpoint down weight is frozen
during adaptation, and a zero inner rate delegates directly to DenseFFN.
"""

import math

import torch
from torch.nn import functional as F

from tinyarch_lab.methods import freeze_unused_shell
from tinyarch_lab.models.macro.moe import DenseFFN


class InPlaceTTT(DenseFFN):
    def __init__(self, config):
        super().__init__(config, canon_d=bool(config.canon_abcd))
        self.inner_lr, self.chunk_size = config.option("inner_lr"), config.option("chunk_size")
        if self.inner_lr:
            self.w_down.weight.requires_grad_(False)
        self._target_embedding = None

    def bind_targets(self, embedding):
        # The shell owns the embedding and its checkpoint entry.
        object.__setattr__(self, "_target_embedding", embedding)

    def apply_chunk(self, hidden, targets, delta=None, *, active_mask=None):
        """Apply the prior delta, then update it from visible next-token pairs."""
        if delta is None:
            delta = hidden.new_zeros(hidden.size(0), self.w_down.out_features, hidden.size(-1))
        y = self.w_down(hidden) + hidden @ delta.transpose(-1, -2)
        if hidden.size(1) > 1:
            next_targets = targets[:, 1:, :]
            keys = hidden[:, :-1, :]
            if active_mask is not None:
                next_targets = next_targets * active_mask[:, 1:, :]
            update = next_targets.transpose(-1, -2) @ keys
            delta = delta + (self.inner_lr / keys.size(1)) * update
        return y, delta

    def forward(self, x, token_ids=None, *, step=0, active_mask=None):
        if self.inner_lr == 0:
            return super().forward(x, token_ids=token_ids, step=step, active_mask=active_mask)
        up = self.w_up(x)
        if self.w_gate is None:
            hidden = F.relu(up).square()
        else:
            hidden = F.silu(self.w_gate(x)) * up
            if self.clamp > 0:
                hidden = hidden.clamp(-self.clamp, self.clamp)
        if active_mask is not None:
            active_mask = active_mask.reshape(*x.shape[:2], 1).to(hidden.dtype)
            hidden = hidden * active_mask
        targets = (
            self._target_embedding(token_ids) if token_ids is not None and self._target_embedding is not None else x
        )
        outputs = []
        delta = None
        for start in range(0, x.size(1), self.chunk_size):
            part = slice(start, start + self.chunk_size)
            mask = None if active_mask is None else active_mask[:, part]
            read, delta = self.apply_chunk(
                hidden[:, part], targets[:, part].detach().to(hidden.dtype), delta, active_mask=mask
            )
            outputs.append(read)
        return torch.cat(outputs, dim=1), x.new_zeros((), dtype=torch.float32)


def ffn(config, layer_idx):
    return InPlaceTTT(config)


def check(config):
    lr, size = config.option("inner_lr"), config.option("chunk_size")
    if not math.isfinite(lr) or lr < 0:
        raise ValueError("inner_lr must be finite and nonnegative")
    if type(size) is not int or size < 2:
        raise ValueError("chunk_size must be an integer of at least 2")
    if config.ffn not in ("swiglu", "relu2", "conv_swiglu", "situ_glu", "powlu"):
        raise ValueError("In-place TTT requires a dense FFN")
    if lr and (config.ffn not in ("swiglu", "relu2") or config.canon_abcd or config.conv_on_mlp_out):
        raise ValueError("Active in-place TTT requires SwiGLU or ReLU² without FFN convolutions")


def init(model):
    freeze_unused_shell(model)
    for block in model.blocks:
        block.ffn.bind_targets(model.token_embedding)
