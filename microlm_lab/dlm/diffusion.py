"""Portable masked/block diffusion mechanisms using ModularLM parameters.

References: arxiv.org/abs/2503.09573 and arxiv.org/abs/2511.08923.
These are CPU mechanism demonstrations, not Fast-dLLM/TiDAR fused serving
implementations. The multi-epoch toy study is not a calibrated architecture
benchmark: ELBO and AR NLL differ, and block training uses extra forwards.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data.tokenizer import ByteTokenizer
from ..models.config import LMConfig
from ..models.lm import _is_fake
from ..models.mixers.attention import StandardAttentionMixer, _expand_heads
from ..models.registry import build_model


def _diffusion_time(t, ids, *, allow_zero=False):
    time = torch.as_tensor(t, device=ids.device, dtype=torch.float32)
    if time.ndim == 1:
        time = time[:, None]
    if time.ndim > ids.ndim or any(
        size not in (1, axis) for size, axis in zip(reversed(time.shape), reversed(ids.shape))
    ):
        raise ValueError("t must broadcast to the token batch")
    if not _is_fake(time):
        lower = time < 0 if allow_zero else time <= 0
        if bool((~time.isfinite() | lower | (time > 1)).any()):
            raise ValueError("t must be finite and lie in " + ("[0, 1]" if allow_zero else "(0, 1]"))
    return time


class _DiffusionAttention(StandardAttentionMixer):
    def __init__(self, config, layer_idx, mixer_type, pe_type, block_size=None):
        super().__init__(config, layer_idx, mixer_type, pe_type)
        self.block_size = block_size
        self.staircase_length = None
        self.key_validity = None

    def _project(self, x, shared_kv=None, *, k_in=None, v_in=None):
        if self.staircase_length is None:
            return super()._project(x, shared_kv, k_in=k_in, v_in=v_in)
        if shared_kv is not None:
            raise ValueError("Staircase attention does not support shared KV")
        # Both copies have the original positions, not positions [0, 2T).
        sl = self.staircase_length
        clean = super()._project(
            x[:, :sl],
            k_in=None if k_in is None else k_in[:, :sl],
            v_in=None if v_in is None else v_in[:, :sl],
        )
        noisy = super()._project(
            x[:, sl:],
            k_in=None if k_in is None else k_in[:, sl:],
            v_in=None if v_in is None else v_in[:, sl:],
        )
        return tuple(torch.cat((a, b), -2) for a, b in zip(clean, noisy))

    def _attend(self, x, q, k, v, r=None):
        k, v = _expand_heads(k, self.n_heads), _expand_heads(v, self.n_heads)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(self.head_dim)
            if self.config.logit_softcap > 0:
                cap = self.config.logit_softcap
                scores = cap * torch.tanh(scores / cap)
            if self.staircase_length is not None:
                length = self.staircase_length
                blocks = torch.arange(length, device=x.device) // self.block_size
                past = blocks[None, :] < blocks[:, None]
                same = blocks[None, :] == blocks[:, None]
                # Clean reads clean through its own block; noisy reads strictly
                # earlier clean blocks and only its own noisy block.
                allowed = torch.cat(
                    (torch.cat((past | same, torch.zeros_like(past)), 1), torch.cat((past, same), 1)), 0
                )
                scores = scores.masked_fill(~allowed, -torch.inf)
            elif self.block_size is not None:
                pos = torch.arange(x.shape[1], device=x.device) // self.block_size
                scores = scores.masked_fill(pos[None, :] > pos[:, None], -torch.inf)
            if self.key_validity is not None:
                scores = scores.masked_fill(~self.key_validity[:, None, None, :], -torch.inf)
            # An empty causal prefix has zero attention and finite gradients.
            has_key = scores.ne(-torch.inf).any(-1, keepdim=True)
            probs = scores.masked_fill(~has_key, 0.0).softmax(-1) * has_key
            out = F.dropout(probs, self.config.dropout, self.training) @ v.float()
        return out.to(x.dtype)


class MaskedDiffusionLM(nn.Module):
    """Absorbing-mask process with p(mask|t)=t and 1/t weighted token ELBO.

    ``forward(ids, targets=None)`` denoises supplied tokens; with targets it
    computes loss ONLY at supplied masks. ``loss(clean)`` samples corruption.
    Dense MHA/GQA/MQA with RoPE/NoPE are supported; causal-only mixers fail fast.
    """

    def __init__(
        self,
        config: LMConfig,
        mask_token_id: int | None = None,
        *,
        pad_token_id: int | None = None,
    ):
        super().__init__()
        if pad_token_id is None and config.vocab_size == ByteTokenizer.pad_id + 1:
            pad_token_id = ByteTokenizer.pad_id
        if pad_token_id is not None:
            if (
                isinstance(pad_token_id, bool)
                or not isinstance(pad_token_id, int)
                or not 0 <= pad_token_id < config.vocab_size
            ):
                raise ValueError("pad_token_id must be in vocabulary")
        if mask_token_id is None:
            # The configured vocabulary belongs to the tokenizer. Append a
            # diffusion-only symbol so even a fully occupied vocabulary works.
            mask_token_id = config.vocab_size
            config = config.with_updates(vocab_size=config.vocab_size + 1)
        else:
            if (
                isinstance(mask_token_id, bool)
                or not isinstance(mask_token_id, int)
                or not 0 <= mask_token_id < config.vocab_size
            ):
                raise ValueError("mask_token_id must be in vocabulary")
            if pad_token_id is not None and mask_token_id == pad_token_id:
                raise ValueError("mask_token_id cannot equal pad_token_id")
        if any(m not in ("gqa", "mha", "mqa") for m in config.resolved_layer_mixers()):
            raise ValueError("Diffusion requires dense gqa/mha/mqa attention")
        if config.use_softdelta or config.use_xsa or config.learnable_sink:
            raise ValueError("Diffusion attention does not support causal attention modifiers")
        if config.memory_aug != "none" or config.loop_mode == "shift1_fbt":
            raise ValueError("Diffusion does not support causal memory/feedback")
        self.config, self.mask_token_id, self.pad_token_id = config, mask_token_id, pad_token_id
        self.model = build_model(config)
        for block in self.model.blocks:
            old = block.mixer
            if old.pe_type == "alibi":
                raise ValueError("Diffusion requires RoPE or NoPE, not causal ALiBi")
            new = _DiffusionAttention(
                config, old.layer_idx, old.mixer_type, old.pe_type, getattr(self, "block_size", None)
            )
            new.load_state_dict(old.state_dict())
            block.mixer = new

    def _valid_tokens(self, ids):
        valid = ids.ne(-100)
        if self.pad_token_id is not None:
            valid = valid & ids.ne(self.pad_token_id)
        return valid

    def _backbone(self, ids, valid, staircase_length=None):
        mixers = [block.mixer for block in self.model.blocks]
        previous = [(m.key_validity, m.staircase_length) for m in mixers]
        try:
            for mixer in mixers:
                mixer.key_validity = valid
                mixer.staircase_length = staircase_length
            return self.model(ids.masked_fill(~valid, self.mask_token_id))
        finally:
            for mixer, (keys, length) in zip(mixers, previous):
                mixer.key_validity, mixer.staircase_length = keys, length

    def forward(self, input_ids: Tensor, targets: Tensor | None = None, *, t=1.0, corrupted_mask: Tensor | None = None):
        valid = self._valid_tokens(input_ids)
        if targets is not None:
            valid = valid & self._valid_tokens(targets)
        return self._denoise(input_ids, targets, valid, t, corrupted_mask)

    def _denoise(self, input_ids, targets, key_validity, t, corrupted_mask):
        time = _diffusion_time(t, input_ids)
        result = self._backbone(input_ids, key_validity)
        if targets is not None:
            valid = key_validity & self._valid_tokens(targets)
            if corrupted_mask is not None:
                if corrupted_mask.shape != input_ids.shape or corrupted_mask.dtype != torch.bool:
                    raise ValueError("corrupted_mask must be a boolean tensor matching input_ids")
                if not _is_fake(input_ids) and bool(
                    (corrupted_mask & (input_ids.ne(self.mask_token_id) | ~valid)).any()
                ):
                    raise ValueError("corrupted_mask must only mark valid positions holding mask_token_id")
                masked = corrupted_mask & valid
            else:
                masked = input_ids.eq(self.mask_token_id) & valid
            ce = F.cross_entropy(
                result["logits"].float().transpose(1, 2), targets.masked_fill(~valid, -100), reduction="none"
            )
            loss = (ce * masked / time).sum() / valid.sum().clamp_min(1)
            result.update(loss=loss + result["aux_loss"], ce_loss=loss, mask=masked, corrupted_mask=masked)
        return result

    def _corrupt_with_mask(self, clean: Tensor, t=None, *, generator=None):
        if t is None:
            t = 1 - torch.rand((clean.shape[0], 1), device=clean.device, generator=generator)
        time = _diffusion_time(t, clean)
        mask = torch.rand(clean.shape, device=clean.device, generator=generator) < time
        mask &= self._valid_tokens(clean)
        noisy = clean.masked_fill(mask | clean.eq(-100), self.mask_token_id)
        return noisy, time, mask

    def corrupt(self, clean: Tensor, t=None, *, generator=None):
        noisy, time, _ = self._corrupt_with_mask(clean, t, generator=generator)
        return noisy, time

    def loss(self, clean: Tensor, t=None, *, generator=None):
        noisy, time, corrupted_mask = self._corrupt_with_mask(clean, t, generator=generator)
        return self(noisy, clean, t=time, corrupted_mask=corrupted_mask)["loss"]

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, steps=8, temperature=1.0, generator=None):
        """Keep prompt tokens fixed; progressively retain most confident proposals."""
        if steps < 1 or temperature <= 0:
            raise ValueError("steps and temperature must be positive")
        if input_ids is None:
            if shape is None:
                raise ValueError("provide shape=(batch,length) or masked input_ids")
            input_ids = torch.full(shape, self.mask_token_id, dtype=torch.long, device=next(self.parameters()).device)
        tokens = input_ids.clone()
        editable = tokens.eq(self.mask_token_id)
        initial_count = editable.sum(-1)
        was_training = self.training
        self.eval()
        try:
            for step in range(steps):
                logits = self(tokens)["logits"].float() / temperature
                logits[..., self.mask_token_id] = -torch.inf
                if self.pad_token_id is not None:
                    logits[..., self.pad_token_id] = -torch.inf
                probs = logits.softmax(-1)
                proposed = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).reshape_as(tokens)
                confidence = probs.gather(-1, proposed[..., None]).squeeze(-1)
                tokens = torch.where(editable, proposed, tokens)
                confidence = confidence.masked_fill(~editable, torch.inf)
                ranks = confidence.argsort(-1).argsort(-1)
                remaining = (initial_count.float() * (1 - (step + 1) / steps)).floor().long()
                remask = (ranks < remaining[:, None]) & editable
                tokens.masked_fill_(remask, self.mask_token_id)
                editable = remask
            return tokens
        finally:
            self.train(was_training)


class BlockDiffusionLM(MaskedDiffusionLM):
    """Clean causal prefix plus bidirectional diffusion in the current block."""

    def __init__(
        self,
        config: LMConfig,
        block_size: int = 8,
        mask_token_id: int | None = None,
        *,
        pad_token_id: int | None = None,
    ):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        super().__init__(config, mask_token_id, pad_token_id=pad_token_id)

    def loss(self, clean, t=None, *, generator=None, single_pass_staircase: bool = False):
        """Optionally train all blocks in one [clean | noisy] staircase pass.

        The opt-in path shares corruption draws with the per-block reference.
        FP32 eval/dropout-free losses and gradients agree for the supported
        tokenwise backbone. Dense attention still materializes a 2T x 2T mask;
        one forward does not imply lower FLOPs or a fused training kernel.
        """
        if t is not None:
            t = torch.broadcast_to(_diffusion_time(t, clean), clean.shape)
        if single_pass_staircase:
            return self._staircase_loss(clean, t, generator=generator)
        total = next(self.parameters()).new_zeros((), dtype=torch.float32)
        valid = self._valid_tokens(clean)
        count = valid.sum().clamp_min(1)
        for start in range(0, clean.shape[1], self.block_size):
            end = min(start + self.block_size, clean.shape[1])
            block_time = None if t is None else t[:, start:end]
            noisy, time, blk_mask = self._corrupt_with_mask(clean[:, start:end], block_time, generator=generator)
            ids = torch.cat((clean[:, :start].masked_fill(clean[:, :start].eq(-100), self.mask_token_id), noisy), 1)
            targets = clean[:, :end].clone()
            targets[:, :start] = -100
            full_mask = torch.zeros((clean.shape[0], end), dtype=torch.bool, device=clean.device)
            full_mask[:, start:end] = blk_mask
            prefix_time = time if t is None else t[:, :end]
            loss = self._denoise(ids, targets, valid[:, :end], prefix_time, full_mask)["loss"]
            total = total + loss * valid[:, start:end].sum() / count
        return total

    def _staircase_loss(self, clean, t, *, generator):
        cfg = self.config
        # These modules couple sequence positions outside the attention mask:
        # copy heads scan concatenated IDs, Canon convolves across positions,
        # H-Net pools/chunks the sequence, and SPS uses a separate shared cache.
        unsupported = [
            name
            for name in (
                "use_cplm_head",
                "canon_abcd",
                "use_hnet_chunk",
                "use_sps_stream",
                "use_ngram_memory",
                "ar_continuous_hidden",
            )
            if getattr(cfg, name, False)
        ]
        if unsupported:
            raise ValueError("Staircase does not support sequence-coupled modifiers: " + ", ".join(unsupported))
        if (
            cfg.loop_mode != "none"
            or cfg.residual != "prenorm"
            or cfg.ffn not in ("swiglu", "relu2")
            or cfg.use_smear
            or cfg.use_qkvo_rope
        ):
            raise ValueError("Staircase requires a tokenwise prenorm dense backbone without loops or smear")
        if clean.ndim != 2 or clean.shape[1] == 0:
            raise ValueError("clean must have shape [batch, positive length]")
        noisy_parts, times, mask_parts = [], [], []
        for start in range(0, clean.shape[1], self.block_size):
            end = min(start + self.block_size, clean.shape[1])
            block_time = None if t is None else t[:, start:end]
            noisy, time, blk_mask = self._corrupt_with_mask(clean[:, start:end], block_time, generator=generator)
            noisy_parts.append(noisy)
            times.append(torch.broadcast_to(time, noisy.shape))
            mask_parts.append(blk_mask)
        noisy, time = torch.cat(noisy_parts, 1), torch.cat(times, 1)
        ids = torch.cat((clean.masked_fill(clean.eq(-100), self.mask_token_id), noisy), 1)
        valid = self._valid_tokens(clean)
        output = self._backbone(ids, torch.cat((valid, valid), 1), clean.shape[1])
        ce = F.cross_entropy(
            output["logits"][:, clean.shape[1] :].float().transpose(1, 2),
            clean.masked_fill(~valid, -100),
            reduction="none",
        )
        mask = torch.cat(mask_parts, 1) & valid
        if not _is_fake(noisy) and bool((mask & noisy.ne(self.mask_token_id)).any()):
            raise ValueError("corrupted_mask must only mark valid positions holding mask_token_id")
        return (ce * mask / time).sum() / valid.sum().clamp_min(1) + output["aux_loss"]

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, **kwargs):
        if input_ids is None:
            if shape is None:
                raise ValueError("provide shape or input_ids")
            input_ids = torch.full(shape, self.mask_token_id, dtype=torch.long, device=next(self.parameters()).device)
        tokens = input_ids.clone()
        for start in range(0, tokens.shape[1], self.block_size):
            end = min(start + self.block_size, tokens.shape[1])
            tokens[:, :end] = super().sample(input_ids=tokens[:, :end], **kwargs)
        return tokens


class FastDLLMDualCache:
    """Projected-QKV reference for Fast-dLLM (https://arxiv.org/abs/2505.22618).

    Call ``refresh(k, v)`` with full [B,Hkv,T,D] tensors, then ``cached_step``
    with queries and freshly projected KV for an active contiguous region.
    ``mode='prefix'`` reads cached prefix plus active region; ``'dual'`` also
    reads cached suffix. Positions/rotary phases must already be applied.
    Use one instance per attention layer and refresh after model/shape changes.

    This skips outside-region KV updates at the attention interface. Reusing
    bidirectional hidden-state KV after tokens change is an APPROXIMATION.
    Parity is guaranteed only against attention over the same cached tensors;
    ``parity_check`` reports drift against caller-supplied fresh full KV.
    Cost ratios are analytical operation counts, never measured speedups.
    """

    def __init__(self, mode="dual"):
        if mode not in ("prefix", "dual"):
            raise ValueError("mode must be 'prefix' or 'dual'")
        self.mode = mode
        self._k: Tensor | None = None
        self._v: Tensor | None = None

    def clear(self):
        self._k = self._v = None

    @torch.no_grad()
    def refresh(self, k: Tensor, v: Tensor):
        if k.ndim != 4 or v.shape != k.shape or min(k.shape) < 1:
            raise ValueError("k and v must have matching nonempty [B,Hkv,T,D] shapes")
        if k.device != v.device or k.dtype != v.dtype or not k.is_floating_point():
            raise ValueError("k and v must share floating dtype and device")
        self._k, self._v = k.detach().clone(), v.detach().clone()
        return self

    @staticmethod
    def _attention(q, k, v):
        k, v = _expand_heads(k, q.shape[1]), _expand_heads(v, q.shape[1])
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
            return (scores.softmax(-1) @ v.float()).to(q.dtype)

    @torch.no_grad()
    def cached_step(self, q: Tensor, active_k: Tensor, active_v: Tensor, *, start: int):
        """Update the active KV region and return its bidirectional attention.

        q is [B,Hq,A,D], active_k/v are [B,Hkv,A,D]. This inference-only
        primitive performs A x T attention (A x end in prefix mode).
        """
        if self._k is None or self._v is None:
            raise ValueError("refresh full KV before cached_step")
        if q.ndim != 4 or active_k.ndim != 4 or active_v.shape != active_k.shape:
            raise ValueError("q and active KV must be rank four with matching KV shapes")
        end = start + q.shape[-2]
        expected = (*self._k.shape[:2], q.shape[-2], self._k.shape[-1])
        if (
            not isinstance(start, int)
            or start < 0
            or end > self._k.shape[-2]
            or q.shape[-2] < 1
            or active_k.shape != expected
            or q.shape[0] != self._k.shape[0]
            or q.shape[-1] != self._k.shape[-1]
            or q.shape[1] < 1
            or q.shape[1] % self._k.shape[1]
        ):
            raise ValueError("active region or attention head dimensions do not match cache")
        if any(z.device != self._k.device or z.dtype != self._k.dtype for z in (q, active_k, active_v)):
            raise ValueError("queries and updates must share cache device and dtype")
        self._k[:, :, start:end] = active_k
        self._v[:, :, start:end] = active_v
        stop = end if self.mode == "prefix" else self._k.shape[-2]
        return self._attention(q, self._k[:, :, :stop], self._v[:, :, :stop])

    @staticmethod
    def analytical_step_cost(
        sequence_length: int,
        active_length: int,
        *,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        context_length: int | None = None,
    ):
        """QKV-projection + QK/AV FLOPs, excluding refresh/FFN/output overhead.

        Baseline computes all sequence queries; cached computes active queries
        and projects only active KV. For prefix mode pass context_length=end.
        The ratio is an idealized cached-step speedup, not a wall-clock claim.
        """
        context = sequence_length if context_length is None else context_length
        values = (sequence_length, active_length, d_model, n_heads, n_kv_heads, head_dim, context)
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in values):
            raise ValueError("cost dimensions must be positive integers")
        if active_length > context or context > sequence_length or n_heads % n_kv_heads:
            raise ValueError("Require active <= context <= sequence and divisible KV heads")
        projection = 2 * d_model * head_dim * (n_heads + 2 * n_kv_heads)
        full = sequence_length * projection + 4 * n_heads * head_dim * sequence_length**2
        cached = active_length * projection + 4 * n_heads * head_dim * active_length * context
        return {
            "full_step_flops": full,
            "cached_step_flops": cached,
            "idealized_speedup": full / cached,
            "saved_fraction": 1 - cached / full,
            "scope": "analytical QKV and attention only; excludes refresh and other layers",
        }

    @staticmethod
    def confidence_remask(confidence: Tensor, editable: Tensor, *, threshold=0.9):
        """Retain confident proposals; report saved updates vs remasking all.

        This is a threshold mechanism, not an accuracy or independence guarantee.
        No forced-progress fallback is included: all positions may be remasked.
        """
        if (
            confidence.shape != editable.shape
            or editable.dtype != torch.bool
            or confidence.device != editable.device
            or not 0 <= threshold <= 1
            or not torch.isfinite(confidence).all()
            or ((confidence < 0) | (confidence > 1)).any()
        ):
            raise ValueError("Require aligned boolean editable mask and finite probabilities in [0,1]")
        remask = editable & (confidence < threshold)
        total, remaining = int(editable.sum()), int(remask.sum())
        return {
            "remask": remask,
            "retained": editable & ~remask,
            "baseline_token_updates": total,
            "remaining_token_updates": remaining,
            "saved_token_updates": total - remaining,
            "saved_fraction": (total - remaining) / total if total else 0.0,
        }

    @torch.no_grad()
    def parity_check(self, q: Tensor, fresh_k: Tensor, fresh_v: Tensor, *, start: int, atol=1e-4):
        """Nonmutating comparison with fresh attention; stale-cache drift may fail."""
        if (
            self._k is None
            or self._v is None
            or fresh_k.shape != self._k.shape
            or fresh_v.shape != self._v.shape
            or not math.isfinite(atol)
            or atol <= 0
        ):
            raise ValueError("Require initialized matching full KV and positive finite tolerance")
        end = start + q.shape[-2]
        probe = FastDLLMDualCache(self.mode).refresh(self._k, self._v)
        cached = probe.cached_step(q, fresh_k[:, :, start:end], fresh_v[:, :, start:end], start=start)
        stop = end if self.mode == "prefix" else fresh_k.shape[-2]
        reference = self._attention(q, fresh_k[:, :, :stop], fresh_v[:, :, :stop])
        error = float((cached.float() - reference.float()).abs().max())
        return {
            "max_abs_diff": error,
            "passed": error < atol,
            "atol": atol,
            "scope": "projected attention output; not full-model logit parity",
        }


class TiDARDrafter:
    """Diffusion drafting with exact greedy AR verification (two model passes).

    This is a reference composition, not TiDAR's jointly trained single-pass
    structured-mask architecture. Stochastic speculative acceptance is not used.
    """

    def __init__(self, drafter: MaskedDiffusionLM, target):
        self.drafter, self.target = drafter, target

    @torch.no_grad()
    def draft_and_verify(self, prefix: Tensor, num_tokens=4, steps=2):
        if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1 or num_tokens < 1:
            raise ValueError("requires one nonempty prefix and num_tokens >= 1")
        modes = self.drafter.training, self.target.training
        self.drafter.eval()
        self.target.eval()
        try:
            masked = torch.cat((prefix, prefix.new_full((1, num_tokens), self.drafter.mask_token_id)), 1)
            draft = self.drafter.sample(input_ids=masked, steps=steps)[:, prefix.shape[1] :]
            logits = self.target(torch.cat((prefix, draft), 1))["logits"]
            predictions = logits[:, prefix.shape[1] - 1 : prefix.shape[1] + num_tokens].argmax(-1)
            accepted = int((draft == predictions[:, :num_tokens]).long().cumprod(-1).sum())
            output = torch.cat((prefix, draft[:, :accepted], predictions[:, accepted : accepted + 1]), 1)
            return {"tokens": output, "draft_tokens": draft, "accepted_prefix_length": accepted}
        finally:
            self.drafter.train(modes[0])
            self.target.train(modes[1])


def run_dlm_vs_ar_multiepoch(steps=30, epochs=6, seed=42) -> dict:
    """Same data/order/initial weights; report objectives without asserting a winner.

    Validation diffusion masks/times are held fixed across epochs. AR loss is
    token NLL, diffusion loss is a sampled ELBO upper bound, NOT perplexity.
    """
    if steps < 1 or epochs < 1:
        raise ValueError("steps and epochs must be positive")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            cfg = LMConfig(
                vocab_size=17,
                seq_len=12,
                d_model=32,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=16,
                d_ff=64,
                dropout=0.0,
            )
            ar = build_model(cfg)
            mdm, block = MaskedDiffusionLM(cfg, 0), BlockDiffusionLM(cfg, 4, 0)
            mdm.model.load_state_dict(ar.state_dict())
            block.model.load_state_dict(ar.state_dict())

            def dataset(n):
                base = torch.randint(1, 17, (n, 6))
                return torch.cat((base, base.flip(1)), 1)

            train, val = dataset(24), dataset(32)
            models: dict[str, Any] = {"ar": ar, "mdm": mdm, "block_diffusion": block}
            opts = {k: torch.optim.AdamW(m.parameters(), lr=0.003) for k, m in models.items()}
            curves: dict[str, dict[str, list[float]]] = {k: {"train_loss": [], "val_loss": []} for k in models}

            def objective(name, model, batch, generator=None):
                if name == "ar":
                    inputs = torch.cat((torch.zeros_like(batch[:, :1]), batch[:, :-1]), 1)
                    return model(inputs, batch)["loss"]
                return model.loss(batch, generator=generator)

            order = torch.randint(0, len(train), (epochs, steps, 8))
            for epoch in range(epochs):
                for name, model in models.items():
                    model.train()
                    values = []
                    for idx in order[epoch]:
                        opts[name].zero_grad(set_to_none=True)
                        loss = objective(name, model, train[idx])
                        loss.backward()
                        opts[name].step()
                        values.append(float(loss.detach()))
                    model.eval()
                    with torch.no_grad():
                        evaluation = objective(name, model, val, torch.Generator().manual_seed(seed + 1000))
                    curves[name]["train_loss"].append(sum(values) / steps)
                    curves[name]["val_loss"].append(float(evaluation))
            return {
                "seed": seed,
                "epochs": epochs,
                "steps_per_epoch": steps,
                "curves": curves,
                "config_fingerprint": cfg.fingerprint,
                "interpretation": "Toy hypothesis probe; AR NLL and diffusion ELBO are different objectives. No calibrated performance claim.",
                "train_sequences": len(train),
                "val_sequences": len(val),
            }
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def order_mixture_likelihood_comparison(model, seqs):
    """Enumerate all 24 reveal orders for [B,4] masked-model sequences.

    The arithmetic mean of order log-likelihoods is a Jensen lower bound on
    the log probability of the uniform order mixture, not its likelihood.
    Scores use the full model vocabulary, including mask probability; unlike
    sample(), they do not renormalize by suppressing the mask logit.
    """
    import itertools

    if seqs.ndim != 2 or seqs.shape[1] != 4 or not hasattr(model, "mask_token_id"):
        raise ValueError("Require [B,4] sequences and a model with mask_token_id")
    if seqs.eq(model.mask_token_id).any():
        raise ValueError("Clean sequences cannot contain the mask token")
    orders = list(itertools.permutations(range(4)))
    was_training = model.training
    model.eval()
    try:
        values = []
        for order in orders:
            context = torch.full_like(seqs, model.mask_token_id)
            logp = torch.zeros(seqs.shape[0], device=seqs.device)
            for position in order:
                result = model(context)
                logits = result["logits"] if isinstance(result, dict) else result
                logp += logits[:, position].float().log_softmax(-1).gather(-1, seqs[:, position, None]).squeeze(-1)
                context[:, position] = seqs[:, position]
            values.append(logp)
        scores = torch.stack(values, -1)
        mean = scores.mean(-1)
        mixture = scores.logsumexp(-1) - math.log(len(orders))
        return {
            "order_log_probs": scores,
            "mean_log_p_order": mean,
            "log_mixture_likelihood": mixture,
            "jensen_gap": mixture - mean,
            "num_orders": len(orders),
        }
    finally:
        model.train(was_training)


class UniformCategoricalDiffusionLM(MaskedDiffusionLM):
    """Uniform corruption q_t=alpha_t*delta_x0+(1-alpha_t)/V, alpha_t=1-t.

    Uses the same bidirectional backbone as masked diffusion, but all vocabulary
    entries are ordinary tokens. The training objective is denoising CE, not a
    claimed exact variational bound. Sampling uses the categorical posterior.
    """

    def __init__(self, config: LMConfig):
        super().__init__(config, mask_token_id=0)

    def transition_probs(self, clean, t):
        time = _diffusion_time(t, clean, allow_zero=True)
        alpha = 1 - time
        return (
            F.one_hot(clean, self.config.vocab_size).float() * alpha[..., None]
            + time[..., None] / self.config.vocab_size
        )

    def corrupt(self, clean, t=None, *, generator=None):
        if t is None:
            t = torch.rand((clean.shape[0], 1), device=clean.device, generator=generator)
        time = _diffusion_time(t, clean, allow_zero=True)
        replace = torch.rand(clean.shape, device=clean.device, generator=generator) < time
        noise = torch.randint(self.config.vocab_size, clean.shape, device=clean.device, generator=generator)
        return torch.where(replace & self._valid_tokens(clean), noise, clean), time

    def forward(self, input_ids, targets=None, *, t=1.0, corrupted_mask: Tensor | None = None):
        _diffusion_time(t, input_ids, allow_zero=True)
        valid = self._valid_tokens(input_ids)
        if targets is not None:
            valid &= self._valid_tokens(targets)
        result = self._backbone(input_ids, valid)
        if targets is not None:
            ce = F.cross_entropy(
                result["logits"].float().transpose(1, 2), targets.masked_fill(~valid, -100), reduction="none"
            )
            loss = ce.sum() / valid.sum().clamp_min(1)
            result.update(loss=loss + result["aux_loss"], ce_loss=loss)
        return result

    def loss(self, clean: Tensor, t=None, *, generator=None):
        noisy, time = self.corrupt(clean, t, generator=generator)
        return self(noisy, clean, t=time)["loss"]

    @torch.no_grad()
    def sample(self, shape=None, *, input_ids=None, steps=8, temperature=1.0, generator=None):
        """Denoise a uniform initial state; supplied input_ids are the noisy state."""
        if steps < 1 or temperature <= 0 or (shape is None and input_ids is None):
            raise ValueError("Provide shape or noisy input_ids, steps>0, temperature>0")
        tokens = (
            torch.randint(self.config.vocab_size, shape, device=next(self.parameters()).device, generator=generator)
            if input_ids is None
            else input_ids.clone()
        )
        was_training = self.training
        self.eval()
        try:
            vocab = self.config.vocab_size
            for step in range(steps):
                alpha_t, alpha_s = step / steps, (step + 1) / steps
                prediction = (self(tokens)["logits"].float() / temperature).softmax(-1)
                indicator = F.one_hot(tokens, vocab).float()
                denom = alpha_t * indicator + (1 - alpha_t) / vocab
                weighted = prediction / denom
                prior = alpha_s * weighted + (1 - alpha_s) / vocab * weighted.sum(-1, keepdim=True)
                ratio = alpha_t / alpha_s
                posterior = prior * (ratio * indicator + (1 - ratio) / vocab)
                posterior /= posterior.sum(-1, keepdim=True)
                tokens = torch.multinomial(posterior.flatten(0, 1), 1, generator=generator).reshape_as(tokens)
            return tokens
        finally:
            self.train(was_training)


@torch.no_grad()
def frechet_profile_decode(model, input_ids, *, delta=0.25, max_steps=None):
    """Commit the largest sorted profile with L_n-(1-c_n)>delta.

    Fast-dLLM++ (arxiv:2606.02955). If no profile is certified, commits one
    argmax token to ensure progress; that fallback is not a joint certificate.
    """
    if not 0 <= delta < 1 or input_ids.ndim != 2:
        raise ValueError("Require delta in [0,1) and input_ids [B,T]")
    budget = input_ids.shape[1] if max_steps is None else max_steps
    if budget < 0:
        raise ValueError("max_steps must be nonnegative")
    tokens = input_ids.clone()
    was_training = model.training
    model.eval()
    try:
        for _ in range(budget):
            editable = tokens.eq(model.mask_token_id)
            if not editable.any():
                break
            logits = model(tokens)["logits"].float().clone()
            logits[..., model.mask_token_id] = -torch.inf
            confidence, proposals = logits.softmax(-1).max(-1)
            for b in range(tokens.shape[0]):
                positions = editable[b].nonzero().flatten()
                if not positions.numel():
                    continue
                c, order = confidence[b, positions].sort(descending=True, stable=True)
                n = torch.arange(1, c.numel() + 1, device=c.device)
                gap = (c.cumsum(0) - (n - 1)).clamp_min(0) - (1 - c)
                valid = n[gap > delta]
                take = int(valid.max()) if valid.numel() else 1
                chosen = positions[order[:take]]
                tokens[b, chosen] = proposals[b, chosen]
        if tokens.eq(model.mask_token_id).any():
            raise RuntimeError("max_steps exhausted before all masked tokens were committed")
        return tokens
    finally:
        model.train(was_training)
