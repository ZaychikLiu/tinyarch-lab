"""Minimal multimodal prefix-embedding scaffold for ModularLM backbones."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinyarch_lab.losses import compute_lm_loss, output_z_loss
from tinyarch_lab.models.macro.memory import (
    EngramMemory,
    OverEmbeddingMemory,
    PLEStemMemory,
    XGramMemory,
)


class PatchEmbedProjector(nn.Module):
    """Project [B, C, H, W] images into [B, N_vis, d_model] prefix tokens."""

    def __init__(self, in_channels: int = 3, patch_size: int = 4, d_model: int = 32):
        super().__init__()
        if in_channels < 1 or patch_size < 1 or d_model < 1:
            raise ValueError("in_channels, patch_size, and d_model must be positive integers")
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.proj = nn.Conv2d(
            self.in_channels,
            self.d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} image channels, got {images.shape[1]}")
        if images.shape[2] < self.patch_size or images.shape[3] < self.patch_size:
            raise ValueError("Image spatial dimensions must be at least patch_size")
        patches = self.proj(images)
        return patches.flatten(2).transpose(1, 2)


class MultimodalLMWrapper(nn.Module):
    """Concatenate visual prefix tokens before text tokens and run a ModularLM backbone."""

    def __init__(self, model: nn.Module, patch_size: int = 4, in_channels: int = 3):
        super().__init__()
        if not hasattr(model, "config") or not hasattr(model, "token_embedding"):
            raise ValueError("MultimodalLMWrapper requires a ModularLM-compatible backbone")
        self.model = model
        self.config = model.config
        self.vision_proj = PatchEmbedProjector(
            in_channels=in_channels,
            patch_size=patch_size,
            d_model=model.config.d_model,
        )

    def forward(
        self,
        input_ids: Tensor,
        images: Tensor | None = None,
        targets: Tensor | None = None,
        *,
        exec_mode: str | None = None,
        collect_telemetry: bool = False,
    ) -> dict[str, Any]:
        if images is None:
            return cast(
                dict[str, Any],
                self.model(
                    input_ids,
                    targets=targets,
                    exec_mode=exec_mode,
                    collect_telemetry=collect_telemetry,
                ),
            )
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, text_tokens]")
        if images.shape[0] != input_ids.shape[0]:
            raise ValueError("images and input_ids batch sizes must match")

        vis_embeds = self.vision_proj(images)
        n_vis = vis_embeds.shape[1]
        text_embeds = self.model.token_embedding(input_ids)
        if getattr(self.model, "smear_gate", None) is not None:
            shifted = F.pad(text_embeds[:, :-1], (0, 0, 1, 0))
            text_embeds = text_embeds + self.model.smear_gate.sigmoid().to(text_embeds.dtype) * shifted

        vis_embeds = vis_embeds.to(dtype=text_embeds.dtype)
        embedded = torch.cat((vis_embeds, text_embeds), dim=1)
        prefix_ids = torch.zeros((input_ids.shape[0], n_vis), dtype=input_ids.dtype, device=input_ids.device)
        full_ids = torch.cat((prefix_ids, input_ids), dim=1)

        memory_mod = getattr(self.model, "memory", None)
        if memory_mod is not None and not isinstance(memory_mod, PLEStemMemory):
            if isinstance(memory_mod, (EngramMemory, XGramMemory, OverEmbeddingMemory)):
                # Token-ID n-gram memory applies only to text tokens; never look up dummy prefix token 0.
                mem_text = memory_mod(input_ids, embedded[:, n_vis:, :])
                embedded = torch.cat((embedded[:, :n_vis, :], embedded[:, n_vis:, :] + mem_text), dim=1)
            else:
                embedded = embedded + memory_mod(full_ids, embedded)
        v_aug = None
        if getattr(self.model, "value_memory", None) is not None:
            v_aug = F.pad(self.model.value_memory(input_ids), (0, 0, n_vis, 0))

        # Guard token-indexed stem/value embeddings inside backbone layers against dummy prefix IDs.
        hooks = []
        if n_vis > 0:

            def _mask_visual_prefix(_module, _inp, output):
                if isinstance(output, Tensor) and output.ndim >= 3 and output.shape[1] >= n_vis:
                    return torch.cat(
                        (output.new_zeros(output.shape[0], n_vis, *output.shape[2:]), output[:, n_vis:]), dim=1
                    )
                return output

            if isinstance(memory_mod, PLEStemMemory):
                hooks.append(memory_mod.register_forward_hook(_mask_visual_prefix))
            for block in getattr(self.model, "blocks", ()):
                ve = getattr(getattr(block, "mixer", None), "value_embed", None)
                if ve is not None:
                    hooks.append(ve.register_forward_hook(_mask_visual_prefix))

        try:
            if getattr(self.model, "hnet_gate", None) is not None:
                result = self.model._hnet_stack(embedded, full_ids, v_aug, exec_mode, collect_telemetry)
                hidden = result["hidden"]
            elif self.config.loop_mode == "deq":

                def fixed_map(state: Tensor) -> Tensor:
                    nonlocal result
                    result = self.model._stack(
                        embedded + state,
                        full_ids,
                        v_aug,
                        exec_mode,
                        collect_telemetry,
                        single_pass=True,
                    )
                    return result["hidden"].tanh()

                result = {}
                hidden = self.model.loop.solve_fixed_point(fixed_map, torch.zeros_like(embedded))
            elif self.config.loop_mode == "shift1_fbt":
                feedback_inputs: list[Tensor] = []
                outputs: list[Tensor] = []
                top = torch.zeros_like(embedded[:, :1])
                for t in range(full_ids.shape[1]):
                    feedback_inputs.append(embedded[:, t : t + 1] + self.model.loop.W_fb(top))
                    result = self.model._stack(
                        torch.cat(feedback_inputs, dim=1),
                        full_ids[:, : t + 1],
                        v_aug[:, : t + 1] if v_aug is not None else None,
                        exec_mode,
                        collect_telemetry,
                    )
                    top = result["hidden"][:, -1:]
                    outputs.append(top)
                hidden = torch.cat(outputs, dim=1)
            else:
                result = self.model._stack(embedded, full_ids, v_aug, exec_mode, collect_telemetry)
                hidden = result["hidden"]
        finally:
            for hook in hooks:
                hook.remove()

        exit_logits = (
            [self.model._logits(h[:, n_vis:, :], input_ids) for h in result["exits"]]
            if self.config.loop_mode == "ouro" and result.get("exits")
            else []
        )
        text_hidden = (
            result["exits"][-1][:, n_vis:, :]
            if (self.config.loop_mode == "ouro" and result.get("exits"))
            else hidden[:, n_vis:, :]
        )
        logits = exit_logits[-1] if exit_logits else self.model._logits(text_hidden, input_ids)

        ce_loss = None
        token_ce_loss = None
        aux = result["aux"]
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must match text input_ids shape [batch, text_tokens]")
            if self.config.loop_mode == "ouro" and exit_logits:
                per_exit = [
                    compute_lm_loss(
                        exit_logit.float().reshape(-1, self.config.vocab_size),
                        targets.reshape(-1),
                        mode=self.config.lm_loss_mode,
                        alpha=self.config.lm_loss_alpha,
                        reduction="none",
                    ).reshape_as(targets)
                    for exit_logit in exit_logits
                ]
                text_halts = [h[:, n_vis:] for h in result["halts"]]
                weights = (
                    self.model.loop.exit_distribution(text_halts)
                    if self.config.ouro_exit_mode == "survival"
                    else self.model.loop.exit_weights(text_halts)
                )
                losses = torch.stack(per_exit, dim=-1)
                valid = targets.ne(-100)
                token_ce_loss = (weights * losses).sum(-1)
                ce_loss = token_ce_loss.sum() / valid.sum().clamp_min(1)
                entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1)
                aux = aux - self.config.ouro_entropy_weight * (entropy * valid).sum() / valid.sum().clamp_min(1)
            else:
                losses = compute_lm_loss(
                    logits.float().reshape(-1, self.config.vocab_size),
                    targets.reshape(-1),
                    mode=self.config.lm_loss_mode,
                    alpha=self.config.lm_loss_alpha,
                    reduction="sum",
                )
                ce_loss = losses / targets.ne(-100).sum().clamp_min(1)
            mtp_module = getattr(self.model, "mtp_module", None)
            if mtp_module is not None:
                mtp_losses = mtp_module(
                    text_hidden,
                    targets,
                    self.model.token_embedding,
                    self.model.final_norm,
                    self.model.lm_head,
                )
                if mtp_losses:
                    aux = aux + (self.config.mtp_loss_weight / len(mtp_losses)) * sum(mtp_losses)
            else:
                mtp_heads = getattr(self.model, "mtp_heads", ())
                for offset, head in enumerate(mtp_heads, 1):
                    if offset < text_hidden.shape[1]:
                        future = targets[:, offset:]
                        mtp_logits = head(self.model.final_norm(text_hidden[:, :-offset])).float()
                        aux = aux + (self.config.mtp_loss_weight / len(mtp_heads)) * compute_lm_loss(
                            mtp_logits.reshape(-1, self.config.vocab_size),
                            future.reshape(-1),
                            mode=self.config.lm_loss_mode,
                            alpha=self.config.lm_loss_alpha,
                            reduction="sum",
                        ) / future.ne(-100).sum().clamp_min(1)
            z_coef = float(getattr(self.config, "lm_z_loss_coef", 0.0))
            if z_coef > 0:
                aux = aux + z_coef * output_z_loss(logits, targets)

        return {
            "logits": logits,
            "loss": ce_loss + aux if ce_loss is not None else None,
            "ce_loss": ce_loss,
            "token_ce_loss": token_ce_loss,
            "aux_loss": aux,
            "vision_tokens": n_vis,
            "text_tokens": input_ids.shape[1],
            "telemetry": result["telemetry"],
            "hidden_rms": result["rms"],
            "final_states": result["states"],
        }


def run_multimodal_demo(preset: str = "dense_gqa", fast: bool = True, seed: int = 42) -> dict[str, Any]:
    """Run a compact CPU multimodal forward/backward check on a ModularLM preset."""
    from tinyarch_lab.models.registry import build_model, get_preset

    base = get_preset(preset)
    width = 32 if fast else 64
    n_layers = 3 if base.use_hnet_chunk else (2 if fast else 4)
    if base.layer_mixers:
        n_layers = max(n_layers, len(base.layer_mixers))
    if base.loop_mode in ("prc", "fixed_recursive"):
        n_layers = max(n_layers, 4, base.loop_prelude_layers + base.loop_coda_layers + 1)
    if (
        any(x in base.name for x in ("yoco", "attnres_canon_abcd"))
        or base.mixer in ("yoco", "yoco_pp")
        or getattr(base, "kv_share_tail_layers", 0) > 0
        or base.kv_share_mode == "ced"
    ):
        n_layers = max(n_layers, 4)
    if base.residual == "block_attnres":
        n_layers = max(n_layers, base.attnres_blocks)
    if base.moe_dense_prefix_layers > 0:
        n_layers = max(n_layers, base.moe_dense_prefix_layers + 1)
    img_size = 8 if fast else 16
    patch_size = 4
    text_tokens = 8 if fast else 16
    vision_tokens = (img_size // patch_size) ** 2
    total_seq = vision_tokens + text_tokens

    micro_options = {"loop_repeats": 2} if base.loop_mode != "none" else {}
    config = get_preset(
        preset,
        vocab_size=256,
        seq_len=max(total_seq, 16),
        d_model=width,
        n_heads=4,
        n_kv_heads=4 if base.mixer == "mha" else 2,
        head_dim=width // 4,
        d_ff=round(2.75 * width),
        n_layers=n_layers,
        kv_lora_rank=max(8, width // 4),
        q_lora_rank=max(8, width // 2),
        rope_head_dim=min(8, width // 4),
        moe_expert_dim=max(8, width // 2),
        moe_latent_dim=max(8, width // 2),
        engram_dim=max(8, width // 2),
        engram_table_size=128,
        dsa_indexer_dim=8,
        **micro_options,
    )

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = build_model(config)
            wrapper = MultimodalLMWrapper(model, patch_size=patch_size, in_channels=3)
            wrapper.train()
            wrapper.zero_grad(set_to_none=True)

            gen = torch.Generator().manual_seed(seed)
            images = torch.randn(2, 3, img_size, img_size, generator=gen)
            input_ids = torch.randint(0, config.vocab_size, (2, text_tokens), generator=gen)
            targets = torch.randint(0, config.vocab_size, (2, text_tokens), generator=gen)

            out = wrapper(input_ids, images=images, targets=targets)
            loss_tensor = out["loss"]
            if loss_tensor is None:
                raise RuntimeError("Multimodal forward did not produce a training loss")
            loss_tensor.backward()
            loss_val = float(loss_tensor.detach().item())
            grads = [p.grad for p in wrapper.parameters() if p.grad is not None]
            grads_finite = bool(grads) and all(bool(torch.isfinite(g).all().item()) for g in grads)
    finally:
        torch.set_num_threads(threads)

    if not math.isfinite(loss_val) or not grads_finite:
        raise ValueError("Multimodal demo produced non-finite loss or gradients")

    return {
        "schema": "tinyarch-lab-multimodal-demo-v1",
        "tier": "T0",
        "status": "scaffold_verified",
        "preset": preset,
        "pe": config.pe,
        "vision_tokens": vision_tokens,
        "text_tokens": text_tokens,
        "loss": loss_val,
        "grads_finite": grads_finite,
        "note": "Compact CPU multimodal prefix-embedding verification scaffold; not a pretrained VLM benchmark.",
    }


__all__ = ["PatchEmbedProjector", "MultimodalLMWrapper", "run_multimodal_demo"]
