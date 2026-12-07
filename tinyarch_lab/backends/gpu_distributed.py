"""FSDP2 plans and opt-in runtime wiring. Importing this module needs no GPU stack."""

from __future__ import annotations

import importlib
import os
from dataclasses import asdict, dataclass

from .dispatch import resolve_backend


@dataclass(frozen=True)
class FSDP2Plan:
    world_size: int = 1
    local_rank: int = 0
    precision: str = "fp32"
    reshard_after_forward: bool = True
    cpu_offload: bool = False
    backend: str = "cuda_torch"
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    seq_len: int = 128
    meta_init: bool = False

    @property
    def global_batch_tokens(self) -> int:
        return self.world_size * self.micro_batch_size * self.gradient_accumulation_steps * self.seq_len


def validate_fsdp2_plan(plan: FSDP2Plan, config=None, protocol=None) -> dict:
    for field in ("world_size", "micro_batch_size", "gradient_accumulation_steps", "seq_len"):
        value = getattr(plan, field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if not isinstance(plan.meta_init, bool):
        raise ValueError("meta_init must be a boolean")
    if not 0 <= plan.local_rank < plan.world_size:
        raise ValueError("local_rank must lie within world_size")
    if plan.precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32, bf16 or fp16")
    if plan.backend not in ("cuda_torch", "cuda_flash_attn", "cuda_linear_triton"):
        raise ValueError("FSDP2 requires a CUDA backend")
    if config is not None:
        config.validate()
        if config.seq_len != plan.seq_len:
            raise ValueError("plan/config sequence lengths differ")
    if protocol is not None:
        if protocol.seq_len != plan.seq_len or protocol.global_batch_tokens != plan.global_batch_tokens:
            raise ValueError("plan must preserve protocol sequence and global token batch")
        if protocol.precision != plan.precision:
            raise ValueError("plan precision differs from frozen protocol")
        if config is not None and protocol.vocab_size != config.vocab_size:
            raise ValueError("config vocabulary differs from frozen protocol")
    return {
        "valid": True,
        "dry_run": True,
        "plan": asdict(plan),
        "global_batch_tokens": plan.global_batch_tokens,
        "optimizer_after_sharding": True,
        "compile_after_sharding": True,
        "checkpoint_format": "torch.distributed.checkpoint",
    }


def build_fsdp2_plan(config=None, protocol=None, **kwargs) -> FSDP2Plan:
    if config is not None:
        kwargs.setdefault("seq_len", config.seq_len)
    plan = FSDP2Plan(**kwargs)
    validate_fsdp2_plan(plan, config, protocol)
    return plan


def load_optional_runtime(name: str):
    """Return the real runtime module for explicit caller kernel integration."""
    packages = {"triton": "triton", "flash_attn": "flash_attn", "megatron_core": "megatron.core"}
    if name not in packages:
        raise ValueError(f"Unknown runtime {name!r}")
    try:
        return importlib.import_module(packages[name])
    except (ImportError, OSError) as exc:
        raise ImportError(f"Optional runtime {name!r} requires a compatible {packages[name]} installation") from exc


def _reset_materialized_parameters(model) -> None:
    """Initialize parameters and buffers after deferred ``to_empty()`` materialization."""
    import math

    import torch
    import torch.distributed as dist
    from torch import nn

    from ..models.macro.looped import (
        ALFAggregator,
        DeltaDepthHalter,
        FinalLoopMixtureGate,
        LoopResAggregator,
        MoLAAggregator,
    )
    from ..models.macro.memory import CartridgePrefix
    from ..models.macro.moe import ResidualShortConv1d
    from ..models.mixers.modifiers import CanonABCD
    from ..optim.optimizers import _unwrap_weight

    rank = 0
    if dist.is_available() and dist.is_initialized():
        try:
            rank = dist.get_rank()
        except (RuntimeError, ValueError):
            rank = 0
    base_seed = int(torch.initial_seed()) & 0x7FFFFFFF
    fork_devices = [torch.cuda.current_device()] if (torch.cuda.is_available() and torch.cuda.is_initialized()) else []
    draw_idx = 0

    def _is_sharded_dtensor(tensor: torch.Tensor) -> bool:
        if not hasattr(tensor, "placements"):
            return False
        return any(getattr(pl, "is_shard", lambda: False)() for pl in tensor.placements)

    def _next_rank_seed() -> int:
        nonlocal draw_idx
        draw_idx += 1
        return (base_seed + rank * 100003 + draw_idx * 7919) % 2147483647

    def _assign_tensor(target: torch.Tensor, plain: torch.Tensor) -> None:
        local_dev = target.to_local().device if hasattr(target, "to_local") else target.device
        src = plain.to(dtype=target.dtype, device=local_dev)
        if hasattr(target, "device_mesh") and hasattr(target, "placements"):
            from torch.distributed.tensor import distribute_tensor

            dist_tensor = distribute_tensor(src, target.device_mesh, target.placements)
            target.to_local().copy_(dist_tensor.to_local())
        else:
            target.copy_(src)

    def _init_normal(target: torch.Tensor, *, mean: float = 0.0, std: float = 1.0) -> None:
        if rank != 0 and _is_sharded_dtensor(target):
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(_next_rank_seed())
                nn.init.normal_(target, mean=mean, std=std)
        else:
            nn.init.normal_(target, mean=mean, std=std)

    if callable(getattr(model, "reset_parameters", None)):
        if rank != 0 and any(_is_sharded_dtensor(p) for p in model.parameters()):
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(_next_rank_seed())
                model.reset_parameters()
        else:
            model.reset_parameters()
        return

    for module in model.modules():
        if module is not model and callable(getattr(module, "reset_parameters", None)):
            if isinstance(module, nn.Linear) and nn.utils.parametrize.is_parametrized(module, "weight"):
                # reset_parameters would write to the computed view rather than its original.
                weight = _unwrap_weight(module)
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
                if module.bias is not None:
                    bound = 1 / math.sqrt(weight.shape[1])
                    nn.init.uniform_(module.bias, -bound, bound)
                continue
            if rank != 0 and any(_is_sharded_dtensor(p) for p in module.parameters()):
                with torch.random.fork_rng(devices=fork_devices):
                    torch.manual_seed(_next_rank_seed())
                    module.reset_parameters()
            else:
                module.reset_parameters()

    config = getattr(model, "config", None)
    if config is None:
        return

    with torch.no_grad():
        for name in ("smear_gate", "backout", "sps_token"):
            param = getattr(model, name, None)
            if isinstance(param, torch.Tensor):
                param.zero_()

        # Initialize custom mixer and PE parameters that do not expose reset_parameters()
        for module in model.modules():
            if isinstance(module, (LoopResAggregator, ALFAggregator, MoLAAggregator)):
                _init_normal(_unwrap_weight(module.q_proj), std=config.init_std)
                if isinstance(module, MoLAAggregator):
                    _init_normal(_unwrap_weight(module.out_proj), std=config.init_std)
                else:
                    module.query.zero_()
            elif isinstance(module, CartridgePrefix):
                module.state.zero_()
            elif isinstance(module, FinalLoopMixtureGate):
                for proj in module.offset_projs:
                    _init_normal(_unwrap_weight(proj), std=config.init_std)
                _unwrap_weight(module.gate).zero_()
                module.gate.bias.zero_()
            elif isinstance(module, DeltaDepthHalter):
                _unwrap_weight(module.proj).zero_()
                module.proj.bias.zero_()
            if getattr(module, "eigen_lr", None) is not None:
                module.eigen_lr.fill_(0.1)
            if isinstance(module, ResidualShortConv1d):
                module.weight.zero_()
            elif isinstance(module, CanonABCD):
                module.conv.weight.zero_()
                if module.conv.bias is not None:
                    module.conv.bias.zero_()
            for zero_name in (
                "A_log",
                "lower_bound",
                "log_temperature",
                "ridge_log",
                "scale_logits",
                "rebased_beta",
                "rwkv6_u",
                "log_atk_scale",
                "value_mix_logit",
                "sink_bias",
                "loop_bias",
                "loop_logits",
                "depth_bias",
                "shortcut_gate",
                "freq_gate",
                "delta_logit",
                "multimax_slopes",
                "kv_residual_weight",
                "mix_logit",
                "phase_bias",
                "bridge_gate",
                "ellipsoid_theta",
            ):
                p = getattr(module, zero_name, None)
                if isinstance(p, torch.Tensor):
                    p.zero_()
            for one_name in ("mamba_D", "rebased_gamma"):
                p = getattr(module, one_name, None)
                if isinstance(p, torch.Tensor):
                    p.fill_(1.0)
            for eye_name in ("v_to_k", "talking_pre", "talking_post", "clock_readout"):
                p = getattr(module, eye_name, None)
                if isinstance(p, torch.Tensor) and p.ndim >= 2:
                    n = p.shape[-1]
                    local_dev = p.to_local().device if hasattr(p, "to_local") else p.device
                    eye = torch.eye(n, dtype=p.dtype, device=local_dev).expand(tuple(p.shape))
                    _assign_tensor(p, eye)
            transition = getattr(module, "m2rnn_A", None)
            if isinstance(transition, torch.Tensor):
                local_dev = transition.to_local().device if hasattr(transition, "to_local") else transition.device
                eye = torch.eye(transition.shape[-1], dtype=transition.dtype, device=local_dev)
                _assign_tensor(transition, (0.9 * eye).expand(tuple(transition.shape)))
            for rand_name in ("fast_w1", "fast_w2", "slot_keys", "loop_keys"):
                p = getattr(module, rand_name, None)
                if isinstance(p, torch.Tensor):
                    _init_normal(p, std=float(getattr(config, "init_std", 0.02)))
            if getattr(module, "ssmax_scale", None) is not None:
                module.ssmax_scale.fill_(float(getattr(config, "attn_temp_scale", 0.1)))
            if getattr(module, "output_feedback", None) is not None:
                module.output_feedback.fill_(0.02)
            if getattr(module, "rwkv6_mu", None) is not None:
                module.rwkv6_mu.fill_(0.5)
            if getattr(module, "rwkv6_w_base", None) is not None:
                module.rwkv6_w_base.fill_(-0.5)
            if getattr(module, "mamba1_A_log", None) is not None:
                d_state = module.mamba1_A_log.shape[-1]
                local_dev = (
                    module.mamba1_A_log.to_local().device
                    if hasattr(module.mamba1_A_log, "to_local")
                    else module.mamba1_A_log.device
                )
                a_init = torch.arange(1, d_state + 1, dtype=module.mamba1_A_log.dtype, device=local_dev).log()
                _assign_tensor(module.mamba1_A_log, a_init.view(1, -1).expand(tuple(module.mamba1_A_log.shape)))
            if getattr(module, "gka_ridge_logit", None) is not None:
                module.gka_ridge_logit.fill_(math.log(max(float(getattr(config, "gka_ridge_ratio", 0.1)), 1e-4)))
            if getattr(module, "multimax_bounds", None) is not None:
                local_dev = (
                    module.multimax_bounds.to_local().device
                    if hasattr(module.multimax_bounds, "to_local")
                    else module.multimax_bounds.device
                )
                _assign_tensor(
                    module.multimax_bounds,
                    torch.tensor([-1.0, 1.0], dtype=module.multimax_bounds.dtype, device=local_dev),
                )
            if getattr(module, "harmonic_logits", None) is not None:
                local_dev = (
                    module.harmonic_logits.to_local().device
                    if hasattr(module.harmonic_logits, "to_local")
                    else module.harmonic_logits.device
                )
                _assign_tensor(
                    module.harmonic_logits,
                    torch.tensor([2.0, -2.0], dtype=module.harmonic_logits.dtype, device=local_dev),
                )
            if getattr(module, "planes", None) is not None:
                _init_normal(module.planes, std=1.0)
            if getattr(module, "value_embed", None) is not None and isinstance(module.value_embed, nn.Embedding):
                _init_normal(module.value_embed.weight, mean=0.0, std=float(getattr(config, "init_std", 0.02)))

        for block in getattr(model, "blocks", ()):
            if getattr(block, "carving_weights", None) is not None:
                block.carving_weights.fill_(0.95)
            if getattr(block, "x0_lambdas", None) is not None:
                block.x0_lambdas.zero_()
            if getattr(block, "layer_scalar", None) is not None:
                block.layer_scalar.fill_(1.0)
            ffn = getattr(block, "ffn", None)
            if ffn is not None and hasattr(ffn, "num_experts") and hasattr(ffn, "bias"):
                for buf_name in (
                    "bias",
                    "load_counts",
                    "quantile_target",
                    "step_bias",
                    "step_load_counts",
                    "step_quantile_target",
                    "quantile_calls",
                ):
                    buf = getattr(ffn, buf_name, None)
                    if isinstance(buf, torch.Tensor):
                        buf.zero_()
                if getattr(ffn, "sparsity_coef", None) is not None:
                    ffn.sparsity_coef.fill_(float(getattr(config, "moe_aux_loss_coef", 0.0)))
                if getattr(ffn, "tid2eid", None) is not None:
                    dev = ffn.tid2eid.device
                    token = torch.arange(config.vocab_size, device=dev).unsqueeze(-1)
                    slots = torch.arange(ffn.top_k, device=dev).unsqueeze(0)
                    layer_idx = getattr(block, "layer_idx", 0)
                    _assign_tensor(ffn.tid2eid, (token + layer_idx + slots).remainder(ffn.num_experts))

        loop_ctrl = getattr(model, "loop", None)
        if loop_ctrl is not None:
            if getattr(loop_ctrl, "W_fb", None) is not None:
                _unwrap_weight(loop_ctrl.W_fb).zero_()
            if getattr(loop_ctrl, "halt", None) is not None:
                _unwrap_weight(loop_ctrl.halt).zero_()
                loop_ctrl.halt.bias.fill_(-1.0 if loop_ctrl.mode == "mor" else 0.0)
        iter_adaln = getattr(loop_ctrl, "iter_adaln", None) if loop_ctrl is not None else None
        for module in model.modules():
            if isinstance(module, nn.Embedding):
                if iter_adaln is not None and module is iter_adaln:
                    module.weight.zero_()
                else:
                    _init_normal(module.weight, mean=0.0, std=float(config.init_std))
        if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
            if not (getattr(config, "tie_embeddings", False) and not getattr(config, "mup_enabled", False)):
                _init_normal(model.lm_head.weight, std=float(config.init_std))

        if getattr(config, "mup_enabled", False) and hasattr(model, "parameter_groups_by_role"):
            roles = model.parameter_groups_by_role()
            for p in roles["embedding"]:
                _init_normal(p, std=0.25)
            for p in roles["matrix_muon"]:
                if p.ndim == 2:
                    _init_normal(p, std=p.shape[1] ** -0.5)
            for p in roles["lm_head"]:
                _init_normal(p, std=math.sqrt(config.mup_base_width) / config.d_model)

        if getattr(config, "zero_init_residual", False):
            for block in getattr(model, "blocks", ()):
                for name, module in block.named_modules():
                    if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in (
                        "out_proj",
                        "o_proj",
                        "w_down",
                        "down_proj",
                    ):
                        nn.init.zeros_(_unwrap_weight(module))


def apply_fsdp2(
    model,
    plan: FSDP2Plan,
    *,
    dry_run: bool = False,
    block_names=None,
    meta_init: bool | None = None,
):
    """Shard blocks bottom-up and then root; create optimizer and compile only after this call.

    Model-owned FP32 recurrent/rotary/router math remains the model's obligation.
    When ``meta_init`` is False (or ``plan.meta_init`` is False), already-materialized
    parameters are required. When ``meta_init=True``, models initialized on
    ``torch.device("meta")`` are sharded bottom-up, materialized via
    ``model.to_empty(device=device)``, and re-initialized via ``reset_parameters()``.
    This function does not substitute attention kernels.
    """
    if hasattr(model, "_orig_mod"):
        raise ValueError("apply_fsdp2 must be called before torch.compile")
    if meta_init is not None and not isinstance(meta_init, bool):
        raise ValueError("meta_init must be a boolean")
    use_meta = plan.meta_init if meta_init is None else meta_init
    report = validate_fsdp2_plan(plan)
    names = (
        list(block_names)
        if block_names is not None
        else [name for name, _ in model.named_modules() if name.startswith("blocks.") and name.count(".") == 1]
    )
    modules = dict(model.named_modules())
    if len(set(names)) != len(names) or any(not name or name not in modules for name in names):
        raise ValueError("block_names must be distinct, existing non-root modules")
    has_meta = any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers())
    if has_meta and not use_meta:
        raise ValueError("Materialize and initialize model parameters before apply_fsdp2 or enable meta_init=True")
    if dry_run:
        return {
            **report,
            "meta_init": use_meta,
            "has_meta_tensors": has_meta,
            "shard_order": sorted(names, key=lambda x: x.count("."), reverse=True) + ["<root>"],
        }
    resolve_backend(plan.backend, formal=True)
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    try:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    except ImportError:
        try:
            from torch.distributed._composable.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
        except ImportError as exc:
            raise ImportError("FSDP2 requires PyTorch exposing torch.distributed.fsdp.fully_shard") from exc
    local_rank = int(os.environ.get("LOCAL_RANK", plan.local_rank))
    if local_rank != plan.local_rank or local_rank >= torch.cuda.device_count():
        raise ValueError("plan local_rank must match LOCAL_RANK and an available CUDA device")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        if int(os.environ.get("WORLD_SIZE", "0")) != plan.world_size:
            raise ValueError("Launch with torchrun WORLD_SIZE matching the plan")
        dist.init_process_group("nccl")
    if dist.get_world_size() != plan.world_size:
        raise ValueError("initialized process group world size differs from plan")
    mesh = init_device_mesh("cuda", (plan.world_size,), mesh_dim_names=("fsdp",))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[plan.precision]
    kwargs = {
        "mesh": mesh,
        "reshard_after_forward": plan.reshard_after_forward,
        "mp_policy": MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
    }
    if plan.cpu_offload:
        kwargs["offload_policy"] = CPUOffloadPolicy()
    from ..optim.optimizers import _infer_roles_from_named_parameters

    roles = (
        model.parameter_groups_by_role()
        if hasattr(model, "parameter_groups_by_role")
        else _infer_roles_from_named_parameters(model)
    )
    by_id = {id(p): role for role, params in roles.items() for p in params}
    parameter_metadata = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        role = by_id.get(id(p))
        # MuonH distinguishes untagged stacked experts from explicitly protected gates.
        if role == "gate_1d" and p.ndim == 3 and getattr(p, "_tinyarch_role", None) is None:
            role = None
        parameter_metadata[name] = (
            role,
            getattr(p, "_tinyarch_allow_wd", False),
            getattr(p, "_tinyarch_role_sub", None),
        )

    def restore_roles():
        for name, p in model.named_parameters(remove_duplicate=False):
            role, allow_wd, subrole = parameter_metadata[name]
            if role is not None:
                p._tinyarch_role = role
            if allow_wd:
                p._tinyarch_allow_wd = True
            if subrole is not None:
                p._tinyarch_role_sub = subrole

    for name in sorted(names, key=lambda x: x.count("."), reverse=True):
        fully_shard(modules[name], **kwargs)
    fully_shard(model, **kwargs)
    if has_meta:
        target_device = torch.device("cuda", local_rank)
        # to_empty may allocate separate Parameters for shared registrations.
        aliases: dict[int, list[str]] = {}
        for name, param in model.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(param), []).append(name)
        model.to_empty(device=target_device)
        for names_for_param in aliases.values():
            if len(names_for_param) > 1:
                shared = model.get_parameter(names_for_param[0])
                for alias in names_for_param[1:]:
                    owner, _, key = alias.rpartition(".")
                    setattr(model.get_submodule(owner), key, shared)
        restore_roles()
        _reset_materialized_parameters(model)
        if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
            raise RuntimeError("Meta tensors remain after FSDP2 materialization")
    else:
        restore_roles()
    return model
