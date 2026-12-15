"""CPU-validatable TorchXLA plans using 2D ('data', 'fsdp') SPMD mesh axes.

Pallas is opt-in kernel integration, not a substitute PyTorch execution device.
Runtime integrations import XLA lazily so CPU plans work without it.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from pathlib import Path
from typing import Any

_ACTIVE_TPU_MESH: Any = None


def get_active_tpu_mesh() -> Any:
    """Return the active TorchXLA SPMD mesh created by `initialize_tpu`, if any."""
    return _ACTIVE_TPU_MESH


@dataclass(frozen=True)
class TPUPlan:
    num_devices: int = 1
    data_parallel: int = 1
    fsdp_parallel: int = 1
    global_batch_size: int = 1
    seq_len: int = 128
    precision: str = "fp32"
    kernel: str = "torch_xla"
    gradient_accumulation_steps: int = 1

    @property
    def mesh_shape(self) -> tuple[int, int]:
        return self.data_parallel, self.fsdp_parallel

    @property
    def global_batch_tokens(self) -> int:
        return self.global_batch_size * self.seq_len * self.gradient_accumulation_steps


def validate_tpu_plan(plan: TPUPlan, config=None, protocol=None) -> dict:
    for name in (
        "num_devices",
        "data_parallel",
        "fsdp_parallel",
        "global_batch_size",
        "seq_len",
        "gradient_accumulation_steps",
    ):
        value = getattr(plan, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if math.prod(plan.mesh_shape) != plan.num_devices:
        raise ValueError("data_parallel * fsdp_parallel must equal num_devices")
    if plan.global_batch_size % plan.num_devices:
        raise ValueError("global_batch_size must divide evenly across all mesh devices")
    if plan.precision not in ("fp32", "bf16"):
        raise ValueError("TPU precision must be fp32 or bf16")
    if plan.kernel not in ("torch_xla", "pallas"):
        raise ValueError("kernel must be torch_xla or pallas")
    if config is not None:
        config.validate()
        if config.seq_len != plan.seq_len:
            raise ValueError("config and TPU plan sequence lengths differ")
        if config.precision_sim != plan.precision:
            raise ValueError("config precision_sim and TPU plan precision differ")
    if protocol is not None:
        if protocol.seq_len != plan.seq_len or protocol.global_batch_tokens != plan.global_batch_tokens:
            raise ValueError("TPU plan changes frozen protocol token batch or sequence length")
        if protocol.precision != plan.precision:
            raise ValueError("TPU precision differs from frozen protocol")
        if config is not None and protocol.vocab_size != config.vocab_size:
            raise ValueError("config vocabulary differs from frozen protocol")
    return {
        "valid": True,
        "dry_run": True,
        "plan": asdict(plan),
        "mesh_shape": plan.mesh_shape,
        "mesh_axes": ("data", "fsdp"),
        "batch_partition_spec": (("data", "fsdp"), None),
        "global_batch_tokens": plan.global_batch_tokens,
        "loss_dtype": "fp32",
        "state_dtype": "fp32",
    }


def build_tpu_plan(config=None, protocol=None, **kwargs) -> TPUPlan:
    if config is not None:
        kwargs.setdefault("seq_len", config.seq_len)
        kwargs.setdefault("precision", config.precision_sim)
    plan = TPUPlan(**kwargs)
    validate_tpu_plan(plan, config, protocol)
    return plan


def batch_sharding_spec(ndim: int = 2) -> tuple:
    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim < 1:
        raise ValueError("a batch tensor must have at least one dimension")
    return (("data", "fsdp"),) + (None,) * (ndim - 1)


def parameter_sharding_spec(shape, plan: TPUPlan) -> tuple:
    """Replicate vectors; prefer dimension zero then one for matrix FSDP."""
    validate_tpu_plan(plan)
    dims = tuple(shape)
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in dims):
        raise ValueError("shape dimensions must be nonnegative integers")
    spec: list[str | None] = [None] * len(dims)
    if len(dims) >= 2 and plan.fsdp_parallel > 1:
        for dim in (0, 1):
            if dims[dim] > 0 and dims[dim] % plan.fsdp_parallel == 0:
                spec[dim] = "fsdp"
                break
    return tuple(spec)


def audit_tpu_sharding_bytes(model, runtime: dict) -> dict:
    """Count logical parameter bytes by live XLA placement or planned placement."""
    plan = runtime["plan"]
    if isinstance(plan, dict):
        plan = TPUPlan(**plan)
    live_spec = None
    if runtime.get("dry_run") is False:
        try:
            tx = importlib.import_module("torch_xla")
            live_spec = getattr(getattr(tx, "_XLAC", None), "_get_xla_sharding_spec", None)
        except (ImportError, OSError):
            pass
    total_bytes = sharded_bytes = 0
    unsharded_names = []
    # named_parameters removes duplicate identities, including tied weights.
    for name, param in model.named_parameters():
        spec = None
        if live_spec is not None and param.device.type == "xla":
            try:
                spec = live_spec(param)
            except (RuntimeError, TypeError):
                pass
        if isinstance(spec, str):
            # OpSharding tile dimensions can end with a replication subgroup.
            # The preceding dimensions correspond to the parameter axes.
            tile = re.search(r"devices=\[([\d,\s]+)\]", spec)
            dims = tile.group(1).split(",")[: param.ndim] if tile else ()
            sharded = any(int(dim) > 1 for dim in dims)
        else:
            if spec is None:
                spec = parameter_sharding_spec(tuple(param.shape), plan)
            sharded = any(bool(axis) for axis in spec)
        numel = param.numel()
        size = numel * param.element_size()
        total_bytes += size
        if sharded:
            sharded_bytes += size
        elif plan.fsdp_parallel > 1 and param.ndim >= 2 and numel >= 1024:
            unsharded_names.append(name)
    return {
        "total_param_bytes": total_bytes,
        "sharded_param_bytes": sharded_bytes,
        "replicated_param_bytes": total_bytes - sharded_bytes,
        "sharded_fraction": sharded_bytes / total_bytes if total_bytes else 0.0,
        "unsharded_matrix_names": unsharded_names,
        "fsdp_verified": plan.fsdp_parallel == 1 or sharded_bytes > 0,
    }


# Per-chip BF16 FLOP/s, HBM and ICI bytes/s, and the mesh coefficients.
_TPU_ROOFLINE_SPECS = {
    "v6e": (918e12, 1600e9, 400e9, 2.0, 2.0),
    "v5e": (197e12, 819e9, 400e9, 2.0, 2.0),
    "v5p": (459e12, 2765e9, 900e9, 2.0, 2.0),
}


def compute_tpu_roofline_summary(
    config,
    plan: TPUPlan,
    *,
    chip_type: str = "v6e",
    step_time_sec: float | None = None,
    step_flops: float | None = None,
) -> dict:
    """Estimate TPU limits and, given a measured step time, BF16-peak MFU."""
    chip = chip_type.strip().lower().split("-", 1)[0]
    if chip not in _TPU_ROOFLINE_SPECS:
        raise ValueError("tpu-chip-type must be v6e, v5e or v5p, optionally with a slice suffix")
    flops, hbm_bw, ici_bw, m_x, m_y = _TPU_ROOFLINE_SPECS[chip]
    d_ff = config.d_ff
    theory_time = (
        step_flops / (flops * plan.num_devices)
        if step_flops is not None and math.isfinite(step_flops) and step_flops >= 0
        else None
    )
    achieved_mfu = (
        theory_time / step_time_sec
        if theory_time and step_time_sec is not None and math.isfinite(step_time_sec) and step_time_sec > 0
        else None
    )
    return {
        "chip_type": chip,
        "bf16_flops": flops,
        "hbm_bw": hbm_bw,
        "ici_bw": ici_bw,
        "m_x": m_x,
        "m_y": m_y,
        "per_chip_batch_tokens": plan.global_batch_tokens / plan.num_devices,
        "hbm_critical_batch": flops / hbm_bw,
        "fsdp_critical_batch": flops / (m_x * ici_bw),
        "tp_ceiling": m_y * d_ff * ici_bw / flops,
        "x_opt_fsdp": math.sqrt((plan.global_batch_tokens / max(1, d_ff)) * (m_x / m_y) * plan.num_devices),
        "theory_matmul_sec": theory_time,
        "achieved_mfu": achieved_mfu,
    }


def collect_xla_metrics() -> dict:
    """Read process-wide XLA counters and cumulative timings in milliseconds."""
    result = {
        "available": False,
        "compile_count": 0,
        "compile_time_ms": 0.0,
        "execute_count": 0,
        "execute_time_ms": 0.0,
        "cached_compile_count": 0,
        "transfer_to_device_ms": 0.0,
    }
    try:
        metrics = importlib.import_module("torch_xla.debug.metrics")
        names = set(metrics.metric_names())
    except (ImportError, OSError, RuntimeError, AttributeError):
        return result

    def timed(name):
        if name in names:
            try:
                data = metrics.metric_data(name)
                if data is not None:
                    return int(data[0]), float(data[1]) / 1e6
            except (RuntimeError, AttributeError):
                pass
        return 0, 0.0

    def counter(name):
        try:
            return int(metrics.counter_value(name) or 0)
        except (RuntimeError, AttributeError):
            return 0

    compile_count, compile_ms = timed("CompileTime")
    execute_count, execute_ms = timed("ExecuteTime")
    replicated_count, replicated_ms = timed("ExecuteReplicatedTime")
    result.update(
        available=True,
        compile_count=compile_count or counter("UncachedCompile"),
        compile_time_ms=compile_ms,
        execute_count=(execute_count + replicated_count) or counter("Execute"),
        execute_time_ms=execute_ms + replicated_ms,
        cached_compile_count=counter("CachedCompile"),
        transfer_to_device_ms=timed("TransferToDeviceTime")[1],
    )
    return result


class _CheckpointWrapper:
    """Adapt a block's forward callable without adding a child module."""

    def __init__(self, block, xla_checkpoint):
        self.block = block
        self.original = block.forward
        self.xla_checkpoint = xla_checkpoint

    def __call__(self, *args, **kwargs):
        import torch
        from torch.utils import _pytree
        from torch.utils.checkpoint import checkpoint

        if not self.block.training or not torch.is_grad_enabled():
            return self.original(*args, **kwargs)
        if self.xla_checkpoint is None:
            # Passing kwargs as an input also covers forward parameters named
            # like the checkpoint API's options.
            return checkpoint(
                lambda a, kw: self.original(*a, **kw),
                args,
                kwargs,
                use_reentrant=False,
            )

        flat_inputs, input_spec = _pytree.tree_flatten((args, kwargs))
        if not any(torch.is_tensor(arg) and arg.requires_grad for arg in flat_inputs):
            # Reentrant checkpoint requires a differentiable input. Keep
            # parameter gradients for blocks reached through detached states.
            return self.original(*args, **kwargs)
        output_spec = None
        output_leaves: list[Any] | None = None
        tensor_positions: list[int] | None = None

        def run(*flat_args):
            nonlocal output_spec, output_leaves, tensor_positions
            call_args, call_kwargs = _pytree.tree_unflatten(flat_args, input_spec)
            if output_spec is not None:
                leaves, _ = _pytree.tree_flatten(self.original(*call_args, **call_kwargs))
                return tuple(leaves[i] for i in tensor_positions)
            # Stateful training forwards, such as MoE routing, may gate updates
            # on grad mode. Build a transient graph and release it at this boundary.
            with torch.enable_grad():
                leaves, output_spec = _pytree.tree_flatten(self.original(*call_args, **call_kwargs))
            tensor_positions = [i for i, leaf in enumerate(leaves) if torch.is_tensor(leaf) and leaf.requires_grad]
            tensor_outputs = tuple(leaves[i].detach() for i in tensor_positions)
            for i in tensor_positions:
                leaves[i] = None
            output_leaves = leaves
            return tensor_outputs

        tensor_outputs = self.xla_checkpoint(run, *flat_inputs)
        leaves, output_leaves = output_leaves, None
        if leaves is None or tensor_positions is None or output_spec is None:
            raise RuntimeError("XLA checkpoint forward did not capture output metadata")
        for i, tensor in zip(tensor_positions, tensor_outputs):
            leaves[i] = tensor
        return _pytree.tree_unflatten(leaves, output_spec)


def apply_tpu_activation_checkpointing(
    model,
    *,
    enabled: bool = True,
    use_xla_checkpoint: bool = True,
) -> dict:
    """Checkpoint training forwards in place and preserve the state-dict layout."""
    from torch import nn

    blocks = getattr(model, "blocks", None)
    if not enabled or not isinstance(blocks, nn.ModuleList) or not blocks:
        return {"enabled": False, "wrapped_blocks": 0, "backend": "none"}
    xla_checkpoint = None
    if use_xla_checkpoint and any(p.device.type == "xla" for p in model.parameters()):
        try:
            xla_checkpoint = importlib.import_module("torch_xla.utils.checkpoint").checkpoint
        except (ImportError, OSError, AttributeError):
            pass

    backends = set()
    wrapped = 0
    for block in blocks:
        if not hasattr(block, "_tinyarch_orig_forward"):
            wrapper = _CheckpointWrapper(block, xla_checkpoint)
            block._tinyarch_orig_forward = block.forward
            block.forward = wraps(block.forward, updated=())(wrapper)
            block._tinyarch_checkpoint_backend = "xla" if xla_checkpoint is not None else "torch"
            wrapped += 1
        backends.add(block._tinyarch_checkpoint_backend)
    return {"enabled": True, "wrapped_blocks": wrapped, "backend": "+".join(sorted(backends))}


def unwrap_tpu_activation_checkpointing(model) -> int:
    """Restore the original block forwards, returning the number restored."""
    restored = 0
    for block in getattr(model, "blocks", None) or ():
        if hasattr(block, "_tinyarch_orig_forward"):
            block.forward = block._tinyarch_orig_forward
            del block._tinyarch_orig_forward
            del block._tinyarch_checkpoint_backend
            restored += 1
    return restored


@contextmanager
def tpu_profiler_context(profile_dir: str | Path | None, *, port: int = 9012):
    """Capture an optional XLA trace and always write a metrics report on exit."""
    if profile_dir is None:
        yield
        return

    directory = Path(profile_dir)
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    profiler = None
    server = None
    tracing = False
    try:
        profiler = importlib.import_module("torch_xla.debug.profiler")
    except (ImportError, OSError):
        pass
    if profiler is not None:
        try:
            server = profiler.start_server(port)
        except (AttributeError, RuntimeError, OSError) as exc:
            logger.warning("XLA profiler server unavailable: %s", exc)
        try:
            profiler.start_trace(str(directory))
            tracing = True
        except (AttributeError, RuntimeError, OSError) as exc:
            logger.warning("XLA profiler trace unavailable: %s", exc)
    try:
        yield
    finally:
        if tracing and profiler is not None:
            try:
                profiler.stop_trace()
            except (AttributeError, RuntimeError, OSError) as exc:
                logger.warning("Could not stop XLA profiler trace: %s", exc)
        del server
        try:
            metrics = importlib.import_module("torch_xla.debug.metrics")
            report = metrics.metrics_report()
        except (ImportError, AttributeError, RuntimeError, OSError):
            report = json.dumps(collect_xla_metrics(), indent=2)
        (directory / "xla_metrics_report.txt").write_text(report, encoding="utf-8")


def initialize_tpu(plan: TPUPlan, *, dry_run: bool = False) -> dict:
    report = validate_tpu_plan(plan)
    if dry_run:
        return report
    try:
        xr = importlib.import_module("torch_xla.runtime")
        xs = importlib.import_module("torch_xla.distributed.spmd")
        xm = importlib.import_module("torch_xla.core.xla_model")
    except (ImportError, OSError) as exc:
        raise ImportError("TPU execution requires a compatible torch_xla installation") from exc
    # Must precede XLA device/tensor creation and runtime device enumeration.
    is_spmd = getattr(xr, "is_spmd", None)
    if callable(is_spmd):
        if not is_spmd():
            xr.use_spmd()
        if not is_spmd():
            raise RuntimeError("TorchXLA SPMD mode could not be enabled after runtime initialization")
    elif callable(getattr(xr, "use_spmd", None)):
        xr.use_spmd()
    if xr.device_type() != "TPU":
        raise RuntimeError("tpu_xla requested but TorchXLA runtime is not TPU")
    count = xr.global_runtime_device_count()
    if count != plan.num_devices:
        raise RuntimeError(f"TPU plan expects {plan.num_devices} devices, runtime reports {count}")
    import numpy as np

    global _ACTIVE_TPU_MESH
    mesh = xs.Mesh(np.arange(count), plan.mesh_shape, ("data", "fsdp"))
    _ACTIVE_TPU_MESH = mesh
    pallas = None
    if plan.kernel == "pallas":
        try:
            pallas = {
                "pallas": importlib.import_module("jax.experimental.pallas"),
                "xla_bridge": importlib.import_module("torch_xla.experimental.custom_kernel"),
            }
        except (ImportError, OSError) as exc:
            raise ImportError("Pallas requires JAX Pallas and TorchXLA custom_kernel integration") from exc
    return {
        "plan": plan,
        "device": xm.xla_device(),
        "mesh": mesh,
        "sharding": xs,
        "xla_model": xm,
        "xla_runtime": xr,
        "pallas": pallas,
        "dry_run": False,
    }


def _move_parameter_safe(param, dev):
    """Relocate an nn.Parameter to ``dev``, avoiding incompatible cross-backend set_data."""
    import torch

    if param.device == dev:
        return param
    with torch.no_grad():
        moved = param.detach().to(dev)
    if torch._has_compatible_shallow_copy_type(param, moved):
        param.data = moved
        out_param = param
    else:
        out_param = torch.nn.Parameter(moved, requires_grad=param.requires_grad)
        for k, v in getattr(param, "__dict__", {}).items():
            if k not in out_param.__dict__:
                out_param.__dict__[k] = v
    if param.grad is not None and param.grad.device != dev:
        with torch.no_grad():
            grad_moved = param.grad.detach().to(dev)
        if torch._has_compatible_shallow_copy_type(param.grad, grad_moved):
            param.grad.data = grad_moved
        else:
            out_param.grad = grad_moved.requires_grad_(param.grad.requires_grad)
    return out_param


def _move_module_to_device(model, dev) -> dict[int, object]:
    """Move all model parameters/buffers to ``dev``, preserving weight tying and custom metadata."""
    seen_params: dict[int, object] = {}
    seen_buffers: dict[int, object] = {}
    param_remap: dict[int, object] = {}
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            pid = id(param)
            if pid not in seen_params:
                moved_param = _move_parameter_safe(param, dev)
                seen_params[pid] = moved_param
                if moved_param is not param:
                    param_remap[pid] = moved_param
            module._parameters[name] = seen_params[pid]
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None:
                bid = id(buf)
                if bid not in seen_buffers:
                    seen_buffers[bid] = buf if buf.device == dev else buf.to(dev)
                module._buffers[buf_name] = seen_buffers[bid]
    return param_remap


def shard_tensor(tensor, runtime: dict, *, is_batch: bool = False):
    """Move a tensor and immediately annotate GSPMD (preserving compatible Param identity)."""
    if runtime.get("dry_run"):
        raise ValueError("shard_tensor requires an activated TPU runtime")
    plan = runtime["plan"]
    spec = batch_sharding_spec(tensor.ndim) if is_batch else parameter_sharding_spec(tensor.shape, plan)
    if is_batch and tensor.shape[0] % plan.num_devices:
        raise ValueError("batch dimension must divide across the TPU mesh")
    import torch

    if isinstance(tensor, torch.nn.Parameter):
        moved_param = _move_parameter_safe(tensor, runtime["device"])
        if moved_param.numel() > 0:
            runtime["sharding"].mark_sharding(moved_param, runtime["mesh"], spec)
        return moved_param
    moved = tensor if tensor.device == runtime["device"] else tensor.to(runtime["device"])
    if moved.numel() > 0:
        runtime["sharding"].mark_sharding(moved, runtime["mesh"], spec)
    return moved


def shard_model(model, runtime: dict):
    """Move and GSPMD-shard all model parameters and registered buffers."""
    if runtime.get("dry_run"):
        raise ValueError("shard_model requires an activated TPU runtime")
    _move_module_to_device(model, runtime["device"])
    seen: set[int] = set()
    for parameter in model.parameters():
        if id(parameter) not in seen:
            seen.add(id(parameter))
            shard_tensor(parameter, runtime)
    for buf in model.buffers():
        if id(buf) not in seen:
            seen.add(id(buf))
            shard_tensor(buf, runtime)
    return model


def mark_step(runtime: dict) -> None:
    """Flush the current XLA trace step on an activated TPU runtime."""
    if runtime.get("dry_run"):
        raise ValueError("mark_step requires an activated TPU runtime")
    xm = runtime.get("xla_model")
    if xm is not None and callable(getattr(xm, "mark_step", None)):
        xm.mark_step()
        return
    tx = importlib.import_module("torch_xla")
    sync = getattr(tx, "sync", None)
    if callable(sync):
        sync()


def process_index(runtime: dict | None = None) -> int:
    """Return the TorchXLA host process index safely (0 when inactive or unavailable)."""
    if runtime is not None and runtime.get("dry_run"):
        return 0
    xr = None if runtime is None else runtime.get("xla_runtime")
    if xr is None:
        try:
            xr = importlib.import_module("torch_xla.runtime")
        except (ImportError, OSError):
            xr = None
    if xr is not None:
        fn = getattr(xr, "process_index", None)
        if callable(fn):
            return int(fn())
    if runtime is not None:
        xm = runtime.get("xla_model")
        get_ordinal = None if xm is None else getattr(xm, "get_ordinal", None)
        if callable(get_ordinal):
            return int(get_ordinal())
    return 0


def optimizer_step(optimizer, runtime: dict) -> None:
    """Commit one SPMD step after caller's FP32 loss and backward pass.

    XLA's SPMD compiler inserts collectives; do not additionally invoke the
    replicated-mode xm.optimizer_step gradient reduction path.
    """
    if runtime.get("dry_run"):
        raise ValueError("optimizer_step requires an activated TPU runtime")
    optimizer.step()
    mark_step(runtime)
