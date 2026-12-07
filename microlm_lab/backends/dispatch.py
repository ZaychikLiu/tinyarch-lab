"""Explicit, lazy runtime backend selection; package presence is not readiness."""

from __future__ import annotations

import importlib
import importlib.util
import os
import warnings
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    device_type: str
    available: bool = False
    distributed: bool = False
    varlen: bool = False
    optional_packages: tuple[str, ...] = ()
    reason: str = "not probed"
    requested: str = ""
    fallback_from: str | None = None


BACKEND_TABLE = {
    "reference_cpu": BackendCapabilities("reference_cpu", "cpu"),
    "mps": BackendCapabilities("mps", "mps"),
    "cuda_torch": BackendCapabilities("cuda_torch", "cuda", distributed=True),
    "cuda_flash_attn": BackendCapabilities(
        "cuda_flash_attn", "cuda", distributed=True, varlen=True, optional_packages=("flash_attn",)
    ),
    "cuda_linear_triton": BackendCapabilities(
        "cuda_linear_triton", "cuda", distributed=True, varlen=True, optional_packages=("triton",)
    ),
    "tpu_xla": BackendCapabilities("tpu_xla", "xla", distributed=True, optional_packages=("torch_xla",)),
}


def package_available(name: str) -> bool:
    """Check discovery only, without importing a potentially heavy package."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def probe_backend(name: str) -> BackendCapabilities:
    if name not in BACKEND_TABLE:
        raise ValueError(f"Unknown backend {name!r}; choose {tuple(BACKEND_TABLE)}")
    capability = BACKEND_TABLE[name]
    try:
        import torch

        if capability.device_type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device unavailable")
        if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS device unavailable")
        for package in capability.optional_packages:
            if not package_available(package):
                raise ImportError(f"optional package {package!r} is absent")
            importlib.import_module(package)  # Also detect ABI / driver import errors.
        if name == "cuda_linear_triton":
            linear_ops = "fl" + "a" + ".ops"
            if not package_available(linear_ops):
                raise ImportError("optional linear Triton ops package is absent")
            importlib.import_module(linear_ops)
        if name == "tpu_xla":
            pjrt = os.environ.get("PJRT_DEVICE", "").strip().upper()
            if pjrt and pjrt != "TPU":
                raise RuntimeError(f"TorchXLA PJRT_DEVICE is {pjrt!r}, not TPU")
            xr = importlib.import_module("torch_xla.runtime")
            is_spmd = getattr(xr, "is_spmd", None)
            if callable(getattr(xr, "use_spmd", None)) and not (callable(is_spmd) and is_spmd()):
                xr.use_spmd()
            if callable(is_spmd) and not is_spmd():
                raise RuntimeError("TorchXLA runtime initialized without SPMD mode")
            if xr.device_type() != "TPU" or xr.global_runtime_device_count() < 1:
                raise RuntimeError("TorchXLA has no TPU runtime devices")
        return replace(capability, available=True, reason="runtime probe passed")
    except Exception as exc:
        return replace(capability, available=False, reason=f"{type(exc).__name__}: {exc}")


def resolve_backend(requested: str = "auto", formal: bool = False) -> BackendCapabilities:
    """Resolve hardware readiness, not model kernel compatibility or dispatch.

    Explicit unavailable backends raise in formal mode. Exploratory fallback is
    recorded and warned; callers must still wire the selected kernel into models.
    """
    name = {"reference": "reference_cpu", "cpu": "reference_cpu", "cuda": "cuda_torch"}.get(requested, requested)
    if name != "auto":
        result = probe_backend(name)
        if result.available:
            return replace(result, requested=requested)
        if formal:
            raise RuntimeError(f"Required backend {requested!r} unavailable: {result.reason}")
        warnings.warn(
            f"Backend {requested!r} unavailable ({result.reason}); using reference_cpu", RuntimeWarning, stacklevel=2
        )
        fallback = probe_backend("reference_cpu")
        if not fallback.available:
            raise RuntimeError(fallback.reason)
        return replace(fallback, requested=requested, fallback_from=requested)
    # Auto never selects an optional model kernel merely because it is installed.
    for candidate in ("cuda_torch", "mps", "reference_cpu"):
        result = probe_backend(candidate)
        if result.available:
            return replace(result, requested=requested)
    raise RuntimeError("No usable PyTorch backend")


def _collect_tensor_leaves(value) -> list:
    import torch

    leaves = []
    if isinstance(value, torch.Tensor):
        leaves.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            leaves.extend(_collect_tensor_leaves(v))
    elif isinstance(value, (tuple, list)):
        for v in value:
            leaves.extend(_collect_tensor_leaves(v))
    return leaves


def _exact_tensor_equal(left, right) -> bool:
    import torch

    if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
        return False
    if left.numel() == 0:
        return True
    return bool(
        torch.equal(
            left.detach().contiguous().reshape(-1).view(torch.uint8),
            right.detach().contiguous().reshape(-1).view(torch.uint8),
        )
    )


def _clone_case(value, memo, *, force_float_grad: bool = False, cast_fp32: bool = False):
    import copy

    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    if isinstance(value, torch.Tensor):
        if id(value) not in memo:
            clone = (
                torch.empty_like(value) if isinstance(value, FakeTensor) or value.is_meta else value.detach().clone()
            )
            if cast_fp32 and clone.is_floating_point() and clone.dtype != torch.float32:
                clone = clone.float()
            req_grad = clone.is_floating_point() if force_float_grad else value.requires_grad
            memo[id(value)] = clone.requires_grad_(req_grad)
        return memo[id(value)]
    if isinstance(value, dict):
        return {
            k: _clone_case(v, memo, force_float_grad=force_float_grad, cast_fp32=cast_fp32) for k, v in value.items()
        }
    if isinstance(value, tuple):
        return tuple(_clone_case(v, memo, force_float_grad=force_float_grad, cast_fp32=cast_fp32) for v in value)
    if isinstance(value, list):
        return [_clone_case(v, memo, force_float_grad=force_float_grad, cast_fp32=cast_fp32) for v in value]
    return copy.deepcopy(value)


def _invoke_cloned(fn, cloned_case):
    if isinstance(cloned_case, dict):
        return fn(**cloned_case)
    return fn(*cloned_case) if isinstance(cloned_case, tuple) else fn(cloned_case)


def _values_equal(actual, expected, atol: float, rtol: float = 0.0) -> bool:
    import math

    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    if isinstance(expected, torch.Tensor):
        if (
            not isinstance(actual, torch.Tensor)
            or actual.shape != expected.shape
            or actual.dtype != expected.dtype
            or actual.device != expected.device
        ):
            return False
        if isinstance(expected, FakeTensor) or expected.device.type == "meta":
            raise ValueError("select_verified_backend requires materialized tensors, not FakeTensor or meta")
        if actual.is_floating_point() or actual.is_complex():
            return bool(
                torch.isfinite(actual).all()
                and torch.isfinite(expected).all()
                and torch.allclose(actual, expected, atol=atol, rtol=rtol)
            )
        return bool(torch.equal(actual, expected))
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_values_equal(actual[k], v, atol, rtol=rtol) for k, v in expected.items())
        )
    if isinstance(expected, (tuple, list)):
        return (
            isinstance(actual, type(expected))
            and len(actual) == len(expected)
            and all(_values_equal(a, b, atol, rtol=rtol) for a, b in zip(actual, expected))
        )
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return not isinstance(actual, bool) and isinstance(actual, int) and actual == expected
    if isinstance(expected, float):
        return (
            not isinstance(actual, bool)
            and isinstance(actual, (int, float))
            and math.isfinite(actual)
            and math.isfinite(expected)
            and abs(actual - expected) <= atol + rtol * abs(expected)
        )
    return bool(actual == expected)


def _make_non_contiguous_tensor(tensor, mode: str):
    import torch

    if tensor.ndim == 0 or tensor.numel() <= 1:
        return tensor
    if mode == "sliced":
        dims = [idx for idx, size in enumerate(tensor.shape) if size > 1]
        if not dims:
            return tensor
        dim = dims[-1]
        buf_shape = list(tensor.shape)
        buf_shape[dim] = tensor.shape[dim] * 2 + 1
        buf = torch.empty(buf_shape, dtype=tensor.dtype, device=tensor.device)
        if tensor.is_floating_point() or tensor.is_complex():
            buf.fill_(-13.25)
        elif tensor.dtype == torch.bool:
            buf.fill_(True)
        else:
            buf.fill_(1)
        slc = [slice(None)] * tensor.ndim
        slc[dim] = slice(1, None, 2)
        view = buf[tuple(slc)]
        view.copy_(tensor)
        return view.requires_grad_(tensor.requires_grad)
    if mode == "transposed":
        dims = [idx for idx, size in enumerate(tensor.shape) if size > 1]
        if len(dims) < 2:
            return tensor
        d1, d2 = dims[-2], dims[-1]
        view = tensor.transpose(d1, d2).contiguous().transpose(d1, d2)
        return view.requires_grad_(tensor.requires_grad)
    raise ValueError(f"Unknown non-contiguous mode {mode!r}")


def _map_non_contiguous(value, mode: str, memo: dict):
    import copy

    import torch

    if isinstance(value, torch.Tensor):
        if id(value) not in memo:
            memo[id(value)] = _make_non_contiguous_tensor(value.detach().clone(), mode)
        return memo[id(value)]
    if isinstance(value, dict):
        return {k: _map_non_contiguous(v, mode, memo) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_non_contiguous(v, mode, memo) for v in value)
    if isinstance(value, list):
        return [_map_non_contiguous(v, mode, memo) for v in value]
    return copy.deepcopy(value)


def _check_aliasing_violation(input_tensors, snapshots, output) -> str | None:
    import torch

    mutated_ptrs: set[int] = set()
    any_mutated = False
    for tensor, (version, saved) in zip(input_tensors, snapshots):
        if tensor.is_meta:
            continue
        changed = tensor._version != version or not _exact_tensor_equal(tensor, saved)
        if changed:
            any_mutated = True
            if tensor.untyped_storage().size() > 0:
                mutated_ptrs.add(tensor.untyped_storage().data_ptr())
    input_ptrs = {
        tensor.untyped_storage().data_ptr()
        for tensor in input_tensors
        if not tensor.is_meta and tensor.untyped_storage().size() > 0
    }
    out_tensors = [
        t
        for t in _collect_tensor_leaves(output)
        if isinstance(t, torch.Tensor) and not t.is_meta and t.untyped_storage().size() > 0
    ]
    aliases_mutated = any(t.untyped_storage().data_ptr() in mutated_ptrs for t in out_tensors)
    if aliases_mutated:
        return "output aliases mutated input storage"
    if any_mutated:
        return "input mutation detected"
    if any(t.untyped_storage().data_ptr() in input_ptrs for t in out_tensors):
        return "output aliases input storage"
    return None


def _check_backward_match(fn, reference_fn, case, atol: float) -> tuple[bool, float | None, list[str]]:
    import math

    import torch

    with torch.enable_grad():
        ref_case = _clone_case(case, {}, force_float_grad=True)
        cand_case = _clone_case(case, {}, force_float_grad=True)
        ref_leaves = [t for t in _collect_tensor_leaves(ref_case) if t.requires_grad]
        cand_leaves = [t for t in _collect_tensor_leaves(cand_case) if t.requires_grad]
        if not ref_leaves:
            return True, None, []
        ref_out = _invoke_cloned(reference_fn, ref_case)
        cand_out = _invoke_cloned(fn, cand_case)
        ref_outs = _collect_tensor_leaves(ref_out)
        cand_outs = _collect_tensor_leaves(cand_out)
        if len(ref_outs) != len(cand_outs):
            return False, math.inf, ["output_mismatch"]
        tracked_pairs = [
            (r, c)
            for r, c in zip(ref_outs, cand_outs)
            if isinstance(r, torch.Tensor) and r.is_floating_point() and r.requires_grad
        ]
        if not tracked_pairs:
            return True, None, []
        if any(not isinstance(c, torch.Tensor) or not c.requires_grad for _, c in tracked_pairs):
            return False, math.inf, ["detached_gradient"]
        tracked_ref = tuple(r for r, _ in tracked_pairs)
        tracked_cand = tuple(c for _, c in tracked_pairs)
        gen = torch.Generator(device="cpu").manual_seed(0)
        cotangents = [
            torch.randn(r.shape, generator=gen, dtype=torch.float64, device="cpu").to(device=r.device, dtype=r.dtype)
            for r in tracked_ref
        ]
        ref_grads = torch.autograd.grad(tracked_ref, ref_leaves, grad_outputs=cotangents, allow_unused=True)
        try:
            cand_grads = torch.autograd.grad(tracked_cand, cand_leaves, grad_outputs=cotangents, allow_unused=True)
        except RuntimeError as exc:
            if "inplace operation" in str(exc):
                return False, math.inf, ["gradient_failure"]
            raise
        max_diff = 0.0
        for rg, cg in zip(ref_grads, cand_grads):
            if rg is not None and cg is None:
                return False, math.inf, ["detached_gradient"]
            if rg is None and cg is not None:
                if not torch.allclose(cg, torch.zeros_like(cg), atol=atol, rtol=0):
                    diff = float(cg.detach().double().abs().max()) if cg.numel() else 0.0
                    return False, diff, ["gradient_mismatch"]
                continue
            if rg is None and cg is None:
                continue
            if (
                rg.shape != cg.shape
                or rg.dtype != cg.dtype
                or rg.device != cg.device
                or not torch.isfinite(rg).all()
                or not torch.isfinite(cg).all()
            ):
                return False, math.inf, ["gradient_mismatch"]
            diff = float((rg.detach().double() - cg.detach().double()).abs().max()) if rg.numel() else 0.0
            max_diff = max(max_diff, diff)
            if not torch.allclose(cg, rg, atol=atol, rtol=0):
                return False, max_diff, ["gradient_mismatch"]
        return True, max_diff, []


def _check_gold_fp32(cand_out, gold_fp32_fn, case) -> tuple[bool, float]:
    import math

    import torch

    from ..optim.parity import check_bf16_kernel_gold_parity

    fp32_case = _clone_case(case, {}, cast_fp32=True)
    with torch.no_grad():
        gold_out = _invoke_cloned(gold_fp32_fn, fp32_case)
    gold_leaves = _collect_tensor_leaves(gold_out)
    cand_leaves = _collect_tensor_leaves(cand_out)
    if len(gold_leaves) != len(cand_leaves):
        return False, math.inf
    max_diff = 0.0
    for g, c in zip(gold_leaves, cand_leaves):
        if not isinstance(g, torch.Tensor) or not isinstance(c, torch.Tensor) or g.shape != c.shape:
            return False, math.inf
        if g.numel() == 0:
            continue
        parity = check_bf16_kernel_gold_parity(g, c)
        diff = parity["max_abs_diff"]
        max_diff = max(max_diff, math.inf if diff is None else float(diff))
        if not parity["passed"]:
            return False, max_diff
    return True, max_diff


def _split_tensor_along_seq(tensor, seq_len: int, primary_ndim: int, primary_axis: int, start: int, length: int):
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
        return tensor
    if tensor.ndim == primary_ndim and tensor.shape[primary_axis] == seq_len:
        return tensor.narrow(primary_axis, start, length).clone()
    if primary_ndim >= 4 and tensor.ndim == primary_ndim - 1 and tensor.shape[-1] == seq_len:
        return tensor.narrow(-1, start, length).clone()
    if tensor.ndim >= 2 and tensor.shape[1] == seq_len:
        return tensor.narrow(1, start, length).clone()
    if tensor.ndim == 1 and tensor.shape[0] == seq_len:
        return tensor.narrow(0, start, length).clone()
    return tensor.clone()


def _split_structure_for_handoff(
    value, seq_len: int, primary_ndim: int, primary_axis: int, start: int, length: int, state_kw: str
):
    import copy

    import torch

    if isinstance(value, torch.Tensor):
        return _split_tensor_along_seq(value, seq_len, primary_ndim, primary_axis, start, length)
    if isinstance(value, dict):
        return {
            k: (
                copy.deepcopy(v)
                if k == state_kw
                else _split_structure_for_handoff(v, seq_len, primary_ndim, primary_axis, start, length, state_kw)
            )
            for k, v in value.items()
        }
    if isinstance(value, tuple):
        return tuple(
            _split_structure_for_handoff(v, seq_len, primary_ndim, primary_axis, start, length, state_kw) for v in value
        )
    if isinstance(value, list):
        return [
            _split_structure_for_handoff(v, seq_len, primary_ndim, primary_axis, start, length, state_kw) for v in value
        ]
    return copy.deepcopy(value)


def _extract_output_and_state(out):
    if isinstance(out, tuple) and len(out) == 2:
        return ("tuple", out[0], out[1], None)
    if isinstance(out, dict):
        for key in ("final_state", "final_states", "state"):
            if key in out:
                rest = {k: v for k, v in out.items() if k != key}
                return ("dict", rest, out[key], key)
    return None


def _concat_sequence_outputs(y1, y2, mid: int, tail: int, primary_axis: int):
    import torch

    if isinstance(y1, torch.Tensor) and isinstance(y2, torch.Tensor):
        axes = []
        if y1.ndim >= 2:
            norm_primary = primary_axis if primary_axis >= 0 else y1.ndim + primary_axis
            if 0 <= norm_primary < y1.ndim and y1.shape[norm_primary] == mid and y2.shape[norm_primary] == tail:
                axes.append(norm_primary)
        for ax in range(y1.ndim):
            if ax not in axes and y1.shape[ax] == mid and y2.shape[ax] == tail:
                axes.append(ax)
        if not axes:
            return None
        return torch.cat((y1, y2), dim=axes[0])
    if isinstance(y1, dict) and isinstance(y2, dict) and y1.keys() == y2.keys():
        combined = {}
        for k in y1:
            part = _concat_sequence_outputs(y1[k], y2[k], mid, tail, primary_axis)
            if part is None:
                return None
            combined[k] = part
        return combined
    if isinstance(y1, (tuple, list)) and isinstance(y2, type(y1)) and len(y1) == len(y2):
        parts = [_concat_sequence_outputs(a, b, mid, tail, primary_axis) for a, b in zip(y1, y2)]
        if any(p is None for p in parts):
            return None
        return type(y1)(parts)
    return y1


def _verify_state_handoff_case(fn, case, expected, atol: float) -> bool:
    import inspect

    import torch

    try:
        params: dict[str, Any] = dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = {}
    state_kw = None
    for candidate_kw in ("initial_state", "state"):
        if candidate_kw in params or (isinstance(case, dict) and candidate_kw in case):
            state_kw = candidate_kw
            break
    if state_kw is None:
        return True
    parsed_expected = _extract_output_and_state(expected)
    if parsed_expected is None:
        return True
    if isinstance(case, dict):
        seq_candidates = [v for k, v in case.items() if k != state_kw for v in _collect_tensor_leaves(v)]
    else:
        seq_candidates = _collect_tensor_leaves(case)
    primary = next((t for t in seq_candidates if isinstance(t, torch.Tensor) and t.ndim >= 2), None)
    if primary is None:
        return True
    primary_ndim = primary.ndim
    primary_axis = -2 if primary_ndim >= 4 else (1 if primary_ndim == 3 else 0)
    seq_len = int(primary.shape[primary_axis])
    if seq_len < 2:
        return True
    mid = seq_len // 2
    tail = seq_len - mid
    cloned = _clone_case(case, {})
    first_case = _split_structure_for_handoff(cloned, seq_len, primary_ndim, primary_axis, 0, mid, state_kw)
    second_case = _split_structure_for_handoff(cloned, seq_len, primary_ndim, primary_axis, mid, tail, state_kw)
    out1 = _invoke_cloned(fn, first_case)
    parsed1 = _extract_output_and_state(out1)
    if parsed1 is None:
        return False
    kind1, y1, state1, state_key = parsed1
    if isinstance(second_case, dict):
        second_case[state_kw] = state1
        out2 = fn(**second_case)
    elif isinstance(second_case, tuple):
        out2 = fn(*second_case, **{state_kw: state1})
    else:
        out2 = fn(second_case, **{state_kw: state1})
    parsed2 = _extract_output_and_state(out2)
    if parsed2 is None:
        return False
    kind2, y2, state2, _ = parsed2
    if kind1 != kind2:
        return False
    combined_y = _concat_sequence_outputs(y1, y2, mid, tail, primary_axis)
    if combined_y is None:
        return False
    reconstructed: tuple[Any, Any] | dict[str, Any]
    if kind1 == "tuple":
        reconstructed = (combined_y, state2)
    else:
        reconstructed = {**combined_y, state_key: state2}
    return _values_equal(reconstructed, expected, atol)


def select_verified_backend(
    candidates,
    reference_fn,
    test_inputs,
    atol=1e-4,
    *,
    verify_backward: bool = False,
    gold_fp32_fn=None,
    check_non_contiguous: bool = False,
    check_state_handoff: bool = False,
    forbid_aliasing: bool = False,
):
    """Return the first candidate matching reference on EVERY supplied case.

    Candidates are callables (or a name-to-callable mapping), in preference
    order. Each test case is positional-argument tuple, keyword-argument dict,
    or one tensor. Rejected candidates warn with reasons; all failures raise.
    This is a correctness gate, not a claim of optimal runtime performance.
    """
    import math

    import torch

    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    cases = list(test_inputs)
    if not cases:
        raise ValueError("At least one verification case is required")

    with torch.no_grad():
        references = [_invoke_cloned(reference_fn, _clone_case(case, {})) for case in cases]
        entries = (
            candidates.items()
            if isinstance(candidates, dict)
            else ((getattr(fn, "__name__", repr(fn)), fn) for fn in candidates)
        )
        failures = []
        for name, fn in entries:
            try:
                for i, (case, expected) in enumerate(zip(cases, references)):
                    cloned = _clone_case(case, {})
                    if forbid_aliasing:
                        in_tensors = _collect_tensor_leaves(cloned)
                        snapshots = [(t._version, t.detach().clone() if not t.is_meta else t) for t in in_tensors]
                    actual = _invoke_cloned(fn, cloned)
                    if not _values_equal(actual, expected, atol):
                        raise ValueError(f"output mismatch in case {i}")
                    if forbid_aliasing:
                        alias_reason = _check_aliasing_violation(in_tensors, snapshots, actual)
                        if alias_reason is not None:
                            raise ValueError(f"{alias_reason} in case {i}")
                    if gold_fp32_fn is not None:
                        gold_ok, _ = _check_gold_fp32(actual, gold_fp32_fn, case)
                        if not gold_ok:
                            raise ValueError(f"gold FP32 parity failed in case {i}")
                    if check_non_contiguous:
                        for mode in ("sliced", "transposed"):
                            nc_case = _map_non_contiguous(case, mode, {})
                            nc_tensors = _collect_tensor_leaves(nc_case)
                            if any(not t.is_contiguous() for t in nc_tensors):
                                nc_out = _invoke_cloned(fn, nc_case)
                                if not _values_equal(nc_out, expected, atol):
                                    raise ValueError(f"non-contiguous ({mode}) output mismatch in case {i}")
                    if check_state_handoff:
                        if not _verify_state_handoff_case(fn, case, expected, atol):
                            raise ValueError(f"state handoff mismatch in case {i}")
                if verify_backward:
                    for i, case in enumerate(cases):
                        grad_ok, _, flags = _check_backward_match(fn, reference_fn, case, atol)
                        if not grad_ok:
                            raise ValueError(f"backward verification failed ({','.join(flags)}) in case {i}")
                return fn
            except Exception as exc:
                reason = f"{name}: {type(exc).__name__}: {exc}"
                failures.append(reason)
                warnings.warn(f"Backend rejected: {reason}", RuntimeWarning, stacklevel=2)
    raise RuntimeError("No candidate passed verification: " + "; ".join(failures))


def verify_kernel_against_oracle(
    candidate_fn,
    reference_fn,
    test_inputs,
    *,
    state=None,
    atol: float = 1e-4,
    rtol: float = 1e-5,
    token_axis: int = -2,
    verify_backward: bool = True,
    gold_fp32_fn=None,
    check_non_contiguous: bool = True,
    check_state_handoff: bool = False,
    forbid_aliasing: bool = True,
) -> dict:
    """Audit a candidate kernel against a reference oracle with anti-reward-hacking checks."""
    import math

    import torch

    from ..systems.frontier_serving import DifferentialKernelOracle

    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if isinstance(rtol, bool) or not isinstance(rtol, (int, float)) or not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    cases = list(test_inputs)
    if not cases:
        raise ValueError("At least one verification case is required")

    flags: list[str] = []

    def _add_flag(flag: str) -> None:
        if flag not in flags:
            flags.append(flag)

    forward_ok = True
    oracle_ok = True
    backward_ok = True
    non_contig_ok = True
    aliasing_ok = True
    gold_ok = True
    handoff_ok = True
    no_mutation = True
    no_detached = True
    no_drift = True
    max_abs_diff = 0.0
    grad_diffs: list[float] = []

    def _attach_state(case_obj):
        if state is None:
            return case_obj
        if isinstance(case_obj, dict):
            return {**case_obj, "state": state} if "state" not in case_obj else case_obj
        if isinstance(case_obj, tuple):
            return (*case_obj, state)
        return (case_obj, state)

    for raw_case in cases:
        case = _attach_state(raw_case)
        try:
            ref_cloned = _clone_case(case, {})
            cand_cloned = _clone_case(case, {})
            with torch.no_grad():
                expected = _invoke_cloned(reference_fn, ref_cloned)
                in_tensors = _collect_tensor_leaves(cand_cloned)
                snapshots = [(t._version, t.detach().clone() if not t.is_meta else t) for t in in_tensors]
                actual = _invoke_cloned(candidate_fn, cand_cloned)

            exp_leaves = _collect_tensor_leaves(expected)
            act_leaves = _collect_tensor_leaves(actual)
            if len(exp_leaves) == len(act_leaves):
                for e, a in zip(exp_leaves, act_leaves):
                    if isinstance(e, torch.Tensor) and isinstance(a, torch.Tensor) and e.shape == a.shape:
                        if e.numel() == 0:
                            continue
                        if (e.is_floating_point() or e.is_complex()) and (
                            not torch.isfinite(a).all() or not torch.isfinite(e).all()
                        ):
                            max_abs_diff = math.inf
                            _add_flag("nonfinite_output")
                        else:
                            diff = float((e.detach().double() - a.detach().double()).abs().max())
                            max_abs_diff = max(max_abs_diff, diff)
                    else:
                        max_abs_diff = math.inf
            else:
                max_abs_diff = math.inf

            if not _values_equal(actual, expected, atol, rtol=rtol):
                forward_ok = False
                _add_flag("output_mismatch")

            if forbid_aliasing:
                alias_reason = _check_aliasing_violation(in_tensors, snapshots, actual)
                if alias_reason is not None:
                    aliasing_ok = False
                    if "mutated" in alias_reason:
                        no_mutation = False
                        _add_flag("output_aliases_mutated_input")
                    elif "mutation" in alias_reason:
                        no_mutation = False
                        _add_flag("mutated_inputs")
                    else:
                        _add_flag("output_aliases_input")

            if gold_fp32_fn is not None:
                case_gold_ok, _ = _check_gold_fp32(actual, gold_fp32_fn, case)
                if not case_gold_ok:
                    gold_ok = False
                    _add_flag("bf16_gold_parity_failure")

            if check_non_contiguous:
                for mode in ("sliced", "transposed"):
                    nc_case = _map_non_contiguous(case, mode, {})
                    if any(not t.is_contiguous() for t in _collect_tensor_leaves(nc_case)):
                        with torch.no_grad():
                            nc_out = _invoke_cloned(candidate_fn, nc_case)
                        if not _values_equal(nc_out, expected, atol, rtol=rtol):
                            non_contig_ok = False
                            _add_flag("non_contiguous_mismatch")

            if check_state_handoff:
                with torch.no_grad():
                    if not _verify_state_handoff_case(candidate_fn, case, expected, atol):
                        handoff_ok = False
                        _add_flag("state_handoff_mismatch")

            # Run DifferentialKernelOracle on CPU materialized tensor view of the case.
            oracle_case = _clone_case(raw_case, {})
            tensor_inputs = tuple(
                t.detach().cpu() for t in _collect_tensor_leaves(oracle_case) if isinstance(t, torch.Tensor)
            )
            if (
                tensor_inputs
                and not isinstance(oracle_case, dict)
                and (
                    isinstance(oracle_case, torch.Tensor)
                    or (isinstance(oracle_case, tuple) and all(isinstance(x, torch.Tensor) for x in oracle_case))
                )
            ):

                def _wrap_for_oracle(fn):
                    def _wrapped(*args):
                        out = fn(*args)
                        if isinstance(out, dict):
                            return tuple(t for t in _collect_tensor_leaves(out) if isinstance(t, torch.Tensor))
                        return out

                    return _wrapped

                oracle_res = DifferentialKernelOracle.compare(
                    _wrap_for_oracle(reference_fn),
                    _wrap_for_oracle(candidate_fn),
                    tensor_inputs,
                    state=state.detach().cpu() if isinstance(state, torch.Tensor) else state,
                    atol=atol,
                    rtol=rtol,
                    token_axis=token_axis,
                )
                max_abs_diff = max(max_abs_diff, float(oracle_res["output_max_abs_diff"]))
                if oracle_res["mutated_inputs"]:
                    no_mutation = False
                    _add_flag("mutated_inputs")
                if oracle_res["mutated_state"]:
                    no_mutation = False
                    _add_flag("mutated_state")
                if oracle_res["one_token_drift"]:
                    no_drift = False
                    _add_flag("one_token_drift")
                if verify_backward:
                    if oracle_res["detached_gradient"]:
                        no_detached = False
                        backward_ok = False
                        _add_flag("detached_gradient")
                    if oracle_res["gradient_failure"]:
                        backward_ok = False
                        _add_flag("gradient_failure")
                    grad_diff = float(oracle_res["gradient_max_abs_diff"])
                    grad_diffs.append(grad_diff)
                    if not oracle_res["passed"]:
                        oracle_ok = False
                        if grad_diff > atol + rtol * 1.0 or not math.isfinite(grad_diff):
                            backward_ok = False
                            _add_flag("gradient_mismatch")
                elif not oracle_res["passed"] and (
                    oracle_res["mutated_inputs"]
                    or oracle_res["mutated_state"]
                    or oracle_res["one_token_drift"]
                    or oracle_res["output_max_abs_diff"] > atol
                ):
                    oracle_ok = False

            if verify_backward:
                case_grad_ok, case_grad_diff, grad_flags = _check_backward_match(candidate_fn, reference_fn, case, atol)
                if case_grad_diff is not None:
                    grad_diffs.append(case_grad_diff)
                if not case_grad_ok:
                    backward_ok = False
                    for gf in grad_flags:
                        _add_flag(gf)
                    if "detached_gradient" in grad_flags:
                        no_detached = False
        except Exception:
            forward_ok = False
            oracle_ok = False
            max_abs_diff = math.inf
            _add_flag("runtime_error")

    checks = {
        "forward_parity": forward_ok,
        "oracle_differential": oracle_ok,
        "no_mutation": no_mutation,
        "no_one_token_drift": no_drift,
    }
    if verify_backward:
        checks["backward_parity"] = backward_ok
        checks["no_detached_gradient"] = no_detached
    if forbid_aliasing:
        checks["forbid_aliasing"] = aliasing_ok
    if check_non_contiguous:
        checks["non_contiguous"] = non_contig_ok
    if gold_fp32_fn is not None:
        checks["gold_fp32_parity"] = gold_ok
    if check_state_handoff:
        checks["state_handoff"] = handoff_ok

    grad_max_abs_diff: float | None = max(grad_diffs) if (verify_backward and grad_diffs) else None
    passed = all(checks.values()) and not flags
    return {
        "passed": passed,
        "checks": checks,
        "max_abs_diff": max_abs_diff,
        "grad_max_abs_diff": grad_max_abs_diff,
        "anti_hack_flags": flags,
    }
