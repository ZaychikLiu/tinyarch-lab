"""Allocation-free executed-graph FLOPs accounting (one multiply-add = 2 FLOPs).

Activation bytes count produced tensor traffic, not peak live allocator memory.
Unknown arithmetic is surfaced so admission can fail closed rather than silently
substituting a dense-Transformer formula for an unfamiliar architecture.
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.mixers.linear import LINEAR_MIXER_TYPES

# Analytical update proxies distinguish matrix factorizations and NS iterations.
MUON_OPTIMIZERS = frozenset(
    {
        "muon_hybrid",
        "normuon_hybrid",
        "anvil_hybrid",
        "streaming_muon",
        "sso_hybrid",
        "dion_hybrid",
        "contra_soft_muon",
        "transport_muon",
        "muonr_hybrid",
        "polar_adamw",
        "scion_hybrid",
        "echelon_hybrid",
        "muon_clip",
        "cautious_muon",
        "polar_express_hybrid",
        "newton_muon",
        "psgd_kron",
        "shampoo_hybrid",
        "pion",
        "muonc",
        "muonc_hybrid",
        "stiefel_muon",
        "muont",
        "muon_soda",
        "kl_psgd",
        "feature_newton_muon",
        "spectral_sphere_muon",
        "row_spectral_muon",
        "dion3",
        "amuse",
        "low_bit_muon_momentum",
        "aurora",
        "unormuon",
        "adamuon",
        "dimuon",
        "feature_newton_muon_cov",
        "spectral_switch_muonr",
    }
)
OPTIMIZER_COST_KEYS = {name: name for name in MUON_OPTIMIZERS}
OPTIMIZER_COST_KEYS.update(
    {
        name: name
        for name in (
            "adamw",
            "adam_atan2",
            "cautious_adamw",
            "hyperball_hybrid",
            "muonh",
            "soap_hybrid",
            "mars_hybrid",
            "galore_hybrid",
            "lion",
            "schedule_free",
            "ademamix",
            "adamt",
            "conic_lifting",
            "auon",
            "magma",
            "kl_shampoo",
            "kl_soap",
            "okls",
            "independent_wd",
            "muloco",
            "aro",
            "bam",
            "conda",
            "pisa",
            "nexus_sgd",
        )
    }
)


LINEAR_MIXERS = frozenset(LINEAR_MIXER_TYPES)
_MATMUL_OPS = frozenset(("mm", "bmm", "addmm", "baddbmm", "_scaled_mm"))
_FUNC_NAME_CACHE: dict[Any, str] = {}
_SDPA_CAUSAL_INDEX_CACHE: dict[Any, int | None] = {}
_COST_AUDIT_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_ROOT_PLUGIN_SIGNATURE: tuple[Path, tuple] | None = None


def _sdpa_is_causal(func: Any, args: tuple, kwargs: dict[str, Any]) -> bool:
    """Resolve `is_causal` dynamically from ATen schema and cache per overload."""
    if "is_causal" in kwargs:
        return bool(kwargs["is_causal"])
    idx = _SDPA_CAUSAL_INDEX_CACHE.get(func, -1)
    if idx == -1:
        idx = next(
            (i for i, arg in enumerate(func._schema.arguments) if arg.name == "is_causal"),
            None,
        )
        _SDPA_CAUSAL_INDEX_CACHE[func] = idx
    return bool(args[idx]) if idx is not None and len(args) > idx else False


def clear_cost_audit_cache() -> None:
    """Discard completed graph traces (including nested proof ledgers)."""
    global _ROOT_PLUGIN_SIGNATURE
    _COST_AUDIT_CACHE.clear()
    _ROOT_PLUGIN_SIGNATURE = None


def _scan_plugin_root(root: Path) -> tuple:
    if not root.exists():
        return ((str(root), None),)
    paths = [root, *(p for p in root.rglob("*") if "__pycache__" not in p.parts and p.suffix != ".pyc")]
    entries = []
    for path in sorted(paths):
        stat = path.stat()
        entries.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(entries)


def _plugin_signature() -> tuple:
    # Cache the built-in ROOT snapshot until clear_cost_audit_cache() so
    # cache hits avoid walking tinyarch_lab/methods/ repeatedly; external roots in
    # TINYARCH_LAB_METHOD_PATHS are still checked to detect plugin edits.
    global _ROOT_PLUGIN_SIGNATURE
    from tinyarch_lab.models.plugins import ROOT

    root_resolved = ROOT.resolve()
    if _ROOT_PLUGIN_SIGNATURE is None or _ROOT_PLUGIN_SIGNATURE[0] != root_resolved:
        _ROOT_PLUGIN_SIGNATURE = (root_resolved, _scan_plugin_root(root_resolved))
    base_entries = _ROOT_PLUGIN_SIGNATURE[1]
    extra_env = os.environ.get("TINYARCH_LAB_METHOD_PATHS", "")
    if not extra_env:
        return base_entries
    entries = list(base_entries)
    seen = {root_resolved}
    for raw in extra_env.split(os.pathsep):
        if not raw:
            continue
        resolved = Path(raw).expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        entries.extend(_scan_plugin_root(resolved))
    return tuple(entries)


def _unwrap_weight(module):
    if module is None:
        return None
    param_list = getattr(getattr(module, "parametrizations", None), "weight", None)
    if param_list is not None and hasattr(param_list, "original"):
        return param_list.original
    return getattr(module, "weight", module)


def _tensors(value):
    return [x for x in tree_flatten(value)[0] if isinstance(x, torch.Tensor)]


class CostLedger(TorchDispatchMode):
    """Count ATen operations without touching tensor values or real storage."""

    ZERO = {
        "_assert_async",
        "_assert_scalar",
        "_conj",
        "_copy_from",
        "_copy_from_and_resize",
        "_efficientzerotensor",
        "_linalg_check_errors",
        "_local_scalar_dense",
        "_reshape_alias",
        "_to_copy",
        "_unsafe_view",
        "_unsafe_view_copy",
        "alias",
        "alias_copy",
        "all",
        "any",
        "arange",
        "argmax",
        "argmin",
        "as_strided",
        "as_strided_copy",
        "bernoulli_",
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "broadcast_to",
        "cat",
        "chunk",
        "clone",
        "conj",
        "constant_pad_nd",
        "contiguous",
        "copy",
        "copy_",
        "detach",
        "detach_",
        "detach_copy",
        "device",
        "diag_embed",
        "diagonal",
        "diagonal_backward",
        "diagonal_copy",
        "diagonal_scatter",
        "embedding",
        "embedding_dense_backward",
        "empty",
        "empty_like",
        "empty_strided",
        "eq",
        "expand",
        "expand_as",
        "expand_copy",
        "eye",
        "fill",
        "fill_",
        "flatten",
        "flip",
        "full",
        "full_like",
        "gather",
        "ge",
        "gt",
        "index",
        "index_add",
        "index_add_",
        "index_copy",
        "index_copy_",
        "index_fill",
        "index_fill_",
        "index_put",
        "index_put_",
        "index_select",
        "is_same_size",
        "isfinite",
        "isinf",
        "isnan",
        "isneginf",
        "isposinf",
        "item",
        "le",
        "lift_fresh",
        "lift_fresh_copy",
        "linspace",
        "logical_and",
        "logical_and_",
        "logical_not",
        "logical_or",
        "logical_xor",
        "lt",
        "mT",
        "masked_fill",
        "masked_fill_",
        "masked_scatter",
        "masked_scatter_",
        "masked_select",
        "movedim",
        "nan_to_num",
        "narrow",
        "narrow_copy",
        "ne",
        "new_empty",
        "new_empty_strided",
        "new_full",
        "new_ones",
        "new_zeros",
        "nonzero",
        "normal_",
        "ones",
        "ones_like",
        "permute",
        "permute_copy",
        "put_",
        "rand",
        "randint",
        "randn",
        "repeat",
        "repeat_interleave",
        "reshape",
        "reshape_copy",
        "resize_",
        "resolve_conj",
        "resolve_neg",
        "roll",
        "scalar_tensor",
        "scatter",
        "scatter_",
        "scatter_add",
        "scatter_add_",
        "scatter_reduce",
        "scatter_reduce_",
        "select",
        "select_backward",
        "select_copy",
        "select_scatter",
        "set_",
        "size",
        "slice",
        "slice_backward",
        "slice_copy",
        "slice_scatter",
        "sort_values",
        "split",
        "split_copy",
        "split_with_sizes",
        "split_with_sizes_copy",
        "squeeze",
        "squeeze_",
        "squeeze_backward",
        "squeeze_copy",
        "stack",
        "sum_to_size",
        "sym_numel",
        "sym_size",
        "sym_storage_offset",
        "sym_stride",
        "t",
        "t_copy",
        "take",
        "take_along_dim",
        "to",
        "transpose",
        "transpose_copy",
        "tril",
        "tril_",
        "triu",
        "triu_",
        "unbind",
        "unbind_copy",
        "unflatten",
        "unflatten_dense_tensors",
        "unfold",
        "uniform_",
        "unsqueeze",
        "unsqueeze_",
        "unsqueeze_backward",
        "unsqueeze_copy",
        "view",
        "view_as_complex",
        "view_as_real",
        "view_copy",
        "where",
        "zero",
        "zero_",
        "zeros",
        "zeros_like",
    }
    ELEMENT = {
        "add": 1,
        "add_": 1,
        "sub": 1,
        "sub_": 1,
        "mul": 1,
        "mul_": 1,
        "div": 1,
        "div_": 1,
        "true_divide": 1,
        "neg": 1,
        "abs": 1,
        "exp": 1,
        "exp_": 1,
        "log": 1,
        "log_": 1,
        "log2": 1,
        "log2_": 1,
        "expm1": 2,
        "expm1_": 2,
        "log1p": 2,
        "log1p_": 2,
        "erf": 4,
        "erf_": 4,
        "atan2": 4,
        "hypot": 3,
        "silu": 4,
        "silu_": 4,
        "sigmoid": 3,
        "sigmoid_": 3,
        "tanh": 6,
        "tanh_": 6,
        "rsqrt": 2,
        "sqrt": 1,
        "pow": 1,
        "square": 1,
        "square_": 1,
        "reciprocal": 1,
        "reciprocal_": 1,
        "rsub": 1,
        "floor_divide": 1,
        "remainder": 1,
        "softplus": 4,
        "softplus_backward": 5,
        "cos": 1,
        "sin": 1,
        "tan": 2,
        "asin": 4,
        "acos": 4,
        "atan": 4,
        "sinh": 3,
        "cosh": 3,
        "asinh": 4,
        "acosh": 4,
        "atanh": 4,
        "relu": 1,
        "relu_": 1,
        "clamp": 2,
        "clamp_": 2,
        "clamp_min": 1,
        "clamp_min_": 1,
        "clamp_max": 1,
        "clamp_max_": 1,
        "maximum": 1,
        "minimum": 1,
        "silu_backward": 8,
        "sigmoid_backward": 3,
        "tanh_backward": 3,
        "threshold_backward": 1,
        "gelu": 8,
        "gelu_backward": 12,
        "lerp": 3,
        "lerp_": 3,
        "elu": 4,
        "elu_backward": 5,
        "selu": 4,
        "celu": 4,
        "mish": 6,
        "mish_backward": 8,
        "logaddexp": 5,
        "logaddexp2": 5,
        "addcmul": 3,
        "addcmul_": 3,
        "addcdiv": 3,
        "addcdiv_": 3,
        "fmod": 1,
        "trunc": 1,
        "trunc_": 1,
        "floor": 1,
        "floor_": 1,
        "ceil": 1,
        "ceil_": 1,
        "round": 1,
        "round_": 1,
        "sign": 1,
        "sign_": 1,
        "sgn": 1,
        "hardtanh": 2,
        "hardtanh_backward": 2,
        "leaky_relu": 2,
        "leaky_relu_backward": 2,
        "xlogy": 2,
        "log_sigmoid": 4,
        "log_sigmoid_backward": 5,
        "neg_": 1,
        "abs_": 1,
        "sqrt_": 1,
        "rsqrt_": 2,
        "exp2": 1,
        "log10": 1,
        "pow_": 1,
        "rms_norm": 8,
        "_fused_rms_norm": 8,
        "gelu_tanh": 8,
    }

    def __init__(self):
        super().__init__()
        self.matrix_flops = 0
        self.vector_flops = 0
        self.theory_flops = 0
        self.activation_bytes = 0
        self.weight_bytes = 0
        self.op_counts: Counter[str] = Counter()
        self.unknown_ops: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = _FUNC_NAME_CACHE.get(func)
        if name is None:
            name = func._schema.name.split("::")[-1]
            _FUNC_NAME_CACHE[func] = name
        if name == "device":
            return func(*args, **kwargs)
        out = func(*args, **kwargs)
        self.op_counts[name] += 1
        if name in self.ZERO:
            return out
        if isinstance(out, torch.Tensor):
            outs = (out,)
            n = out.numel()
            self.activation_bytes += n * out.element_size()
        else:
            outs = _tensors(out)
            n = sum(t.numel() for t in outs)
            self.activation_bytes += sum(t.numel() * t.element_size() for t in outs)
        matrix = vector = 0
        # Composite einsum/tensordot/matmul dispatch their constituent ATen
        # matrix operations here; counting the wrapper too would double-count.
        if name in _MATMUL_OPS:
            offset = 1 if name in ("addmm", "baddbmm") else 0
            a, b = args[offset : offset + 2]
            matrix = 2 * math.prod(a.shape[:-1]) * a.shape[-1] * b.shape[-1]
            if offset:
                vector = n
        elif name in self.ELEMENT:
            vector = self.ELEMENT[name] * n
        elif "scaled_dot_product" in name and "backward" not in name:
            q, k, v = args[:3]
            tq, tk = q.shape[-2], k.shape[-2]
            causal = _sdpa_is_causal(func, args, kwargs)
            edges = (min(tq, tk) * (min(tq, tk) + 1) // 2 + max(0, tq - tk) * tk) if causal else tq * tk
            heads = math.prod(q.shape[:-2])
            matrix = 2 * heads * edges * (q.shape[-1] + v.shape[-1])
            vector = 5 * heads * edges
        elif "scaled_dot_product" in name and "backward" in name:
            # Fused backward signatures begin grad_out, q, k, v.
            q, k, v = args[1:4]
            tq, tk = q.shape[-2], k.shape[-2]
            causal = _sdpa_is_causal(func, args, kwargs)
            edges = (min(tq, tk) * (min(tq, tk) + 1) // 2 + max(0, tq - tk) * tk) if causal else tq * tk
            h = math.prod(q.shape[:-2])
            matrix = 4 * h * edges * (q.shape[-1] + v.shape[-1])
            vector = 9 * h * edges
        else:
            ts = _tensors(args)
            if name == "convolution":
                x, w = args[:2]
                matrix = 2 * (x.numel() if args[6] else outs[0].numel()) * w.shape[1] * math.prod(w.shape[2:])
                vector = outs[0].numel() if args[2] is not None else 0
            elif name == "convolution_backward":
                grad, x, w = args[:3]
                base = 2 * (x.numel() if args[7] else grad.numel()) * w.shape[1] * math.prod(w.shape[2:])
                mask = args[10]
                matrix = base * (int(mask[0]) + int(mask[1]))
                vector = grad.numel() if mask[2] else 0
            elif name == "linalg_solve_triangular":
                a, b = args[:2]
                matrix = (
                    math.prod(a.shape[:-2])
                    * a.shape[-1] ** 2
                    * (b.shape[-1] if kwargs.get("left", True) else b.shape[-2])
                )
            elif name in ("linalg_cholesky", "linalg_cholesky_ex", "cholesky"):
                a = args[0]
                matrix = math.prod(a.shape[:-2]) * a.shape[-1] ** 3 / 3
            elif name == "cholesky_inverse":
                a = args[0]
                matrix = math.prod(a.shape[:-2]) * 2 * a.shape[-1] ** 3 / 3
            elif name in ("linalg_solve", "linalg_solve_ex", "_linalg_solve_ex", "linalg_inv_ex", "inverse"):
                a = args[0]
                dim = a.shape[-1]
                solution = outs[0]
                vector_rhs = name in ("linalg_solve", "linalg_solve_ex", "_linalg_solve_ex") and (
                    args[1].ndim == 1 or args[1].ndim == a.ndim - 1
                )
                batches = math.prod(solution.shape[:-1] if vector_rhs else solution.shape[:-2])
                matrix = batches * (2 * dim**3 / 3) + 2 * dim * solution.numel()
            elif name in ("linalg_lu_factor_ex", "linalg_lu_factor", "_lu_with_info"):
                a = args[0]
                m, k = a.shape[-2:]
                small = min(m, k)
                matrix = math.prod(a.shape[:-2]) * (m * k * small - small**3 / 3)
            elif name == "linalg_lu_solve":
                a, _, b = args[:3]
                matrix = 2 * a.shape[-1] * outs[0].numel()
            elif name in ("linalg_matrix_exp", "matrix_exp"):
                a = args[0]
                # Fixed degree-18 Taylor estimate (six products). Scaling/squaring
                # depends on tensor values and cannot be measured with FakeTensor.
                matrix = 12 * math.prod(a.shape[:-2]) * a.shape[-1] ** 3
                vector = 18 * a.numel()
            elif name in ("dot", "vdot"):
                matrix = 2 * ts[0].numel()
            elif name == "mv":
                a = args[0]
                matrix = 2 * a.shape[0] * a.shape[1]
            elif name in ("outer", "ger"):
                matrix = 2 * outs[0].numel()
            elif name in (
                "linalg_qr",
                "qr",
                "linalg_svd",
                "svd",
                "_linalg_svd",
                "linalg_eigh",
                "_linalg_eigh",
                "eigh",
                "linalg_inv",
            ):
                a = args[0]
                m, k_dim = a.shape[-2], a.shape[-1]
                matrix = math.prod(a.shape[:-2]) * 4 * max(m, k_dim) * (min(m, k_dim) ** 2)
            elif name in ("cumprod", "logcumsumexp", "cummax", "cummin"):
                vector = 2 * ts[0].numel()
            elif name in ("linalg_vector_norm", "linalg_matrix_norm", "norm", "std", "var", "var_mean"):
                vector = (5 if name in ("std", "var", "var_mean") else 3) * ts[0].numel()
            elif name == "logsumexp":
                vector = 3 * ts[0].numel() + n
            elif name == "cumsum":
                dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
                vector = ts[0].numel() - ts[0].numel() // max(1, ts[0].shape[dim])
            elif name == "diff":
                vector = n
            elif "softmax" in name or name == "softmin":
                vector = (5 if "backward" not in name else 4) * (outs[0].numel() if outs else 0)
            elif name == "log_sigmoid_forward":
                vector = 4 * ts[0].numel()
            elif name in (
                "sum",
                "mean",
                "amax",
                "amin",
                "max",
                "min",
                "prod",
                "argmax",
                "argmin",
                "topk",
                "sort",
                "argsort",
                "kthvalue",
                "median",
                "quantile",
                "nanmean",
                "nansum",
                "count_nonzero",
            ):
                vector = ts[0].numel() * (2 if name in ("mean", "nanmean") else 1)
            elif name in (
                "native_layer_norm",
                "native_layer_norm_backward",
                "native_group_norm",
                "native_batch_norm",
                "native_batch_norm_backward",
            ):
                vector = ts[0].numel() * (8 if "backward" not in name else 16)
            elif name in ("nll_loss_forward", "nll_loss_backward", "nll_loss2d_forward", "nll_loss2d_backward"):
                vector = ts[1].numel() * 2
            else:
                self.unknown_ops[name] += 1
        self.matrix_flops += int(matrix)
        self.vector_flops += int(vector)
        self.theory_flops += int(matrix + vector)
        return out

    def as_dict(self):
        return {
            key: (dict(value) if isinstance(value, Counter) else value)
            for key, value in vars(self).items()
            if key
            in (
                "matrix_flops",
                "vector_flops",
                "theory_flops",
                "activation_bytes",
                "weight_bytes",
                "op_counts",
                "unknown_ops",
            )
        }


def _optimizer_flops(model, name="adamw", *, roles=None):
    """Analytical update cost; NS uses the smaller Gram dimension, FP32."""
    roles = model.parameter_groups_by_role() if roles is None else roles
    protected_ids = {
        id(p)
        for role in ("embedding", "lm_head", "router", "norm_1d", "gate_1d", "memory_no_wd")
        for p in roles.get(role, [])
    }
    matrix_ids = {id(p) for p in roles.get("matrix_muon", []) if p.ndim == 2 and id(p) not in protected_ids}
    total = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if name in MUON_OPTIMIZERS and id(p) in matrix_ids and p.ndim == 2:
            m, n = sorted(p.shape)
            # Per NS step: XX^T, A^2, polynomial times X; plus vector ops.
            if name in {
                "muon_hybrid",
                "normuon_hybrid",
                "muon_clip",
                "cautious_muon",
                "polar_express_hybrid",
                "muonc",
                "muonc_hybrid",
                "row_spectral_muon",
                "amuse",
                "low_bit_muon_momentum",
                "unormuon",
                "adamuon",
                "dimuon",
            }:
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 10 * p.numel()
                if name == "cautious_muon":
                    # Agreement product, mask reduction/rescaling, masked update.
                    total += 4 * p.numel() + 2
                elif name == "row_spectral_muon":
                    # Row norm + row clamping projection.
                    total += 4 * p.numel()
                elif name == "amuse":
                    total += 6 * p.numel()
                elif name == "low_bit_muon_momentum":
                    total += 4 * p.numel()
                elif name == "unormuon":
                    total += (2 if p.shape[0] > p.shape[1] else 0) * p.numel()
                elif name == "adamuon":
                    total += 8 * p.numel()
                elif name == "dimuon":
                    total += 12 * p.numel()
            elif name == "aurora":
                ns_calls = 3 if p.shape[0] > p.shape[1] else 1
                total += (
                    ns_calls * (5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n))
                    + (10 if p.shape[0] > p.shape[1] else 6) * p.numel()
                )
            elif name == "dion3":
                rows_sel = max(1, math.ceil(0.25 * p.shape[0]))
                ms, ns = sorted((rows_sel, p.shape[1]))
                total += 6 * ms * ms * ns + 5 * (8 * ms * ms * ms + 3 * ms * ms + 3 * ms * ns) + 12 * p.numel()
            elif name == "feature_newton_muon_cov":
                in_dim = p.shape[1]
                total += (
                    6 * (in_dim**3)
                    + 4 * p.shape[0] * (in_dim**2)
                    + 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n)
                    + 8 * p.numel()
                )
            elif name == "spectral_sphere_muon":
                # Power iteration / NS-5 plus Frobenius tangent projection & retraction.
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 18 * p.numel()
            elif name == "stiefel_muon":
                # Tangent skew projection, polar/Cayley retraction & dual rotation.
                total += (
                    4 * m * n * (m + n)
                    + 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n)
                    + 12 * (m**3 + n**3)
                    + 16 * p.numel()
                )
            elif name in {"muon_soda", "feature_newton_muon"}:
                # 5-step NS + dual averaging / feature-axis Newton preconditioning.
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 2 * n * n * m + 18 * p.numel()
            elif name in {"kl_psgd", "muont"}:
                if n <= 1024:
                    total += 6 * m * n * (m + n) + 2 * (m**3 + n**3) + 6 * (m * m + n * n) + 14 * m * n
                else:
                    total += 18 * p.numel()
            elif name == "newton_muon":
                # Elementwise Adam moment preconditioning plus 5-step Polar Express NS.
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 18 * p.numel()
            elif name == "psgd_kron":
                if n <= 1024:
                    # Whitening, Q_L/Q_R updates, preconditioned direction, and update scaling.
                    total += 6 * m * n * (m + n) + 2 * (m**3 + n**3) + 6 * (m * m + n * n) + 13 * m * n
                else:
                    total += 15 * p.numel()
            elif name == "shampoo_hybrid":
                if n <= 1024:
                    # Kronecker covariance EMAs, FP64 eigh/inv-4th-root, and two-sided precondition.
                    total += 4 * m * n * (m + n) + 6 * (m**3 + n**3) + 4 * (m * m + n * n) + 13 * m * n
                else:
                    total += 15 * p.numel()
            elif name == "anvil_hybrid":
                total += 6 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 24 * m * n
            elif name == "streaming_muon":
                # Default full-rank subspace: four products and three SCQRs.
                # Charge reduced QR fallback as well as each Gram/Cholesky solve.
                total += 22 * n * m * m + 8 * m**3 + 30 * m * n
            elif name in {"muonr_hybrid", "spectral_switch_muonr"}:
                # Two skew generators, two matrix exponentials, and two-sided
                # transport; use the same degree-18 proxy as the trace ledger.
                total += 6 * m * n * (m + n) + 12 * (m**3 + n**3) + 18 * (m * m + n * n) + 10 * m * n
            elif name == "pion":
                # 2-matmul skew projection + two-sided orthogonal transport (4mn(m+n)),
                # 5-step Lie-algebra NS msign on (m, m) and (n, n) skew generators,
                # Lie-algebra EMA/re-skew/norm, and two matrix exponentials.
                total += (
                    4 * m * n * (m + n)
                    + 5 * (6 * (m**3 + n**3) + 6 * (m * m + n * n))
                    + 12 * (m**3 + n**3)
                    + 28 * (m * m + n * n)
                )
            elif name == "sso_hybrid":
                total += 8 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 8 * m * m * n + 20 * p.numel()
            else:
                # Golub-Reinsch SVD plus reconstruction; factorization refreshes are
                # conservatively charged on every optimizer update.
                total += 4 * m * n * n + 8 * m * m * n + 9 * m * m * m + 20 * m * n
        elif (
            id(p) in matrix_ids
            and p.ndim == 2
            and name
            in (
                "soap_hybrid",
                "galore_hybrid",
                "hyperball_hybrid",
                "muonh",
                "conic_lifting",
                "adamt",
                "kl_shampoo",
                "kl_soap",
                "okls",
                "aro",
                "conda",
            )
        ):
            m, n = sorted(p.shape)
            # Default-hyperparameter analytical proxies. Refresh factorizations
            # are charged every step, conservatively bounding periodic updates.
            if name in ("soap_hybrid", "adamt"):
                total += 6 * m * n * (m + n) + 4 * (m**3 + n**3) + 30 * m * n
            elif name in ("kl_shampoo", "okls"):
                total += (
                    6 * m * n * (m + n)
                    + 12 * (m**3 + n**3)
                    + 6 * (m * m + n * n)
                    + (14 if name == "okls" else 12) * m * n
                )
            elif name == "kl_soap":
                total += 10 * m * n * (m + n) + 12 * (m**3 + n**3) + 6 * (m * m + n * n) + 20 * m * n
            elif name == "aro":
                total += 8 * m * m * n + 6 * (m**3) + 70 * m * n
            elif name == "conda":
                total += 4 * n * m * m + 6 * m * m * n + 2 * (m**3) + 16 * m * n
            elif name == "conic_lifting":
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 24 * m * n
            elif name == "galore_hybrid":
                r = min(8, m)
                total += 4 * n * m * m + 4 * m * n * r + 20 * n * r + 4 * m * n
            else:
                total += 5 * (4 * m * m * n + 2 * m * m * m + 3 * m * m + 3 * m * n) + 20 * m * n
        elif id(p) in {id(q) for q in roles.get("lm_head", [])} and name == "muonh":
            total += 22 * p.numel()
        elif id(p) in matrix_ids and name in (
            "cautious_adamw",
            "mars_hybrid",
            "lion",
            "schedule_free",
            "ademamix",
            "bam",
        ):
            total += {
                "cautious_adamw": 22,
                "mars_hybrid": 23,
                "lion": 10,
                "schedule_free": 25,
                "ademamix": 20,
                "bam": 18,
            }[name] * p.numel()
        elif name in ("auon", "magma", "independent_wd", "muloco", "pisa"):
            total += {"auon": 18, "magma": 24, "independent_wd": 8, "muloco": 10, "pisa": 16}[name] * p.numel()
        else:
            total += (18 if name == "adam_atan2" and id(p) in matrix_ids else 15) * p.numel()
    if name == "muon_clip":
        # Q/K clipping is data-dependent. Charge one multiply per participating
        # projection weight every update, conservatively assuming all layers clip.
        for layer in getattr(model, "layers", getattr(model, "blocks", ())):
            seen = set()
            for module in layer.modules():
                for qname, kname in (("q_proj", "k_proj"), ("W_q", "W_k"), ("wq", "wk")):
                    q, k = getattr(module, qname, None), getattr(module, kname, None)
                    q, k = _unwrap_weight(q), _unwrap_weight(k)
                    if isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor):
                        # q_peak * k_peak / sqrt(head_dim).
                        total += 3
                        for weight in (q, k):
                            if id(weight) not in seen:
                                total += weight.numel()
                                seen.add(id(weight))
                        break
            if seen:
                # tau / peak and sqrt determine one factor per clipped layer.
                total += 2
    return int(total)


def _sparse_mixer_accounting(config: LMConfig, mod_ref: Any, b: int, t: int) -> tuple[float, int, int]:
    """Compute sparse discount fraction and dense/routing matmul exclusions for a call."""
    from tinyarch_lab.models.mixers.sparse import effective_sparse_topk

    mtype = mod_ref.mixer_type
    h = mod_ref.n_heads
    d = mod_ref.head_dim
    if mtype == "dsa":
        eff_block = 1
        total_choices = max(1, t)
    else:
        eff_block = max(1, int(mod_ref.block_size))
        total_choices = max(1, (t + eff_block - 1) // eff_block)
    eff_topk = effective_sparse_topk(config, total_choices, block_size=eff_block)

    if mtype == "twilight":
        discount_frac = 0.0
    elif mtype == "infllm_v2":
        w = max(1, min(int(config.window_size), t))
        sink = min(4, t)
        attended = min(t, eff_topk * eff_block + w + sink)
        discount_frac = 1.0 - min(1.0, attended / max(1, t))
    elif mtype == "cat_attn":
        c_sz = max(2, min(int(mod_ref.block_size), t))
        discount_frac = 1.0 - min(1.0, c_sz / max(1, t))
    else:
        discount_frac = 1.0 - min(1.0, (eff_topk * eff_block) / max(1, t))

    non_sparse_fwd = 0
    non_sparse_bwd = 0
    if mtype == "dsa":
        if not mod_ref.is_shared_indexer_consumer:
            idx_fwd = 2 * b * config.dsa_indexer_heads * t * t * config.dsa_indexer_dim
            non_sparse_fwd = idx_fwd
            if mod_ref.indexer_aux_loss_coef:
                # Detached indexer inputs skip child Linear full_backward_hook on weight grads.
                idx_proj_fwd = (
                    2
                    * b
                    * t
                    * config.d_model
                    * (
                        config.dsa_indexer_heads * config.dsa_indexer_dim
                        + config.dsa_indexer_dim
                        + config.dsa_indexer_heads
                    )
                )
                detached_bwd = idx_proj_fwd if getattr(config, "sparse_detach_indexer", True) else 0
                non_sparse_bwd = 2 * idx_fwd + detached_bwd
    elif mtype in {"moba", "qsa", "infllm_v2"}:
        non_sparse_fwd = 2 * b * h * t * total_choices * d
    elif mtype == "seer":
        routing_fwd = 2 * b * h * t * total_choices * d
        non_sparse_fwd = 2 * routing_fwd
        non_sparse_bwd = 2 * routing_fwd
    elif mtype == "dosa":
        idim = config.dsa_indexer_dim
        routing_fwd = 2 * b * h * t * total_choices * idim
        if mod_ref.block_size > 0 and t >= mod_ref.block_size:
            non_sparse_fwd = routing_fwd
            non_sparse_bwd = 2 * routing_fwd
        else:
            tok_gate_fwd = 2 * b * h * t * t * idim
            non_sparse_fwd = routing_fwd + tok_gate_fwd
            non_sparse_bwd = 2 * tok_gate_fwd
    elif mtype in {"cobs", "cumulant_sparse"}:
        non_sparse_fwd = 4 * b * h * t * total_choices * t * d
    elif mtype == "nsa":
        block_matmul_fwd = 2 * b * h * t * total_choices * d
        local_out_fwd = 2 * b * h * t * t * d
        non_sparse_fwd = 3 * block_matmul_fwd + local_out_fwd
        non_sparse_bwd = 2 * (2 * block_matmul_fwd + local_out_fwd)
    elif mtype == "cat_attn":
        c_sz = max(2, min(int(mod_ref.block_size), t))
        n_chunks = max(1, (t + c_sz - 1) // c_sz)
        comp_fwd = 4 * b * h * t * n_chunks * d
        non_sparse_fwd = comp_fwd
        non_sparse_bwd = 2 * comp_fwd
    return discount_frac, non_sparse_fwd, non_sparse_bwd


def _run_cost_trace(
    config: LMConfig,
    length: int,
    batch_size: int,
    *,
    use_meta: bool,
):
    from tinyarch_lab.models.macro.moe import MoEFFN
    from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer
    from tinyarch_lab.models.registry import build_model

    forward, backward = CostLedger(), CostLedger()
    ctx = torch.device("meta") if use_meta else FakeTensorMode(allow_non_fake_inputs=True)
    with ctx:
        model = build_model(config)
        model.train()
        discounts = []
        sparse_attn_alg_flops = [0.0]
        handles: list[Any] = []
        monitor_flops = [0]
        for layer in getattr(model, "layers", getattr(model, "blocks", ())):
            for module in layer.modules():
                for qname, kname in (("q_proj", "k_proj"), ("W_q", "W_k"), ("wq", "wk")):
                    q, k = getattr(module, qname, None), getattr(module, kname, None)
                    if not isinstance(q, torch.nn.Module) or not isinstance(k, torch.nn.Module):
                        continue

                    def monitor_cost(mod, args, output):
                        # MuonClip observes detached FP32 output norms and amax.
                        monitor_flops[0] += 3 * output.numel() + math.prod(output.shape[:-1])

                    handles.extend(proj.register_forward_hook(monitor_cost) for proj in (q, k))
                    break
        seen_experts = set()
        for module in model.modules():
            if isinstance(module, MoEFFN):
                # Positive ReLU has no cardinality bound; zero-expert top-p uses its nucleus target
                # as the FakeTensor prior, matching ModularLM.count_params() under FakeTensorMode.
                if module.config.moe_balance == "relu_routing":
                    fraction = 0.0
                elif module.config.moe_balance == "zero_expert_top_p":
                    fraction = 1.0 - float(module.config.moe_top_p)
                else:
                    fraction = (module.num_experts - module.top_k) / module.num_experts
                for expert in module.experts:
                    if id(expert) in seen_experts:
                        continue
                    seen_experts.add(id(expert))
                    for ledger, pre_register, post_register in (
                        (forward, expert.register_forward_pre_hook, expert.register_forward_hook),
                        (backward, expert.register_full_backward_pre_hook, expert.register_full_backward_hook),
                    ):
                        starts: list[int] = []

                        def start_scope(mod, args, ledger=ledger, starts=starts):
                            starts.append(ledger.matrix_flops)

                        def end_scope(mod, args, output, ledger=ledger, starts=starts, fraction=fraction):
                            discounts.append((ledger.matrix_flops - starts.pop()) * fraction)

                        handles.append(pre_register(start_scope))
                        handles.append(post_register(end_scope))
            elif isinstance(module, SparseAttentionMixer):
                child_proj_fwd = [0]
                child_proj_bwd = [0]
                for sub in module.modules():
                    if sub is module or not isinstance(sub, (torch.nn.Linear, torch.nn.Conv1d)):
                        continue
                    for ledger, acc, pre_reg, post_reg in (
                        (forward, child_proj_fwd, sub.register_forward_pre_hook, sub.register_forward_hook),
                        (
                            backward,
                            child_proj_bwd,
                            sub.register_full_backward_pre_hook,
                            sub.register_full_backward_hook,
                        ),
                    ):
                        sub_starts: list[int] = []

                        def sub_pre(mod, args, ledger=ledger, sub_starts=sub_starts):
                            sub_starts.append(ledger.matrix_flops)

                        def sub_post(mod, args, output, ledger=ledger, sub_starts=sub_starts, acc=acc):
                            acc[0] += ledger.matrix_flops - sub_starts.pop()

                        handles.append(pre_reg(sub_pre))
                        handles.append(post_reg(sub_post))

                fwd_starts: list[tuple[int, int, int, int]] = []
                bwd_starts: list[tuple[int, int, int, int]] = []
                bwd_meta: list[tuple[float, float]] = []

                def mixer_fwd_pre(mod, args, fwd_starts=fwd_starts, child_proj_fwd=child_proj_fwd):
                    b_cur, t_cur = args[0].shape[0], args[0].shape[1]
                    fwd_starts.append((forward.matrix_flops, child_proj_fwd[0], b_cur, t_cur))

                def mixer_fwd_post(
                    mod,
                    args,
                    output,
                    mod_ref=module,
                    fwd_starts=fwd_starts,
                    bwd_meta=bwd_meta,
                    child_proj_fwd=child_proj_fwd,
                ):
                    f_start, p_start, b_cur, t_cur = fwd_starts.pop()
                    discount_frac, non_sparse_fwd, non_sparse_bwd = _sparse_mixer_accounting(
                        config,
                        mod_ref,
                        b_cur,
                        t_cur,
                    )
                    main_fwd_ideal = 4 * b_cur * mod_ref.n_heads * t_cur * t_cur * mod_ref.head_dim
                    total_fwd = forward.matrix_flops - f_start
                    proj_fwd = child_proj_fwd[0] - p_start
                    attn_fwd = max(0, min(main_fwd_ideal, total_fwd - proj_fwd - non_sparse_fwd))
                    discounts.append(attn_fwd * discount_frac)
                    sparse_attn_alg_flops[0] += attn_fwd * (1.0 - discount_frac)
                    bwd_meta.append((discount_frac, non_sparse_bwd, 2 * main_fwd_ideal))

                def mixer_bwd_pre(mod, grad_output, bwd_starts=bwd_starts, child_proj_bwd=child_proj_bwd):
                    bwd_starts.append((backward.matrix_flops, child_proj_bwd[0]))

                def mixer_bwd_post(
                    mod,
                    grad_input,
                    grad_output,
                    bwd_starts=bwd_starts,
                    bwd_meta=bwd_meta,
                    child_proj_bwd=child_proj_bwd,
                ):
                    b_start, p_start = bwd_starts.pop()
                    discount_frac, non_sparse_bwd, main_bwd_ideal = bwd_meta.pop()
                    total_bwd = backward.matrix_flops - b_start
                    proj_bwd = child_proj_bwd[0] - p_start
                    attn_bwd = max(0, min(main_bwd_ideal, total_bwd - proj_bwd - non_sparse_bwd))
                    discounts.append(attn_bwd * discount_frac)
                    sparse_attn_alg_flops[0] += attn_bwd * (1.0 - discount_frac)

                handles.append(module.register_forward_pre_hook(mixer_fwd_pre))
                handles.append(module.register_forward_hook(mixer_fwd_post))
                handles.append(module.register_full_backward_pre_hook(mixer_bwd_pre))
                handles.append(module.register_full_backward_hook(mixer_bwd_post))
        tokens = torch.zeros((batch_size, length), dtype=torch.long)
        with forward:
            result = model(tokens, targets=tokens, collect_telemetry=False)
            loss = result.get("loss")
            if loss is None:
                loss = torch.nn.functional.cross_entropy(result["logits"].flatten(0, 1), tokens.flatten())
        with backward:
            loss.backward()
        for handle in handles:
            handle.remove()
        params = model.count_params()
        total_params = sum(p.numel() for p in model.parameters())
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        roles = model.parameter_groups_by_role()
        rule_costs = {rule: _optimizer_flops(model, rule, roles=roles) for rule in set(OPTIMIZER_COST_KEYS.values())}
        optimizer_costs = {name: rule_costs[rule] for name, rule in OPTIMIZER_COST_KEYS.items()}
        plugin_stages = getattr(model, "plugin_stages", None)
    return (
        model,
        forward,
        backward,
        discounts,
        sparse_attn_alg_flops[0],
        monitor_flops[0],
        params,
        total_params,
        weight_bytes,
        optimizer_costs,
        plugin_stages,
    )


def _is_meta_trace_unsupported(exc: BaseException) -> bool:
    """Return True only when meta-device tracing hits an unsupported op or data-dependent check."""
    if isinstance(exc, NotImplementedError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(
            hint in msg
            for hint in (
                "meta",
                "item()",
                "cannot copy out of meta",
                "data-dependent",
                "not implemented",
                "nonzero",
                "fake",
                "unsupported scalartype",
            )
        )
    return False


def _trace_model_cost(
    config: LMConfig,
    seq_len: int | None = None,
    batch_size: int = 1,
    optimizer_step_tokens: int | None = None,
) -> dict[str, Any]:
    """Trace actual forward/backward using meta weights (with FakeTensor fallback).

    When ``optimizer_step_tokens`` is provided (e.g., ``train_batch_size * seq_len``),
    per-step optimizer FLOPs are amortized over the true optimizer step token budget
    even when the trace executes a single-sequence micro-batch.
    Exceptions propagate (calibration/admission must not trust partial traces).
    """
    start = time.perf_counter()
    config.validate()
    length = config.seq_len if seq_len is None else seq_len
    if length < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be positive")
    if optimizer_step_tokens is not None and optimizer_step_tokens < 1:
        raise ValueError("optimizer_step_tokens must be positive")
    trace_mode = "meta"
    try:
        (
            model,
            forward,
            backward,
            discounts,
            sparse_attn_alg_flops,
            mon_flops,
            params,
            total_params,
            weight_bytes,
            optimizer_costs,
            plugin_stages,
        ) = _run_cost_trace(config, length, batch_size, use_meta=True)
    except (NotImplementedError, RuntimeError) as exc:
        if not _is_meta_trace_unsupported(exc):
            raise
        trace_mode = "fake_tensor"
        (
            model,
            forward,
            backward,
            discounts,
            sparse_attn_alg_flops,
            mon_flops,
            params,
            total_params,
            weight_bytes,
            optimizer_costs,
            plugin_stages,
        ) = _run_cost_trace(config, length, batch_size, use_meta=False)
    muon = optimizer_costs["muon_hybrid"]
    count = batch_size * length
    opt_tokens = optimizer_step_tokens or count
    monitor_costs = {name: mon_flops if name == "muon_clip" else 0 for name in optimizer_costs}
    f, b = forward.theory_flops, backward.theory_flops
    combined = Counter(forward.op_counts) + Counter(backward.op_counts)
    unknown = Counter(forward.unknown_ops) + Counter(backward.unknown_ops)
    from tinyarch_lab.models.mixers.sparse import SparseAttentionMixer, effective_sparse_topk

    kv_bytes: float = 0.0
    state_bytes: float = 0.0
    sparse_kv_read_bytes: float = 0.0
    cached_layers = set()
    mixers = config.resolved_layer_mixers()
    kv_equal_global_only = bool(getattr(config, "kv_equal_global_only", False))
    replay_mult = max(1, length) if getattr(config, "replay_ssm", False) else 1
    hysparse2_full_cached = False
    previous_step = -1
    for layer_idx, step in model.loop.execution_plan():
        kind = mixers[layer_idx]
        mixer = model.blocks[layer_idx].mixer
        if step != previous_step:
            if config.loop_mode != "aabbcc" and not (config.loop_share_global_kv or config.loop_mode == "plt"):
                hysparse2_full_cached = False
            previous_step = step
        heads = getattr(mixer, "n_heads", config.n_heads)
        dim = getattr(mixer, "head_dim", config.head_dim)
        if kind in LINEAR_MIXERS:
            if kind in {"momentum_deltanet", "gka"}:
                elements = 2 * heads * dim * dim
            elif kind in {"precond_gdn", "precond_kda"}:
                elements = heads * dim * dim + heads * dim
            elif kind == "abc":
                slots = getattr(mixer, "abc_slots", min(16, max(4, config.gsa_num_slots // 2)))
                elements = 2 * heads * dim * slots
            elif kind == "raven":
                slots = getattr(mixer, "raven_slots", min(16, dim))
                elements = 2 * heads * dim * slots
            elif kind == "based":
                f_dim = getattr(mixer, "based_dim", min(8, dim))
                p = 1 + f_dim + f_dim * f_dim
                elements = heads * p * dim + heads * p
            elif kind == "rebased":
                p = dim
                elements = heads * p * dim + heads * p
            elif kind == "hgrn":
                elements = heads * dim
            elif kind == "mamba1":
                d_state = getattr(mixer, "mamba1_d_state", min(16, dim))
                elements = heads * dim * d_state
            elif kind in {"gsa", "gsa2"}:
                elements = 2 * heads * config.gsa_num_slots * dim
            elif kind == "cyfa":
                slots = getattr(mixer, "clock_slots", max(1, config.gsa_num_slots - (config.gsa_num_slots % 2 == 0)))
                elements = 2 * heads * slots * dim
            else:
                copies = {"titans": 2, "hla2": 2, "lact": 3, "ttt_mlp": 3, "mesanet": 2}.get(kind, 1)
                copies = getattr(mixer, "num_memories", copies) if kind == "mom" else copies
                elements = heads * dim * dim * copies
            state_bytes += 4 * elements * replay_mult
            if config.use_short_conv:
                state_bytes += (
                    4
                    * heads
                    * dim
                    * max(0, config.conv_kernel_size - 1)
                    * sum((config.conv_on_q, config.conv_on_k, config.conv_on_v))
                    * replay_mult
                )
            continue
        if kind == "lfm2_conv":
            state_bytes += 4 * config.d_model * max(0, config.conv_kernel_size - 1) * replay_mult
            continue
        if kind in {"yoco", "yoco_u"} and layer_idx >= config.n_layers // 2:
            # The midpoint cache aliases the final self-decoder KV; yoco_pp materializes residual local KV.
            continue
        if kind == "hymba":
            # Both branches execute; recurrent state persists independently of KV.
            state_bytes += 4 * heads * dim * dim * replay_mult
            if config.use_short_conv:
                state_bytes += (
                    4
                    * heads
                    * dim
                    * max(0, config.conv_kernel_size - 1)
                    * sum((config.conv_on_q, config.conv_on_k, config.conv_on_v))
                    * replay_mult
                )
        if getattr(mixer, "attn_out_conv", None) is not None:
            state_bytes += 4 * config.d_model * max(0, config.conv_kernel_size - 1) * replay_mult
        ffn_mod = getattr(model.blocks[layer_idx], "ffn", None)
        if getattr(ffn_mod, "mlp_out_conv", None) is not None:
            state_bytes += 4 * config.d_model * max(0, config.conv_kernel_size - 1) * replay_mult
        if getattr(mixer, "is_shared_kv_consumer", False):
            continue
        if kind == "hysparse2":
            full_m, local_m = mixer.full, mixer.local
            full_h = getattr(full_m, "n_kv_heads", config.n_kv_heads)
            local_h = getattr(local_m, "n_kv_heads", config.n_kv_heads)
            full_tied = bool(config.kv_equal or kv_equal_global_only) and getattr(full_m, "k_proj", None) is None
            local_tied = bool(config.kv_equal) and getattr(local_m, "k_proj", None) is None
            if not hysparse2_full_cached:
                kv_bytes += (4 if full_tied else 8) * full_h * dim
                hysparse2_full_cached = True
            kv_bytes += (4 if local_tied else 8) * local_h * dim
            continue
        share = (config.loop_share_global_kv or config.loop_mode == "plt") and kind not in {
            "swa",
            "chunk_attn",
            "yoco",
            "yoco_pp",
        }
        if share and layer_idx in cached_layers:
            continue
        cached_layers.add(layer_idx)
        if kind == "tpa":
            kv_bytes += 8 * mixer.rank * (mixer.n_heads + mixer.head_dim)
        elif kind == "hymba":
            attention = mixer.attention
            tied_hymba = bool(config.kv_equal) and (not hasattr(attention, "k_proj") or attention.k_proj is None)
            per_token = (4 if tied_hymba else 8) * attention.n_kv_heads * attention.head_dim
            kv_bytes += per_token
            if mixer.meta_tokens is not None:
                state_bytes += per_token * mixer.meta_tokens.shape[0]
        elif kind == "mla":
            kv_bytes += 4 * (mixer.kv_down.out_features + mixer.rope_dim)
        else:
            kv_heads = getattr(mixer, "n_kv_heads", config.n_kv_heads)
            if isinstance(mixer, SparseAttentionMixer):
                tied_kv = False
            elif kind == "gva":
                tied_kv = True
            elif kind in {"swa", "chunk_attn"}:
                tied_kv = bool(config.kv_equal) and (not hasattr(mixer, "k_proj") or mixer.k_proj is None)
            else:
                tied_kv = bool(config.kv_equal or kv_equal_global_only) and (
                    not hasattr(mixer, "k_proj") or mixer.k_proj is None
                )
            per_tok_kv = (4 if tied_kv else 8) * kv_heads * dim
            kv_bytes += per_tok_kv
            if isinstance(mixer, SparseAttentionMixer):
                if mixer.mixer_type == "dsa":
                    eff_block, total_choices = 1, length
                else:
                    eff_block = max(1, int(mixer.block_size))
                    total_choices = max(1, (length + eff_block - 1) // eff_block)
                eff_topk = effective_sparse_topk(config, total_choices, block_size=eff_block)
                sparse_kv_read_bytes += per_tok_kv * min(length, eff_topk * eff_block)
        if getattr(config, "conv_on_attn_kv", False) and not isinstance(mixer, SparseAttentionMixer):
            kv_heads = getattr(mixer, "n_kv_heads", config.n_kv_heads)
            conv_cnt = int(not isinstance(getattr(mixer, "k_conv", torch.nn.Identity()), torch.nn.Identity)) + int(
                not isinstance(getattr(mixer, "v_conv", torch.nn.Identity()), torch.nn.Identity)
            )
            if conv_cnt:
                state_bytes += 4 * kv_heads * dim * max(0, config.conv_kernel_size - 1) * conv_cnt * replay_mult
    kv_quant_mode = getattr(config, "kv_quant_mode", "none")
    if kv_quant_mode != "none" and (kv_bytes > 0 or sparse_kv_read_bytes > 0):
        kv_scale_map = {
            "fp8_e4m3": 0.25,
            "k_smooth_fp8": 0.25,
            "kivi_int4": 0.125,
            "turboquant_3bit": 0.09375,
            "kivi_int2": 0.0625,
            "qjl_1bit": 0.03125,
        }
        kv_scale = kv_scale_map.get(kv_quant_mode, 1.0)
        kv_bytes = kv_bytes * kv_scale
        sparse_kv_read_bytes = sparse_kv_read_bytes * kv_scale
    recurrent_state_quant = getattr(config, "recurrent_state_quant", "none")
    if recurrent_state_quant != "none" and state_bytes > 0:
        state_scale_map = {
            "int8": 0.25,
            "int4": 0.125,
        }
        state_bytes = state_bytes * state_scale_map.get(recurrent_state_quant, 1.0)
    sparse_discount = sum(discounts)
    algorithmic = max(0, f + b - sparse_discount)

    def parameter_count(*keys, default):
        return next((int(params[k]) for k in keys if k in params), default)

    return dict(
        _algorithmic_flops=algorithmic,
        plugin_stages=plugin_stages,
        optimizer_cost_semantics="analytical default-hyperparameter update proxies; periodic factorizations and possible QK clipping charged each step; MuonClip output monitoring charged per forward token",
        matrix_flops=forward.matrix_flops + backward.matrix_flops,
        vector_flops=forward.vector_flops + backward.vector_flops,
        theory_flops=f + b + muon,
        forward_flops=f,
        backward_flops=b,
        optimizer_flops=muon,
        optimizer="muon_hybrid",
        optimizer_flops_by_name=optimizer_costs,
        _optimizer_forward_flops_by_name=monitor_costs,
        flops_per_token=(f + b + muon) / count if opt_tokens == count else (f + b) / count + muon / opt_tokens,
        flops_per_token_by_optimizer={
            name: (f + b + cost + monitor_costs[name]) / count
            if opt_tokens == count
            else (f + b + monitor_costs[name]) / count + cost / opt_tokens
            for name, cost in optimizer_costs.items()
        },
        executed_reference_flops_per_token=(f + b + muon) / count
        if opt_tokens == count
        else (f + b) / count + muon / opt_tokens,
        algorithmic_flops_per_token=(algorithmic + muon) / count
        if opt_tokens == count
        else algorithmic / count + muon / opt_tokens,
        algorithmic_flops_per_token_by_optimizer={
            name: (algorithmic + cost + monitor_costs[name]) / count
            if opt_tokens == count
            else (algorithmic + monitor_costs[name]) / count + cost / opt_tokens
            for name, cost in optimizer_costs.items()
        },
        sparse_discount_ratio=sparse_discount / max(1, f + b),
        sparse_attention_algorithmic_flops=sparse_attn_alg_flops,
        sparse_kv_read_bytes_per_token=sparse_kv_read_bytes,
        effective_depth=len(model.loop.execution_plan()),
        params_active_non_embedding=parameter_count("params_active_non_embedding", default=total_params),
        optimizer_step_tokens=opt_tokens,
        forward_flops_per_token=f / count,
        backward_flops_per_token=b / count,
        matrix_share=(forward.matrix_flops + backward.matrix_flops) / max(1, f + b),
        activation_bytes=forward.activation_bytes + backward.activation_bytes,
        activation_bytes_semantics="sum of produced non-view tensor bytes, not peak memory",
        weight_bytes=weight_bytes,
        op_counts=dict(combined),
        unknown_ops=dict(unknown),
        params_total=total_params,
        params_active=parameter_count("params_active", "active", default=total_params),
        params_dense_equiv=parameter_count("params_dense_equiv", "dense_equiv", default=total_params),
        kv_or_state_bytes_per_token=kv_bytes,
        fixed_state_bytes=state_bytes,
        state_bytes_semantics="FP32 persistent mixer state per sequence, includes short-convolution history; KV estimate follows executed depth and configured sharing",
        config_fingerprint=config.fingerprint,
        seq_len=length,
        batch_size=batch_size,
        zero_real_weight_allocation=True,
        trace_mode=trace_mode,
        elapsed_seconds=time.perf_counter() - start,
        forward=forward.as_dict(),
        backward=backward.as_dict(),
    )


def audit_model_cost(
    config: LMConfig,
    seq_len: int | None = None,
    batch_size: int = 1,
    optimizer_step_tokens: int | None = None,
) -> dict[str, Any]:
    """Return an isolated graph proof, amortizing updates after trace caching.

    Failed traces never enter the cache. Validation also runs on cache hits.
    """
    start = time.perf_counter()
    config.validate()
    length = config.seq_len if seq_len is None else seq_len
    if length < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be positive")
    if optimizer_step_tokens is not None and optimizer_step_tokens < 1:
        raise ValueError("optimizer_step_tokens must be positive")
    key = (config.fingerprint, length, batch_size, _plugin_signature())
    cached = _COST_AUDIT_CACHE.get(key)
    if cached is None:
        cached = _trace_model_cost(config, length, batch_size)
        _COST_AUDIT_CACHE[key] = deepcopy(cached)
        if len(_COST_AUDIT_CACHE) > 512:
            _COST_AUDIT_CACHE.popitem(last=False)
    else:
        _COST_AUDIT_CACHE.move_to_end(key)
    result = deepcopy(cached)
    count = batch_size * length
    opt_tokens = optimizer_step_tokens or count
    if opt_tokens != count:
        executed = result["forward_flops"] + result["backward_flops"]
        # Store the unscaled numerator rather than reconstructing it through
        # a rounded per-token value or discount ratio.
        algorithmic = result["_algorithmic_flops"]
        costs = result["optimizer_flops_by_name"]
        monitors = result["_optimizer_forward_flops_by_name"]
        result["flops_per_token_by_optimizer"] = {
            name: (executed + monitors[name]) / count + cost / opt_tokens for name, cost in costs.items()
        }
        result["algorithmic_flops_per_token_by_optimizer"] = {
            name: (algorithmic + monitors[name]) / count + cost / opt_tokens for name, cost in costs.items()
        }
        result["flops_per_token"] = result["flops_per_token_by_optimizer"]["muon_hybrid"]
        result["executed_reference_flops_per_token"] = result["flops_per_token"]
        result["algorithmic_flops_per_token"] = result["algorithmic_flops_per_token_by_optimizer"]["muon_hybrid"]
    result.pop("_algorithmic_flops")
    result.pop("_optimizer_forward_flops_by_name")
    result["optimizer_step_tokens"] = opt_tokens
    result["elapsed_seconds"] = time.perf_counter() - start
    return result
