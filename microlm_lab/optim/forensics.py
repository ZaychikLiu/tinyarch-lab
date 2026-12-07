"""Scale/permutation-resistant weight descriptors for exploratory lineage audits.

These are similarity diagnostics, not provenance proofs. Random matrices with
the same shape can have very similar spectral distributions. Fine spectral-gap
rank correlation supplies a second signal; neither metric has a universal
decision threshold. Matching uses parameter names, so renamed/upcycled experts
must be aligned by the caller before comparison. Pruning and arbitrary channel
rescaling can change signatures and require independent evidence of lineage.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def extract_spectral_signature(model: nn.Module) -> dict:
    """Return JSON-serializable descriptors for every nonempty 2D parameter.

    Row normalization removes nonzero row scales (and global RMSNorm scales).
    Singular values and absolute row-cosine moments ignore row/column
    permutations, including row sign flips. Arbitrary column scales are NOT
    invariant. Computation uses CPU FP64 and full SVD; this is an offline audit.
    """
    layers = {}
    for name, weight in model.named_parameters():
        if weight.ndim != 2 or not weight.numel():
            continue
        placements = getattr(weight, "placements", ())
        if hasattr(weight, "to_local") and (not placements or any(p.is_shard() for p in placements)):
            continue
        local = weight.to_local() if hasattr(weight, "to_local") else weight
        w = local.detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(w).all()):
            raise ValueError(f"Nonfinite weight in {name}")
        scale = w.abs().amax(dim=1, keepdim=True)
        scaled = w / torch.where(scale > 0, scale, 1)
        norms = scaled.norm(dim=1, keepdim=True)
        unit = scaled / torch.where(norms > 0, norms, 1)
        singular = torch.linalg.svdvals(unit)
        singular /= singular.norm().clamp_min(torch.finfo(w.dtype).tiny)
        # Stream Gram rows to avoid materializing a vocabulary-sized Gram matrix.
        moments = torch.zeros(3, dtype=w.dtype)
        count = w.shape[0] * max(w.shape[0] - 1, 0)
        for start in range(0, w.shape[0], 256):
            gram = (unit[start : start + 256] @ unit.T).abs()
            rows = torch.arange(gram.shape[0])
            gram[rows, rows + start] = 0
            moments += torch.stack([gram.pow(power).sum() for power in (1, 2, 4)])
        moments /= max(count, 1)
        layers[name] = {
            "shape": list(w.shape),
            "spectrum": singular.tolist(),
            "cosine_moments": moments.tolist(),
            "zero_row_fraction": float((norms == 0).double().mean()),
        }
    return {"version": 1, "layers": layers}


def _cosine(a: Tensor, b: Tensor) -> float:
    denominator = a.norm() * b.norm()
    if float(denominator) == 0:
        return float(torch.equal(a, b))
    return float((a @ b / denominator).clamp(-1, 1))


def _ranks(x: Tensor) -> Tensor:
    """Average ranks, including ties; avoids an optional scipy dependency."""
    _, inverse, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()
    return (ends - (counts.double() + 1) / 2)[inverse]


def _resize(x: Tensor, length: int) -> Tensor:
    return (
        F.interpolate(x[None, None], size=length, mode="linear", align_corners=True).flatten()
        if x.numel() != length
        else x
    )


def compare_model_lineage(sig_a: dict, sig_b: dict) -> dict[str, float]:
    """Compare common parameter names, reporting coverage alongside similarity.

    Spectra of changed widths are interpolated onto the smaller rank grid.
    Spearman correlation uses spectral *gaps*: correlating sorted singular
    values themselves would misleadingly return one for unrelated models.
    A constant gap sequence has correlation one only when both sequences match.
    """
    if sig_a.get("version") != 1 or sig_b.get("version") != 1:
        raise ValueError("Unsupported spectral signature version")
    a, b = sig_a["layers"], sig_b["layers"]
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("No common matrix parameter names to compare")
    cosine, spectral, rank = [], [], []
    for name in common:
        sa = torch.tensor(a[name]["spectrum"], dtype=torch.float64)
        sb = torch.tensor(b[name]["spectrum"], dtype=torch.float64)
        if not sa.numel() or not sb.numel() or not bool(torch.isfinite(sa).all() & torch.isfinite(sb).all()):
            raise ValueError(f"Invalid spectrum for {name}")
        length = min(sa.numel(), sb.numel())
        sa, sb = _resize(sa, length), _resize(sb, length)
        spectral.append(_cosine(sa, sb))
        ca = torch.tensor(a[name]["cosine_moments"], dtype=torch.float64)
        cb = torch.tensor(b[name]["cosine_moments"], dtype=torch.float64)
        cosine.append(_cosine(ca, cb))
        ga, gb = sa[:-1] - sa[1:], sb[:-1] - sb[1:]
        if ga.numel() < 2:
            rank.append(float(torch.allclose(sa, sb)))
        else:
            ra, rb = _ranks(ga), _ranks(gb)
            ra, rb = ra - ra.mean(), rb - rb.mean()
            if float(ra.norm() * rb.norm()) == 0:
                rank.append(float(torch.allclose(ga, gb)))
            else:
                rank.append(_cosine(ra, rb))
    return {
        "cosine_similarity": sum(cosine) / len(common),
        "spectral_similarity": sum(spectral) / len(common),
        "rank_correlation": sum(rank) / len(common),
        "matched_layers": float(len(common)),
        "coverage_a": len(common) / len(a),
        "coverage_b": len(common) / len(b),
    }
