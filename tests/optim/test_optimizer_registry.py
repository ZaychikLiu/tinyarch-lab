"""Tests for the unified optimizer registry, lazy imports, and frontier optimizer stepping."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.optim.optimizers import HybridOptimizer, build_optimizer
from tinyarch_lab.optim.registry import (
    ALL_OPTIMIZERS,
    CORE_OPTIMIZERS,
    FRONTIER_OPTIMIZER_NAMES,
    OptimizerSpec,
    get_optimizer_spec,
    list_optimizers,
)


def test_registry_inventory_and_tiers():
    assert len(ALL_OPTIMIZERS) == 62
    assert len(CORE_OPTIMIZERS) == 41
    assert len(FRONTIER_OPTIMIZER_NAMES) == 21
    assert set(CORE_OPTIMIZERS).isdisjoint(FRONTIER_OPTIMIZER_NAMES)
    assert set(CORE_OPTIMIZERS) | set(FRONTIER_OPTIMIZER_NAMES) == set(ALL_OPTIMIZERS)
    assert list_optimizers() == tuple(ALL_OPTIMIZERS)
    assert list_optimizers("core") == CORE_OPTIMIZERS
    assert list_optimizers("frontier") == FRONTIER_OPTIMIZER_NAMES
    with pytest.raises(ValueError, match="Unknown optimizer tier"):
        list_optimizers("invalid")  # type: ignore[arg-type]


def test_get_optimizer_spec_exact_aliases_and_errors():
    spec = get_optimizer_spec("adamw")
    assert isinstance(spec, OptimizerSpec) and spec.tier == "core"
    assert get_optimizer_spec("Dion3").name == "dion3"
    assert get_optimizer_spec("kl-shampoo").name == "kl_shampoo"
    cov = get_optimizer_spec("Feature-Newton-Muon-Cov")
    assert cov.name == "feature_newton_muon_cov" and cov.requires_activation_hooks is True
    with pytest.raises(ValueError, match="Unknown optimizer"):
        get_optimizer_spec("nonexistent_optimizer")


@pytest.mark.parametrize("name", tuple(ALL_OPTIMIZERS))
def test_every_optimizer_spec_resolves_to_optimizer_subclass(name):
    cls = ALL_OPTIMIZERS[name].resolve()
    assert isinstance(cls, type) and (issubclass(cls, torch.optim.Optimizer) or hasattr(cls, "step"))


def test_import_registry_loads_zero_torch_or_numpy():
    code = (
        "import sys; import tinyarch_lab.optim.registry as r; "
        "assert 'torch' not in sys.modules, 'torch leaked'; "
        "assert 'numpy' not in sys.modules, 'numpy leaked'; "
        "assert len(r.ALL_OPTIMIZERS) == 62"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("name", FRONTIER_OPTIMIZER_NAMES)
def test_frontier_optimizer_build_and_one_step_update(name):
    torch.manual_seed(11)
    cfg = LMConfig(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
    )
    model = ModularLM(cfg)
    opt = build_optimizer(model, name, lr=1e-3, weight_decay=0.01)
    if name == "feature_newton_muon_cov":
        assert isinstance(opt, HybridOptimizer)
        handles = getattr(opt.optimizers[0], "_activation_hook_handles", None)
        assert isinstance(handles, list) and len(handles) > 0
    before = model.blocks[0].mixer.q_proj.weight.detach().clone()
    ids = torch.randint(0, 32, (2, 8))
    out = model(ids, targets=ids.roll(-1, dims=1))
    opt.zero_grad()
    out["loss"].backward()
    opt.step()
    after = model.blocks[0].mixer.q_proj.weight.detach()
    assert torch.isfinite(after).all()
    assert not torch.equal(before, after)
