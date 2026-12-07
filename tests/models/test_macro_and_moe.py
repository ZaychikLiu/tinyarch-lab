"""Causal depth, expert routing, and external-memory invariants."""

import pytest
import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.looped import LoopController
from tinyarch_lab.models.macro.memory import EngramMemory, MemoryAttentionValueAug
from tinyarch_lab.models.macro.moe import MoEFFN
from tinyarch_lab.models.macro.residual import sinkhorn_knopp


def tiny(**updates):
    return LMConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        n_layers=3,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ff=24,
        engram_table_size=31,
        engram_dim=8,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=16,
        moe_latent_dim=8,
    ).with_updates(**updates)


def assert_causal_backward(model):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = ids.clone()
    changed[:, 3:] = torch.tensor([9, 10, 11])
    model.eval()
    out = model(ids, targets=ids)
    assert out["logits"].shape == (1, 6, 24)
    assert torch.isfinite(out["loss"])
    with torch.no_grad():
        torch.testing.assert_close(out["logits"][:, :3], model(changed)["logits"][:, :3], atol=2e-6, rtol=2e-5)
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.token_embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sinkhorn_birkhoff(dtype):
    logits = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(7), dtype=dtype, requires_grad=True)
    matrix = sinkhorn_knopp(logits, n_iters=30)
    assert (matrix >= 0).all()
    torch.testing.assert_close(matrix.sum(-1), torch.ones(2, 4, dtype=dtype), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(matrix.sum(-2), torch.ones(2, 4, dtype=dtype), atol=1e-6, rtol=1e-6)
    matrix.square().sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "mode",
    [
        "prenorm",
        "postnorm",
        "deepnorm",
        "perinorm",
        "value_residual",
        "hc",
        "mhc",
        "ihc",
        "simple_hc",
        "attnres",
        "block_attnres",
    ],
)
def test_residual_forward_backward_causality(mode):
    torch.manual_seed(12)
    assert_causal_backward(ModularLM(tiny(residual=mode)))


@pytest.mark.parametrize("balance", ["aux_loss", "aux_free", "quantile", "hash"])
@pytest.mark.parametrize("kind", ["moe", "latent_moe"])
def test_moe_routing_telemetry_and_backward(balance, kind):
    torch.manual_seed(4)
    module = MoEFFN(tiny(ffn=kind, moe_balance=balance), 0)
    x = torch.randn(2, 6, 16, requires_grad=True)
    ids = torch.arange(12).reshape(2, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, aux = module(x, ids)
    assert out.shape == x.shape
    assert aux.dtype == torch.float32
    assert aux > 0 if balance == "aux_loss" else aux == 0
    assert set(module.last_telemetry) == {"moe_max_vio", "moe_load_cv", "moe_dead_frac", "moe_tie_ratio"}
    for value in module.last_telemetry.values():
        assert value.dtype == torch.float32 and torch.isfinite(value) and value >= 0
    for key in ("moe_dead_frac", "moe_tie_ratio"):
        assert module.last_telemetry[key] <= 1
    (out.float().square().mean() + aux).backward()
    assert torch.isfinite(x.grad).all()
    assert module.router.weight.grad is not None
    assert torch.isfinite(module.router.weight.grad).all()
    if balance in ("aux_free", "quantile"):
        assert module.load_counts.sum() == ids.numel() * module.top_k
        module.update_load_balance_bias()
        assert abs(module.bias.mean()) < 1e-7
        assert torch.count_nonzero(module.load_counts) == 0
        saved = module.bias.clone()
        module.update_load_balance_bias()
        torch.testing.assert_close(module.bias, saved)
    if balance == "hash":
        assert torch.equal(module.tid2eid[ids], (ids.unsqueeze(-1) + torch.arange(2)) % 4)


def test_aux_free_bias_corrects_overloaded_experts():
    module = MoEFFN(tiny(ffn="moe", moe_balance="aux_free"), 0)
    module.load_counts.copy_(torch.tensor([10.0, 2.0, 2.0, 2.0]))
    module._has_load = True
    module.update_load_balance_bias()
    assert module.bias[0] < 0 and (module.bias[1:] > 0).all()
    torch.testing.assert_close(module.bias.sum(), torch.tensor(0.0), atol=1e-8, rtol=0)


@pytest.mark.parametrize("mode", ["abcabc", "aabbcc", "prc", "ouro", "mor", "deeploop", "shift1_fbt"])
def test_loop_modes(mode):
    torch.manual_seed(9)
    config = tiny(loop_mode=mode, loop_repeats=2)
    plan = LoopController(config).execution_plan()
    expected = {
        "abcabc": [(i, s) for s in range(2) for i in range(3)],
        "aabbcc": [(i, s) for i in range(3) for s in range(2)],
        "prc": [(0, 0), (1, 0), (1, 1), (2, 1)],
        "shift1_fbt": [(i, 0) for i in range(3)],
    }
    assert plan == expected.get(mode, expected["abcabc"])
    model = ModularLM(config)
    if mode == "shift1_fbt":
        # A nonzero feedback map is necessary to actually exercise feedback causality.
        with torch.no_grad():
            model.loop.W_fb.weight.copy_(torch.eye(16) * 0.1)
    assert_causal_backward(model)


@pytest.mark.parametrize("memory", ["engram", "memory_attn"])
def test_memory_roles_gradients_and_causality(memory):
    model = ModularLM(tiny(memory_aug=memory))
    roles = model.parameter_groups_by_role()
    module = model.memory if memory == "engram" else model.value_memory
    assert isinstance(module, EngramMemory if memory == "engram" else MemoryAttentionValueAug)
    tables = list(module.tables) if memory == "engram" else [module.embedding]
    assert {id(t.weight) for t in tables} == {id(p) for p in roles["memory_no_wd"]}
    assert_causal_backward(model)
    assert all(t.weight.grad is not None and torch.isfinite(t.weight.grad).all() for t in tables)
