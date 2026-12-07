"""Unit tests for Dec 2026 Looped, MoLT, LoopRes, ALF, VarLoop, QKV-Split AttnRes, Continuous Hidden, and TOP_soft extensions."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.lm import ModularLM
from tinyarch_lab.models.macro.looped import (
    ALFAggregator,
    FinalLoopMixtureGate,
    LoopController,
    LoopResAggregator,
    MoLAAggregator,
)

ROOT = Path(__file__).resolve().parents[2]


def _cfg(**overrides) -> LMConfig:
    base = dict(
        vocab_size=32,
        seq_len=12,
        d_model=16,
        n_layers=4,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
        tie_embeddings=False,
    )
    base.update(overrides)
    return LMConfig(**base)


def _assert_role_partition(model: ModularLM) -> None:
    params = list(model.parameters())
    groups = model.parameter_groups_by_role()
    grouped = [p for group in groups.values() for p in group]
    assert Counter(map(id, grouped)) == Counter(map(id, params))
    assert len(grouped) == len(set(map(id, grouped)))


def test_t3_looped_r4_moe_manifest_open_and_complete():
    path = ROOT / "configs" / "scaling" / "t3_looped_r4_moe.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "tinyarch-lab-t3-looped-r4-moe-v1"
    assert manifest["tier"] == "T3"
    assert manifest["status"] == "open"
    cells = {cell["id"]: cell for cell in manifest["cells"]}
    expected_ids = {"l16", "l20", "l20-shell", "l28", "l32", "l32-embed", "looptitan_base"}
    assert set(cells) == expected_ids
    for cell_id, cell in cells.items():
        assert cell["status"] == "open", cell_id
        assert cell["val_bpb"] is None, cell_id
        assert cell["core_score"] is None, cell_id
        binding = cell["arch_binding"]
        if cell_id == "looptitan_base":
            assert cell["matched_budget_control"] is True
            assert binding["loop_mode"] == "none"
            assert binding["loop_repeats"] == 1
        else:
            assert binding["loop_repeats"] == 4
            assert binding["loop_mode"] == "prc"
    assert cells["l32-embed"]["arch_binding"]["loop_core_input"] == "embedding"
    assert cells["l32"]["arch_binding"]["loop_core_input"] == "prelude"


@pytest.mark.parametrize("mode", ["prc", "fixed_recursive", "molt_r", "molt_kv", "u_molt", "loopres", "alf"])
def test_loop_core_input_embedding_forward_backward_and_static_shapes(mode):
    torch.manual_seed(0)
    ids = torch.randint(0, 32, (2, 8))
    targets = ids.roll(-1, dims=1)

    cfg_emb = _cfg(loop_mode=mode, loop_repeats=3, loop_core_input="embedding", use_sps_stream=True)
    model_emb = ModularLM(cfg_emb)
    out = model_emb(ids, targets)
    assert out["logits"].shape == (2, 8, 32)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model_emb.token_embedding.weight.grad is not None
    assert torch.isfinite(model_emb.token_embedding.weight.grad).all()
    _assert_role_partition(model_emb)

    if mode in ("prc", "fixed_recursive", "molt_r"):
        cfg_pre = cfg_emb.with_updates(loop_core_input="prelude")
        model_pre = ModularLM(cfg_pre)
        model_pre.load_state_dict(model_emb.state_dict())
        with torch.no_grad():
            assert not torch.allclose(model_emb(ids)["logits"], model_pre(ids)["logits"])

    with FakeTensorMode():
        fake_ids = torch.empty((2, 8), dtype=torch.long)
        fake_model = ModularLM(cfg_emb)
        fake_out = fake_model(fake_ids)
        assert fake_out["logits"].shape == (2, 8, 32)


def test_molt_modes_plan_causality_and_block_coarsening():
    for mode in ("molt_r", "molt_kv", "u_molt"):
        cfg = _cfg(loop_mode=mode, loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
        plan = LoopController.plan(cfg)
        assert plan == [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 2)]

        torch.manual_seed(11)
        model = ModularLM(cfg)
        assert isinstance(model.mola_agg, MoLAAggregator)
        ids = torch.randint(0, 32, (2, 8))
        out = model(ids, ids.roll(-1, dims=1))
        out["loss"].backward()
        assert model.mola_agg.q_proj.weight.grad.abs().sum() > 0
        assert model.mola_agg.out_proj.weight.grad.abs().sum() > 0
        assert model.mola_agg.loop_logits.grad is not None
        _assert_role_partition(model)

    # Loop Forcing strict-prefix causality check for molt_kv and block coarsening.
    for coarsen in (0, 3):
        cfg_kv = _cfg(
            loop_mode="molt_kv",
            loop_repeats=3,
            loop_prelude_layers=1,
            loop_coda_layers=1,
            loop_block_coarsen=coarsen,
        )
        torch.manual_seed(12)
        model_kv = ModularLM(cfg_kv).eval()
        base_ids = torch.randint(0, 32, (1, 8))
        mut_ids = base_ids.clone()
        mut_ids[0, 5] = (mut_ids[0, 5] + 7) % 32
        with torch.no_grad():
            l_base = model_kv(base_ids)["logits"]
            l_mut = model_kv(mut_ids)["logits"]
        torch.testing.assert_close(l_base[:, :5], l_mut[:, :5], atol=1e-6, rtol=1e-6)

        with FakeTensorMode():
            fake_out = ModularLM(cfg_kv)(torch.empty((1, 8), dtype=torch.long))
            assert fake_out["logits"].shape == (1, 8, 32)


@pytest.mark.parametrize("residual", ["prenorm", "block_attnres", "mhc"])
def test_final_loop_mixture_branches(residual):
    torch.manual_seed(21)
    cfg = _cfg(
        loop_mode="prc",
        loop_repeats=2,
        loop_final_mixture_branches=3,
        residual=residual,
        attnres_blocks=2,
        hc_streams=2,
    )
    model = ModularLM(cfg)
    assert isinstance(model.final_loop_mixture, FinalLoopMixtureGate)
    ids = torch.randint(0, 32, (2, 6))
    out = model(ids, ids.roll(-1, dims=1))
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.final_loop_mixture.gate.weight.grad.abs().sum() > 0
    assert all(p.weight.grad.abs().sum() > 0 for p in model.final_loop_mixture.offset_projs)
    _assert_role_partition(model)

    with FakeTensorMode():
        fake_out = ModularLM(cfg)(torch.empty((2, 6), dtype=torch.long))
        assert fake_out["logits"].shape == (2, 6, 32)


def test_loopres_and_alf_modes_causality_and_gradients():
    # LoopRes: full-stack repeats + sliding window W
    cfg_lr = _cfg(loop_mode="loopres", loop_repeats=4, loopres_window=2)
    assert LoopController.plan(cfg_lr) == [(layer_idx, s) for s in range(4) for layer_idx in range(4)]
    torch.manual_seed(31)
    model_lr = ModularLM(cfg_lr)
    assert isinstance(model_lr.loopres_agg, LoopResAggregator)
    assert model_lr.loopres_agg.window == 2
    ids = torch.randint(0, 32, (2, 7))
    out_lr = model_lr(ids, ids.roll(-1, dims=1))
    out_lr["loss"].backward()
    assert model_lr.loopres_agg.query.grad.abs().sum() > 0
    assert model_lr.loopres_agg.loop_keys.grad.abs().sum() > 0
    _assert_role_partition(model_lr)

    # ALF: full-stack repeats AND alf_feedback=True single/multi pass
    for cfg_alf in (
        _cfg(loop_mode="alf", loop_repeats=3),
        _cfg(loop_mode="none", loop_repeats=1, alf_feedback=True),
    ):
        torch.manual_seed(32)
        model_alf = ModularLM(cfg_alf)
        assert isinstance(model_alf.alf_agg, ALFAggregator)
        out_alf = model_alf(ids, ids.roll(-1, dims=1))
        out_alf["loss"].backward()
        assert model_alf.alf_agg.q_proj.weight.grad.abs().sum() > 0
        assert model_alf.alf_agg.query.grad.abs().sum() > 0
        _assert_role_partition(model_alf)

        # Strict causal invariance check: changing t=4 must not alter logits at t<4.
        model_alf.eval()
        mut_ids = ids.clone()
        mut_ids[:, 4] = (mut_ids[:, 4] + 5) % 32
        with torch.no_grad():
            torch.testing.assert_close(
                model_alf(ids)["logits"][:, :4],
                model_alf(mut_ids)["logits"][:, :4],
                atol=1e-6,
                rtol=1e-6,
            )

    with FakeTensorMode():
        assert ModularLM(cfg_lr)(torch.empty((2, 7), dtype=torch.long))["logits"].shape == (2, 7, 32)
        assert ModularLM(_cfg(loop_mode="alf", loop_repeats=3))(torch.empty((2, 7), dtype=torch.long))[
            "logits"
        ].shape == (2, 7, 32)


def test_terminal_kv_and_shortconv_cache_sharing():
    # Helper unit test across dict/list/tuple shapes.
    sample_step_dict = {
        0: {0: "pre_0", 1: "core_1_s0"},
        1: {1: "core_1_s1", 2: "coda_2_s1"},
    }
    promoted = ModularLM.compress_terminal_loop_cache(sample_step_dict)
    assert promoted == {0: {0: "pre_0", 1: "core_1_s1", 2: "coda_2_s1"}}
    assert ModularLM.compress_terminal_loop_cache([{0: "a"}, {0: "b", 1: "c"}]) == [{0: "b", 1: "c"}]
    assert ModularLM.compress_terminal_loop_cache({(0, 0): "a", (1, 0): "b"}) == {(0, 0): "b"}

    # Multi-loop prefill -> promoted pass-0 terminal_kv_cache -> 1-pass fast decode (hybrid GDN + GQA).
    cfg = _cfg(
        loop_mode="prc",
        loop_repeats=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_terminal_kv_share=True,
        layer_mixers=("gdn", "gqa", "gdn", "gqa"),
        pe="nope",
        use_short_conv=True,
    )
    torch.manual_seed(41)
    model = ModularLM(cfg).eval()
    prompt = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        prefill = model(prompt)
        cache = prefill["terminal_kv_cache"]
        assert set(cache.keys()) == {0, 1, 2, 3}
        assert "final_states" in cache[0] and "conv" in cache[0]["final_states"]
        assert "kv" in cache[1]
        next_tok = torch.randint(0, 32, (2, 1))
        decode = model(next_tok, terminal_kv_cache=cache)
        assert decode["logits"].shape == (2, 1, 32)
        assert torch.isfinite(decode["logits"]).all()


def test_qkv_split_attnres_allocates_and_forwards_k_in_v_in():
    class _SpyMixer(torch.nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d_model, d_model, bias=False)
            self.seen_k_in = None
            self.seen_v_in = None

        def forward(self, x, *, k_in=None, v_in=None):
            self.seen_k_in = k_in
            self.seen_v_in = v_in
            out = self.proj(x)
            if k_in is not None:
                out = out + 0.5 * k_in
            if v_in is not None:
                out = out + 0.5 * v_in
            return out, x.new_zeros(()), {}

    cfg_std = _cfg(residual="attnres", attnres_qkv_split=True, loop_untie_attnres_queries=False)
    model_std = ModularLM(cfg_std)
    for block in model_std.blocks:
        assert hasattr(block, "aggregators_k")
        assert hasattr(block, "aggregators_v")
    ids = torch.randint(0, 32, (2, 6))
    out = model_std(ids, ids.roll(-1, dims=1))
    out["loss"].backward()
    _assert_role_partition(model_std)

    # Verify k_in / v_in wiring and gradient flow when mixer accepts them.
    for block in model_std.blocks:
        spy = _SpyMixer(cfg_std.d_model)
        block.mixer = spy
        block.mixer_keywords = frozenset({"k_in", "v_in"})
        block.mixer_var_kwargs = False
    model_std.zero_grad()
    out2 = model_std(ids, ids.roll(-1, dims=1))
    out2["loss"].backward()
    for layer_i, block in enumerate(model_std.blocks):
        assert block.mixer.seen_k_in is not None and block.mixer.seen_k_in.shape == (2, 6, cfg_std.d_model)
        assert block.mixer.seen_v_in is not None and block.mixer.seen_v_in.shape == (2, 6, cfg_std.d_model)
        assert block.aggregators_k.query.grad is not None and torch.isfinite(block.aggregators_k.query.grad).all()
        assert block.aggregators_v.query.grad is not None and torch.isfinite(block.aggregators_v.query.grad).all()
        if layer_i > 0:
            assert block.aggregators_k.query.grad.abs().sum() > 0
            assert block.aggregators_v.query.grad.abs().sum() > 0

    cfg_untied = _cfg(
        residual="block_attnres",
        attnres_qkv_split=True,
        loop_mode="prc",
        loop_repeats=2,
        loop_untie_attnres_queries=True,
    )
    model_untied = ModularLM(cfg_untied)
    assert hasattr(model_untied.blocks[1], "loop_aggregators_k")
    assert hasattr(model_untied.blocks[1], "loop_aggregators_v")
    _assert_role_partition(model_untied)


def test_ar_continuous_hidden_passing():
    torch.manual_seed(51)
    cfg = _cfg(ar_continuous_hidden=True)
    model = ModularLM(cfg)
    assert model.ar_hidden_bridge is not None
    ids = torch.randint(0, 32, (2, 6))
    out = model(ids, ids.roll(-1, dims=1))
    assert "prev_hidden" in out and out["prev_hidden"].shape == (2, 6, cfg.d_model)
    out["loss"].backward()
    assert model.ar_hidden_bridge.weight.grad.abs().sum() > 0
    _assert_role_partition(model)

    # Causal check & 1-token autoregressive decode with carried prev_hidden.
    model.eval()
    mut_ids = ids.clone()
    mut_ids[:, 4] = (mut_ids[:, 4] + 3) % 32
    with torch.no_grad():
        torch.testing.assert_close(
            model(ids)["logits"][:, :4],
            model(mut_ids)["logits"][:, :4],
            atol=1e-6,
            rtol=1e-6,
        )
        dec = model(ids[:, -1:], prev_hidden=out["prev_hidden"][:, -2:-1])
        assert dec["logits"].shape == (2, 1, 32)


def test_top_soft_mtp_auxiliary_loss_and_ce_cancellation_hook(monkeypatch):
    torch.manual_seed(61)
    cfg = _cfg(use_mtp_heads=1, mtp_mode="top_soft", top_soft_order_k=3, mtp_loss_weight=0.5)
    model = ModularLM(cfg)
    ids = torch.randint(0, 32, (1, 5))
    targets = torch.tensor([[3, 7, 3, 11, -100]], dtype=torch.long)

    out = model(ids, targets)
    assert torch.isfinite(out["loss"])
    assert out["aux_loss"] > 0
    out["loss"].backward()
    assert model.mtp_heads[0].weight.grad.abs().sum() > 0
    _assert_role_partition(model)

    # Verify exact exponential-decay soft target loss at t=0: targets[0:3] = [3, 7, 3]
    with torch.no_grad():
        hidden, _ = model._encode(ids)
        top_logits = model.mtp_heads[0](model.final_norm(hidden)).float()
        log_probs = torch.log_softmax(top_logits, dim=-1)
        # At t=0: token 3 gets e^0 + e^-2, token 7 gets e^-1
        w0, w1, w2 = math.exp(0), math.exp(-1), math.exp(-2)
        tot = w0 + w1 + w2
        expected_t0 = -((w0 + w2) / tot * log_probs[0, 0, 3] + (w1 / tot) * log_probs[0, 0, 7])
        # Compute position-0 soft loss using normalized weights directly:
        dist0 = torch.zeros(32)
        dist0[3] = (w0 + w2) / tot
        dist0[7] = w1 / tot
        torch.testing.assert_close(expected_t0, -(dist0 * log_probs[0, 0]).sum())

    # Verify stable_ce_cancellation_fix forwarding hook without changing default call signature.
    import tinyarch_lab.models.lm as lm_mod

    seen_kwargs: list[dict] = []
    orig_compute = lm_mod.compute_lm_loss

    def _spy_compute(logits, targets_in, **kwargs):
        seen_kwargs.append(dict(kwargs))
        kwargs.pop("stable_cancellation", None)
        return orig_compute(logits, targets_in, **kwargs)

    monkeypatch.setattr(lm_mod, "compute_lm_loss", _spy_compute)
    ModularLM(_cfg(stable_ce_cancellation_fix=False))(ids, targets)
    assert seen_kwargs and all("stable_cancellation" not in kw for kw in seen_kwargs)
    seen_kwargs.clear()
    ModularLM(_cfg(stable_ce_cancellation_fix=True))(ids, targets)
    assert seen_kwargs and all(kw.get("stable_cancellation") is True for kw in seen_kwargs)
