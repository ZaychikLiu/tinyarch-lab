"""Tests for the 4-in-1 Mechanistic Lenses toolkit (LogitLens, TunedLens, CodaLens, JLens)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch
from torch import nn

from tinyarch_lab import experiments
from tinyarch_lab.cli import main as cli_main
from tinyarch_lab.diagnostics import (
    TunedLens,
    capture_layer_states,
    fit_tuned_lens,
    probe_coda_lens,
    probe_jacobian_lens,
    probe_logit_lens,
    probe_tuned_lens,
    project_hidden_to_logits,
)
from tinyarch_lab.models.registry import build_model, get_preset

MICRO = dict(
    vocab_size=32,
    seq_len=8,
    d_model=32,
    n_heads=2,
    n_kv_heads=2,
    head_dim=16,
    d_ff=64,
    n_layers=4,
)


def _make_model(preset: str, **overrides):
    torch.manual_seed(42)
    cfg = get_preset(preset, **(MICRO | overrides))
    return build_model(cfg).eval()


def _make_ids(seed: int = 42, batch: int = 2, seq_len: int = 8) -> torch.Tensor:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, MICRO["vocab_size"], (batch, seq_len), generator=rng, dtype=torch.long)


@pytest.mark.parametrize("preset", ("dense_gqa", "attnres", "mhc"))
def test_logit_lens_and_capture_on_core_architectures(preset):
    model = _make_model(preset)
    ids = _make_ids()
    targets = _make_ids(seed=99)

    trace = capture_layer_states(model, ids)
    assert len(trace["states"]) == MICRO["n_layers"]
    for idx, state in enumerate(trace["states"]):
        assert state["step_index"] == idx
        assert state["layer_index"] == idx
        assert state["stage"] == "stack"
        assert state["hidden"].shape == (2, 8, MICRO["d_model"])

    # Readout helper matches model final logits on final state.
    projected_final = project_hidden_to_logits(model, trace["states"][-1]["hidden"], ids)
    assert (projected_final - trace["final_logits"]).abs().max().item() < 1e-5

    report = probe_logit_lens(model, ids, top_k=5, targets=targets)
    assert report["lens"] == "logit_lens"
    assert report["num_slots"] == MICRO["n_layers"]
    last = report["slots"][-1]
    assert last["kl_to_final"] < 1e-5
    assert last["entropy"] > 0.0
    assert last["top1_matches_final"] == 1.0
    assert len(last["top_k_tokens"]) == 5
    assert len(last["top_k_probs"]) == 5
    assert 0.0 <= last["target_prob"] <= 1.0
    assert 1.0 <= last["target_mean_rank"] <= MICRO["vocab_size"]


@pytest.mark.parametrize("rank", (None, 8))
def test_tuned_lens_step0_parity_and_fit_reduction(rank):
    model = _make_model("dense_gqa")
    ids = _make_ids(seed=11)
    batches = [_make_ids(seed=100 + i) for i in range(3)]
    orig_weights = [p.detach().clone() for p in model.parameters()]

    logit_report = probe_logit_lens(model, ids, top_k=5)
    step0_lens = TunedLens(logit_report["num_slots"], MICRO["d_model"], rank=rank)
    step0_report = probe_tuned_lens(model, step0_lens, ids, top_k=5)

    assert set(logit_report.keys()) == set(step0_report.keys())
    assert set(logit_report["slots"][0].keys()) == set(step0_report["slots"][0].keys())
    for a, b in zip(logit_report["slots"], step0_report["slots"]):
        assert abs(a["kl_to_final"] - b["kl_to_final"]) < 1e-5
        assert abs(a["js_to_final"] - b["js_to_final"]) < 1e-5
        assert a["top_k_tokens"] == b["top_k_tokens"]

    fitted_lens, summary = fit_tuned_lens(
        model,
        batches,
        steps=16,
        lr=2e-2,
        weight_decay=1e-4,
        rank=rank,
    )
    assert not model.training
    for p, before in zip(model.parameters(), orig_weights):
        assert torch.equal(p, before)
        assert p.requires_grad is True

    assert summary["final_mean_kl"] < summary["initial_mean_kl"]
    assert len(summary["per_slot_kl_before"]) == logit_report["num_slots"]
    assert len(summary["per_slot_kl_after"]) == logit_report["num_slots"]

    fitted_report = probe_tuned_lens(model, fitted_lens, ids, top_k=5)
    assert fitted_report["lens"] == "tuned_lens"
    assert set(fitted_report["slots"][0].keys()) == set(logit_report["slots"][0].keys())
    assert fitted_report["final_slot_kl_to_final"] < 1e-5


def test_coda_lens_on_prc_attnres_umolt_parcae_and_inkling():
    ids = _make_ids(seed=7)

    # 1. Core loop_prc
    prc_model = _make_model("loop_prc", loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
    prc_report = probe_coda_lens(prc_model, ids, top_k=5)
    assert prc_report["repeats"] == 3
    assert prc_report["final_pass_parity_max_abs_diff"] < 1e-4
    assert prc_report["passes"][-1]["coda_lens_kl_to_final"] < 1e-5
    assert prc_report["passes"][-1]["top1_matches_final"] == 1.0
    assert prc_report["passes"][0]["top1_changed_from_prev_pass"] == 0.0

    # 2. AttnRes + PRC
    attnres_prc = _make_model(
        "loop_prc",
        residual="attnres",
        loop_repeats=3,
        loop_prelude_layers=1,
        loop_coda_layers=1,
    )
    attnres_report = probe_coda_lens(attnres_prc, ids, top_k=5)
    assert attnres_report["final_pass_parity_max_abs_diff"] < 1e-4
    assert attnres_report["passes"][-1]["coda_lens_kl_to_final"] < 1e-5

    # 3. U-MoLT
    umolt_model = _make_model("u_molt", loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
    umolt_report = probe_coda_lens(umolt_model, ids, top_k=5)
    assert umolt_report["final_pass_parity_max_abs_diff"] < 1e-4
    assert umolt_report["passes"][-1]["coda_lens_kl_to_final"] < 1e-5

    # 4. Inkling TerminalShareLM
    ts_model = _make_model(
        "inkling_terminal_share",
        repeats=3,
        prelude_layers=1,
        coda_layers=1,
    )
    ts_trace = capture_layer_states(ts_model, ids)
    assert [s["stage"] for s in ts_trace["states"]] == [
        "prelude",
        "core",
        "core",
        "core",
        "core",
        "core",
        "core",
        "coda",
    ]
    ts_report = probe_coda_lens(ts_model, ids, top_k=5)
    assert ts_report["repeats"] == 3
    assert ts_report["final_pass_parity_max_abs_diff"] < 1e-4
    assert ts_report["passes"][-1]["coda_lens_kl_to_final"] < 1e-5

    # 5. ParcaeLM
    parcae_model = _make_model(
        "parcae_spectral",
        repeats=3,
        prelude_layers=1,
        coda_layers=1,
    )
    parcae_report = probe_coda_lens(parcae_model, ids, top_k=5)
    assert parcae_report["repeats"] == 3
    assert parcae_report["final_pass_parity_max_abs_diff"] < 1e-4
    assert parcae_report["passes"][-1]["coda_lens_kl_to_final"] < 1e-5

    # 6. Missing coda stage raises ValueError
    no_coda = _make_model("dense_gqa")
    with pytest.raises(ValueError, match="coda"):
        probe_coda_lens(no_coda, ids)


@pytest.mark.parametrize("preset", ("dense_gqa", "attnres", "block_attnres", "loop_prc"))
def test_jacobian_lens_real_models_finite_diff_and_active_push(preset):
    model = _make_model(preset)
    ids = _make_ids(seed=19)
    report = probe_jacobian_lens(
        model,
        ids,
        position=-1,
        top_k=3,
        verify_finite_diff=True,
        eps=1e-3,
    )
    assert report["lens"] == "jacobian_lens"
    assert report["max_finite_diff_abs_err"] is not None
    assert report["max_finite_diff_abs_err"] < 1e-4
    assert all(slot["causal_push_frobenius"] > 0.0 for slot in report["slots"])
    for slot in report["slots"]:
        assert set(slot["directional_push_by_token"]) == {str(t) for t in report["target_token_ids"]}
        assert set(slot["delta_push_by_token"]) == {str(t) for t in report["target_token_ids"]}


def test_jacobian_lens_detached_bypass_gives_zero_push():
    model = _make_model("dense_gqa")
    orig_block1 = model.blocks[1]

    class _DetachedBranch(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.mixer = inner.mixer
            self.mixer_type = getattr(inner, "mixer_type", "gqa")
            self.attnres = getattr(inner, "attnres", False)

        def forward(self, x, **kwargs):
            return self.inner(x.detach(), **kwargs)

    model.blocks[1] = _DetachedBranch(orig_block1)
    ids = _make_ids(seed=23)
    report = probe_jacobian_lens(model, ids, position=-1, top_k=3)
    assert report["slots"][0]["causal_push_frobenius"] == 0.0
    assert report["slots"][-1]["causal_push_frobenius"] > 0.0


def test_real_model_lenses_lab_and_cli(tmp_path, capsys):
    assert "run_real_model_lenses_lab" in experiments.__all__
    lab_res = experiments.run_real_model_lenses_lab(fast=True, seed=42)
    assert lab_res["schema"] == "tinyarch-lab-frontier-lab-v1"
    assert lab_res["status"] == "verified"
    assert all(lab_res["checks"].values()), lab_res["checks"]
    json.dumps(lab_res, allow_nan=False)

    out_path = tmp_path / "lenses_report.json"
    exit_code = cli_main(
        [
            "lenses",
            "--preset",
            "loop_prc",
            "--mode",
            "all",
            "--fit-steps",
            "4",
            "--seq-len",
            "8",
            "--output",
            str(out_path),
        ]
    )
    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["schema"] == "tinyarch-lab-lenses-cli-v1"
    assert {"logit_lens", "tuned_lens", "coda_lens", "jacobian_lens"} <= set(captured)
    assert captured["coda_lens"]["final_pass_parity_max_abs_diff"] < 1e-4
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == captured

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tinyarch_lab",
            "lenses",
            "--preset",
            "loop_prc",
            "--mode",
            "all",
            "--fit-steps",
            "4",
            "--seq-len",
            "8",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["preset"] == "loop_prc"
    assert cli_payload["logit_lens"]["final_slot_top1_matches_final"] == 1.0


def test_lens_exception_safety_and_training_mode_preservation():
    model = _make_model("dense_gqa")
    ids = _make_ids(seed=31)

    # Probe Jacobian Lens restores requires_grad, _activation_checkpointing, and training mode on error.
    model.train(True)
    if hasattr(model, "_activation_checkpointing"):
        model._activation_checkpointing = True
    for p in model.parameters():
        p.requires_grad_(True)

    with pytest.raises(ValueError, match="non-empty"):
        probe_jacobian_lens(model, ids, target_token_ids=[])

    assert model.training is True
    if hasattr(model, "_activation_checkpointing"):
        assert model._activation_checkpointing is True
    assert all(p.requires_grad is True for p in model.parameters())

    # fit_tuned_lens preserves training=True as well as training=False.
    model.train(True)
    fit_tuned_lens(model, [ids], steps=2)
    assert model.training is True

    model.train(False)
    fit_tuned_lens(model, [ids], steps=2)
    assert model.training is False


def test_lenses_primary_slots_for_final_loop_mixture_sps_gqa_and_ihc():
    ids = _make_ids(seed=37)

    # 1. final_loop_mixture and sps_gqa: JLens slots match LogitLens primary slots and FD parity holds.
    for preset in ("final_loop_mixture", "sps_gqa"):
        model = _make_model(preset)
        logit_rep = probe_logit_lens(model, ids, top_k=3)
        jlens_rep = probe_jacobian_lens(
            model,
            ids,
            position=-1,
            top_k=3,
            verify_finite_diff=True,
            eps=1e-3,
        )
        assert jlens_rep["num_slots"] == logit_rep["num_slots"]
        assert jlens_rep["max_finite_diff_abs_err"] is not None
        assert jlens_rep["max_finite_diff_abs_err"] < 1e-4

    # 2. ihc uses ihc_final_merge so final_slot_kl_to_final == 0.0.
    ihc_model = _make_model("ihc")
    ihc_rep = probe_logit_lens(ihc_model, ids, top_k=3)
    assert ihc_rep["final_slot_kl_to_final"] < 1e-5
    assert ihc_rep["final_slot_top1_matches_final"] == 1.0

    # 3. probe_coda_lens return_pass_logits flag.
    prc_model = _make_model("loop_prc", loop_repeats=3, loop_prelude_layers=1, loop_coda_layers=1)
    default_coda = probe_coda_lens(prc_model, ids, top_k=3)
    assert "pass_logits" not in default_coda
    with_logits = probe_coda_lens(prc_model, ids, top_k=3, return_pass_logits=True)
    assert len(with_logits["pass_logits"]) == 3
