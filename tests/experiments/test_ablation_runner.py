"""Paired mechanism controls, optimizer accounting, and recurrent expert factorials."""

import pytest
import torch


def test_tied_short_convolution_matches_untied_activation():
    from tinyarch_lab.models.mixers.modifiers import CausalShortConv1d, TiedKVShortConv

    torch.manual_seed(3)
    untied = CausalShortConv1d(8)
    tied = TiedKVShortConv(8)
    tied.conv.load_state_dict(untied.conv.state_dict())
    k, v = torch.randn(2, 11, 8), torch.randn(2, 11, 8)
    actual_k, actual_v = tied(k, v)
    torch.testing.assert_close(actual_k, untied(k), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual_v, untied(v), atol=1e-6, rtol=1e-6)


def test_recurrent_expert_suite_controls_are_explicit():
    from tinyarch_lab.experiments.ablations import ABLATION_SUITES

    factorial = ABLATION_SUITES["loop_moe_2x2_factorial"]
    assert len(factorial["arms"]) == 6
    assert factorial["arms"]["Untied Depth-Matched Dense"]["n_layers"] == 6
    assert factorial["arms"]["Untied Depth-Matched MoE"] == dict(n_layers=6, ffn="moe")
    designs = ABLATION_SUITES["looped_moe_design_space"]["arms"]
    assert len(designs) == 10
    assert designs["LOOM (Per-Step Router + PostNorm)"] == dict(moe_loop_router_mode="per_step", moe_post_norm=True)
    residuals = ABLATION_SUITES["residual_highways_x_looped_moe"]["arms"]
    assert residuals["Block-AttnRes (Untied Q)"]["loop_untie_attnres_queries"]
    assert len(residuals) == 9
    assert len(ABLATION_SUITES["cross_axis_hybrid_and_memory_loop_moe"]["arms"]) == 8


def test_optimizer_calibrated_comparison_discloses_real_costs():
    from tinyarch_lab.experiments.ablations import run_ablation_suite
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost

    result = run_ablation_suite("optimizer_comparison", fast=True, steps=1)
    rows = result["results"]
    anchor_row = next(r for r in rows if r["arm"] == result["anchor_arm"])
    anchor = anchor_row["flops_per_token"]
    assert result["comparison_basis"] == "iso_flops"
    base_audit = audit_model_cost(
        LMConfig(**anchor_row["config"]), optimizer_step_tokens=anchor_row["optimizer_step_tokens"]
    )
    assert len({LMConfig(**row["uncalibrated_config"]).fingerprint for row in rows}) == 1
    for row in rows:
        key = OPTIMIZER_COST_KEYS[row["factor_settings"]["optimizer"]]
        audit = audit_model_cost(LMConfig(**row["config"]), optimizer_step_tokens=row["optimizer_step_tokens"])
        assert row["compute_eligible"] and row["rel_flops_err"] <= 0.015
        assert row["admitted"] is False and str(row["comparison_status"]).startswith("descriptive_only")
        assert row["flops_per_token"] == pytest.approx(audit["flops_per_token_by_optimizer"][key])
        assert row["rel_flops_err"] == pytest.approx(abs(row["flops_per_token"] / anchor - 1))
    assert any(
        abs(
            base_audit["flops_per_token_by_optimizer"][OPTIMIZER_COST_KEYS[row["factor_settings"]["optimizer"]]]
            / anchor
            - 1
        )
        > 0.015
        for row in rows
    )


def test_recurrent_expert_factorial_interaction_and_cost_admission():
    from tinyarch_lab.experiments.ablations import run_ablation_suite

    result = run_ablation_suite("loop_moe_2x2_factorial", fast=True, steps=1)
    rows = {row["arm"]: row for row in result["results"]}
    expected = (rows["MoE PRC (2x)"]["val_bpb"] - rows["MoE (1x)"]["val_bpb"]) - (
        rows["Dense PRC (2x)"]["val_bpb"] - rows["Dense (1x)"]["val_bpb"]
    )
    assert result["delta_interaction"] == pytest.approx(expected)
    for row in rows.values():
        assert row["compute_eligible"]
        assert row["admitted"] is False and str(row["comparison_status"]).startswith("descriptive_only")
        assert row["rel_flops_err"] <= 0.015
        assert row["cost_basis"] == "algorithmic_top_k"
        assert row["flops_per_token"] == row["algorithmic_flops_per_token"]
        assert row["executed_reference_flops_per_token"] >= row["algorithmic_flops_per_token"]
    assert rows["MoE PRC (2x)"]["effective_depth"] == rows["Untied Depth-Matched MoE"]["effective_depth"] == 6
