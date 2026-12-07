"""CPU mechanism regressions for recurrent experts and fair optimizer/RL controls."""

import pytest

from tinyarch_lab.experiments.conjectures import run_conjecture
from tinyarch_lab.experiments.export_data import run_gym_demo

NEW_LABS = (
    "loop_moe_router_specialization_vs_collapse",
    "loop_kv_augmentation_idempotence_and_cache_oracle",
    "loop_residual_conditioning_and_depth_stability",
    "mor_moe_joint_routing_and_fragmentation",
    "sparse_moe_algorithmic_vs_executed_flops_audit",
    "mla_qknorm_absorption_and_loop_count_params_oracle",
)


@pytest.mark.parametrize("lab", NEW_LABS)
def test_loop_oracles_execute(lab):
    result = run_conjecture(lab, fast=True)
    assert result["verdict"] == "verified"
    metrics = result["metrics"]
    if lab == NEW_LABS[0]:
        rows = metrics["comparisons"]
        assert rows["collapsed_shared"]["moe_dead_frac"] == 0.75
        assert rows["specialized_per_step"]["cross_loop_jaccard"] == 0
    elif lab == NEW_LABS[1]:
        assert all(
            row["reuse_max_abs_diff"] < 1e-4 and row["cache_mutation_max_abs_diff"] == 0 for row in metrics.values()
        )
    elif lab == NEW_LABS[2]:
        assert all(
            row["conditioning_gradient_norm"] > 0 and row["conditioning_logit_change"] > 1e-5
            for row in metrics.values()
        )
    elif lab == NEW_LABS[3]:
        assert [row["active_tokens"] for row in metrics["steps"]] == [8, 6, 5]
        assert metrics["steps"][-1]["fragmentation_fraction"] > 0
    elif lab == NEW_LABS[4]:
        assert all(
            row["algorithmic_flops_per_token"] < row["executed_reference_flops_per_token"] for row in metrics["sweep"]
        )
    else:
        counts = metrics["loop_counts"]
        assert all(row["effective_depth"] == row["execution_plan_depth"] for row in counts)
        assert counts[-1]["params_dense_equiv"] > counts[0]["params_dense_equiv"]


def test_rl_multi_token_reuse_exercises_distinct_clipping():
    rows = run_conjecture("rlvr_mismatch_tis_gspo_rzero", fast=True)["metrics"]["0.0"]
    for key in ("gspo", "cispo"):
        row = rows[key]
        assert row["completion_tokens"] == 4 and row["inner_updates"] == 2
        assert row["kl_coef"] == 0 and not row["use_tis"]
        assert max(row["curves"]["max_policy_ratio_deviation"]) > 0.2
        assert row["curves"]["token_clip_fraction"] != row["curves"]["sequence_clip_fraction"]
    assert rows["gspo"]["curves"]["kl"] != rows["cispo"]["curves"]["kl"]


def test_muon_comparison_uses_common_spectral_scale():
    rows = run_conjecture("muon_momentum_warmup_and_contra_soft", fast=True)["metrics"]
    first = [row["update_norm_curve"][0] for row in rows.values()]
    assert all(row["update_scale"] == "unit_spectral" for row in rows.values())
    assert first[0] == pytest.approx(first[1], rel=1e-5)
    assert first[0] == pytest.approx(first[2], rel=1e-5)
    # Contra singular gains are bounded by 1.25; the NS reference is approximate.
    assert 1 < first[3] / first[0] < 1.35


def test_hybrid_learning_uses_group_lr_and_matching_audit(monkeypatch):
    import torch

    observed = []
    original = torch.optim.AdamW.step

    def capture(optimizer, *args, **kwargs):
        observed.append([group["lr"] for group in optimizer.param_groups])
        return original(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture)
    result = run_conjecture("hybrid_competing_learning", fast=True)["metrics"]
    assert result["cost_audit"]["optimizer"] == "adamw"
    assert result["cost_audit"]["flops_per_token"] == result["cost_audit"]["flops_per_token_by_optimizer"]["adamw"]
    rows = result["comparisons"]
    assert rows["temporary_linear_throttle"]["linear_lr_first_half"] == 0.0002
    assert rows["standard_lr"]["linear_lr_first_half"] == 0.002
    assert rows["standard_lr"]["val_bpb"] != rows["temporary_linear_throttle"]["val_bpb"]
    assert rows["standard_lr"]["steps"] >= 24
    assert any(len(rates) == 3 and rates[1] == 0.0002 for rates in observed)


def test_gym_real_worker_passes_and_verifies_evidence():
    result = run_gym_demo()
    assert result["smoke_passed"] and result["evidence_verified"]
    assert result["check_status"] == "completed"
    assert result["budget_after"]["spent_flops"] > 0
