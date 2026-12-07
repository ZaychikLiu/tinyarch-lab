"""Mechanism controls for all eleven public frontier lab runners."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from tinyarch_lab import experiments
from tinyarch_lab.experiments import frontier_labs


@pytest.fixture
def run():
    def invoke(name, **kwargs):
        assert name in experiments.__all__
        result = getattr(experiments, name)(fast=True, **kwargs)
        assert result["schema"] == "tinyarch-lab-frontier-lab-v1"
        assert result["tier"] == "T0"
        assert result["checks"] and all(result["checks"].values()), result["checks"]
        assert result["status"] == "verified"
        json.dumps(result, allow_nan=False)
        return result["metrics"]

    return invoke


def test_representation_lottery_crosses_seeds_and_reports_paired_uncertainty(run):
    data = run("run_pretraining_representation_lottery_lab")
    arms = {"plain_ft", "logit_kl", "hidden_mse", "shuffled_geometry"}
    assert data["split_sizes"] == {"train": 16, "id": 16, "ood": 32}
    assert (data["budget_per_arm"]["pt_examples_per_step"], len(data["runs"])) == (80, 36)
    expected = {(arm, pt, ft) for arm in arms for pt in data["pt_seeds"] for ft in data["ft_seeds"]}
    assert {(r["arm"], r["pt_seed"], r["ft_seed"]) for r in data["runs"]} == expected
    for row in data["runs"]:
        assert row["teacher_pt_seed"] != row["pt_seed"]
    for split, rows in data["summary"].items():
        assert rows["plain_ft"]["paired_delta_ci95"] == [0.0, 0.0]
        assert set(rows) == arms
        for arm, row in rows.items():
            accuracy = [r[f"{split}_accuracy"] for r in data["runs"] if r["arm"] == arm]
            lo, hi = row["seed_bootstrap_ci95"]
            assert min(accuracy) <= lo <= row["mean"] <= hi <= max(accuracy)
            assert row["mean"] == pytest.approx(sum(accuracy) / len(accuracy))


def test_unembedding_lar_agreement_including_nullspace_and_scale(run):
    data = run("run_unembedding_lar_lab")
    assert data["max_exact_svd_error"] < 1e-12
    assert data["scale_invariance_error"] < 1e-12
    assert {row["zero_energy"] for row in data["zero_energy_controls"].values()} == {"inputs", "weights", "product"}
    assert data["trajectories"]["tied"] != data["trajectories"]["untied"]
    for paths in data["trajectories"].values():
        assert paths["grokking"][0]["heldout_accuracy"] < paths["grokking"][-1]["heldout_accuracy"] == 1
        assert paths["overfit"][-1]["heldout_nll"] > paths["overfit"][0]["heldout_nll"]


def test_rude_discordance_has_equal_nll_and_reversed_pairwise_order(run):
    systems = run("run_rude_discordance_lab")["systems"]
    preferred, violation = systems["prefers_valid"], systems["prefers_violation"]
    assert preferred["mean_nll"] == violation["mean_nll"]
    assert preferred["perplexity"] == violation["perplexity"]
    assert (preferred["pairwise_accuracy"], violation["pairwise_accuracy"]) == (1, 0)


def test_retrieval_tracks_correctness_and_grounding_separately(run):
    conditions = run("run_retrieval_vs_recall_lab")["conditions"]
    absent, true, decoy = (
        conditions[name]["retrieve_then_recall"] for name in ("evidence_absent", "true_evidence", "decoy_evidence")
    )
    assert (absent["unsupported_correct_rate"], absent["evidence_use_rate"]) == (0.5, 0)
    assert (true["grounded_correct_rate"], true["unsupported_correct_rate"]) == (1, 0)
    assert (decoy["accuracy"], decoy["decoy_follow_rate"]) == (0, 1)


def test_jlens_distinguishes_decodability_from_causal_dependence(run):
    data = run("run_jlens_causal_depth_lab")
    redundant, serial = data["models"]["redundant"], data["models"]["serial"]
    assert len(redundant) == len(serial) == data["depth"] - 1
    for r, s in zip(redundant, serial):
        assert r["logit_lens_accuracy"] == s["logit_lens_accuracy"] == 1
        assert r["final_state_jacobian_frobenius"] == 0
        assert s["auxiliary_to_final_logits_jacobian_frobenius"] > 0.1
        assert s["jvp_vjp_max_abs_diff"] < 1e-10
        assert s["finite_difference_max_abs_diff"] < 1e-8


def test_automata_oracles_and_grokking_mask_controls(run):
    data = run("run_formal_automata_and_grokking_labs")
    automata = data["automata"]
    assert automata["dyck2"]["examples"] == sum(4**i for i in range(7))
    assert automata["dyck2"]["stack_accepted"] == 1 + 2 + 8 + 40
    assert automata["dyck2"]["witness"] == "(]"
    assert automata["cfg"]["accepted"] == 2
    assert automata["s3"]["ab"] == [2, 0, 1]
    assert automata["s3"]["ba"] == [1, 2, 0]
    for trial in data["grokking"]:
        dense, ticket, random = (trial["runs"][arm] for arm in ("dense", "lottery_ticket", "random_mask"))
        assert dense["active_weights"] == 2 * ticket["active_weights"] == 2 * random["active_weights"]
        assert ticket["masked_max_abs_weight"] == random["masked_max_abs_weight"] == 0
        for arm in (dense, ticket, random):
            assert arm["trajectory"][-1]["step"] == trial["steps_per_arm"]
            for point in arm["trajectory"]:
                energy = point["modular_mode_energies"]
                assert len(energy) == trial["modulus"] // 2
                assert point["dominant_modular_frequency"] == energy.index(max(energy)) + 1
                assert 0 <= point["modular_fourier_energy_fraction"] <= 1


def test_loss_curve_diagnosis_uses_distinct_observables(run):
    data = run("run_loss_curve_bench_lab")
    step = data["injection_step"]
    cases = data["cases"]
    for name, case in cases.items():
        assert (case["diagnosis"], case["detected_step"]) == (name, step)
    bad = cases["bad_batch"]["trajectory"][step]
    spike = cases["logit_spike"]["trajectory"][step]
    stuck = cases["bf16_sticking"]["trajectory"][step]
    healthy = cases["healthy_schedule_transition"]["trajectory"][step]
    assert bad["train_nll"] - bad["validation_nll"] > 1 > healthy["train_nll"] - healthy["validation_nll"]
    assert spike["max_abs_logit"] > 16 > bad["max_abs_logit"]
    assert stuck["intended_update"] == healthy["intended_update"] > 0
    assert healthy["realized_update"] > stuck["realized_update"] == 0
    assert cases["bf16_sticking"]["trajectory"][-1]["validation_nll"] == stuck["validation_nll"]
    assert cases["healthy_schedule_transition"]["trajectory"][-1]["validation_nll"] < healthy["validation_nll"]


def test_consensus_converges_to_nontrivial_global_quadratic_solution(run):
    data = run("run_pisa_consensus_lab")
    assert len(data["oracle"]) == 3 and sum(map(abs, data["oracle"])) > 0.1
    assert data["consensus"] == pytest.approx(data["oracle"], abs=1e-8)
    first, *_, last = data["trajectory"]
    for key in ("primal_residual", "dual_residual", "oracle_error"):
        assert last[key] < 1e-8 < first[key]
    assert data["stationarity_residual"] < 1e-8


def test_architecture_prior_aligns_before_zero_head_first_step(run):
    rows = run("run_architecture_optimization_prior_lab")["arms"]
    assert rows["cka"]["unlabeled_cka"] > rows["unaligned"]["unlabeled_cka"]
    assert rows["diffknn"]["unlabeled_diffknn_loss"] < rows["shuffled_diffknn"]["unlabeled_diffknn_loss"]
    for row in rows.values():
        assert row["first_step_max_abs_error"] < 1e-12
        assert row["backbone_max_abs_change"] == 0
        assert 0 < row["guide_logit_update_gap"] <= row["guide_logit_update_bound"]


def test_agent_dag_context_ownership_and_phase_holdout(run):
    data = run("run_agent_latency_and_olmicro_labs")
    dag = data["step_5_dag"]
    assert dag["critical_path"] == ["plan", "check_data", "synthesize", "verify"]
    assert (dag["serial_latency_units"], dag["parallel_latency_units"]) == (23, 15)
    context = data["freehand_context"]
    assert context["before_next_call"][0] == context["after_next_call"][0]
    assert context["audit_log"]["collect"] not in context["after_next_call"]
    assert context["audit_log"]["compute"] != context["after_next_call"][-1]
    assert context["reassembled_next_call"] == context["after_next_call"]
    for row in data["olmicro_phase_forecasts"].values():
        assert 0 < row["observed_prefix_points"] < len(row["heldout_run"])
        assert row["phase_specific"]["forecast_terminal"] == pytest.approx(row["heldout_run"][-1])
        assert row["phase_specific"]["tail_rmse"] < row["pooled_phase"]["tail_rmse"]


def test_curation_geometry_andreev_and_activation_backpatch_controls(run):
    data = run("run_generative_curation_and_elr_geometry_labs")
    curation = data["atlantic_cc_dedup_order"]
    assert curation["dedup_then_curate"]["retained_ids"] == ["a", "b", "d"]
    assert curation["curate_then_dedup"]["retained_ids"] == ["a", "d"]
    geometry = data["elr_geometry"]
    assert len({(r["mixer"], r["activation"], r["optimizer"], r["schedule"]) for r in geometry}) == 16
    for row in geometry:
        assert len(row["trajectory"]) == 8
        assert all(r["effective_lr"] > 0 for r in row["trajectory"])
        assert (row["burst_hidden_peak"] < 100) == (row["activation"] == "situ_glu")
    andreev = data["andreev_sparse_attention"]
    assert andreev["enumerated_tables"] == 256
    assert [r["optimal_accuracy"] for r in andreev["fixed_support"]] == [0.5, 0.625, 0.75, 1]
    assert (andreev["address_aware_reads"], andreev["address_aware_accuracy"]) == (1, 1)
    backpatch = data["platos_key_backpatching"]
    assert backpatch["heldout_alignment_rms"] < 1e-12
    assert backpatch["queries"]["aligned_donor"] == {"donor_answer_rate": 1, "original_answer_rate": 0}
    assert backpatch["queries"]["wrong_slot"] == backpatch["queries"]["no_patch"]


def test_frontier_lab_results_repeat_and_preserve_caller_rng():
    rng = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    runner = experiments.run_agent_latency_and_olmicro_labs
    with torch.inference_mode():
        first = runner(fast=True, seed=91)
        assert torch.is_inference_mode_enabled()
    assert first == runner(fast=True, seed=91)
    assert first["metrics"] != runner(fast=True, seed=92)["metrics"]
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.get_num_threads() == threads


def test_grokking_is_independent_of_caller_default_dtype(run):
    name = "run_formal_automata_and_grokking_labs"
    expected = run(name)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert run(name) == expected
    finally:
        torch.set_default_dtype(dtype)


def test_lab_does_not_reseed_or_restore_the_callers_rng(monkeypatch):
    runner_entered, caller_drew = Event(), Event()
    cka = frontier_labs._linear_cka

    def pause(*args):
        runner_entered.set()
        assert caller_drew.wait(timeout=10)
        return cka(*args)

    rng = torch.random.get_rng_state()
    expected = torch.empty(4).uniform_(generator=torch.Generator().set_state(rng))
    monkeypatch.setattr(frontier_labs, "_linear_cka", pause)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(experiments.run_architecture_optimization_prior_lab, fast=True, seed=91)
            try:
                assert runner_entered.wait(timeout=10)
                actual = torch.empty(4).uniform_()
                state_after_draw = torch.random.get_rng_state()
            finally:
                caller_drew.set()
            assert future.result()["status"] == "verified"
        assert torch.equal(actual, expected)
        assert torch.equal(torch.random.get_rng_state(), state_after_draw)
    finally:
        torch.random.set_rng_state(rng)
