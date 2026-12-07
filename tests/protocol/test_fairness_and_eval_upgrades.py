"""Batch B tests: fairness protocol, confounder detection, extended ablations, eval & scaling configs."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tinyarch_lab.audit_run import digest as record_digest
from tinyarch_lab.checks.public import check_public_repo
from tinyarch_lab.data.core_eval import (
    CODING_AGENTIC_TASKS,
    CORE_22_SCHEMA_NAME,
    CORE_22_TASKS,
    REFERENCE_DCLM_CORE_22_IDS,
    evaluate_core22,
    evaluate_generative_em,
    evaluate_long_context,
)
from tinyarch_lab.data.diagnostics import (
    audit_glitch_token_embeddings,
    check_chat_template_incremental_parity,
)
from tinyarch_lab.data.pipeline import WeightedMixtureDataset, pack_sequences_varlen
from tinyarch_lab.data.tokenizer import ByteTokenizer
from tinyarch_lab.evaluate import (
    compute_cot_telemetry,
    compute_loss_bmk_spearman_rho,
    evaluate,
    generate,
)
from tinyarch_lab.experiments.ablations import (
    ABLATION_SUITES,
    ALL_ABLATION_SUITES,
    EXTENDED_ABLATION_SUITES,
    get_ablation_suite,
    list_ablation_suites,
    run_ablation_suite,
)
from tinyarch_lab.experiments.fair_sweep import (
    check_early_stop_rank_correlation,
    select_anchored_lr,
)
from tinyarch_lab.experiments.runner import (
    _calibrate_micro_config,
    run_isoflop_shootout,
    run_scaling_ladder_demo,
)
from tinyarch_lab.export_run import check as check_sealed_exports
from tinyarch_lab.models.registry import build_model, get_preset
from tinyarch_lab.protocol.compute import audit_model_cost
from tinyarch_lab.protocol.fairness import (
    apply_holm_bonferroni_to_ledgers,
    detect_config_confounders,
    evaluate_fairness_ledger,
    strict_fairness_kwargs,
)
from tinyarch_lab.protocol.spec import PROTOCOLS, Protocol
from tinyarch_lab.runtime.checkpoint import save_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def test_protocol_extensions_and_longctx_batch_v1():
    base = PROTOCOLS["tinyarch-scale-2k-v1"]
    rebuilt = Protocol(
        name=base.name,
        version=base.version,
        seq_len=base.seq_len,
        vocab_size=base.vocab_size,
        global_batch_tokens=base.global_batch_tokens,
        total_tokens=base.total_tokens,
        optimizer=base.optimizer,
        precision=base.precision,
        seed=base.seed,
        lr_schedule=base.lr_schedule,
    )
    assert rebuilt.fingerprint == base.fingerprint
    assert rebuilt.tpp_basis == "active"
    assert rebuilt.iwd_mode == "standard"
    assert rebuilt.grad_norm_threshold == 100.0

    mutated = Protocol(
        name=base.name,
        version=base.version,
        seq_len=base.seq_len,
        vocab_size=base.vocab_size,
        global_batch_tokens=base.global_batch_tokens,
        total_tokens=base.total_tokens,
        unique_tokens=100_000,
        max_epochs=2.0,
        tie_embeddings=True,
        tpp_basis="total_non_embedding",
        iwd_mode="elr_matched",
        update_rms_target=0.02,
        eval_cot_max_tokens=4096,
        per_byte_flops_aligned=True,
        grad_norm_threshold=50.0,
    )
    assert mutated.fingerprint != base.fingerprint

    lctx = PROTOCOLS["longctx-32k-batch-v1"]
    assert lctx.seq_len == 32768
    assert lctx.global_batch_tokens >= 131072


def test_confounder_detector_strict_fairness_and_regime_holm():
    anchor = get_preset("dense_gqa").with_updates(seq_len=64, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2)
    clean_cand = anchor.with_updates(ffn="swiglu", d_ff=128)
    clean_rep = detect_config_confounders(anchor, clean_cand, declared_axes={"d_ff"})
    assert clean_rep["confounder_free"] is True
    assert clean_rep["undeclared_changes"] == {}

    bundled_cand = anchor.with_updates(d_ff=128, pe="nope", norm="peri_rmsnorm")
    bundled_rep = detect_config_confounders(anchor, bundled_cand, declared_axes={"d_ff"})
    assert bundled_rep["confounder_free"] is False
    assert set(bundled_rep["undeclared_changes"]) == {"pe", "norm"}

    strict_kw = strict_fairness_kwargs()
    assert strict_kw["strict_triple_alignment"] is True
    assert strict_kw["require_per_arm_hpo"] is True
    assert strict_kw["enforce_confounder_free"] is True

    common_kwargs = dict(
        rel_flops_err=0.002,
        rel_tokens_err=0.0,
        rel_params_err=0.02,
        cache_bytes_ratio=1.0,
        anchor_protocol_valid=True,
        anchor_above_noise_floor=True,
        losses=[2.0, 1.8, 1.6],
        final_loss=1.6,
        max_grad_norm=5.0,
        candidate_scores=[1.20, 1.21, 1.19, 1.22, 1.18, 1.20, 1.21, 1.19],
        baseline_scores=[1.70, 1.72, 1.69, 1.71, 1.68, 1.70, 1.72, 1.69],
        random_chance_floor=4.0,
        paired_bootstrap={"mean_diff": -0.5, "ci_low": -0.55, "ci_high": -0.45, "p_value": 0.001, "significant": True},
        lr_tuned=True,
        anchor_lr_tuned=True,
        eval_mode="unweighted_bpb_probe",
        probe_loss_weight_eval=1.0,
        serving_telemetry={"prefill_tok_s": 1200.0, "decode_tok_s": 180.0},
    )

    good = evaluate_fairness_ledger(
        **common_kwargs,
        strict_triple_alignment=True,
        max_rel_total_params_ratio=2.0,
        candidate_audit={"params_total": 120, "flops_per_token": 100.0},
        anchor_audit={"params_total": 100, "flops_per_token": 100.0},
        cumulative_flops=1000.0,
        expected_cumulative_flops=1000.0,
        require_per_arm_hpo=True,
        wd_tuned=True,
        update_rms_aligned=True,
        enforce_confounder_free=True,
        confounder_report=clean_rep,
        candidate_bytes_seen=10_000,
        anchor_bytes_seen=10_000,
        max_rel_per_byte_flops_err=0.05,
        candidate_cost_mode="executed",
        anchor_cost_mode="executed",
        protocol_name="p1",
    )
    assert good.admitted is True
    assert good.details["serving_telemetry"]["decode_tok_s"] == 180.0
    assert good.details["per_byte"]["per_byte_flops_err"] == pytest.approx(0.0)

    bad_mode = evaluate_fairness_ledger(
        **common_kwargs,
        candidate_cost_mode="algorithmic",
        anchor_cost_mode="executed",
    )
    assert bad_mode.admitted is False
    assert any("cost_mode_mismatch" in r for r in bad_mode.disqualification_reasons)

    bad_triple = evaluate_fairness_ledger(
        **{**common_kwargs, "cache_bytes_ratio": 2.0},
        strict_triple_alignment=True,
    )
    assert any("triple_alignment_failed" in r for r in bad_triple.disqualification_reasons)

    bad_conf = evaluate_fairness_ledger(
        **common_kwargs,
        enforce_confounder_free=True,
        confounder_report=bundled_rep,
    )
    assert any("undeclared_confounders_detected" in r for r in bad_conf.disqualification_reasons)

    bad_hpo = evaluate_fairness_ledger(
        **{**common_kwargs, "lr_tuned": False},
        require_per_arm_hpo=True,
        wd_tuned=False,
        update_rms_aligned=False,
    )
    reasons = " ".join(bad_hpo.disqualification_reasons)
    assert "per_arm_hpo_required" in reasons
    assert "wd_not_tuned" in reasons
    assert "update_rms_misaligned" in reasons

    l1 = {
        "admitted": True,
        "statistically_significant": True,
        "eval_mode": "m1",
        "details": {
            "protocol_name": "p1",
            "cost_mode": "executed",
            "statistics": {"paired_bootstrap": {"p_value": 0.03}},
        },
    }
    l2 = {
        "admitted": True,
        "statistically_significant": True,
        "eval_mode": "m2",
        "details": {
            "protocol_name": "p2",
            "cost_mode": "algorithmic",
            "statistics": {"paired_bootstrap": {"p_value": 0.03}},
        },
    }
    apply_holm_bonferroni_to_ledgers([l1, l2], alpha=0.05, partition_by_regime=True)
    assert l1["details"]["statistics"]["fwer_num_tests"] == 1
    assert l1["details"]["statistics"]["p_value_adjusted"] == pytest.approx(0.03)
    assert l1["statistically_significant"] is True
    assert l2["statistically_significant"] is True


def test_fairness_hardening_immutability_and_missing_evidence():
    base_kwargs = dict(
        rel_flops_err=0.002,
        cumulative_flops_err=0.004,
        rel_tokens_err=0.0,
        rel_params_err=0.02,
        losses=[2.0, 1.8, 1.6],
        max_grad_norm=5.0,
        candidate_scores=[1.20, 1.21, 1.19, 1.22],
        baseline_scores=[1.70, 1.72, 1.69, 1.71],
        random_chance_floor=4.0,
        paired_bootstrap={"mean_diff": -0.5, "ci_low": -0.55, "ci_high": -0.45, "p_value": 0.03, "significant": True},
        lr_tuned=True,
        anchor_lr_tuned=True,
        eval_mode="unweighted_bpb_probe",
        protocol_name="p1",
    )
    # 1. apply_holm_bonferroni_to_ledgers must not mutate frozen FairnessLedger.details
    led_a = evaluate_fairness_ledger(**base_kwargs)
    led_b = evaluate_fairness_ledger(**base_kwargs)
    orig_a_stats = dict(led_a.details["statistics"])
    updated = apply_holm_bonferroni_to_ledgers([led_a, led_b], alpha=0.05)
    assert led_a.details["statistics"] == orig_a_stats
    assert "p_value_adjusted" not in led_a.details["statistics"]
    assert updated[0].details["statistics"]["fwer_method"] == "holm_bonferroni"
    assert updated[0].details["statistics"]["p_value_adjusted"] == pytest.approx(0.06)

    # 2. partition_by_regime=True uses regime stratum size (0 when no non-anchor p-values in that regime)
    anchor_r1 = evaluate_fairness_ledger(
        **{**base_kwargs, "is_anchor": True, "baseline_scores": None, "paired_bootstrap": None, "protocol_name": "r1"}
    )
    cand_r2 = evaluate_fairness_ledger(**{**base_kwargs, "protocol_name": "r2"})
    part = apply_holm_bonferroni_to_ledgers([anchor_r1, cand_r2], alpha=0.05, partition_by_regime=True)
    assert part[0].details["statistics"]["fwer_num_tests"] == 0
    assert part[1].details["statistics"]["fwer_num_tests"] == 1

    # 3. Missing evaluation evidence cannot yield protocol_valid=True / WITHIN_NOISE
    for drop_key in ("candidate_scores", "baseline_scores", "random_chance_floor"):
        kw = dict(base_kwargs)
        kw[drop_key] = None
        if drop_key == "baseline_scores":
            kw["paired_bootstrap"] = None
        missing = evaluate_fairness_ledger(**kw)
        assert missing.protocol_valid is False
        assert missing.badge == "DISQUALIFIED"

    # 4. Infer cost_mode from candidate_audit/anchor_audit cost_basis
    inferred_mismatch = evaluate_fairness_ledger(
        **base_kwargs,
        candidate_audit={"cost_basis": "algorithmic_top_k"},
        anchor_audit={"cost_basis": "executed_reference"},
    )
    assert "cost_mode_mismatch" in inferred_mismatch.disqualification_reasons
    assert inferred_mismatch.protocol_valid is False

    # 5. require_per_arm_hpo=True requires anchor_lr_tuned=True on non-anchor arms (None fails)
    missing_anchor_hpo = evaluate_fairness_ledger(
        **{**base_kwargs, "anchor_lr_tuned": None},
        require_per_arm_hpo=True,
    )
    assert "per_arm_hpo_required" in missing_anchor_hpo.disqualification_reasons
    assert missing_anchor_hpo.protocol_valid is False


def test_fair_sweep_elr_matched_and_rank_correlation():
    corr_ok = check_early_stop_rank_correlation([1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 3.1, 4.1], schedule_compressed=True)
    assert corr_ok["rank_preserved"] is True
    assert corr_ok["rank_inversion_detected"] is False
    assert corr_ok["spearman_rho"] == pytest.approx(1.0)

    corr_inv = check_early_stop_rank_correlation([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], schedule_compressed=True)
    assert corr_inv["rank_preserved"] is False
    assert corr_inv["rank_inversion_detected"] is True
    assert corr_inv["spearman_rho"] == pytest.approx(-1.0)

    def trial_fn(lr: float, wd: float, steps: int, seed: int) -> dict:
        elr = lr * wd
        val = abs(lr - 2e-3) * 100.0 + abs(elr - 2e-4) * 500.0 + 1.0 / (steps + 1)
        return {"val_bpb": val, "tokens_seen": steps * 64, "seed": seed, "health": {"healthy": True}}

    hpo = select_anchored_lr(
        trial_fn,
        lr_grid=(1e-3, 2e-3, 4e-3),
        wd_grid=(0.05, 0.1),
        total_steps=8,
        rungs=[4, 8],
        eta=2,
        seed=42,
        step_flops=1e5,
        elr_matched=True,
        top_rung_seeds=(42, 43),
    )
    assert hpo["elr_matched"] is True
    assert hpo["wd_tuned"] is True
    assert hpo["top_rung_seeds"] == [42, 43]
    assert hpo["best_elr"] == pytest.approx(hpo["best_lr"] * hpo["best_weight_decay"])


def test_runner_strict_calibration_and_scaling_ladder():
    anchor = get_preset("dense_gqa").with_updates(seq_len=32, d_model=48, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=96)
    cand = get_preset("dense_gqa").with_updates(seq_len=32, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=64)
    anchor_cost = audit_model_cost(anchor, optimizer_step_tokens=256)["flops_per_token"]
    calibrated, cal_info = _calibrate_micro_config(
        cand,
        anchor_cost,
        optimizer_step_tokens=256,
        freeze_head_dim=True,
        min_ffn_ratio=2.0,
    )
    assert calibrated.head_dim == cand.head_dim
    assert calibrated.d_ff >= 2.0 * calibrated.d_model
    assert "rel_error" in cal_info

    iso = run_isoflop_shootout(
        presets=("dense_gqa", "gdn"),
        fast=True,
        steps=2,
        crn_seeds=(42, 43),
        strict_fairness=True,
        enforce_triple_alignment=True,
        per_arm_hpo=True,
        run_mds6_all_seeds=True,
    )
    for row in iso["results"]:
        assert "tpp" in row and "total_tpp" in row
        assert "confounder_report" in row
        assert "params_active_non_embedding" in row
        assert "algorithmic_flops_per_token" in row
        assert "executed_reference_flops_per_token" in row
        assert "mds6_by_seed" in row

    ladder = run_scaling_ladder_demo(
        widths=(16, 24, 32),
        steps=2,
        run_mds6_all_seeds=True,
    )
    assert ladder["results"]
    assert "fit" in ladder["results"][0]
    assert all("mds6" in rung for rung in ladder["results"][0]["rungs"])
    assert any("scaled_lr" in pt and "scaled_weight_decay" in pt for pt in ladder["results"][0]["fit_points"])


def test_ablations_preserve_24_and_add_6_extended_suites():
    assert len(ABLATION_SUITES) >= 24
    assert len(EXTENDED_ABLATION_SUITES) == 6
    assert len(ALL_ABLATION_SUITES) == 30
    assert len(list_ablation_suites(include_extended=False)) == 24
    assert len(list_ablation_suites(include_extended=True)) == 30
    assert set(EXTENDED_ABLATION_SUITES) == {
        "horizon_tpp_and_repeat_ablation",
        "linear_state_size_and_norm_ablation",
        "hybrid_ratio_and_placement_ablation",
        "sparse_indexer_and_budget_ablation",
        "loop_structure_and_optimizer_ablation",
        "depth_scaling_and_residual_ablation",
    }
    assert get_ablation_suite("loop_structure_and_optimizer_ablation")["strict_triple_alignment"] is True

    res = run_ablation_suite("horizon_tpp_and_repeat_ablation", fast=True, steps=2, width=16)
    for row in res["results"]:
        assert "tpp" in row and "total_tpp" in row
        assert "confounder_report" in row
        assert row["fairness"]["details"]["thresholds"]["grad_norm_threshold"] == 100.0


@pytest.mark.slow
def test_extended_ablation_suites_all_train():
    # Verify remaining extended suite plans construct and train cleanly without duplicating horizon_tpp.
    for name in EXTENDED_ABLATION_SUITES:
        if name == "horizon_tpp_and_repeat_ablation":
            continue
        res_ext = run_ablation_suite(name, fast=True, steps=2, width=32, crn_seeds=(42,))
        assert res_ext["suite"] == name
        assert len(res_ext["results"]) == len(EXTENDED_ABLATION_SUITES[name]["arms"])


def test_pipeline_doc_boundaries_repeat_warnings_and_schedule():
    docs_a = [[10, 11, 12], [20, 21, 22, 23]]
    docs_b = [[30, 31, 32]]

    def sched(step: int) -> dict[str, float]:
        return {"a": 1.0, "b": 0.0} if step < 3 else {"a": 0.0, "b": 1.0}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = WeightedMixtureDataset(
            {"a": (docs_a, 0.5), "b": (docs_b, 0.5)},
            seq_len=8,
            seed=7,
            preserve_doc_boundaries=True,
            eos_token_id=2,
            max_repeat_epochs=1,
            schedule_fn=sched,
        )
        it = iter(ds)
        first_batch = [next(it) for _ in range(3)]
        second_batch = [next(it) for _ in range(3)]

    assert all(isinstance(doc, list) and doc[-1] == 2 for doc in first_batch)
    assert all(doc[0] in (10, 20) for doc in first_batch)
    assert all(doc[0] == 30 for doc in second_batch)
    assert len(ds.repeat_warnings) >= 1
    assert any(w["exceeded_max_repeat_epochs"] for w in ds.repeat_warnings)
    assert any(isinstance(c.message, RuntimeWarning) for c in caught)

    packed = pack_sequences_varlen(first_batch + second_batch, max_seq_len=8, eos_id=2, append_eos=True)
    assert packed["cu_seqlens"][0].item() == 0
    assert len(packed["cu_seqlens"]) == 7


def test_eval_core22_generative_longctx_diagnostics_and_configs(tmp_path):
    assert len(CORE_22_TASKS) == 22
    assert len(REFERENCE_DCLM_CORE_22_IDS) == 22
    assert set(t["id"] for t in CORE_22_TASKS) != set(REFERENCE_DCLM_CORE_22_IDS)
    assert CORE_22_SCHEMA_NAME == "tinyarch_core22"

    cfg = get_preset("dense_gqa").with_updates(
        seq_len=16, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, vocab_size=64
    )
    model = build_model(cfg).eval()
    c22 = evaluate_core22(model, smoke=True, tokenizer=ByteTokenizer())
    assert c22["schema_name"] == "tinyarch_core22"
    assert c22["num_tasks_evaluated"] == 22

    gen_em = evaluate_generative_em(model, tasks=[t["id"] for t in CODING_AGENTIC_TASKS[:2]], smoke=True)
    assert gen_em["schema"] == "tinyarch-lab-generative-em-v1"
    assert 0.0 <= gen_em["pass_at_k"] <= 1.0
    assert 0.0 <= gen_em["pass_pow_k"] <= 1.0

    lctx = evaluate_long_context(model, seq_lengths=(16,), mode="natural_multikey", strict_length=True)
    row_16 = lctx["results"]["16"]
    assert "multikey3_acc" in row_16
    assert "long_ppl_filtered" in row_16
    assert row_16["mode"] == "natural_multikey"

    parity_ok = check_chat_template_incremental_parity(ByteTokenizer())
    assert parity_ok["passed"] is True

    class BrokenChatTokenizer:
        def apply_chat_template(self, msgs, tokenize=True):
            toks = [len(msgs)] + [ord(c) for m in msgs for c in m["content"]]
            return toks if tokenize else str(toks)

    parity_bad = check_chat_template_incremental_parity(BrokenChatTokenizer())
    assert parity_bad["passed"] is False

    emb_clean = audit_glitch_token_embeddings(model)
    assert emb_clean["passed"] is True
    with torch.no_grad():
        model.token_embedding.weight[0].zero_()
        model.token_embedding.weight[1].fill_(50.0)
    emb_dirty = audit_glitch_token_embeddings(model)
    assert emb_dirty["passed"] is False
    assert emb_dirty["num_dead_tokens"] >= 1
    assert emb_dirty["num_outlier_tokens"] >= 1

    # Checkpoint evaluate + heldout_val + audits + CoT telemetry + spearman rho
    data_dir = tmp_path / "shards"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "dev").mkdir()
    (data_dir / "heldout_val").mkdir()
    (data_dir / "train" / "s.txt").write_text("alpha beta gamma delta epsilon zeta\n", encoding="utf-8")
    (data_dir / "dev" / "s.txt").write_text("theta iota kappa lambda mu nu xi\n", encoding="utf-8")
    (data_dir / "heldout_val" / "s.txt").write_text("omicron pi rho sigma tau upsilon phi\n", encoding="utf-8")

    ckpt_cfg = get_preset("dense_gqa").with_updates(
        seq_len=16, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, vocab_size=259
    )
    ckpt_model = build_model(ckpt_cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    proto_dict = {"seed": 42, "tokenizer": ByteTokenizer().fingerprint}
    proto_hash = hashlib.sha256(json.dumps(proto_dict, sort_keys=True).encode()).hexdigest()
    opt = torch.optim.SGD(ckpt_model.parameters(), lr=1e-2)
    save_checkpoint(
        ckpt_dir,
        ckpt_model,
        opt,
        {"step": 1, "config": ckpt_cfg.to_dict(), "protocol": proto_dict},
        model_hash=ckpt_cfg.fingerprint,
        protocol_hash=proto_hash,
        mode="research",
    )

    args = SimpleNamespace(
        checkpoint=str(ckpt_dir),
        dataset="shards",
        data_dir=str(data_dir),
        tokenizer="byte",
        binary_dtype=None,
        seed=42,
        max_docs=256,
        probes=True,
        run_audits=True,
        trial_successes=[[True, False], [False, True]],
        pass_k=2,
        cot_generations=[[10, 11, 12, 10, 11, 12], [5, 6, 2]],
        eos_token_id=2,
        eval_cot_max_tokens=16,
        benchmark_history={"losses": [3.0, 2.0, 1.0], "scores": [0.2, 0.5, 0.8]},
        output=None,
    )
    ev = evaluate(args)
    assert "heldout_val_metrics" in ev
    assert "audits" in ev and "min_k_percent_pp" in ev["audits"]
    assert ev["pass_at_k_metrics"]["pass@k"] == pytest.approx(1.0)
    assert ev["cot_telemetry"]["cot_tokens_mean"] == pytest.approx(4.5)
    assert ev["loss_bmk_spearman_rho"] == pytest.approx(1.0)
    assert compute_loss_bmk_spearman_rho([3.0, 2.0, 1.0], [0.2, 0.5, 0.8]) == pytest.approx(1.0)
    assert (
        compute_cot_telemetry([[1, 2, 3, 4, 1, 2, 3, 4]], eos_token_id=None, max_new_tokens=8)["repeat_ngram_rate"] > 0
    )

    gen_res = generate(
        SimpleNamespace(
            checkpoint=None,
            preset="dense_gqa",
            tokens="1,2,3",
            prompt="",
            temperature=0.0,
            max_new_tokens=4,
            seed=7,
            eos_token_id=None,
        )
    )
    assert "cot_telemetry" in gen_res

    t2 = json.loads((ROOT / "configs" / "scaling" / "t2_50b.json").read_text(encoding="utf-8"))
    t3 = json.loads((ROOT / "configs" / "scaling" / "t3.json").read_text(encoding="utf-8"))
    for sc in (t2, t3):
        assert sc["core22_schema"] == "tinyarch_core22"
        assert sc["long_context_eval"]["seq_lengths"] == [8192, 32768]
        assert sc["long_context_eval"]["strict_length"] is True
        assert sc["coding_math_eval"]["report_pass_pow_k"] is True

    assert t3["record_fingerprint"] == record_digest({k: v for k, v in t3.items() if k != "record_fingerprint"})
    seal_rep = check_sealed_exports(ROOT, integrity_only=True)
    assert "configs/scaling/t3.json" in seal_rep["checked"]
    assert "configs/scaling/t3.json" not in seal_rep.get("error_codes", {})
    batch_b_owned = {
        "tinyarch_lab/protocol/spec.py",
        "tinyarch_lab/protocol/fairness.py",
        "tinyarch_lab/experiments/fair_sweep.py",
        "tinyarch_lab/experiments/runner.py",
        "tinyarch_lab/experiments/ablations.py",
        "tinyarch_lab/evaluate.py",
        "tinyarch_lab/data/core_eval.py",
        "tinyarch_lab/data/diagnostics.py",
        "tinyarch_lab/data/pipeline.py",
        "configs/scaling/t2_50b.json",
        "configs/scaling/t3.json",
        "tests/protocol/test_fairness_and_eval_upgrades.py",
    }
    pub = check_public_repo(ROOT)
    assert [f for f in pub["findings"] if f["file"] in batch_b_owned] == []
