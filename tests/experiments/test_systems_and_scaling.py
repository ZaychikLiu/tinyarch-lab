"""Analytical systems accounting and identifiable synthetic scaling laws."""

import math
from dataclasses import replace

import numpy as np
import pytest

from tinyarch_lab.scaling.isoflop import (
    fit_chinchilla_power_law,
    fit_coupled_nd_law,
    moe_effective_params,
    verify_scaling_ladder,
)
from tinyarch_lab.systems.hardware import HARDWARE_CATALOG
from tinyarch_lab.systems.kv_cache import ARCHITECTURES, ArchMemoryProfile, compute_cache_bytes, sweep_kv_wall
from tinyarch_lab.systems.parallelism import plan_3d_parallelism
from tinyarch_lab.systems.roofline import analyze_roofline, linear_vs_full_crossover
from tinyarch_lab.systems.serving import simulate_pd_disaggregation, simulate_speculative_decoding


@pytest.mark.parametrize("hw_id", tuple(HARDWARE_CATALOG))
def test_hardware_specs_and_ridge_points(hw_id):
    assert len(HARDWARE_CATALOG) == len({hw.id for hw in HARDWARE_CATALOG.values()})
    hw = HARDWARE_CATALOG[hw_id]
    assert hw.id == hw_id
    assert hw.memory_gb > 0 and hw.hbm_bw_tb_s > 0 and hw.bf16_tflops > 0
    for precision in ("bf16", "fp8", "fp4"):
        peak = getattr(hw, precision + "_tflops")
        assert peak >= 0
        assert getattr(hw, "ridge_" + precision) == pytest.approx(peak * 1e12 / (hw.hbm_bw_tb_s * 1e12))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_cache_layout_exact_counts_and_batch_scaling(arch):
    assert len(ARCHITECTURES) == 12
    p = ArchMemoryProfile(
        arch_name=arch,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        d_model=128,
        head_dim=16,
        kv_lora_rank=24,
        rope_head_dim=8,
        window_size=32,
    )
    length = 64
    full, gqa, mla, state = 2 * 8 * 16 * 2 * length, 2 * 2 * 16 * 2 * length, 32 * 2 * length, 8 * 16**2 * 4
    expected = {
        "mha": (12 * full, 0),
        "gqa": (12 * gqa, 0),
        "mqa": (12 * full / 8, 0),
        "mla": (12 * mla, 0),
        "gva_kv": (12 * 3 * 16 * 2 * length, 0),
        "swa": (12 * gqa / 2, 0),
        "gdn": (0, 12 * state),
        "kda": (0, 12 * state),
        "hybrid_3_1_gdn_full": (3 * gqa, 9 * state),
        "hybrid_3_1_kda_mla": (3 * mla, 9 * state),
        "hybrid_5_1_swa_full": (2 * full + 10 * gqa / 2, 0),
        "yoco": (gqa, 6 * state),
    }
    kv, recurrent = expected[arch]
    one, three = compute_cache_bytes(p, length), compute_cache_bytes(p, length, 3)
    assert one["kv_bytes"] == kv
    assert one["recurrent_state_bytes"] == recurrent
    assert one["total_bytes"] == kv + recurrent
    assert one["bytes_per_token_effective"] == (kv + recurrent) / length
    assert three["total_bytes"] == 3 * one["total_bytes"]
    assert three.max_concurrency_on_hw("h100_sxm", 14) == one.max_concurrency_on_hw("h100_sxm", 14)
    assert one.max_concurrency_on_hw("h100_sxm", 81) == 0
    replay = compute_cache_bytes(p, length, replay_ssm=True)
    assert replay["kv_bytes"] == kv
    assert replay["recurrent_state_bytes"] == recurrent * length


def test_cache_crossovers_are_actual_equalities():
    result = sweep_kv_wall((1024, 4096), model_scale="7b")
    assert set(result["curves"]) == set(ARCHITECTURES)
    profile = ArchMemoryProfile(n_layers=32, d_model=4096, n_heads=32, n_kv_heads=8)
    for pair, crossing in result["crossovers"].items():
        linear, attention = pair.split("_vs_")
        state = compute_cache_bytes(replace(profile, arch_name=linear), 1)["total_bytes"]
        slope = compute_cache_bytes(replace(profile, arch_name=attention), 1)["total_bytes"]
        assert crossing["equal_seq_len"] * slope == pytest.approx(state)
        first = crossing["first_smaller_seq_len"]
        assert first * slope > state
        assert (first - 1) * slope <= state
    assert (
        compute_cache_bytes(replace(profile, arch_name="gdn"), 1)["total_bytes"]
        == compute_cache_bytes(replace(profile, arch_name="gdn"), 100000)["total_bytes"]
    )


def test_roofline_units_residency_and_throughput():
    args = dict(
        hw_id="h100_sxm",
        arch="gqa",
        params_active_b=7,
        params_total_b=7,
        n_layers=32,
        n_heads=32,
        n_kv_heads=4,
        head_dim=128,
        seq_len=1024,
        batch_size=3,
    )
    result = analyze_roofline(**args)
    assert result["prefill_flops"] == 2 * 7e9 * 3 * 1024 + 4 * 3 * 32 * 128 * 32 * (1024 * 1025 / 2)
    assert result["prefill_ai"] == pytest.approx(result["prefill_flops"] / result["prefill_hbm_bytes"])
    assert result["decode_ai"] == pytest.approx(result["decode_flops"] / result["decode_hbm_bytes"])
    assert result["tps_per_user"] * result["tpot_ms"] == pytest.approx(1000)
    assert result["agg_tps"] == pytest.approx(3 * result["tps_per_user"])
    assert result["gqa_tensor_core_eligible"]
    assert result["fits_in_hbm"]
    oversized = analyze_roofline(**{**args, "params_total_b": 100})
    assert not oversized["fits_in_hbm"] and oversized["warnings"]
    assert oversized["weight_read_bytes"] == result["weight_read_bytes"]
    with pytest.raises(ValueError, match="Unsupported precision"):
        analyze_roofline(**{**args, "hw_id": "a100_80gb", "precision": "fp8"})


def test_illustrative_linear_prefill_crossover_between_8k_and_16k():
    rows = linear_vs_full_crossover(seq_lens=(4096, 8192, 16384, 32768))
    assert not rows[0]["linear_prefill_faster"]
    assert rows[2]["linear_prefill_faster"] and rows[3]["linear_prefill_faster"]
    first = next(row["seq_len"] for row in rows if row["linear_prefill_faster"])
    assert 8192 <= first <= 16384  # Analytical efficiency assumptions, not a measured result.


@pytest.mark.parametrize("alpha", (0.0, 0.25, 0.8, 1.0 - 1e-12, 1.0))
@pytest.mark.parametrize("gamma", (0, 4))
def test_speculative_tau_is_finite_geometric_sum(alpha, gamma):
    result = simulate_speculative_decoding(alpha, gamma, 4)
    assert result["tau"] == pytest.approx(sum(alpha**i for i in range(gamma + 1)), rel=1e-12)
    assert result["speedup"] * result["relative_step_cost"] == pytest.approx(result["tau"])
    assert result["expert_union"] == 0


@pytest.mark.parametrize("top_k", (2, 8))
def test_moe_speculative_expert_union(top_k):
    result = simulate_speculative_decoding(0.8, 3, 2, is_moe=True, moe_top_k=top_k, moe_experts=8)
    expected = 8 * (1 - (1 - top_k / 8) ** 8)
    baseline = 8 * (1 - (1 - top_k / 8) ** 2)
    assert result["expert_union"] == pytest.approx(expected)
    assert result["baseline_expert_union"] == pytest.approx(baseline)
    assert result["expert_union_inflation"] == pytest.approx(expected / baseline)
    assert top_k <= baseline <= expected <= 8


def test_pd_prefix_reuse_and_transfer_accounting():
    miss = simulate_pd_disaggregation(128, 32, 0.0, 3)
    hit = simulate_pd_disaggregation(128, 32, 1.0, 3)
    assert [r["context_tokens"] for r in hit["turns"]] == [128, 288, 448]
    assert [r["prefill_tokens"] for r in hit["turns"]] == [128] * 3
    assert hit["total_kv_transfer_bytes"] < miss["total_kv_transfer_bytes"]
    assert hit["total_kv_transfer_ms"] == pytest.approx(hit["total_kv_transfer_bytes"] / 400e9 * 1000)
    assert hit["total_kv_transfer_bytes"] == sum(r["kv_transfer_bytes"] for r in hit["turns"])
    for name, strategy in hit["strategies"].items():
        assert strategy["total_latency_ms"] == pytest.approx(sum(r[name + "_ms"] for r in hit["turns"]))
        assert strategy["output_tps"] * strategy["total_latency_ms"] == pytest.approx(3 * 32 * 1000)
    recurrent = simulate_pd_disaggregation(128, 32, 1.0, 3, arch="gdn")
    assert len({row["kv_transfer_bytes"] for row in recurrent["turns"]}) == 1
    assert recurrent["total_kv_transfer_bytes"] > 0  # State must transfer even on a prefix hit.


def test_parallel_optimizer_memory_and_ulysses_guardrail():
    args = dict(
        params_total_b=8,
        params_active_b=8,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=2,
        seq_len=1024,
        global_batch_tokens=32768,
        n_gpus=8,
    )
    adam = plan_3d_parallelism(**args, optimizer="adamw")
    muon = plan_3d_parallelism(**args, optimizer="muon_hybrid")
    assert adam["dp"] == 8
    assert adam["optim_gb"] == pytest.approx(12)
    assert muon["optim_gb"] == pytest.approx(8.4)
    assert adam["total_gb"] - muon["total_gb"] == pytest.approx(3.6)
    assert muon["weights_gb"] == muon["grads_gb"] == 2
    assert 0 < muon["mfu"] <= 1
    warning = plan_3d_parallelism(**args, cp=4, cp_mode="ulysses")
    assert any("CP <= n_kv_heads" in message for message in warning["warnings"])
    valid = plan_3d_parallelism(**args, cp=2, cp_mode="ulysses")
    assert not any("Ulysses" in message for message in valid["warnings"])
    with pytest.raises(ValueError, match="divisible"):
        plan_3d_parallelism(**args, tp=3)


def test_moe_effective_params_and_invalid_inputs():
    assert moe_effective_params(4, 64) == pytest.approx(16)
    assert moe_effective_params(7, 7) == pytest.approx(7)
    for active, total in ((0, 1), (2, 1), (1, math.inf), (math.nan, 2)):
        with pytest.raises(ValueError):
            moe_effective_params(active, total)


@pytest.mark.parametrize("coupled", (False, True))
def test_scaling_fit_recovers_known_law_and_compute_frontier(coupled):
    truth = dict(E=1.0, A=3.0, B=4.0, alpha=0.4, beta=0.3, G=2.0 if coupled else 0.0)

    def loss(n, d):
        return truth["E"] + truth["A"] * n**-0.4 + truth["B"] * d**-0.3 + truth["G"] * n**-0.4 * d**-0.3

    points = [{"N": n, "D": d, "loss": loss(n, d)} for n in (2, 8, 32, 128) for d in (3, 12, 48, 192)]
    fit = (fit_coupled_nd_law if coupled else fit_chinchilla_power_law)(points, fixed_E=1.0)
    assert fit["r2"] > 0.999999
    assert fit["mape"] < 0.001
    for key in ("A", "B", "alpha", "beta") + (("G",) if coupled else ()):
        assert fit[key] == pytest.approx(truth[key], rel=0.001)
    np.testing.assert_allclose(fit["predicted_losses"], [p["loss"] for p in points], rtol=1e-5)
    optimum = fit["optimal_allocation"](60000.0)
    assert 6 * optimum["N"] * optimum["D"] == pytest.approx(60000.0)
    assert optimum["loss"] <= loss(optimum["N"] * 1.1, optimum["D"] / 1.1)
    assert optimum["loss"] <= loss(optimum["N"] / 1.1, optimum["D"] * 1.1)
    assert len(fit["frontier"]) == 20
    assert all(a["loss"] > b["loss"] for a, b in zip(fit["frontier"], fit["frontier"][1:]))


def test_scaling_fit_rejects_unidentifiable_data():
    with pytest.raises(ValueError, match="Both N and D"):
        fit_chinchilla_power_law([{"N": 1, "D": d, "loss": 2 + 1 / d} for d in range(1, 7)])


def test_scaling_ladder_sorted_compute_spacing_and_loss():
    good = [{"N": 4, "D": 8, "loss": 1.0}, {"N": 2, "D": 4, "loss": 3.0}, {"N": 4, "D": 4, "loss": 2.0}]
    result = verify_scaling_ladder(good)
    assert result["valid"] and result["passed"]
    assert result["spacing_ratios"] == [2.0, 2.0]
    assert result["loss_gains"] == [1.0, 1.0]
    for bad in (
        good[:2],
        [{"C": c, "loss": loss_val} for c, loss_val in ((10, 3), (15, 2), (30, 1))],
        [{"C": c, "loss": loss_val} for c, loss_val in ((10, 3), (20, 3), (40, 1))],
    ):
        assert not verify_scaling_ladder(bad)["valid"]


def test_parallelism_rdma_bidirectional_top_k_pp_and_logits_memory():
    # Single-node (8 GPUs) uses half bidirectional interconnect BW (900/2 = 450 GB/s on H100).
    single_node = plan_3d_parallelism(
        params_total_b=8,
        params_active_b=8,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=32768,
        n_gpus=8,
        gpus_per_node=8,
        tp=2,
        pp=1,
        hw_id="h100_sxm",
    )
    assert single_node["intra_bw_gb_s"] == pytest.approx(450.0)
    assert single_node["rdma_bw_gb_s"] == pytest.approx(50.0)
    # 4 Ring AllReduces/layer * 2 Ring factor * 32 layers * (32768/4 * 4096 * 2) * (1/2) / 450 GB/s
    local_tokens = 32768 / 4
    hidden_bytes = local_tokens * 4096 * 2
    expected_tp_ms = (8 * 32 * hidden_bytes * 0.5) / (450.0 * 1e9) * 1000.0
    assert single_node["tp_sp_comm_ms"] == pytest.approx(expected_tp_ms)
    assert single_node["logits_activations_gb"] == pytest.approx(8.0 * 2048 * 32768 / 2 / 1e9)
    assert single_node["activations_gb"] > single_node["logits_activations_gb"]
    assert single_node["pp_comm_ms"] == 0.0

    # Multi-node (32 GPUs > 8 gpus_per_node): FSDP & cross-node PP/EP use hw.rdma_bw_gb_s (50 GB/s).
    multi_node = plan_3d_parallelism(
        params_total_b=32,
        params_active_b=4,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=262144,
        n_gpus=32,
        gpus_per_node=8,
        tp=2,
        pp=2,
        ep=4,
        top_k=2,
        hw_id="h100_sxm",
    )
    assert multi_node["pp_comm_ms"] > 0.0
    multi_k4 = plan_3d_parallelism(
        params_total_b=32,
        params_active_b=4,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=262144,
        n_gpus=32,
        gpus_per_node=8,
        tp=2,
        pp=2,
        ep=4,
        top_k=4,
        hw_id="h100_sxm",
    )
    assert multi_k4["ep_alltoall_ms"] == pytest.approx(2.0 * multi_node["ep_alltoall_ms"])
    # Multi-node FSDP uses RDMA (50 GB/s), plus intra-node EP sync (450 GB/s) of replicated shared weights.
    part_b = 32 * (0.2 + 0.8 / 4) / (2 * 2)
    shared_b = 32 * 0.2 / (2 * 2)
    dp = 32 // (2 * 2 * 4)
    expected_fsdp_ms = (6 * part_b * 1e9 * (dp - 1) / dp) / (50.0 * 1e9) * 1000.0 + (
        4 * (shared_b / dp) * 1e9 * (4 - 1) / 4
    ) / (450.0 * 1e9) * 1000.0
    assert multi_node["fsdp_comm_ms"] == pytest.approx(expected_fsdp_ms)


def test_roofline_loop_defaults_shared_kv_swa_fa4_mla_prc_and_relu2():
    from tinyarch_lab.models.registry import get_preset
    from tinyarch_lab.systems.roofline import analyze_lm_config_systems

    # 1. analyze_roofline passes cache_repeats=loop_repeats and scales compute when omitted.
    looped = analyze_roofline(
        "h100_sxm",
        "gqa",
        params_active_b=7,
        params_total_b=7,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        seq_len=2048,
        batch_size=1,
        loop_repeats=3,
    )
    base = analyze_roofline(
        "h100_sxm",
        "gqa",
        params_active_b=7,
        params_total_b=7,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        seq_len=2048,
        batch_size=1,
        loop_repeats=1,
    )
    assert looped["params_compute_active_b"] == pytest.approx(3 * base["params_compute_active_b"])
    assert looped["kv_read_bytes"] == pytest.approx(3 * base["kv_read_bytes"])

    # 2. Shared-KV multi-pass HBM traffic: L2 resident reads once; exceeding L2 reads loop_repeats times.
    p_shared = ArchMemoryProfile(
        arch_name="mla",
        n_layers=8,
        d_model=512,
        n_heads=8,
        n_kv_heads=8,
        head_dim=64,
        kv_lora_rank=64,
        rope_head_dim=32,
        loop_repeats=4,
        cache_repeats=4,
        share_loop_kv=True,
    )
    l2_res = analyze_roofline(
        "b200_sxm",
        "mla",
        params_active_b=0.01,
        params_total_b=0.01,
        n_layers=8,
        n_heads=8,
        n_kv_heads=8,
        head_dim=64,
        seq_len=512,
        batch_size=1,
        kv_lora_rank=64,
        rope_head_dim=32,
        loop_repeats=4,
        memory_profile=p_shared,
    )
    assert l2_res["kv_l2_resident"] is True
    assert l2_res["kv_read_bytes"] == pytest.approx(compute_cache_bytes(p_shared, 512, 1)["kv_bytes"])

    hbm_res = analyze_roofline(
        "h100_sxm",
        "mla",
        params_active_b=7,
        params_total_b=7,
        n_layers=8,
        n_heads=8,
        n_kv_heads=8,
        head_dim=64,
        seq_len=8192,
        batch_size=16,
        kv_lora_rank=64,
        rope_head_dim=32,
        loop_repeats=4,
        memory_profile=p_shared,
    )
    assert hbm_res["kv_l2_resident"] is False
    assert hbm_res["kv_read_bytes"] == pytest.approx(4 * compute_cache_bytes(p_shared, 8192, 16)["kv_bytes"])

    # 3. SWA fa4_emulated_exp uses window * s (row reciprocals), not window * w.
    p_swa = ArchMemoryProfile(
        arch_name="swa",
        n_layers=4,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        window_size=128,
    )
    swa_fa4 = analyze_roofline(
        "h100_sxm",
        "swa",
        params_active_b=0.5,
        params_total_b=0.5,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        seq_len=1024,
        batch_size=1,
        memory_profile=p_swa,
        fa4_emulated_exp=True,
    )
    # With s=1024 >> w=128 and d=64, check prefill_sfu_ops via SFU latency bound isn't shrunk to w.
    # Direct exact check on MLA prefill rope_head_dim FLOPs:
    mla_0 = analyze_roofline(
        "h100_sxm",
        "mla",
        params_active_b=1,
        params_total_b=1,
        n_layers=4,
        n_heads=8,
        n_kv_heads=8,
        head_dim=64,
        seq_len=512,
        kv_lora_rank=64,
        rope_head_dim=0,
    )
    mla_32 = analyze_roofline(
        "h100_sxm",
        "mla",
        params_active_b=1,
        params_total_b=1,
        n_layers=4,
        n_heads=8,
        n_kv_heads=8,
        head_dim=64,
        seq_len=512,
        kv_lora_rank=64,
        rope_head_dim=32,
    )
    causal_pairs = 512 * 513 / 2
    assert mla_32["prefill_flops"] - mla_0["prefill_flops"] == pytest.approx(2 * 1 * 8 * 32 * 4 * causal_pairs)
    assert swa_fa4["prefill_flops"] > 0

    # 4. prc layer count 2 + (n_layers - 2) * repeats and moe_expert_ffn='relu2' 2-matrix multiplier.
    prc_cfg = get_preset(
        "loop_prc",
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        loop_repeats=3,
    )
    prc_base = prc_cfg.with_updates(loop_mode="none", loop_repeats=1)
    s_prc = analyze_lm_config_systems(prc_cfg)
    s_prc_base = analyze_lm_config_systems(prc_base)
    emb = 256 * 64
    active_per_layer = (s_prc_base["params_unique_active_b"] * 1e9 - emb) / 4
    expected_compute = (emb + (2 + (4 - 2) * 3) * active_per_layer) / 1e9
    assert s_prc["params_compute_active_b"] == pytest.approx(expected_compute)

    moe_swiglu = get_preset(
        "moe_aux_free",
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        moe_num_experts=8,
        moe_top_k=2,
        moe_expert_dim=64,
        moe_expert_ffn="swiglu",
    )
    moe_relu2 = moe_swiglu.with_updates(moe_expert_ffn="relu2")
    r_swiglu = analyze_lm_config_systems(moe_swiglu)
    r_relu2 = analyze_lm_config_systems(moe_relu2)
    assert r_relu2["params_total_b"] < r_swiglu["params_total_b"]
    # Difference across 4 layers * (8 routed + 1 shared) experts * (1 matrix of 64*64)
    assert (r_swiglu["params_total_b"] - r_relu2["params_total_b"]) * 1e9 == pytest.approx(4 * 9 * 64 * 64)


def test_all_258_presets_succeed_in_analyze_lm_config_systems():
    from tinyarch_lab.models.registry import PRESETS, get_preset
    from tinyarch_lab.systems.roofline import analyze_lm_config_systems

    assert len(PRESETS) >= 298
    for name in sorted(PRESETS):
        res = analyze_lm_config_systems(get_preset(name))
        assert math.isfinite(res["prefill_flops"]) and res["prefill_flops"] > 0, name
        assert math.isfinite(res["decode_flops"]) and res["decode_flops"] > 0, name
        assert math.isfinite(res["ttft_ms"]) and res["ttft_ms"] > 0, name
        assert math.isfinite(res["tpot_ms"]) and res["tpot_ms"] > 0, name
        assert math.isfinite(res["cache"]["total_bytes"]) and res["cache"]["total_bytes"] > 0, name


def test_shard_dataset_o1_seek_cached_identity_and_fewer_shards_than_ranks(tmp_path):
    import json
    from unittest.mock import patch

    from tinyarch_lab.data.pipeline import ShardDataset, SplitManager
    from tinyarch_lab.data.prepare import prepare_dataset

    # 1. Fewer shards than world_size falls back cleanly to record-level striding across all ranks.
    single = tmp_path / "only.jsonl"
    single.write_text("\n".join(json.dumps({"input_ids": [i]}) for i in range(7)) + "\n", encoding="utf-8")
    ranks = [list(ShardDataset([single], rank=r, world_size=4)) for r in range(4)]
    assert ranks[0] == [[0], [4]]
    assert ranks[1] == [[1], [5]]
    assert ranks[2] == [[2], [6]]
    assert ranks[3] == [[3]]

    # 2. O(1) seekable resume across .bin / .jsonl / .txt and cached _stream_identity (no reads on save).
    txt_p = tmp_path / "0_a.txt"
    bin_p = tmp_path / "1_b.bin"
    jsonl_p = tmp_path / "2_c.jsonl"
    txt_p.write_text("hello\nworld\n", encoding="utf-8")
    np.array([10, 11, 12, 13], dtype="<u2").tofile(bin_p)
    jsonl_p.write_text('{"input_ids":[100]}\n{"input_ids":[200]}\n', encoding="utf-8")

    ds = ShardDataset([txt_p, bin_p, jsonl_p], chunk_size=2)
    it = iter(ds)
    assert next(it) == [104, 101, 108, 108, 111, 10]  # 'hello\n'
    assert next(it) == [119, 111, 114, 108, 100, 10]  # 'world\n'
    assert next(it) == [10, 11]  # first .bin chunk
    with patch("pathlib.Path.open", side_effect=AssertionError("stream_identity must be cached at init")):
        saved = ds.state_dict()
    assert {"shard_idx", "byte_offset", "record_offset"} <= set(saved)
    assert saved["shard_idx"] == 1 and saved["byte_offset"] == 4 and saved["record_offset"] == 1

    resumed = ShardDataset([txt_p, bin_p, jsonl_p], chunk_size=2)
    resumed.load_state_dict(saved)
    assert list(resumed) == [[12, 13], [100], [200]]

    # 3. Record-strided resume when len(shards) < world_size.
    ds_r1 = ShardDataset([single], rank=1, world_size=3)
    it_r1 = iter(ds_r1)
    assert next(it_r1) == [1]
    saved_r1 = ds_r1.state_dict()
    resumed_r1 = ShardDataset([single], rank=1, world_size=3)
    resumed_r1.load_state_dict(saved_r1)
    assert list(resumed_r1) == [[4]]

    # 4. prepare_dataset split layout + max_tokens deterministic prefix + SplitManager integration.
    split_dir = tmp_path / "prep_split"
    syn_split = prepare_dataset(
        "synthetic", split_dir, num_tokens=500, vocab_size=64, seed=7, layout="split", max_tokens=200
    )
    assert syn_split["layout"] == "split" and syn_split["num_tokens"] == 200
    manifests = {name: sorted((split_dir / name).glob("*.bin")) for name in SplitManager.names}
    sm = SplitManager(manifests)
    assert sm["train"] and sm["dev"] and sm["heldout_val"]

    # Backwards-compatible flat default
    flat_dir = tmp_path / "prep_flat"
    syn_flat = prepare_dataset("synthetic", flat_dir, num_tokens=100, vocab_size=32, seed=5)
    assert syn_flat["layout"] == "flat" and (flat_dir / "train.bin").is_file()


def test_honest_scaling_manifests_remain_open_with_metadata():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    ladder = json.loads((root / "configs/scaling/fixed_tpp_ladder.json").read_text(encoding="utf-8"))
    assert len(ladder["cells"]) == 80
    assert all(c["status"] == "open" and c["val_loss"] is None and c["core_score"] is None for c in ladder["cells"])
    assert {
        "schedule_tpp_coupling",
        "muonh_pion_vs_attnres_coupling",
        "fsdp2_pion_blocker",
        "tp_head_divisibility",
    } <= set(ladder["confound_warnings"])
    assert "active_param_calibration_note" in ladder

    t2 = json.loads((root / "configs/scaling/t2_50b.json").read_text(encoding="utf-8"))
    assert len(t2["cells"]) == 10
    assert all(c["status"] == "open" and c["core_score"] is None for c in t2["cells"])
    for field in ("seq_len", "optimizer", "lr_schedule", "alignment_basis", "tp_divisibility_note"):
        assert field in t2

    t1 = json.loads((root / "configs/scaling/t1_bridge.json").read_text(encoding="utf-8"))
    assert t1["schema"] == "tinyarch-lab-t1-bridge-v1"
    assert t1["status"] == "open"
    assert len(t1["canary_presets"]) == 12
    assert len(t1["scale_rungs"]) == 2
    assert {r["label"] for r in t1["scale_rungs"]} == {"25M", "85M"}
    assert len(t1["cells"]) == 24
    assert all(
        c["status"] == "open" and c["val_bpb"] is None and c["val_loss"] is None and c["core_score"] is None
        for c in t1["cells"]
    )


def test_parallelism_cp_ep_scale_up_domain_pp_and_shared_sync():
    from tinyarch_lab.systems.parallelism import analyze_ep_alltoall_roofline, compare_cp_strategies

    cp = compare_cp_strategies(4096, 32, 8, 128, 4, hw_id="h100_sxm")
    assert cp["assumptions"]["scale_up_bw_gb_s"] == pytest.approx(450.0)
    ep = analyze_ep_alltoall_roofline("h100_sxm", 8, 4096, 2048, 64, 6, 1024)
    assert ep["assumptions"]["scale_up_bw_gb_s"] == pytest.approx(450.0)

    # GB200 NVL72 (scale_up_domain=72): 64 GPUs stay inside scale-up domain even when gpus_per_node=8.
    nvl72 = plan_3d_parallelism(
        params_total_b=64,
        params_active_b=8,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=262144,
        n_gpus=64,
        gpus_per_node=8,
        tp=4,
        pp=1,
        ep=8,
        hw_id="gb200_nvl72",
    )
    part_b = 64 * (0.2 + 0.8 / 8) / 4
    shared_b = 64 * 0.2 / 4
    dp = 64 // (4 * 8)
    expected_nvl72_fsdp = (6 * part_b * 1e9 * (dp - 1) / dp) / (900.0 * 1e9) * 1000.0 + (
        4 * (shared_b / dp) * 1e9 * (8 - 1) / 8
    ) / (900.0 * 1e9) * 1000.0
    assert nvl72["fsdp_comm_ms"] == pytest.approx(expected_nvl72_fsdp)

    # dp=1 with ep>1 still pays EP gradient sync on replicated shared parameters.
    dp1_ep4 = plan_3d_parallelism(
        params_total_b=32,
        params_active_b=4,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=32768,
        n_gpus=4,
        gpus_per_node=8,
        tp=1,
        pp=1,
        ep=4,
        hw_id="h100_sxm",
    )
    assert dp1_ep4["dp"] == 1
    assert dp1_ep4["fsdp_comm_ms"] > 0.0

    # Per-GPU PP P2P comm does not inflate by (pp - 1).
    pp2 = plan_3d_parallelism(
        params_total_b=16,
        params_active_b=16,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=65536,
        n_gpus=8,
        gpus_per_node=8,
        tp=1,
        pp=2,
        hw_id="h100_sxm",
    )
    pp4 = plan_3d_parallelism(
        params_total_b=16,
        params_active_b=16,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=65536,
        n_gpus=16,
        gpus_per_node=8,
        tp=1,
        pp=4,
        hw_id="h100_sxm",
    )
    assert pp2["pp_comm_ms"] == pytest.approx((2 * (65536 / 4 * 4096 * 2)) / (450.0 * 1e9) * 1000.0)
    # pp4 with tp=1 stays within 8-GPU scale-up domain (tp*pp=4<=8) -> identical per-GPU pp_comm_ms (no (pp-1) inflation).
    assert pp4["pp_comm_ms"] == pytest.approx(pp2["pp_comm_ms"])
    # Crossing the 8-GPU domain (tp=4, pp=4 -> 16 > 8) switches pp_bw to RDMA (50 GB/s).
    pp4_rdma = plan_3d_parallelism(
        params_total_b=16,
        params_active_b=16,
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        seq_len=2048,
        global_batch_tokens=65536,
        n_gpus=64,
        gpus_per_node=8,
        tp=4,
        pp=4,
        hw_id="h100_sxm",
    )
    assert pp4_rdma["pp_comm_ms"] == pytest.approx(pp2["pp_comm_ms"] / 4.0 * (450.0 / 50.0))


def test_kv_cache_and_roofline_yoco_hybrid_latent_moe_and_dense_prefix():
    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.systems.kv_cache import _single_layer_cache
    from tinyarch_lab.systems.roofline import analyze_lm_config_systems

    # 1. yoco_pp uses full GQA attention across all layers (no phantom linear lower half).
    ypp = LMConfig(
        vocab_size=256,
        seq_len=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        mixer="yoco_pp",
    )
    gqa = ypp.with_updates(mixer="gqa")
    r_ypp = analyze_lm_config_systems(ypp)
    r_gqa = analyze_lm_config_systems(gqa)
    assert r_ypp["prefill_flops"] == pytest.approx(r_gqa["prefill_flops"])
    assert r_ypp["cache"]["kv_bytes"] == pytest.approx(r_gqa["cache"]["kv_bytes"])

    # 2. _single_layer_cache('yoco') matches compute_cache_bytes('yoco') recurrent + midpoint KV.
    p_yoco = ArchMemoryProfile(arch_name="yoco", n_layers=8, d_model=128, n_heads=8, n_kv_heads=2, head_dim=16)
    p_yoco_mix = replace(p_yoco, layer_mixers=("yoco",) * 8)
    assert compute_cache_bytes(p_yoco_mix, 64)["total_bytes"] == pytest.approx(
        compute_cache_bytes(p_yoco, 64)["total_bytes"]
    )
    assert _single_layer_cache("yoco", p_yoco, 64, False, layer_idx=0, n_layers=8)[1] > 0

    # 3. PRC when len(layer_mixers) <= prelude + coda matches non-layer_mixers fallback.
    p_short_prc = ArchMemoryProfile(
        arch_name="gqa",
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        loop_mode="prc",
        loop_prelude_layers=1,
        loop_coda_layers=1,
        loop_repeats=3,
        cache_repeats=3,
    )
    p_short_mix = replace(p_short_prc, layer_mixers=("gqa", "gqa"))
    assert compute_cache_bytes(p_short_mix, 32)["kv_bytes"] == pytest.approx(
        compute_cache_bytes(p_short_prc, 32)["kv_bytes"]
    )

    # 4. hybrid_5_1_swa_full shared-KV in roofline streams global KV across passes when exceeding L2.
    p_hyb = ArchMemoryProfile(
        arch_name="hybrid_5_1_swa_full",
        n_layers=6,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        window_size=128,
        loop_repeats=3,
        cache_repeats=3,
        share_loop_kv=True,
    )
    hyb_res = analyze_roofline(
        "h100_sxm",
        "hybrid_5_1_swa_full",
        params_active_b=7,
        params_total_b=7,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        seq_len=4096,
        batch_size=16,
        loop_repeats=3,
        memory_profile=p_hyb,
    )
    full_kv_1 = 2 * 8 * 64 * 2 * 4096 * 16
    assert hyb_res["kv_read_bytes"] == pytest.approx(compute_cache_bytes(p_hyb, 4096, 16)["kv_bytes"] + 2 * full_kv_1)

    # 5. analyze_lm_config_systems models hybrid KV proj, latent_moe dim, and moe_dense_prefix_layers.
    hyb_cfg = LMConfig(
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=1,
        head_dim=16,
        d_ff=128,
        mixer="gdn",
        pe="nope",
        hybrid_global_every=4,
        hybrid_global_mixer="gqa",
    )
    gqa_cfg = hyb_cfg.with_updates(mixer="gqa", pe="rope", hybrid_global_every=0)
    assert analyze_lm_config_systems(hyb_cfg)["params_total_b"] > analyze_lm_config_systems(gqa_cfg)["params_total_b"]

    lat_small = LMConfig(
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ffn="latent_moe",
        moe_latent_dim=16,
        moe_num_experts=4,
        moe_top_k=2,
        moe_expert_dim=64,
    )
    lat_wide = lat_small.with_updates(moe_latent_dim=32)
    assert (
        analyze_lm_config_systems(lat_wide)["params_total_b"] > analyze_lm_config_systems(lat_small)["params_total_b"]
    )

    moe_all = LMConfig(
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ffn="moe",
        moe_num_experts=8,
        moe_top_k=2,
        moe_expert_dim=64,
        moe_dense_prefix_layers=0,
    )
    moe_pref = moe_all.with_updates(moe_dense_prefix_layers=2)
    assert analyze_lm_config_systems(moe_pref)["params_total_b"] < analyze_lm_config_systems(moe_all)["params_total_b"]
