"""T0 accounting, optimizer decay, and multi-exit probe regression contracts."""

import json
import math

import pytest
import torch

from tinyarch_lab.experiments.runner import DEFAULT_PRESETS, _config, _cpu_run, _train, make_multitask_dataset
from tinyarch_lab.models.registry import build_model
from tinyarch_lab.scaling.isoflop import fit_chinchilla_power_law, verify_scaling_ladder


def test_micro_shell_preserves_attention_and_loop_semantics():
    assert len(DEFAULT_PRESETS) == len(set(DEFAULT_PRESETS))
    mha = _config("dense_mha")
    assert mha.n_kv_heads == mha.n_heads
    for preset in DEFAULT_PRESETS:
        config = _config(preset)
        if config.loop_mode != "none":
            assert config.loop_repeats == 2


def test_audited_scaling_frontier_uses_cost_and_observed_capacity():
    points = [
        {"N": n, "D": d, "C": 17 * n * d, "loss": 1 + 3 * n**-0.4 + 4 * d**-0.3}
        for n in (200, 800, 3200)
        for d in (300, 1200, 4800)
    ]
    fit = fit_chinchilla_power_law(points, fixed_E=1.0)
    assert fit["rank"] == 4
    assert fit["mape"] < 0.001
    for point in fit["frontier"]:
        assert 200 - 1e-8 <= point["N"] <= 3200 + 1e-8
        assert 17 * point["N"] * point["D"] == pytest.approx(point["C"])
    check = verify_scaling_ladder(
        [{"N": 100, "D": 10, "flops_per_token": f, "loss": loss} for f, loss in ((100, 3), (200, 2), (400, 1))]
    )
    assert check["passed"]


def test_matrix_decay_reports_optimizer_actual_zero_decay():
    with _cpu_run():
        data = make_multitask_dataset(vocab_size=32, seq_len=32, n_train=4, n_val=2)
        row = _train(
            _config("dense_gqa", seq_len=32, vocab_size=32), data, "hyperball_hybrid", steps=2, batch_size=2, seed=42
        )
    assert row["cumulative_decay_exposure"] == 0
    assert any(exposure > 0 for exposure in row["decay_exposure_by_group"])


def test_ouro_probe_weighting_keeps_multi_exit_objective():
    with _cpu_run():
        config = _config("loop_ouro_moe", seq_len=32, vocab_size=32)
        data = make_multitask_dataset(vocab_size=32, seq_len=32, n_train=4, n_val=2)
        model = build_model(config)
        out = model(data["train"]["input_ids"], data["train"]["targets"])
        assert out["token_ce_loss"].shape == data["train"]["targets"].shape
        assert torch.allclose(out["token_ce_loss"].mean(), out["ce_loss"])
        final_nll = torch.nn.functional.cross_entropy(
            out["logits"].flatten(0, 1), data["train"]["targets"].flatten(), reduction="none"
        )
        assert not torch.allclose(out["token_ce_loss"].flatten(), final_nll)
        row = _train(config, data, "contra_soft_muon", steps=2, batch_size=2, seed=42, probe_loss_weight=4.0)
        assert math.isfinite(row["val_loss"])
        assert row["tokens_seen"] == 128
        json.dumps(row, allow_nan=False)


def test_benchmark_json_conversion_preserves_tensor_values_and_rejects_nonfinite():
    from tinyarch_lab.experiments.runner import _json_value

    converted = _json_value({"routing_entropy_by_step": [torch.tensor(1.5), torch.tensor([1.0, 2.0])]})
    assert converted == {"routing_entropy_by_step": [1.5, [1.0, 2.0]]}
    json.dumps(converted, allow_nan=False)
    with pytest.raises(ValueError, match="nonfinite"):
        _json_value({"routing_entropy_by_step": torch.tensor(float("nan"))})
