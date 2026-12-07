"""Private child-process entry point for bounded synthetic research checks."""

from __future__ import annotations

GATES = ("construction", "numerical", "causal", "checkpoint", "cost_coverage")
OPTIONAL_GATES = ("telemetry_health",)
ALL_GATES = GATES + OPTIONAL_GATES
CRITICAL_TELEMETRY_ALERTS = frozenset(
    {
        "nonfinite_weights_gradients_or_telemetry",
        "gradient_explosion",
        "attention_logit_explosion",
        "hidden_state_explosion",
        "activation_outliers",
        "linear_attention_state_explosion",
        "excessive_effective_learning_rate",
        "attention_entropy_collapse",
        "loss_tail_spike",
    }
)


PROBE_BATCH_SIZE = 16


def validation_forward_count(gates):
    """Number of single-sequence forwards across controller probe batches."""
    return PROBE_BATCH_SIZE * (1 + int("causal" in gates) + int("checkpoint" in gates))


def main(stage, input_dir: str | None = None, output_dir: str | None = None):
    import io
    import json
    import math
    from pathlib import Path

    import torch

    from tinyarch_lab.models.config import LMConfig
    from tinyarch_lab.models.registry import build_model
    from tinyarch_lab.optim.optimizers import build_optimizer
    from tinyarch_lab.protocol.audit import build_run_audit
    from tinyarch_lab.protocol.spec import Protocol

    from .sandbox import ExecutionSandbox
    from .server import GymController

    in_dir = Path(input_dir) if input_dir is not None else Path(".")
    out_dir = Path(output_dir) if output_dir is not None else Path(".")
    torch.set_num_threads(1)
    request = json.loads((in_dir / "request.json").read_text())
    args = request["arguments"]
    protocol = Protocol(**request["protocol"])
    torch.manual_seed(protocol.seed)
    steps = args.get("steps", 2)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 8:
        raise ValueError("steps must be an integer in [1, 8]")
    gates = args.get("validate_gates", list(GATES))
    if not isinstance(gates, list) or any(not isinstance(g, str) or g not in ALL_GATES for g in gates):
        raise ValueError("unknown validation gate")
    if stage == "prepare":
        if not set(GATES) <= set(gates):
            raise ValueError("validate_gates must include all core gates")
        controller = GymController(
            protocol=protocol,
            sandbox=ExecutionSandbox("none"),
            allow_unisolated=True,
        )
        try:
            original = controller._config(args)
            arch_path = in_dir / "architecture.json"
            if arch_path.exists():
                if json.loads(arch_path.read_text()) != original.to_dict():
                    raise ValueError("packaged architecture differs from configuration")
            config, report = controller._calibrate(original)
        finally:
            controller.close()
        cost = report["audit"]
        # Training deliberately uses AdamW on one sequence per step. Calibration
        # retains the frozen protocol optimizer; execution costs use the actual one.
        training = int(cost["forward_flops"] + cost["backward_flops"] + cost["optimizer_flops_by_name"]["adamw"])
        validation_forwards = validation_forward_count(gates)
        charge = steps * training + validation_forwards * int(cost["forward_flops"])
        audit = build_run_audit(
            config,
            protocol,
            cost,
            {
                "benchmark_complete": False,
                "dataset": "deterministic synthetic byte-token split",
                "execution_optimizer": "adamw",
                "training_steps": steps,
                "training_tokens": steps * config.seq_len,
                "validation_forward_passes": validation_forwards,
            },
        )
        prepared = {"config": config.to_dict(), "calibration": report, "audit": audit, "charged_flops": charge}
        (out_dir / "prepared.json").write_text(json.dumps(prepared, allow_nan=False))
        return
    if stage == "eval":
        prepared = json.loads((in_dir / "prepared.json").read_text())
        GymController._validate_raw_config(prepared["config"])
        config = LMConfig.from_dict(prepared["config"])
        model = build_model(config)
        state_dict = torch.load(in_dir / "model_state.pt", map_location="cpu", weights_only=True)
        expected = model.state_dict()
        if expected.keys() != state_dict.keys() or any(
            t.shape != expected[k].shape or t.dtype != expected[k].dtype for k, t in state_dict.items()
        ):
            raise ValueError("model_state metadata differs from expected model")
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in state_dict.values()):
            raise ValueError("nonfinite model_state")
        model.load_state_dict(state_dict)
        model.eval()
        eval_x = torch.load(in_dir / "eval_x.pt", map_location="cpu", weights_only=True)
        if not isinstance(eval_x, torch.Tensor):
            raise ValueError("eval_x.pt must contain a single tensor")
        with torch.no_grad():
            logits = model(eval_x, collect_telemetry=False)["logits"].detach().cpu()
        torch.save(logits, out_dir / "eval_logits.pt")
        return
    if stage != "train":
        raise ValueError("unknown worker stage")
    prepared = json.loads((in_dir / "prepared.json").read_text())
    GymController._validate_raw_config(prepared["config"])
    config = LMConfig.from_dict(prepared["config"])
    model = build_model(config)
    optimizer = build_optimizer(
        model, name="adamw", lr=protocol.lr, weight_decay=protocol.weight_decay, betas=protocol.betas, eps=protocol.eps
    )
    controller_eval = bool(prepared.get("controller_eval"))
    eval_inputs_path = in_dir / "eval_inputs.pt"
    controller_scored = controller_eval or eval_inputs_path.is_file()
    # Token IDs 0..255 each stand for one byte; dev_bpb has a literal byte denominator.
    generator = torch.Generator().manual_seed(protocol.seed + 1)
    n_rows = steps if controller_scored else steps + 1
    data = torch.randint(min(256, config.vocab_size), (n_rows, config.seq_len + 1), generator=generator)
    losses = []
    check_health = "telemetry_health" in gates
    if check_health:
        from tinyarch_lab.optim.telemetry import InternalHealthMonitor

        monitor = InternalHealthMonitor()
    else:
        monitor = None
    health_reports = []
    model.train()
    for step_idx, row in enumerate(data[:steps], 1):
        optimizer.zero_grad(set_to_none=True)
        result = model(row[:-1][None], targets=row[1:][None], collect_telemetry=check_health)
        loss = result["loss"]
        assert bool(torch.isfinite(loss)), "nonfinite training loss"
        loss.backward()
        assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None), (
            "nonfinite gradient"
        )
        if monitor is not None:
            monitor.snapshot_weights(model)
        optimizer.step()
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters()), "nonfinite weights"
        if monitor is not None:
            health_reports.append(monitor.collect_step(model, result, step_idx))
        losses.append(float(loss.detach()))
    model.eval()
    if controller_eval:
        summary: dict[str, object] = {"train_losses": losses}
        if check_health:
            all_alerts = sorted({alert for r in health_reports for alert in r.get("alerts", [])})
            fatal = sorted(a for a in all_alerts if a in CRITICAL_TELEMETRY_ALERTS)
            summary["telemetry_health"] = {
                "passed": not fatal,
                "alerts": all_alerts,
                "max_grad_norm": max((r["grad_norm"] for r in health_reports), default=0.0),
                "steps_checked": len(health_reports),
            }
        torch.save(model.state_dict(), out_dir / "model_state.pt")
        (out_dir / "train_summary.json").write_text(json.dumps(summary, allow_nan=False))
        return
    if controller_scored:
        eval_inputs = torch.load(eval_inputs_path, map_location="cpu", weights_only=True)
        x = eval_inputs["eval_x"]
        x_perturbed = eval_inputs.get("eval_x_perturbed")
        outputs: dict[str, object] = {"train_losses": losses}
        with torch.no_grad():
            outputs["logits"] = model(x, collect_telemetry=False)["logits"].detach().cpu()
            if "causal" in gates and x_perturbed is not None:
                outputs["perturbed_logits"] = model(x_perturbed, collect_telemetry=False)["logits"].detach().cpu()
            if "checkpoint" in gates:
                checkpoint = io.BytesIO()
                torch.save(model.state_dict(), checkpoint)
                checkpoint.seek(0)
                restored = build_model(config)
                restored.load_state_dict(torch.load(checkpoint, weights_only=True))
                restored.eval()
                outputs["reloaded_logits"] = restored(x, collect_telemetry=False)["logits"].detach().cpu()
        if check_health:
            all_alerts = sorted({alert for r in health_reports for alert in r.get("alerts", [])})
            fatal = sorted(a for a in all_alerts if a in CRITICAL_TELEMETRY_ALERTS)
            outputs["telemetry_health"] = {
                "passed": not fatal,
                "alerts": all_alerts,
                "max_grad_norm": max((r["grad_norm"] for r in health_reports), default=0.0),
                "steps_checked": len(health_reports),
            }
        torch.save(outputs, out_dir / "eval_outputs.pt")
        return

    x, y = data[-1:, :-1], data[-1:, 1:]
    with torch.no_grad():
        evaluation = model(x, targets=y, collect_telemetry=False)
        ce = torch.nn.functional.cross_entropy(
            evaluation["logits"].float().reshape(-1, config.vocab_size), y.reshape(-1)
        )
        dev_bpb = float(ce) / math.log(2)
        assert math.isfinite(dev_bpb)
        if "causal" in gates:
            original = model(x, targets=y, collect_telemetry=False)["logits"]
            changed = x.clone()
            midpoint = config.seq_len // 2
            changed[:, midpoint:] = (changed[:, midpoint:] + 1) % config.vocab_size
            altered = model(changed, targets=y, collect_telemetry=False)["logits"]
            torch.testing.assert_close(original[:, :midpoint], altered[:, :midpoint], atol=1e-5, rtol=1e-5)
        if "checkpoint" in gates:
            checkpoint = io.BytesIO()
            torch.save(model.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored = build_model(config)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            restored.eval()
            before = model(x, targets=y, collect_telemetry=False)["logits"]
            after = restored(x, targets=y, collect_telemetry=False)["logits"]
            torch.testing.assert_close(before, after, atol=0, rtol=0)
    if "cost_coverage" in gates:
        assert not prepared["calibration"]["audit"]["unknown_ops"], "uncovered operations"
    telemetry_summary = None
    if check_health:
        all_alerts = sorted({alert for r in health_reports for alert in r.get("alerts", [])})
        fatal = sorted(a for a in all_alerts if a in CRITICAL_TELEMETRY_ALERTS)
        assert not fatal, f"telemetry_health failed: {fatal}"
        telemetry_summary = {
            "passed": True,
            "alerts": all_alerts,
            "max_grad_norm": max((r["grad_norm"] for r in health_reports), default=0.0),
            "steps_checked": len(health_reports),
        }
    result = {
        "steps": steps,
        "train_losses": losses,
        "dev_bpb": dev_bpb,
        "dev_bytes": config.seq_len,
        "optimizer": "adamw",
        "gates": {g: True for g in gates},
        "benchmark_complete": False,
    }
    if telemetry_summary is not None:
        result["telemetry_health"] = telemetry_summary
    (out_dir / "result.json").write_text(json.dumps(result, allow_nan=False))
