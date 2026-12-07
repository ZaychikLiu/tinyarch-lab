"""Example 07: Micro CPU pretraining loop with role-partitioned optimizer, checkpoint resume, and MetricsLogger."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("tinyarch_lab") is None and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tinyarch_lab import ModularLM, get_preset  # noqa: E402
from tinyarch_lab.optim.optimizers import build_optimizer  # noqa: E402
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint  # noqa: E402
from tinyarch_lab.runtime.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from tinyarch_lab.runtime.tracking import MetricsLogger  # noqa: E402


def _make_batch(
    step_seed: int, *, batch_size: int = 2, seq_len: int = 16, vocab_size: int = 259
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(step_seed)
    seq = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=gen)
    return seq[:, :-1], seq[:, 1:]


def _train_step(model: ModularLM, optimizer: torch.optim.Optimizer, step_seed: int, vocab_size: int) -> float:
    x, y = _make_batch(step_seed, vocab_size=vocab_size)
    optimizer.zero_grad(set_to_none=True)
    out = model(x, targets=y)
    loss = out["loss"]
    assert loss is not None
    loss.backward()
    optimizer.step()
    return float(loss.item())


def run_example(*, preset: str = "dense_gqa", out_dir: Path | None = None) -> dict[str, object]:
    """Run 2 steps, checkpoint, resume into a fresh model/optimizer, and verify exact continuation."""
    cfg = get_preset(
        preset, vocab_size=259, seq_len=32, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    model_hash = method_source_fingerprint(cfg)
    protocol_hash = "example-micro-pretrain-v1"

    def _run_in_dir(run_dir: Path) -> dict[str, object]:
        torch.manual_seed(42)
        model = ModularLM(cfg).train()
        roles = {role: sum(p.numel() for p in params) for role, params in model.parameter_groups_by_role().items()}
        optimizer = build_optimizer(model, name="muon_hybrid", lr=1e-3, weight_decay=0.01)
        logger = MetricsLogger(run_dir)

        losses: list[float] = []
        for step in (1, 2):
            loss_val = _train_step(model, optimizer, 100 + step, cfg.vocab_size)
            losses.append(loss_val)
            logger.log(step=step, loss=loss_val, tokens=step * 32)

        ckpt_dir = run_dir / "checkpoints" / "step-2"
        ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            ckpt_dir,
            model,
            optimizer,
            {"step": 2, "tokens": 64},
            model_hash=model_hash,
            protocol_hash=protocol_hash,
            mode="research",
        )

        # Continue uninterrupted for steps 3-4 as reference.
        ref_losses = [_train_step(model, optimizer, 100 + step, cfg.vocab_size) for step in (3, 4)]

        # Resume into a newly constructed model + optimizer and run steps 3-4.
        resumed_model = ModularLM(cfg).train()
        resumed_opt = build_optimizer(resumed_model, name="muon_hybrid", lr=1e-3, weight_decay=0.01)
        state = load_checkpoint(
            ckpt_dir,
            resumed_model,
            resumed_opt,
            model_hash=model_hash,
            protocol_hash=protocol_hash,
            mode="research",
        )
        resumed_losses = [_train_step(resumed_model, resumed_opt, 100 + step, cfg.vocab_size) for step in (3, 4)]
        for offset, loss_val in enumerate(resumed_losses, start=3):
            logger.log(step=offset, loss=loss_val, tokens=offset * 32, resumed=True)

        max_resume_diff = max(abs(a - b) for a, b in zip(ref_losses, resumed_losses))
        metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return {
            "preset": preset,
            "fingerprint": cfg.fingerprint,
            "role_params": roles,
            "initial_losses": losses,
            "resumed_from_step": int(state["step"]),
            "reference_continuation_losses": ref_losses,
            "resumed_continuation_losses": resumed_losses,
            "resume_max_abs_diff": max_resume_diff,
            "metrics_events_logged": len(metrics_lines),
        }

    if out_dir is not None:
        return _run_in_dir(out_dir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run_in_dir(Path(tmp) / "run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="dense_gqa")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_example(preset=args.preset, out_dir=args.output), indent=2))


if __name__ == "__main__":
    main()
