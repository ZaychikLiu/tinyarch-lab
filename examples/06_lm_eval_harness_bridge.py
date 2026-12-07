"""Example 06: Run TinyArchEvalAdapter (lm-evaluation-harness compatible) and HF config export."""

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

from tinyarch_lab import TinyArchEvalAdapter, build_model, get_preset, to_hf_config_dict  # noqa: E402
from tinyarch_lab.interop import to_hf_config  # noqa: E402


def run_example(*, preset: str = "dense_gqa") -> dict[str, object]:
    """Evaluate loglikelihood, rolling likelihood, and generate_until via TinyArchEvalAdapter."""
    torch.manual_seed(42)
    cfg = get_preset(
        preset, vocab_size=259, seq_len=32, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    model = build_model(cfg).eval()
    hf_cfg = to_hf_config_dict(cfg)
    has_transformers = importlib.util.find_spec("transformers") is not None
    hf_pretrained_type = type(to_hf_config(cfg)).__name__ if has_transformers else None

    use_safetensors = importlib.util.find_spec("safetensors") is not None
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "eval_ckpt"
        model.save_pretrained(ckpt, safe_serialization=use_safetensors)
        adapter = TinyArchEvalAdapter.create_from_arg_string(
            f"pretrained={ckpt},device=cpu,dtype=float32,verify_checksum=true,batch_size=2,max_gen_toks=6"
        )

    ll_scores = adapter.loglikelihood(
        [
            ("Architecture observatory:", " verified."),
            ("Architecture observatory:", " unverified."),
        ]
    )
    rolling = adapter.loglikelihood_rolling([("Deterministic byte perplexity probe.",)])
    generations = adapter.generate_until(
        [
            ("Question: A ->", {"until": ["\n"], "do_sample": False, "temperature": 0.7}),
            ("Question: B ->", {"until": ["\n"], "do_sample": False, "temperature": 0.7}),
        ]
    )

    lm_eval_installed = importlib.util.find_spec("lm_eval") is not None
    if lm_eval_installed:
        import lm_eval

        _ = lm_eval.evaluator  # e.g. lm_eval.evaluator.simple_evaluate(model=adapter, tasks=["hellaswag"], limit=10)

    return {
        "preset": preset,
        "hf_model_type": hf_cfg["model_type"],
        "hf_pretrained_config": hf_pretrained_type,
        "hf_fingerprint": hf_cfg["tinyarch_fingerprint"],
        "batch_size": adapter.batch_size,
        "loglikelihood": ll_scores,
        "loglikelihood_rolling": rolling,
        "generated_count": len(generations),
        "generated_preview_len": len(generations[0]),
        "lm_eval_installed": lm_eval_installed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="dense_gqa")
    args = parser.parse_args()
    print(json.dumps(run_example(preset=args.preset), indent=2))


if __name__ == "__main__":
    main()
