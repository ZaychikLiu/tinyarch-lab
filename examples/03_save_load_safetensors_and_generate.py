"""Example 03: Save ModularLM in safetensors, reload with SHA-256 verification, and generate."""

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

from tinyarch_lab import ModularLM, build_model, get_preset  # noqa: E402
from tinyarch_lab.data.tokenizer import ByteTokenizer  # noqa: E402


def run_example(*, preset: str = "dense_gqa", out_dir: Path | None = None) -> dict[str, object]:
    """Save/load via safetensors (or weights-only PyTorch fallback), verify parity, and decode bytes."""
    cfg = get_preset(
        preset, vocab_size=259, seq_len=32, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    torch.manual_seed(42)
    model = build_model(cfg).eval()
    tokenizer = ByteTokenizer()
    prompt_ids = torch.tensor([tokenizer.encode("Hello TinyArch Lab", add_bos=True)], dtype=torch.long)
    prompt_len = prompt_ids.shape[1]
    use_safetensors = importlib.util.find_spec("safetensors") is not None

    def _roundtrip(target_dir: Path) -> dict[str, object]:
        # Pass safe_serialization=False when safetensors is absent to save weights_only PyTorch tensors.
        model.save_pretrained(target_dir, safe_serialization=use_safetensors, metadata={"example": "03"})
        reloaded = ModularLM.from_pretrained(target_dir, verify_checksum=True)
        with torch.no_grad():
            logits_orig = model(prompt_ids)["logits"]
            logits_rel = reloaded(prompt_ids)["logits"]
        gen_greedy = reloaded.generate(prompt_ids, max_new_tokens=6, temperature=0.0)
        gen_sampled = reloaded.generate(prompt_ids, max_new_tokens=6, temperature=0.8, top_k=16, top_p=0.9, seed=7)
        greedy_cont = gen_greedy[0, prompt_len:].tolist()
        sampled_cont = gen_sampled[0, prompt_len:].tolist()
        return {
            "preset": preset,
            "safe_serialization": use_safetensors,
            "fingerprint": reloaded.config.fingerprint,
            "tied_embeddings_preserved": reloaded.lm_head.weight is reloaded.token_embedding.weight,
            "logits_bitwise_equal": bool(torch.equal(logits_orig, logits_rel)),
            "greedy_tokens": gen_greedy[0].tolist(),
            "greedy_text": tokenizer.decode(greedy_cont, errors="replace"),
            "sampled_tokens": gen_sampled[0].tolist(),
            "sampled_text": tokenizer.decode(sampled_cont, errors="replace"),
        }

    if out_dir is not None:
        return _roundtrip(out_dir)
    with tempfile.TemporaryDirectory() as tmp:
        return _roundtrip(Path(tmp) / "checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="dense_gqa")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_example(preset=args.preset, out_dir=args.output), indent=2))


if __name__ == "__main__":
    main()
