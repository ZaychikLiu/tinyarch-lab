"""Example 08: Tokenizer compression/parity audit, split isolation, and varlen boundary packing."""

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
from tinyarch_lab.data.pipeline import ShardDataset, SplitManager, pack_sequences_varlen  # noqa: E402
from tinyarch_lab.data.tokenizer import ByteTokenizer, audit_tokenizer  # noqa: E402


def run_example() -> dict[str, object]:
    """Audit ByteTokenizer, validate train/dev/heldout splits, and pack varlen batches."""
    tokenizer = ByteTokenizer()
    samples_by_domain = {
        "en": [
            "Attention residuals aggregate layer outputs across depth.",
            "Compute-matched iso-FLOP calibration compares methods fairly.",
        ],
        "code": [
            "def forward(x): return x + block(norm(x))",
            "for step in range(4): optimizer.step()",
        ],
        "math": [
            "sum_{i=1}^n x_i^2 = ||x||_2^2",
            "softmax(z)_i = exp(z_i) / sum_j exp(z_j)",
        ],
    }
    tok_audit = audit_tokenizer(tokenizer, samples_by_domain)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train_path = root / "train.jsonl"
        dev_path = root / "dev.jsonl"
        val_path = root / "heldout_val.jsonl"

        train_path.write_text(
            "".join(
                json.dumps({"text": line}) + "\n" for line in (*samples_by_domain["en"], *samples_by_domain["code"])
            ),
            encoding="utf-8",
        )
        dev_path.write_text(json.dumps({"text": samples_by_domain["math"][0]}) + "\n", encoding="utf-8")
        val_path.write_text(json.dumps({"text": samples_by_domain["math"][1]}) + "\n", encoding="utf-8")

        splits = SplitManager(train=[train_path], dev=[dev_path], heldout_val=[val_path])
        splits_verified = splits.validate()
        dataset = ShardDataset(splits["train"], tokenizer=tokenizer, with_byte_lengths=True)
        docs = [list(doc) for doc in dataset]
        packed = pack_sequences_varlen(docs, max_seq_len=32, eos_id=tokenizer.eos_id)

    cfg = get_preset(
        "dense_gqa", vocab_size=259, seq_len=32, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128
    )
    torch.manual_seed(42)
    model = ModularLM(cfg).eval()
    with torch.no_grad():
        out = model(
            packed["input_ids"].unsqueeze(0),
            targets=packed["targets"].unsqueeze(0),
            cu_seqlens=packed["cu_seqlens"],
        )

    return {
        "tokenizer_fingerprint": tok_audit["tokenizer_fingerprint"],
        "bytes_per_token": tok_audit["bytes_per_token"],
        "roundtrip_exact_rate": tok_audit["roundtrip_exact_rate"],
        "domain_parity_vs_en": tok_audit["domain_parity_vs_en"],
        "splits_verified": splits_verified,
        "packed_tokens": int(packed["input_ids"].numel()),
        "packed_segments": int(packed["cu_seqlens"].numel() - 1),
        "max_seqlen": int(packed["max_seqlen"]),
        "packed_loss": float(out["loss"].item()),
        "packed_loss_finite": bool(torch.isfinite(out["loss"]).item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run_example(), indent=2))


if __name__ == "__main__":
    main()
