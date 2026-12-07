"""Tests for inline-checksum checkpoint saving and compact tensor TrainingStream serialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle

import torch

from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.runtime.checkpoint import (
    _resolve_shared_dir,
    _save_tensor,
    _signature,
    load_checkpoint,
    load_weights_for_transfer,
    save_checkpoint,
    save_fsdp2_rank_checkpoint,
    verify_checkpoint,
)
from tinyarch_lab.train import TrainingStream, add_train_arguments


def test_save_tensor_inline_signature_matches_disk(tmp_path):
    payload = {
        "weight": torch.randn(32, 64),
        "bias": torch.randn(64),
        "nested": {"step": 7, "ids": torch.arange(16, dtype=torch.int32)},
    }
    target = tmp_path / "payload.pt"
    sig = _save_tensor(target, payload)
    assert sig == _signature(target)
    loaded = torch.load(target, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["weight"], payload["weight"])
    assert torch.equal(loaded["bias"], payload["bias"])
    assert torch.equal(loaded["nested"]["ids"], payload["nested"]["ids"])


def test_save_verify_load_checkpoint_roundtrip_with_compact_stream(tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "dev").mkdir(parents=True)
    (data_dir / "heldout_val").mkdir(parents=True)
    (data_dir / "train" / "part.txt").write_text("First training sentence.\nSecond training sentence.\n")
    (data_dir / "dev" / "dev.txt").write_text("Dev sentence.\n")
    (data_dir / "heldout_val" / "val.txt").write_text("Heldout sentence.\n")

    cfg = LMConfig(vocab_size=259, seq_len=8, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=32)
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        ["--dataset", "shards", "--data-dir", str(data_dir), "--batch-size", "2", "--pack-mode", "varlen"]
    )

    stream = TrainingStream(cfg, args)
    _ = stream.batch()
    model = torch.nn.Linear(8, 8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ckpt_dir = tmp_path / "ckpt" / "step-1"
    save_checkpoint(
        ckpt_dir,
        model,
        optimizer,
        {"step": 1, "tokens": 16},
        model_hash="mh",
        protocol_hash="ph",
        mode="research",
        data_stream=stream,
    )
    manifest = verify_checkpoint(ckpt_dir)
    assert manifest["files"]["model.pt"] == _signature(ckpt_dir / "model.pt")
    assert manifest["files"]["data_stream.pt"] == _signature(ckpt_dir / "data_stream.pt")

    saved_stream = torch.load(ckpt_dir / "data_stream.pt", map_location="cpu", weights_only=True)
    assert saved_stream["state_format"] == "tensor_v2"
    assert isinstance(saved_stream["doc_buffer_tokens"], torch.Tensor)
    assert isinstance(saved_stream["doc_buffer_lengths"], torch.Tensor)

    restored_stream = TrainingStream(cfg, args)
    state = load_checkpoint(
        ckpt_dir,
        model,
        optimizer,
        model_hash="mh",
        protocol_hash="ph",
        mode="research",
        data_stream=restored_stream,
    )
    assert state["step"] == 1
    x1, y1, cu1 = stream.batch()
    x2, y2, cu2 = restored_stream.batch()
    assert torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(cu1, cu2)

    # Verify legacy list-based TrainingStream state_dict still loads cleanly.
    legacy_stream = TrainingStream(cfg, args)
    legacy_state = {
        "buffer": [1, 2, 3],
        "doc_buffer": [[4, 5], [6]],
        "generator": saved_stream["generator"],
        "rank": 0,
        "world_size": 1,
        "dataset": saved_stream["dataset"],
    }
    legacy_stream.load_state_dict(legacy_state)
    assert legacy_stream.buffer == [1, 2, 3]
    assert legacy_stream.doc_buffer == [[4, 5], [6]]


def test_load_checkpoint_rejects_malicious_pickle_without_executing_reduce(tmp_path):
    import pytest

    pwned = tmp_path / "pwned.txt"

    class Exploit:
        def __reduce__(self):
            return (eval, (f"open({str(pwned)!r}, 'w').write('pwned')",))

    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ckpt_dir = tmp_path / "run" / "checkpoints" / "step-1"
    save_checkpoint(
        ckpt_dir,
        model,
        optimizer,
        {"step": 1, "tokens": 8},
        model_hash="mh",
        protocol_hash="ph",
        mode="research",
    )

    for target_name in ("rng.pt", "data_stream.pt"):
        bad_file = ckpt_dir / target_name
        with bad_file.open("wb") as stream:
            pickle.dump(Exploit(), stream)
        manifest = json.loads((ckpt_dir / "complete.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(bad_file.read_bytes()).hexdigest()
        manifest["files"][target_name] = {"bytes": bad_file.stat().st_size, "sha256": digest}
        (ckpt_dir / "complete.json").write_text(json.dumps(manifest), encoding="utf-8")

        class DummyStream:
            def load_state_dict(self, state):
                pass

        with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
            load_checkpoint(
                ckpt_dir,
                model,
                optimizer,
                model_hash="mh",
                protocol_hash="ph",
                mode="research",
                data_stream=DummyStream() if target_name == "data_stream.pt" else None,
            )
        assert not pwned.exists()


def test_resolve_shared_dir_rejects_traversal_absolute_and_symlinks(tmp_path):
    import pytest

    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "rank-0" / "checkpoints" / "step-1"
    shared_ok = run_dir / "checkpoints" / "step-1" / "dcp"
    shared_ok.mkdir(parents=True)
    (shared_ok / ".metadata").write_bytes(b"meta")

    save_fsdp2_rank_checkpoint(
        ckpt_dir,
        {"step": 1, "tokens": 8},
        model_hash="mh",
        protocol_hash="ph",
        mode="research",
        format_name="fsdp2_dcp",
        shared_dir=shared_ok,
    )
    assert verify_checkpoint(ckpt_dir)["format"] == "fsdp2_dcp"

    # Absolute and escaping paths are rejected
    with pytest.raises(ValueError, match="relative"):
        _resolve_shared_dir(ckpt_dir, str(shared_ok))
    with pytest.raises(ValueError, match="escapes"):
        _resolve_shared_dir(ckpt_dir, "../../../../outside")

    # Symlink component is rejected
    outside = tmp_path / "outside"
    outside.mkdir()
    link_target = run_dir / "checkpoints" / "step-1" / "sym_dcp"
    link_target.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        _resolve_shared_dir(ckpt_dir, "../../../checkpoints/step-1/sym_dcp")

    # Tampered complete.json with escaping shared_dir fails in verify_checkpoint and load_weights_for_transfer
    manifest_path = ckpt_dir / "complete.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shared_dir"] = "../../../../outside"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        verify_checkpoint(ckpt_dir)

    rank0_ckpt = run_dir / "rank-0" / "checkpoints" / "step-2"
    rank0_shared = run_dir / "checkpoints" / "step-2"
    rank0_shared.mkdir(parents=True)
    _save_tensor(rank0_shared / "model.pt", torch.nn.Linear(2, 2).state_dict())
    _save_tensor(rank0_shared / "optimizer.pt", {})
    save_fsdp2_rank_checkpoint(
        rank0_ckpt,
        {"step": 2, "tokens": 16},
        model_hash="mh",
        protocol_hash="ph",
        mode="research",
        format_name="fsdp2_rank0",
        shared_dir=rank0_shared,
        shared_files={
            "model.pt": _signature(rank0_shared / "model.pt"),
            "optimizer.pt": _signature(rank0_shared / "optimizer.pt"),
        },
    )
    m2 = json.loads((rank0_ckpt / "complete.json").read_text(encoding="utf-8"))
    m2["shared_dir"] = "/tmp/evil"
    (rank0_ckpt / "complete.json").write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        load_weights_for_transfer(rank0_ckpt)
