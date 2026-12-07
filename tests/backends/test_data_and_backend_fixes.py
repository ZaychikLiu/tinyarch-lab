"""Regression coverage for Round-2 materialization, data cursors and watchdog retries."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tinyarch_lab.backends.gpu_distributed import FSDP2Plan, apply_fsdp2
from tinyarch_lab.backends.speedups import AsyncBatchPrefetcher
from tinyarch_lab.data.pipeline import ShardDataset
from tinyarch_lab.data.prepare import prepare_dataset
from tinyarch_lab.experiments.export_data import _audit_atlas_preset, _dump_compact_json
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.models.registry import build_model, get_preset


@pytest.mark.parametrize("late_collision", [False, True])
def test_split_collision_preflights_every_destination(tmp_path, late_collision):
    output = tmp_path / "dataset"
    split = "heldout_val" if late_collision else "train"
    source = output / split / f"{split}.bin"
    source.parent.mkdir(parents=True)
    np.arange(32, dtype="<u2").tofile(source)
    original = source.read_bytes()

    with pytest.raises(ValueError, match=rf"{split}/{split}.bin.*collides with a source shard"):
        prepare_dataset("local", output, data_dir=source.parent, layout="split")

    assert source.read_bytes() == original
    assert sorted(p for p in output.rglob("*") if p.is_file()) == [source]


def _legacy_shard_checkpoint(shards, cursor, *, rank, world_size, chunk_size=65536):
    # Byte-for-byte v1 identity: SHA256 of concatenated per-file SHA256s.
    from tinyarch_lab.data.tokenizer import ByteTokenizer

    contents = [hashlib.sha256(path.read_bytes()).digest() for path in sorted(shards)]
    return {
        "version": 1,
        "cursor": cursor,
        "shards_hash": hashlib.sha256(b"".join(contents)).hexdigest(),
        "rank": rank,
        "world_size": world_size,
        "binary_dtype": "<u2",
        "chunk_size": chunk_size,
        "text_key": "text",
        "tokens_key": "input_ids",
        "tokenizer_hash": ByteTokenizer().fingerprint,
    }


def test_v1_shard_restore_keeps_whole_shard_order_on_underpartitioned_rank(tmp_path):
    shard = tmp_path / "a.jsonl"
    shard.write_text("".join(json.dumps({"input_ids": [i]}) + "\n" for i in range(7)))
    state = _legacy_shard_checkpoint([shard], 2, rank=0, world_size=3)
    stream = ShardDataset([shard], rank=0, world_size=3)
    stream.load_state_dict(state)
    assert next(iter(stream)) == [2]

    # A v2 snapshot taken partway through a v1 replay must retain its ordering.
    snapshot = stream.state_dict()
    assert snapshot["version"] == 2
    resumed = ShardDataset([shard], rank=0, world_size=3)
    resumed.load_state_dict(snapshot)
    assert list(resumed) == [[3], [4], [5], [6]]
    assert list(resumed) == [[0], [3], [6]]

    idle = ShardDataset([shard], rank=2, world_size=3)
    idle.load_state_dict(_legacy_shard_checkpoint([shard], 0, rank=2, world_size=3))
    assert list(idle) == []


def test_v1_shard_restore_validates_even_other_ranks_shards(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_bytes(b"one\rtwo\r\nthree\n")
    second.write_bytes(b"other\n")
    shards = [second, first]
    state = _legacy_shard_checkpoint(shards, 1, rank=0, world_size=2)
    stream = ShardDataset(shards, rank=0, world_size=2)
    stream.load_state_dict(state)
    assert list(stream) == [list(b"two\n"), list(b"three\n")]

    second.write_bytes(b"alter\n")
    with pytest.raises(ValueError, match="Incompatible shard stream state"):
        stream.load_state_dict(state)


def test_v2_shard_restore_seeks_into_rank_partition(tmp_path):
    shard = tmp_path / "shard.bin"
    np.arange(18, dtype="<u2").tofile(shard)
    stream = ShardDataset([shard], rank=1, world_size=3, chunk_size=2)
    assert next(iter(stream)) == [6, 7]
    state = stream.state_dict()
    assert state["version"] == 2 and state["byte_offset"] == 16

    resumed = ShardDataset([shard], rank=1, world_size=3, chunk_size=2)
    resumed.load_state_dict(state)
    assert list(resumed) == [[8, 9], [10, 11]]
    with pytest.raises(ValueError, match="Invalid shard stream byte_offset"):
        resumed.load_state_dict({k: v for k, v in state.items() if k != "byte_offset"})


def test_prefetch_snapshot_inside_yield_returns_last_delivered_cursor():
    produced_ahead = threading.Event()

    class Stream:
        cursor = 0

        def batch(self):
            self.cursor += 1
            if self.cursor == 3:
                produced_ahead.set()
            return (self.cursor,)

        def state_dict(self):
            return {"cursor": self.cursor}

        def load_state_dict(self, state):
            self.cursor = state["cursor"]

    prefetch = AsyncBatchPrefetcher(Stream(), depth=2)
    result = []
    errors = []

    def consume():
        try:
            batches = prefetch.iter_batches(4)
            try:
                for (item,) in batches:
                    assert item == 1
                    assert produced_ahead.wait(2)
                    result.append(prefetch.state_dict())
                    break
            finally:
                batches.close()
        except BaseException as exc:
            errors.append(exc)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    consumer.join(timeout=3)
    try:
        assert not consumer.is_alive(), "state_dict blocked inside iter_batches"
        assert not errors, errors
        assert result == [{"cursor": 1}]
        assert prefetch.state_dict() == {"cursor": 1}
        assert prefetch.prefetch_step(2) == [(2,), (3,)]
    finally:
        prefetch.close()


@pytest.mark.parametrize("source", ["default", "env", "site", "cli"])
def test_watchdog_retries_from_local_checkpoint_without_replaying_seed(tmp_path, source):
    repo = Path(__file__).resolve().parents[2]
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"output_dir": str(tmp_path / "site runs")}))
    args = ["--resume", "seed-checkpoint"]
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        WD_PYTHON=sys.executable,
        WD_TEST_DIR=str(tmp_path),
        MAX_RESTARTS="1",
        RESTART_DELAY_SECONDS="0",
        USE_TORCHRUN="0",
        NPROC_PER_NODE="1",
        NNODES="1",
    )
    env.pop("TINYARCH_LAB_OUTPUT_DIR", None)
    if source in {"env", "site", "cli"}:
        env["TINYARCH_LAB_OUTPUT_DIR"] = str(tmp_path / "env runs")
    if source in {"site", "cli"}:
        args.extend(["--site-config", str(site)])
    if source == "cli":
        args.append(f"--output={tmp_path / 'cli runs'}")
    output_dirs = {"default": "local/runs", "env": "env runs", "site": "site runs", "cli": "cli runs"}
    env["WD_EXPECTED_OUTPUT"] = str(tmp_path / output_dirs[source])

    # Only replace training. The watchdog uses the real checkpoint resolver.
    launcher = tmp_path / "python3"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "tinyarch_lab" && "${3:-}" == "train" ]]; then\n'
        "  shift 3\n"
        '  exec "$WD_PYTHON" "$WD_TEST_DIR/fake_train.py" "$@"\n'
        "fi\n"
        'exec "$WD_PYTHON" "$@"\n'
    )
    launcher.chmod(0o755)
    (tmp_path / "fake_train.py").write_text(
        """
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--resume")
args, _ = parser.parse_known_args()
record = Path(os.environ["WD_TEST_DIR"]) / "resumes"
retrying = record.exists()
with record.open("a") as out:
    out.write(args.resume + "\\n")
if not retrying:
    checkpoint = Path(os.environ["WD_EXPECTED_OUTPUT"]) / "checkpoints" / "step-2"
    checkpoint.mkdir(parents=True)
    files = {}
    for name in ("model.pt", "optimizer.pt", "rng.pt", "trainer_state.json"):
        data = b'{"step": 2}' if name == "trainer_state.json" else b"test"
        (checkpoint / name).write_bytes(data)
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (checkpoint / "complete.json").write_text(json.dumps({"version": 1, "files": files}))
    sys.exit(1)
"""
    )
    env["PATH"] = os.pathsep.join((str(tmp_path), env["PATH"]))
    result = subprocess.run(
        ["bash", str(repo / "launch/watchdog.sh"), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "resumes").read_text().splitlines() == ["seed-checkpoint", "auto"]


@pytest.mark.parametrize(
    ("preset", "parameter_name"),
    [
        ("unet_skip", "bridge_gate"),
        ("stable_gdn2_ellipsoid", "ellipsoid_theta"),
        ("m2rnn", "m2rnn_A"),
    ],
)
def test_fsdp2_meta_init_restores_architecture_parameters(monkeypatch, preset, parameter_name):
    config_overrides = dict(
        vocab_size=32,
        seq_len=8,
        d_model=16,
        n_layers=4,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_ff=32,
    )
    eager_model = build_model(preset, **config_overrides)
    with torch.device("meta"):
        model = build_model(preset, **config_overrides)

    def materialize_on_cpu(*, device):
        torch.nn.Module.to_empty(model, device="cpu")
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float("nan"))
        return model

    fake_fsdp = types.ModuleType("torch.distributed.fsdp")
    fake_fsdp.fully_shard = lambda *_args, **_kwargs: None
    fake_fsdp.MixedPrecisionPolicy = lambda **kwargs: kwargs
    fake_fsdp.CPUOffloadPolicy = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "torch.distributed.fsdp", fake_fsdp)
    monkeypatch.setattr("torch.distributed.device_mesh.init_device_mesh", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("tinyarch_lab.backends.gpu_distributed.resolve_backend", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _rank: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(model, "to_empty", materialize_on_cpu)

    apply_fsdp2(model, FSDP2Plan(seq_len=8, meta_init=True))

    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    expected = {
        name: parameter
        for name, parameter in eager_model.named_parameters()
        if name.rsplit(".", 1)[-1] == parameter_name
    }
    assert expected
    for name, parameter in expected.items():
        torch.testing.assert_close(model.get_parameter(name), parameter, atol=0, rtol=0)
    with torch.no_grad():
        logits = model(torch.arange(8).unsqueeze(0))["logits"]
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    ("name", "field", "expected"),
    [
        ("loomformer", "loom_drop_qkv_proj", True),
        ("t3_looped_r4_moe", "moe_dense_prefix_layers", 1),
    ],
)
def test_atlas_preset_config_round_trips_through_the_public_export(name, field, expected):
    preset = get_preset(name)
    row = json.loads(_dump_compact_json(_audit_atlas_preset(name)))

    assert row["config_summary"][field] == expected
    assert row["config_summary"] == preset.to_dict()
    assert LMConfig.from_dict(row["config_summary"]) == preset
    assert LMConfig.from_dict(row["config_summary"]).fingerprint == row["config_fingerprint"]
    atlas = Path(__file__).resolve().parents[2] / "website/src/data/research_atlas.json"
    shipped = next(record for record in json.loads(atlas.read_text())["presets"] if record["name"] == name)
    assert shipped["config_summary"] == row["config_summary"]
