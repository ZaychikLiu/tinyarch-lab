"""Portable experiment artifacts and offline tracker integrations."""

import argparse
import csv
import json
import os
import struct
import tempfile
import time
from unittest.mock import Mock, patch

import pytest
import torch

from tinyarch_lab.checks.public import check_public_repo
from tinyarch_lab.cli import main
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.runtime import tracking
from tinyarch_lab.runtime.site import load_site_config
from tinyarch_lab.train import add_train_arguments

BACKENDS = "jsonl,csv,tensorboard,wandb,swanlab"


def _csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _masked_crc(data):
    # Bitwise Castagnoli reference, independent of the event encoder.
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _records(path):
    with path.open("rb") as stream:
        while length_bytes := stream.read(8):
            (length,) = struct.unpack("<Q", length_bytes)
            assert stream.read(4) == struct.pack("<I", _masked_crc(length_bytes))
            payload = stream.read(length)
            assert len(payload) == length
            assert stream.read(4) == struct.pack("<I", _masked_crc(payload))
            yield payload


def _fields(payload):
    """Decode every protobuf field in the event, including nested messages."""
    cursor = 0

    def varint():
        nonlocal cursor
        value = 0
        for shift in range(0, 70, 7):
            byte = payload[cursor]
            cursor += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise AssertionError("unterminated varint")

    while cursor < len(payload):
        number, wire = divmod(varint(), 8)
        assert number > 0
        if wire == 0:
            yield number, varint()
            continue
        size = varint() if wire == 2 else {1: 8, 5: 4}[wire]
        value = payload[cursor : cursor + size]
        cursor += size
        assert len(value) == size
        yield number, value


def _scalar_events(path):
    for payload in _records(path):
        fields = dict(_fields(payload))
        if 5 in fields:
            for field, scalar in _fields(fields[5]):
                assert field == 1
                value = dict(_fields(scalar))
                yield fields[2], value[1].decode(), struct.unpack("<f", value[2])[0]


def test_tensorboard_record_encoding(tmp_path):
    writer = tracking.PureTensorBoardWriter(tmp_path)
    with pytest.raises(ValueError):
        writer.log_scalars(True, {"loss": 1.0})
    writer.log_scalars(130, {"loss": 1.125, "overflow": float("inf"), "flag": True}, wall_time=123.5)
    writer.close()
    (path,) = tmp_path.glob("events.out.tfevents.*")
    header, scalar = (dict(_fields(record)) for record in _records(path))
    assert header[3] == b"brain.Event:2"
    assert struct.unpack("<d", scalar[1]) == (123.5,)
    assert list(_scalar_events(path)) == [(130, "loss", 1.125)]


def _tracking_options():
    return dict(
        backends=BACKENDS,
        project="tinyarch_lab",
        run_name="test-run",
        wandb_mode="offline",
        swanlab_mode="local",
        config_record={},
        resume_step=0,
        manage_jsonl=True,
    )


_FAKE_SDK = """
import json
import os
from pathlib import Path
import time


def _call(action, **kwargs):
    directory = Path(os.environ["TINYARCH_LAB_TEST_SDK_DIR"])
    with (directory / f"{__name__}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(action=action, pid=os.getpid(), **kwargs)) + "\\n")
    if os.environ.get("TINYARCH_LAB_TEST_SDK_FAILURE") == action:
        raise RuntimeError(action)
    if os.environ.get("TINYARCH_LAB_TEST_SDK_HANG") == action:
        while not (directory / "release").exists():
            time.sleep(.01)


class Run:
    def log(self, values, *, step):
        _call("log", values=values, step=step)


def init(**kwargs):
    _call("init", **kwargs)
    return Run()


def finish(**kwargs):
    _call("finish", **kwargs)
"""


@pytest.fixture
def sdk_calls(tmp_path, monkeypatch):
    directory = tmp_path / "fake_sdks"
    directory.mkdir()
    for backend in ("wandb", "swanlab"):
        (directory / f"{backend}.py").write_text(_FAKE_SDK)
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setenv("TINYARCH_LAB_TEST_SDK_DIR", str(directory))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(directory), os.getenv("PYTHONPATH")))))
    yield directory
    (directory / "release").touch()


def test_csv_grows_columns_and_rewinds(tmp_path):
    writer = tracking.CsvMetricsWriter(tmp_path)
    writer.log({"step": 1, "loss": 2.0, "description": "ignore", "empty": None})
    writer.log({"step": 2, "loss": 1.5, "validation": {"val_bpb": 3.5}, "bad": float("inf")})
    path = tmp_path / "metrics.csv"
    rows = _csv(path)
    assert set(rows[0]) == {"step", "loss", "validation.val_bpb"}
    assert rows[0]["validation.val_bpb"] == ""
    assert float(rows[1]["validation.val_bpb"]) == 3.5
    resumed = tracking.CsvMetricsWriter(tmp_path)
    resumed.rewind(1)
    resumed.log({"step": 2, "loss": 1.25, "telemetry": {"grad_norm": 0.75}})
    rows = _csv(path)
    assert [int(row["step"]) for row in rows] == [1, 2]
    assert [float(row["loss"]) for row in rows] == [2.0, 1.25]
    assert float(rows[1]["telemetry.grad_norm"]) == 0.75
    assert rows[1].get("validation.val_bpb", "") == ""


def test_all_backends_receive_step(tmp_path, sdk_calls):
    tracker = tracking.ExperimentTracker(tmp_path, **_tracking_options())
    row = {"step": 7, "loss": 1.125, "flag": True, "validation": {"val_bpb": 2.5}}
    tracker.log(row, step_time_sec=0.5, tokens_per_step=64)
    tracker.close()
    (stored,) = _jsonl(tmp_path / "metrics.jsonl")
    assert {key: stored[key] for key in row} == row
    assert stored["perf"]["step_time_sec"] == 0.5
    (csv_row,) = _csv(tmp_path / "metrics.csv")
    assert "flag" not in csv_row
    assert float(csv_row["validation.val_bpb"]) == 2.5
    assert float(csv_row["perf.tokens_per_sec"]) == 128.0
    assert len(list((tmp_path / "trackers/tensorboard").glob("events.out.tfevents.*"))) == 1
    statuses = json.loads((tmp_path / "trackers_status.json").read_text())["backends"]
    assert {name: statuses[name]["status"] for name in BACKENDS.split(",")} == dict.fromkeys(
        BACKENDS.split(","), "active"
    )
    for backend, mode in (("wandb", "offline"), ("swanlab", "local")):
        start, log, finish = _jsonl(sdk_calls / f"{backend}.jsonl")
        assert [call["action"] for call in (start, log, finish)] == ["init", "log", "finish"]
        assert start["mode"] == mode
        assert log["step"] == 7
        assert "flag" not in log["values"]
        assert log["values"]["loss"] == 1.125
        assert log["values"]["validation/val_bpb"] == 2.5


def test_step_latency_percentiles_use_observed_durations(tmp_path):
    tracker = tracking.ExperimentTracker(tmp_path, backends="csv")
    tracker.log({"step": 1}, step_time_sec=1.0, tokens_per_step=16)
    tracker.log({"step": 2}, step_time_sec=3.0, tokens_per_step=16)
    tracker.close()
    row = _csv(tmp_path / "metrics.csv")[-1]
    assert float(row["perf.step_time_sec"]) == 3.0
    assert float(row["perf.tokens_per_sec"]) == pytest.approx(16 / 3)
    assert [float(row[f"perf.step_time_p{p}_sec"]) for p in (50, 90, 99)] == pytest.approx([2.0, 2.8, 2.98])


def test_missing_swanlab_keeps_local_outputs(tmp_path, sdk_calls):
    (sdk_calls / "swanlab.py").write_text('raise ModuleNotFoundError("swanlab")\n')
    options = _tracking_options()
    options["backends"] = "csv,jsonl,tensorboard,swanlab"
    tracker = tracking.ExperimentTracker(tmp_path, **options)
    row = {"step": 1, "loss": 0.5}
    tracker.log(row, step_time_sec=0.5, tokens_per_step=8)
    tracker.close()
    status = json.loads((tmp_path / "trackers_status.json").read_text())["backends"]
    assert status["swanlab"]["status"] == "degraded"
    assert all(status[name]["status"] == "active" for name in ("csv", "jsonl", "tensorboard"))
    (event_file,) = (tmp_path / "trackers/tensorboard").glob("events.out.tfevents.*")
    assert (1, "loss", 0.5) in _scalar_events(event_file)
    (stored,) = _jsonl(tmp_path / "metrics.jsonl")
    assert {key: stored[key] for key in row} == row
    assert stored["perf"]["step_time_sec"] == 0.5
    assert float(_csv(tmp_path / "metrics.csv")[0]["loss"]) == 0.5


def _model_config():
    return LMConfig(vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16)


def test_run_record_counts_instantiated_parameters(tmp_path):
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args(
        ["--preset", "dense_gqa", "--batch-size", "2", "--grad-accum", "3", "--bf16", "--output", str(tmp_path)]
    )
    config = _model_config()
    model = torch.nn.ParameterList(
        [
            torch.nn.Parameter(torch.ones(2, 3)),
            torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16)),
            torch.nn.Parameter(torch.ones(5), requires_grad=False),
        ]
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": [model[0]], "lr": 0.02, "weight_decay": 0.1},
            {"params": [model[1]], "lr": 0.01, "weight_decay": 0.0},
        ]
    )
    record = tracking.build_resolved_run_record(
        model=model,
        optimizer=optimizer,
        config=config,
        args=args,
        backend="cpu",
        world_size=2,
        mixed_precision_active=False,
        config_fingerprint=config.fingerprint,
        source_fingerprint="fixture-source",
    )
    assert record["schema"] == "tinyarch-lab-run-record-v1"
    resolved = record["resolved"]
    assert resolved["total_params"] == 15
    assert resolved["trainable_params"] == 10
    assert resolved["param_dtypes"] == {"torch.float32": 11, "torch.bfloat16": 4}
    assert resolved["optimizer_class"] == "AdamW"
    assert resolved["optimizer_param_group_count"] == 2
    assert [(g["param_count"], g["lr"], g["weight_decay"]) for g in resolved["optimizer_param_groups"]] == [
        (6, 0.02, 0.1),
        (4, 0.01, 0.0),
    ]
    assert resolved["config_fingerprint"] == config.fingerprint
    assert resolved["source_fingerprint"] == "fixture-source"
    assert resolved["preset"] == "dense_gqa"
    assert resolved["bf16_requested"] is True
    assert resolved["mixed_precision_active"] is False
    assert [
        resolved[k]
        for k in ("backend", "world_size", "seq_len", "batch_size", "grad_accum", "batch_global", "tokens_per_step")
    ] == ["cpu", 2, 8, 2, 3, 12, 96]
    provenance = record["provenance"]
    assert provenance["seed"] == args.seed and provenance["dataset"] == "synthetic"
    assert provenance["python_version"] and provenance["torch_version"]
    assert provenance["launch_args"]["preset"] == "dense_gqa"
    encoded = json.dumps(record, allow_nan=False)
    assert str(tmp_path) not in encoded
    (tmp_path / "run_record.json").write_text(encoded)
    check = check_public_repo(tmp_path)
    assert check["passed"], check["findings"]


@pytest.fixture
def cpu_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setenv("SWANLAB_MODE", "local")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(_model_config().to_dict()))
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}))
    run_dir = tmp_path / "run"
    argv = [
        "train",
        "--config",
        str(config),
        "--site-config",
        str(site),
        "--output",
        str(run_dir),
        "--backend",
        "cpu",
        "--steps",
        "4",
        "--batch-size",
        "2",
        "--eval-every",
        "2",
        "--telemetry-every",
        "2",
        "--trackers",
        BACKENDS,
        "--wandb-mode",
        "offline",
        "--swanlab-mode",
        "local",
        "--tracker-project",
        "tinyarch_lab",
        "--run-name",
        "cpu-test",
    ]
    # The in-process CLI updates the environment and resets the temp directory cache.
    with patch.dict(os.environ), patch.object(tempfile, "tempdir", tempfile.tempdir):
        yield run_dir, argv


def test_cpu_training_and_audit_with_all_trackers(cpu_run, sdk_calls, capsys):
    run_dir, argv = cpu_run
    assert main(argv) == 0
    for backend, field, value in (("wandb", "exit_code", 0), ("swanlab", "status", "SUCCESS")):
        start, *logs, finish = _jsonl(sdk_calls / f"{backend}.jsonl")
        assert start["action"] == "init"
        assert [(call["action"], call["step"]) for call in logs] == [("log", step) for step in range(1, 5)]
        assert finish["action"] == "finish" and finish[field] == value
    capsys.readouterr()
    events = _jsonl(run_dir / "metrics.jsonl")
    assert [row["step"] for row in events] == [1, 2, 3, 4]
    rows = _csv(run_dir / "metrics.csv")
    assert [int(row["step"]) for row in rows] == [1, 2, 3, 4]
    assert float(rows[-1]["validation.val_bpb"]) == pytest.approx(events[-1]["validation"]["val_bpb"])
    assert all(float(row["perf.tokens_per_sec"]) > 0 for row in rows)
    record = json.loads((run_dir / "run_record.json").read_text())
    assert record["resolved"]["tokens_per_step"] == 16
    assert all("perf" not in event for event in events)
    (event_file,) = (run_dir / "trackers/tensorboard").glob("events.out.tfevents.*")
    assert any(
        step == 4 and tag == "validation/val_bpb" and value == pytest.approx(events[-1]["validation"]["val_bpb"])
        for step, tag, value in _scalar_events(event_file)
    )
    assert main(["diagnose-run", str(run_dir), "--verify-audit"]) == 0
    assert json.loads(capsys.readouterr().out)["audit"]["passed"] is True


def test_tracker_finalizes_after_writer_error(cpu_run, sdk_calls, monkeypatch):
    from tinyarch_lab.train import train

    run_dir, argv = cpu_run
    monkeypatch.setattr(tracking.CsvMetricsWriter, "log", Mock(side_effect=OSError("write failed")))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    with pytest.raises(OSError, match="write failed"):
        train(parser.parse_args(argv[1:]))
    assert json.loads((run_dir / "run_status.json").read_text())["status"] == "failed"
    for backend, field, value in (("wandb", "exit_code", 1), ("swanlab", "status", "CRASHED")):
        start, finish = _jsonl(sdk_calls / f"{backend}.jsonl")
        assert start["action"] == "init"
        assert finish["action"] == "finish" and finish[field] == value


def test_tracker_settings_precedence(tmp_path):
    site = tmp_path / "site.json"
    env = {"SWANLAB_MODE": "local", "WANDB_MODE": "offline"}
    assert load_site_config(environ={"SWANLAB_MODE": ""})["swanlab_mode"] == "disabled"
    assert load_site_config(environ={})["trackers"] == "jsonl"
    assert load_site_config(environ=env)["swanlab_mode"] == "local"
    env.update(TINYARCH_LAB_SWANLAB_MODE="disabled", TINYARCH_LAB_TRACKERS="csv")
    settings = load_site_config(environ=env)
    assert (settings["swanlab_mode"], settings["trackers"]) == ("disabled", "csv")
    site.write_text(json.dumps({"trackers": "jsonl,csv", "swanlab_mode": "local"}))
    settings = load_site_config(site, environ=env)
    assert (settings["swanlab_mode"], settings["trackers"]) == ("local", "jsonl,csv")
    cli = {"swanlab_mode": "cloud", "trackers": "tensorboard"}
    settings = load_site_config(site, cli=cli, environ=env)
    assert (settings["swanlab_mode"], settings["trackers"]) == ("cloud", "tensorboard")
    assert settings["wandb_mode"] == "offline"


@pytest.mark.parametrize(
    "overrides",
    [
        {"unknown_tracker_setting": "local"},
        {"swanlab_mode": "unexpected"},
        {"trackers": []},
    ],
)
def test_invalid_site_settings_fail(tmp_path, overrides):
    site = tmp_path / "site.json"
    site.write_text(json.dumps(overrides))
    with pytest.raises(ValueError):
        load_site_config(site, environ={})


def test_unknown_tracker_fails(tmp_path):
    with pytest.raises(ValueError):
        tracking.ExperimentTracker(tmp_path, backends="unknown")


@pytest.mark.parametrize("failure", ["init", "log", "finish"])
def test_sdk_failure_preserves_local_tracking(tmp_path, sdk_calls, monkeypatch, failure):
    monkeypatch.setenv("TINYARCH_LAB_TEST_SDK_FAILURE", failure)
    tracker = tracking.ExperimentTracker(tmp_path, backends="jsonl,wandb")
    tracker.log({"step": 1, "loss": 0.25})
    tracker.close()
    assert _jsonl(tmp_path / "metrics.jsonl") == [{"step": 1, "loss": 0.25}]
    assert tracker.status["backends"]["wandb"] == {
        "status": "degraded",
        "mode": "offline",
        "error_type": "RuntimeError",
    }
    assert [call["action"] for call in _jsonl(sdk_calls / "wandb.jsonl")] == (
        ["init"] if failure == "init" else ["init", "log", "finish"]
    )


@pytest.mark.parametrize(("backends", "hang"), [("wandb", "init"), ("swanlab", "log"), ("wandb,swanlab", "finish")])
def test_tracker_reaps_hung_sdk_process(tmp_path, sdk_calls, monkeypatch, backends, hang):
    monkeypatch.setenv("TINYARCH_LAB_TEST_SDK_HANG", hang)
    monkeypatch.setattr(tracking, "_SDK_CLOSE_TIMEOUT", 1.0, raising=False)
    tracker = tracking.ExperimentTracker(tmp_path, backends=f"jsonl,{backends}")
    tracker.log({"step": 1, "loss": 0.25})
    start = time.monotonic()
    tracker.close()
    assert time.monotonic() - start < 1.5
    statuses = json.loads((tmp_path / "trackers_status.json").read_text())["backends"]
    for backend in backends.split(","):
        status = statuses[backend]
        assert (status["status"], status["error_type"]) == ("degraded", "TimeoutError")
        (blocked,) = [call for call in _jsonl(sdk_calls / f"{backend}.jsonl") if call["action"] == hang]
        assert blocked["pid"] != os.getpid()
        assert tracker._remote[backend]._process.returncode is not None
        assert not tracker._remote[backend]._sender.is_alive()
    assert _jsonl(tmp_path / "metrics.jsonl") == [{"step": 1, "loss": 0.25}]


def test_rewind_preserves_complete_malformed_row(tmp_path):
    log = tracking.MetricsLogger(tmp_path)
    log.log(step=1)
    good = log.path.read_bytes()
    log.path.write_bytes(good + b'{"step":\n')
    with pytest.raises(json.JSONDecodeError):
        log.rewind_events(1)
    assert log.path.read_bytes() == good + b'{"step":\n'
    log.path.write_bytes(good + b'{"note":"\xe2')
    assert log.rewind_events(1) == 1
    assert log.path.read_bytes() == good
    log.path.write_bytes(good + b'{"loss":NaN,')
    assert log.rewind_events(1) == 1
    assert log.path.read_bytes() == good


@pytest.mark.parametrize(
    ("value", "ending"),
    [
        (b"NaN", b"\n"),
        (b"Infinity", b"\n"),
        (b"-Infinity", b"\n"),
        (b"1e999", b"\n"),
        (b'NaN,"loss":0', b"\n"),
        (b"NaN", b""),
    ],
)
@pytest.mark.parametrize("step", [1, 2])
def test_rewind_rejects_nonfinite_rows_before_filtering(tmp_path, value, ending, step):
    log = tracking.MetricsLogger(tmp_path)
    log.log(step=1)
    original = log.path.read_bytes() + b'{"step":2,"details":{"loss":' + value + b"}}" + ending
    log.path.write_bytes(original)
    with pytest.raises(ValueError, match="Out of range float"):
        log.rewind_events(step)
    assert log.path.read_bytes() == original


def test_tensorboard_restart_identifies_first_replayed_step(tmp_path):
    tracker = tracking.ExperimentTracker(tmp_path, backends="tensorboard", resume_step=7)
    tracker.close()
    (path,) = (tmp_path / "trackers/tensorboard").glob("events.out.tfevents.*")
    _, marker = (dict(_fields(record)) for record in _records(path))
    assert marker[2] == 8
    assert dict(_fields(marker[7])) == {1: 1}
