"""Restart contracts: configuration precedence, integrity, RNG and event rewind."""

import json
import random

import numpy as np
import pytest
import torch

from tinyarch_lab.runtime.checkpoint import load_checkpoint, resolve_checkpoint, save_checkpoint
from tinyarch_lab.runtime.site import configure_environment, load_site_config
from tinyarch_lab.runtime.tracking import MetricsLogger, atomic_json


def test_site_precedence_and_environment(tmp_path):
    config = tmp_path / "site.json"
    config.write_text(json.dumps({"backend": "cpu", "data_dir": "file-data"}))
    site = load_site_config(config, {"data_dir": "cli-data"}, {"TINYARCH_LAB_BACKEND": "ddp"})
    assert site["backend"] == "cpu"
    assert site["data_dir"] == "cli-data"
    site.update(runtime_dir=str(tmp_path / "runtime"), hf_cache_dir=str(tmp_path / "cache"))
    env = {}
    updates = configure_environment(site, env)
    assert env == updates
    assert (tmp_path / "runtime" / "tmp").is_dir()
    assert env["HF_HOME"] == str(tmp_path / "cache")


def test_checkpoint_rng_optimizer_and_compatibility(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    expected = {key: value.clone() for key, value in model.state_dict().items()}

    class Stream:
        cursor = 3

        def state_dict(self):
            return {"cursor": self.cursor}

        def load_state_dict(self, state):
            self.cursor = state["cursor"]

    stream = Stream()
    path = tmp_path / "checkpoints" / "step-1"
    kwargs = dict(model_hash="model", protocol_hash="protocol", mode="research")
    save_checkpoint(path, model, optimizer, {"step": 1}, data_stream=stream, **kwargs)
    draws = random.random(), np.random.rand(), torch.rand(2)
    with torch.no_grad():
        model.weight.zero_()
    stream.cursor = 7
    assert resolve_checkpoint(tmp_path) == path
    state = load_checkpoint(path, model, optimizer, data_stream=stream, **kwargs)
    assert state["step"] == 1 and stream.cursor == 3
    assert random.random() == draws[0] and np.random.rand() == draws[1]
    assert torch.equal(torch.rand(2), draws[2])
    assert all(torch.equal(model.state_dict()[key], value) for key, value in expected.items())
    assert optimizer.state_dict()["state"]
    with pytest.raises(ValueError, match="model_hash"):
        load_checkpoint(path, **{**kwargs, "model_hash": "changed"})
    with (path / "model.pt").open("ab") as output:
        output.write(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(path, **kwargs)


def test_tracking_rewind_and_finite_atomic_json(tmp_path):
    logger = MetricsLogger(tmp_path)
    logger.log(step=1, loss=2.0)
    logger.log(step=2, loss=1.0)
    with logger.path.open("a") as stream:
        stream.write('{"step":')
    assert logger.rewind_events(1) == 2
    assert [json.loads(line)["step"] for line in logger.path.read_text().splitlines()] == [1]
    logger.log(step=2, loss=1.5)
    assert len(logger.path.read_text().splitlines()) == 2
    target = tmp_path / "metadata.json"
    atomic_json(target, {"valid": True})
    with pytest.raises(ValueError):
        atomic_json(target, {"value": float("nan")})
    assert json.loads(target.read_text()) == {"valid": True}
