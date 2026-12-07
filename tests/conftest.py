import os
import tempfile

import pytest
import torch


@pytest.fixture(autouse=True)
def isolate_runtime_env():
    """Prevent per-test runtime env/TMPDIR mutations from leaking to later tests."""
    keys = (
        "TMPDIR",
        "TEMP",
        "TMP",
        "HF_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "WANDB_MODE",
    )
    prev_env = {k: os.environ.get(k) for k in keys}
    prev_tempdir = tempfile.tempdir
    try:
        yield
    finally:
        for k, val in prev_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        tempfile.tempdir = prev_tempdir


@pytest.fixture(scope="session", autouse=True)
def single_threaded_cpu():
    """Tiny tensor tests should not pay large thread-pool launch costs."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_torch_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        yield
