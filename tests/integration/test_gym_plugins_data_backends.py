"""CPU contracts for campaign accounting, data isolation and backend admission."""

import copy
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import numpy as np
import pytest
import torch
from torch import nn

from tinyarch_lab.backends import dispatch
from tinyarch_lab.backends.gpu_distributed import build_fsdp2_plan
from tinyarch_lab.backends.tpu_xla import build_tpu_plan
from tinyarch_lab.data.eval import (
    compute_pass_at_k_and_pass_pow_k,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    evaluate_phonebook,
    evaluate_ruler_micro,
    evaluate_state_tracking_nc1,
)
from tinyarch_lab.data.pipeline import ShardDataset, SplitManager, pack_sequences_varlen
from tinyarch_lab.data.tokenizer import ByteTokenizer
from tinyarch_lab.gym.ledger import BudgetLedger
from tinyarch_lab.gym.packaging import package_candidate, sign_evidence, verify_evidence
from tinyarch_lab.gym.server import GymController


def test_sqlite_reservation_race_and_idempotent_settlement(tmp_path):
    path = tmp_path / "budget.sqlite"
    ledgers = [BudgetLedger(path, total_flops=100, max_runs=8) for _ in range(8)]
    barrier = Barrier(len(ledgers))

    def reserve(ledger):
        barrier.wait(timeout=10)
        return ledger.reserve(30)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            records = list(pool.map(reserve, ledgers))
        accepted = [r for r in records if r["status"] == "reserved"]
        assert len(accepted) == 3
        assert len({r["run_id"] for r in records}) == 8
        budget = ledgers[0].get_budget()
        assert (budget["reserved_flops"], budget["available_flops"], budget["used_runs"]) == (90, 10, 3)
        run = accepted[0]["run_id"]
        settled = ledgers[0].settle(run, 12, evidence={"ok": True})
        assert settled["released_flops"] == 18
        assert ledgers[1].settle(run, 12, evidence={"ok": True}) == settled
        with pytest.raises(ValueError, match="already settled"):
            ledgers[1].settle(run, 13, evidence={"ok": True})
        assert ledgers[1].get_budget()["available_flops"] == 28
        with pytest.raises(ValueError, match="exceeds"):
            ledgers[1].settle(accepted[1]["run_id"], 31)
        assert ledgers[1].get_run(accepted[1]["run_id"])["status"] == "reserved"
    finally:
        for ledger in ledgers:
            ledger.close()


def test_budget_exact_large_integer_reopen_and_run_limit(tmp_path):
    path = tmp_path / "large.sqlite"
    total = 10**30 + 7
    ledger = BudgetLedger(path, total, 1)
    record = ledger.reserve(total)
    ledger.close()
    ledger = BudgetLedger(path, total, 1)
    try:
        assert ledger.get_budget()["available_flops"] == 0
        ledger.settle(record["run_id"], 7)
        assert ledger.get_budget()["available_flops"] == 10**30
        assert ledger.reserve(1)["status"] == "rejected"
        assert ledger.get_budget()["used_runs"] == 1
        for invalid in (True, -1, 1.5, "01", 0):
            with pytest.raises(ValueError):
                ledger.reserve(invalid)
    finally:
        ledger.close()


def test_candidate_snapshot_deterministic_and_limits(tmp_path):
    files = {"candidate.py": "import torch\nx = torch.ones(2)\n", "README.md": "micro model"}
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    package = package_candidate(files)
    assert package == package_candidate(dict(reversed(list(files.items()))))
    assert package == package_candidate(tmp_path)
    assert package["file_count"] == 2
    assert package["total_bytes"] == sum(len(v.encode()) for v in files.values())
    with pytest.raises(ValueError, match="byte limit"):
        package_candidate(files, max_bytes=2)
    with pytest.raises(ValueError, match="file limit"):
        package_candidate(files, max_files=1)


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "import socket",
        "open('secret')",
        "eval('1')",
        "import torch\ntorch.save(1, 'x')",
        "x = (1).__class__",
        "from torch import load",
    ],
)
def test_candidate_ast_forbidden_capabilities(source):
    with pytest.raises(ValueError, match="forbidden"):
        package_candidate({"candidate.py": source})


@pytest.mark.parametrize("name", ["../x.py", "/x.py", "a/../x.py", "torch.py", "x.bin"])
def test_candidate_rejects_unsafe_paths(name):
    with pytest.raises(ValueError):
        package_candidate({name: "x = 1"})


def test_evidence_hmac_detached_snapshot_and_tampering():
    payload = {"metrics": {"loss": 1.25}, "run_id": 2}
    signed = sign_evidence(payload, "test-key")
    payload["metrics"]["loss"] = 99
    assert verify_evidence(signed, "test-key")
    assert not verify_evidence(signed, "wrong-key")
    for field, value in (("payload", payload), ("algorithm", "none"), ("signature", "0" * 64)):
        modified = copy.deepcopy(signed)
        modified[field] = value
        assert not verify_evidence(modified, "test-key")


def test_gym_mcp_jsonrpc_and_stdio():
    controller = GymController(total_flops=100, secret_key="test-key")
    try:
        result = controller.handle_mcp_request(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_budget"}}
        )
        assert result["id"] == 4
        assert result["result"]["structuredContent"]["total_flops"] == 100
        assert json.loads(result["result"]["content"][0]["text"])["available_flops"] == 100
        for method, code in (("missing", -32601), ("tools/call", -32602)):
            response = controller.handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": method})
            assert response["error"]["code"] == code
        assert controller.handle_mcp_request({"jsonrpc": "2.0", "method": "ping"}) is None
        output = io.StringIO()
        controller.serve_stdio(io.StringIO('bad-json\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'), output)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        assert responses[0]["error"]["code"] == -32700
        assert {t["name"] for t in responses[1]["result"]["tools"]} >= {
            "get_budget",
            "audit_candidate",
            "submit_candidate_run",
        }
    finally:
        controller.close()


def test_gym_http_handler_in_memory(monkeypatch):
    # Capture the real handler without opening a socket or launching model work.
    class MemoryServer:
        def __init__(self, address, handler):
            self.handler = handler

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr("tinyarch_lab.gym.server.ThreadingHTTPServer", MemoryServer)
    controller = GymController(total_flops=321, secret_key="test-key")
    try:
        server = controller.start_http_server()
        for path, body, expected in (
            ("/v1/call", b'{"name":"get_budget"}', 200),
            ("/missing", b"{}", 404),
            ("/v1/call", b"[]", 400),
        ):
            handler = object.__new__(server.handler)
            handler.path = path
            handler.headers = {"Content-Length": str(len(body))}
            handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
            handler.connection = type("Connection", (), {"settimeout": lambda self, value: None})()
            status = []
            handler.send_response = status.append
            handler.send_header = lambda *args: None
            handler.end_headers = lambda: None
            handler.do_POST()
            assert status == [expected]
            data = json.loads(handler.wfile.getvalue())
            assert data["total_flops"] == 321 if expected == 200 else "error" in data
    finally:
        controller.close()


def test_byte_tokenizer_unicode_specials_and_split_codepoint():
    tokenizer = ByteTokenizer()
    text = "模型 café 🐇"
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert tokenizer.decode(ids) == text
    assert sum(tokenizer.bytes_per_token(ids)) == len(text.encode())
    assert tokenizer.bytes_per_token(tokenizer.pad_id) == 0
    assert tokenizer.decode_bytes(tokenizer.encode("模")[:1]) == "模".encode()[:1]
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode(tokenizer.encode("模")[:1])
    with pytest.raises(ValueError):
        tokenizer.decode([259])
    assert len(tokenizer.fingerprint) == 64


def test_shard_stream_order_reiteration_and_rank_partition(tmp_path):
    a, b, c = [tmp_path / name for name in ("a.txt", "b.jsonl", "c.bin")]
    a.write_text("A\nB\n")
    b.write_text('{"input_ids":[7,8]}\n{"text":"C"}\n')
    np.array([9, 10, 11], dtype="<u2").tofile(c)
    paths = [c, b, a]
    expected = [[65, 10], [66, 10], [7, 8], [67], [9, 10], [11]]
    dataset = ShardDataset(paths, chunk_size=2)
    assert list(dataset) == list(dataset) == expected
    assert list(ShardDataset(paths, rank=0, world_size=2, chunk_size=2)) == expected[:2] + expected[4:]
    assert list(ShardDataset(paths, rank=1, world_size=2)) == expected[2:4]
    with pytest.raises(ValueError, match="Duplicate"):
        ShardDataset([a, a])


def test_varlen_preserves_transitions_and_document_boundaries():
    packed = pack_sequences_varlen([[1, 2, 3, 4], [], [5, 99]], 2, 99)
    assert packed["input_ids"].tolist() == [1, 2, 3, 4, 5]
    assert packed["targets"].tolist() == [2, 3, 4, 99, 99]
    assert packed["cu_seqlens"].tolist() == [0, 2, 4, 5]
    assert packed["cu_seqlens"].dtype == torch.int32
    assert packed["max_seqlen"] == 2


def test_split_manager_rejects_content_overlap_after_mutation(tmp_path):
    import os

    paths = [tmp_path / f"{name}.txt" for name in SplitManager.names]
    for i, path in enumerate(paths):
        path.write_text(str(i))
    splits = SplitManager(dict(zip(SplitManager.names, [[p] for p in paths])))
    assert splits["train"] == (paths[0],)
    prev_ns = paths[2].stat().st_mtime_ns
    paths[2].write_text(paths[0].read_text())
    if paths[2].stat().st_mtime_ns == prev_ns:
        os.utime(paths[2], ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))
    with pytest.raises(ValueError, match="overlap/duplicate"):
        splits["heldout_val"]


class UniformLM(nn.Module):
    def __init__(self, vocab=16):
        super().__init__()
        self.vocab = vocab
        self.child = nn.Dropout()
        self.calls = []

    def forward(self, ids):
        self.calls.append(ids.clone())
        return {"logits": torch.zeros(*ids.shape, self.vocab)}


def test_language_eval_exact_bpb_quantiles_packing_and_training_flags():
    model = UniformLM()
    model.train()
    model.child.eval()
    batch = pack_sequences_varlen([[2, 3, 4], [5, 6]], 3, 1)
    batch["target_byte_lengths"] = torch.tensor([1, 2, 0, 1, 0])
    result = evaluate_bpb_and_cdf(model, [batch])
    assert result["num_tokens"] == 5 and result["num_bytes"] == 4
    assert result["val_bpb"] == pytest.approx(5.0)
    assert result["val_loss"] == pytest.approx(math.log(16))
    assert all(v == pytest.approx(math.log(16)) for v in result["nll_quantiles"].values())
    assert [call.shape[1] for call in model.calls] == [3, 2]
    assert model.training and not model.child.training
    with pytest.raises(ValueError, match="exact BPB"):
        evaluate_bpb_and_cdf(model, [[2, 3, 4]])
    slope = evaluate_long_ppl_slope(model, [[2] * 10], bucket_edges=(2, 4))
    assert slope["tokens_by_bucket"] == {"1-2": 2, "3-4": 2, "5+": 5}
    assert slope["slope"] == pytest.approx(0, abs=1e-12)


class ProbeOracle(nn.Module):
    """Independent interpreter of public probe encodings, with no answer access."""

    def __init__(self, task):
        super().__init__()
        self.task = task

    def forward(self, ids):
        logits = torch.full((*ids.shape, 32), -20.0)
        for row, tokens in enumerate(ids.tolist()):
            if self.task == "phonebook":
                key = tokens[-1]
                answer = dict(zip(tokens[:-2:2], tokens[1:-2:2]))[key]
            elif self.task == "ruler":
                if tokens[-1] in (2, 3):
                    answer = dict(zip(tokens[:-2:2], tokens[1:-2:2]))[tokens[-1]]
                elif 0 in tokens:
                    answer = tokens[tokens.index(1) + 1]
                else:
                    answer = max(range(4, 8), key=tokens[:-1].count)
            else:
                values = [x for x in tokens[:-2] if x]
                query = tokens[-1]
                if query == 2:
                    answer = sum(x - 4 for x in values) % 2 + 4
                elif query == 3:
                    answer = sum(x - 4 for x in values) % 5 + 4
                else:
                    state = query - 4
                    for op in values:
                        state = (1 - state if state < 2 else state) if op == 2 else (state + 1) % 5
                    answer = state + 4
            logits[row, -1, answer] = 20.0
        return logits


def test_synthetic_evals_recover_encoded_answers():
    phonebook = evaluate_phonebook(ProbeOracle("phonebook"), 32, 16, n_pairs_list=(1, 4, 7))
    assert all(v["accuracy"] == 1 for v in phonebook["by_n_pairs"].values())
    ruler = evaluate_ruler_micro(ProbeOracle("ruler"), 32, 16)
    assert all(ruler[name]["accuracy"] == 1 for name in ("niah", "variable_tracking", "freq_aggregation"))
    state = evaluate_state_tracking_nc1(ProbeOracle("state"), 32, 16, depth=10)
    assert all(state[name]["accuracy"] == 1 for name in ("parity", "modular_sum", "permutation_group"))


def test_pass_metrics_distinguish_coverage_from_reliability():
    metrics = compute_pass_at_k_and_pass_pow_k([[True, False, False, False], [True] * 4], 2)
    assert metrics["pass@k"] == pytest.approx(0.75)
    assert metrics["pass^k"] == pytest.approx((1 / 16 + 1) / 2)
    with pytest.raises(ValueError):
        compute_pass_at_k_and_pass_pow_k([[True]], 2)


def test_backend_formal_failure_and_recorded_fallback(monkeypatch):
    def probe(name):
        return replace(dispatch.BACKEND_TABLE[name], available=name == "reference_cpu", reason="test unavailable")

    monkeypatch.setattr(dispatch, "probe_backend", probe)
    with pytest.raises(RuntimeError, match="Required backend"):
        dispatch.resolve_backend("cuda_flash_attn", formal=True)
    with pytest.warns(RuntimeWarning, match="using reference_cpu"):
        result = dispatch.resolve_backend("cuda_flash_attn")
    assert result.name == "reference_cpu" and result.fallback_from == "cuda_flash_attn"
    assert dispatch.resolve_backend("cpu", formal=True).available


def test_verified_backend_rejects_later_case_mismatch_and_input_mutation():
    cases = [torch.tensor([0.0, 1.0]), torch.tensor([2.0, 3.0])]

    def reference(x):
        return x * 2

    def first_case_only(x):
        return x * 2 if x.max() < 2 else x

    def mutating_wrong(x):
        x.zero_()
        return x

    with pytest.warns(RuntimeWarning):
        chosen = dispatch.select_verified_backend([first_case_only, mutating_wrong, reference], reference, cases)
    assert chosen is reference
    assert torch.equal(cases[1], torch.tensor([2.0, 3.0]))
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="No candidate"):
        dispatch.select_verified_backend([lambda x: x * float("nan")], reference, cases)
    with pytest.raises(ValueError, match="At least one"):
        dispatch.select_verified_backend([reference], reference, [])


def test_distributed_plans_preserve_global_token_budget():
    fsdp = build_fsdp2_plan(
        world_size=4, local_rank=2, micro_batch_size=2, gradient_accumulation_steps=3, seq_len=32, precision="bf16"
    )
    tpu = build_tpu_plan(
        num_devices=4,
        data_parallel=2,
        fsdp_parallel=2,
        global_batch_size=8,
        gradient_accumulation_steps=3,
        seq_len=32,
        precision="bf16",
    )
    assert fsdp.global_batch_tokens == tpu.global_batch_tokens == 768
    assert tpu.mesh_shape == (2, 2)
    with pytest.raises(ValueError, match="local_rank"):
        build_fsdp2_plan(world_size=2, local_rank=2)
    with pytest.raises(ValueError, match="must equal"):
        build_tpu_plan(num_devices=4, data_parallel=2, fsdp_parallel=1)
    with pytest.raises(ValueError, match="divide evenly"):
        build_tpu_plan(num_devices=4, data_parallel=2, fsdp_parallel=2, global_batch_size=3)
