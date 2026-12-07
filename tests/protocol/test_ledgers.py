"""Public ledger seals, cost reconciliation, and resumed training audit contracts."""

import argparse
import json
from pathlib import Path

import pytest
import torch

from tinyarch_lab.audit_run import audit_run
from tinyarch_lab.export_run import _cost_proof_matches, check, record, sealed
from tinyarch_lab.models.config import LMConfig
from tinyarch_lab.train import add_train_arguments, train


@pytest.fixture
def completed(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            LMConfig(
                vocab_size=16, seq_len=8, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16
            ).to_dict()
        )
    )
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"runtime_dir": str(tmp_path / "runtime"), "hf_cache_dir": str(tmp_path / "cache")}))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    base = [
        "--config",
        str(config),
        "--site-config",
        str(site),
        "--output",
        str(tmp_path / "run"),
        "--backend",
        "cpu",
        "--steps",
        "3",
        "--batch-size",
        "1",
        "--eval-every",
        "1",
        "--save-every",
        "1",
    ]
    try:
        assert train(parser.parse_args([*base, "--max-wall-hours", "0.000000001"]))["status"] == "paused"
        assert train(parser.parse_args(base))["status"] == "complete"
        yield tmp_path / "run"
    finally:
        torch.set_num_threads(previous)


def test_resumed_train_and_immutable_export(completed, tmp_path):
    before = {p.name: p.read_bytes() for p in completed.glob("*.json*")}
    report = audit_run(completed)
    assert report["passed"], report
    assert before == {p.name: p.read_bytes() for p in completed.glob("*.json*")}
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(report))
    kwargs = dict(
        run_id="example", title="Diagnostic", method_id="dense_gqa", audit_path=audit, out_dir=tmp_path / "ledgers"
    )
    with pytest.raises(ValueError, match="explicit T0"):
        record(completed, **kwargs)
    result = record(completed, tier="T0", **kwargs)
    assert result["audit"]["passed"] and result["budget"]["tokens"] == 24
    with pytest.raises(FileExistsError):
        record(completed, tier="T0", **kwargs)
    path = completed / "budget.json"
    budget = json.loads(path.read_text())
    budget["cumulative_flops"] *= 1.03
    path.write_text(json.dumps(budget))
    assert "cumulative_flops" in audit_run(completed)["errors"]
    with pytest.raises(ValueError, match="Audit does not match"):
        record(completed, tier="T0", **kwargs)


@pytest.mark.parametrize(
    "artifact,field,value,check_name",
    [
        ("budget.json", "tokens", 99, "tokens"),
        ("provenance.json", "source_fingerprint", "0" * 64, "source_fingerprint"),
        ("provenance.json", "protocol_hash", "0" * 64, "protocol_fingerprint"),
        ("provenance.json", "model_hash", "0" * 16, "config_fingerprint"),
        ("bpb_final.json", "val_bpb", 99, "final_metrics"),
    ],
)
def test_audit_detects_tampering(completed, artifact, field, value, check_name):
    path = completed / artifact
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    assert check_name in audit_run(completed)["errors"]


def test_missing_and_nonfinite_artifacts(tmp_path):
    assert not audit_run(tmp_path)["passed"]
    (tmp_path / "provenance.json").write_text('{"value":NaN}')
    assert not audit_run(tmp_path)["passed"]
    assert not check(tmp_path)["passed"]


@pytest.mark.slow
def test_committed_evidence_and_t3():
    root = Path(__file__).resolve().parents[2]
    result = check(root)
    assert result["passed"], result
    manifest = json.loads((root / "configs/scaling/t3.json").read_text())
    assert len(manifest["cells"]) == 16
    assert all(c["status"] == "open" for c in manifest["cells"])
    bindings = {
        "dense": "dense_gqa",
        "moe": "t3_moe_relu2",
        "kda-dsa": "t3_hybrid_kda_dsa_moe",
        "looped": "t3_looped_moe",
    }
    for cell in manifest["cells"]:
        assert cell["arch_binding"]["preset"] == bindings[cell["family"]]
        assert cell["arch_binding"]["stored_layers"] == cell["depth"]
        assert cell["arch_binding"]["calibration_status"] == "pending_preflight"
    sparse = json.loads((root / "results/runs/t0_loop_prc_moe.json").read_text())
    assert sparse["metrics"]["cost_basis"] == "algorithmic_top_k"
    assert sparse["metrics"]["flops_per_token"] == sparse["cost_proof"]["algorithmic_flops_per_token"]


def test_even_resealed_empty_schema_rejected(tmp_path):
    path = tmp_path / "results/runs/empty.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(sealed({"schema": "tinyarch-lab-run-ledger-v1"})))
    assert "results/runs/empty.json: invalid evidence" in check(tmp_path)["errors"]


@pytest.mark.parametrize(
    "relative,mutation",
    [
        ("results/arena/loop_urm.json", lambda x: x["verificationMetrics"].update(dev_bpb=1.2)),
        ("results/arena/loop_urm.json", lambda x: x["verificationMetrics"].update(dev_bpb=True)),
        ("results/arena/loop_urm.json", lambda x: x.update(candidatesTrained=10)),
        ("results/arena/loop_urm.json", lambda x: x.update(candidatesTrained=True)),
        ("results/arena/loop_urm.json", lambda x: x.update(formalAttempts=True)),
        ("configs/scaling/t3.json", lambda x: x.update(training_flops=1e19)),
        ("configs/scaling/t3.json", lambda x: x["throughput_assumptions"]["a100_80gb"]["lower"].update(gpu_hours=-1)),
    ],
)
def test_resealed_false_claims_fail(tmp_path, relative, mutation):
    root = Path(__file__).resolve().parents[2]
    item = json.loads((root / relative).read_text())
    item.pop("record_fingerprint")
    mutation(item)
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sealed(item)))
    methods = tmp_path / "results/methods/index.json"
    methods.parent.mkdir(parents=True, exist_ok=True)
    # The arena lookup needs the actual corresponding method proof.
    if relative.startswith("results/arena"):
        catalog = json.loads((root / "results/methods/index.json").read_text())
        catalog.pop("record_fingerprint", None)
        catalog["methods"] = [entry for entry in catalog["methods"] if entry["id"] == "loop_urm"]
        assert len(catalog["methods"]) == 1
        methods.write_text(json.dumps(sealed(catalog)))
    assert relative + ": invalid evidence" in check(tmp_path)["errors"]


def test_explicit_incomplete_t0_is_exportable(completed, tmp_path):
    (completed / "bpb_final.json").unlink()
    report = audit_run(completed)
    audit = tmp_path / "partial-audit.json"
    audit.write_text(json.dumps(report))
    result = record(
        completed,
        run_id="partial",
        title="Incomplete diagnostic",
        method_id="dense_gqa",
        audit_path=audit,
        out_dir=tmp_path / "results/runs",
        tier="T0",
    )
    assert not result["audit"]["passed"]
    assert "results/runs/partial.json: invalid evidence" not in check(tmp_path)["errors"]


def test_source_fingerprint_cold_and_warm_agree():
    import os
    import subprocess
    import sys

    code = """
from tinyarch_lab.models.registry import get_preset
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint
from tinyarch_lab.protocol.compute import audit_model_cost
config = get_preset('dense_gqa')
cold = method_source_fingerprint(config)
audit_model_cost(config)
assert cold == method_source_fingerprint(config)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        close_fds=False,
        capture_output=True,
        text=True,
    )


def test_source_fingerprint_ignores_unrelated_loaded_plugins():
    import os
    import subprocess
    import sys

    code = """
from tinyarch_lab.models.registry import get_preset
from tinyarch_lab.models.plugins import discover_plugins, load_plugin
from tinyarch_lab.protocol.fingerprint import method_source_fingerprint
config = get_preset('simplehc')
before = method_source_fingerprint(config)
for name in discover_plugins():
    load_plugin(name)
assert before == method_source_fingerprint(config)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        close_fds=False,
        capture_output=True,
        text=True,
    )


def test_source_fingerprint_ignores_hidden_appledouble_py_files(tmp_path, monkeypatch):
    from tinyarch_lab.models.plugins import clear_plugin_cache
    from tinyarch_lab.protocol.fingerprint import method_source_fingerprint

    plugin_root = tmp_path / "plugins"
    plugin_dir = plugin_root / "dummy_plugin"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "method.json").write_text(
        json.dumps({"name": "dummy_plugin", "family": "residual", "title": "Dummy"}),
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(
        "config_overrides = {}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TINYARCH_LAB_METHOD_PATHS", str(plugin_root))
    clear_plugin_cache()
    try:
        cfg = LMConfig(
            name="dummy_plugin",
            family="residual",
            vocab_size=32,
            seq_len=8,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            d_ff=32,
        )
        clean_digest = method_source_fingerprint(cfg)
        (plugin_dir / "._sidecar.py").write_bytes(b"\x00\x05\x16\x07" + b"\xa3" * 64)
        (plugin_dir / ".hidden").mkdir()
        (plugin_dir / ".hidden" / "nested.py").write_bytes(b"\x00\x05\x16\x07" + b"\xa3" * 64)
        assert method_source_fingerprint(cfg) == clean_digest
    finally:
        monkeypatch.delenv("TINYARCH_LAB_METHOD_PATHS", raising=False)
        clear_plugin_cache()


def test_cost_proof_matches_is_portable_across_aten_decompositions():
    root = Path(__file__).resolve().parents[2]
    ledger = json.loads((root / "evidence/costs/t0_isoflop_anchor.json").read_text())
    proof = ledger["cost_proof"]
    variant = json.loads(json.dumps(proof))
    variant["op_counts"]["_unsafe_view"] = variant["op_counts"].get("_unsafe_view", 0) + 12
    variant["activation_bytes"] += 4096
    variant["forward"]["op_counts"]["_softmax"] = variant["forward"]["op_counts"].get("_softmax", 0) + 1
    assert _cost_proof_matches(proof, variant) is True

    for key, val in (
        ("matrix_flops", proof["matrix_flops"] + 1),
        ("params_total", proof["params_total"] + 1),
        ("optimizer_flops", proof["optimizer_flops"] + 1),
        ("unknown_ops", {"custom_op": 1}),
        ("flops_per_token", proof["flops_per_token"] * 1.05),
    ):
        tampered = json.loads(json.dumps(proof))
        tampered[key] = val
        assert _cost_proof_matches(proof, tampered) is False


def test_cost_proof_matches_rejects_tampered_moe_algorithmic_flops():
    root = Path(__file__).resolve().parents[2]
    moe_ledger = json.loads((root / "results/runs/t0_loop_prc_moe.json").read_text())
    proof = moe_ledger["cost_proof"]
    assert _cost_proof_matches(proof, proof) is True

    tampered_alg = json.loads(json.dumps(proof))
    tampered_alg["algorithmic_flops_per_token"] *= 0.9
    assert _cost_proof_matches(tampered_alg, proof) is False

    tampered_by_opt = json.loads(json.dumps(proof))
    tampered_by_opt["algorithmic_flops_per_token_by_optimizer"]["muon_hybrid"] *= 0.9
    assert _cost_proof_matches(tampered_by_opt, proof) is False

    tampered_ratio = json.loads(json.dumps(proof))
    tampered_ratio["sparse_discount_ratio"] = 0.0
    assert _cost_proof_matches(tampered_ratio, proof) is False

    omitted = json.loads(json.dumps(proof))
    omitted.pop("algorithmic_flops_per_token")
    assert _cost_proof_matches(omitted, proof) is False


def test_ledger_rejects_proof_seq_len_mismatch_empty_audit_checks_and_symlink_audit_artifact(completed, tmp_path):
    from tinyarch_lab.protocol.compute import audit_model_cost
    from tinyarch_lab.protocol.spec import PROTOCOLS

    # 1. Symlink audit_artifact pointing outside root is rejected
    root = Path(__file__).resolve().parents[2]
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"fake": True}))
    run_dir = tmp_path / "sym_check" / "results" / "runs"
    audit_dir = tmp_path / "sym_check" / "evidence" / "audits"
    run_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)
    base_run = json.loads((root / "results/runs/t0_dense_gqa.json").read_text())
    base_run.pop("record_fingerprint", None)
    (audit_dir / "sym.json").symlink_to(outside)
    base_run["audit_artifact"] = "evidence/audits/sym.json"
    (run_dir / "sym.json").write_text(json.dumps(sealed(base_run)))
    assert "results/runs/sym.json: invalid evidence" in check(tmp_path / "sym_check")["errors"]

    # 2. Embedded audit with empty or incomplete checks dict is rejected
    rep = audit_run(completed)
    audit_path = tmp_path / "audit_ok.json"
    audit_path.write_text(json.dumps(rep))
    exported = record(
        completed,
        run_id="good",
        title="T",
        method_id="dense_gqa",
        audit_path=audit_path,
        out_dir=tmp_path / "ledger_checks/results/runs",
        tier="T0",
    )
    bad_empty = json.loads(json.dumps(exported))
    bad_empty.pop("record_fingerprint", None)
    bad_empty["audit"]["checks"] = {}
    bad_empty_path = tmp_path / "ledger_checks/results/runs/bad_empty.json"
    bad_empty_path.write_text(json.dumps(sealed(bad_empty)))
    assert "results/runs/bad_empty.json: invalid evidence" in check(tmp_path / "ledger_checks")["errors"]

    bad_partial = json.loads(json.dumps(exported))
    bad_partial.pop("record_fingerprint", None)
    bad_partial["audit"]["checks"].pop("final_metrics")
    bad_partial_path = tmp_path / "ledger_checks/results/runs/bad_partial.json"
    bad_partial_path.write_text(json.dumps(sealed(bad_partial)))
    assert "results/runs/bad_partial.json: invalid evidence" in check(tmp_path / "ledger_checks")["errors"]

    # 3. proof['seq_len'] != config.seq_len is rejected
    proto = PROTOCOLS["local-micro-v1"]
    cfg = LMConfig()
    short_proof = audit_model_cost(cfg, seq_len=1, optimizer_step_tokens=128)
    short_proof.pop("elapsed_seconds", None)
    cost_item = {
        "schema": "tinyarch-lab-cost-proof-v1",
        "config": cfg.to_dict(),
        "config_fingerprint": cfg.fingerprint,
        "source_fingerprint": base_run["source_fingerprint"],
        "protocol": {
            **proto.__dict__,
            "eval_metrics": list(proto.eval_metrics),
            "betas": list(proto.betas),
        },
        "protocol_fingerprint": proto.fingerprint,
        "cost_proof": short_proof,
        "anchor_flops_per_token": short_proof["flops_per_token"],
    }
    cost_dir = tmp_path / "seq_check/evidence/costs"
    cost_dir.mkdir(parents=True)
    (cost_dir / "bad_seq.json").write_text(json.dumps(sealed(cost_item)))
    assert "evidence/costs/bad_seq.json: invalid evidence" in check(tmp_path / "seq_check")["errors"]


def _stage_arena_v2_root(tmp_path: Path, root: Path, arena_item: dict, *, method_mutator=None) -> Path:
    (tmp_path / "results/arena").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/methods").mkdir(parents=True, exist_ok=True)
    (tmp_path / "website/src/data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/arena/loop_circle.json").write_text(json.dumps(sealed(arena_item)))
    catalog = json.loads((root / "results/methods/index.json").read_text())
    catalog.pop("record_fingerprint", None)
    catalog["methods"] = [m for m in catalog["methods"] if m["id"] == "loop_circle"]
    if method_mutator is not None:
        method_mutator(catalog["methods"][0])
    (tmp_path / "results/methods/index.json").write_text(json.dumps(sealed(catalog)))
    bm = json.loads((root / "website/src/data/benchmark_data.json").read_text())
    bm["isoflop"]["results"] = [r for r in bm["isoflop"]["results"] if r.get("preset") == "loop_circle"]
    (tmp_path / "website/src/data/benchmark_data.json").write_text(json.dumps(bm))
    return tmp_path


@pytest.mark.parametrize(
    "rel,mutator",
    [
        ("evidence/audits/t0_dense_gqa.json", lambda d: d.update(benchmark_section="")),
        ("evidence/audits/t0_dense_gqa.json", lambda d: d.update(metrics={})),
        ("evidence/costs/t0_isoflop_anchor.json", lambda d: d.update(benchmark_section="")),
        ("evidence/costs/t0_isoflop_anchor.json", lambda d: d.update(metrics={})),
    ],
)
def test_export_run_rejects_empty_benchmark_section_or_metrics_forgery(tmp_path, rel, mutator):
    root = Path(__file__).resolve().parents[2]
    doc = json.loads((root / rel).read_text())
    doc.pop("record_fingerprint", None)
    mutator(doc)
    out = tmp_path / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sealed(doc)))
    rep = check(tmp_path, integrity_only=True)
    assert f"{rel}: invalid evidence" in rep["errors"]


@pytest.mark.parametrize(
    "mutator,method_mutator",
    [
        (lambda a: a.update(status="cost-audited"), None),
        (lambda a: None, lambda m: m.update(status="cost-audited")),
        (lambda a: a["verificationMetrics"].update(dev_bpb=1.111), None),
        (lambda a: a["verificationMetrics"].update(mqar_acc=0.99), None),
        (lambda a: a["verificationMetrics"].update(induction_acc=0.99), None),
        (lambda a: a["verificationMetrics"].update(fairness_badge="ADMITTED"), None),
        (lambda a: a.update(runIds=["forged_unrelated_run"]), None),
    ],
)
def test_export_run_rejects_arena_v2_forgery_vectors(tmp_path, mutator, method_mutator):
    root = Path(__file__).resolve().parents[2]
    arena = json.loads((root / "results/arena/loop_circle.json").read_text())
    arena.pop("record_fingerprint", None)
    mutator(arena)
    staged = _stage_arena_v2_root(tmp_path, root, arena, method_mutator=method_mutator)
    rep = check(staged, integrity_only=True)
    assert "results/arena/loop_circle.json: invalid evidence" in rep["errors"]


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        (lambda d: d.update(source_fingerprint="not-a-hex-digest"), "source_mismatch"),
        (lambda d: d["cost_proof"].update(matrix_flops=0), "cost_proof_mismatch"),
        (lambda d: d["cost_proof"].update(forward_flops=0), "cost_proof_mismatch"),
        (lambda d: d["cost_proof"].update(theory_flops=d["cost_proof"]["theory_flops"] + 100.0), "cost_proof_mismatch"),
        (lambda d: d["cost_proof"].update(params_active=d["cost_proof"]["params_total"] + 1), "cost_proof_mismatch"),
    ],
)
def test_export_run_integrity_only_rejects_bad_source_and_cost_invariants(tmp_path, mutator, expected_code):
    root = Path(__file__).resolve().parents[2]
    rel = "evidence/costs/t0_isoflop_anchor.json"
    doc = json.loads((root / rel).read_text())
    doc.pop("record_fingerprint", None)
    mutator(doc)
    out = tmp_path / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sealed(doc)))
    rep = check(tmp_path, integrity_only=True)
    assert f"{rel}: invalid evidence" in rep["errors"]
    assert rep["error_codes"][rel] == expected_code


def test_export_run_integrity_only_and_cli_contract():
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    rep = check(root, integrity_only=True)
    assert rep["passed"] is True, rep
    assert rep["mode"] == "integrity_only"
    assert "results/methods/index.json" in rep["checked"]

    proc = subprocess.run(
        [sys.executable, "-m", "tinyarch_lab", "export-run", "--root", str(root), "--check", "--integrity-only"],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["passed"] is True
    assert cli_rep["mode"] == "integrity_only"
