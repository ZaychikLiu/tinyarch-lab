"""Configuration trap linter, runtime environment check, and public repo doctor."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyarch_lab.models.config import LMConfig

DEFAULT_DETERMINISM_SUITE = ("dense_gqa", "gdn", "moe_aux_free", "loop_prc")

_DELTA_MIXERS = frozenset(
    {
        "deltanet",
        "gdn",
        "kda",
        "gdn2",
        "stable_gdn2",
        "deltaproduct",
        "precond_gdn",
        "precond_kda",
        "momentum_deltanet",
        "efla",
        "gated_oja",
        "ttt_linear",
    }
)


def diagnose_config(config: LMConfig) -> list[dict[str, Any]]:
    """Inspect an LMConfig for known silent traps and ordering/stability hazards."""
    from tinyarch_lab.protocol.compute import LINEAR_MIXERS

    findings: list[dict[str, Any]] = []

    def add(severity: str, rule_rank: int, code: str, message: str, fix: str) -> None:
        findings.append(
            {
                "severity": severity,
                "rule_rank": rule_rank,
                "code": code,
                "message": message,
                "fix": fix,
            }
        )

    try:
        if min(config.n_heads, config.n_kv_heads) <= 0:
            raise ValueError("Head counts must be positive")
        config.validate()
    except ValueError as exc:
        add(
            "error",
            0,
            "config_validation_error",
            f"Configuration failed validation: {exc}",
            "Adjust invalid dimensions or field combinations before building or training.",
        )
        return findings

    mixers = config.resolved_layer_mixers()
    pes = config.resolved_layer_pes()

    if (
        config.ffn in ("moe", "latent_moe")
        and config.moe_balance == "expert_choice"
        and not config.moe_expert_choice_causal
    ):
        add(
            "error",
            1,
            "expert_choice_noncausal",
            "Expert-Choice MoE routing without moe_expert_choice_causal=True leaks suffix token capacity.",
            "Set moe_expert_choice_causal=True for autoregressive causal language modeling.",
        )

    bad_pe_layers = [
        (idx, mixer, pe) for idx, (mixer, pe) in enumerate(zip(mixers, pes)) if mixer in LINEAR_MIXERS and pe != "nope"
    ]
    if bad_pe_layers and not config.use_qkvo_rope:
        sample_idx, sample_mixer, sample_pe = bad_pe_layers[0]
        add(
            "error",
            2,
            "linear_mixer_ignored_pe",
            f"Layer {sample_idx} uses linear mixer {sample_mixer!r} with pe={sample_pe!r} while use_qkvo_rope=False; positional encoding is silently ignored.",
            "Set pe='nope' (with hybrid_global_pe for global attention layers) or enable use_qkvo_rope=True.",
        )

    if "mla" in mixers and config.mla_absorb_decode and config.mla_qk_norm:
        add(
            "warning",
            3,
            "mla_absorb_qk_norm",
            "mla_qk_norm=True prevents absorbed-key decode in MLAMixer, silently disabling mla_absorb_decode=True.",
            "Set mla_qk_norm=False to preserve absorbed MLA decode, or mla_absorb_decode=False to reflect expanded KV.",
        )

    if ("kda" in mixers or "precond_kda" in mixers) and config.chunk_size > 16:
        add(
            "warning",
            4,
            "kda_chunk_size_gt_16",
            f"KDA mixer configured with chunk_size={config.chunk_size} > 16, narrowing FP32 decay headroom.",
            "Use chunk_size=16 (or <= 16) for safe FP32 range under strong channel decay.",
        )

    if (
        any(m in _DELTA_MIXERS for m in mixers)
        and config.use_short_conv
        and not config.conv_on_k
        and not config.conv_tie_kv
    ):
        add(
            "warning",
            5,
            "delta_short_conv_missing_k",
            "Delta/GDN mixer has use_short_conv=True with conv_on_k=False, degrading key-state recall and induction.",
            "Set conv_on_k=True (or conv_tie_kv=True) when using short convolutions on delta-rule mixers.",
        )

    if config.loop_mode != "none" and config.ffn in ("moe", "latent_moe") and config.moe_loop_router_mode == "shared":
        add(
            "warning",
            6,
            "looped_moe_shared_router",
            "Looped MoE uses moe_loop_router_mode='shared', reusing identical routing weights across all recurrence steps.",
            "Consider moe_loop_router_mode='per_step' or 'step_conditioned' for iteration-specialized expert routing.",
        )

    if "gqa" in mixers and (config.n_heads // config.n_kv_heads) < 8:
        ratio = config.n_heads // config.n_kv_heads
        add(
            "info",
            7,
            "gqa_small_group_ratio",
            f"GQA group ratio n_heads // n_kv_heads = {ratio} < 8; Tensor Core decode reuse may be kernel-limited at scale.",
            "Use n_heads // n_kv_heads >= 8 for GPU Tensor Core decode utilization (micro shells may ignore).",
        )

    if config.memory_aug != "none":
        add(
            "info",
            8,
            "memory_aug_no_weight_decay",
            f"memory_aug={config.memory_aug!r} includes sparse lookup tables that must receive zero weight decay.",
            "Ensure optimizer construction routes role 'memory_no_wd' with weight_decay=0.0 (enforced by build_optimizer).",
        )

    findings.extend(diagnose_monitor_plan(config))
    return sorted(findings, key=lambda item: (item["rule_rank"], item["code"]))


def diagnose_monitor_plan(
    config: LMConfig, plan: dict | None = None, capabilities: dict | None = None
) -> list[dict[str, Any]]:
    """Report observability and synchronization constraints for the planned probes."""
    from tinyarch_lab.protocol.compute import LINEAR_MIXERS

    plan = plan or {}
    caps = capabilities or {}
    backend = plan.get("backend", config.backend)
    mixers = set(config.resolved_layer_mixers())
    findings = []

    def add(rank, code, message, fix, severity="warning"):
        findings.append({"severity": severity, "rule_rank": rank, "code": code, "message": message, "fix": fix})

    optimized = {"sdpa", "cuda_flash_attn", "flash_attention", "tpu_xla", "mps", "optimized", "fused"}
    if mixers - LINEAR_MIXERS and (
        backend in optimized
        or config.backend in optimized
        or caps.get("fused_attention")
        or caps.get("attention_scores_available") is False
    ):
        add(
            9,
            "scores_unavailable_on_backend",
            "Fused attention can clear raw scores. Hooks still measure query and key RMS.",
            "Use a reference attention step to measure max_attn_logit.",
            "info",
        )
    if not mixers.intersection(_DELTA_MIXERS):
        add(
            10,
            "beta_probe_inapplicable",
            "The configured mixers have no delta-rule beta update.",
            "Enable the beta probe for a delta-rule mixer.",
            "info",
        )
    sharded = caps.get("sharded", plan.get("sharded", backend in {"fsdp2", "tpu_xla"}))
    if plan.get("compute_svd") and sharded:
        add(
            11,
            "global_svd_requires_full_weights",
            "A local weight shard has a different singular spectrum.",
            "Gather full weights for a separate SVD or disable compute_svd.",
        )
    placements = caps.get("placements", caps.get("dtensor_placements", ()))
    multi_shard = (
        isinstance(placements, (tuple, list))
        and len(placements) > 1
        and any("shard" in str(p).lower() for p in placements)
    )
    if (
        multi_shard
        or caps.get("partial")
        or "partial" in str(placements).lower()
        or caps.get("multi_mesh")
        or caps.get("mesh_ndim", 1) > 1
        or caps.get("unsupported_dtensor_placement")
    ):
        add(
            12,
            "unsupported_dtensor_placement",
            "Rank-local probes cannot reconstruct this placement.",
            "Resolve partial reductions and use a supported single-mesh placement.",
        )
    log_every = plan.get("log_every", 1)
    if backend == "tpu_xla" and log_every > 1:
        if plan.get("telemetry_every", 0) % log_every:
            add(
                13,
                "telemetry_requires_host_sync_off_boundary",
                "Telemetry reads host values between scheduled log steps.",
                "Set telemetry_every to a multiple of log_every.",
            )
        add(
            14,
            "sparse_log_incompatible_with_run_audit",
            "Run audit requires a contiguous event for each budget step.",
            "Set log_every to 1 for runs that require audit verification.",
        )
    fp32_guard = caps.get("fp32_state_guard") or caps.get("fp32_param_guard")
    # Matches LinearAttentionMixer decay parameter allocation, including the KDA variant.
    no_log_decay = {
        "abc",
        "based",
        "rebased",
        "rwkv6",
        "raven",
        "retnet",
        "lightning",
        "deltanet",
        "ttt_linear",
        "efla",
        "simple_gla",
        "lightnet",
        "hgrn",
        "precond_gdn",
        "momentum_deltanet",
        "gka",
        "gated_oja",
    }
    if mixers.intersection(LINEAR_MIXERS - no_log_decay) and config.precision_sim != "fp32" and not fp32_guard:
        add(
            15,
            "kda_alog_precision_risk",
            "Low precision can round the learned log decay and recurrent state.",
            "Keep decay parameters and recurrent state in FP32.",
        )
    return findings


def _collect_doctor_environment() -> dict[str, Any]:
    import torch

    from tinyarch_lab.backends.kernels import detect_kernel_capabilities

    omp_threads = os.environ.get("OMP_NUM_THREADS")
    cuda_available = bool(torch.cuda.is_available())
    cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cublas_workspace_ok = (cublas_cfg in {":4096:8", ":16:8"}) if cuda_available else True
    return {
        "python_version": platform.python_version(),
        "python_supported": (3, 10) <= sys.version_info[:2] < (3, 14),
        "torch_version": torch.__version__,
        "omp_num_threads": omp_threads,
        "omp_single_thread": omp_threads == "1",
        "cuda_available": cuda_available,
        "cublas_workspace_config": cublas_cfg,
        "cublas_workspace_ok": cublas_workspace_ok,
        "backends": detect_kernel_capabilities(),
    }


def _run_public_summary(root: Path | None = None) -> dict[str, Any]:
    from tinyarch_lab.checks.public import SANITIZER_ALLOWLIST, check_public_repo

    def _is_source_repo_root(candidate: Path) -> bool:
        resolved = candidate.resolve()
        if any(part in {"site-packages", "dist-packages"} for part in resolved.parts):
            return False
        return (resolved / "tinyarch_lab").is_dir() and (
            (resolved / "pyproject.toml").is_file() or (resolved / ".git").exists()
        )

    if root is not None:
        public_report = check_public_repo(Path(root))
    else:
        package_parent = Path(__file__).resolve().parents[2]
        cwd = Path.cwd().resolve()
        if _is_source_repo_root(package_parent):
            public_report = check_public_repo(package_parent)
        elif _is_source_repo_root(cwd):
            public_report = check_public_repo(cwd)
        else:
            pkg_dir = Path(__file__).resolve().parents[1]
            raw_report = check_public_repo(pkg_dir)
            filtered = [
                item
                for item in raw_report["findings"]
                if not (
                    f"tinyarch_lab/{item['file']}" in SANITIZER_ALLOWLIST
                    and item.get("rule") not in {"access_token", "private_key"}
                )
            ]
            public_report = {
                "schema": raw_report["schema"],
                "passed": not filtered,
                "scanned_files": raw_report["scanned_files"],
                "findings": filtered,
            }
    return {
        "passed": public_report["passed"],
        "scanned_files": public_report["scanned_files"],
        "findings_count": len(public_report["findings"]),
        "findings": public_report["findings"][:50],
    }


def run_doctor(
    *,
    preset: str | None = None,
    config_path: Path | None = None,
    check_all: bool = False,
    root: Path | None = None,
    include_external_plugins: bool = False,
) -> dict[str, Any]:
    """Run environment checks, config trap linting, and public-hygiene verification."""
    from tinyarch_lab.models.registry import get_preset, list_presets

    selected = sum(bool(x) for x in (preset is not None, config_path is not None, check_all))
    if selected > 1:
        raise ValueError("Specify at most one of preset, config_path, or check_all")

    environment = _collect_doctor_environment()

    diagnostics: list[dict[str, Any]] = []
    findings_by_preset: dict[str, list[dict[str, Any]]] = {}
    presets_checked = 0

    if check_all:
        had_env = "TINYARCH_LAB_METHOD_PATHS" in os.environ
        prev_env = os.environ.get("TINYARCH_LAB_METHOD_PATHS")
        if not include_external_plugins and prev_env:
            os.environ["TINYARCH_LAB_METHOD_PATHS"] = ""
        try:
            names = list_presets()
            presets_checked = len(names)
            for name in names:
                items = diagnose_config(get_preset(name))
                if items:
                    findings_by_preset[name] = items
                    for entry in items:
                        diagnostics.append({"preset": name, **entry})
        finally:
            if not include_external_plugins and prev_env:
                if had_env:
                    os.environ["TINYARCH_LAB_METHOD_PATHS"] = prev_env
                else:
                    os.environ.pop("TINYARCH_LAB_METHOD_PATHS", None)
    elif config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        diagnostics = diagnose_config(LMConfig.from_dict(raw))
    elif preset is not None:
        diagnostics = diagnose_config(get_preset(preset))

    public_summary = _run_public_summary(root)

    severity_counts = {"error": 0, "warning": 0, "info": 0}
    for item in diagnostics:
        sev = item.get("severity", "info")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    passed = bool(public_summary["passed"] and severity_counts["error"] == 0)
    result = {
        "schema": "tinyarch-lab-doctor-v1",
        "passed": passed,
        "environment": environment,
        "severity_counts": severity_counts,
        "diagnostics": diagnostics,
        "public_check": public_summary,
    }
    if preset is not None:
        result["preset"] = preset
    if check_all:
        result["presets_checked"] = presets_checked
        result["findings_by_preset"] = findings_by_preset
    return result


def check_determinism(
    preset: str = "dense_gqa",
    *,
    seed: int = 2026,
    seq_len: int = 16,
    require_safetensors: bool = False,
) -> dict[str, Any]:
    """Verify seeded forward/backward determinism and checkpoint round-trip parity."""
    import hashlib
    import tempfile

    import torch

    from tinyarch_lab.models.lm import ModularLM
    from tinyarch_lab.models.registry import build_model, get_preset

    try:
        import numpy as np
    except ImportError:
        np = None

    has_safetensors = importlib.util.find_spec("safetensors") is not None
    if has_safetensors:
        safetensors_mode = "safetensors"
        use_safe_serialization = True
    elif require_safetensors:
        safetensors_mode = "missing_required"
        use_safe_serialization = True
    else:
        safetensors_mode = "torch_fallback"
        use_safe_serialization = False

    cuda_available = bool(torch.cuda.is_available())
    cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cublas_workspace_ok: bool | None = (cublas_cfg in {":4096:8", ":16:8"}) if cuda_available else None

    base_cfg = get_preset(preset)
    min_loop_layers = (
        int(base_cfg.loop_prelude_layers) + int(base_cfg.loop_coda_layers) + 1 if base_cfg.loop_mode == "prc" else 2
    )
    resolved_layers = max(
        2,
        len(base_cfg.layer_mixers) if base_cfg.layer_mixers else 2,
        min_loop_layers,
        int(getattr(base_cfg, "attnres_blocks", 1)),
    )
    resolved_kv_heads = 4 if base_cfg.n_kv_heads == base_cfg.n_heads else 2

    def _run_once() -> tuple[ModularLM, dict[str, str], torch.Tensor]:
        random.seed(int(seed))
        if np is not None:
            np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if cuda_available:
            torch.cuda.manual_seed_all(int(seed))
        cfg = get_preset(
            preset,
            vocab_size=259,
            seq_len=max(4, int(seq_len)),
            d_model=64,
            n_layers=resolved_layers,
            n_heads=4,
            n_kv_heads=resolved_kv_heads,
            head_dim=16,
            d_ff=128,
        )
        model = build_model(cfg).train()
        ids = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
        out = model(ids, targets=ids.roll(-1, dims=1))
        out["loss"].backward()

        def _digest(items: list[tuple[str, torch.Tensor | None]]) -> str:
            h = hashlib.sha256()
            for name, val in items:
                h.update(name.encode("utf-8"))
                if val is None:
                    h.update(b"none")
                    continue
                t = val.detach().cpu().contiguous()
                h.update(str(t.dtype).encode("utf-8"))
                h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        digests = {
            "weights_sha256": _digest(list(model.named_parameters())),
            "logits_sha256": _digest([("logits", out["logits"])]),
            "loss_sha256": _digest([("loss", out["loss"])]),
            "gradients_sha256": _digest([(k, p.grad) for k, p in model.named_parameters()]),
        }
        return model, digests, ids

    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_py_state = random.getstate()
    prev_np_state = np.random.get_state() if np is not None else None
    error_msg: str | None = None
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            model_a, digests_a, ids_a = _run_once()
        with torch.random.fork_rng(devices=[]):
            model_b, digests_b, _ = _run_once()

        weights_match = digests_a["weights_sha256"] == digests_b["weights_sha256"]
        logits_match = digests_a["logits_sha256"] == digests_b["logits_sha256"]
        loss_match = digests_a["loss_sha256"] == digests_b["loss_sha256"]
        gradients_match = digests_a["gradients_sha256"] == digests_b["gradients_sha256"]

        model_a.eval()
        if require_safetensors and not has_safetensors:
            roundtrip_logits_exact = False
            generate_exact = False
            error_msg = "safetensors is required when require_safetensors=True"
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                saved_dir = model_a.save_pretrained(Path(tmpdir) / "ckpt", safe_serialization=use_safe_serialization)
                reloaded = ModularLM.from_pretrained(saved_dir, verify_checksum=True)
                with torch.no_grad():
                    logits_ref = model_a(ids_a)["logits"]
                    logits_rel = reloaded(ids_a)["logits"]
                roundtrip_logits_exact = bool(torch.equal(logits_ref, logits_rel))
                gen_ref = model_a.generate(
                    ids_a[:1, :4], max_new_tokens=6, temperature=0.8, top_k=16, top_p=0.9, seed=seed
                )
                gen_rel = reloaded.generate(
                    ids_a[:1, :4], max_new_tokens=6, temperature=0.8, top_k=16, top_p=0.9, seed=seed
                )
                generate_exact = bool(torch.equal(gen_ref, gen_rel))
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        random.setstate(prev_py_state)
        if np is not None and prev_np_state is not None:
            np.random.set_state(prev_np_state)

    passed = all([weights_match, logits_match, loss_match, gradients_match, roundtrip_logits_exact, generate_exact])
    report: dict[str, Any] = {
        "schema": "tinyarch-lab-determinism-v1",
        "passed": passed,
        "preset": preset,
        "seed": int(seed),
        "weights_match": weights_match,
        "logits_match": logits_match,
        "loss_match": loss_match,
        "gradients_match": gradients_match,
        "roundtrip_logits_exact": roundtrip_logits_exact,
        "generate_exact": generate_exact,
        "safetensors_available": has_safetensors,
        "safetensors_mode": safetensors_mode,
        "require_safetensors": bool(require_safetensors),
        "cuda_available": cuda_available,
        "cublas_workspace_config": cublas_cfg,
        "cublas_workspace_ok": cublas_workspace_ok,
        "digests": digests_a,
    }
    if error_msg is not None:
        report["error"] = error_msg
    return report


def check_determinism_suite(
    presets: Sequence[str] = DEFAULT_DETERMINISM_SUITE,
    *,
    seed: int = 2026,
    seq_len: int = 16,
    require_safetensors: bool = False,
) -> dict[str, Any]:
    """Verify determinism across representative dense, linear, MoE, and looped presets."""
    preset_list = tuple(presets)
    if not preset_list:
        raise ValueError("presets must be non-empty")
    results = [
        check_determinism(
            preset=preset,
            seed=seed,
            seq_len=seq_len,
            require_safetensors=require_safetensors,
        )
        for preset in preset_list
    ]
    passed = all(bool(item["passed"]) for item in results)
    return {
        "schema": "tinyarch-lab-determinism-suite-v1",
        "passed": passed,
        "seed": int(seed),
        "presets": list(preset_list),
        "safetensors_available": results[0]["safetensors_available"],
        "safetensors_mode": results[0]["safetensors_mode"],
        "require_safetensors": bool(require_safetensors),
        "cuda_available": results[0]["cuda_available"],
        "cublas_workspace_config": results[0]["cublas_workspace_config"],
        "cublas_workspace_ok": results[0]["cublas_workspace_ok"],
        "results": results,
    }
