"""Helper implementations for TinyArch Lab CLI commands."""

from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path


def _scaffold_new_method(slug: str, family: str, hook: str, out_dir: Path, with_test: bool) -> dict:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", slug):
        raise ValueError(f"Invalid plugin slug {slug!r}; must match [a-z][a-z0-9_]{{0,63}}")
    out_dir = Path(out_dir)
    plugin_dir = out_dir / slug
    if plugin_dir.exists():
        raise ValueError(f"Plugin directory already exists: {plugin_dir.name}")
    title = " ".join(part.capitalize() for part in slug.split("_"))
    manifest = {
        "name": slug,
        "family": family,
        "title": title,
        "options": {},
        "layer_multiple": 1,
    }
    if hook == "mixer":
        init_src = (
            f'"""{title} causal mixer plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n"
            "from tinyarch_lab.models.mixers.attention import StandardAttentionMixer\n\n\n"
            "class MethodMixer(StandardAttentionMixer):\n"
            '    """Causal mixer scaffold; customize attention or recurrence here."""\n\n'
            "    def __init__(self, config, layer_idx: int):\n"
            '        super().__init__(config, layer_idx, "gqa", config.pe)\n'
            "        self.method_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, *, shared_kv=None, v0=None, v_aug=None, token_ids=None, exec_mode=None):\n"
            "        out, loss, extras = super().forward(\n"
            "            x, shared_kv=shared_kv, v0=v0, v_aug=v_aug, token_ids=token_ids, exec_mode=exec_mode\n"
            "        )\n"
            "        return out * self.method_scale.to(out.dtype), loss, extras\n\n\n"
            "def mixer(config, layer_idx: int):\n"
            "    return MethodMixer(config, layer_idx)\n"
        )
    elif hook == "ffn":
        init_src = (
            f'"""{title} FFN plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n"
            "from tinyarch_lab.models.macro.moe import DenseFFN\n\n\n"
            "class MethodFFN(DenseFFN):\n"
            '    """Feed-forward scaffold; customize channel mixing here."""\n\n'
            "    def __init__(self, config):\n"
            "        super().__init__(config)\n"
            "        self.method_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, token_ids=None, *, step=0, active_mask=None):\n"
            "        out, aux = super().forward(x, token_ids=token_ids, step=step, active_mask=active_mask)\n"
            "        return out * self.method_scale.to(out.dtype), aux\n\n\n"
            "def ffn(config, layer_idx: int):\n"
            "    return MethodFFN(config)\n"
        )
    elif hook == "block":
        init_src = (
            f'"""{title} block wrapper plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n\n"
            "class MethodBlock(nn.Module):\n"
            '    """Block wrapper scaffold delegating to the underlying ModularBlock."""\n\n'
            "    def __init__(self, inner: nn.Module, config, layer_idx: int):\n"
            "        super().__init__()\n"
            "        self.inner = inner\n"
            "        self.mixer = inner.mixer\n"
            "        self.ffn = inner.ffn\n"
            "        self.norm1 = inner.norm1\n"
            "        self.norm2 = inner.norm2\n"
            '        self.attnres = getattr(inner, "attnres", False)\n'
            '        self.mixer_type = getattr(inner, "mixer_type", config.mixer)\n'
            "        self.block_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def forward(self, x, **kwargs):\n"
            "        out, aux, extras = self.inner(x, **kwargs)\n"
            "        return out * self.block_scale.to(out.dtype), aux, extras\n\n\n"
            "def block(inner, config, layer_idx: int):\n"
            "    return MethodBlock(inner, config, layer_idx)\n"
        )
    elif hook == "model":
        init_src = (
            f'"""{title} custom ModularLM subclass plugin."""\n'
            "from __future__ import annotations\n\n"
            "import torch\n"
            "from torch import nn\n\n"
            "from tinyarch_lab.models.lm import ModularLM\n\n\n"
            "class MethodModel(ModularLM):\n"
            '    """Custom ModularLM scaffold; customize _stack or forward here."""\n\n'
            "    def __init__(self, config):\n"
            "        super().__init__(config)\n"
            "        self.method_scale = nn.Parameter(torch.ones(config.d_model))\n\n"
            "    def _stack(self, *args, **kwargs):\n"
            "        res = super()._stack(*args, **kwargs)\n"
            '        res["hidden"] = res["hidden"] * self.method_scale.to(res["hidden"].dtype)\n'
            "        return res\n\n\n"
            "model = MethodModel\n"
        )
    elif hook == "config_overrides":
        init_src = (
            f'"""{title} config-override preset plugin."""\n'
            "from __future__ import annotations\n\n\n"
            "def config_overrides(config):\n"
            '    """Return LMConfig field overrides for this plugin."""\n'
            '    return {"qk_norm": True}\n'
        )
    else:
        raise ValueError(f"Unsupported plugin hook {hook!r}")

    plugin_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = plugin_dir / "method.json"
    init_path = plugin_dir / "__init__.py"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    init_path.write_text(init_src, encoding="utf-8")
    created = [manifest_path.name, init_path.name]

    if with_test:
        is_repo_methods = out_dir.resolve() == (Path(__file__).resolve().parents[1] / "methods").resolve()
        test_path = (
            Path(__file__).resolve().parents[2] / "tests" / "plugins" / f"test_plugin_{slug}.py"
            if is_repo_methods
            else out_dir / f"test_{slug}.py"
        )
        if is_repo_methods:
            test_src = (
                f'"""Contract smoke test for plugin {slug}."""\n'
                "from tinyarch_lab.models.plugins import validate_plugin_contract\n"
                "from tinyarch_lab.models.registry import get_preset\n"
                "from tinyarch_lab.protocol.compute import audit_model_cost\n\n\n"
                f"def test_{slug}_contract():\n"
                f"    verdict = validate_plugin_contract({slug!r})\n"
                "    assert all(verdict[k] for k in ('shell', 'gradients', 'fake_tensor', 'causal'))\n"
                f"    cfg = get_preset({slug!r}, vocab_size=32, seq_len=8, d_model=32, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64, n_layers=4)\n"
                "    assert audit_model_cost(cfg)['unknown_ops'] == {}\n"
            )
        else:
            test_src = (
                f'"""Contract smoke test for plugin {slug}."""\n'
                "from pathlib import Path\n\n"
                "from tinyarch_lab.models.plugins import validate_plugin_contract\n"
                "from tinyarch_lab.models.registry import get_preset\n"
                "from tinyarch_lab.protocol.compute import audit_model_cost\n\n\n"
                f"def test_{slug}_contract(monkeypatch):\n"
                "    monkeypatch.setenv('TINYARCH_LAB_METHOD_PATHS', str(Path(__file__).resolve().parent))\n"
                f"    verdict = validate_plugin_contract({slug!r})\n"
                "    assert all(verdict[k] for k in ('shell', 'gradients', 'fake_tensor', 'causal'))\n"
                f"    cfg = get_preset({slug!r}, vocab_size=32, seq_len=8, d_model=32, n_heads=2, n_kv_heads=2, head_dim=16, d_ff=64, n_layers=4)\n"
                "    assert audit_model_cost(cfg)['unknown_ops'] == {}\n"
            )
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(test_src, encoding="utf-8")
        created.append(test_path.name)

    return {
        "schema": "tinyarch-lab-plugin-scaffold-v1",
        "name": slug,
        "family": family,
        "hook": hook,
        "plugin_dir_name": plugin_dir.name,
        "created_files": created,
    }


def _diff_presets(names: list[str], seq_len: int | None) -> dict:
    from tinyarch_lab.models.registry import get_preset
    from tinyarch_lab.protocol.compute import audit_model_cost

    overrides = {"seq_len": seq_len} if seq_len is not None else {}
    configs = {name: get_preset(name, **overrides) for name in names}
    audits = {name: audit_model_cost(cfg) for name, cfg in configs.items()}

    config_dicts = {name: cfg.to_dict() for name, cfg in configs.items()}
    all_keys = sorted(set().union(*(d.keys() for d in config_dicts.values())) - {"name", "description"})
    config_diffs = {}
    for key in all_keys:
        vals = [config_dicts[n].get(key) for n in names]
        if any(v != vals[0] for v in vals[1:]):
            config_diffs[key] = {n: config_dicts[n].get(key) for n in names}

    axes_summary = {
        name: {
            "family": cfg.family,
            "mixer": cfg.mixer,
            "pe": cfg.pe,
            "norm": cfg.norm,
            "residual": cfg.residual,
            "ffn": cfg.ffn,
            "loop_mode": cfg.loop_mode,
            "loop_repeats": cfg.loop_repeats,
            "memory_aug": cfg.memory_aug,
        }
        for name, cfg in configs.items()
    }

    metric_keys = (
        "flops_per_token",
        "algorithmic_flops_per_token",
        "kv_or_state_bytes_per_token",
        "fixed_state_bytes",
        "params_total",
        "params_active",
        "params_dense_equiv",
    )
    metrics = {name: {key: audits[name][key] for key in metric_keys} for name in names}
    anchor = names[0]
    anchor_metrics = metrics[anchor]
    delta_pct_vs_anchor = {}
    for name in names[1:]:
        deltas = {}
        for key in metric_keys:
            base = anchor_metrics[key]
            cand = metrics[name][key]
            if base:
                deltas[key] = (cand - base) / base * 100.0
            else:
                deltas[key] = 0.0 if cand == 0 else None
        delta_pct_vs_anchor[name] = deltas

    return {
        "schema": "tinyarch-lab-diff-v1",
        "anchor": anchor,
        "presets": names,
        "seq_len": configs[anchor].seq_len,
        "axes_summary": axes_summary,
        "config_diffs": config_diffs,
        "metrics": metrics,
        "delta_pct_vs_anchor": delta_pct_vs_anchor,
    }


def _merge_checkpoints(checkpoints: list[Path], weights: list[float] | None, out_path: Path) -> dict:
    import torch

    from tinyarch_lab.optim.optimizers import WSMCheckpointMerger
    from tinyarch_lab.runtime.checkpoint import _save_tensor, verify_checkpoint
    from tinyarch_lab.runtime.tracking import atomic_json

    if weights is not None:
        if len(weights) != len(checkpoints):
            raise ValueError("Number of weights must match number of checkpoints")
        if any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("All merge weights must be finite and positive")
    else:
        weights = [1.0] * len(checkpoints)

    merger = WSMCheckpointMerger()
    model_hash = None
    for ckpt, weight in zip(checkpoints, weights):
        ckpt = Path(ckpt)
        if ckpt.is_dir():
            if not (ckpt / "complete.json").exists() and (ckpt / ".metadata").is_file():
                raise ValueError(
                    f"Cannot merge sharded FSDP2 DCP directory {ckpt.name!r} directly; "
                    "consolidate to a full model.pt state_dict first"
                )
            manifest = verify_checkpoint(ckpt)
            trainer_state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
            ckpt_hash = trainer_state.get("model_hash")
            if model_hash is None:
                model_hash = ckpt_hash
            elif ckpt_hash is not None and ckpt_hash != model_hash:
                raise ValueError("Cannot merge checkpoints with mismatched model_hash")
            fmt = manifest.get("format")
            if fmt == "fsdp2_dcp":
                raise ValueError(
                    f"Cannot merge sharded FSDP2 DCP checkpoint {ckpt.name!r} directly; "
                    "consolidate to a full model.pt state_dict first"
                )
            elif fmt == "fsdp2_rank0":
                from tinyarch_lab.runtime.checkpoint import _resolve_shared_dir

                shared_dir = _resolve_shared_dir(ckpt, manifest["shared_dir"])
                model_path = shared_dir / "model.pt"
            else:
                model_path = ckpt / "model.pt"
        elif ckpt.is_file():
            model_path = ckpt
        else:
            raise FileNotFoundError(ckpt)
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
            raise ValueError(f"Corrupt or unreadable checkpoint {ckpt.name!r}: {exc}") from exc
        merger.update(state, weight=weight)

    merged = merger.merge()
    out_path = Path(out_path)
    if out_path.suffix in (".pt", ".pth", ".bin"):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_tensor(out_path, merged)
        artifact_name = out_path.name
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        _save_tensor(out_path / "model.pt", merged)
        atomic_json(
            out_path / "merge_manifest.json",
            {
                "schema": "tinyarch-lab-wsm-merge-v1",
                "num_checkpoints": merger.num_checkpoints,
                "total_weight": merger.total_weight,
                "weights": weights,
                "model_hash": model_hash,
            },
        )
        artifact_name = f"{out_path.name}/model.pt"

    return {
        "schema": "tinyarch-lab-wsm-merge-v1",
        "num_checkpoints": merger.num_checkpoints,
        "total_weight": merger.total_weight,
        "num_tensors": len(merged),
        "model_hash": model_hash,
        "artifact": artifact_name,
    }


def _average_ranks(values: list[float], *, reverse: bool = False) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i], reverse=reverse)
    ranks = [0.0] * n
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and values[indexed[end]] == values[indexed[pos]]:
            end += 1
        avg_rank = 0.5 * ((pos + 1) + end)
        for k in range(pos, end):
            ranks[indexed[k]] = avg_rank
        pos = end
    return ranks


def _transfer_diag(input_path: Path, *, min_spearman: float = 0.7, higher_is_better: bool = False) -> dict:
    if not math.isfinite(min_spearman) or not -1.0 <= min_spearman <= 1.0:
        raise ValueError("min-spearman must lie in [-1, 1]")
    from tinyarch_lab.diagnostics.history import _unique_dict

    raw = json.loads(Path(input_path).read_text(encoding="utf-8"), object_pairs_hook=_unique_dict)

    def _pick(mapping: dict, keys: tuple[str, ...]):
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return mapping[key]
        return None

    records: list[tuple[str, float, float]] = []
    if isinstance(raw, dict) and any(k in raw for k in ("records", "entries", "runs", "models")):
        raw_list = _pick(raw, ("records", "entries", "runs", "models"))
        if not isinstance(raw_list, list):
            raise ValueError("Transfer diagnostic collection field must be a list")
        raw = raw_list

    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError("Each transfer diagnostic entry must be a JSON object")
            name = _pick(item, ("method", "name", "preset", "id", "model")) or f"item_{idx}"
            src = _pick(item, ("source", "source_score", "t1", "t1_bridge", "small", "val_bpb_small", "x"))
            tgt = _pick(item, ("target", "target_score", "t2", "large", "val_bpb_large", "y"))
            if src is None or tgt is None:
                raise ValueError(f"Entry {name!r} requires both source and target scores")
            src_f, tgt_f = float(src), float(tgt)
            if not (math.isfinite(src_f) and math.isfinite(tgt_f)):
                raise ValueError(f"Entry {name!r} contains non-finite scores")
            records.append((str(name), src_f, tgt_f))
    elif isinstance(raw, dict):
        src_obj = _pick(raw, ("source", "source_scores", "t1", "t1_bridge", "small"))
        tgt_obj = _pick(raw, ("target", "target_scores", "t2", "large"))
        if isinstance(src_obj, dict) and isinstance(tgt_obj, dict):
            common = [k for k in src_obj if k in tgt_obj]
            if len(common) != len(src_obj) or len(common) != len(tgt_obj):
                raise ValueError("Source and target score maps must share identical keys")
            for k in common:
                src_f, tgt_f = float(src_obj[k]), float(tgt_obj[k])
                if not (math.isfinite(src_f) and math.isfinite(tgt_f)):
                    raise ValueError(f"Entry {k!r} contains non-finite scores")
                records.append((str(k), src_f, tgt_f))
        elif isinstance(src_obj, list) and isinstance(tgt_obj, list):
            if len(src_obj) != len(tgt_obj):
                raise ValueError("Source and target score lists must have equal length")
            names = raw.get("methods") or raw.get("names") or [f"item_{i}" for i in range(len(src_obj))]
            if len(names) != len(src_obj):
                raise ValueError("methods list length must match score lists")
            for name, src_v, tgt_v in zip(names, src_obj, tgt_obj):
                src_f, tgt_f = float(src_v), float(tgt_v)
                if not (math.isfinite(src_f) and math.isfinite(tgt_f)):
                    raise ValueError(f"Entry {name!r} contains non-finite scores")
                records.append((str(name), src_f, tgt_f))
        else:
            raise ValueError("Unsupported transfer diagnostic JSON structure")
    else:
        raise ValueError("Transfer diagnostic input must be a JSON list or object")

    if len({name for name, _, _ in records}) != len(records):
        raise ValueError("Transfer diagnostic methods must be unique")
    n = len(records)
    if n < 5:
        return {
            "schema": "tinyarch-lab-transfer-diag-v1",
            "n": n,
            "min_n": 5,
            "min_spearman": float(min_spearman),
            "higher_is_better": bool(higher_is_better),
            "spearman_rho": None,
            "inversions": None,
            "total_pairs": n * (n - 1) // 2,
            "inversion_rate": None,
            "rank_inversion_detected": None,
            "passed": False,
            "fail_closed": True,
            "reason": f"insufficient_sample_size: n={n} < 5",
            "items": [{"method": m, "source": s, "target": t} for m, s, t in records],
        }

    src_vals = [r[1] for r in records]
    tgt_vals = [r[2] for r in records]
    src_ranks = _average_ranks(src_vals, reverse=higher_is_better)
    tgt_ranks = _average_ranks(tgt_vals, reverse=higher_is_better)
    mean_s = sum(src_ranks) / n
    mean_t = sum(tgt_ranks) / n
    ds = [r - mean_s for r in src_ranks]
    dt = [r - mean_t for r in tgt_ranks]
    denom = math.sqrt(sum(x * x for x in ds) * sum(y * y for y in dt))
    if denom <= 0.0:
        spearman_rho = 0.0
        zero_variance = True
    else:
        spearman_rho = max(-1.0, min(1.0, sum(x * y for x, y in zip(ds, dt)) / denom))
        zero_variance = False

    inversions = 0
    total_pairs = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            if (src_ranks[i] - src_ranks[j]) * (tgt_ranks[i] - tgt_ranks[j]) < 0:
                inversions += 1

    inversion_detected = zero_variance or (spearman_rho < min_spearman)
    passed = not inversion_detected
    reason = "zero_rank_variance" if zero_variance else ("ok" if passed else "rank_inversion")
    return {
        "schema": "tinyarch-lab-transfer-diag-v1",
        "n": n,
        "min_n": 5,
        "min_spearman": float(min_spearman),
        "higher_is_better": bool(higher_is_better),
        "spearman_rho": float(spearman_rho),
        "inversions": inversions,
        "total_pairs": total_pairs,
        "inversion_rate": inversions / total_pairs,
        "rank_inversion_detected": inversion_detected,
        "passed": passed,
        "fail_closed": not passed,
        "reason": reason,
        "items": [
            {
                "method": m,
                "source": s,
                "target": t,
                "source_rank": sr,
                "target_rank": tr,
            }
            for (m, s, t), sr, tr in zip(records, src_ranks, tgt_ranks)
        ],
    }
