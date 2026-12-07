"""Human-first stdlib-only terminal rendering for TinyArch Lab CLI commands."""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _rule_char() -> str:
    encoding = getattr(sys.stdout, "encoding", None) or ""
    if "utf" in encoding.lower():
        return "\u2500"
    try:
        "\u2500".encode(encoding or "ascii")
        return "\u2500"
    except (LookupError, UnicodeEncodeError):
        return "-"


def _rule(width: int = 68) -> str:
    return _rule_char() * max(1, width)


class _Palette:
    """Minimal ANSI color helper respecting FORCE_COLOR, NO_COLOR, and TTY detection."""

    def __init__(self, enabled: bool | None = None) -> None:
        if enabled is None:
            if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
                enabled = False
            elif os.environ.get("FORCE_COLOR") not in (None, "", "0"):
                enabled = True
            else:
                enabled = sys.stdout.isatty()
        self.enabled = bool(enabled)

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("90", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def amber(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def badge(self, kind: str) -> str:
        tag = f"[{kind}]"
        if kind == "PASS":
            return self.green(tag)
        if kind == "WARN":
            return self.amber(tag)
        if kind == "FAIL":
            return self.red(tag)
        return self.cyan(tag)


def fmt_count(value: float | int | None, suffix: str = "") -> str:
    """Format large counts/FLOPs into compact human-readable units."""
    if value is None:
        return "n/a"
    v = float(value)
    if not math.isfinite(v):
        return str(value)
    av = abs(v)
    if av >= 1e12:
        return f"{v / 1e12:.2f}T{suffix}"
    if av >= 1e9:
        return f"{v / 1e9:.2f}B{suffix}"
    if av >= 1e6:
        return f"{v / 1e6:.2f}M{suffix}"
    if av >= 1e3:
        return f"{v / 1e3:.2f}K{suffix}"
    if isinstance(value, int) or v.is_integer():
        return f"{int(round(v))}{suffix}"
    return f"{v:.2f}{suffix}"


def fmt_bytes(value: float | int | None, suffix: str = "") -> str:
    """Format byte counts into B / KiB / MiB / GiB."""
    if value is None:
        return "n/a"
    v = float(value)
    if not math.isfinite(v):
        return str(value)
    av = abs(v)
    if av < 1024.0:
        return f"{int(round(v))} B{suffix}"
    if av < 1024.0**2:
        return f"{v / 1024.0:.1f} KiB{suffix}"
    if av < 1024.0**3:
        return f"{v / (1024.0**2):.1f} MiB{suffix}"
    return f"{v / (1024.0**3):.1f} GiB{suffix}"


def fmt_pct(fraction: float | None) -> str:
    """Format a 0..1 ratio as a percentage with one decimal place."""
    if fraction is None:
        return "n/a"
    v = float(fraction)
    if not math.isfinite(v):
        return str(fraction)
    return f"{v * 100.0:.1f}%"


def fmt_delta_pct(pct: float | None) -> str:
    """Format a pre-scaled percentage delta (+18.0%, -100.0%, 0.0%)."""
    if pct is None:
        return "n/a"
    v = float(pct)
    if not math.isfinite(v):
        return str(pct)
    if abs(v) < 0.05:
        return "0.0%"
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.1f}%"


def fmt_float(value: float | int | None, decimals: int = 4) -> str:
    """Format a floating-point metric concisely."""
    if value is None:
        return "n/a"
    v = float(value)
    if not math.isfinite(v):
        return str(value)
    if 0.0 < abs(v) < 10.0 ** (-decimals):
        return f"{v:.2e}"
    return f"{v:.{decimals}f}"


def _format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: set[int] | None = None,
    palette: _Palette | None = None,
) -> list[str]:
    """Render an aligned plain-text table with a subtle header divider."""
    pal = palette or _Palette()
    right = right_align or set()
    widths = [len(_strip_ansi(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(_strip_ansi(cell)))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            pad = max(0, widths[i] - len(_strip_ansi(cell)))
            if i in right:
                parts.append((" " * pad) + cell)
            elif i == len(cells) - 1:
                parts.append(cell)
            else:
                parts.append(cell + (" " * pad))
        return "  ".join(parts)

    header_line = pal.bold(_fmt_row(headers))
    divider_len = sum(widths) + 2 * max(0, len(widths) - 1)
    divider = pal.dim(_rule(divider_len))
    lines = [header_line, divider]
    lines.extend(_fmt_row(row) for row in rows)
    return lines


def render_list(rows: Sequence[Mapping[str, Any]], *, family: str | None = None) -> str:
    """Render `tinyarch-lab list` as an aligned preset table with summary footer."""
    pal = _Palette()
    table_rows = [
        (
            str(item.get("name", "")),
            str(item.get("family", "others")),
            str(item.get("source", "core")),
            str(item.get("title", item.get("name", ""))),
        )
        for item in rows
    ]
    lines = _format_table(("PRESET", "FAMILY", "SOURCE", "TITLE"), table_rows, palette=pal)
    total = len(table_rows)
    core_count = sum(1 for _, _, src, _ in table_rows if src == "core")
    plugin_count = sum(1 for _, _, src, _ in table_rows if src == "plugin")
    fam_prefix = f"{family} " if family else ""
    preset_word = "preset" if total == 1 else "presets"
    plugin_word = "plugin" if plugin_count == 1 else "plugins"
    divider_len = max((len(_strip_ansi(line)) for line in lines), default=40)
    lines.append(pal.dim(_rule(min(max(divider_len, 40), 88))))
    lines.append(f"{total} {fam_prefix}{preset_word} ({core_count} core, {plugin_count} {plugin_word})")
    return "\n".join(lines)


def render_audit(result: Mapping[str, Any], *, preset: str | None = None, verbose: bool = False) -> str:
    """Render `tinyarch-lab audit` as a concise summary card (<= 25 lines unless verbose)."""
    pal = _Palette()
    label = preset or "model"
    seq_len = result.get("seq_len", "?")
    depth = result.get("effective_depth", "?")
    fp = result.get("config_fingerprint", "?")
    header = pal.bold(f"Audit: {label}") + pal.dim(f"  (seq_len={seq_len}, depth={depth}, fp={fp})")
    sep = pal.dim(_rule(68))

    p_tot = result.get("params_total")
    p_act = result.get("params_active")
    p_non_emb = result.get("params_active_non_embedding")
    p_dense = result.get("params_dense_equiv")

    fpt = result.get("flops_per_token")
    alg_fpt = result.get("algorithmic_flops_per_token")
    opt_name = str(result.get("optimizer", "muon_hybrid"))

    step_tokens = max(1, int(result.get("optimizer_step_tokens") or seq_len or 1))
    fwd_fpt = result.get("forward_flops_per_token")
    if fwd_fpt is None and result.get("forward_flops") is not None:
        fwd_fpt = float(result["forward_flops"]) / step_tokens
    bwd_fpt = result.get("backward_flops_per_token")
    if bwd_fpt is None and result.get("backward_flops") is not None:
        bwd_fpt = float(result["backward_flops"]) / step_tokens
    opt_fpt = float(result["optimizer_flops"]) / step_tokens if result.get("optimizer_flops") is not None else None

    mat_share = result.get("matrix_share")
    mat_flops = result.get("matrix_flops")
    vec_flops = result.get("vector_flops")

    kv_bpt = result.get("kv_or_state_bytes_per_token")
    fixed_b = result.get("fixed_state_bytes")
    sparse_bpt = result.get("sparse_kv_read_bytes_per_token")

    w_bytes = result.get("weight_bytes")
    act_bytes = result.get("activation_bytes")

    unknown_ops = result.get("unknown_ops") or {}
    unknown_str = (
        pal.green("none (0)")
        if not unknown_ops
        else pal.red(", ".join(f"{k}:{v}" for k, v in sorted(unknown_ops.items())))
    )

    lines = [
        header,
        sep,
        f"  {'Params Total / Active':22s}: {fmt_count(p_tot)} / {fmt_count(p_act)}  (non-embed {fmt_count(p_non_emb)}, dense-equiv {fmt_count(p_dense)})",
        f"  {'FLOPs / token':22s}: {fmt_count(fpt, '/tok')}  (alg {fmt_count(alg_fpt, '/tok')}, opt={opt_name})",
        f"  {'Breakdown / token':22s}: fwd {fmt_count(fwd_fpt, '/tok')} | bwd {fmt_count(bwd_fpt, '/tok')} | opt {fmt_count(opt_fpt, '/tok')}",
        f"  {'Matrix Share':22s}: {fmt_pct(mat_share)}  (matrix {fmt_count(mat_flops)}, vector {fmt_count(vec_flops)})",
        f"  {'KV + State / tok':22s}: {fmt_bytes(kv_bpt, '/tok')} | fixed {fmt_bytes(fixed_b)} | sparse read {fmt_bytes(sparse_bpt, '/tok')}",
        f"  {'Step Traffic':22s}: weights {fmt_bytes(w_bytes)} | activations {fmt_bytes(act_bytes)}",
        f"  {'Unknown Ops':22s}: {unknown_str}",
    ]

    by_opt = result.get("flops_per_token_by_optimizer") or {}
    if by_opt:
        sorted_opts = sorted(by_opt.items(), key=lambda kv: (float(kv[1]), kv[0]))
        lines.append(sep)
        if not verbose:
            lines.append(pal.bold(f"Top Optimizers (FLOPs/tok, {len(sorted_opts)} tracked; --verbose for all):"))
            picks: list[tuple[str, float]] = []
            seen: set[str] = set()
            candidates = list(sorted_opts[:2])
            if opt_name in by_opt:
                candidates.append((opt_name, by_opt[opt_name]))
            candidates.extend(sorted_opts[-2:])
            for name, val in candidates:
                if name not in seen and len(picks) < 5:
                    seen.add(name)
                    picks.append((name, float(val)))
            picks.sort(key=lambda kv: (kv[1], kv[0]))
            for name, val in picks:
                marker = " *" if name == opt_name else "  "
                delta = ""
                if fpt and float(fpt) > 0:
                    dpct = (val - float(fpt)) / float(fpt) * 100.0
                    delta = f" ({_style_cost_delta(fmt_delta_pct(dpct), dpct, pal)})"
                lines.append(f"  {marker}{name:24s} {fmt_count(val, '/tok'):>11s}{delta}")
        else:
            lines.append(pal.bold(f"All Optimizers ({len(sorted_opts)} tracked):"))
            opt_rows = []
            for name, val in sorted_opts:
                marker = "*" if name == opt_name else ""
                if fpt and float(fpt) > 0:
                    dpct = (float(val) - float(fpt)) / float(fpt) * 100.0
                    delta = _style_cost_delta(fmt_delta_pct(dpct), dpct, pal)
                else:
                    delta = pal.dim("n/a")
                opt_rows.append((f"{marker}{name}", fmt_count(val, "/tok"), delta))
            lines.extend(
                _format_table(("OPTIMIZER", "FLOPS/TOK", "VS_DEFAULT"), opt_rows, right_align={1, 2}, palette=pal)
            )

    if verbose:
        for stage_label, key in (("Top Forward Ops:", "forward"), ("Top Backward Ops:", "backward")):
            op_counts = (result.get(key) or {}).get("op_counts") or {}
            if op_counts:
                lines.append(sep)
                lines.append(pal.bold(stage_label))
                top_ops = sorted(op_counts.items(), key=lambda kv: (-int(kv[1]), kv[0]))[:12]
                op_rows = [(op, str(cnt)) for op, cnt in top_ops]
                lines.extend(_format_table(("ATEN_OP", "COUNT"), op_rows, right_align={1}, palette=pal))

    return "\n".join(lines)


def _style_cost_delta(text: str, value: Any, pal: _Palette) -> str:
    if value is None:
        return text
    try:
        v = float(value)
    except (TypeError, ValueError):
        return text
    if not math.isfinite(v):
        return text
    if v < -0.05:
        return pal.green(text)
    if v > 0.05:
        return pal.cyan(text)
    return pal.dim(text)


def render_diff(result: Mapping[str, Any]) -> str:
    """Render `tinyarch-lab diff` as a compact side-by-side comparison table."""
    pal = _Palette()
    presets = list(result.get("presets") or [])
    if not presets:
        return "No presets to compare."
    anchor = str(result.get("anchor") or presets[0])
    seq_len = result.get("seq_len", "?")
    axes = result.get("axes_summary") or {}
    metrics = result.get("metrics") or {}
    deltas = result.get("delta_pct_vs_anchor") or {}

    header = pal.bold(f"Diff: {' vs '.join(presets)}") + pal.dim(f"  (seq_len={seq_len})")
    lines = [header, pal.dim(_rule(68))]

    if len(presets) == 2:
        headers: tuple[str, ...] = ("AXIS / METRIC", presets[0], presets[1], "DELTA")
        right = {1, 2, 3}
    else:
        headers = (
            "AXIS / METRIC",
            presets[0],
            presets[1],
            f"Δ({presets[1]})",
            presets[2],
            f"Δ({presets[2]})",
        )
        right = {1, 2, 3, 4, 5}

    axis_keys = ("family", "mixer", "pe", "norm", "residual", "ffn", "loop_mode", "loop_repeats", "memory_aug")
    diff_axis_keys = [k for k in axis_keys if len({str((axes.get(p) or {}).get(k)) for p in presets}) > 1]
    if not diff_axis_keys:
        diff_axis_keys = ["family", "mixer", "pe", "residual", "ffn"]

    rows: list[list[str]] = []
    for k in diff_axis_keys:
        if len(presets) == 2:
            rows.append(
                [
                    f"axis.{k}",
                    str((axes.get(presets[0]) or {}).get(k, "")),
                    str((axes.get(presets[1]) or {}).get(k, "")),
                    "-",
                ]
            )
        else:
            rows.append(
                [
                    f"axis.{k}",
                    str((axes.get(presets[0]) or {}).get(k, "")),
                    str((axes.get(presets[1]) or {}).get(k, "")),
                    "-",
                    str((axes.get(presets[2]) or {}).get(k, "")),
                    "-",
                ]
            )

    metric_specs = (
        ("FLOPs/tok", "flops_per_token", lambda v: fmt_count(v, "/tok")),
        ("Alg FLOPs/tok", "algorithmic_flops_per_token", lambda v: fmt_count(v, "/tok")),
        ("KV+State/tok", "kv_or_state_bytes_per_token", lambda v: fmt_bytes(v, "/tok")),
        ("Fixed State", "fixed_state_bytes", lambda v: fmt_bytes(v)),
        ("Params Total", "params_total", lambda v: fmt_count(v)),
        ("Params Active", "params_active", lambda v: fmt_count(v)),
        ("Params Dense-Eq", "params_dense_equiv", lambda v: fmt_count(v)),
    )
    highlighted_delta_keys = {"flops_per_token", "algorithmic_flops_per_token", "kv_or_state_bytes_per_token"}
    for label, key, formatter in metric_specs:
        row = [label, formatter((metrics.get(anchor) or {}).get(key))]
        for cand in presets[1:]:
            row.append(formatter((metrics.get(cand) or {}).get(key)))
            delta_val = (deltas.get(cand) or {}).get(key)
            delta_text = fmt_delta_pct(delta_val)
            if key in highlighted_delta_keys:
                delta_text = _style_cost_delta(delta_text, delta_val, pal)
            row.append(delta_text)
        rows.append(row)

    lines.extend(_format_table(headers, rows, right_align=right, palette=pal))

    config_diffs = result.get("config_diffs") or {}
    extra_keys = [k for k in sorted(config_diffs) if k not in set(axis_keys)]
    if extra_keys:
        lines.append(pal.dim(_rule(68)))
        lines.append(pal.bold("Config Diffs:"))
        for k in extra_keys[:10]:
            vals = " | ".join(f"{p}={config_diffs[k].get(p)!r}" for p in presets)
            lines.append(f"  {k}: {vals}")
        if len(extra_keys) > 10:
            lines.append(pal.dim(f"  ... and {len(extra_keys) - 10} more config fields (--json for full diff)"))
    return "\n".join(lines)


def _render_doctor_env_and_public(result: Mapping[str, Any], pal: _Palette) -> list[str]:
    lines: list[str] = []
    env = result.get("environment") or {}
    if env:
        py_ok = bool(env.get("python_supported", True))
        lines.append(
            f"  {pal.badge('PASS' if py_ok else 'FAIL')} python       "
            f"Python {env.get('python_version', '?')} | PyTorch {env.get('torch_version', '?')}"
        )
        if not py_ok:
            lines.append("         Hint: Use Python 3.10–3.13 for supported runtime behavior.")

        omp_ok = bool(env.get("omp_single_thread"))
        omp_val = env.get("omp_num_threads")
        lines.append(
            f"  {pal.badge('PASS' if omp_ok else 'INFO')} omp_threads  "
            f"OMP_NUM_THREADS={omp_val if omp_val is not None else 'unset'}"
        )
        if not omp_ok:
            lines.append("         Hint: Set OMP_NUM_THREADS=1 for deterministic CPU micro-benchmarks.")

        if env.get("cuda_available"):
            cublas_ok = bool(env.get("cublas_workspace_ok"))
            cublas_val = env.get("cublas_workspace_config")
            lines.append(
                f"  {pal.badge('PASS' if cublas_ok else 'WARN')} cublas_ws    "
                f"CUBLAS_WORKSPACE_CONFIG={cublas_val if cublas_val is not None else 'unset'}"
            )
            if not cublas_ok:
                lines.append("         Hint: Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic CUDA cuBLAS.")

        backends = env.get("backends") or {}
        accel = [
            name
            for name, key in (
                ("CUDA", "cuda"),
                ("MPS", "mps"),
                ("XLA", "torch_xla"),
                ("JAX", "jax"),
                ("FlexAttn", "torch.nn.attention.flex_attention"),
            )
            if backends.get(key)
        ]
        accel_str = ", ".join(accel) if accel else "CPU only"
        lines.append(
            f"  {pal.badge('INFO')} backends     {accel_str} "
            f"(triton_linear={backends.get('linear_triton_mixers', 0)}, "
            f"flex_sparse={backends.get('sparse_flex_mixers', 0)})"
        )

    pub = result.get("public_check") or {}
    if pub:
        pub_ok = bool(pub.get("passed"))
        pub_cnt = int(pub.get("findings_count", 0))
        lines.append(
            f"  {pal.badge('PASS' if pub_ok else 'FAIL')} public_check "
            f"{pub.get('scanned_files', 0)} files scanned, {pub_cnt} findings"
        )
        if not pub_ok:
            for item in (pub.get("findings") or [])[:5]:
                lines.append(f"         - {item.get('file')}:{item.get('line')} ({item.get('rule')})")
            if pub_cnt > 5:
                lines.append(f"         ... and {pub_cnt - 5} more findings")
            lines.append("         Hint: Run 'tinyarch-lab check-public' and redact flagged local paths/hosts.")
    return lines


def render_doctor(result: Mapping[str, Any]) -> str:
    """Render `tinyarch-lab doctor` as an actionable checklist with status badges."""
    pal = _Palette()
    schema = result.get("schema")
    if schema == "tinyarch-lab-determinism-v1":
        det_ok = bool(result.get("passed"))
        det_badge = pal.badge("PASS" if det_ok else "FAIL")
        st_mode = result.get("safetensors_mode", "unknown")
        meta = pal.dim(f"  (preset={result.get('preset', '?')}, seed={result.get('seed', '?')}, mode={st_mode})")
        lines = [pal.bold("Doctor · Determinism") + f" {det_badge}{meta}", pal.dim(_rule(68))]
        env_lines = _render_doctor_env_and_public(result, pal)
        if env_lines:
            lines.extend(env_lines)
            lines.append(pal.dim(_rule(68)))
        for key, label in (
            ("weights_match", "weights"),
            ("logits_match", "logits"),
            ("loss_match", "loss"),
            ("gradients_match", "gradients"),
            ("roundtrip_logits_exact", "roundtrip_logits"),
            ("generate_exact", "generate_parity"),
        ):
            ok = bool(result.get(key))
            lines.append(f"  {pal.badge('PASS' if ok else 'FAIL')} {label:<20s} {'exact match' if ok else 'mismatch'}")
        if result.get("error"):
            lines.append(f"  {pal.badge('FAIL')} error                {result['error']}")
        return "\n".join(lines)

    if schema == "tinyarch-lab-determinism-suite-v1":
        suite_ok = bool(result.get("passed"))
        suite_badge = pal.badge("PASS" if suite_ok else "FAIL")
        st_mode = result.get("safetensors_mode", "unknown")
        meta = pal.dim(
            f"  (presets={len(result.get('results') or [])}, seed={result.get('seed', '?')}, mode={st_mode})"
        )
        lines = [pal.bold("Doctor · Determinism Suite") + f" {suite_badge}{meta}", pal.dim(_rule(68))]
        env_lines = _render_doctor_env_and_public(result, pal)
        if env_lines:
            lines.extend(env_lines)
            lines.append(pal.dim(_rule(68)))
        for item in result.get("results") or []:
            ok = bool(item.get("passed"))
            lines.append(
                f"  {pal.badge('PASS' if ok else 'FAIL')} {str(item.get('preset', '?')):<16s} "
                f"weights={'ok' if item.get('weights_match') else 'diff'} "
                f"grads={'ok' if item.get('gradients_match') else 'diff'} "
                f"roundtrip={'ok' if item.get('roundtrip_logits_exact') else 'diff'} "
                f"gen={'ok' if item.get('generate_exact') else 'diff'}"
            )
        return "\n".join(lines)

    passed = bool(result.get("passed"))
    status_badge = pal.badge("PASS" if passed else "FAIL")
    extra = []
    if result.get("preset"):
        extra.append(f"preset={result['preset']}")
    if result.get("presets_checked"):
        extra.append(f"presets={result['presets_checked']}")
    suffix = pal.dim(f"  ({', '.join(extra)})") if extra else ""

    lines = [pal.bold("Doctor") + f" {status_badge}{suffix}", pal.dim(_rule(68))]
    lines.extend(_render_doctor_env_and_public(result, pal))

    diags = list(result.get("diagnostics") or [])
    sev_counts = result.get("severity_counts") or {}
    lines.append(pal.dim(_rule(68)))
    if not diags:
        lines.append(f"  {pal.badge('PASS')} config_traps No configuration traps detected.")
    else:
        lines.append(
            pal.bold("Diagnostics") + f" (errors={sev_counts.get('error', 0)}, "
            f"warnings={sev_counts.get('warning', 0)}, "
            f"info={sev_counts.get('info', 0)}):"
        )
        sev_map = {"error": "FAIL", "warning": "WARN", "info": "INFO"}
        for item in diags[:12]:
            sev = sev_map.get(str(item.get("severity", "info")).lower(), "INFO")
            prefix = f"[{item['preset']}] " if item.get("preset") else ""
            lines.append(f"  {pal.badge(sev)} {prefix}{item.get('code', 'check')}: {item.get('message', '')}")
            if item.get("fix"):
                lines.append(f"         Hint: {item['fix']}")
        if len(diags) > 12:
            lines.append(pal.dim(f"  ... and {len(diags) - 12} more diagnostics (--json for full list)"))

    det_sub = result.get("determinism")
    if isinstance(det_sub, Mapping):
        lines.append(pal.dim(_rule(68)))
        det_ok = bool(det_sub.get("passed"))
        lines.append(
            f"  {pal.badge('PASS' if det_ok else 'FAIL')} determinism  "
            f"preset={det_sub.get('preset', '?')} seed={det_sub.get('seed', '?')} "
            f"mode={det_sub.get('safetensors_mode', '?')} "
            f"(roundtrip={'exact' if det_sub.get('roundtrip_logits_exact') else 'diff'}, "
            f"generate={'exact' if det_sub.get('generate_exact') else 'diff'})"
        )

    det_suite = result.get("determinism_suite")
    if isinstance(det_suite, Mapping):
        lines.append(pal.dim(_rule(68)))
        suite_ok = bool(det_suite.get("passed"))
        lines.append(
            f"  {pal.badge('PASS' if suite_ok else 'FAIL')} det_suite    "
            f"presets={len(det_suite.get('results') or [])} seed={det_suite.get('seed', '?')} "
            f"mode={det_suite.get('safetensors_mode', '?')}"
        )

    return "\n".join(lines)


def render_lenses(result: Mapping[str, Any]) -> str:
    """Render `tinyarch-lab lenses` as a compact per-slot & per-pass table."""
    pal = _Palette()
    source = result.get("preset") or result.get("checkpoint") or "model"
    header = pal.bold(f"Mechanistic Lenses: {source}") + pal.dim(
        f"  (mode={result.get('mode', 'all')}, seq_len={result.get('seq_len', '?')}, top_k={result.get('top_k', '?')})"
    )
    lines = [header, pal.dim(_rule(68))]

    logit_slots = (result.get("logit_lens") or {}).get("slots") or []
    tuned_wrap = result.get("tuned_lens") or {}
    tuned_fit = tuned_wrap.get("fit") or {}
    tuned_slots = (tuned_wrap.get("probe") or {}).get("slots") or []
    jlens_wrap = result.get("jacobian_lens") or {}
    jlens_slots = jlens_wrap.get("slots") or []

    if tuned_fit:
        lines.append(
            f"TunedLens Fit: {tuned_fit.get('steps', '?')} steps, "
            f"mean KL {fmt_float(tuned_fit.get('initial_mean_kl'))} -> {fmt_float(tuned_fit.get('final_mean_kl'))}"
        )

    base_slots = logit_slots or tuned_slots or jlens_slots
    if base_slots:
        if tuned_fit:
            lines.append("")
        headers = ["SLOT", "LAYER", "PASS", "STAGE"]
        right = {0, 1, 2}
        col_idx = 4
        if logit_slots:
            headers.extend(["LOGIT_KL", "LOGIT_TOP1"])
            right.update({col_idx, col_idx + 1})
            col_idx += 2
        if tuned_slots:
            headers.extend(["TUNED_KL", "TUNED_TOP1"])
            right.update({col_idx, col_idx + 1})
            col_idx += 2
        if jlens_slots:
            headers.extend(["JLENS_FROB", "TOP1_PUSH"])
            right.update({col_idx, col_idx + 1})

        slot_rows: list[list[str]] = []
        for idx, base in enumerate(base_slots):
            row = [
                str(base.get("step_index", idx)),
                str(base.get("layer_index", "?")),
                str(base.get("loop_pass", 0)),
                str(base.get("stage", "stack")),
            ]
            if logit_slots:
                ls = logit_slots[idx] if idx < len(logit_slots) else {}
                row.extend([fmt_float(ls.get("kl_to_final")), fmt_pct(ls.get("top1_matches_final"))])
            if tuned_slots:
                ts = tuned_slots[idx] if idx < len(tuned_slots) else {}
                row.extend([fmt_float(ts.get("kl_to_final")), fmt_pct(ts.get("top1_matches_final"))])
            if jlens_slots:
                js = jlens_slots[idx] if idx < len(jlens_slots) else {}
                row.extend([fmt_float(js.get("causal_push_frobenius")), fmt_float(js.get("top1_directional_push"))])
            slot_rows.append(row)

        lines.extend(_format_table(headers, slot_rows, right_align=right, palette=pal))

    coda = result.get("coda_lens")
    if isinstance(coda, Mapping):
        lines.append("")
        lines.append(pal.dim(_rule(68)))
        if coda.get("skipped"):
            lines.append(f"CodaLens: skipped ({coda.get('reason', 'not applicable')})")
        else:
            lines.append(
                pal.bold(
                    f"CodaLens Passes (repeats={coda.get('repeats', '?')}, "
                    f"final_parity_err={fmt_float(coda.get('final_pass_parity_max_abs_diff'))}):"
                )
            )
            coda_rows = [
                [
                    str(p.get("pass_index", "?")),
                    fmt_float(p.get("coda_lens_kl_to_final")),
                    fmt_float(p.get("raw_logit_lens_kl_to_final")),
                    fmt_float(p.get("coda_lens_entropy")),
                    fmt_pct(p.get("top1_matches_final")),
                    fmt_pct(p.get("top1_changed_from_prev_pass")),
                ]
                for p in (coda.get("passes") or [])
            ]
            if coda_rows:
                lines.append("")
                lines.extend(
                    _format_table(
                        ("PASS", "CODA_KL", "RAW_KL", "ENTROPY", "TOP1", "FLIP"),
                        coda_rows,
                        right_align={0, 1, 2, 3, 4, 5},
                        palette=pal,
                    )
                )

    return "\n".join(lines)


def _fmt_monitor_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return fmt_float(value)
    if isinstance(value, Mapping):
        items = [f"{k}={_fmt_monitor_value(v)}" for k, v in value.items()]
        joined = ", ".join(items)
        return joined if len(joined) <= 64 else f"{len(items)} entries ({', '.join(items[:3])}, ...)"
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            diag = fmt_float(value[0][0], 3) if value[0] else "?"
            return f"{len(value)}x{len(value[0])} matrix (diag={diag})"
        return ", ".join(_fmt_monitor_value(v) for v in value[:6]) + ("..." if len(value) > 6 else "")
    return str(value)


def render_monitor(result: Mapping[str, Any]) -> str:
    """Render `tinyarch-lab monitor` concisely for both live models and run directories."""
    pal = _Palette()
    mode = result.get("mode", "live_model")
    if mode == "run_dir":
        diag = result.get("diagnostics") or {}
        status = str(diag.get("status", "unknown"))
        badge = pal.badge(
            "PASS" if status == "healthy" else ("WARN" if status in ("alerts", "insufficient_data") else "FAIL")
        )
        lines = [
            pal.bold(f"Monitor (run_dir): {result.get('run_dir', '?')}") + f"  {badge} status={status}",
            pal.dim(_rule(68)),
        ]
        errors = diag.get("errors") or []
        if errors:
            lines.append(f"  Errors: {', '.join(str(e) for e in errors)}")
        alerts = diag.get("alerts") or []
        if alerts:
            for alert in alerts[:8]:
                lines.append(
                    f"  {pal.badge('WARN')} {alert.get('code', 'alert')}: {alert.get('metric', '')} observed={alert.get('observed')}"
                )
        else:
            lines.append(f"  {pal.badge('PASS')} alerts: none")
        summary = diag.get("summary") or {}
        if summary:
            rows = []
            for key in sorted(summary)[:16]:
                entry = summary[key]
                if isinstance(entry, Mapping):
                    rows.append(
                        [
                            key,
                            fmt_float(entry.get("min")),
                            fmt_float(entry.get("mean")),
                            fmt_float(entry.get("max")),
                            fmt_float(entry.get("last")),
                        ]
                    )
            if rows:
                lines.append("")
                lines.extend(
                    _format_table(("METRIC", "MIN", "MEAN", "MAX", "LAST"), rows, right_align={1, 2, 3, 4}, palette=pal)
                )
        return "\n".join(lines)

    source = result.get("preset") or result.get("checkpoint") or "model"
    comps = ",".join(result.get("components") or [])
    header = pal.bold(f"Monitor: {source}") + pal.dim(f"  (seq_len={result.get('seq_len', '?')}, components={comps})")
    lines = [header, pal.dim(_rule(68))]

    alerts = list(result.get("alerts") or [])
    if not alerts:
        lines.append(f"  {pal.badge('PASS')} alerts: none")
    else:
        for alert in alerts:
            sev = "FAIL" if str(alert.get("severity", "")).lower() == "error" else "WARN"
            lines.append(
                f"  {pal.badge(sev)} {alert.get('code', 'alert')}: {alert.get('message', alert.get('metric', ''))}"
            )

    metrics = result.get("metrics") or {}
    if metrics:
        lines.append("")
        lines.append(pal.dim(_rule(68)))
        metric_rows: list[list[Any]] = [[str(k), _fmt_monitor_value(metrics[k])] for k in sorted(metrics)]
        lines.extend(_format_table(("METRIC", "VALUE"), metric_rows, palette=pal))

    depthbench = result.get("depthbench")
    if isinstance(depthbench, Mapping):
        lines.append("")
        lines.append(pal.dim(_rule(68)))
        lines.append(
            f"DepthBench: adj_angles={len(depthbench.get('adjacent_angular_distances') or [])}, "
            f"skip_layers={len(depthbench.get('layer_skip_sensitivity') or {})}, "
            f"perm_probes={len(depthbench.get('permutation_sensitivity') or {})}"
        )

    return "\n".join(lines)


def render_plugins(result: Mapping[str, Any]) -> str:
    """Render `tinyarch-lab plugins` metadata, contract audits, and entry-point errors."""
    pal = _Palette()
    plugins = result.get("plugins") or {}
    count = int(result.get("plugin_count", len(plugins)))
    ep_errors = list(result.get("entry_point_errors") or [])
    header = pal.bold("Method Plugins") + pal.dim(f"  (count={count}, entry_point_errors={len(ep_errors)})")
    lines = [header, pal.dim(_rule(68))]

    if plugins:
        rows: list[list[str]] = []
        for name in sorted(plugins):
            meta = plugins[name] or {}
            detail = str(meta.get("distribution") or meta.get("title") or meta.get("description") or "")
            if len(detail) > 48:
                detail = detail[:45] + "..."
            rows.append(
                [
                    str(name),
                    str(meta.get("family", "others")),
                    str(meta.get("source", "builtin")),
                    detail,
                ]
            )
        lines.extend(_format_table(("PLUGIN", "FAMILY", "SOURCE", "DETAILS"), rows, palette=pal))
    else:
        lines.append("  No plugins discovered.")

    audits = list(result.get("audits") or [])
    if audits:
        lines.append("")
        lines.append(pal.dim(_rule(68)))
        lines.append(pal.bold("Contract Audits:"))
        for entry in audits:
            ok = (
                bool(entry.get("causal"))
                and bool(entry.get("backward_causal"))
                and entry.get("unknown_ops_empty", True)
            )
            badge = pal.badge("PASS" if ok else "FAIL")
            lines.append(
                f"  {badge} {entry.get('name', '?')}: "
                f"causal={entry.get('causal')} backward_causal={entry.get('backward_causal')}"
            )

    lines.append("")
    lines.append(pal.dim(_rule(68)))
    if not ep_errors:
        lines.append(f"  {pal.badge('PASS')} entry_point_errors: none")
    else:
        lines.append(pal.bold("Entry-Point Discovery Errors:"))
        for err in ep_errors:
            ep_name = str(err.get("name") or "?")
            ep_src = str(err.get("distribution") or err.get("value") or "unknown")
            ep_msg = str(err.get("error") or "discovery failed")
            lines.append(f"  {pal.badge('WARN')} {ep_name} ({ep_src}): {ep_msg}")

    return "\n".join(lines)
