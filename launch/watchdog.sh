#!/usr/bin/env bash
# Exit 0: complete.
# Exit 3: wall budget reached; leave that run paused.
# Exit 2: invalid CLI/config arguments; do not restart.
# Exit 4 or FloatingPointError / nonfinite run_status: numerical divergence; do not restart.
set -uo pipefail

out_dir=""
has_resume=0
args_no_resume=()
skip_next=""
for arg in "$@"; do
  if [[ "$skip_next" == "resume" ]]; then
    skip_next=""
    continue
  fi
  case "$arg" in
    --resume=*)
      has_resume=1
      ;;
    --resume)
      has_resume=1
      skip_next="resume"
      ;;
    *)
      args_no_resume+=("$arg")
      ;;
  esac
done

_resolve_output_dir() {
  python3 - "$@" <<'PY'
import argparse
from pathlib import Path
import sys
from tinyarch_lab.runtime.site import load_site_config

# Training already parsed the full command. Read its site overrides without
# importing Torch in the watchdog's retry path.
parser = argparse.ArgumentParser(add_help=False)
for flag in ("--site-config", "--output", "--data-dir"):
    parser.add_argument(flag, type=Path)
for flag in ("--backend", "--trackers", "--wandb-mode", "--swanlab-mode"):
    parser.add_argument(flag)
args, _ = parser.parse_known_args(sys.argv[1:])
try:
    print(load_site_config(args.site_config, cli=args)["output_dir"])
except (OSError, ValueError) as exc:
    parser.error(str(exc))
PY
}

_is_nonfinite_failure() {
  local dir="$1"
  local err_file="$2"
  if [[ -s "$err_file" ]] && grep -qE "FloatingPointError|Non-finite training loss|Non-finite gradient norm" "$err_file"; then
    return 0
  fi
  if [[ -n "$dir" ]]; then
    shopt -s nullglob
    local status_files=("${dir}/run_status.json" "${dir}"/rank-*/run_status.json)
    shopt -u nullglob
    local status_file
    for status_file in "${status_files[@]}"; do
      if [[ -f "$status_file" && ( -z "${3:-}" || "$status_file" -nt "$3" ) ]]; then
        if python3 - "$status_file" <<'PY'
import json, sys
try:
    data = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception:
    sys.exit(1)
nonfinite = bool(data.get("nonfinite")) or data.get("error_type") == "FloatingPointError"
sys.exit(0 if nonfinite else 1)
PY
        then
          return 0
        fi
      fi
    done
  fi
  return 1
}

_run_train_cmd() {
  local use_torchrun="${USE_TORCHRUN:-0}"
  if (( ${NPROC_PER_NODE:-1} > 1 || ${NNODES:-1} > 1 )); then
    use_torchrun=1
  fi
  if [[ "$use_torchrun" == "1" ]]; then
    exec torchrun \
      --nnodes="${NNODES:-1}" \
      --nproc-per-node="${NPROC_PER_NODE:-1}" \
      --node-rank="${NODE_RANK:-0}" \
      --master-addr="${MASTER_ADDR:-127.0.0.1}" \
      --master-port="${MASTER_PORT:-29500}" \
      -m tinyarch_lab train "$@"
  else
    exec python3 -m tinyarch_lab train "$@"
  fi
}

tmp_dir="$(mktemp -d)"
tmp_err="${tmp_dir}/stderr.log"
err_fifo="${tmp_dir}/stderr.fifo"
mkfifo "$err_fifo"
attempt_start="${tmp_dir}/start"
touch "$attempt_start"
_has_local_checkpoint() {
  [[ -n "$out_dir" ]] || return 1
  python3 - "$out_dir" "$attempt_start" "${NPROC_PER_NODE:-1}" "${NNODES:-1}" <<'PYVERIFY'
from pathlib import Path
import sys
from tinyarch_lab.runtime.checkpoint import resolve_checkpoint

root, started = map(Path, sys.argv[1:3])
world = int(sys.argv[3]) * int(sys.argv[4])
roots = [root] if world == 1 else [root / f"rank-{i}" for i in range(world)]
try:
    checkpoints = [resolve_checkpoint(rank, "auto") for rank in roots]
    valid = all(p and (p / "complete.json").stat().st_mtime_ns >= started.stat().st_mtime_ns for p in checkpoints)
    valid = valid and len({p.name for p in checkpoints}) == 1
except (OSError, ValueError, KeyError):
    valid = False
sys.exit(0 if valid else 1)
PYVERIFY
}

child_pid=""
tee_pid=""
preempt_sig=""
sig_code=""

_cleanup() {
  rm -rf "$tmp_dir"
}

_forward_signal() {
  preempt_sig="$1"
  if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
    kill -s TERM "$child_pid" 2>/dev/null || true
    sig_code=0
    wait "$child_pid" || sig_code=$?
  else
    exit 3
  fi
}

trap '_cleanup' EXIT
trap '_forward_signal TERM' TERM
trap '_forward_signal INT' INT
trap '_forward_signal USR1' USR1

retries=0
while true; do
  : > "$tmp_err"
  touch "${tmp_dir}/attempt"
  preempt_sig=""
  sig_code=""
  tee "$tmp_err" < "$err_fifo" >&2 &
  tee_pid=$!
  if (( has_resume == 1 )) && { (( retries == 0 )) || ! _has_local_checkpoint; }; then
    _run_train_cmd "$@" 2> "$err_fifo" &
  else
    _run_train_cmd ${args_no_resume[@]+"${args_no_resume[@]}"} --resume auto 2> "$err_fifo" &
  fi
  child_pid=$!
  code=0
  wait "$child_pid" || code=$?
  if [[ -n "$preempt_sig" ]]; then
    if [[ -n "$sig_code" ]]; then
      code="$sig_code"
    elif kill -0 "$child_pid" 2>/dev/null; then
      code=0
      wait "$child_pid" || code=$?
    fi
  fi
  child_pid=""
  wait "$tee_pid" 2>/dev/null || true
  tee_pid=""
  # torchrun wraps worker exit statuses in ChildFailedError.
  if [[ "$code" == 1 ]]; then
    worker_code="$(sed -nE 's/^[[:space:]]*exitcode[[:space:]]*:[[:space:]]*([234])([[:space:]].*)?$/\1/p' "$tmp_err" | tail -n 1)"
    if [[ -n "$worker_code" ]]; then code="$worker_code"; fi
  fi
  if [[ "$code" == 0 || "$code" == 2 || "$code" == 3 || "$code" == 4 ]]; then
    exit "$code"
  fi
  if [[ -z "$out_dir" ]]; then
    out_dir="$(_resolve_output_dir "$@")" || exit 2
  fi
  if _is_nonfinite_failure "$out_dir" "$tmp_err" "${tmp_dir}/attempt"; then
    echo "[watchdog] Halting on non-finite numerical failure (exit ${code}); not restarting." >&2
    exit 4
  fi
  if [[ -n "$preempt_sig" ]]; then
    exit "$code"
  fi
  retries=$((retries + 1))
  if (( retries > ${MAX_RESTARTS:-5} )); then exit "$code"; fi
  sleep "${RESTART_DELAY_SECONDS:-5}"
done
