#!/usr/bin/env bash
set -euo pipefail

PRESET="${1:-dense_gqa}"
OUT_ROOT="${2:-runs/preflight_sweep}"
MICRO_BATCHES="${MICRO_BATCHES:-4 8 16}"
STEPS="${STEPS:-5}"
SPEEDUPS="${TINYARCH_LAB_SPEEDUPS:-exact}"

for mb in $MICRO_BATCHES; do
  run_dir="${OUT_ROOT}/${PRESET}_mb${mb}"
  echo "[benchmark] preset=${PRESET} micro_batch=${mb} speedups=${SPEEDUPS} -> ${run_dir}"
  python3 -m tinyarch_lab train \
    --preset "$PRESET" \
    --output "$run_dir" \
    --mode research \
    --steps "$STEPS" \
    --batch-size "$mb" \
    --eval-every "$STEPS" \
    --save-every "$STEPS" \
    --speedups "$SPEEDUPS"
done
