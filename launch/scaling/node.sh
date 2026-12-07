#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:?Usage: node.sh <config.json> [output_dir] [extra train args]}"
shift
if [[ $# -ge 1 && "$1" != --* ]]; then
  OUTPUT_DIR="$1"
  shift
else
  OUTPUT_DIR="${OUTPUT_DIR:-runs/scaling_run}"
fi
SITE_CONFIG="${TINYARCH_LAB_SITE_CONFIG:-}"

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MICRO_BATCH="${MICRO_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SPEEDUPS="${TINYARCH_LAB_SPEEDUPS:-exact}"

SITE_ARGS=()
if [[ -n "$SITE_CONFIG" ]]; then
  SITE_ARGS=(--site-config "$SITE_CONFIG")
fi

exec torchrun \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  --nproc_per_node="$GPUS_PER_NODE" \
  -m tinyarch_lab train \
  --config "$CONFIG_PATH" \
  ${SITE_ARGS[@]+"${SITE_ARGS[@]}"} \
  --output "$OUTPUT_DIR" \
  --backend fsdp2 \
  --mode formal \
  --resume auto \
  --batch-size "$MICRO_BATCH" \
  --grad-accum "$GRAD_ACCUM" \
  --speedups "$SPEEDUPS" \
  --bf16 \
  ${@+"$@"}
