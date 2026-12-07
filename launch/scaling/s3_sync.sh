#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${TINYARCH_LAB_RUN_DIR:-${1:-}}"
REMOTE_URI="${TINYARCH_LAB_REMOTE_URI:-${2:-}}"

if [[ -z "$RUN_DIR" || -z "$REMOTE_URI" ]]; then
  echo "Usage: TINYARCH_LAB_RUN_DIR=runs/exp TINYARCH_LAB_REMOTE_URI=s3://bucket/prefix $0" >&2
  exit 2
fi

if [[ ! -d "$RUN_DIR" ]]; then
  echo "Run directory does not exist: $RUN_DIR" >&2
  exit 1
fi

if command -v aws >/dev/null 2>&1 && [[ "$REMOTE_URI" == s3://* ]]; then
  exec aws s3 sync --exclude "*.tmp" -- "$RUN_DIR" "$REMOTE_URI"
elif command -v gcloud >/dev/null 2>&1 && [[ "$REMOTE_URI" == gs://* ]]; then
  exec gcloud storage rsync --recursive --exclude='.*\.tmp$' -- "$RUN_DIR" "$REMOTE_URI"
elif command -v rclone >/dev/null 2>&1; then
  exec rclone copy --exclude "*.tmp" -- "$RUN_DIR" "$REMOTE_URI"
else
  echo "No supported sync CLI (aws, gcloud, rclone) found for target: $REMOTE_URI" >&2
  exit 127
fi
