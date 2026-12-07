#!/usr/bin/env bash
set -euo pipefail
exec python3 -m microlm_lab train --backend tpu_xla "$@"
