#!/usr/bin/env bash
set -euo pipefail
exec python3 -m tinyarch_lab train --backend tpu_xla "$@"
