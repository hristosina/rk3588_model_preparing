#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname -- "$MODEL_DIR")"
PY="$MODEL_DIR/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: запустите $ROOT/setup_detr.sh ${MODEL_DIR##*/}" >&2; exit 1; }
exec env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV PYTHONNOUSERSITE=1 \
    "$PY" "$ROOT/detr/port.py" "${MODEL_DIR##*/}" "$@"
