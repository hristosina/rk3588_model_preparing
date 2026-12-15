#!/usr/bin/env bash
set -Eeuo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$DIR")"
WEIGHTS="${1:-$ROOT/Railways_v3_models/yolov8s_Railways_v3.pt}"
OUTPUT_DIR="${2:-$DIR/exports}"
exec "$DIR/pt_to_rknn.sh" \
    --weights "$WEIGHTS" \
    --imgsz 512 \
    --output "$OUTPUT_DIR/yolov8s_Railways_v3_512.rknn"

