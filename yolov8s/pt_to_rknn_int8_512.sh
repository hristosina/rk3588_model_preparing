#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -ge 2 && $# -le 3 ]] || {
    echo "Usage: $0 MODEL.pt CALIBRATION_DATASET.txt [OUTPUT.rknn]" >&2
    exit 2
}
WEIGHTS="$1"
DATASET="$2"
OUTPUT="${3:-$ROOT/yolov8s_Railways_v3_512_int8.rknn}"
"$ROOT/pt_to_rknn.sh" --weights "$WEIGHTS" --imgsz 512 --output "$OUTPUT" \
    --int8 --dataset "$DATASET" --log "${OUTPUT%.rknn}.conversion.log"
