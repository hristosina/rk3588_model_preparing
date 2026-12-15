#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS="${WEIGHTS:-$ROOT/Railways_v3_models/yolov8s_Railways_v3.pt}"
CALIBRATION="${CALIBRATION:-$ROOT/calibration/yolov8s_512_seed20261214/dataset.txt}"
OUTPUT="${OUTPUT:-$ROOT/yolov8s/exports/yolov8s_Railways_v3_512_int8.rknn}"

[[ -s "$WEIGHTS" ]] || { echo "ERROR: weights not found: $WEIGHTS" >&2; exit 2; }
[[ -s "$CALIBRATION" ]] || { echo "ERROR: calibration dataset not found: $CALIBRATION" >&2; exit 2; }
COUNT="$(grep -cvE '^[[:space:]]*(#|$)' "$CALIBRATION")"
[[ "$COUNT" -eq 300 ]] || { echo "ERROR: expected 300 calibration images, got $COUNT" >&2; exit 2; }

if [[ -s "$OUTPUT" && -s "${OUTPUT%.rknn}.conversion.json" ]]; then
    echo "Already complete: $OUTPUT"
    sha256sum -- "$OUTPUT" "${OUTPUT%.rknn}.conversion.json"
    exit 0
fi

echo "Building YOLOv8s 512x512 INT8 from $COUNT train images"
"$ROOT/yolov8s/pt_to_rknn_int8_512.sh" "$WEIGHTS" "$CALIBRATION" "$OUTPUT"

grep -Ei 'warning|fallback|float|quant' "${OUTPUT%.rknn}.conversion.log" \
    > "${OUTPUT%.rknn}.warnings.txt" || true
echo "Completed: $OUTPUT"
