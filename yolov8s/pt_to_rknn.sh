#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$MODEL_DIR")"
VENV="$MODEL_DIR/.venv"
PY="$VENV/bin/python"
FORK="$ROOT/ultralytics_yolov8"
CONVERTER="$ROOT/rknn_model_zoo/examples/yolov8/python/convert.py"
INT8_CONVERTER="$MODEL_DIR/convert_onnx_rknn.py"

usage() {
    cat >&2 <<EOF
Usage:
  $0 --weights MODEL.pt --imgsz SIZE --output OUTPUT.rknn [options]
  $0 MODEL.pt [SIZE]

The ONNX file is saved next to OUTPUT.rknn with the same base name.
SIZE must be a positive multiple of 32.

Options:
  --int8              enable post-training asymmetric INT8 quantization
  --dataset FILE      calibration dataset.txt (required with --int8)
  --log FILE          save the complete converter output
  --force             replace existing output files
EOF
}

WEIGHTS=""
IMGSZ=""
OUTPUT=""
FORCE=0
INT8=0
DATASET=""
LOG=""

if [[ $# -gt 0 && "$1" != --* ]]; then
    [[ $# -ge 1 && $# -le 2 ]] || { usage; exit 2; }
    WEIGHTS="$1"
    IMGSZ="${2:-512}"
else
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --weights) WEIGHTS="${2:?missing value for --weights}"; shift 2 ;;
            --imgsz) IMGSZ="${2:?missing value for --imgsz}"; shift 2 ;;
            --output) OUTPUT="${2:?missing value for --output}"; shift 2 ;;
            --int8) INT8=1; shift ;;
            --dataset) DATASET="${2:?missing value for --dataset}"; shift 2 ;;
            --log) LOG="${2:?missing value for --log}"; shift 2 ;;
            --force) FORCE=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
        esac
    done
fi

[[ -n "$WEIGHTS" && -n "$IMGSZ" ]] || { usage; exit 2; }
[[ "$IMGSZ" =~ ^[1-9][0-9]*$ ]] && (( IMGSZ % 32 == 0 )) || {
    echo 'ERROR: imgsz must be a positive integer divisible by 32' >&2
    exit 2
}
SRC="$(realpath -e -- "$WEIGHTS")"
[[ -f "$SRC" && -s "$SRC" && "$SRC" == *.pt ]] || {
    echo 'ERROR: an existing non-empty .pt file is required' >&2
    exit 2
}
[[ -x "$PY" ]] || { echo "ERROR: $PY is absent; run ../setup_rknn.sh" >&2; exit 1; }
[[ -f "$CONVERTER" && -d "$FORK/ultralytics" ]] || {
    echo 'ERROR: pinned Rockchip repositories are absent; run ../setup_rknn.sh' >&2
    exit 1
}
if (( INT8 )); then
    [[ -f "$INT8_CONVERTER" ]] || { echo "ERROR: missing $INT8_CONVERTER" >&2; exit 1; }
    [[ -n "$DATASET" ]] || { echo 'ERROR: --dataset is required with --int8' >&2; exit 2; }
    DATASET="$(realpath -e -- "$DATASET")"
    [[ -s "$DATASET" ]] || { echo 'ERROR: calibration dataset is empty' >&2; exit 2; }
elif [[ -n "$DATASET" ]]; then
    echo 'ERROR: --dataset is only valid with --int8' >&2
    exit 2
fi

NAME="$(basename -- "$SRC" .pt)"
if [[ -z "$OUTPUT" ]]; then
    OUTPUT="$MODEL_DIR/${NAME}_${IMGSZ}.rknn"
fi
[[ "$OUTPUT" == *.rknn ]] || { echo 'ERROR: --output must end with .rknn' >&2; exit 2; }
OUTPUT="$(realpath -m -- "$OUTPUT")"
ONNX_OUTPUT="${OUTPUT%.rknn}.onnx"
REPORT_OUTPUT="${OUTPUT%.rknn}.conversion.json"
mkdir -p -- "$(dirname -- "$OUTPUT")"
if (( ! FORCE )) && { [[ -e "$OUTPUT" ]] || [[ -e "$ONNX_OUTPUT" ]] || [[ -e "$REPORT_OUTPUT" ]]; }; then
    echo "ERROR: output already exists; use another path or --force" >&2
    exit 1
fi
if [[ -n "$LOG" ]]; then
    mkdir -p -- "$(dirname -- "$LOG")"
    LOG="$(realpath -m -- "$LOG")"
    (( FORCE )) || [[ ! -e "$LOG" ]] || { echo "ERROR: log already exists: $LOG" >&2; exit 1; }
    exec > >(tee "$LOG") 2>&1
fi

source "$VENV/bin/activate"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

TMP="$(mktemp -d "$MODEL_DIR/.export.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
cp -- "$SRC" "$TMP/$NAME.pt"

echo "==> Export YOLOv8: $NAME.pt -> ONNX (${IMGSZ}x${IMGSZ})"
(
    cd "$TMP"
    "$PY" - "$TMP/$NAME.pt" "$FORK" "$IMGSZ" <<'PYTHON'
from pathlib import Path
import sys
import ultralytics
from ultralytics import YOLO
import onnx

weights, repo = map(Path, sys.argv[1:3])
actual = Path(ultralytics.__file__).resolve()
if not actual.is_relative_to(repo.resolve()):
    raise RuntimeError(f'Loaded Ultralytics is not the pinned Rockchip fork: {actual}')
YOLO(str(weights)).export(format='rknn', imgsz=int(sys.argv[3]), batch=1, device='cpu')
output = weights.with_suffix('.onnx')
if not output.is_file():
    raise RuntimeError(f'ONNX was not created: {output}')
onnx.checker.check_model(str(output))
print('ONNX validation: OK')
PYTHON
)

if (( INT8 )); then
    echo "==> Convert ONNX -> RKNN (rk3588, calibrated INT8)"
    "$PY" "$INT8_CONVERTER" "$TMP/$NAME.onnx" --target rk3588 --dtype i8 \
        --dataset "$DATASET" --output "$TMP/$NAME.rknn" --report "$TMP/conversion.json"
else
    echo "==> Convert ONNX -> RKNN (rk3588, FP, no INT8)"
    (
        cd "$(dirname "$CONVERTER")"
        "$PY" "$CONVERTER" "$TMP/$NAME.onnx" rk3588 fp "$TMP/$NAME.rknn"
    )
fi
[[ -s "$TMP/$NAME.rknn" ]] || { echo 'ERROR: RKNN was not created' >&2; exit 1; }
mv -f -- "$TMP/$NAME.onnx" "$ONNX_OUTPUT"
mv -f -- "$TMP/$NAME.rknn" "$OUTPUT"
if (( INT8 )); then
    mv -f -- "$TMP/conversion.json" "$REPORT_OUTPUT"
fi
printf 'Created:\n  %s\n  %s\n' "$ONNX_OUTPUT" "$OUTPUT"
[[ ! -e "$REPORT_OUTPUT" ]] || printf '  %s\n' "$REPORT_OUTPUT"
sha256sum -- "$SRC" "$ONNX_OUTPUT" "$OUTPUT"

