#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$MODEL_DIR")"
PY="$MODEL_DIR/.venv/bin/python"
TURBO_REPO="$ROOT/ultralytics_yolov12"
CONVERTER="$ROOT/rknn_model_zoo/examples/yolov8/python/convert.py"

usage() {
    echo "Usage: $0 /path/to/model.pt {standard|turbo} [imgsz]" >&2
    echo "       $0 /path/to/model.pt {standard|turbo} imgsz {--verify|--no-sdpa|--safe-attention} frame.npy box_atol score_atol" >&2
    echo "  standard - Ultralytics 8.3.237, AAttn with qkv" >&2
    echo "  turbo    - sunsmarterjie/yolov12, AAttn with qk and v" >&2
}

if [[ $# -lt 2 || ( $# -gt 3 && $# -ne 7 ) ]]; then
    usage
    exit 1
fi

VARIANT="$2"
case "$VARIANT" in
    standard|turbo) ;;
    *) usage; exit 1 ;;
esac
IMGSZ="${3-512}"
PROFILE="${4-}"
if [[ $# -eq 7 ]]; then
    [[ "$PROFILE" == --verify || "$PROFILE" == --no-sdpa || "$PROFILE" == --safe-attention ]] || { usage; exit 1; }
    FRAME="$(realpath -e -- "$5")"
    [[ -s "$FRAME" && "$FRAME" == *.npy ]] || { echo 'ERROR: нужен контрольный кадр .npy' >&2; exit 1; }
fi
[[ "$IMGSZ" =~ ^[1-9][0-9]*$ ]] && (( IMGSZ % 32 == 0 )) || {
    echo 'ERROR: imgsz должен быть положительным целым числом, кратным 32' >&2
    exit 1
}

[[ -f "$1" && -s "$1" && "$1" == *.pt ]] || {
    echo "ERROR: нужен существующий непустой файл .pt: $1" >&2
    exit 1
}
SRC="$(realpath -e -- "$1")"
[[ -x "$PY" ]] || { echo "ERROR: нет $PY. Запустите setup_rknn.sh" >&2; exit 1; }
[[ -n "$PROFILE" || -f "$CONVERTER" ]] || { echo "ERROR: нет $CONVERTER" >&2; exit 1; }
[[ "$VARIANT" != turbo || -f "$TURBO_REPO/ultralytics/__init__.py" ]] || {
    echo "ERROR: не найден оригинальный репозиторий YOLOv12: $TURBO_REPO" >&2
    exit 1
}

NAME="$(basename -- "$SRC" .pt)"
OUTPUT_NAME="$NAME"
case "$PROFILE" in
    --verify) OUTPUT_NAME="${NAME}_verified" ;;
    --no-sdpa) OUTPUT_NAME="${NAME}_no_sdpa_verified" ;;
    --safe-attention) OUTPUT_NAME="${NAME}_safe_attention_verified" ;;
esac
TMP="$(mktemp -d "$MODEL_DIR/.export.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
cp -- "$SRC" "$TMP/$NAME.pt"

# Каждый запуск использует только окружение yolov12s/.venv.
# Для turbo Python импортирует код оригинального репозитория через PYTHONPATH.
# Для standard используется установленный в этом venv пакет Ultralytics.
if [[ "$VARIANT" == turbo ]]; then
    PY_CMD=(env -u PYTHONHOME -u VIRTUAL_ENV PYTHONPATH="$TURBO_REPO" PYTHONNOUSERSITE=1 "$PY")
else
    PY_CMD=(env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV PYTHONNOUSERSITE=1 "$PY")
fi

printf '==> YOLO12 %s: %s -> ONNX (%sx%s)\n' "$VARIANT" "$NAME.pt" "$IMGSZ" "$IMGSZ"
(
    cd "$TMP"
    "${PY_CMD[@]}" - "$TMP/$NAME.pt" "$VARIANT" "$TURBO_REPO" "$IMGSZ" <<'PYTHON'
import sys
from pathlib import Path
import ultralytics
from ultralytics import YOLO

weights = Path(sys.argv[1])
variant = sys.argv[2]
turbo_repo = Path(sys.argv[3]).resolve()
actual = Path(ultralytics.__file__).resolve()

if variant == 'standard':
    if ultralytics.__version__ != '8.3.237' or actual.is_relative_to(turbo_repo):
        raise RuntimeError(f'Требуется стандартная Ultralytics 8.3.237, загружена {ultralytics.__version__} ({actual}). Запустите setup_rknn.sh')
else:
    if not actual.is_relative_to(turbo_repo):
        raise RuntimeError(f'Требуется оригинальный YOLOv12 из {turbo_repo}, загружен {actual}. Запустите setup_rknn.sh')

model = YOLO(str(weights))
attn = [m for m in model.model.modules() if type(m).__name__ == 'AAttn']
if variant == 'standard' and any(hasattr(m, 'qk') and not hasattr(m, 'qkv') for m in attn):
    raise RuntimeError('Веса содержат AAttn.qk (YOLO12-Turbo). Выберите вариант turbo.')
if variant == 'turbo' and any(hasattr(m, 'qkv') and not hasattr(m, 'qk') for m in attn):
    raise RuntimeError('Веса содержат AAttn.qkv (стандартная YOLO12). Выберите вариант standard.')

print('Ultralytics:', ultralytics.__version__, actual)
model.export(
    format='onnx', imgsz=int(sys.argv[4]), batch=1, device='cpu',
    opset=17, dynamic=False, nms=False, simplify=False,
)
PYTHON
)

[[ -s "$TMP/$NAME.onnx" ]] || { echo 'ERROR: ONNX не создан' >&2; exit 1; }
"$PY" - "$TMP/$NAME.onnx" <<'PYTHON'
import onnx
import sys
onnx.checker.check_model(sys.argv[1])
print('ONNX validation: OK')
PYTHON

printf '==> ONNX -> RKNN (rk3588, FP)\n'
if [[ -n "$PROFILE" ]]; then
    env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV PYTHONNOUSERSITE=1 \
        "$PY" - "$ROOT" "$TMP/$NAME.onnx" "$TMP/$NAME.rknn" "$MODEL_DIR/$OUTPUT_NAME.build.log" \
            "$PROFILE" "$FRAME" "$IMGSZ" "$6" "$7" <<'PYTHON' 2>&1 | tee "$MODEL_DIR/$OUTPUT_NAME.verify.log"
from importlib.metadata import version
import sys

from rknn.api import RKNN

root, source, output, log, profile, frame, image_size, box_limit, score_limit = sys.argv[1:]
sys.path.insert(0, root)
from check_port import verify_yolov12_simulator

if version('rknn-toolkit2') != '2.5.0':
    raise RuntimeError('Для проверяемой сборки требуется RKNN-Toolkit2 2.5.0')

rknn = RKNN(verbose=True, verbose_file=log)
try:
    config = {
        'target_platform': 'rk3588',
        'float_dtype': 'float16',
        'mean_values': [[0, 0, 0]],
        'std_values': [[255, 255, 255]],
    }
    if profile == '--no-sdpa':
        config['disable_rules'] = [
            'fuse_matmul_softmax_matmul_to_sdpa',
            'fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa',
        ]
    elif profile == '--safe-attention':
        # Toolkit2 Simulator remains accurate with the default graph, while the
        # RK3588 NPU corrupts YOLOv12 attention layouts.  Keep
        # reduce_tp_in_mesh_forward enabled because the DFL coordinate head needs
        # it; disable the remaining attention layout/fusion rewrites verified by
        # the on-device A/B test from 2026-12-11.
        config['disable_rules'] = [
            'fuse_matmul_softmax_matmul_to_sdpa',
            'fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa',
            'swap_reshape_transpose_v2',
            'swap_transpose_reshape',
            'convert_reshape_to_transpose',
            'reduce_tp_in_mesh_backward',
            'fuse_two_transpose',
            'bypass_two_transpose',
            'fuse_transpose_reshape',
            'swap_reshape_mul',
            'swap_transpose_mul',
            'swap_reshape_exsoftmax13',
            'swap_transpose_exsoftmax13',
            'bypass_two_reshape',
            'reduce_reshape_op_around_split',
        ]
    for step, options in (
        (rknn.config, config),
        (rknn.load_onnx, {'model': source}),
        (rknn.build, {'do_quantization': False}),
    ):
        status = step(**options)
        if status != 0:
            raise RuntimeError(f'RKNN {step.__name__}: код ошибки {status}')
    verify_yolov12_simulator(rknn, source, frame, int(image_size), float(box_limit), float(score_limit))
    status = rknn.export_rknn(export_path=output)
    if status != 0:
        raise RuntimeError(f'RKNN export_rknn: код ошибки {status}')
finally:
    rknn.release()
PYTHON
else
    (
        cd "$(dirname "$CONVERTER")"
        env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV PYTHONNOUSERSITE=1 \
            "$PY" "$CONVERTER" "$TMP/$NAME.onnx" rk3588 fp "$TMP/$NAME.rknn"
    )
fi
[[ -s "$TMP/$NAME.rknn" ]] || { echo 'ERROR: RKNN не создан' >&2; exit 1; }
mv -f -- "$TMP/$NAME.onnx" "$MODEL_DIR/$OUTPUT_NAME.onnx"
mv -f -- "$TMP/$NAME.rknn" "$MODEL_DIR/$OUTPUT_NAME.rknn"
printf 'Готово:\n  %s\n  %s\n' "$MODEL_DIR/$OUTPUT_NAME.onnx" "$MODEL_DIR/$OUTPUT_NAME.rknn"
