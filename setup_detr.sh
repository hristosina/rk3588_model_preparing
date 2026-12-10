#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SYSTEM_PYTHON=/usr/bin/python3.10
RTDETR_COMMIT=0e359ab8821311d31108c3956111bf261a556056
RTDETR_REPO="$ROOT/rtdetr_upstream"
RKNN_COMMIT=2c723177a94fac65cbc036d722907ddbc91980cf
RKNN_PACKAGES=rknn-toolkit2/packages/x86_64
RKNN_WHEEL=rknn_toolkit2-2.5.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

usage() {
    echo "Использование: $0 [rtdetr_r18|rtdetrv2_s|rfdetr_nano]"
}

case "${1-}" in
    -h|--help) usage; exit 0 ;;
    ''|rtdetr_r18|rtdetrv2_s|rfdetr_nano) ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }
(( EUID != 0 )) || { echo 'ERROR: запустите скрипт без sudo' >&2; exit 1; }
[[ "$(uname -m)" == x86_64 && -x "$SYSTEM_PYTHON" ]] || {
    echo 'ERROR: требуется Ubuntu x86-64 с python3.10 и python3.10-venv' >&2
    exit 1
}

prepare_rtdetr() {
    if [[ ! -e "$RTDETR_REPO" ]]; then
        git clone https://github.com/lyuwenyu/RT-DETR.git "$RTDETR_REPO"
    fi
    [[ -d "$RTDETR_REPO/.git" ]] || { echo "ERROR: $RTDETR_REPO не является клоном RT-DETR" >&2; exit 1; }
    if [[ "$(git -C "$RTDETR_REPO" rev-parse HEAD)" != "$RTDETR_COMMIT" ]]; then
        [[ -z "$(git -C "$RTDETR_REPO" status --porcelain --untracked-files=no)" ]] || {
            echo "ERROR: сохраните изменения в $RTDETR_REPO перед переключением ревизии" >&2
            exit 1
        }
        if ! git -C "$RTDETR_REPO" cat-file -e "${RTDETR_COMMIT}^{commit}" 2>/dev/null; then
            git -C "$RTDETR_REPO" fetch origin "$RTDETR_COMMIT"
        fi
        git -C "$RTDETR_REPO" checkout --detach "$RTDETR_COMMIT"
    fi
    echo "OK: RT-DETR @ $RTDETR_COMMIT"
}

setup_env() {
    local model="$1" torch_version="$2" vision_version="$3" source_dir="$4"
    shift 4
    local venv="$ROOT/$model/.venv"
    local py=(env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV PYTHONNOUSERSITE=1 "$venv/bin/python")
    local wheel="$ROOT/rknn-toolkit2/$RKNN_PACKAGES/$RKNN_WHEEL"
    if [[ ! -f "$wheel" ]]; then
        wheel="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/$RKNN_COMMIT/$RKNN_PACKAGES/$RKNN_WHEEL"
    fi

    echo "==> Настройка $model"
    if [[ ! -e "$venv" ]]; then
        env -u PYTHONPATH -u PYTHONHOME "$SYSTEM_PYTHON" -m venv "$venv"
    fi
    "${py[@]}" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Требуется Python 3.10"'
    "${py[@]}" -m pip install 'pip==24.3.1' 'setuptools==80.9.0' 'wheel==0.45.1'
    "${py[@]}" -m pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==$torch_version+cpu" "torchvision==$vision_version+cpu"
    "${py[@]}" -m pip install -r "$ROOT/detr/requirements.txt" \
        "torch==$torch_version+cpu" "torchvision==$vision_version+cpu" "$wheel" "$@"
    "${py[@]}" -m pip check
    "${py[@]}" - "$source_dir" <<'PYTHON'
from importlib.metadata import version
import sys

from rknn.api import RKNN

assert version("rknn-toolkit2") == "2.5.0"
if sys.argv[1]:
    sys.path.insert(0, sys.argv[1])
    from src.core import YAMLConfig
else:
    from rfdetr import RFDETRNano
    from rfdetr.deploy.export import export_onnx

for package in ("torch", "torchvision", "onnx", "rknn-toolkit2"):
    print(f"{package} {version(package)}")
PYTHON
    echo "OK: $venv"
}

selected="${1-}"
if [[ "$selected" != rfdetr_nano ]]; then
    prepare_rtdetr
fi
if [[ -z "$selected" || "$selected" == rtdetr_r18 ]]; then
    setup_env rtdetr_r18 2.0.1 0.15.2 "$RTDETR_REPO/rtdetr_pytorch" \
        'pycocotools==2.0.10' 'transformers==4.45.2'
fi
if [[ -z "$selected" || "$selected" == rtdetrv2_s ]]; then
    setup_env rtdetrv2_s 2.4.0 0.19.0 "$RTDETR_REPO/rtdetrv2_pytorch" \
        'faster-coco-eval==1.6.7' 'tensorboard==2.19.0'
fi
if [[ -z "$selected" || "$selected" == rfdetr_nano ]]; then
    setup_env rfdetr_nano 2.4.0 0.19.0 '' \
        'rfdetr[onnxexport]==1.3.0' 'transformers==4.51.3' \
        'peft==0.15.2' 'accelerate==1.6.0'
fi
