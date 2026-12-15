#!/usr/bin/env python3
"""Convert the Rockchip YOLOv8 ONNX export to FP16 or calibrated INT8 RKNN."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from rknn.api import RKNN


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_dataset(source: Path, destination: Path) -> tuple[Path, int]:
    lines = []
    for number, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = raw.strip()
        if not value or value.startswith("#"):
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = source.parent / candidate
        candidate = candidate.resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"{source}:{number}: {candidate}")
        lines.append(str(candidate))
    if not lines:
        raise ValueError(f"No calibration inputs in {source}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination, len(lines)


def checked(status: int, operation: str) -> None:
    if status != 0:
        raise RuntimeError(f"RKNN {operation} failed with status {status}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--target", default="rk3588")
    parser.add_argument("--dtype", choices=("fp", "i8"), default="fp")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    args.onnx = args.onnx.resolve()
    args.output = args.output.resolve()
    args.report = args.report.resolve()
    quantized = args.dtype == "i8"
    if quantized and args.dataset is None:
        parser.error("--dataset is required for --dtype i8")

    dataset_path = None
    calibration_count = 0
    if quantized:
        dataset_source = args.dataset.resolve()
        dataset_path, calibration_count = resolve_dataset(
            dataset_source, args.output.parent / "resolved_calibration_dataset.txt"
        )

    config = {
        "mean_values": [[0, 0, 0]],
        "std_values": [[255, 255, 255]],
        "target_platform": args.target,
    }
    if quantized:
        config.update(
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="normal",
            quantized_method="channel",
            quant_img_RGB2BGR=False,
        )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "python": platform.python_version(),
        "rknn_toolkit2": importlib.metadata.version("rknn-toolkit2"),
        "target": args.target,
        "dtype_request": args.dtype,
        "do_quantization": quantized,
        "configuration": config,
        "calibration_dataset": str(args.dataset.resolve()) if args.dataset else None,
        "calibration_count": calibration_count,
        "onnx": {"path": str(args.onnx), "sha256": sha256(args.onnx)},
    }
    rknn = RKNN(verbose=True)
    try:
        checked(rknn.config(**config), "config")
        checked(rknn.load_onnx(model=str(args.onnx)), "load_onnx")
        checked(
            rknn.build(
                do_quantization=quantized,
                dataset=str(dataset_path) if dataset_path else None,
            ),
            "build",
        )
        checked(rknn.export_rknn(str(args.output)), "export_rknn")
    finally:
        rknn.release()
        if dataset_path and dataset_path.exists():
            dataset_path.unlink()
    report["rknn"] = {
        "path": str(args.output),
        "size_bytes": args.output.stat().st_size,
        "sha256": sha256(args.output),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
