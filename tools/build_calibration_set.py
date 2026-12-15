#!/usr/bin/env python3
"""Build a deterministic, diverse YOLO calibration subset from train only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("person", "rails", "train", "vehicle")


@dataclass
class Record:
    image: Path
    label: Path
    frame: int
    scene: int
    classes: tuple[int, ...]
    class_objects: tuple[int, ...]
    scales: tuple[int, int, int]
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    brightness_bin: str = ""
    dhash: int = 0


def frame_number(path: Path, fallback: int) -> int:
    match = re.search(r"_(\d+)(?:_|\.)", path.name)
    return int(match.group(1)) if match else fallback


def parse_label(path: Path) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, int, int]]:
    objects = [0] * len(CLASS_NAMES)
    scales = [0, 0, 0]
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        values = raw.split()
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected YOLO class x y w h")
        class_id = int(values[0])
        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(f"{path}:{line_number}: invalid class {class_id}")
        area = max(0.0, float(values[3]) * float(values[4]))
        objects[class_id] += 1
        scales[0 if area < 0.01 else 1 if area < 0.10 else 2] += 1
    classes = tuple(index for index, count in enumerate(objects) if count)
    return classes, tuple(objects), tuple(scales)


def describe(record: Record) -> None:
    image = cv2.imread(str(record.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {record.image}")
    thumb = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    record.brightness = float(gray.mean())
    record.contrast = float(gray.std())
    record.saturation = float(hsv[..., 1].mean())
    record.brightness_bin = (
        "dark" if record.brightness < 64 else
        "dim" if record.brightness < 112 else
        "normal" if record.brightness < 176 else "bright"
    )
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    record.dhash = sum(int(value) << index for index, value in enumerate(bits))


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--scene-length", type=int, default=50)
    parser.add_argument("--candidate-factor", type=int, default=20)
    parser.add_argument("--max-per-scene", type=int, default=3)
    args = parser.parse_args()
    if args.count <= 0 or args.scene_length <= 0 or args.candidate_factor < 2:
        parser.error("count/scene-length must be positive and candidate-factor >= 2")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    images = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if len(images) < args.count:
        raise ValueError(f"Requested {args.count}, only {len(images)} training images found")

    records = []
    for fallback, image in enumerate(images, 1):
        label = args.labels / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)
        frame = frame_number(image, fallback)
        classes, objects, scales = parse_label(label)
        records.append(Record(image, label, frame, (frame - 1) // args.scene_length, classes, objects, scales))
    source_class_images = Counter(value for record in records for value in record.classes)
    missing_source = [CLASS_NAMES[index] for index in range(len(CLASS_NAMES)) if not source_class_images[index]]
    if missing_source:
        raise ValueError(f"Training split does not contain classes: {missing_source}")

    rng = random.Random(args.seed)
    ranked = list(records)
    rng.shuffle(ranked)
    target_candidates = min(len(ranked), max(args.count * args.candidate_factor, 2000))
    candidates = []
    seen = set()
    by_class = defaultdict(list)
    by_scene = defaultdict(list)
    for record in ranked:
        by_scene[record.scene].append(record)
        for class_id in record.classes:
            by_class[class_id].append(record)
    # Reserve candidates from every temporal segment and every class before random fill.
    for group in [*by_scene.values(), *by_class.values()]:
        for record in group[: min(4, len(group))]:
            if record.image not in seen:
                candidates.append(record); seen.add(record.image)
    for record in ranked:
        if len(candidates) >= target_candidates:
            break
        if record.image not in seen:
            candidates.append(record); seen.add(record.image)

    for index, record in enumerate(candidates, 1):
        describe(record)
        if index % 250 == 0 or index == len(candidates):
            print(f"Descriptors: {index}/{len(candidates)}", flush=True)

    selected = []
    class_images = Counter()
    scale_images = Counter()
    brightness_images = Counter()
    scene_images = Counter()
    remaining = set(range(len(candidates)))
    jitter = {index: rng.random() for index in remaining}
    while len(selected) < args.count:
        best_index = None
        best_score = -math.inf
        for index in remaining:
            record = candidates[index]
            if scene_images[record.scene] >= args.max_per_scene:
                continue
            same_scene = [item for item in selected if item.scene == record.scene]
            if any(abs(item.frame - record.frame) < 3 or hamming(item.dhash, record.dhash) < 7 for item in same_scene):
                continue
            score = 4.0 / (1 + scene_images[record.scene])
            score += sum(5.0 / (1 + class_images[value]) for value in record.classes)
            score += sum(2.0 / (1 + scale_images[value]) for value, count in enumerate(record.scales) if count)
            score += 3.0 / (1 + brightness_images[record.brightness_bin])
            score += jitter[index] * 1e-3
            if score > best_score:
                best_index, best_score = index, score
        if best_index is None:
            raise RuntimeError(
                f"Could select only {len(selected)} images; increase --max-per-scene or candidate pool"
            )
        record = candidates[best_index]
        remaining.remove(best_index)
        selected.append(record)
        scene_images[record.scene] += 1
        brightness_images[record.brightness_bin] += 1
        for class_id in record.classes:
            class_images[class_id] += 1
        for scale_id, count in enumerate(record.scales):
            if count:
                scale_images[scale_id] += 1
        if len(selected) % 25 == 0:
            print(f"Selected: {len(selected)}/{args.count}", flush=True)

    output_images = args.output / "images"
    missing_selected = [CLASS_NAMES[index] for index in range(len(CLASS_NAMES)) if not class_images[index]]
    if missing_selected:
        raise RuntimeError(f"Selected calibration set misses classes: {missing_selected}")
    output_images.mkdir(parents=True)
    rows = []
    object_totals = Counter()
    for record in sorted(selected, key=lambda value: value.image.name):
        destination = output_images / record.image.name
        shutil.copy2(record.image, destination)
        for class_id, count in enumerate(record.class_objects):
            object_totals[class_id] += count
        rows.append({
            "source_image": str(record.image.resolve()),
            "calibration_path": f"images/{record.image.name}",
            "frame": record.frame,
            "scene_segment": record.scene,
            "classes": ";".join(CLASS_NAMES[value] for value in record.classes),
            "small_objects": record.scales[0],
            "medium_objects": record.scales[1],
            "large_objects": record.scales[2],
            "brightness": f"{record.brightness:.6f}",
            "contrast": f"{record.contrast:.6f}",
            "saturation": f"{record.saturation:.6f}",
            "brightness_bin": record.brightness_bin,
            "sha256": sha256(destination),
        })
    with (args.output / "selected_images.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (args.output / "dataset.txt").write_text(
        "\n".join(row["calibration_path"] for row in rows) + "\n", encoding="utf-8"
    )
    statistics = {
        "selected_images": len(rows),
        "source_images": len(records),
        "candidate_images": len(candidates),
        "class_image_counts": {CLASS_NAMES[key]: class_images[key] for key in range(len(CLASS_NAMES))},
        "class_object_counts": {CLASS_NAMES[key]: object_totals[key] for key in range(len(CLASS_NAMES))},
        "scale_image_counts": {name: scale_images[index] for index, name in enumerate(("small", "medium", "large"))},
        "brightness_image_counts": dict(sorted(brightness_images.items())),
        "scene_segments_represented": len(scene_images),
        "maximum_images_per_scene_segment": max(scene_images.values()),
    }
    manifest = {
        "purpose": "RKNN Toolkit2 post-training INT8 calibration",
        "split": "train",
        "seed": args.seed,
        "requested_count": args.count,
        "scene_proxy": f"contiguous filename index blocks of {args.scene_length} frames",
        "near_duplicate_rule": "within a scene: frame distance < 3 or 64-bit dHash distance < 7",
        "selection": "deterministic greedy coverage of classes, object scales, brightness bins and scene segments",
        "class_names": list(CLASS_NAMES),
        "statistics": statistics,
        "dataset_txt_sha256": sha256(args.output / "dataset.txt"),
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(statistics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
