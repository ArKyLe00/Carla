"""Prepare YOLO labels from dataset/YoloTrainer CSVs and train YOLOv8 on obstacles."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import defaultdict
from pathlib import Path

import cv2


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset" / "YoloTrainer"
DEFAULT_BASE_WEIGHTS = REPO_ROOT / "CARLA" / "EdgeNodeCar" / "CAR" / "yolov8n.pt"
DEFAULT_OUTPUT_WEIGHTS = REPO_ROOT / "CARLA" / "EdgeNodeCar" / "CAR" / "yolov8_obstacles.pt"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"

# YoloTrainer CSV uses 1-indexed class IDs.
CLASS_NAMES = {
    0: "car",
    1: "truck",
    2: "pedestrian",
    3: "bicyclist",
    4: "traffic_light",
}


def _load_split_annotations(csv_path: Path) -> dict[str, list[tuple[int, float, float, float, float]]]:
    grouped: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = row["frame"].strip()
            class_id = int(row["class_id"]) - 1
            if class_id not in CLASS_NAMES:
                continue
            xmin = float(row["xmin"])
            xmax = float(row["xmax"])
            ymin = float(row["ymin"])
            ymax = float(row["ymax"])
            if xmax <= xmin or ymax <= ymin:
                continue
            grouped[frame].append((class_id, xmin, xmax, ymin, ymax))
    return grouped


def prepare_yolo_dataset(dataset_dir: Path, force: bool = False) -> Path:
    """Convert labels_train.csv and labels_val.csv into YOLO txt labels + data.yaml."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    data_yaml = dataset_dir / "data.yaml"
    train_txt = dataset_dir / "train.txt"
    val_txt = dataset_dir / "val.txt"

    if not force and data_yaml.is_file() and train_txt.is_file() and val_txt.is_file() and labels_dir.is_dir():
        return data_yaml

    labels_dir.mkdir(parents=True, exist_ok=True)
    size_cache: dict[tuple[int, int], tuple[int, int]] = {}
    default_size: tuple[int, int] | None = None

    def get_image_size(image_path: Path) -> tuple[int, int]:
        nonlocal default_size
        if default_size is not None:
            return default_size
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        h, w = image.shape[:2]
        default_size = (w, h)
        size_cache[(w, h)] = (w, h)
        return w, h

    for split_name, csv_name, list_path in (
        ("train", "labels_train.csv", train_txt),
        ("val", "labels_val.csv", val_txt),
    ):
        csv_path = dataset_dir / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")
        grouped = _load_split_annotations(csv_path)
        image_lines: list[str] = []
        for frame, boxes in grouped.items():
            image_path = images_dir / frame
            if not image_path.is_file():
                continue
            w, h = get_image_size(image_path)
            label_path = labels_dir / f"{image_path.stem}.txt"
            lines = []
            for cls_id, xmin, xmax, ymin, ymax in boxes:
                xc = max(0.0, min(1.0, ((xmin + xmax) * 0.5) / w))
                yc = max(0.0, min(1.0, ((ymin + ymax) * 0.5) / h))
                bw = max(0.0, min(1.0, (xmax - xmin) / w))
                bh = max(0.0, min(1.0, (ymax - ymin) / h))
                if bw <= 0.0 or bh <= 0.0:
                    continue
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            image_lines.append(str(image_path.resolve()))
        list_path.write_text("\n".join(image_lines) + "\n", encoding="utf-8")
        print(f"[prepare] {split_name}: wrote {len(image_lines)} image entries")

    names_block = "\n".join(f"  {idx}: {name}" for idx, name in sorted(CLASS_NAMES.items()))
    data_yaml.write_text(
        f"path: {dataset_dir.resolve().as_posix()}\n"
        f"train: {train_txt.resolve().as_posix()}\n"
        f"val: {val_txt.resolve().as_posix()}\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )
    return data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_BASE_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", default="ram", choices=("ram", "disk", "false"))
    parser.add_argument("--name", default="yolo_obstacles")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault(
        "YOLO_CONFIG_DIR",
        str((Path(__file__).resolve().parent / ".ultralytics").resolve()),
    )
    data_yaml = prepare_yolo_dataset(args.dataset_dir, force=args.force_prepare)
    if args.prepare_only:
        print(f"[prepare] Dataset ready at {data_yaml}")
        return 0

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    cache_arg: bool | str = False if args.cache == "false" else args.cache
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        cache=cache_arg,
        project=str(DEFAULT_RUNS_DIR),
        name=args.name,
        exist_ok=True,
        verbose=True,
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, args.output)
    print(f"[train] Saved best obstacle weights to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
