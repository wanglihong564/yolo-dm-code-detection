"""
Prepare a YOLO dataset from real camera/phone photos.

The script uses zxing-cpp to locate Data Matrix corners, converts the corners
to YOLO bounding boxes, and writes a single-class dataset named "dm_code".
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import zxingcpp


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_unicode(path: str | Path) -> np.ndarray | None:
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def clean_text(text: str) -> str:
    return text.replace("\x00", "").replace("<NUL>", "").strip()


def point_xy(point) -> tuple[float, float]:
    return float(point.x), float(point.y)


def barcode_points(barcode) -> list[tuple[float, float]]:
    position = barcode.position
    points = [
        point_xy(position.top_left),
        point_xy(position.top_right),
        point_xy(position.bottom_right),
        point_xy(position.bottom_left),
    ]
    return points


def detect_dm_box(image_bgr: np.ndarray) -> tuple[list[float], str] | None:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = zxingcpp.read_barcodes(Image.fromarray(rgb))
    candidates = [result for result in results if str(result.format) == "Data Matrix"]
    if not candidates:
        return None

    # If there are multiple codes, use the largest one as the main target.
    best = max(candidates, key=lambda item: cv2.contourArea(np.array(barcode_points(item), dtype=np.float32)))
    points = np.array(barcode_points(best), dtype=np.float32)
    x1, y1 = points[:, 0].min(), points[:, 1].min()
    x2, y2 = points[:, 0].max(), points[:, 1].max()
    return [float(x1), float(y1), float(x2), float(y2)], clean_text(best.text)


def box_to_yolo(box: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(width - 1.0, x1))
    x2 = max(0.0, min(width - 1.0, x2))
    y1 = max(0.0, min(height - 1.0, y1))
    y2 = max(0.0, min(height - 1.0, y2))
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def write_yaml(output: Path) -> None:
    (output / "data.yaml").write_text(
        """# Real phone/camera Data Matrix dataset
train: images/train
val: images/val

names:
  0: dm_code
""",
        encoding="utf-8",
    )


def prepare_dataset(args: argparse.Namespace) -> None:
    input_dir = Path(args.input)
    output = Path(args.output)
    preview_dir = output / "previews"
    skipped: list[str] = []
    samples: list[tuple[Path, np.ndarray, list[float], str]] = []

    files = [path for path in sorted(input_dir.iterdir()) if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    if not files:
        raise RuntimeError(f"No images found in {input_dir.resolve()}")

    for path in files:
        image = imread_unicode(path)
        if image is None:
            skipped.append(f"{path.name}\tread_failed")
            continue
        detection = detect_dm_box(image)
        if detection is None:
            skipped.append(f"{path.name}\tno_datamatrix")
            continue
        box, text = detection
        samples.append((path, image, box, text))

    if not samples:
        raise RuntimeError("No usable real images were detected by zxing-cpp.")

    random.Random(args.seed).shuffle(samples)
    val_count = max(1, int(round(len(samples) * args.val_ratio))) if len(samples) > 1 else 0
    val_items = samples[:val_count]
    train_items = samples[val_count:]
    if not train_items and val_items:
        train_items, val_items = val_items, []

    for split, items in [("train", train_items), ("val", val_items)]:
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for index, (src_path, image, box, text) in enumerate(items):
            suffix = src_path.suffix.lower()
            stem = f"real_{split}_{index:04d}"
            dst_image = image_dir / f"{stem}{suffix}"
            dst_label = label_dir / f"{stem}.txt"
            shutil.copy2(src_path, dst_image)
            h, w = image.shape[:2]
            dst_label.write_text(box_to_yolo(box, w, h) + "\n", encoding="utf-8")

            if len(list(preview_dir.glob("*.jpg"))) < args.preview_count:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                preview = image.copy()
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 220, 255), max(3, min(w, h) // 350))
                cv2.putText(
                    preview,
                    text or "dm_code",
                    (max(0, x1), max(30, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
                imwrite_unicode(preview_dir / f"{stem}_preview.jpg", preview)

    write_yaml(output)
    (output / "skipped.txt").write_text("\n".join(skipped) + ("\n" if skipped else ""), encoding="utf-8")

    print(f"Input images: {len(files)}")
    print(f"Usable images: {len(samples)}")
    print(f"Skipped images: {len(skipped)}")
    print(f"Train images: {len(train_items)}")
    print(f"Val images: {len(val_items)}")
    print(f"Dataset: {output.resolve()}")
    print(f"Preview images: {preview_dir.resolve()}")
    if skipped:
        print(f"Skipped list: {(output / 'skipped.txt').resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build YOLO real-image dataset from zxing-cpp Data Matrix corners.")
    parser.add_argument("--input", default="real_images", help="Input directory of real photos.")
    parser.add_argument("--output", default="datasets/dm_real", help="Output YOLO dataset directory.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--preview-count", type=int, default=6, help="Number of boxed preview images to save.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic shuffle seed.")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_dataset(parse_args())
