"""
Verify the detector + ROI preprocessing + Data Matrix decoder pipeline on one image.

Example:
    python scripts/verify_demo_pipeline.py --image samples/dm_demo_2026_001.png --model runs/dm/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

from ultralytics import YOLO

from demo_dm_yolo import imread_unicode, imwrite_unicode, process_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the DM demo pipeline on a still image.")
    parser.add_argument("--image", default="samples/dm_demo_2026_001.png", help="Input image path.")
    parser.add_argument("--model", default="runs/dm/train/weights/best.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.1, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--decode-all", action="store_true", help="Decode all boxes instead of only the best one.")
    parser.add_argument("--output", default="outputs/verification_result.jpg", help="Annotated output image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    model_path = Path(args.model)

    image = imread_unicode(image_path)
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path.resolve()}")
    if not model_path.exists():
        raise RuntimeError(f"Cannot find model: {model_path.resolve()}")

    model = YOLO(str(model_path))
    annotated, decoded = process_frame(
        image,
        model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        decode_all=args.decode_all,
        roi_pad_ratio=0.4,
        full_frame_fallback=True,
        last_decoded="",
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(output_path, annotated)

    print(f"Image: {image_path.resolve()}")
    print(f"Model: {model_path.resolve()}")
    print(f"Decoded: {decoded if decoded else 'None'}")
    print(f"Annotated output: {output_path.resolve()}")


if __name__ == "__main__":
    main()
