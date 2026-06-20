"""
Train a YOLO11 detector for Data Matrix localization.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11n on a Data Matrix dataset.")
    parser.add_argument("--data", default="datasets/dm_synth/data.yaml", help="Path to YOLO data.yaml.")
    parser.add_argument("--model", default="yolo11n.pt", help="Base model checkpoint.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for Ultralytics auto batch.")
    parser.add_argument("--device", default=None, help="Device, for example 0, cpu, or cuda:0.")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers. 0 is safest on Windows.")
    parser.add_argument("--project", default="runs/dm", help="Ultralytics project output directory.")
    parser.add_argument("--name", default="train", help="Ultralytics run name.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}. "
            "Run: python scripts/generate_dm_dataset.py --output datasets/dm_synth"
        )

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "exist_ok": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    best_path = Path(args.project) / args.name / "weights" / "best.pt"
    print()
    print("Training finished.")
    print(f"Best model expected at: {best_path.resolve()}")
    print(f"Ultralytics result object: {results}")


if __name__ == "__main__":
    main()
