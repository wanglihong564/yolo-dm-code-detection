"""
Capture one camera frame, then run YOLO detection and Data Matrix decoding.

Usage:
    python scripts/capture_then_decode.py --source 0 --model runs/dm/train/weights/best.pt

Keys in preview window:
    Space / C   capture and decode
    Q / Esc     quit
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import cv2
from ultralytics import YOLO

try:
    from demo_dm_yolo import (
        decode_from_box,
        imread_unicode,
        imwrite_unicode,
        iter_detections,
        open_capture,
        parse_source,
        process_frame,
    )
except ModuleNotFoundError:
    from scripts.demo_dm_yolo import (
        decode_from_box,
        imread_unicode,
        imwrite_unicode,
        iter_detections,
        open_capture,
        parse_source,
        process_frame,
    )


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "captures"


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def draw_preview_overlay(frame, message: str) -> None:
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 72), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(
        frame,
        message,
        (16, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def save_candidate_debug_images(frame, detections, timestamp: str, roi_pad: float) -> list[Path]:
    paths: list[Path] = []
    height, width = frame.shape[:2]
    for index, (x1, y1, x2, y2, conf) in enumerate(detections[:3], start=1):
        _decoded, _method, (ex1, ey1, ex2, ey2) = decode_from_box(frame, (x1, y1, x2, y2), width, height, roi_pad)
        crop = frame[ey1:ey2, ex1:ex2]
        if crop.size == 0:
            continue
        crop_path = OUTPUT_DIR / f"capture_{timestamp}_candidate_{index}_conf_{conf:.2f}.jpg"
        imwrite_unicode(crop_path, crop)
        paths.append(crop_path)
    return paths


def write_result_files(
    timestamp: str,
    decoded_texts: list[str],
    raw_path: Path,
    annotated_path: Path,
    detection_count: int,
    best_conf: float | None,
    candidate_paths: list[Path],
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / "latest_result.txt"
    candidate_lines = [display_path(path) for path in candidate_paths] if candidate_paths else ["<none>"]
    lines = [
        f"time: {timestamp}",
        f"raw_image: {display_path(raw_path)}",
        f"annotated_image: {display_path(annotated_path)}",
        f"detections: {detection_count}",
        f"best_confidence: {best_conf:.3f}" if best_conf is not None else "best_confidence: <none>",
    ]
    if candidate_paths:
        lines.extend(["candidate_crops:", *candidate_lines])
    lines.extend(
        [
            "decoded:",
            *(decoded_texts if decoded_texts else ["<not decoded>"]),
            "",
            "note:",
            (
                "Detected a candidate region but zxing-cpp could not decode it. "
                "Keep the code sharp, avoid reflection, and make the full white border visible."
                if detection_count and not decoded_texts
                else "OK" if decoded_texts else "No YOLO detection found."
            ),
            "",
        ]
    )
    text = "\n".join(lines)
    result_path.write_text(text, encoding="utf-8")
    return result_path


def decode_and_save(frame, model: YOLO, args: argparse.Namespace) -> tuple[list[str], Path, Path, Path]:
    if frame is None or frame.size == 0:
        raise RuntimeError("Cannot decode an empty frame.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = OUTPUT_DIR / "latest_raw.jpg"
    annotated_path = OUTPUT_DIR / "latest_annotated.jpg"

    imwrite_unicode(raw_path, frame)
    predictions = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
    detections = list(iter_detections(predictions, args.conf))
    best_conf = detections[0][4] if detections else None
    candidate_paths = (
        save_candidate_debug_images(frame, detections, timestamp, args.roi_pad) if args.debug_save_candidates else []
    )

    annotated, decoded_texts = process_frame(
        frame,
        model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        decode_all=args.decode_all,
        roi_pad_ratio=args.roi_pad,
        full_frame_fallback=not args.no_full_frame_fallback,
    )
    imwrite_unicode(annotated_path, annotated)
    result_path = write_result_files(
        timestamp,
        decoded_texts,
        raw_path,
        annotated_path,
        len(detections),
        best_conf,
        candidate_paths,
    )
    return decoded_texts, raw_path, annotated_path, result_path


def run_camera(model: YOLO, args: argparse.Namespace) -> None:
    source = parse_source(args.source)
    cap = open_capture(source)

    print("Preview is running.")
    print("Click the preview window, then press Space or C to capture and decode. Press Q or Esc to quit.")
    print(f"Results will be saved to: {OUTPUT_DIR.resolve()}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed.")

            preview = frame.copy()
            draw_preview_overlay(preview, "Space/C: capture + decode    Q/Esc: quit")
            cv2.imshow(args.window_name, preview)
            key = cv2.waitKeyEx(1)

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (32, ord("c"), ord("C")):
                print("Captured frame. Running YOLO detection and Data Matrix decoding...")
                decoded_texts, raw_path, annotated_path, result_path = decode_and_save(frame, model, args)
                print(f"Raw image: {raw_path.resolve()}")
                print(f"Annotated image: {annotated_path.resolve()}")
                print(f"Result file: {result_path.resolve()}")
                print("Decoded:", decoded_texts if decoded_texts else "None")

                annotated = imread_unicode(annotated_path)
                if annotated is not None:
                    cv2.imshow(args.result_window_name, annotated)
                    print("Result window opened. Press any key there to return to preview.")
                    cv2.waitKey(0)
                    cv2.destroyWindow(args.result_window_name)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture one frame, then detect and decode Data Matrix codes.")
    parser.add_argument("--source", default="0", help="Camera index.")
    parser.add_argument("--model", default="runs/dm/train/weights/best.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.1, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--roi-pad", type=float, default=0.8, help="Expand YOLO boxes before decoding.")
    parser.add_argument("--decode-all", action="store_true", help="Decode every detection instead of only the best one.")
    parser.add_argument("--no-full-frame-fallback", action="store_true", help="Do not try decoding the full frame.")
    parser.add_argument("--debug-save-candidates", action="store_true", help="Save candidate crop debug images.")
    parser.add_argument("--window-name", default="DM Capture Preview", help="Preview window name.")
    parser.add_argument("--result-window-name", default="DM Capture Result", help="Result window name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    run_camera(model, args)


if __name__ == "__main__":
    main()
