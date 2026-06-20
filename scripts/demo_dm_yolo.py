"""
Capture-once Data Matrix detection and decoding demo.

Usage:
    python scripts/demo_dm_yolo.py --source 0 --model runs/dm/train/weights/best.pt

Keys in camera preview:
    Space / C   capture and decode
    Q / Esc     quit
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

try:
    import zxingcpp
except ImportError:
    zxingcpp = None

try:
    from pylibdmtx.pylibdmtx import decode as dmtx_decode
except ImportError:
    dmtx_decode = None


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SCREENSHOT_DIR = PROJECT_ROOT / "outputs" / "screenshots"
DECODED_LOG = PROJECT_ROOT / "outputs" / "decoded_log.txt"
CAPTURE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "captures"


def imread_unicode(path: str | Path) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    path.write_bytes(encoded.tobytes())


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def to_pil_image(image: np.ndarray) -> Image.Image:
    if image.ndim == 2:
        return Image.fromarray(image)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def clean_decoded_text(text: str) -> str:
    return text.replace("\x00", "").replace("<NUL>", "").strip()


def parse_source(source: str) -> int | str:
    if source.isdigit():
        return int(source)
    return source


def is_image_source(source: int | str) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in IMAGE_SUFFIXES


def preprocess_roi(roi_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if roi_bgr.size == 0:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    filtered = cv2.bilateralFilter(enhanced, d=7, sigmaColor=50, sigmaSpace=50)
    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    inverted = cv2.bitwise_not(binary)

    return [
        ("original", roi_bgr),
        ("gray", gray),
        ("enhanced", enhanced),
        ("filtered", filtered),
        ("binary", binary),
        ("inverted", inverted),
    ]


def decode_datamatrix(roi_bgr: np.ndarray) -> tuple[str, str]:
    if zxingcpp is not None:
        candidates = [("zxing-original", roi_bgr)]
        candidates.extend((f"zxing-{name}", image) for name, image in preprocess_roi(roi_bgr))
        for name, candidate in candidates:
            try:
                image = to_pil_image(candidate)
                results = zxingcpp.read_barcodes(image)
            except Exception:
                continue
            for result in results:
                if str(result.format) != "Data Matrix":
                    continue
                text = clean_decoded_text(result.text)
                if text:
                    return text, name

    if dmtx_decode is None:
        return "", ""

    for name, candidate in preprocess_roi(roi_bgr):
        try:
            results = dmtx_decode(to_pil_image(candidate), timeout=80)
        except TypeError:
            # Older pylibdmtx versions do not support timeout.
            results = dmtx_decode(to_pil_image(candidate))
        except Exception:
            continue

        if results:
            try:
                text = clean_decoded_text(results[0].data.decode("utf-8", errors="replace"))
            except Exception:
                text = clean_decoded_text(str(results[0].data))
            return text, name
    return "", ""


def add_decoded_text(decoded_texts: list[str], decoded: str) -> None:
    if decoded and decoded not in decoded_texts:
        decoded_texts.append(decoded)


def expand_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int, ratio: float) -> tuple[int, int, int, int]:
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(box_w * ratio)
    pad_y = int(box_h * ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width - 1, x2 + pad_x),
        min(height - 1, y2 + pad_y),
    )


def draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y_top = max(0, y - th - baseline - 6)
    cv2.rectangle(frame, (x, y_top), (min(frame.shape[1] - 1, x + tw + 8), y_top + th + baseline + 6), color, -1)
    cv2.putText(frame, text, (x + 4, y_top + th + 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_status_bar(frame: np.ndarray, message: str = "") -> None:
    height, width = frame.shape[:2]
    text = "Q quit | S screenshot | Put a Data Matrix code in front of the camera"
    if message:
        text = f"{message} | {text}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    bar_height = th + baseline + 14
    y1 = max(0, height - bar_height)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y1), (width, height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(
        frame,
        text[: max(20, int(width / 9))],
        (10, height - baseline - 7),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_preview_overlay(frame: np.ndarray, message: str) -> None:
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


def draw_decoded_panel(frame: np.ndarray, decoded_texts: list[str], last_decoded: str = "") -> None:
    if decoded_texts:
        text = "Decoded: " + " | ".join(decoded_texts)
        color = (0, 120, 0)
    elif last_decoded:
        text = "Last decoded: " + last_decoded
        color = (70, 95, 0)
    else:
        text = "Decoded: waiting...  Yellow box = detected, not decoded yet"
        color = (80, 80, 20)

    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    panel_height = th + baseline + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), color, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.putText(
        frame,
        text[: max(24, int(width / 8))],
        (12, th + 9),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def append_decoded_log(decoded_texts: list[str]) -> None:
    if not decoded_texts:
        return
    DECODED_LOG.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with DECODED_LOG.open("a", encoding="utf-8") as file:
        for text in decoded_texts:
            file.write(f"{timestamp}\t{text}\n")


def iter_detections(result, conf_threshold: float) -> Iterable[tuple[int, int, int, int, float]]:
    boxes = result.boxes
    if boxes is None:
        return []

    detections: list[tuple[int, int, int, int, float]] = []
    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
        detections.append((x1, y1, x2, y2, conf))

    detections.sort(key=lambda item: item[4], reverse=True)
    return detections


def decode_from_box(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    roi_pad_ratio: float,
) -> tuple[str, str, tuple[int, int, int, int]]:
    x1, y1, x2, y2 = box
    ratios = []
    for ratio in (roi_pad_ratio, 0.6, 0.8, 1.0, 1.25):
        if ratio not in ratios:
            ratios.append(ratio)

    display_box = (x1, y1, x2, y2)
    for ratio in ratios:
        expanded = expand_box(x1, y1, x2, y2, width, height, ratio=ratio)
        ex1, ey1, ex2, ey2 = expanded
        decoded, method = decode_datamatrix(frame[ey1:ey2, ex1:ex2])
        if decoded:
            return decoded, f"{method}, pad={ratio:g}", display_box

    return "", "", display_box


def process_frame(
    frame: np.ndarray,
    model: YOLO,
    conf_threshold: float,
    imgsz: int,
    decode_all: bool,
    roi_pad_ratio: float,
    full_frame_fallback: bool,
    last_decoded: str = "",
) -> tuple[np.ndarray, list[str]]:
    annotated = frame.copy()
    height, width = frame.shape[:2]
    results = model.predict(frame, imgsz=imgsz, conf=conf_threshold, verbose=False)
    decoded_texts: list[str] = []

    for index, (x1, y1, x2, y2, conf) in enumerate(iter_detections(results[0], conf_threshold)):
        decoded, method, expanded_box = decode_from_box(frame, (x1, y1, x2, y2), width, height, roi_pad_ratio)
        x1, y1, x2, y2 = expanded_box
        if decoded:
            add_decoded_text(decoded_texts, decoded)

        color = (0, 180, 0) if decoded else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"DM {conf:.2f}"
        if decoded:
            label += f" | {decoded[:42]}"
            if method:
                label += f" ({method})"
        else:
            label += " | decoding..."
        draw_label(annotated, label, x1, y1, color)

        if not decode_all and index == 0:
            break

    if full_frame_fallback and not decoded_texts:
        decoded, method = decode_datamatrix(frame)
        if decoded:
            add_decoded_text(decoded_texts, decoded)
            draw_label(annotated, f"Full frame decoded | {decoded[:42]} ({method})", 16, 66, (0, 130, 0))

    if not decoded_texts:
        cv2.putText(
            annotated,
            "No decoded Data Matrix yet",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    draw_decoded_panel(annotated, decoded_texts, last_decoded)
    return annotated, decoded_texts


def open_capture(source: int | str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if isinstance(source, int) else 0)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open source: {source}. "
            "If this is a camera, try --source 1, close other camera apps, and check Windows privacy settings."
        )
    return cap


def write_capture_result(
    decoded_texts: list[str],
    raw_path: Path,
    annotated_path: Path,
    detection_count: int,
    best_conf: float | None,
) -> Path:
    CAPTURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = CAPTURE_OUTPUT_DIR / "latest_result.txt"
    lines = [
        f"time: {time.strftime('%Y%m%d_%H%M%S')}",
        f"raw_image: {display_path(raw_path)}",
        f"annotated_image: {display_path(annotated_path)}",
        f"detections: {detection_count}",
        f"best_confidence: {best_conf:.3f}" if best_conf is not None else "best_confidence: <none>",
        "decoded:",
        *(decoded_texts if decoded_texts else ["<not decoded>"]),
        "",
        "note:",
        (
            "OK"
            if decoded_texts
            else "Detected a candidate region but zxing-cpp could not decode it."
            if detection_count
            else "No YOLO detection found."
        ),
        "",
    ]
    result_path.write_text("\n".join(lines), encoding="utf-8")
    return result_path


def decode_and_save_frame(frame: np.ndarray, model: YOLO, args: argparse.Namespace) -> tuple[list[str], Path, Path, Path]:
    if frame is None or frame.size == 0:
        raise RuntimeError("Cannot decode an empty frame.")

    CAPTURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = CAPTURE_OUTPUT_DIR / "latest_raw.jpg"
    annotated_path = CAPTURE_OUTPUT_DIR / "latest_annotated.jpg"

    imwrite_unicode(raw_path, frame)
    predictions = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
    detections = list(iter_detections(predictions, args.conf))
    best_conf = detections[0][4] if detections else None

    annotated, decoded_texts = process_frame(
        frame,
        model,
        args.conf,
        args.imgsz,
        args.decode_all,
        args.roi_pad,
        not args.no_full_frame_fallback,
    )
    imwrite_unicode(annotated_path, annotated)
    result_path = write_capture_result(decoded_texts, raw_path, annotated_path, len(detections), best_conf)
    return decoded_texts, raw_path, annotated_path, result_path


def run_image(source: str, model: YOLO, args: argparse.Namespace) -> None:
    image = imread_unicode(source)
    if image is None:
        raise RuntimeError(f"Cannot read image: {source}")

    decoded_texts, raw_path, annotated_path, result_path = decode_and_save_frame(image, model, args)
    annotated = imread_unicode(annotated_path)
    if annotated is None:
        raise RuntimeError(f"Cannot read annotated image: {annotated_path}")
    draw_status_bar(annotated, "Press any key to close")
    print("Decoded:", decoded_texts if decoded_texts else "None")
    print(f"Raw image: {raw_path.resolve()}")
    print(f"Annotated image: {annotated_path.resolve()}")
    print(f"Result file: {result_path.resolve()}")
    cv2.imshow(args.window_name, annotated)
    print("Press any key in the image window to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(source: int | str, model: YOLO, args: argparse.Namespace) -> None:
    cap = open_capture(source)
    print("Capture demo is running.")
    print("Click the OpenCV window, then press Space or C to capture and decode. Press Q or Esc to quit.")
    print(f"Results will be saved to: {CAPTURE_OUTPUT_DIR.resolve()}")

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
                decoded_texts, raw_path, annotated_path, result_path = decode_and_save_frame(frame, model, args)
                append_decoded_log(decoded_texts)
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
    parser.add_argument("--source", default="0", help="Camera index, image path, or video path.")
    parser.add_argument("--model", default="runs/dm/train/weights/best.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--roi-pad", type=float, default=0.8, help="Expand YOLO boxes before decoding. Larger is safer.")
    parser.add_argument("--no-full-frame-fallback", action="store_true", help="Do not try decoding the full frame.")
    parser.add_argument("--decode-all", action="store_true", help="Decode every detection instead of only the best one.")
    parser.add_argument("--window-name", default="DM Capture Preview", help="OpenCV preview window name.")
    parser.add_argument("--result-window-name", default="DM Capture Result", help="OpenCV result window name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Train first with: python scripts/train_dm_yolo.py --data datasets/dm_synth/data.yaml --model yolo11n.pt"
        )

    model = YOLO(str(model_path))
    source = parse_source(args.source)

    if is_image_source(source):
        run_image(str(source), model, args)
    else:
        run_video(source, model, args)


if __name__ == "__main__":
    main()
