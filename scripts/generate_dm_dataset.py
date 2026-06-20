"""
Generate a synthetic Data Matrix dataset in YOLO format.

The generated dataset is meant for course demos: it creates many simple
Data Matrix samples with randomized placement, contrast, rotation, blur,
noise, and perspective-like distortion.
"""

from __future__ import annotations

import argparse
import random
import string
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pylibdmtx.pylibdmtx import encode
from tqdm import tqdm


CLASS_NAME = "dm_code"


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    path.write_bytes(encoded.tobytes())


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def clip(self, width: int, height: int) -> "BBox":
        return BBox(
            x1=max(0.0, min(float(width - 1), self.x1)),
            y1=max(0.0, min(float(height - 1), self.y1)),
            x2=max(0.0, min(float(width - 1), self.x2)),
            y2=max(0.0, min(float(height - 1), self.y2)),
        )

    def to_yolo(self, width: int, height: int) -> str:
        x_center = ((self.x1 + self.x2) / 2.0) / width
        y_center = ((self.y1 + self.y2) / 2.0) / height
        box_width = (self.x2 - self.x1) / width
        box_height = (self.y2 - self.y1) / height
        return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def random_payload(index: int) -> str:
    alphabet = string.ascii_uppercase + string.digits
    suffix = "".join(random.choices(alphabet, k=random.randint(8, 24)))
    return f"DM-{index:06d}-{suffix}"


def make_datamatrix(payload: str, scale: int) -> Image.Image:
    encoded = encode(payload.encode("utf-8"))
    dm = Image.frombytes("RGB", (encoded.width, encoded.height), encoded.pixels)
    dm = dm.convert("L")

    # Crop pylibdmtx's quiet white border a little, then add our own border.
    arr = np.array(dm)
    dark = np.where(arr < 220)
    if dark[0].size and dark[1].size:
        y1, y2 = int(dark[0].min()), int(dark[0].max())
        x1, x2 = int(dark[1].min()), int(dark[1].max())
        dm = dm.crop((x1, y1, x2 + 1, y2 + 1))

    dm = dm.resize((dm.width * scale, dm.height * scale), Image.Resampling.NEAREST)
    border = max(6, scale * 3)
    bordered = Image.new("L", (dm.width + border * 2, dm.height + border * 2), 255)
    bordered.paste(dm, (border, border))
    return bordered.convert("RGB")


def make_background(size: int) -> np.ndarray:
    base_value = random.randint(175, 245)
    background = np.full((size, size, 3), base_value, dtype=np.uint8)

    # Gentle gradients and low-amplitude texture simulate desks, paper, screens.
    x_grad = np.linspace(random.randint(-25, 10), random.randint(10, 35), size)
    y_grad = np.linspace(random.randint(-20, 15), random.randint(5, 30), size)
    gradient = x_grad[None, :] + y_grad[:, None]
    noise = np.random.normal(0, random.uniform(2.0, 8.0), (size, size))
    texture = gradient + noise

    for channel in range(3):
        background[:, :, channel] = np.clip(
            background[:, :, channel].astype(np.float32) + texture,
            0,
            255,
        )

    # Add a few subtle rectangular regions so the detector sees non-code clutter.
    for _ in range(random.randint(1, 5)):
        color = random.randint(150, 245)
        x1 = random.randint(0, size - 40)
        y1 = random.randint(0, size - 40)
        x2 = min(size, x1 + random.randint(30, 180))
        y2 = min(size, y1 + random.randint(20, 140))
        cv2.rectangle(background, (x1, y1), (x2, y2), (color, color, color), -1)

    return background


def rotate_code(code: Image.Image, angle: float) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(code)
    height, width = arr.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        arr,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    alpha = np.full((height, width), 255, dtype=np.uint8)
    alpha = cv2.warpAffine(
        alpha,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, alpha


def apply_mild_perspective(code: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = code.shape[:2]
    max_shift = max(2, int(min(width, height) * 0.05))
    src = np.float32(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ]
    )
    dst = src + np.float32(
        [
            [random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)],
            [random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)],
            [random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)],
            [random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped_code = cv2.warpPerspective(
        code,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    warped_alpha = cv2.warpPerspective(
        alpha,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped_code, warped_alpha


def paste_with_alpha(background: np.ndarray, foreground: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    height, width = foreground.shape[:2]
    roi = background[y : y + height, x : x + width]
    alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
    blended = foreground.astype(np.float32) * alpha_f + roi.astype(np.float32) * (1.0 - alpha_f)
    background[y : y + height, x : x + width] = np.clip(blended, 0, 255).astype(np.uint8)


def degrade_image(image: np.ndarray) -> np.ndarray:
    output = image.astype(np.float32)
    contrast = random.uniform(0.75, 1.25)
    brightness = random.uniform(-20, 20)
    output = output * contrast + brightness

    if random.random() < 0.55:
        kernel = random.choice([3, 5])
        output = cv2.GaussianBlur(output, (kernel, kernel), 0)

    if random.random() < 0.35:
        noise = np.random.normal(0, random.uniform(3, 12), output.shape)
        output += noise

    output = np.clip(output, 0, 255).astype(np.uint8)

    if random.random() < 0.2:
        quality = random.randint(70, 95)
        ok, encoded = cv2.imencode(".jpg", output, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            output = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return output


def create_sample(index: int, image_size: int) -> tuple[np.ndarray, BBox]:
    payload = random_payload(index)
    scale = random.randint(4, 10)
    code = make_datamatrix(payload, scale)
    max_side = int(image_size * random.uniform(0.25, 0.52))
    if max(code.width, code.height) > max_side:
        ratio = max_side / max(code.width, code.height)
        new_size = (max(24, int(code.width * ratio)), max(24, int(code.height * ratio)))
        code = code.resize(new_size, Image.Resampling.NEAREST)

    code_arr, alpha = rotate_code(code, random.uniform(-35.0, 35.0))
    if random.random() < 0.5:
        code_arr, alpha = apply_mild_perspective(code_arr, alpha)

    h, w = code_arr.shape[:2]
    if h >= image_size or w >= image_size:
        shrink = min((image_size - 16) / h, (image_size - 16) / w)
        new_w = max(20, int(w * shrink))
        new_h = max(20, int(h * shrink))
        code_arr = cv2.resize(code_arr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        h, w = code_arr.shape[:2]

    background = make_background(image_size)
    x = random.randint(4, max(4, image_size - w - 4))
    y = random.randint(4, max(4, image_size - h - 4))
    paste_with_alpha(background, code_arr, alpha, x, y)

    ys, xs = np.where(alpha > 0)
    bbox = BBox(x + float(xs.min()), y + float(ys.min()), x + float(xs.max()), y + float(ys.max()))
    bbox = bbox.clip(image_size, image_size)

    return degrade_image(background), bbox


def write_data_yaml(output: Path) -> None:
    yaml_text = f"""# Synthetic Data Matrix dataset for Ultralytics YOLO
train: images/train
val: images/val

names:
  0: {CLASS_NAME}
"""
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")


def generate_split(output: Path, split: str, count: int, image_size: int, start_index: int) -> None:
    images_dir = output / "images" / split
    labels_dir = output / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for offset in tqdm(range(count), desc=f"Generating {split}"):
        index = start_index + offset
        image, bbox = create_sample(index, image_size)
        stem = f"dm_{split}_{index:06d}"
        imwrite_unicode(images_dir / f"{stem}.jpg", image)
        (labels_dir / f"{stem}.txt").write_text(bbox.to_yolo(image_size, image_size) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic Data Matrix dataset for YOLO.")
    parser.add_argument("--output", default="datasets/dm_synth", help="Dataset output directory.")
    parser.add_argument("--train", type=int, default=800, help="Number of training images.")
    parser.add_argument("--val", type=int, default=160, help="Number of validation images.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square image size.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    generate_split(output, "train", args.train, args.imgsz, 0)
    generate_split(output, "val", args.val, args.imgsz, args.train)
    write_data_yaml(output)

    print()
    print(f"Dataset generated: {output.resolve()}")
    print(f"YOLO data file: {(output / 'data.yaml').resolve()}")
    print("Class: 0 = dm_code")


if __name__ == "__main__":
    main()
