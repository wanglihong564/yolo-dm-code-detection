"""
Create a valid printable Data Matrix test image for the demo.

Example:
    python scripts/create_test_dm_code.py --text DM-DEMO-2026-001 --output samples/dm_demo_2026_001.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pylibdmtx.pylibdmtx import encode


def make_dm_image(text: str, scale: int, quiet_zone: int) -> Image.Image:
    encoded = encode(text.encode("utf-8"))
    image = Image.frombytes("RGB", (encoded.width, encoded.height), encoded.pixels).convert("L")

    arr = np.array(image)
    dark = np.where(arr < 220)
    if dark[0].size and dark[1].size:
        y1, y2 = int(dark[0].min()), int(dark[0].max())
        x1, x2 = int(dark[1].min()), int(dark[1].max())
        image = image.crop((x1, y1, x2 + 1, y2 + 1))

    image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    bordered = Image.new("L", (image.width + quiet_zone * 2, image.height + quiet_zone * 2), 255)
    bordered.paste(image, (quiet_zone, quiet_zone))
    return bordered.convert("RGB")


def make_printable_page(text: str, scale: int, quiet_zone: int, canvas_width: int, output: Path) -> None:
    dm = make_dm_image(text, scale=scale, quiet_zone=quiet_zone)
    label_height = 110
    margin = 60
    canvas_width = max(canvas_width, dm.width + margin * 2)
    canvas_height = dm.height + label_height + margin * 2
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    x = (canvas_width - dm.width) // 2
    canvas.paste(dm, (x, margin))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    label = f"Data Matrix / DM Code: {text}"
    bbox = draw.textbbox((0, 0), label, font=font)
    text_x = (canvas_width - (bbox[2] - bbox[0])) // 2
    text_y = margin + dm.height + 36
    draw.text((text_x, text_y), label, fill="black", font=font)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a valid Data Matrix test image.")
    parser.add_argument("--text", default="DM-DEMO-2026-001", help="Payload to encode.")
    parser.add_argument("--output", default="samples/dm_demo_2026_001.png", help="Output PNG path.")
    parser.add_argument("--scale", type=int, default=8, help="Module scaling factor.")
    parser.add_argument("--quiet-zone", type=int, default=48, help="White border around the code.")
    parser.add_argument("--canvas-width", type=int, default=960, help="Output image width.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    make_printable_page(
        text=args.text,
        scale=args.scale,
        quiet_zone=args.quiet_zone,
        canvas_width=args.canvas_width,
        output=output,
    )
    print(f"Created valid Data Matrix image: {output.resolve()}")
    print(f"Payload: {args.text}")


if __name__ == "__main__":
    main()
