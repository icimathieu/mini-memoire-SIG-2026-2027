"""Planche contact des images JP2 d'un dossier (une image par sous-dossier, lue à 1/32 via les niveaux JPEG 2000).

Usage : uv run python scripts/planche_contact.py data/sources/jaeger_rumsey outputs/jaeger_planche_contact.jpg [--cols 8] [--width 360]
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling


def thumb(path: Path, width: int) -> Image.Image:
    with rasterio.open(path) as src:
        f = max(1, src.width // (width * 2))  # lit ~2× la taille voulue, puis réduit proprement
        a = src.read(out_shape=(src.count, src.height // f, src.width // f), resampling=Resampling.average)
    im = Image.fromarray(np.moveaxis(a[:3], 0, -1))
    im.thumbnail((width, width * 2))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--width", type=int, default=360)
    args = ap.parse_args()

    imgs = sorted(args.src.glob("*/image.jp2")) or sorted(args.src.glob("*.jp2"))
    thumbs = [(p.parent.name if p.name == "image.jp2" else p.stem, thumb(p, args.width)) for p in imgs]
    cell_h = max(t.height for _, t in thumbs) + 28
    cell_w = args.width + 12
    rows = -(-len(thumbs) // args.cols)
    sheet = Image.new("RGB", (cell_w * args.cols, cell_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, t) in enumerate(thumbs):
        x, y = (i % args.cols) * cell_w + 6, (i // args.cols) * cell_h + 4
        sheet.paste(t, (x, y))
        draw.text((x, y + t.height + 4), f"{name}  {t.width}×{t.height}", fill="black", font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=85)
    print(f"{len(thumbs)} images → {args.out} ({sheet.width}×{sheet.height})")


if __name__ == "__main__":
    main()
