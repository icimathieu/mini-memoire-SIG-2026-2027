"""Étape 2 : inférence SAHI du modèle Cassini sur une image entière (ex. feuille de Jaeger), sans réentraînement.

Réglages du stage : tuiles 1280 × 1280, recouvrement 0,6, imgsz 640, seuil de confiance 0,5.
Sorties : detections.json (COCO-like, coordonnées pixels de l'image), comptes par classe, aperçu annoté réduit.
Usage : uv run python scripts/zeroshot_sahi.py WEIGHTS IMAGE OUT_DIR [--conf 0.5] [--device cuda:0]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slice", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(a.image) as src:  # JP2 lu par GDAL (PIL ne gère pas toujours le JPEG 2000)
        arr = np.moveaxis(src.read([1, 2, 3]), 0, -1)
    model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=a.weights,
                                               confidence_threshold=a.conf, device=a.device, image_size=640)
    res = get_sliced_prediction(arr, model, slice_height=a.slice, slice_width=a.slice,
                                overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap, verbose=1)

    dets = [{"category_id": int(p.category.id), "category": p.category.name, "score": round(float(p.score.value), 4),
             "bbox": [round(float(v), 1) for v in p.bbox.to_xywh()]} for p in res.object_prediction_list]
    counts = Counter(d["category"] for d in dets)
    (a.out / "detections.json").write_text(json.dumps({"image": str(a.image), "width": arr.shape[1], "height": arr.shape[0],
                                                       "conf": a.conf, "slice": a.slice, "overlap": a.overlap,
                                                       "counts": dict(counts.most_common()), "detections": dets},
                                                      ensure_ascii=False, indent=1))
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    for x in dets:
        x0, y0, w, h = x["bbox"]
        d.rectangle([x0, y0, x0 + w, y0 + h], outline=(220, 0, 0), width=4)
        d.text((x0, y0 - 14), f"{x['category']} {x['score']:.2f}", fill=(220, 0, 0))
    im.save(a.out / "apercu_pleine_resolution.jpg", quality=85)
    im.thumbnail((4000, 4000))
    im.save(a.out / "apercu_4000px.jpg", quality=85)
    print(f"{len(dets)} détections (conf ≥ {a.conf}) :", dict(counts.most_common()))


if __name__ == "__main__":
    main()
