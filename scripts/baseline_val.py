"""Étape 1 : rejoue la validation du modèle du stage (YOLOv10x, `best.pt`) sur son jeu de validation (595 extraits réels).

Référence (results.csv du run, époque 20) : P 0,950 · R 0,808 · mAP50 0,861 · mAP50-95 0,674.
Usage : uv run python scripts/baseline_val.py WEIGHTS DATA.yaml OUT_DIR [--device 0] [--batch 16]
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    model = YOLO(a.weights)
    print("classes du modèle :", model.names)
    m = model.val(data=a.data, imgsz=640, batch=a.batch, iou=0.7, device=a.device, workers=a.workers,
                  project=str(a.out.parent.resolve()), name=a.out.name, exist_ok=True, plots=True)
    res = {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map,
           "par_classe_mAP50-95": {model.names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}}
    (a.out / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
