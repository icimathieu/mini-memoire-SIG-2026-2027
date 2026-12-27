"""Étape 1 : rejoue la validation du modèle du stage (YOLOv10x, `best.pt`) sur son jeu de validation (595 extraits réels).

Référence (results.csv du run, époque 20) : P 0,950 · R 0,808 · mAP50 0,861 · mAP50-95 0,674.
Usage : uv run python scripts/baseline_val.py WEIGHTS DATA.yaml OUT_DIR [--device 0] [--batch 16]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--half", action="store_true", help="inférence en demi-précision (comme la validation pendant l'entraînement)")
    ap.add_argument("--conf", type=float, default=None, help="seuil de confiance (défaut ultralytics : 0,001 ; 0,5 pour comparer à un tableau au seuil 0,5)")
    ap.add_argument("--save-json", action="store_true", help="écrit aussi predictions.json (pour noter sur d'autres étiquettes : scripts/noter_predictions.py)")
    a = ap.parse_args()

    model = YOLO(a.weights)
    print("classes du modèle :", model.names)
    m = model.val(data=a.data, imgsz=640, batch=a.batch, iou=0.7, device=a.device, workers=a.workers, half=a.half, **({"conf": a.conf} if a.conf is not None else {}),
                  project=str(a.out.parent.resolve()), name=a.out.name, exist_ok=True, plots=True, save_json=a.save_json)
    res = {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map,
           "par_classe_mAP50-95": {model.names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])},
           # P, R, mAP50, mAP50-95 par classe (Metric.class_result(i) : i = rang dans ap_class_index)
           "par_classe": {model.names[int(c)]: dict(zip(["P", "R", "mAP50", "mAP50-95"], map(float, m.box.class_result(i))))
                          for i, c in enumerate(m.box.ap_class_index)},
           "ultralytics": ultralytics.__version__, "weights": str(a.weights), "data": str(a.data), "half": a.half, "conf": a.conf}
    # P et R au seuil de confiance 0,5 (IoU 0,5), lus sur les courbes d'ultralytics (px = 1 000 seuils de 0 à 1) ;
    # les P/R ci-dessus sont pris au seuil qui maximise le F1 moyen, pas à 0,5.
    i5 = int(np.argmin(np.abs(np.asarray(m.box.px) - 0.5)))
    pc, rc = np.asarray(m.box.p_curve)[:, i5], np.asarray(m.box.r_curve)[:, i5]
    res["seuil_conf_0.5"] = {"P": float(pc.mean()), "R": float(rc.mean()),
                             "par_classe": {model.names[int(c)]: {"P": float(pc[i]), "R": float(rc[i])} for i, c in enumerate(m.box.ap_class_index)}}
    (a.out / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
