"""Contrôle de complétude VT-12 (F6, F8, F165), étape 1 : passer un détecteur sur la zone annotée d'une feuille.

Tuiles qui se recouvrent, prises dans le JP2 LoC, agrandies d'un facteur `--scale` puis soumises au modèle en imgsz 640.
Seules les tuiles qui touchent `zone_extraits` sont traitées. Les boîtes qui touchent le bord intérieur d'une tuile sont
écartées (le recouvrement, plus grand que les signes, garantit une vue entière ailleurs), puis NMS global sans classe.

Sortie : JSON {feuille, modele, scale, conf, detections: [{bbox:[x,y,w,h] px JP2, score, cls}]}.
Usage : uv run python scripts/controle_completude_detect.py f165 WEIGHTS OUT.json [--scale 1] [--conf 0.05] [--overlap 0.3]
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
import torchvision
from shapely.geometry import box, shape
from shapely.prepared import prep
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parents[1]
VT12 = RACINE / "data/verites_terrain/vt12"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("feuille")
    ap.add_argument("weights")
    ap.add_argument("out", type=Path)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--overlap", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--nms", type=float, default=0.5)
    a = ap.parse_args()

    vt = json.loads((VT12 / f"{a.feuille}.json").read_text())
    zone = shape(vt.get("zone_extraits", vt["zone_annotee"]))
    pz = prep(zone)
    with rasterio.open(RACINE / vt["images"][0]["file_name"]) as src:
        img = np.ascontiguousarray(np.moveaxis(src.read([1, 2, 3]), 0, -1))
    H, W = img.shape[:2]

    T = int(round(a.imgsz / a.scale))  # côté de tuile en px du JP2
    S = max(1, int(round(T * (1 - a.overlap))))
    x0, y0, x1, y1 = (int(v) for v in zone.bounds)
    xs = list(range(max(0, x0 - S // 2), max(1, min(W - T, x1)) + 1, S))
    ys = list(range(max(0, y0 - S // 2), max(1, min(H - T, y1)) + 1, S))
    if xs[-1] + T < min(W, x1):
        xs.append(min(W - T, x1 - T + S))
    if ys[-1] + T < min(H, y1):
        ys.append(min(H - T, y1 - T + S))
    tuiles = [(x, y) for y in ys for x in xs if pz.intersects(box(x, y, x + T, y + T))]
    print(f"{a.feuille} : {len(tuiles)} tuiles de {T} px JP2 (×{a.scale}), pas {S}")

    model = YOLO(a.weights)
    boites, scores, classes = [], [], []
    t0 = time.time()
    marge = 3 / a.scale
    for i in range(0, len(tuiles), a.batch):
        lot = tuiles[i:i + a.batch]
        ims = []
        for x, y in lot:
            t = img[y:y + T, x:x + T]
            if t.shape[0] != T or t.shape[1] != T:
                t = cv2.copyMakeBorder(t, 0, T - t.shape[0], 0, T - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            if a.scale != 1:
                t = cv2.resize(t, (a.imgsz, a.imgsz), interpolation=cv2.INTER_CUBIC if a.scale > 1 else cv2.INTER_AREA)
            ims.append(t[:, :, ::-1])  # ultralytics attend du BGR pour les tableaux numpy
        res = model.predict(ims, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False, max_det=1000)
        for (x, y), r in zip(lot, res):
            if len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy() / a.scale
            for (bx0, by0, bx1, by1), sc, c in zip(b, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                # bord intérieur de tuile : on écarte (sauf bord de l'image)
                if (bx0 < marge and x > 0) or (by0 < marge and y > 0) or \
                   (bx1 > T - marge and x + T < W) or (by1 > T - marge and y + T < H):
                    continue
                boites.append([float(bx0) + x, float(by0) + y, float(bx1) + x, float(by1) + y])
                scores.append(float(sc))
                classes.append(int(c))
        if (i // a.batch) % 20 == 0:
            print(f"  {i + len(lot)}/{len(tuiles)} tuiles, {len(boites)} boîtes, {time.time() - t0:.0f} s", flush=True)

    if boites:
        bt = torch.tensor(boites, dtype=torch.float32)
        st = torch.tensor(scores, dtype=torch.float32)
        keep = torchvision.ops.nms(bt, st, a.nms).numpy()
    else:
        keep = np.array([], dtype=int)
    dets = []
    for k in keep:
        bx0, by0, bx1, by1 = boites[k]
        dets.append({"bbox": [round(bx0, 1), round(by0, 1), round(bx1 - bx0, 1), round(by1 - by0, 1)],
                     "score": round(scores[k], 4), "cls": classes[k]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"feuille": a.feuille, "modele": a.weights, "names": model.names, "scale": a.scale,
                                 "conf": a.conf, "overlap": a.overlap, "tuile_px_jp2": T, "n_tuiles": len(tuiles),
                                 "nms_iou": a.nms, "detections": dets}, ensure_ascii=False))
    print(f"{a.feuille} : {len(dets)} détections après NMS ({len(boites)} avant), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
