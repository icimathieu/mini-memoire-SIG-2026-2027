"""Détecte les signes sur des feuilles entières (JP2 LoC) avec un modèle YOLO, par tuiles de 640 px à pleine résolution.

Pas de 448 px : chaque tuile ne garde que les détections dont le centre est dans sa partie centrale (marge de 96 px, sauf au bord de la
feuille), donc un signe n'est pas compté deux fois ; un filtre des doublons (même classe, IoU > 0,5) règle les cas à la limite.
Sortie : OUT/<nom>.json = {"modele", "feuilles": {"f009": [[classe, score, x, y, l, h], …]}} en px du JP2.
Usage : python detecter_feuilles.py POIDS.pt OUT.json cs000009.jp2 cs000052.jp2 [--device mps] [--batch 4] [--conf 0.001]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

T, PAS, MARGE = 640, 448, 96
ap = argparse.ArgumentParser()
ap.add_argument("poids"); ap.add_argument("out", type=Path); ap.add_argument("feuilles", nargs="+", type=Path)
ap.add_argument("--device", default="mps"); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--conf", type=float, default=.001)
a = ap.parse_args()
m = YOLO(a.poids)
R = {"modele": Path(a.poids).name, "noms": m.names, "tuile": T, "pas": PAS, "conf": a.conf, "feuilles": {}}
for p in a.feuilles:
    t0 = time.time()
    with rasterio.open(p) as j:
        I = np.ascontiguousarray(np.moveaxis(j.read(), 0, -1)[..., ::-1])
    H, W = I.shape[:2]
    pos = [(x, y) for y in sorted({min(v, H - T) for v in range(0, H - T + PAS, PAS)}) for x in sorted({min(v, W - T) for v in range(0, W - T + PAS, PAS)})]
    D = []
    for k in range(0, len(pos), a.batch):
        for (x, y), r in zip(pos[k:k + a.batch], m.predict([I[y:y + T, x:x + T] for x, y in pos[k:k + a.batch]], imgsz=T, conf=a.conf, max_det=300, device=a.device, verbose=False)):
            b, c, s = r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu()
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            ok = (cx >= (0 if x == 0 else MARGE)) & (cx < (T if x + T >= W else T - MARGE)) & (cy >= (0 if y == 0 else MARGE)) & (cy < (T if y + T >= H else T - MARGE))
            D.append(torch.cat([c[ok, None], s[ok, None], b[ok] + torch.tensor([x, y, x, y])], 1))
    D = torch.cat(D)
    D = D[batched_nms(D[:, 2:].float(), D[:, 1].float(), D[:, 0].long(), .5)]
    D[:, 4:] -= D[:, 2:4].clone()
    f = f"f{int(p.stem[-6:]):03d}"
    R["feuilles"][f] = [[int(d[0]), round(float(d[1]), 4), *[round(float(v), 1) for v in d[2:]]] for d in D]
    print(f, len(pos), "tuiles", len(D), "détections", round(time.time() - t0), "s", flush=True)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(R), encoding="utf-8")
