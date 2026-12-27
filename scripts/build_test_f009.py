"""Jeu de test de la feuille 9 : les 997 extraits publiés par le stage, avec les étiquettes de VT-12 (taille fixe par classe).

Chaque extrait a sa position (`.aux.xml`, EPSG:2154). On y projette les annotations vectorielles publiées, en remplaçant la boîte
par la taille fixe de sa classe (px du JP2, convertie en mètres par le rapport boîte en m / boîte en px du JP2 du même signe).
Règle de visibilité comme `build_jeu_sans_f165.py` : boîte gardée si au moins 50 % est dans l'extrait, puis rognée.
Contrôle : avec les boîtes d'origine, on doit retrouver le `detailed.json` publié.

Sortie : `data/verites_terrain/vt12/test_f009.json` (COCO). Usage : uv run python scripts/build_test_f009.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

RACINE = Path(__file__).resolve().parents[1]
T9 = RACINE / "data/sources/depots_cocass_2026/donnees/test_sheet009"
VT = RACINE / "data/verites_terrain/vt12/f009.json"
VECT = RACINE / "data/intermediaires/stage_vecteurs_loc/f009.json"

pub = json.loads((T9 / "detailed.json").read_text(encoding="utf-8"))
vt = json.loads(VT.read_text(encoding="utf-8"))
src = {a["id_gpkg"]: a for a in json.loads(VECT.read_text(encoding="utf-8"))["annotations"]}
A = [(a, src[a["id_gpkg"]]) for a in vt["annotations"] if "id_gpkg" in a]
cls = np.array([a["category_id"] for a, _ in A])
M = np.array([s["bbox_m"] for _, s in A])  # xmin ymin xmax ymax
cx, cy = (M[:, 0] + M[:, 2]) / 2, (M[:, 1] + M[:, 3]) / 2
ech = np.array([[(m[2] - m[0]) / s["bbox"][2], (m[3] - m[1]) / s["bbox"][3]] for (_, s), m in zip(A, M)])  # m par px JP2
taille = np.array([a["bbox"][2:] for a, _ in A]) * ech
oublis = [a for a in vt["annotations"] if "id_gpkg" not in a]  # ajouts relus : position en mètres interpolée depuis leurs voisins
cls0, cx0, cy0 = cls, cx, cy
if oublis:
    en_m = RBFInterpolator(np.array([s["centre"] for _, s in A]) / 1e3, np.c_[cx, cy], neighbors=60, smoothing=1e-4)
    z = en_m(np.array([a["centre"] for a in oublis]) / 1e3)
    cx, cy = np.r_[cx, z[:, 0]], np.r_[cy, z[:, 1]]
    taille = np.r_[taille, np.array([a["bbox"][2:] for a in oublis]) * ech.mean(0)]
    cls = np.r_[cls, [a["category_id"] for a in oublis]]
fixes = np.stack([cx - taille[:, 0] / 2, cy - taille[:, 1] / 2, cx + taille[:, 0] / 2, cy + taille[:, 1] / 2], 1)
print("échelle (m par px JP2) :", ech.mean(0).round(3), "écart-type", ech.std(0).round(3))


def projeter(boites, im, seuil):
    g = [float(v) for v in re.search(r"<GeoTransform>(.*?)</", (T9 / "images" / (im["file_name"] + ".aux.xml")).read_text()).group(1).split(",")]
    x0, x1 = (boites[:, 0] - g[0]) / g[1], (boites[:, 2] - g[0]) / g[1]
    y0, y1 = (boites[:, 3] - g[3]) / g[5], (boites[:, 1] - g[3]) / g[5]
    W, H = im["width"], im["height"]
    c = np.stack([np.clip(x0, 0, W), np.clip(y0, 0, H), np.clip(x1, 0, W), np.clip(y1, 0, H)], 1)
    vis = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None) / ((x1 - x0) * (y1 - y0))
    k = np.where(vis > 0 if seuil == 0 else vis >= seuil)[0]
    return k, c[k]


# contrôle : boîtes d'origine contre le jeu publié
par = defaultdict(list)
for a in pub["annotations"]:
    par[a["image_id"]].append((a["category_id"], *a["bbox"]))
n_ok = n_pub = n_nous = 0
for im in pub["images"]:
    k, c = projeter(M, im, 0)
    P = np.array(par[im["id"]]).reshape(-1, 5)
    n_pub += len(P); n_nous += len(k)
    if len(P) and len(k):
        N = np.column_stack([cls0[k], c[:, 0], c[:, 1], c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]])
        d = np.abs(P[:, None, 1:] - N[None, :, 1:]).max(2) + 1e6 * (P[:, None, 0] != N[None, :, 0])
        n_ok += int((d.min(1) < 1.5).sum())
print(f"contrôle : {n_pub} boîtes publiées, {n_nous} projetées, {n_ok} retrouvées à moins de 1,5 px avec la même classe")

out = {"info": {"description": "Test F9 : 997 extraits du stage, étiquettes VT-12 (taille fixe par classe)", "script": "scripts/build_test_f009.py",
                "images": "data/sources/depots_cocass_2026/donnees/test_sheet009/images"}, "images": [], "annotations": [], "categories": vt["categories"]}
for im in pub["images"]:
    k, c = projeter(fixes, im, 0.5)
    out["images"].append({q: im[q] for q in ("id", "file_name", "width", "height")})
    for j, b in zip(k, c):
        w, h = b[2] - b[0], b[3] - b[1]
        out["annotations"].append({"id": len(out["annotations"]), "image_id": im["id"], "category_id": int(cls[j]),
                                   "bbox": [round(float(v), 2) for v in (b[0], b[1], w, h)], "area": round(float(w * h), 2), "iscrowd": 0})
(RACINE / "data/verites_terrain/vt12/test_f009.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(len(out["images"]), "extraits,", len(out["annotations"]), "boîtes")
