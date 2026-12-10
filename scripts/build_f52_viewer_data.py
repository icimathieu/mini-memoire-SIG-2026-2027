"""Données du visualiseur de la feuille 52 : pyramide de tuiles JPEG + lieux / toponymes / liens + pré-classification des cas.

Entrées : `data/f52_gt/f52_gt.json` (scripts/build_f52_gt.py) et le raster Didomena. Sortie : dossier OUT (argument).
Usage : uv run python scripts/build_f52_viewer_data.py OUT [--tile 512] [--quality 72]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--tile", type=int, default=512)
ap.add_argument("--quality", type=int, default=72)
a = ap.parse_args()
gt = json.loads(Path("data/f52_gt/f52_gt.json").read_text(encoding="utf-8"))

# --- pyramide : niveau 0 = pleine résolution, niveau k = 1/2^k
img = Image.open(gt["raster"]).convert("RGB")
W, H = img.size
T, levels, k = a.tile, [], 0
while True:
    im = img if k == 0 else img.resize((max(1, W >> k), max(1, H >> k)), Image.LANCZOS)
    nx, ny = -(-im.width // T), -(-im.height // T)
    (a.out / "t" / str(k)).mkdir(parents=True, exist_ok=True)
    for y in range(ny):
        for x in range(nx):
            im.crop((x * T, y * T, min(im.width, (x + 1) * T), min(im.height, (y + 1) * T))).save(
                a.out / "t" / str(k) / f"{x}_{y}.jpg", quality=a.quality, optimize=True, progressive=True)
    levels.append({"w": im.width, "h": im.height, "nx": nx, "ny": ny})
    if nx <= 2 and ny <= 2:
        break
    k += 1

# --- pré-classification des cas
P, L = gt["places"], gt["labels"]
pid = {p["id"]: i for i, p in enumerate(P)}
pxy = np.array([p["xy"] for p in P])
tree = cKDTree(pxy)
cls_n = Counter(p["cls"] for p in P)
names_of = Counter(lb["place"] for lb in L)
dense = np.array([len(n) - 1 for n in tree.query_ball_point(pxy, 60)])

ABREV = re.compile(r"\b(Mn|Mns|St|Ste|Gd|Gde|Pt|Pte|Ch|Chau|Succ|Fme|Fe|Hau|Hx|Bg|Ab|Pr)\b\.?", re.I)


def box_pred(lb, k=15):
    s = (lb["taille"] or 250) / 250
    x0, y0 = lb["xy"]
    x1 = x0 + k * len(lb["text"]) * s
    cand = tree.query_ball_point([(x0 + x1) / 2, y0], (x1 - x0) / 2 + 300)
    if not cand:
        return -1
    return min(cand, key=lambda j: np.hypot(max(x0 - pxy[j][0], 0, pxy[j][0] - x1), abs(pxy[j][1] - y0)) + 1e-3 * np.hypot(*(pxy[j] - lb["xy"])))


places, labels = [], []
for i, p in enumerate(P):
    tags = []
    if p["id"] not in names_of:
        tags.append("sans_nom")
    if names_of[p["id"]] > 1:
        tags.append("plusieurs_noms")
    if cls_n[p["cls"]] < 40:
        tags.append("classe_rare")
    if dense[i] >= 4:
        tags.append("dense")
    if p["incertain"]:
        tags.append("lieu_incertain")
    if p["ruine"]:
        tags.append("ruine")
    if p["source"] == "triangulated_entities":
        tags.append("chef_lieu")
    places.append({"id": p["id"], "c": p["cls"], "x": p["xy"][0], "y": p["xy"][1], "n": p["nom"], "t": p["type_src"], "k": tags})

for lb in L:
    tags = []
    j = pid.get(lb["place"])
    d = float(np.hypot(*(pxy[j] - lb["xy"]))) if j is not None else None
    if d is not None and d > 5000:
        tags.append("erreur_saisie")
    else:
        if d is not None and d > 100:
            tags.append("loin")
        if j is not None and tree.query(lb["xy"])[1] != j:
            tags.append("plus_proche_trompeur")
        if j is not None and box_pred(lb) != j:
            tags.append("liage_difficile")
    if not lb["visible"]:
        tags.append("non_visible")
    if lb["incertain"]:
        tags.append("lecture_incertaine")
    if lb["lignes"] > 1:
        tags.append("deux_lignes")
    if ABREV.search(lb["text"]):
        tags.append("abreviation")
    if re.match(r"(?i)chez\b", lb["text"]):
        tags.append("chez")
    labels.append({"id": lb["id"], "s": lb["text"], "x": lb["xy"][0], "y": lb["xy"][1], "p": lb["place"],
                   "d": None if d is None else round(d), "z": lb["taille"], "k": tags})

data = {"w": W, "h": H, "tile": T, "levels": levels, "m": gt["m_par_px"], "classes": gt["classes"],
        "places": places, "labels": labels}
# --- vignettes de la légende : un signe nommé, isolé, pas en ruine, par classe → v/{classe}.jpg
(a.out / "v").mkdir(parents=True, exist_ok=True)
for c in sorted(set(p["cls"] for p in P)):
    idx = [i for i, p in enumerate(P) if p["cls"] == c]
    i = min(idx, key=lambda i: (P[i]["ruine"], dense[i], not (P[i]["nom"] or "").strip("-?_ "), P[i]["id"]))
    x, y = P[i]["xy"]
    r = 110 if c in ("ville", "bourg") else 48
    img.crop((int(x - r), int(y - r), int(x + r), int(y + r))).resize((96, 96), Image.LANCZOS).save(a.out / "v" / f"{c}.jpg", quality=85)
(a.out / "f52.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
tags = Counter(t for x in places + labels for t in x["k"])
print(f"{len(levels)} niveaux, {sum(l['nx'] * l['ny'] for l in levels)} tuiles ; cas : {dict(tags.most_common())}")
