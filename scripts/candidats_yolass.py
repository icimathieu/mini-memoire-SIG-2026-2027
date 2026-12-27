"""Oublis possibles : détections publiées de YOLASS 1.0 (score >= 0,5) à plus de 30 px de toute annotation de VT-12.

Complète le contrôle du 2026-12-15, qui ne couvrait que la zone des extraits de F6, F8, F165 : ici feuilles entières + F9.
Les candidats à moins de 30 px d'un cas déjà vu (`outputs/controle_completude/candidats.csv`, `complements_vt12.json`) sont retirés.
Position en px du JP2 : interpolée depuis les annotations (couples mètres -> px de `stage_vecteurs_loc`).
Sorties : `data/intermediaires/candidats_yolass.json` et une planche par feuille dans `outputs/candidats_yolass/`.
Usage : uv run --with geopandas python scripts/candidats_yolass.py
"""
import json
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.windows import Window
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
g = gpd.read_file(R / "data/sources/depots_cocass_2026/detections_174_feuilles/cassini_symbols_yolass1.0.gpkg")
dec = json.loads((R / "data/intermediaires/complements_vt12.json").read_text())["decisions"]
import csv
vus = list(csv.DictReader(open(R / "outputs/controle_completude/candidats.csv", encoding="utf-8")))
O = R / "outputs/candidats_yolass"
O.mkdir(parents=True, exist_ok=True)
sortie = []
for s in (6, 8, 9, 165):
    f = f"f{s:03d}"
    V = json.loads((R / f"data/intermediaires/stage_vecteurs_loc/{f}.json").read_text())["annotations"]
    M = np.array([[(a["bbox_m"][0] + a["bbox_m"][2]) / 2, (a["bbox_m"][1] + a["bbox_m"][3]) / 2] for a in V])
    C = np.array([a["centre"] for a in V])
    vers_px = RBFInterpolator(M / 1e4, C, neighbors=60, smoothing=1e-4)
    p = g[g.sheet == s]
    c = vers_px(np.c_[p.centroid.x, p.centroid.y] / 1e4)
    loin = cdist(c, C).min(1) > 30
    deja = [[float(v["x"]) + float(v["w"]) / 2, float(v["y"]) + float(v["h"]) / 2] for v in vus if v["feuille"] == f] + [x["centre"] for d in dec.values() if d["feuille"] == f for x in d.get("ajouts", [])]
    neuf = loin & (cdist(c, np.array(deja)).min(1) > 30 if deja else True)
    print(f, "loin", int(loin.sum()), "| déjà examinés", int((loin & ~neuf).sum()), "| nouveaux", int(neuf.sum()))
    k = np.where(neuf)[0]
    k = k[np.argsort(-p.score.to_numpy()[k])]
    n, T = 10, 170
    pl = Image.new("RGB", (n * T, ((len(k) - 1) // n + 1) * (T + 16)), "white")
    dr = ImageDraw.Draw(pl)
    with rasterio.open(R / f"data/sources/cassini_loc/cs{s:06d}.jp2") as src:
        for i, j in enumerate(k):
            x, y = c[j]
            im = Image.fromarray(np.moveaxis(src.read([1, 2, 3], window=Window(int(x) - 60, int(y) - 60, 120, 120), boundless=True, fill_value=255), 0, -1)).resize((T - 4, T - 4), Image.LANCZOS)
            X, Y = i % n * T, i // n * (T + 16)
            pl.paste(im, (X, Y + 14)); dr.text((X + 2, Y + 1), f"{i} {p.category.iloc[j]} {p.score.iloc[j]:.2f}", fill="black")
            sortie.append({"id": f"{f[1:]}y{i:03d}", "feuille": f, "centre": [round(float(x), 1), round(float(y), 1)], "classe_modele": p.category.iloc[j], "score": round(float(p.score.iloc[j]), 3)})
    pl.save(O / f"{f}.jpg", quality=88)
(R / "data/intermediaires/candidats_yolass.json").write_text(json.dumps({"info": {"script": "scripts/candidats_yolass.py", "source": "doi:10.5281/zenodo.25494568"}, "candidats": sortie}, ensure_ascii=False, indent=1), encoding="utf-8")
