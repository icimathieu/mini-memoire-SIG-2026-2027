"""Reporte les annotations vectorielles publiées par le stage (EPSG:2154) en pixels des JP2 de la Library of Congress.

Entrées : `data/sources/depots_cocass_2026/donnees/annotations_LoC_sheets.gpkg` (12 798 boîtes, 5 feuilles),
          GeoTIFF géoréférencés des projets QGIS du même dépôt (dossier décompressé, option --tif), JP2 `data/sources/cassini_loc/`.
Le GeoTIFF est le JP2 redressé : on apparie les deux images tuile par tuile (SIFT + RANSAC), un couple médian par cellule de 128 px,
puis on ajuste une plaque mince. L'erreur est mesurée sur des blocs tenus à l'écart.
Sortie : `data/intermediaires/stage_vecteurs_loc/fNNN.json` (COCO, une image = le JP2 ; bbox en px du JP2, `bbox_m` d'origine) + rapport.

Usage : uv run --with geopandas python scripts/annotations_vers_loc.py 9 --tif CHEMIN.tif
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import RBFInterpolator

RACINE = Path(__file__).resolve().parents[1]
GPKG = RACINE / "data/sources/depots_cocass_2026/donnees/annotations_LoC_sheets.gpkg"
OUT = RACINE / "data/intermediaires/stage_vecteurs_loc"


def lire(p, f=1):
    with rasterio.open(p) as s:
        a = s.read([1, 2, 3], out_shape=(3, s.height // f, s.width // f))
        return cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2GRAY), s.transform, s.crs


def sift(im, n):
    k, d = cv2.SIFT_create(n).detectAndCompute(im, None)
    return np.float32([p.pt for p in k]).reshape(-1, 2), d


def couples(ka, da, kb, db, r=0.75):
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    g = [m for m, q in (p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2) if m.distance < r * q.distance]
    return ka[[m.queryIdx for m in g]], kb[[m.trainIdx for m in g]]


def main():
    import geopandas as gpd  # seulement ici : les autres fonctions servent aussi sans geopandas

    ap = argparse.ArgumentParser()
    ap.add_argument("feuille", type=int)
    ap.add_argument("--tif", required=True)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    T, geo, crs = lire(a.tif)
    jp2 = RACINE / f"data/sources/cassini_loc/cs{a.feuille:06d}.jp2"
    J, _, _ = lire(jp2)
    # 1. transformation globale GeoTIFF -> JP2 au quart de la résolution
    p, q = couples(*sift(cv2.resize(T, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 12000),
                   *sift(cv2.resize(J, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 12000))
    H, inl = cv2.findHomography(p * 4, q * 4, cv2.RANSAC, 8)
    print("global :", int(inl.sum()), "/", len(p), "inliers", flush=True)
    # 2. tuiles à pleine résolution
    P = 640

    def tuile(xy):
        x, y = xy
        A = T[y:y + P, x:x + P]
        if A.std() < 8:
            return None
        c = cv2.perspectiveTransform(np.float32([[[x, y], [x + P, y], [x, y + P], [x + P, y + P]]]), H)[0]
        x0, y0 = np.maximum(c.min(0) - 40, 0).astype(int)
        x1, y1 = (c.max(0) + 40).astype(int)
        B = J[y0:y1, x0:x1]
        if min(B.shape) < 100:
            return None
        s, t = couples(*sift(A, 2500), *sift(B, 3000))
        if len(s) < 12:
            return None
        M, ok = cv2.estimateAffine2D(s, t, ransacReprojThreshold=2)
        if M is None or ok.sum() < 12:
            return None
        ok = ok.ravel().astype(bool)
        return s[ok] + [x, y], t[ok] + [x0, y0]

    pos = [(x, y) for y in range(0, T.shape[0], P) for x in range(0, T.shape[1], P)]
    with ThreadPoolExecutor(6) as ex:
        r = [z for z in ex.map(tuile, pos) if z]
    S, D = np.concatenate([z[0] for z in r]), np.concatenate([z[1] for z in r])
    # 3. un couple médian par cellule, rejet des écarts à la transformation globale refaite
    H2, _ = cv2.findHomography(S, D, cv2.RANSAC, 6)
    res = D - cv2.perspectiveTransform(S[None].astype(np.float32), H2)[0]
    cel = {}
    for i, k in enumerate(map(tuple, (S // 128).astype(int))):
        cel.setdefault(k, []).append(i)
    pts = np.array([[*np.median(S[i], 0), *np.median(res[i], 0)] for i in cel.values() if len(i) >= 3])
    print(len(S), "couples,", len(pts), "cellules ; écart à l'homographie : médiane", round(float(np.median(np.hypot(*pts[:, 2:].T))), 2), flush=True)
    modele = lambda z: RBFInterpolator(z[:, :2] / 1000, z[:, 2:], neighbors=40, smoothing=1e-3, kernel="thin_plate_spline")
    bloc = ((pts[:, 0] // 1024).astype(int) * 7 + (pts[:, 1] // 1024).astype(int) * 3) % 10 == 0
    e = np.hypot(*(modele(pts[~bloc])(pts[bloc, :2] / 1000) - pts[bloc, 2:]).T)
    err = {"n_blocs_tenus": int(bloc.sum()), "mediane": round(float(np.median(e)), 2), "p90": round(float(np.percentile(e, 90)), 2), "max": round(float(e.max()), 2)}
    print("erreur sur blocs tenus à l'écart (px) :", err, flush=True)
    m = modele(pts)
    # 4. boîtes
    g = gpd.read_file(GPKG)
    g = g[g.sheet == a.feuille].reset_index(drop=True)
    assert g.crs.to_epsg() == 2154
    b = g.bounds.to_numpy()
    inv = ~geo
    coins = np.stack([np.stack(inv * (b[:, i], b[:, j]), 1) for i, j in ((0, 1), (0, 3), (2, 1), (2, 3))], 1)  # n x 4 x 2
    z = coins.reshape(-1, 2)
    w = (cv2.perspectiveTransform(z[None].astype(np.float64), H2)[0] + m(z / 1000)).reshape(coins.shape)
    lo, hi = w.min(1), w.max(1)
    cats = [{"id": int(i), "name": n} for i, n in sorted(set(zip(g.category_id, g.category)))]
    ann = [{"id": k, "image_id": 0, "category_id": int(g.category_id[k]), "bbox": [round(float(v), 2) for v in (*lo[k], *(hi[k] - lo[k]))],
            "centre": [round(float(v), 2) for v in (lo[k] + hi[k]) / 2], "bbox_m": [round(float(v), 2) for v in b[k]], "id_gpkg": int(g.id[k])} for k in range(len(g))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"f{a.feuille:03d}.json").write_text(json.dumps({
        "info": {"source": "annotations_LoC_sheets.gpkg (doi:10.5281/zenodo.25494598, CC BY-NC 4.0)", "script": "scripts/annotations_vers_loc.py",
                 "geotiff": Path(a.tif).name, "erreur_px": err, "cellules": len(pts)},
        "images": [{"id": 0, "file_name": f"data/sources/cassini_loc/{jp2.name}", "width": J.shape[1], "height": J.shape[0]}],
        "categories": cats, "annotations": ann}, ensure_ascii=False), encoding="utf-8")
    print(len(ann), "boîtes ; hors image :", int(((lo < 0) | (hi > [J.shape[1], J.shape[0]])).any(1).sum()))


if __name__ == "__main__":
    main()
