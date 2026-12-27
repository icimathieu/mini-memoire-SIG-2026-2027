"""Recalage de la vérité terrain Didomena (raster BnF) sur la feuille 52 de la LoC (`data/sources/cassini_loc/cs000052.jp2`).

Les deux images viennent des mêmes cuivres gravés : seuls le papier, le tirage et la numérisation diffèrent. On tire donc les points
d'appui de la gravure elle-même (SIFT), par milliers, puis on déforme tous les points de la vérité terrain (signes ET points d'ancrage
des noms) par plaque mince (thin plate spline). Contrairement au recalage du stage (203 couples point ↔ détection YOLO), aucun détecteur
n'intervient, et les noms suivent.

Étapes :
1. transformation globale (homographie) à basse résolution ;
2. pour chaque tuile du raster Didomena, appariement SIFT local à pleine résolution dans la fenêtre prédite de la LoC, RANSAC affine ;
3. nettoyage des couples (un par cellule de 64 px, médiane ; rejet des écarts à un premier modèle lissé) ;
4. plaque mince ajustée sur 90 % des cellules, erreur mesurée sur les 10 % restantes (validation croisée par blocs) ;
5. application à `data/intermediaires/f52_didomena_bnf/f52_gt.json` → même schéma, en pixels du JP2 LoC.

Entrées : raster Didomena `original_georeferenced.tif`, JP2 LoC F52, `data/intermediaires/f52_didomena_bnf/f52_gt.json`.
Sorties : OUT/f52_gt.json (vérité terrain en pixels LoC), OUT/points_appui.npz, OUT/rapport.json, OUT/controle_*.jpg.
Usage : uv run python scripts/recale_didomena_loc.py [--out data/intermediaires/f52_didomena_loc]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.interpolate import RBFInterpolator

DIDO = Path("data/sources/cassini_f52_didomena/cassini52_total/qgis_project/data/original_georeferenced.tif")
LOC = Path("data/sources/cassini_loc/cs000052.jp2")
GT = Path("data/intermediaires/f52_didomena_bnf/f52_gt.json")


def gris(src, win=None, out_shape=None):
    a = src.read([1, 2, 3], window=win, out_shape=(3, *out_shape) if out_shape else None,
                 resampling=Resampling.average, boundless=win is not None, fill_value=255)
    return cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2GRAY)


def apparier(a, b, sift, bf, ratio=0.75):
    k1, d1 = sift.detectAndCompute(a, None)
    k2, d2 = sift.detectAndCompute(b, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    good = [m for m, n in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < ratio * n.distance]
    return (np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 2), np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/intermediaires/f52_didomena_loc")
    ap.add_argument("--tuile", type=int, default=768)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    D, L = rasterio.open(DIDO), rasterio.open(LOC)
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher()

    # 1. homographie globale à ~2 000 px de large
    kd, kl = D.width / 2000, L.width / 2000
    a = gris(D, out_shape=(int(D.height / kd), 2000))
    b = gris(L, out_shape=(int(L.height / kl), 2000))
    p, q = apparier(a, b, cv2.SIFT_create(nfeatures=8000), bf)
    H, m = cv2.findHomography(p * kd, q * kl, cv2.RANSAC, 8 * kl)
    print("homographie globale :", int(m.sum()), "inliers sur", len(p), flush=True)

    # 2. appariement local par tuile, à pleine résolution
    T, marge = args.tuile, 200
    P, Q = [], []
    for r0 in range(0, D.height, T):
        for c0 in range(0, D.width, T):
            a = gris(D, Window(c0, r0, T, T))
            if a.std() < 8:  # tuile vide (marge)
                continue
            cor = cv2.perspectiveTransform(np.float32([[[c0, r0], [c0 + T, r0], [c0, r0 + T], [c0 + T, r0 + T]]]), H)[0]
            x0, y0 = cor.min(0) - marge
            x1, y1 = cor.max(0) + marge
            b = gris(L, Window(int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
            p, q = apparier(a, b, sift, bf)
            if len(p) < 12:
                continue
            A, inl = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if A is None or inl.sum() < 12:
                continue
            k = inl.ravel().astype(bool)
            P.append(p[k] + [c0, r0])
            Q.append(q[k] + [int(x0), int(y0)])
        print(f"ligne {r0} : {sum(len(x) for x in P)} couples", flush=True)
    P, Q = np.vstack(P).astype(float), np.vstack(Q).astype(float)

    # 3. une valeur par cellule de 64 px (médiane), puis rejet des écarts à un modèle lissé
    cell = (P // 64).astype(int)
    _, inv = np.unique(cell[:, 0] * 100000 + cell[:, 1], return_inverse=True)
    Pc = np.array([np.median(P[inv == i], 0) for i in range(inv.max() + 1)])
    Qc = np.array([np.median(Q[inv == i], 0) for i in range(inv.max() + 1)])
    sub = np.random.default_rng(0).choice(len(Pc), min(len(Pc), 3000), replace=False)
    lisse = RBFInterpolator(Pc[sub], Qc[sub], kernel="thin_plate_spline", smoothing=len(sub) * 4.0)
    res0 = np.linalg.norm(lisse(Pc) - Qc, axis=1)
    ok = res0 < max(4.0, 3 * np.median(res0))
    Pc, Qc = Pc[ok], Qc[ok]
    print("cellules :", len(ok), "gardées :", int(ok.sum()), flush=True)

    # 4. plaque mince + validation croisée par blocs de 1 000 px (10 % des blocs tenus à l'écart)
    bloc = (Pc // 1000).astype(int)
    ids = bloc[:, 0] * 1000 + bloc[:, 1]
    rng = np.random.default_rng(1)
    test_blocs = rng.choice(np.unique(ids), max(1, len(np.unique(ids)) // 10), replace=False)
    te = np.isin(ids, test_blocs)
    tps_cv = RBFInterpolator(Pc[~te], Qc[~te], kernel="thin_plate_spline", smoothing=1.0, neighbors=200)
    err = np.linalg.norm(tps_cv(Pc[te]) - Qc[te], axis=1)
    tps = RBFInterpolator(Pc, Qc, kernel="thin_plate_spline", smoothing=1.0, neighbors=200)
    err_fit = np.linalg.norm(tps(Pc) - Qc, axis=1)
    rap = {"couples_bruts": int(len(P)), "cellules_gardees": int(len(Pc)),
           "erreur_validation_px": {"mediane": float(np.median(err)), "p90": float(np.percentile(err, 90)), "max": float(err.max()), "n": int(te.sum())},
           "erreur_ajustement_px": {"mediane": float(np.median(err_fit)), "p90": float(np.percentile(err_fit, 90))},
           "loc_m_par_px_approx": None}
    print(json.dumps(rap, indent=1), flush=True)
    np.savez_compressed(out / "points_appui.npz", didomena=Pc, loc=Qc)

    # 5. application à la vérité terrain
    gt = json.loads(GT.read_text(encoding="utf-8"))
    for key in ("places", "labels"):
        xy = np.array([e["xy"] for e in gt[key]], float)
        new = tps(xy)
        for e, v in zip(gt[key], new):
            e["xy_didomena"] = e["xy"]
            e["xy"] = [round(float(v[0]), 1), round(float(v[1]), 1)]
    gt.update(raster=str(LOC), width=L.width, height=L.height, m_par_px=None,
              note="xy = pixels (colonne, ligne) du JP2 LoC cs000052, recalés depuis le raster Didomena (xy_didomena) par plaque mince "
                   "sur points d'appui SIFT tirés de la gravure (scripts/recale_didomena_loc.py) ; silver : erreur dans rapport.json")
    (out / "f52_gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    (out / "rapport.json").write_text(json.dumps(rap, indent=1), encoding="utf-8")

    # contrôle visuel : 4 zones denses, Didomena (gauche) et LoC (droite) avec signes (cercles) et ancrages de noms (carrés)
    pl = np.array([e["xy_didomena"] for e in gt["places"]])
    zones = pl[np.random.default_rng(2).choice(len(pl), 4, replace=False)]
    for k, (cx, cy) in enumerate(zones):
        tiles = []
        for src, key, f in ((D, "xy_didomena", 1.0), (L, "xy", None)):
            if f is None:
                c = tps(np.array([[cx, cy]]))[0]
            else:
                c = (cx, cy)
            w = 500
            x0, y0 = int(c[0] - w), int(c[1] - w)
            im = Image.fromarray(np.moveaxis(src.read([1, 2, 3], window=Window(x0, y0, 2 * w, 2 * w), boundless=True, fill_value=255), 0, -1))
            d = ImageDraw.Draw(im)
            for e in gt["places"]:
                x, y = e[key][0] - x0, e[key][1] - y0
                if 0 <= x < 2 * w and 0 <= y < 2 * w:
                    d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(220, 0, 0), width=3)
            for e in gt["labels"]:
                x, y = e[key][0] - x0, e[key][1] - y0
                if 0 <= x < 2 * w and 0 <= y < 2 * w:
                    d.rectangle([x - 6, y - 6, x + 6, y + 6], outline=(0, 90, 255), width=3)
            tiles.append(im)
        dual = Image.new("RGB", (2010, 1000), "white")
        dual.paste(tiles[0], (0, 0))
        dual.paste(tiles[1], (1010, 0))
        dual.save(out / f"controle_{k}.jpg", quality=85)
    print("écrit :", out)


if __name__ == "__main__":
    main()
