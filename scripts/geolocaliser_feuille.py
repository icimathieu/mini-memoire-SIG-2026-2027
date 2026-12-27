"""Géolocalise une feuille de la Library of Congress (LoC) en l'appariant à la carte de la BnF géoréférencée par l'IGN (essai sur la feuille 9).

Même principe que `recale_didomena_loc.py` (feuille 52) : les deux images viennent des mêmes cuivres gravés, donc
1. homographie globale (SIFT + RANSAC) ; 2. appariement local par tuile ; 3. un couple médian par cellule de 64 px ;
4. plaque mince sur les écarts à l'homographie ; erreur mesurée sur des blocs tenus à l'écart.

Puis comparaison avec le géoréférencement du stage (`Cassini_009_LoC.geotiff`), sur une référence indépendante des deux :
les églises actuelles de la BD TOPO de l'IGN, face aux clochers annotés de VT-12.

Entrées : JP2 LoC ; `outputs/calage_f009/bnf_ign/*.tif` (WMTS IGN découpé avec gdal_translate, EPSG:3857, ~19 m/px) ;
`outputs/calage_f009/eglises_bdtopo.json` (WFS IGN, BDTOPO_V3:batiment, nature = Eglise, EPSG:2154).
Sorties (`outputs/calage_f009/`) : `tuiles/{nous,stage}/z/x/y.webp` (Web Mercator, zooms 9 à 14), `points.json`, `rapport.json`.
Usage : uv run python scripts/geolocaliser_feuille.py
"""
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations_vers_loc import RACINE, couples, lire, sift

OUT = RACINE / "outputs/calage_f009"
JP2 = RACINE / "data/sources/cassini_loc/cs000009.jp2"
GEOTIFF = RACINE / "data/sources/depots_cocass_2026/donnees/sheet009/Cassini_009_LoC.geotiff"
VT = RACINE / "data/verites_terrain/vt12/f009.json"
STAGE = RACINE / "data/intermediaires/stage_vecteurs_loc/f009.json"
Z, MONDE = 14, 20037508.342789244


def points_appui(J, B, f=.6, n=20000, marge=40):
    """J : LoC en gris à demi-résolution ; B : carte BnF en gris. Rend les couples (px J, px B) et l'homographie."""
    with ThreadPoolExecutor(2) as ex:
        (ka, da), (kb, db) = ex.map(lambda z: sift(z, n), [cv2.resize(z, None, fx=f, fy=f, interpolation=3) for z in (J, B)])
    p, q = couples(ka, da, kb, db, .8)
    H, ok = cv2.findHomography(p / f, q / f, cv2.RANSAC, 12)
    P = 400

    def tuile(xy):
        x, y = xy
        A = J[y:y + P, x:x + P]
        c = cv2.perspectiveTransform(np.float32([[[x, y], [x + P, y], [x, y + P], [x + P, y + P]]]), H)[0]
        x0, y0 = np.maximum(c.min(0) - marge, 0).astype(int)
        x1, y1 = np.maximum(c.max(0) + marge, 0).astype(int)
        C = B[y0:y1, x0:x1]
        if min(A.shape) < 80 or C.size == 0 or min(C.shape) < 80:
            return None
        s, t = couples(*sift(A, 2500), *sift(C, 2500), .8)
        if len(s) < 10:
            return None
        M, k = cv2.estimateAffine2D(s, t, ransacReprojThreshold=2.5)
        if M is None or k.sum() < 10:
            return None
        k = k.ravel().astype(bool)
        return s[k] + [x, y], t[k] + [x0, y0]

    pos = [(x, y) for y in range(0, J.shape[0], P) for x in range(0, J.shape[1], P)]
    with ThreadPoolExecutor(6) as ex:
        r = [z for z in ex.map(tuile, pos) if z]
    s, t = (np.concatenate([z[i] for z in r]).astype(float) for i in (0, 1))
    cel = {}
    for i, k in enumerate(map(tuple, (s // 64).astype(int))):
        cel.setdefault(k, []).append(i)
    pt = np.array([[*np.median(s[i], 0), *np.median(t[i], 0)] for i in cel.values() if len(i) >= 2])
    ecart = np.hypot(*(pt[:, 2:] - cv2.perspectiveTransform(pt[None, :, :2], H)[0]).T)
    pt = pt[ecart < marge]
    print(f"global {int(ok.sum())}/{len(p)} ; tuiles {len(r)}/{len(pos)} ; couples {len(s)} ; cellules {len(pt)}", flush=True)
    return pt[:, :2], pt[:, 2:], H


def plaque(a, b, H):
    """Transformation a -> b : homographie + plaque mince locale sur les écarts."""
    f = RBFInterpolator(a / 1000, b - cv2.perspectiveTransform(a[None], H)[0], neighbors=40, smoothing=1e-3, kernel="thin_plate_spline")
    return lambda x: cv2.perspectiveTransform(np.asarray(x, float)[None], H)[0] + f(np.asarray(x, float) / 1000)


def tuiles(img, nom, tx, ty):
    """img : RGBA alignée sur la grille Web Mercator au zoom Z, coin haut-gauche = tuile (tx, ty)."""
    for z in range(Z, 8, -1):
        d = OUT / "tuiles" / nom / str(z)
        for j in range(0, img.shape[0], 256):
            for i in range(0, img.shape[1], 256):
                t = img[j:j + 256, i:i + 256]
                if t[..., 3].any():
                    p = d / str(tx + i // 256) / f"{ty + j // 256}.webp"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p), cv2.cvtColor(t, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_WEBP_QUALITY, 82])
        # zoom précédent : on réaligne sur une grille paire, puis on divise par deux
        g, h = (tx % 2) * 256, (ty % 2) * 256
        W, HH = img.shape[1] + g, img.shape[0] + h
        img = np.pad(img, ((h, -HH % 512), (g, -W % 512), (0, 0)))
        img = cv2.resize(img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        tx, ty = tx // 2, ty // 2


def main():
    cv2.setNumThreads(4)
    a, tr = merge([rasterio.open(f) for f in sorted((OUT / "bnf_ign").glob("*.tif"))])
    B = cv2.cvtColor(np.moveaxis(a[:3], 0, -1), cv2.COLOR_RGB2GRAY)
    J, _, _ = lire(JP2, 2)
    s, t, H = points_appui(J, B)
    bloc = ((s[:, 0] // 512).astype(int) * 7 + (s[:, 1] // 512).astype(int) * 3) % 10 == 0
    lat = math.atan(math.sinh((tr.f + tr.e * B.shape[0] / 2) / 6378137))
    sol = tr.a * math.cos(lat)  # m au sol par px BnF
    e = np.hypot(*(plaque(s[~bloc], t[~bloc], H)(s[bloc]) - t[bloc]).T) * sol
    rap = {"erreur_appariement_m": {"n": int(bloc.sum()), "mediane": round(float(np.median(e)), 1), "p90": round(float(np.percentile(e, 90)), 1), "max": round(float(e.max()), 1)}}

    # images redressées, sur la grille Web Mercator du zoom 14
    with rasterio.open(JP2) as f:
        L = np.moveaxis(f.read([1, 2, 3]), 0, -1)
    coins = plaque(s, t, H)(np.float64([[0, 0], [J.shape[1], 0], [0, J.shape[0]], [J.shape[1], J.shape[0]]]))
    X, Y = tr.c + coins[:, 0] * tr.a, tr.f + coins[:, 1] * tr.e
    res = 2 * MONDE / 2 ** Z / 256
    tx, ty = int((X.min() + MONDE) // (res * 256)), int((MONDE - Y.max()) // (res * 256))
    nx, ny = int((X.max() + MONDE) // (res * 256)) - tx + 1, int((MONDE - Y.min()) // (res * 256)) - ty + 1
    x0, y0 = tx * res * 256 - MONDE, MONDE - ty * res * 256
    W, HH, pas = nx * 256, ny * 256, 16
    gx, gy = np.meshgrid(np.arange(0, W + pas, pas), np.arange(0, HH + pas, pas))
    bx, by = (x0 + (gx + .5) * res - tr.c) / tr.a, (y0 - (gy + .5) * res - tr.f) / tr.e  # px BnF
    inv = plaque(t, s, np.linalg.inv(H))(np.c_[bx.ravel(), by.ravel()]) * 2  # px JP2 pleine résolution
    M = inv.reshape(*gx.shape, 2).astype(np.float32)
    jj, ii = np.mgrid[0:HH, 0:W].astype(np.float32) / pas
    mx, my = (cv2.remap(M[..., k], ii, jj, cv2.INTER_LINEAR) for k in (0, 1))
    Lb = np.dstack([L, np.full(L.shape[:2], 255, np.uint8)])
    tuiles(cv2.remap(Lb, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)), "nous", tx, ty)
    with rasterio.open(GEOTIFF) as f:
        G = np.zeros((4, HH, W), np.uint8)
        src = np.concatenate([f.read(), np.full((1, f.height, f.width), 255, np.uint8)])
        reproject(src, G, src_transform=f.transform, src_crs=f.crs, dst_transform=from_origin(x0, y0, res, res), dst_crs="EPSG:3857", resampling=Resampling.bilinear)
        geo = f.transform
    G[3] = np.where(G[:3].max(0) > 0, G[3], 0)
    tuiles(np.moveaxis(G, 0, -1), "stage", tx, ty)

    # comparaison : clochers annotés (pied du signe) contre églises actuelles
    d = json.loads(VT.read_text(encoding="utf-8"))
    noms = {c["id"]: c["name"] for c in d["categories"]}
    st = {x["id_gpkg"]: x["bbox_m"] for x in json.loads(STAGE.read_text(encoding="utf-8"))["annotations"]}
    clo = [x for x in d["annotations"] if noms[x["category_id"]] == "clocher" and "id_gpkg" in x]
    c = np.array([x["centre"] for x in clo])
    w = plaque(s, t, H)(c / 2)
    px, py = transform("EPSG:3857", "EPSG:2154", tr.c + (w[:, 0]) * tr.a, tr.f + (w[:, 1]) * tr.e)
    m = np.array([st[x["id_gpkg"]] for x in clo])
    pos = {"nous": np.c_[px, py], "stage": np.c_[(m[:, 0] + m[:, 2]) / 2, (m[:, 1] + m[:, 3]) / 2]}
    eg = np.array([np.mean(np.array(f["geometry"]["coordinates"][0][0])[:, :2], 0) for f in json.loads((OUT / "eglises_bdtopo.json").read_text())["features"]])
    # même église retenue pour les deux calages : la plus proche de la moyenne des deux positions, réciproquement, à moins de 800 m
    moy = (pos["nous"] + pos["stage"]) / 2
    biais = np.zeros(2)
    for _ in range(10):  # décalage commun (le centre du signe n'est pas le pied du clocher), estimé en alternance
        dist, k = cKDTree(eg).query(moy - biais)
        _, r = cKDTree(moy - biais).query(eg)
        ok = (dist < 800) & (r[k] == np.arange(len(k)))
        biais = np.median(moy[ok] - eg[k[ok]], 0)
    rap["eglises"] = {"clochers": len(clo), "apparies": int(ok.sum()), "decalage_commun_m": biais.round().tolist()}
    for n, p in pos.items():
        v = p[ok] - eg[k[ok]]
        b = np.median(v, 0)
        rap["eglises"][n] = {"decalage_median_m": b.round().tolist(),
                             "distance_mediane_m": round(float(np.median(np.hypot(*v.T)))),
                             "dispersion_mediane_m": round(float(np.median(np.hypot(*(v - b).T)))), "dispersion_p90_m": round(float(np.percentile(np.hypot(*(v - b).T), 90)))}
    dn, ds = (np.hypot(*(pos[n][ok] - eg[k[ok]] - np.median(pos[n][ok] - eg[k[ok]], 0)).T) for n in ("nous", "stage"))
    rap["eglises"]["part_ou_nous_plus_proche"] = round(float((dn < ds).mean()), 3)
    dd = np.hypot(*(pos["nous"] - pos["stage"]).T)
    rap["ecart_entre_les_deux_m"] = {"mediane": round(float(np.median(dd))), "p90": round(float(np.percentile(dd, 90)))}
    # 24 clochers répartis sur la feuille, là où les deux calages s'écartent le plus dans chaque case d'une grille 6 x 4
    I = np.where(ok)[0]
    case = np.c_[c[I, 0] // (L.shape[1] / 6), c[I, 1] // (L.shape[0] / 4)].astype(int)
    pts = []
    for cc in sorted(set(map(tuple, case)), key=lambda q: (q[1], q[0])):
        i = I[(case == cc).all(1)]
        i = i[np.argsort(dd[i])[len(i) // 2]]
        lon, lat = transform("EPSG:2154", "EPSG:4326", [eg[k[i], 0]], [eg[k[i], 1]])
        pts.append({"lat": lat[0], "lon": lon[0], "ecart_m": round(float(dd[i])), "nous_m": round(float(np.hypot(*(pos["nous"][i] - eg[k[i]])))), "stage_m": round(float(np.hypot(*(pos["stage"][i] - eg[k[i]]))))})
    lon, lat = transform("EPSG:2154", "EPSG:4326", eg[:, 0].tolist(), eg[:, 1].tolist())
    (OUT / "points.json").write_text(json.dumps({"points": pts, "eglises": np.round(np.c_[lat, lon], 6).tolist()}), encoding="utf-8")
    (OUT / "rapport.json").write_text(json.dumps(rap, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rap, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
