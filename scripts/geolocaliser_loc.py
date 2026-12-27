"""Géolocalise les 174 feuilles de la Library of Congress (LoC) en les appariant à la carte de la BnF géoréférencée par l'IGN.

Généralisation de l'essai sur la feuille 9 (`geolocaliser_feuille.py`, même appariement) :
1. fenêtre de recherche : emplacement approximatif de la feuille, tiré des détections publiées par le stage (pixels et EPSG:2154) ;
2. carte BnF de l'IGN sur cette fenêtre (WMS de la Géoplateforme, grille du zoom 13, ~13 m au sol par pixel) ;
3. points d'appui : SIFT, homographie, appariement par tuile, un couple médian par cellule de 64 px (demi-résolution) ;
4. plaque mince pixels LoC -> Lambert-93 (EPSG:2154) ; erreur mesurée sur des blocs tenus à l'écart.

Sorties (`data/verites_terrain/geolocalisation_loc/`) :
- `points_appui/NNN.json` : points d'appui (px du JP2, m en EPSG:2154), homographie, `zone` fiable (px), erreur ;
- `geotiff/NNN.tif` : feuille redressée en EPSG:2154, 7,3 m/px, transparente hors de la zone fiable (non versionné) ;
- `rapport.csv` : une ligne par feuille.
Réutilisation : `px_vers_lambert(9)([[x, y], ...])` rend des coordonnées EPSG:2154 à partir de pixels du JP2.

Usage : uv run python -W ignore scripts/geolocaliser_loc.py [--feuilles 6 8 9] [--processus 2] [--sans-image | --images-seules]
"""
import argparse
import csv
import json
import math
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform
from shapely.geometry import MultiPoint, box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations_vers_loc import RACINE, lire
from geolocaliser_feuille import MONDE, plaque, points_appui

OUT = RACINE / "data/verites_terrain/geolocalisation_loc"
CACHE = RACINE / "outputs/geolocalisation_loc/bnf_ign"
DETECT = RACINE / "data/sources/depots_cocass_2026/detections_174_feuilles/cassini_symbols_yolass1.0.gpkg"
JP2 = "data/sources/cassini_loc/cs{:06d}.jp2"
WMS = ("https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS={}&STYLES="
       "&CRS=EPSG:3857&BBOX={:.6f},{:.6f},{:.6f},{:.6f}&WIDTH={}&HEIGHT={}&FORMAT=image/jpeg")
BNF, AN = "BNF-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI", "AN-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI"
# feuilles calées sur l'exemplaire du roi : planches regravées ou retouchées entre le tirage LoC et celui de la BnF (au moins 10 % de points d'appui en plus)
REGRAVEES = {4, 7, 21, 59, 76, 80, 92, 104, 105, 108, 109, 115, 124, 127, 129, 133, 136, 137, 138, 139, 142, 144, 146, 147, 148, 150, 151, 155, 159, 161, 162, 165, 166, 167, 168, 169, 173}
Z, RES, MARGE = 13, 7.3, 5000
PAS = 2 * MONDE / 2 ** Z  # côté d'une tuile, m Web Mercator


def emplacements():
    """Coin haut-gauche approximatif de chaque feuille (EPSG:2154), en supposant 7,3 m/px et le nord en haut."""
    r = {}
    with sqlite3.connect(f"file:{DETECT}?mode=ro", uri=True) as c:
        for f, px, g in c.execute("select sheet, bbox_px, geom from predictions"):
            e = np.frombuffer(g[8:40], "<f8")  # enveloppe de l'en-tête GeoPackage : minx, maxx, miny, maxy
            q = json.loads(px)
            r.setdefault(f, []).append((e[0] - RES * q[0], e[3] + RES * q[1]))
    return {f: np.median(v, 0) for f, v in r.items()}


def bloc_ign(x, y, nx, ny, couche=BNF):
    """nx x ny tuiles de 256 px à partir de la tuile (x, y) du zoom Z, en gris, en une seule requête."""
    u = WMS.format(couche, x * PAS - MONDE, MONDE - (y + ny) * PAS, (x + nx) * PAS - MONDE, MONDE - y * PAS, nx * 256, ny * 256)
    for essai in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=60) as r:
                im = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return im
        except OSError:
            pass
        time.sleep(2 ** essai)
    raise RuntimeError(f"bloc {x},{y} non reçu")


def carte_bnf(f, coin, taille, couche=BNF):
    """Carte BnF en gris sur la fenêtre de la feuille ; rend l'image et la tuile du coin haut-gauche."""
    x0, y1 = coin[0] - MARGE, coin[1] + MARGE
    x1, y0 = coin[0] + RES * taille[0] + MARGE, coin[1] - RES * taille[1] - MARGE
    X, Y = map(np.array, transform("EPSG:2154", "EPSG:3857", [x0, x1, x0, x1], [y0, y0, y1, y1]))
    a, b = int((X.min() + MONDE) // PAS), int((X.max() + MONDE) // PAS)
    c, d = int((MONDE - Y.max()) // PAS), int((MONDE - Y.min()) // PAS)
    p = CACHE / f"{f:03d}_{a}_{c}{'_an' if couche == AN else ''}.jpg"
    if not p.exists():
        pos = [(x, y, min(8, b + 1 - x), min(8, d + 1 - y)) for y in range(c, d + 1, 8) for x in range(a, b + 1, 8)]
        im = np.full(((d - c + 1) * 256, (b - a + 1) * 256), 255, np.uint8)
        with ThreadPoolExecutor(4) as ex:
            for (x, y, nx, ny), t in zip(pos, ex.map(lambda q: bloc_ign(*q, couche), pos)):
                im[(y - c) * 256:(y - c + ny) * 256, (x - a) * 256:(x - a + nx) * 256] = t
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), a, c


def zone_fiable(s, W, H):
    """Enveloppe des points d'appui, élargie de 300 px (~2 km) sans dépasser leur rectangle : au-delà, marges et mer sans contrôle."""
    z = MultiPoint(s).convex_hull.buffer(300).intersection(box(*(s.min(0) - 60), *(s.max(0) + 60))).intersection(box(0, 0, W - 1, H - 1))
    return np.array(z.simplify(5).exterior.coords)[:-1]


def modele(d):
    s, t = np.array(d["px"], float), np.array(d["lambert93"], float)
    return s, t, np.array(d["homographie"])


def px_vers_lambert(f):
    """Fonction px du JP2 -> EPSG:2154 pour la feuille f."""
    d = json.loads((OUT / f"points_appui/{f:03d}.json").read_text(encoding="utf-8"))
    s, t, H = modele(d)
    o = np.array(d["origine"])
    g = plaque(s, t - o, H)
    return lambda x: g(np.asarray(x, float)) + o


def redresser(f, s, t, H, zone):
    """Feuille redressée sur une grille Lambert-93 ; t et le coin rendu (x0, y1) sont relatifs à l'origine de la feuille."""
    with rasterio.open(RACINE / JP2.format(f)) as r:
        L = np.moveaxis(r.read([1, 2, 3]), 0, -1)
    masque = np.zeros(L.shape[:2], np.uint8)
    cv2.fillPoly(masque, [np.int32(zone)], 255)
    coins = plaque(s, t, H)(np.array(zone, float))
    x0, y1 = np.floor(coins[:, 0].min() / RES) * RES, np.ceil(coins[:, 1].max() / RES) * RES
    W, HH = int((coins[:, 0].max() - x0) / RES) + 1, int((y1 - coins[:, 1].min()) / RES) + 1
    pas = 32
    gx, gy = np.meshgrid(np.arange(0, W + pas, pas), np.arange(0, HH + pas, pas))
    inv = plaque(t, s, np.linalg.inv(H))(np.c_[(x0 + (gx.ravel() + .5) * RES), (y1 - (gy.ravel() + .5) * RES)])
    M = inv.reshape(*gx.shape, 2).astype(np.float32)
    jj, ii = np.mgrid[0:HH, 0:W].astype(np.float32) / pas
    mx, my = (cv2.remap(M[..., k], ii, jj, cv2.INTER_LINEAR) for k in (0, 1))
    return (cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderValue=(255, 255, 255)),
            cv2.remap(masque, mx, my, cv2.INTER_NEAREST, borderValue=0), x0, y1)


def ecrire_image(f):
    """Écrit geotiff/NNN.tif à partir de points_appui/NNN.json."""
    d = json.loads((OUT / f"points_appui/{f:03d}.json").read_text(encoding="utf-8"))
    s, t, H = modele(d)
    o = np.array(d["origine"])
    im, m, x0, y1 = redresser(f, s, t - o, H, d["zone"])
    p = OUT / f"geotiff/{f:03d}.tif"
    p.parent.mkdir(exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(p, "w", driver="GTiff", width=im.shape[1], height=im.shape[0], count=3, dtype="uint8", crs="EPSG:2154",
            transform=from_origin(x0 + o[0], y1 + o[1], RES, RES), tiled=True, blockxsize=512, blockysize=512, compress="JPEG", photometric="YCBCR", jpeg_quality=85) as w:
        w.write(np.moveaxis(im, -1, 0))
        w.write_mask(m)
        w.build_overviews([2, 4, 8, 16, 32], rasterio.enums.Resampling.average)


def refaire_image(f, coin=None, image=True):
    """Recalcule la zone fiable et l'image sans refaire l'appariement."""
    p = OUT / f"points_appui/{f:03d}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    with rasterio.open(RACINE / JP2.format(f)) as j:
        W, H = j.width, j.height
    z = zone_fiable(np.array(d["px"]), W, H)
    d["zone"] = z.round(1).tolist()
    r = {"exemplaire": "roi" if d["reference"].startswith(AN) else "BnF", **d["rapport"], "part_feuille": round(float(cv2.contourArea(np.float32(z)) / (W * H)), 3)}
    d["rapport"] = {k: r[k] for k in ("feuille", "etat", "exemplaire", *(k for k in r if k not in ("feuille", "etat", "exemplaire")))}
    p.write_text(json.dumps(d), encoding="utf-8")
    ecrire_image(f)
    return d["rapport"]


def traiter(f, coin, image=True):
    t0 = time.time()
    cv2.setNumThreads(2)
    J, _, _ = lire(RACINE / JP2.format(f), 2)
    couche = AN if f in REGRAVEES else BNF
    B, a, c = carte_bnf(f, coin, (J.shape[1] * 2, J.shape[0] * 2), couche)
    t_dl = time.time() - t0
    u = PAS / 256

    def bnf_vers_m(q):
        return np.array(transform("EPSG:3857", "EPSG:2154", (a * PAS - MONDE + q[:, 0] * u).tolist(), (MONDE - c * PAS - q[:, 1] * u).tolist())).T

    s, q, _ = points_appui(J, B, .4, 10000)
    t_pts = time.time() - t0 - t_dl
    if len(s) < 12:
        return {"feuille": f, "points": len(s), "etat": "échec : trop peu de points"}
    s, t = s * 2, bnf_vers_m(q)
    o = np.round(np.median(t, 0))
    H, ok = cv2.findHomography(s, t - o, cv2.RANSAC, 400)
    k = ok.ravel().astype(bool)
    s, t = s[k], t[k]
    num = ((s[:, 0] // 1024).astype(int) * 7 + (s[:, 1] // 1024).astype(int) * 3) % 10
    bloc = num == next((k for k in range(10) if 10 <= (num == k).sum() <= len(s) / 2), 0)  # blocs mis de côté ; le n° 0 sauf feuille presque vide
    e = np.hypot(*(plaque(s[~bloc], t[~bloc] - o, H)(s[bloc]) - (t[bloc] - o)).T) if bloc.sum() >= 5 and (~bloc).sum() >= 12 else np.array([np.nan])
    zone = zone_fiable(s, J.shape[1] * 2, J.shape[0] * 2)
    A = np.linalg.lstsq(np.c_[s, np.ones(len(s))], t - o, rcond=None)[0].T
    ech = math.sqrt(abs(np.linalg.det(A[:, :2])))
    med = lambda v, p: None if np.isnan(v).any() else round(float(np.percentile(v, p)), 1)
    prior = np.median(np.hypot(*(np.c_[coin[0] + RES * s[:, 0], coin[1] - RES * s[:, 1]] - t).T))
    r = {"feuille": f, "etat": "ok", "exemplaire": "roi" if couche == AN else "BnF", "points": len(s), "points_controle": int(bloc.sum()), "erreur_mediane_m": med(e, 50), "erreur_p90_m": med(e, 90),
         "erreur_max_m": med(e, 100), "part_feuille": round(float(cv2.contourArea(np.float32(zone)) / (J.size * 4)), 3), "echelle_m_px": round(ech, 3),
         "rotation_deg": round(math.degrees(math.atan2(A[1, 0], A[0, 0])), 2), "ecart_stage_approx_m": round(float(prior))}
    (OUT / "points_appui").mkdir(parents=True, exist_ok=True)
    (OUT / f"points_appui/{f:03d}.json").write_text(json.dumps({
        "jp2": JP2.format(f), "crs": "EPSG:2154", "reference": f"{couche} (WMS IGN, grille du zoom 13)", "script": "scripts/geolocaliser_loc.py",
        "rapport": r, "origine": o.tolist(), "homographie": H.tolist(), "zone": zone.round(1).tolist(), "px": s.round(1).tolist(), "lambert93": t.round(1).tolist()}), encoding="utf-8")
    if image:
        ecrire_image(f)
    r["secondes"] = f"{t_dl:.0f} carte, {t_pts:.0f} points, {time.time() - t0 - t_dl - t_pts:.0f} image"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feuilles", type=int, nargs="*")
    ap.add_argument("--processus", type=int, default=2)
    ap.add_argument("--sans-image", action="store_true")
    ap.add_argument("--images-seules", action="store_true", help="refait les images à partir des points d'appui déjà calculés")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pl = emplacements()
    lot = a.feuilles or [f for f in sorted(pl) if not (OUT / f"geotiff/{f:03d}.tif").exists()]
    print(len(lot), "feuilles", flush=True)
    with ProcessPoolExecutor(a.processus) as ex:
        fut = {ex.submit(refaire_image if a.images_seules else traiter, f, pl[f], not a.sans_image): f for f in lot}
        for n, x in enumerate(as_completed(fut), 1):
            try:
                r = x.result()
            except Exception as e:  # une feuille en échec ne doit pas arrêter les autres
                r = {"feuille": fut[x], "etat": f"échec : {type(e).__name__} {e}"}
            print(n, json.dumps(r, ensure_ascii=False), flush=True)
    lignes = [json.loads(p.read_text(encoding="utf-8"))["rapport"] for p in sorted((OUT / "points_appui").glob("*.json"))]
    with open(OUT / "rapport.csv", "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=list(max(lignes, key=len)))
        w.writeheader()
        w.writerows(lignes)


if __name__ == "__main__":
    main()
