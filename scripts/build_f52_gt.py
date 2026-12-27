"""Vérité terrain T1-T4 de la feuille 52 de Cassini, en pixels du raster Didomena, + découpage en tuiles 1280 × 1280.

Source : *A GIS reconstruction of the Cassini « Carte de France » sheet No. 52* (GeoHistoricalData EHESS/IGN/UCA, 2019,
doi:10.25721/65a8-5q97, CC BY 3.0 FR) — `data/sources/cassini_f52_didomena/cassini52_total/qgis_project/data/`.

- Lieux (T1-T2) : `relative_entities` (lieux ponctuels) + `triangulated_entities` (chefs-lieux : clochers, bourgs, villes…),
  classe ramenée aux 17 classes du modèle du stage.
- Toponymes (T3) : `relative_entities_labels` (`etiquette`, point d'ancrage = début du texte, `p_taille`) + étiquettes des
  chefs-lieux (`Etiquette_1`/`Etiquette_2`, `X_etiquette`/`Y_etiquette`, `Taille_Police`).
- Liens (T4) : `id_lieu` → `relative_entities.id` ; pour un chef-lieu, l'étiquette est portée par le lieu lui-même.

Sorties (`data/intermediaires/f52_didomena_bnf/`) : `f52_gt.json` (lieux, toponymes, liens en pixels de la feuille), `tiles.json` (index des tuiles),
`tiles/*.jpg` (images, non versionnées), `apercu_tuile.jpg` (contrôle visuel d'une tuile).

Usage : uv run python scripts/build_f52_gt.py [--tile 1280] [--stride 1280]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw

SRC = Path("data/sources/cassini_f52_didomena/cassini52_total/qgis_project/data")
OUT = Path("data/intermediaires/f52_didomena_bnf")
CLASSES = ["hameau", "moulin_a_eau", "clocher", "chateau", "abbaye", "maison", "chapelle", "bourg", "calvaire_ou_oratoire",
           "gentilhommiere", "justice", "ville", "cabane", "prieure", "moulin_a_vent", "fort", "autre"]
TYPE2CLS = {"Hameau": "hameau", "Maison": "maison", "Moulin à eau": "moulin_a_eau", "Château": "chateau", "Chapelle": "chapelle",
            "Autre": "autre", "Gentilhommière": "gentilhommiere", "Calvaire ou Oratoire": "calvaire_ou_oratoire", "Cabane": "cabane",
            "Abbaye": "abbaye", "Justice": "justice", "Clocher": "clocher", "Prieuré": "prieure", "Port": "autre",
            "Moulin à vent": "moulin_a_vent",
            # chefs-lieux (typecart)
            "clocher": "clocher", "hameau": "hameau", "bourg": "bourg", "ville": "ville", "abbaye": "abbaye", "autre": "autre",
            "château": "chateau", "chapelle": "chapelle"}


def load(name: str) -> list[dict]:
    return json.loads((SRC / f"{name}.geojson").read_text(encoding="utf-8"))["features"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--stride", type=int, default=1280)
    a = ap.parse_args()
    (OUT / "tiles").mkdir(parents=True, exist_ok=True)

    src = rasterio.open(SRC / "original_georeferenced.tif")
    inv, res = ~src.transform, src.res[0]

    def px(x: float, y: float) -> list[float]:
        c, r = inv * (x, y)
        return [round(c, 1), round(r, 1)]

    places, labels = [], []
    for f in load("relative_entities"):
        p = f["properties"]
        places.append({"id": f"r{p['id']}", "cls": TYPE2CLS[p["type"]], "type_src": p["type"], "xy": px(*f["geometry"]["coordinates"]),
                       "incertain": bool(p["incertain"]), "ruine": bool(p["ruine"]), "nom": p["nom"], "source": "relative_entities"})
    for f in load("relative_entities_labels"):
        p = f["properties"]
        txt = (p["etiquette"] or "").strip()
        if not txt or txt == "-":
            continue
        labels.append({"id": f"l{p['uid']}", "text": " ".join(txt.split()), "xy": px(*f["geometry"]["coordinates"]),
                       "taille": p["p_taille"], "visible": bool(p["visible"]), "incertain": bool(p["incertain"]),
                       "place": f"r{p['id_lieu']}", "lignes": 1, "source": "relative_entities_labels"})
    for f in load("triangulated_entities"):
        p = f["properties"]
        if p.get("b_nonpresent"):
            continue
        pid = f"t{p['gid']}"
        places.append({"id": pid, "cls": TYPE2CLS.get(p["typecart"], "autre"), "type_src": p["typecart"], "xy": px(*f["geometry"]["coordinates"]),
                       "incertain": bool(p.get("b_incert")), "ruine": False, "nom": p["nomcart"], "source": "triangulated_entities"})
        t1, t2 = (p.get("Etiquette_1") or "").strip(), (p.get("Etiquette_2") or "").strip()
        if t1 and p.get("X_etiquette"):
            labels.append({"id": f"lt{p['gid']}", "text": " ".join((t1 + (" " + t2 if t2 else "")).split()),
                           "xy": px(p["X_etiquette"], p["Y_etiquette"]), "taille": p.get("Taille_Police"), "visible": True,
                           "incertain": bool(p.get("b_incert")), "place": pid, "lignes": 2 if t2 else 1, "source": "triangulated_entities"})

    ids = {p["id"] for p in places}
    orphans = [lb for lb in labels if lb["place"] not in ids]
    linked = {lb["place"] for lb in labels if lb["place"] in ids}
    gt = {"source": "Didomena doi:10.25721/65a8-5q97 (CC BY 3.0 FR)", "raster": str(SRC / "original_georeferenced.tif"),
          "width": src.width, "height": src.height, "m_par_px": res, "classes": CLASSES, "places": places, "labels": labels,
          "note": "xy = pixels (colonne, ligne) du raster ; toponyme : point d'ancrage = début du texte ; pas de boîte englobante"}
    (OUT / "f52_gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")

    # tuiles
    tiles = []
    for r0 in range(0, src.height - a.tile // 4, a.stride):
        for c0 in range(0, src.width - a.tile // 4, a.stride):
            w = rasterio.windows.Window(c0, r0, min(a.tile, src.width - c0), min(a.tile, src.height - r0))
            inside = lambda xy: c0 <= xy[0] < c0 + w.width and r0 <= xy[1] < r0 + w.height  # noqa: E731
            P = [p["id"] for p in places if inside(p["xy"])]
            L = [lb["id"] for lb in labels if inside(lb["xy"])]
            if not P and not L:
                continue
            arr = src.read([1, 2, 3], window=w, boundless=True, fill_value=255)
            name = f"f52_r{r0:05d}_c{c0:05d}.jpg"
            Image.fromarray(np.moveaxis(arr, 0, -1)).save(OUT / "tiles" / name, quality=92)
            tiles.append({"file": name, "col0": c0, "row0": r0, "width": int(w.width), "height": int(w.height), "places": P, "labels": L})
    (OUT / "tiles.json").write_text(json.dumps(tiles, ensure_ascii=False), encoding="utf-8")

    # contrôle visuel de la tuile la plus dense en toponymes
    t = max(tiles, key=lambda t: len(t["labels"]))
    im = Image.open(OUT / "tiles" / t["file"]).convert("RGB")
    d = ImageDraw.Draw(im)
    P = {p["id"]: p for p in places}
    sh = lambda xy: (xy[0] - t["col0"], xy[1] - t["row0"])  # noqa: E731
    for lid in t["labels"]:
        lb = next(x for x in labels if x["id"] == lid)
        lx, ly = sh(lb["xy"])
        if lb["place"] in P:
            ex, ey = sh(P[lb["place"]]["xy"])
            d.line([lx, ly, ex, ey], fill=(0, 170, 0), width=3)
        d.ellipse([lx - 6, ly - 6, lx + 6, ly + 6], fill=(0, 0, 255))
        d.text((lx + 8, ly + 4), lb["text"], fill=(0, 0, 255))
    for pid in t["places"]:
        ex, ey = sh(P[pid]["xy"])
        d.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], outline=(220, 0, 0), width=3)
        d.text((ex - 20, ey + 9), P[pid]["cls"], fill=(220, 0, 0))
    im.save(OUT / "apercu_tuile.jpg", quality=88)

    from collections import Counter
    print(f"raster {src.width} × {src.height} px ({res:.2f} m/px)")
    print(f"lieux {len(places)} ; toponymes {len(labels)} (orphelins {len(orphans)}) ; lieux nommés {len(linked)} ; sans nom {len(places) - len(linked)}")
    print("classes :", dict(Counter(p["cls"] for p in places).most_common()))
    print(f"tuiles {len(tiles)} ({a.tile} px, pas {a.stride}) ; aperçu : {OUT / 'apercu_tuile.jpg'} ({t['file']}, {len(t['labels'])} toponymes)")


if __name__ == "__main__":
    main()
