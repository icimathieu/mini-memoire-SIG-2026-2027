"""Contrôle la géolocalisation des feuilles LoC sur une référence indépendante : les églises actuelles de la BD TOPO (IGN).

Sur les cinq feuilles annotées (6, 8, 9, 52, 165), chaque clocher de VT-12 est placé par notre calage (`px_vers_lambert`) et par celui
du stage (`bbox_m` de `stage_vecteurs_loc`), puis associé à la même église. On retire à chaque calage son décalage médian : le centre
du signe est gravé au-dessus du pied du clocher. Églises : WFS IGN, BDTOPO_V3:batiment, nature = Eglise (France seulement).

Sortie : `data/verites_terrain/geolocalisation_loc/controle_eglises.json`. Usage : uv run python -W ignore scripts/controler_geolocalisation.py
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from geolocaliser_loc import OUT, RACINE, px_vers_lambert

WFS = "https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=BDTOPO_V3:batiment&OUTPUTFORMAT=application/json&SRSNAME=EPSG:2154&COUNT=5000&CQL_FILTER="


def eglises(b):
    f = f"nature='Eglise' AND BBOX(geometrie,{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f},'EPSG:2154')"
    with urllib.request.urlopen(urllib.request.Request(WFS + urllib.parse.quote(f), headers={"User-Agent": "python"}), timeout=90) as r:
        return np.array([np.mean(np.array(x["geometry"]["coordinates"][0][0])[:, :2], 0) for x in json.load(r)["features"]])


def feuille(f):
    d = json.loads((RACINE / f"data/verites_terrain/vt12/f{f:03d}.json").read_text(encoding="utf-8"))
    st = json.loads((RACINE / f"data/intermediaires/stage_vecteurs_loc/f{f:03d}.json").read_text(encoding="utf-8"))
    k = {c["id"]: c["name"] for c in d["categories"]}
    v = [a for a in st["annotations"] if k.get(a["category_id"]) == "clocher"]  # mêmes signes, mêmes centres pour les deux calages
    m = np.array([a["bbox_m"] for a in v])
    pos = {"nous": px_vers_lambert(f)([a["centre"] for a in v]), "stage": np.c_[(m[:, 0] + m[:, 2]) / 2, (m[:, 1] + m[:, 3]) / 2]}
    eg = eglises([*(pos["nous"].min(0) - 1500), *(pos["nous"].max(0) + 1500)])
    moy, biais = (pos["nous"] + pos["stage"]) / 2, np.zeros(2)
    for _ in range(10):
        dist, i = cKDTree(eg).query(moy - biais)
        _, r = cKDTree(moy - biais).query(eg)
        ok = (dist < 800) & (r[i] == np.arange(len(i)))
        biais = np.median(moy[ok] - eg[i[ok]], 0)
    res, e = {"feuille": f, "clochers": len(v), "apparies": int(ok.sum())}, {}
    for n, p in pos.items():
        q = p[ok] - eg[i[ok]]
        e[n] = np.hypot(*(q - np.median(q, 0)).T)
        res[n] = {"decalage_m": np.median(q, 0).round().tolist(), "brut_median_m": round(float(np.median(np.hypot(*q.T)))),
                  "residuel_median_m": round(float(np.median(e[n]))), "residuel_p90_m": round(float(np.percentile(e[n], 90)))}
    res["part_nous_plus_proche"] = round(float((e["nous"] < e["stage"]).mean()), 2)
    return res, e


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as ex:
        r = list(ex.map(feuille, (6, 8, 9, 52, 165)))
    t = {n: np.concatenate([e[n] for _, e in r]) for n in ("nous", "stage")}
    tout = {"clochers_apparies": len(t["nous"]), "part_nous_plus_proche": round(float((t["nous"] < t["stage"]).mean()), 2),
            **{n: {"residuel_median_m": round(float(np.median(x))), "residuel_p90_m": round(float(np.percentile(x, 90)))} for n, x in t.items()}}
    (OUT / "controle_eglises.json").write_text(json.dumps({"ensemble": tout, "feuilles": [x for x, _ in r]}, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in [*(x for x, _ in r), tout]:
        print(json.dumps(x, ensure_ascii=False))
