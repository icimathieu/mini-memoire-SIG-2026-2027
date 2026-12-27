"""VT-12 : boîtes des signes à taille fixe par classe, sur les feuilles LoC et sur les images synthétiques.

Règle (décision de Mathieu, 2026-12-15) : une seule règle partout, une boîte de **taille fixe par classe centrée sur le signe**.
Les tailles sont **recalculées sur les boîtes tracées à la main** par le stage (F6, F8, F165, gold) : largeur et hauteur médianes
de chaque classe, en px du JP2 LoC (rectangles, pas des carrés). Les classes de taille variable (bourg, ville, autre) gardent
leur boîte quand elle existe.

Application :
- F6, F8, F9, F165 : boîte fixe autour du centre de la boîte du stage, sur la feuille entière. Source (depuis le 2026-12-26) :
  annotations vectorielles publiées, reportées en px du JP2 (`data/intermediaires/stage_vecteurs_loc/`, `scripts/annotations_vers_loc.py`).
  Avant, on n'avait que les signes vus dans les extraits (`stage_cocass_loc/`) : 184 de moins, tous hors des extraits ;
- F9 = jeu de test : elle n'entre pas dans le calcul des tailles, qui reste celui du 2026-12-15 (extraits F6, F8, F165) ;
- oublis (`data/intermediaires/complements_vt12.json` et `complements_yolass.json`) : ajoutés seulement une fois relus (`revue.statut` = valide), règle `ajout_relu` ;
- F52 : boîte fixe autour de nos points Didomena recalés sur la LoC (`data/intermediaires/f52_didomena_loc/f52_gt.json`) ;
  bourgs et villes : boîte du stage la plus proche (< 30 px), sinon taille médiane gold ; « autre » : carré de taille générique ;
- synthétiques (`fsynth_detailed`) : les images sont dessinées à des zooms différents. On estime le zoom de chaque image
  (rapport médian entre ses boîtes et la taille gold de leur classe, corrigé du rapport propre à chaque icône), puis on
  remplace chaque boîte par la taille fixe de sa classe × ce zoom, au même centre ; une boîte coupée par le bord de l'image
  est ancrée sur son côté intérieur, puis rognée.

Classe « cabane » supprimée (décision de Mathieu, 2026-12-27) : 14 de ses 21 signes réels sont les tentes du Camp du Drap d'Or (F6), et les
7 autres ne suffisent pas à évaluer une classe. Ses signes passent en « autre » en gardant leur boîte (`classe_stage` = cabane). Les numéros
des autres classes ne bougent pas : le 12 reste vide, pour rester comparable aux modèles du stage (17 classes).

Sorties (`data/verites_terrain/vt12/`) : `tailles_classes.json`, `f006.json`, `f008.json`, `f052.json`, `f165.json`,
`f009.json` (COCO, une image = le JP2 entier, + `zone_extraits` : polygones des extraits du stage), `synthetiques.json` (COCO).

Usage : uv run python scripts/build_vt12.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

RACINE = Path(__file__).resolve().parents[1]
STAGE = RACINE / "data/intermediaires/stage_cocass_loc"
F52 = RACINE / "data/intermediaires/f52_didomena_loc/f52_gt.json"
SYNTH = RACINE / "data/sources/cocass_release/Cocass/fsynth_detailed.json"
OUT = RACINE / "data/verites_terrain/vt12"
VECT = RACINE / "data/intermediaires/stage_vecteurs_loc"
COMPL = [RACINE / "data/intermediaires" / n for n in ("complements_vt12.json", "complements_yolass.json")]
GOLD = ["f006", "f008", "f165"]  # tailles calculées sur ces feuilles
FEUILLES_GOLD = GOLD + ["f009"]
VARIABLES = {"bourg", "ville", "autre"}
FUSION = {"cabane": "autre"}
N_MIN = 5  # en dessous, la médiane n'a pas de sens


def charge(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ecrire(p, d):
    """Fond la classe supprimée dans « autre », puis écrit le COCO."""
    ids = {c["name"]: c["id"] for c in d["categories"]}
    for a in d["annotations"]:
        for avant, apres in FUSION.items():
            if a["category_id"] == ids[avant]:
                a.update(category_id=ids[apres], classe_stage=avant)
    d["categories"] = [c for c in d["categories"] if c["name"] not in FUSION]
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def boite(cx, cy, w, h, W=None, H=None):
    x, y = cx - w / 2, cy - h / 2
    if W is not None:
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        x, y, w, h = x0, y0, x1 - x0, y1 - y0
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feuilles = {f: charge(STAGE / f"{f}_loc.json") for f in GOLD + ["f052"]}
    cats = feuilles["f006"]["categories"]
    noms = {c["id"]: c["name"] for c in cats}
    ids = {v: k for k, v in noms.items()}

    # 1. tailles fixes = médianes gold (boîtes non tronquées)
    mesures = defaultdict(list)
    for f in GOLD:
        for a in feuilles[f]["annotations"]:
            if not a["tronquee"]:
                mesures[a["category_id"]].append(a["bbox"][2:])
    fixes = {k: np.array(v) for k, v in mesures.items() if noms[k] not in VARIABLES and len(v) >= N_MIN}
    tailles = {}
    for k in sorted(noms):
        m = np.array(mesures.get(k, np.zeros((0, 2))))
        entree = {"classe": noms[k], "n_gold": len(m), **({"fondue_dans": FUSION[noms[k]]} if noms[k] in FUSION else {})}
        if k in fixes:
            entree.update(regle="fixe", w=round(float(np.median(m[:, 0])), 1), h=round(float(np.median(m[:, 1])), 1))
        else:
            entree["regle"] = "variable"
            if len(m):
                entree.update(w_med=round(float(np.median(m[:, 0])), 1), h_med=round(float(np.median(m[:, 1])), 1))
        tailles[k] = entree
    toutes = np.concatenate(list(fixes.values()))
    generique = round(float(np.median(np.sqrt(toutes[:, 0] * toutes[:, 1]))), 1)
    (OUT / "tailles_classes.json").write_text(json.dumps({
        "regle": "boîte de taille fixe par classe, centrée sur le signe ; tailles = largeur et hauteur médianes des boîtes "
                 "tracées à la main sur F6, F8, F165 (stage 2024), en px du JP2 LoC (~7,3 m/px)",
        "classes_variables": sorted(VARIABLES), "n_min": N_MIN,
        "autre_sans_boite_carre_px": generique,
        "tailles": [tailles[k] for k in sorted(tailles)]}, ensure_ascii=False, indent=1), encoding="utf-8")

    def taille(k):
        t = tailles[k]
        return (t["w"], t["h"]) if t["regle"] == "fixe" else None

    rapport = {}

    # 2. F6, F8, F9, F165 : annotations vectorielles, feuille entière
    ajouts = defaultdict(list)
    for code, d in (x for p in COMPL if p.exists() for x in charge(p)["decisions"].items()):
        if d.get("revue", {}).get("statut") == "valide":
            ajouts[d["feuille"]] += [(code, x) for x in d.get("ajouts", [])]
    for f in FEUILLES_GOLD:
        d = charge(VECT / f"{f}.json")
        img = d["images"][0]
        W, H = img["width"], img["height"]
        anns, cpt = [], defaultdict(int)
        for a in d["annotations"]:
            t = taille(a["category_id"])
            b, regle = (boite(*a["centre"], *t, W, H), "fixe") if t else (a["bbox"], "variable")
            cpt[regle] += 1
            anns.append({"id": len(anns), "image_id": 0, "category_id": a["category_id"], "bbox": b,
                         "area": round(b[2] * b[3], 2), "iscrowd": 0, "regle": regle, "bbox_stage": a["bbox"],
                         "centre": a["centre"], "id_gpkg": a["id_gpkg"]})
        for code, x in ajouts[f]:
            k = ids[x["classe"]]
            tt = tailles[k]
            t = taille(k) or (tt.get("w_med", generique), tt.get("h_med", generique))
            b = boite(*x["centre"], *t, W, H)
            cpt["ajout_relu"] += 1
            anns.append({"id": len(anns), "image_id": 0, "category_id": k, "bbox": b, "area": round(b[2] * b[3], 2),
                         "iscrowd": 0, "regle": "ajout_relu", "centre": x["centre"], "candidat": code})
        out = {"info": {"description": f"VT-12 {f} : signes du stage (gold) sur le JP2 LoC, boîtes à taille fixe par classe",
                        "script": "scripts/build_vt12.py", "date": "2026-12-27", "role": "test" if f == "f009" else "entraînement ou test"},
               "images": [img], "categories": cats, "annotations": anns, "zone_annotee": "feuille entière"}
        if f in feuilles:
            zone = unary_union([Polygon(e["polygone"]) for e in feuilles[f]["emprises"]])
            out.update(zone_extraits=mapping(zone), part_feuille_extraits=round(zone.area / (W * H), 3))
        ecrire(OUT / f"{f}.json", out)
        rapport[f] = {"signes": len(anns), **cpt}

    # 3. F52 : nos points Didomena recalés
    g = charge(F52)
    W, H = g["width"], g["height"]
    stage52 = [(a["category_id"], a["bbox"]) for a in feuilles["f052"]["annotations"]
               if noms[a["category_id"]] in ("bourg", "ville")]
    cs = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for _, b in stage52]) if stage52 else np.zeros((0, 2))
    anns, cpt = [], defaultdict(int)
    for p in g["places"]:
        k = ids[p["cls"]]
        cx, cy = p["xy"]
        t = taille(k)
        if t:
            b, regle = boite(cx, cy, *t, W, H), "fixe"
        elif p["cls"] in ("bourg", "ville"):
            dist = np.hypot(*(cs - [cx, cy]).T) if len(cs) else np.array([np.inf])
            j = int(np.argmin(dist))
            if dist[j] < 30:
                b, regle = stage52[j][1], "variable_boite_stage"
            else:
                tt = tailles[k]
                b, regle = boite(cx, cy, tt["w_med"], tt["h_med"], W, H), "variable_mediane_gold"
        else:
            b, regle = boite(cx, cy, generique, generique, W, H), "autre_carre_generique"
        cpt[regle] += 1
        anns.append({"id": len(anns), "image_id": 0, "category_id": k, "bbox": b, "area": round(b[2] * b[3], 2),
                     "iscrowd": 0, "regle": regle, "place": p["id"], "centre": p["xy"]})
    out = {"info": {"description": "VT-12 f052 : lieux Didomena recalés sur le JP2 LoC (silver), boîtes à taille fixe par classe",
                    "script": "scripts/build_vt12.py", "date": "2026-12-15"},
           "images": [{"id": 0, "file_name": "data/sources/cassini_loc/cs000052.jp2", "width": W, "height": H}],
           "categories": cats, "annotations": anns, "zone_annotee": "feuille entière"}
    ecrire(OUT / "f052.json", out)
    rapport["f052"] = {"signes": len(anns), **cpt}

    # 4. synthétiques
    s = charge(SYNTH)
    im = {i["id"]: i for i in s["images"]}
    bord = lambda a: (a["bbox"][0] <= 1 or a["bbox"][1] <= 1 or a["bbox"][0] + a["bbox"][2] >= im[a["image_id"]]["width"] - 1
                      or a["bbox"][1] + a["bbox"][3] >= im[a["image_id"]]["height"] - 1)
    rap = defaultdict(list)  # (image, classe) -> rapport brut taille / gold
    for a in s["annotations"]:
        t = taille(a["category_id"])
        if t and not bord(a):
            rap[a["image_id"]].append((a["category_id"], np.sqrt(a["bbox"][2] * a["bbox"][3] / (t[0] * t[1]))))
    z0 = {i: np.median([r for _, r in v]) for i, v in rap.items()}
    icone = defaultdict(list)
    for i, v in rap.items():
        for c, r in v:
            icone[c].append(r / z0[i])
    f_icone = {c: float(np.median(v)) for c, v in icone.items()}
    zoom = {i: float(np.median([r / f_icone[c] for c, r in v])) for i, v in rap.items()}
    z_def = float(np.median(list(zoom.values())))
    anns, n_def = [], 0
    for a in s["annotations"]:
        i = im[a["image_id"]]
        W, H = i["width"], i["height"]
        x, y, w, h = a["bbox"]
        t = taille(a["category_id"])
        if not t:
            anns.append({**a, "regle": "variable", "bbox_stage": a["bbox"], "centre": [round(x + w / 2, 2), round(y + h / 2, 2)]}); continue
        z = zoom.get(a["image_id"], z_def)
        nw, nh = t[0] * z, t[1] * z
        cx, cy = x + w / 2, y + h / 2
        if x <= 1 and w < nw: cx = x + w - nw / 2           # coupée à gauche : on garde le bord droit
        if x + w >= W - 1 and w < nw: cx = x + nw / 2       # coupée à droite
        if y <= 1 and h < nh: cy = y + h - nh / 2
        if y + h >= H - 1 and h < nh: cy = y + nh / 2
        b = boite(cx, cy, nw, nh, W, H)
        anns.append({**a, "bbox": b, "area": round(b[2] * b[3], 2), "regle": "fixe_x_zoom", "bbox_stage": a["bbox"], "centre": [round(x + w / 2, 2), round(y + h / 2, 2)]})
    for i in im:
        n_def += i not in zoom
    out = {"info": {"description": "VT-12 synthétiques : fsynth_detailed du stage, boîtes à taille fixe par classe × zoom de l'image",
                    "script": "scripts/build_vt12.py", "date": "2026-12-15", "facteur_icone": {noms[c]: round(v, 3) for c, v in f_icone.items()},
                    "zoom_par_image": {str(k): round(v, 3) for k, v in zoom.items()}, "zoom_par_defaut": round(z_def, 3)},
           "images": [{**i, "file_name": "data/sources/cocass_release/Cocass/images/" + i["file_name"]} for i in s["images"]],
           "categories": cats, "annotations": anns}
    ecrire(OUT / "synthetiques.json", out)
    zz = np.array(list(zoom.values()))
    rapport["synthetiques"] = {"images": len(im), "signes": len(anns), "images_zoom_par_defaut": n_def,
                               "zoom_p10_med_p90": [round(float(v), 2) for v in np.percentile(zz, [10, 50, 90])],
                               "facteur_icone": {noms[c]: round(v, 2) for c, v in f_icone.items()}}
    (OUT / "rapport.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rapport, ensure_ascii=False, indent=1))
    for k in sorted(tailles):
        print(tailles[k])
    print("autre (F52) carré", generique)


if __name__ == "__main__":
    main()
