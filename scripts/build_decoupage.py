"""Découpage 80 / 10 / 10 des étapes 1-2 (signes et classes), sur les cinq feuilles de VT-12.

L'unité est un **bloc de 1 280 px** : chaque bloc va en entier à l'entraînement, à la validation ou au test. Aucune tuile d'entraînement ne
touche un bloc de validation ou de test, donc aucun signe n'est partagé (le découpage du stage, par extraits qui se chevauchent, en partageait 99 %).
Le tirage (graine fixe, échanges de blocs) rapproche de 80 / 10 / 10 à la fois le total, chaque feuille et chaque classe.
- **entraînement** : + les 2 925 images synthétiques du stage (jamais en validation ni en test) ;
- **validation** : choix de l'époque ;
- **test** : noté au niveau de la feuille (`detecter_feuilles.py` puis `noter_feuilles.py`), chaque signe compte une fois. Les blocs de test de la
  feuille 52 servent aussi aux étapes 3-4 et à toute la chaîne (elle seule porte les noms et les liens).
Tuiles de 640 px du JP2, à pleine résolution (pas de 320 px à l'entraînement, 640 en validation) ; une boîte est gardée si au moins 50 % est dans la tuile.

Sortie : `data/verites_terrain/vt12/decoupage/{train,val,test}.json` (COCO ; tuile = `feuille`, `x`, `y`) et `decoupage.json` (blocs, effectifs).
Avec `--yolo DOSSIER` : écrit aussi images et étiquettes au format YOLO (non versionnées).
Usage : uv run python scripts/build_decoupage.py [--yolo data/yolo/decoupage]
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
VT = RACINE / "data/verites_terrain/vt12"
OUT = VT / "decoupage"
FEUILLES = ["f006", "f008", "f009", "f052", "f165"]
T, BLOC, PART, VISIBLE = 640, 1280, .1, .5


def charge(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def bloc(f, a):
    return f, int(a["centre"][0] // BLOC), int(a["centre"][1] // BLOC)


def tirer_blocs(F, rng):
    """{bloc: partie} ; recherche locale : on change ou on échange des blocs tant que l'écart aux 10 % baisse."""
    blocs = sorted({bloc(f, a) for f in FEUILLES for a in F[f]["annotations"]})
    ix = {b: k for k, b in enumerate(blocs)}
    M = np.zeros((len(blocs), 17 + len(FEUILLES) + 1))  # classes, feuilles, total
    for n, f in enumerate(FEUILLES):
        for a in F[f]["annotations"]:
            M[ix[bloc(f, a)], [a["category_id"], 17 + n, -1]] += 1
    tot = M.sum(0)
    M, tot = M[:, tot > 0], tot[tot > 0]
    poids = np.minimum(np.sqrt(tot) / 5, 4)  # une classe de 23 signes compte moins qu'une de 5 000
    poids[-1] = 20

    def cout(e):
        c = 0
        for k in (1, 2):
            p = M[e == k].sum(0) / tot
            c += (poids * np.abs(p - PART)).sum() + 2 * (p == 0).sum()
        return c

    mieux = (1e9, None)
    for _ in range(6):
        e = rng.choice(3, len(blocs), p=[1 - 2 * PART, PART, PART])
        c = cout(e)
        for _ in range(12000):
            g = e.copy()
            if rng.random() < .5:
                g[rng.integers(len(blocs))] = rng.integers(3)
            else:
                a, b = rng.integers(len(blocs), size=2)
                g[a], g[b] = g[b], g[a]
            d = cout(g)
            if d < c:
                e, c = g, d
        if c < mieux[0]:
            mieux = (c, e)
    return dict(zip(blocs, np.array(["train", "val", "test"])[mieux[1]].tolist()))


def etiquettes(ann, x, y):
    B = np.array([a["bbox"] for a in ann], float).reshape(-1, 4)
    c = np.stack([np.clip(B[:, 0] - x, 0, T), np.clip(B[:, 1] - y, 0, T), np.clip(B[:, 0] + B[:, 2] - x, 0, T), np.clip(B[:, 1] + B[:, 3] - y, 0, T)], 1)
    w, h = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    return [(ann[i]["category_id"], [round(float(v), 2) for v in (c[i, 0], c[i, 1], w[i], h[i])]) for i in np.where(w * h >= VISIBLE * B[:, 2] * B[:, 3])[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    F = {f: charge(VT / f"{f}.json") for f in FEUILLES}
    cats = F["f006"]["categories"]
    blocs = tirer_blocs(F, rng)
    S = {"train": [], "val": []}  # (nom, feuille, x, y, L, H, étiquettes)
    for f in FEUILLES:
        im = F[f]["images"][0]
        W, H = im["width"], im["height"]
        V = [(i * BLOC, j * BLOC) for (g, i, j), p in blocs.items() if g == f and p == "val"]
        R = V + [(i * BLOC, j * BLOC) for (g, i, j), p in blocs.items() if g == f and p == "test"]
        for y in range(0, H - T + 1, T // 2):
            for x in range(0, W - T + 1, T // 2):
                if any(x < u + BLOC and x + T > u and y < v + BLOC and y + T > v for u, v in R):
                    continue
                e = etiquettes(F[f]["annotations"], x, y)
                if e or rng.random() < .1:  # quelques tuiles vides (mer, marges, forêt)
                    S["train"].append((f"{f}_{x}_{y}.jpg", f, x, y, T, T, e))
        for u, v in V:
            for y in (v, v + T):
                for x in (u, u + T):
                    if x < W and y < H:
                        x1, y1 = min(x, W - T), min(y, H - T)
                        S["val"].append((f"{f}_{x1}_{y1}.jpg", f, x1, y1, T, T, etiquettes(F[f]["annotations"], x1, y1)))
    synth = charge(VT / "synthetiques.json")
    par = {}
    for q in synth["annotations"]:
        par.setdefault(q["image_id"], []).append((q["category_id"], q["bbox"]))
    for i in synth["images"]:
        S["train"].append((Path(i["file_name"]).name, "synthetique", 0, 0, i["width"], i["height"], par.get(i["id"], [])))
    OUT.mkdir(exist_ok=True)
    nom = {c["id"]: c["name"] for c in cats}
    eff = {}
    for s, L in S.items():
        d = {"info": {"description": f"Découpage étapes 1-2 : {s}", "script": "scripts/build_decoupage.py"}, "images": [], "annotations": [], "categories": cats}
        for k, (n, f, x, y, w, h, e) in enumerate(L):
            d["images"].append({"id": k, "file_name": n, "feuille": f, "x": x, "y": y, "width": w, "height": h})
            for c, b in e:
                d["annotations"].append({"id": len(d["annotations"]), "image_id": k, "category_id": c, "bbox": b, "area": round(b[2] * b[3], 2), "iscrowd": 0})
        (OUT / f"{s}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(s, dict(Counter(i["feuille"] for i in d["images"])), len(d["annotations"]), "boîtes")
    d = {"info": {"description": "Découpage étapes 1-2 : test, signes des blocs de test, en px de la feuille", "script": "scripts/build_decoupage.py", "bloc_px": BLOC,
                  "blocs": [b for b, p in blocs.items() if p == "test"]}, "images": [], "annotations": [], "categories": cats}
    par_feuille = {}
    for k, f in enumerate(FEUILLES):
        d["images"].append({**F[f]["images"][0], "id": k, "feuille": f})
        for q in F[f]["annotations"]:
            p = blocs[bloc(f, q)]
            eff.setdefault(nom[q["category_id"]], Counter())[p] += 1
            par_feuille.setdefault(f, Counter())[p] += 1
            if p == "test":
                d["annotations"].append({"id": len(d["annotations"]), "image_id": k, "category_id": q["category_id"], "bbox": q["bbox"], "area": round(q["bbox"][2] * q["bbox"][3], 2), "iscrowd": 0})
    (OUT / "test.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    for q in synth["annotations"]:
        eff.setdefault(nom[q["category_id"]], Counter())["synthetique"] += 1
    (OUT / "decoupage.json").write_text(json.dumps({"graine": 2026, "tuile_px": T, "bloc_px": BLOC, "blocs": {p: [b for b, q in blocs.items() if q == p] for p in ("train", "val", "test")},
                                                    "signes_par_classe": eff, "signes_par_feuille": par_feuille}, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, c in par_feuille.items():
        print(f, dict(c), {p: f"{100 * c[p] / sum(c.values()):.0f} %" for p in ("train", "val", "test")})
    print(f"{'classe':22s}{'train':>7s}{'val':>6s}{'test':>6s}{'synth':>7s}")
    for n in [c["name"] for c in cats]:
        e = eff.get(n, Counter())
        print(f"{n:22s}{e['train']:7d}{e['val']:6d}{e['test']:6d}{e['synthetique']:7d}")
    print({s: sum(e[s] for e in eff.values()) for s in ("train", "val", "test", "synthetique")})
    if a.yolo:
        import cv2
        import rasterio
        for s, L in S.items():
            (a.yolo / "images" / s).mkdir(parents=True, exist_ok=True)
            (a.yolo / "labels" / s).mkdir(parents=True, exist_ok=True)
        for f in FEUILLES:
            with rasterio.open(RACINE / F[f]["images"][0]["file_name"]) as j:
                I = np.moveaxis(j.read(), 0, -1)[..., ::-1]
            for s, L in S.items():
                for n, g, x, y, *_ in L:
                    if g == f:
                        cv2.imwrite(str(a.yolo / "images" / s / n), I[y:y + T, x:x + T], [cv2.IMWRITE_JPEG_QUALITY, 95])
        for s, L in S.items():
            for n, g, x, y, w, h, e in L:
                p = a.yolo / "images" / s / n
                if g == "synthetique" and not p.exists():
                    os.link(RACINE / "data/sources/cocass_release/Cocass/images" / n, p)
                (a.yolo / "labels" / s / (Path(n).stem + ".txt")).write_text("".join(
                    f"{c} {(b[0] + b[2] / 2) / w:.6f} {(b[1] + b[3] / 2) / h:.6f} {b[2] / w:.6f} {b[3] / h:.6f}\n" for c, b in e))
        noms = {c: nom.get(c, "vide") for c in range(17)}
        (a.yolo / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in noms.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
