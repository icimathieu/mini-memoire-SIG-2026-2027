"""Contrôle de complétude VT-12, étape 2 : candidats « signe oublié » et planches de vignettes.

Entrées : `outputs/controle_completude/detections/{feuille}_{stage,petitpierre}_x1.json` (scripts/controle_completude_detect.py).
Candidat = détection entièrement dans `zone_extraits`, dont le centre est à plus de 30 px du `centre` de toute annotation
et hors de toute `bbox_stage` (tolérance 5 px). Candidats à moins de 30 px les uns des autres fusionnés (meilleur score).
- strate `stage` : modèle du stage, conf >= 0.05 → tous revus ;
- strates `pp_grand` (côté max >= 16 px) et `pp_petit` (< 16 px) : détecteur de Petitpierre, conf >= 0.1, sans candidat
  du stage à moins de 30 px → échantillon aléatoire (graine 0) de 70 et 30 par feuille.
Sorties : `candidats_bruts.csv` (sans verdict), `planches/{feuille}_{strate}_NN.jpg` (vignettes 160 px JP2 agrandies ×2,5 ;
vert = annotations `bbox_stage`, rouge = candidat).
"""

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import rasterio
from shapely.geometry import box, shape
from shapely.prepared import prep

RACINE = Path(__file__).resolve().parents[1]
VT12 = RACINE / "data/verites_terrain/vt12"
OUT = RACINE / "outputs/controle_completude"
FEUILLES = ["f006", "f008", "f165"]
R_COUV = 30.0
TOL_BOITE = 5.0
ECHANT = {"pp_grand": 70, "pp_petit": 30}
VIGN, ZOOM, COLS, LIGNES = 160, 2.5, 4, 4


def dist_boites(p: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance de chaque point p (n, 2) à chaque rectangle B (m, 4 xywh), 0 à l'intérieur."""
    dx = np.maximum(np.maximum(B[None, :, 0] - p[:, None, 0], 0), p[:, None, 0] - (B[None, :, 0] + B[None, :, 2]))
    dy = np.maximum(np.maximum(B[None, :, 1] - p[:, None, 1], 0), p[:, None, 1] - (B[None, :, 1] + B[None, :, 3]))
    return np.sqrt(dx ** 2 + dy ** 2)


def fusionne(dets: list[dict]) -> list[dict]:
    garde: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(np.hypot(d["cx"] - g["cx"], d["cy"] - g["cy"]) > R_COUV for g in garde):
            garde.append(d)
    return garde


def candidats(feuille: str, vt: dict, tag: str, conf: float) -> list[dict]:
    zone = prep(shape(vt.get("zone_extraits", vt["zone_annotee"])))
    C = np.array([a["centre"] for a in vt["annotations"]])
    B = np.array([a["bbox_stage"] for a in vt["annotations"]])
    det = json.loads((OUT / f"detections/{feuille}_{tag}.json").read_text())
    names = det["names"]
    out = []
    for d in det["detections"]:
        if d["score"] < conf:
            continue
        x, y, w, h = d["bbox"]
        if not zone.contains(box(x, y, x + w, y + h)):
            continue
        p = np.array([[x + w / 2, y + h / 2]])
        dc = float(np.sqrt(((C - p) ** 2).sum(1)).min())
        db = float(dist_boites(p, B).min())
        if dc <= R_COUV or db <= TOL_BOITE:
            continue
        out.append({"cx": x + w / 2, "cy": y + h / 2, "bbox": d["bbox"], "score": d["score"],
                    "classe_modele": names[str(d["cls"])] if tag.startswith("stage") else "",
                    "dist_centre_annot": round(dc, 1), "dist_bbox_stage": round(db, 1)})
    return fusionne(out)


def planche(img: np.ndarray, vt: dict, cands: list[dict], chemin: Path) -> None:
    B = [a["bbox_stage"] for a in vt["annotations"]]
    T = int(VIGN * ZOOM)
    pl = np.full((LIGNES * (T + 22), COLS * T, 3), 255, np.uint8)
    for i, c in enumerate(cands):
        x, y, w, h = c["bbox"]
        s = max(VIGN, int(max(w, h)) + 40)
        x0, y0 = int(c["cx"] - s / 2), int(c["cy"] - s / 2)
        v = np.full((s, s, 3), 255, np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(img.shape[1], x0 + s), min(img.shape[0], y0 + s)
        v[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        f = T / s
        v = cv2.resize(v, (T, T), interpolation=cv2.INTER_CUBIC)
        for bx, by, bw, bh in B:
            if bx + bw < x0 or by + bh < y0 or bx > x0 + s or by > y0 + s:
                continue
            cv2.rectangle(v, (int((bx - x0) * f), int((by - y0) * f)), (int((bx + bw - x0) * f), int((by + bh - y0) * f)),
                          (0, 170, 0), 1)
        cv2.rectangle(v, (int((x - x0) * f), int((y - y0) * f)), (int((x + w - x0) * f), int((y + h - y0) * f)),
                      (230, 0, 0), 1)
        r, k = divmod(i, COLS)
        oy, ox = r * (T + 22), k * T
        pl[oy + 22:oy + 22 + T, ox:ox + T] = v
        cv2.rectangle(pl, (ox, oy + 22), (ox + T - 1, oy + 22 + T - 1), (120, 120, 120), 1)
        lab = f"{c['id']} {c['score']:.2f} {c['classe_modele'][:10]}"
        cv2.putText(pl, lab, (ox + 3, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(chemin), pl[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    (OUT / "planches").mkdir(parents=True, exist_ok=True)
    lignes = []
    resume = {}
    for feuille in FEUILLES:
        vt = json.loads((VT12 / f"{feuille}.json").read_text())
        with rasterio.open(RACINE / vt["images"][0]["file_name"]) as src:
            img = np.ascontiguousarray(np.moveaxis(src.read([1, 2, 3]), 0, -1))
        st = candidats(feuille, vt, "stage_x1", 0.05)
        pp = candidats(feuille, vt, "petitpierre_x1", 0.10)
        pp = [c for c in pp if all(np.hypot(c["cx"] - s["cx"], c["cy"] - s["cy"]) > R_COUV for s in st)]
        strates = {"stage": st,
                   "pp_grand": [c for c in pp if max(c["bbox"][2:]) >= 16],
                   "pp_petit": [c for c in pp if max(c["bbox"][2:]) < 16]}
        resume[feuille] = {"annotations": len(vt["annotations"]), **{k: len(v) for k, v in strates.items()}}
        rng = random.Random(0)
        for strate, cs in strates.items():
            n = ECHANT.get(strate)
            revus = cs if n is None or len(cs) <= n else rng.sample(cs, n)
            revus = sorted(revus, key=lambda c: (c["cy"], c["cx"]))
            par = COLS * LIGNES
            for j, c in enumerate(revus):
                c["id"] = f"{feuille[1:]}{strate[0]}{'g' if strate == 'pp_grand' else ''}{j:03d}"
                c["planche"] = f"{feuille}_{strate}_{j // par:02d}.jpg"
            for k in range(0, len(revus), par):
                planche(img, vt, revus[k:k + par], OUT / "planches" / f"{feuille}_{strate}_{k // par:02d}.jpg")
            for c in revus:
                x, y, w, h = c["bbox"]
                lignes.append({"feuille": feuille, "id": c["id"], "strate": strate, "n_strate": len(cs),
                               "n_revus_strate": len(revus), "x": round(x, 1), "y": round(y, 1), "w": round(w, 1),
                               "h": round(h, 1), "score": c["score"], "classe_modele_stage": c["classe_modele"],
                               "dist_centre_annot": c["dist_centre_annot"], "dist_bbox_stage": c["dist_bbox_stage"],
                               "planche": c["planche"]})
        print(feuille, resume[feuille], flush=True)
    with open(OUT / "candidats_bruts.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(lignes[0]))
        wr.writeheader()
        wr.writerows(lignes)
    (OUT / "resume_candidats.json").write_text(json.dumps(resume, indent=1))


if __name__ == "__main__":
    main()
