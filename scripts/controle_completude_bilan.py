"""Contrôle de complétude VT-12, étape 3 : fusion des verdicts (revue visuelle) et estimation des signes oubliés.

Entrées : `outputs/controle_completude/candidats_bruts.csv` et `verdicts.txt` (une ligne par candidat :
`id verdict [classe] ; remarque`, verdict a / b / c, suffixe « ? » = doute).
Sorties : `candidats.csv` (candidats + verdict), `bilan.json` (estimations par feuille).
Estimation : strate « stage » revue en entier ; strates Petitpierre extrapolées (proportion de l'échantillon × effectif).
Fourchette : basse = verdicts « a » sûrs ; haute = « a » + « a? ».
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs/controle_completude"


def main() -> None:
    verdicts = {}
    for ligne in (OUT / "verdicts.txt").read_text().splitlines():
        if not ligne.strip() or ligne.startswith("#"):
            continue
        tete, _, remarque = ligne.partition(";")
        champs = tete.split()
        v = champs[0], champs[1], (champs[2] if len(champs) > 2 else "")
        verdicts[v[0]] = {"verdict": v[1].rstrip("?"), "doute": v[1].endswith("?"), "classe_signe": v[2],
                          "remarque": remarque.strip()}
    lignes = list(csv.DictReader(open(OUT / "candidats_bruts.csv")))
    for r in lignes:
        r.update(verdicts[r["id"]])
    with open(OUT / "candidats.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(lignes[0]))
        wr.writeheader()
        wr.writerows(lignes)

    resume = json.loads((OUT / "resume_candidats.json").read_text())
    bilan = {}
    for feuille, res in resume.items():
        b = {"annotations": res["annotations"], "strates": {}, "classes_a": Counter(), "classes_a_doute": Counter()}
        bas = haut = 0.0
        for strate in ["stage", "pp_grand", "pp_petit"]:
            rs = [r for r in lignes if r["feuille"] == feuille and r["strate"] == strate]
            n_tot = res[strate]
            c = Counter((r["verdict"], r["doute"]) for r in rs)
            a_sur, a_doute = c[("a", False)], c[("a", True)]
            f = n_tot / len(rs) if rs else 0
            b["strates"][strate] = {"candidats": n_tot, "revus": len(rs), "a": a_sur, "a?": a_doute,
                                    "b": c[("b", False)] + c[("b", True)], "c": c[("c", False)] + c[("c", True)],
                                    "facteur": round(f, 2), "estim_a_bas": round(a_sur * f, 1),
                                    "estim_a_haut": round((a_sur + a_doute) * f, 1)}
            bas += a_sur * f
            haut += (a_sur + a_doute) * f
            for r in rs:
                if r["verdict"] == "a":
                    (b["classes_a_doute"] if r["doute"] else b["classes_a"])[r["classe_signe"]] += 1
        n = res["annotations"]
        b["estim_oublies"] = [round(bas), round(haut)]
        b["completude"] = [round(n / (n + haut), 3), round(n / (n + bas), 3)]
        b["classes_a"] = dict(b["classes_a"].most_common())
        b["classes_a_doute"] = dict(b["classes_a_doute"].most_common())
        bilan[feuille] = b
        print(feuille, json.dumps(b, ensure_ascii=False))
    (OUT / "bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1))
    cartes(lignes)


def cartes(lignes: list[dict]) -> None:
    """Vue d'ensemble par feuille (2 000 px de large) : zone annotée (bleu), annotations (vert),
    signes oubliés sûrs (rouge) et douteux (orange)."""
    import cv2
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling

    racine = OUT.parents[1]
    for feuille in ["f006", "f008", "f165"]:
        vt = json.loads((racine / f"data/verites_terrain/vt12/{feuille}.json").read_text())
        with rasterio.open(racine / vt["images"][0]["file_name"]) as src:
            k = 2000 / src.width
            h = int(src.height * k)
            im = np.ascontiguousarray(np.moveaxis(src.read([1, 2, 3], out_shape=(3, h, 2000),
                                                           resampling=Resampling.average), 0, -1))
        z = vt.get("zone_extraits", vt["zone_annotee"])
        polys = z["coordinates"] if z["type"] == "MultiPolygon" else [z["coordinates"]]
        for p in polys:
            for anneau in p:
                cv2.polylines(im, [(np.array(anneau) * k).astype(np.int32)], True, (0, 0, 230), 2)
        for a in vt["annotations"]:
            cv2.circle(im, (int(a["centre"][0] * k), int(a["centre"][1] * k)), 2, (0, 150, 0), -1)
        for r in lignes:
            if r["feuille"] == feuille and r["verdict"] == "a":
                c = (int((float(r["x"]) + float(r["w"]) / 2) * k), int((float(r["y"]) + float(r["h"]) / 2) * k))
                cv2.circle(im, c, 9, (255, 140, 0) if r["doute"] else (230, 0, 0), 3)
        cv2.imwrite(str(OUT / f"carte_{feuille}.jpg"), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
