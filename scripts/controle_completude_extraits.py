"""Contrôle de complétude VT-12, contrôle inverse : 5 extraits du stage tirés au hasard par feuille (graine 0),
redessinés sur le JP2 LoC avec toutes les annotations VT-12 (`bbox_stage`, vert) et l'emprise de l'extrait (bleu).
Sorties : `outputs/controle_completude/extraits/{feuille}_{extrait}.jpg` (~1 100 px de large).
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import rasterio

RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs/controle_completude/extraits"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for feuille in ["f006", "f008", "f165"]:
        vt = json.loads((RACINE / f"data/verites_terrain/vt12/{feuille}.json").read_text())
        emp = json.loads((RACINE / f"data/intermediaires/stage_cocass_loc/{feuille}_loc.json").read_text())["emprises"]
        with rasterio.open(RACINE / vt["images"][0]["file_name"]) as src:
            img = np.ascontiguousarray(np.moveaxis(src.read([1, 2, 3]), 0, -1))
        for e in random.Random(0).sample(emp, 5):
            P = np.array(e["polygone"])
            x0, y0 = np.floor(P.min(0)).astype(int) - 20
            x1, y1 = np.ceil(P.max(0)).astype(int) + 20
            x0, y0 = max(0, x0), max(0, y0)
            v = img[y0:y1, x0:x1].copy()
            f = 1100 / v.shape[1]
            v = cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            for a in vt["annotations"]:
                bx, by, bw, bh = a["bbox_stage"]
                if bx + bw < x0 or by + bh < y0 or bx > x1 or by > y1:
                    continue
                cv2.rectangle(v, (int((bx - x0) * f), int((by - y0) * f)), (int((bx + bw - x0) * f), int((by + bh - y0) * f)),
                              (0, 170, 0), 2)
            cv2.polylines(v, [((P - [x0, y0]) * f).astype(np.int32)], True, (0, 0, 230), 2)
            nom = Path(e["extrait"]).stem
            cv2.imwrite(str(OUT / f"{feuille}_{nom}.jpg"), v[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(feuille, nom, f"échelle {e['echelle']:.2f}", f"{x1 - x0}×{y1 - y0} px JP2")


if __name__ == "__main__":
    main()
