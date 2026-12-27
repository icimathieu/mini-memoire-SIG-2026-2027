"""Vignettes des noms de la feuille 52 pour l'étape 3 en mode oracle (on donne le vrai rectangle, il ne reste qu'à lire).

Découpe `cs000052.jp2` autour du rectangle du nom (`data/verites_terrain/vt1234/f52.json`), avec une marge (14 px en haut et en bas, 22 à gauche,
34 à droite : le nom gravé est souvent plus long que le nom redessiné), agrandie 3 fois. Échantillon tiré au hasard (graine fixe), noms « non visibles » et lectures incertaines de Didomena écartés.
Sortie : OUT/<id>.png + OUT/noms.json. Usage : uv run python scripts/vignettes_noms.py [--n 500] [--out outputs/lecture_oracle/vignettes]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import rasterio

RACINE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--marge", type=int, nargs=3, default=[14, 22, 34], help="haut et bas, gauche, droite")
ap.add_argument("--out", type=Path, default=RACINE / "outputs/lecture_oracle/vignettes")
a = ap.parse_args()
d = json.loads((RACINE / "data/verites_terrain/vt1234/f52.json").read_text(encoding="utf-8"))
noms = [q for q in d["annotations"] if q["category_id"] == 17 and q["visible"] and not q["incertain"]]
rng = np.random.default_rng(2026)
lot = [noms[i] for i in rng.permutation(len(noms))[: a.n]]
with rasterio.open(RACINE / d["images"][0]["file_name"]) as j:
    I = np.moveaxis(j.read(), 0, -1)[..., ::-1]
a.out.mkdir(parents=True, exist_ok=True)
for q in lot:
    x, y, w, h = q["bbox"]
    mv, mg, md = a.marge
    v = I[max(0, int(y - mv)):int(y + h + mv), max(0, int(x - mg)):int(x + w + md)]
    cv2.imwrite(str(a.out / f"{q['id']}.png"), cv2.resize(v, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
(a.out / "noms.json").write_text(json.dumps([{k: q[k] for k in ("id", "texte", "type", "lignes", "cale", "bbox")} for q in lot], ensure_ascii=False, indent=0), encoding="utf-8")
print(len(noms), "noms lisibles ;", len(lot), "tirés", dict(Counter(q["type"] for q in lot)))
