"""Carte des zones de densité de la feuille 52 (peu dense, moyenne, dense), mêmes zones que `liage_baseline.py`.

Sortie : `outputs/densites/f52.png` et `f52.json` (seuils, surface et effectifs de chaque zone). Usage : uv run python scripts/carte_densites.py
"""
import json

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

from liage_baseline import RACINE, VT, niveaux_zones

COUL, NOMS = ["#4c9be8", "#f2b134", "#d1495b"], ["peu dense", "moyenne", "dense"]
d = json.loads(VT.read_text(encoding="utf-8"))
W, H = d["images"][0]["width"], d["images"][0]["height"]
signes = np.array([a["centre"] for a in d["annotations"] if a["category_id"] != 17], float)
noms = np.array([a["ancre_didomena"] for a in d["annotations"] if a["category_id"] == 17], float)
tous = np.vstack([signes, noms])
niv, g = niveaux_zones(tous, W, H)
hist = np.histogram2d(tous[:, 1], tous[:, 0], bins=[np.arange(niv.shape[0] + 1) * g, np.arange(niv.shape[1] + 1) * g])[0]
dens = gaussian_filter(hist, 6) * (1000 / g) ** 2
q = np.quantile(dens[dens > 5], [.5, .9])


def compte(P):
    k = niv[(P[:, 1] // g).astype(int).clip(0, niv.shape[0] - 1), (P[:, 0] // g).astype(int).clip(0, niv.shape[1] - 1)].clip(0, 2)
    return np.bincount(k, minlength=3).tolist()


surf = [round(100 * float((niv == k).sum() / (niv >= 0).sum()), 1) for k in range(3)]
r = {"case_px": g, "sigma_cases": 6, "seuils_objets_par_million_px": q.round(1).tolist(), "seuils_objets_par_km2": (q / 1e6 / (7.3e-3 ** 2)).round(2).tolist(),
     "surface_pct": dict(zip(NOMS, surf)), "signes": dict(zip(NOMS, compte(signes))), "noms": dict(zip(NOMS, compte(noms)))}
OUT = RACINE / "outputs/densites"
OUT.mkdir(exist_ok=True)
(OUT / "f52.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(r, ensure_ascii=False, indent=1))
im = cv2.cvtColor(cv2.imread(str(RACINE / d["images"][0]["file_name"]), cv2.IMREAD_REDUCED_GRAYSCALE_4), cv2.COLOR_GRAY2RGB)
c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in COUL], np.uint8)
z = cv2.resize(niv.astype(np.int16), None, fx=g / 4, fy=g / 4, interpolation=cv2.INTER_NEAREST)[: im.shape[0], : im.shape[1]]
v = im.copy()
v[z >= 0] = (.55 * im[z >= 0] + .45 * c[z[z >= 0]]).astype(np.uint8)
fig, ax = plt.subplots(figsize=(10, 6.9))
ax.imshow(v)
ax.axis("off")
ax.legend(handles=[Patch(color=k, label=f"{n} ({s:.0f} % de la surface)") for k, n, s in zip(COUL, NOMS, surf)], loc="lower center", bbox_to_anchor=(.5, -.07), ncol=3, frameon=False, fontsize=12)
fig.savefig(OUT / "f52.png", dpi=150, bbox_inches="tight", facecolor="white")
