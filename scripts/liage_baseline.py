"""Baseline de liage en mode oracle sur VT-1234 (F52, LoC, silver).

Oracle : on donne les **vraies** boîtes des signes et les **vrais** rectangles des noms (comme si détection et lecture
étaient parfaites), on cache le lien et on le retrouve. Mesure : part des noms reliés au bon signe.

Baseline retenue (2026-12-15), **sans paramètre**, construite en trois marches :
1. *proximité* : chaque nom va au signe dont le centre est le plus proche de son rectangle ;
2. *ligne médiane* : distance au segment horizontal qui passe à mi-hauteur du nom (le nom est gravé à côté du signe,
   à sa hauteur) ;
3. *un nom par signe* : affectation globale (algorithme hongrois) qui minimise la somme des distances de l'étape 2,
   chaque signe recevant au plus un nom.
Aucun seuil ni poids : rien à régler, donc pas de surapprentissage ; on vérifie que les scores des moitiés ouest et est
sont proches. Limite : l'étape 3 suppose que tous les signes ont été détectés (en conditions réelles, un signe manqué
déplace des noms voisins).

Zones de densité = **les mêmes que la diapo « vocabulaire »** : signes + noms comptés sur une grille de 64 px, lissés
(gaussienne, sigma = 6 cases ≈ 384 px), en objets par (1 000 px)² ; seuils = médiane et 9e décile des cases non vides
(> 5) → clairsemée (moitié basse), moyenne, dense (10 % les plus denses). Chaque nom prend le niveau de la case de
son point d'ancrage. Mesure secondaire côté signes : les signes laissés sans nom par l'affectation sont-ils bien ceux
qui n'en ont pas ?

Entrée : `data/verites_terrain/vt1234/f52.json`. Sortie : `outputs/liage_baseline/resultats.json` + affichage.
Usage : uv run python scripts/liage_baseline.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

RACINE = Path(__file__).resolve().parents[1]
VT = RACINE / "data/verites_terrain/vt1234/f52.json"
OUT = RACINE / "outputs/liage_baseline"
DENSITES = ["clairsemée", "moyenne", "dense"]


def niveaux_zones(objets, W, H, g=64, sigma=6):
    """Niveau de densité (0, 1, 2 ; -1 = vide) de chaque case de g px, comme la diapo « vocabulaire »."""
    hist = np.zeros((H // g + 1, W // g + 1))
    for x, y in objets:
        if 0 <= x < W and 0 <= y < H:
            hist[int(y // g), int(x // g)] += 1
    dens = gaussian_filter(hist, sigma) * (1000 / g) ** 2
    q1, q2 = np.quantile(dens[dens > 5], [0.5, 0.9])
    niv = np.digitize(dens, [q1, q2])
    niv[dens <= 5] = -1
    return niv, g


def ecart_x(b, C):
    return np.maximum(0, np.maximum(b[0] - C[:, 0], C[:, 0] - (b[0] + b[2])))


def dist_rect(b, C):
    """Distance de chaque centre de signe au rectangle b [x, y, w, h] (0 dedans)."""
    dy = np.maximum(0, np.maximum(b[1] - C[:, 1], C[:, 1] - (b[1] + b[3])))
    return np.hypot(ecart_x(b, C), dy)


def dist_mediane(b, C):
    """Distance de chaque centre de signe au segment horizontal à mi-hauteur du rectangle."""
    return np.hypot(ecart_x(b, C), C[:, 1] - (b[1] + b[3] / 2))


def main():
    d = json.loads(VT.read_text(encoding="utf-8"))
    noms_cls = {c["id"]: c["name"] for c in d["categories"]}
    signes = [a for a in d["annotations"] if a["category_id"] != 17]
    noms = [a for a in d["annotations"] if a["category_id"] == 17 and a["signe"] is not None]
    C = np.array([s["centre"] for s in signes], float)
    ids = np.array([s["id"] for s in signes])
    vrai = np.array([int(np.where(ids == n["signe"])[0][0]) for n in noms])
    Dr = np.array([dist_rect(n["bbox"], C) for n in noms])
    Dm = np.array([dist_mediane(n["bbox"], C) for n in noms])
    lig, col = linear_sum_assignment(Dm)  # un signe distinct par nom (plus de signes que de noms)
    affecte = np.empty(len(noms), int)
    affecte[lig] = col
    regles = {"proximite": Dr.argmin(1), "ligne_mediane": Dm.argmin(1), "un_nom_par_signe": affecte}
    ok = {k: p == vrai for k, p in regles.items()}

    W, H = d["images"][0]["width"], d["images"][0]["height"]
    ancres = np.array([n["ancre_didomena"] for n in noms], float)
    tous_noms = [a for a in d["annotations"] if a["category_id"] == 17]
    niv, g = niveaux_zones(np.vstack([C, [n["ancre_didomena"] for n in tous_noms]]), W, H)
    lv = niv[(ancres[:, 1] // g).astype(int).clip(0, niv.shape[0] - 1), (ancres[:, 0] // g).astype(int).clip(0, niv.shape[1] - 1)]
    densite = np.array(DENSITES)[lv.clip(0, 2)]
    # côté signes : sans nom selon l'affectation / selon la vérité
    sans_nom_pred = np.ones(len(signes), bool); sans_nom_pred[affecte] = False
    sans_nom_vrai = np.ones(len(signes), bool); sans_nom_vrai[vrai] = False
    cote_signes = {"signes": len(signes), "sans_nom_verite": int(sans_nom_vrai.sum()),
                   "sans_nom_affectation": int(sans_nom_pred.sum()),
                   "dont_vraiment_sans_nom": int((sans_nom_pred & sans_nom_vrai).sum()),
                   "signes_a_plusieurs_noms_verite": int((np.bincount(vrai, minlength=len(signes)) > 1).sum())}
    xs = np.array([n["centre"][0] for n in noms])
    ouest = xs < np.median(xs)
    typ = np.array([n["type"] for n in noms])
    cls = np.array([noms_cls[signes[v]["category_id"]] for v in vrai])

    def bloc(m):
        return {"n": int(m.sum()), **{k: round(100 * float(v[m].mean()), 1) for k, v in ok.items()}}

    res = {"regle_retenue": "un_nom_par_signe (ligne médiane + affectation globale)", "n_noms": len(noms),
           "ensemble": bloc(np.ones(len(noms), bool)), "ouest": bloc(ouest), "est": bloc(~ouest),
           "par_zone_de_densite": {k: bloc(densite == k) for k in DENSITES}, "cote_signes": cote_signes,
           "par_type_de_nom": {k: bloc(typ == k) for k in ["ordinaire", "chef-lieu"]},
           "par_classe_du_signe": {k: bloc(cls == k) for k in sorted(set(cls), key=lambda c: -(cls == c).sum())}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resultats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
