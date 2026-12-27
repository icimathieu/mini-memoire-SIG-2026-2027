"""T4 seul, à détection parfaite (« oracle ») : relier chaque toponyme à son lieu à partir des seules positions, sans `place`.

Entrée : `data/intermediaires/f52_didomena_bnf/f52_gt.json` (scripts/build_f52_gt.py). On masque le lien et on le prédit :
  A. plus proche lieu du point d'ancrage du toponyme ;
  B. plus proche lieu d'un point décalé par le vecteur médian (toponyme → lieu) appris sur la moitié ouest de la feuille ;
  C. comme B, mais affectation un-à-un globale (algorithme hongrois, coût = distance, lieux sans nom autorisés) ;
  D. plus proche lieu de la **boîte de texte estimée** (du point d'ancrage vers la droite, largeur = k px par caractère × taille/250,
     hauteur ± h), k et h choisis sur la moitié ouest.
Les toponymes à plus de 5 000 px de leur lieu sont des erreurs de saisie (1 cas : « Chey ») et sont exclus.
Évaluation sur la moitié est (B, C) et sur toute la feuille (A). Mesure : part des toponymes reliés au bon lieu.

Usage : uv run python scripts/link_oracle.py
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

gt = json.loads(Path("data/intermediaires/f52_didomena_bnf/f52_gt.json").read_text(encoding="utf-8"))
P = gt["places"]
pid = [p["id"] for p in P]
pxy = np.array([p["xy"] for p in P])
L0 = [lb for lb in gt["labels"] if lb["visible"]]
ok = [np.hypot(*(np.array(P[pid.index(lb["place"])]["xy"]) - lb["xy"])) < 5000 for lb in L0]
L = [lb for lb, k in zip(L0, ok) if k]
print(f"exclus (erreur de saisie > 5 000 px) : {[lb['text'] for lb, k in zip(L0, ok) if not k]}")
lxy = np.array([lb["xy"] for lb in L])
true = np.array([pid.index(lb["place"]) for lb in L])
m = gt["m_par_px"]
tree = cKDTree(pxy)

off = pxy[true] - lxy
d = np.hypot(*off.T)
print(f"{len(L)} toponymes visibles, {len(P)} lieux ({len(P) - len(set(true))} sans toponyme)")
print(f"distance toponyme → son lieu : médiane {np.median(d):.0f} px ({np.median(d) * m:.0f} m), "
      f"90e centile {np.percentile(d, 90):.0f} px, max {d.max():.0f} px")
dx, dy = np.median(off, 0)
print(f"vecteur médian toponyme → lieu : dx {dx:+.0f} px, dy {dy:+.0f} px (le lieu est {'à gauche' if dx < 0 else 'à droite'} "
      f"et {'au-dessus' if dy < 0 else 'en dessous'} du début du texte)")

# A : plus proche voisin
predA = tree.query(lxy)[1]
print(f"A. plus proche lieu du point d'ancrage           : {np.mean(predA == true):.1%} (feuille entière)")

# B, C : décalage appris à l'ouest, testé à l'est
mid = np.median(lxy[:, 0])
tr, te = lxy[:, 0] < mid, lxy[:, 0] >= mid
shift = np.median(off[tr], 0)
predB = tree.query(lxy[te] + shift)[1]
print(f"A sur la moitié est (référence)                  : {np.mean(predA[te] == true[te]):.1%}")
print(f"B. ancrage + décalage médian (appris à l'ouest)  : {np.mean(predB == true[te]):.1%} (moitié est ; décalage {shift.round(0)})")

# C : affectation un-à-un sur la moitié est (candidats = lieux à moins de 400 px)
q = lxy[te] + shift
cand = sorted(set(j for js in tree.query_ball_point(q, 400) for j in js))
cost = np.full((len(q), len(cand)), 1e6)
for i, js in enumerate(tree.query_ball_point(q, 400)):
    for j in js:
        cost[i, cand.index(j)] = np.hypot(*(pxy[j] - q[i]))
r, c = linear_sum_assignment(cost)
predC = np.full(len(q), -1)
predC[r] = [cand[k] for k in c]
print(f"C. B + affectation un-à-un (hongrois)            : {np.mean(predC == true[te]):.1%} (moitié est)")

# D : distance à la boîte de texte estimée
def box_pred(i, k, h):
    lb = L[i]
    s = (lb["taille"] or 250) / 250
    x0, y0 = lxy[i]
    x1, ya, yb = x0 + k * len(lb["text"]) * s, y0 - h * s, y0 + h * s
    cand = tree.query_ball_point([(x0 + x1) / 2, y0], (x1 - x0) / 2 + 300)
    if not cand:
        return -1
    dist = lambda j: np.hypot(max(x0 - pxy[j][0], 0, pxy[j][0] - x1), max(ya - pxy[j][1], 0, pxy[j][1] - yb)) + 1e-3 * np.hypot(*(pxy[j] - lxy[i]))  # noqa: E731
    return min(cand, key=dist)


def acc_box(k, h, sel):
    idx = np.where(sel)[0]
    return np.mean([box_pred(i, k, h) == true[i] for i in idx])


best = max(((acc_box(k, h, tr), k, h) for k in (6, 9, 12, 15, 18, 21) for h in (0, 8, 15)))
print(f"D. distance à la boîte de texte estimée          : {acc_box(best[1], best[2], te):.1%} (moitié est ; k={best[1]} px/car, h={best[2]} ; ouest {best[0]:.1%})")

# où ça casse : erreurs de A par classe du vrai lieu et par distance
cls = np.array([P[t]["cls"] for t in true])
print("\nerreurs de A par classe du lieu (classes ≥ 20 toponymes) :")
for k in sorted(set(cls), key=lambda k: -np.sum(cls == k)):
    s = cls == k
    if s.sum() >= 20:
        print(f"  {k:22s} n={s.sum():5d}  justes {np.mean(predA[s] == true[s]):.1%}")
for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 10_000)]:
    s = (d >= lo) & (d < hi)
    print(f"  distance {lo:>4}-{hi:<5} px  n={s.sum():5d}  justes {np.mean(predA[s] == true[s]):.1%}")
