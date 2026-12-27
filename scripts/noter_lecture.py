"""Étape 3 en mode oracle : note les lectures de `lire_noms.py` contre les noms de Didomena (feuille 52).

Avant comparaison, des deux côtés : s long et ligatures ramenés à l'usage moderne (ſ, ß, ﬅ), `$` (retour à la ligne) = espace, espaces réduits, ponctuation retirée.
- strict : même texte, aux majuscules et accents près ;
- souple : au plus 20 % de lettres fausses (distance d'édition / longueur du vrai nom) ;
- CER : total des lettres fausses / total des lettres.
Colonnes : tous les noms, puis seulement ceux dont le rectangle est vérifié par la gravure (`cale`), et par zone de densité.
Usage : uv run python scripts/noter_lecture.py [DOSSIER]  (défaut outputs/lecture_oracle) → DOSSIER/scores.json
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from liage_baseline import RACINE, VT, niveaux_zones

D = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "outputs/lecture_oracle"


def norme(t):
    for a, b in (("ſ", "s"), ("ß", "ss"), ("β", "ss"), ("ﬅ", "st"), ("ﬆ", "st"), ("ﬁ", "fi"), ("$", " "), ("œ", "oe"), ("æ", "ae")):
        t = t.replace(a, b)
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]|_", " ", t)).strip()


def edition(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


d = json.loads(VT.read_text(encoding="utf-8"))
A = {a["id"]: a for a in d["annotations"]}
W, H = d["images"][0]["width"], d["images"][0]["height"]
niv, g = niveaux_zones(np.array([a["centre"] if a["category_id"] != 17 else a["ancre_didomena"] for a in d["annotations"]], float), W, H)
R = {}
print(f"{'outil':18s}{'n':>5s} | {'strict':>6s} {'souple':>6s} {'CER':>5s} | rectangle vérifié : n strict souple CER | strict par zone (peu, moy., dense) | s/nom")
for p in sorted(D.glob("lu_*.jsonl")):
    L = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    v = [norme(A[q["id"]]["texte"]) for q in L]
    e = np.array([edition(norme(q["lu"]), t) for q, t in zip(L, v)])
    n = np.array([len(t) for t in v])
    cal = np.array([A[q["id"]]["cale"] for q in L])
    z = np.array([niv[int(A[q["id"]]["ancre_didomena"][1] // g), int(A[q["id"]]["ancre_didomena"][0] // g)] for q in L]).clip(0, 2)

    def s(m):
        return {"n": int(m.sum()), "strict": round(100 * float((e[m] == 0).mean()), 1), "souple": round(100 * float((e[m] <= .2 * n[m]).mean()), 1), "cer": round(100 * float(e[m].sum() / n[m].sum()), 1)}

    r = R[p.stem[3:]] = {"tous": s(np.ones(len(L), bool)), "rectangle_verifie": s(cal), "zones": {k: s(z == i) for i, k in enumerate(("peu dense", "moyenne", "dense"))}, "s_par_nom": round(float(np.median([q["s"] for q in L])), 2)}
    t, c = r["tous"], r["rectangle_verifie"]
    print(f"{p.stem[3:]:18s}{t['n']:5d} | {t['strict']:6.1f} {t['souple']:6.1f} {t['cer']:5.1f} | {c['n']:4d} {c['strict']:5.1f} {c['souple']:5.1f} {c['cer']:5.1f} | {[q['strict'] for q in r['zones'].values()]} | {r['s_par_nom']}")
(D / "scores.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
