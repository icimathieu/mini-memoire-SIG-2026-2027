"""Note des détections de feuilles entières (`detecter_feuilles.py`) contre les blocs de test du découpage 80 / 10 / 10.

Mêmes règles d'appariement et de mAP qu'ultralytics ; chaque feuille est une seule grande image, dont on ne garde que les blocs de test
(signe ou détection : centre dans un bloc de test). Un signe à cheval sur le bord d'un bloc peut coûter une fausse détection : marge de 20 px, voir `dans`. « Autre » est exclue des moyennes simples.
P et R au seuil du meilleur F1 moyen. `centre` = part des signes retrouvés au seuil 0,5 quand on demande seulement que le centre prédit
tombe dans la boîte du vrai signe (R), et part des détections justes (P), même classe exigée puis sans la classe.
Usage (ultralytics 8.2.55) : python scripts/noter_feuilles.py DETECTIONS.json [DETECTIONS.json ...] → DETECTIONS.metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from ultralytics.utils.metrics import ap_per_class, box_iou

RACINE = Path(__file__).resolve().parents[1]
SEUILS = np.linspace(.5, .95, 10)
gt = json.loads((RACINE / "data/verites_terrain/vt12/decoupage/test.json").read_text(encoding="utf-8"))
noms = {c["id"]: c["name"] for c in gt["categories"]}
G = {i["feuille"]: np.array([[a["category_id"], a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                             for a in gt["annotations"] if a["image_id"] == i["id"]], float) for i in gt["images"]}


BLOCS = {(b[0], b[1], b[2]) for b in gt["info"]["blocs"]}
B = gt["info"]["bloc_px"]


def dans(f, q, v):
    """Détections dont le centre est dans un bloc de test, ou à moins de 20 px d'un bloc si elles recouvrent un vrai signe du test."""
    c = (q[:, 2:4] + q[:, 4:6]) / 2
    k = np.array([(f, int(x // B), int(y // B)) in BLOCS for x, y in c])
    bord = np.array([any((f, int((x + i) // B), int((y + j) // B)) in BLOCS for i in (-20, 20) for j in (-20, 20)) for x, y in c]) & ~k
    if bord.any():
        k[bord] = (box_iou(torch.tensor(v[:, 1:]), torch.tensor(q[bord, 2:])).numpy() >= .5).any(0)
    return q[k]


def apparier(q, v):
    ok = np.zeros((len(q), 10), bool)
    iou = box_iou(torch.tensor(v[:, 1:]), torch.tensor(q[:, 2:])).numpy() * (v[:, 0][:, None] == q[:, 0][None])
    for i, s in enumerate(SEUILS):
        m = np.argwhere(iou >= s)
        if len(m):
            m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            ok[m[:, 1], i] = True
    return ok


def centre(q, v, classe):
    """Paires une à une (centre prédit dans la vraie boîte), au seuil 0,5."""
    q = q[q[:, 1] >= .5]
    c = (q[:, 2:4] + q[:, 4:6]) / 2
    d = cdist(v[:, 1:3] / 2 + v[:, 3:5] / 2, c)
    ok = (c[None, :, 0] >= v[:, 1][:, None]) & (c[None, :, 0] <= v[:, 3][:, None]) & (c[None, :, 1] >= v[:, 2][:, None]) & (c[None, :, 1] <= v[:, 4][:, None])
    if classe:
        ok &= v[:, 0][:, None] == q[:, 0][None]
    i, j = linear_sum_assignment(np.where(ok, d, 1e6))
    n = int(ok[i, j].sum())
    return {"P": n / max(len(q), 1), "R": n / len(v)}


for p in map(Path, sys.argv[1:]):
    D = json.loads(p.read_text())["feuilles"]
    Q = {f: np.array([[16 if c == 12 else c, s, x, y, x + w, y + h] for c, s, x, y, w, h in D[f]], float) for f in G}
    Q = {f: dans(f, Q[f], G[f]) for f in G}
    M = {}
    for jeu in (list(G), *[[f] for f in G]):
        tp = np.concatenate([apparier(Q[f], G[f]) for f in jeu])
        q, v = np.concatenate([Q[f] for f in jeu]), np.concatenate([G[f] for f in jeu])
        r = ap_per_class(tp, q[:, 1], q[:, 0], v[:, 0], names=noms)
        P, R, ap, cl = r[2], r[3], r[5], r[6].astype(int)
        n = np.array([(v[:, 0] == c).sum() for c in cl])
        k = np.array([noms[c] != "autre" for c in cl])
        s = q[:, 1] >= .5
        nom = "test" if len(jeu) > 1 else jeu[0]
        M[nom] = {"signes": int(n.sum()), "classes": int(k.sum()), "mAP50": float(ap[k, 0].mean()), "mAP50-95": float(ap[k].mean()), "P": float(P[k].mean()), "R": float(R[k].mean()),
                  "mAP50_pondere": float((ap[:, 0] * n).sum() / n.sum()), "P_pondere": float((P * n).sum() / n.sum()), "R_pondere": float((R * n).sum() / n.sum()),
                  "micro_0.5": {"P": float(tp[s, 0].mean()), "R": float(tp[s, 0].sum() / len(v))},
                  "centre_0.5": {"avec_classe": {**dict(zip("PR", (0, 0)))}, "sans_classe": {}},
                  "par_classe": {noms[c]: {"n": int(a), "P": float(b), "R": float(d), "mAP50": float(e[0]), "mAP50-95": float(e.mean())} for c, a, b, d, e in zip(cl, n, P, R, ap)}}
        for cle, c in (("avec_classe", True), ("sans_classe", False)):
            z = [(centre(Q[f], G[f], c), (Q[f][:, 1] >= .5).sum(), len(G[f])) for f in jeu]
            M[nom]["centre_0.5"][cle] = {"P": float(sum(a["P"] * b for a, b, _ in z) / sum(b for _, b, _ in z)), "R": float(sum(a["R"] * d for a, _, d in z) / sum(d for *_, d in z))}
        m = M[nom]
        print(f"{p.stem:20s} {nom:10s} mAP50 {m['mAP50']:.3f} mAP50-95 {m['mAP50-95']:.3f} | simple P {m['P']:.3f} R {m['R']:.3f} | pondéré P {m['P_pondere']:.3f} R {m['R_pondere']:.3f} | micro 0,5 P {m['micro_0.5']['P']:.3f} R {m['micro_0.5']['R']:.3f}"
              f" | centre P {m['centre_0.5']['avec_classe']['P']:.3f} R {m['centre_0.5']['avec_classe']['R']:.3f}, sans classe P {m['centre_0.5']['sans_classe']['P']:.3f} R {m['centre_0.5']['sans_classe']['R']:.3f}")
    p.with_suffix(".metrics.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
