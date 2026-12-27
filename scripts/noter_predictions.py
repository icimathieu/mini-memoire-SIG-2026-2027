"""Note des prédictions déjà faites (`predictions.json` d'ultralytics) sur un jeu d'étiquettes COCO, avec les fonctions d'ultralytics.

Évite de repasser le modèle quand seules les étiquettes changent (boîtes du stage / taille fixe de VT-12).
P, R, mAP simples = moyennes des classes, « autre » exclue (ce n'est pas une classe de signes), au seuil du meilleur F1 moyen (comme `model.val`) ; pondérées = par nombre de signes vrais ;
`micro_0.5` = tous signes confondus au seuil de confiance 0,5, classe juste et IoU >= 0,5.

ATTENTION : noter avec ultralytics 8.2.55 (voir run_test_f009.sh) ; la 8.4 calcule l’aire autrement et donne un mAP plus bas de 0,02 à 0,03.

Usage : uv run … python scripts/noter_predictions.py ETIQUETTES.json DOSSIER [DOSSIER ...]   (DOSSIER contient predictions.json)
Sortie : DOSSIER/metrics_<nom des étiquettes>.json + un tableau.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

SEUILS = np.linspace(0.5, 0.95, 10)


def apparier(pc, vc, iou):
    """Même règle que BaseValidator.match_predictions : paires de même classe, IoU décroissante, une par signe et par prédiction."""
    ok = np.zeros((len(pc), 10), bool)
    iou = iou * (vc[:, None] == pc[None])
    for i, s in enumerate(SEUILS):
        m = np.argwhere(iou >= s)
        if len(m):
            m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            ok[m[:, 1], i] = True
    return ok


gt = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
noms = {c["id"]: c["name"] for c in gt["categories"]}
FUSION = {12: 16} if 12 not in noms else {}  # « cabane » fondue dans « autre » : les modèles à 17 classes sont notés de même
G = defaultdict(list)
dim = {i["id"]: (i["width"], i["height"]) for i in gt["images"]}
for a in gt["annotations"]:
    x, y, w, h = a["bbox"]
    W, H = dim[a["image_id"]]
    b = [max(0, x), max(0, y), min(W, x + w), min(H, y + h)]
    if b[2] > b[0] and b[3] > b[1]:
        G[a["image_id"]].append([a["category_id"], *b])
for d in map(Path, sys.argv[2:]):
    P = defaultdict(list)
    for p in json.loads((d / "predictions.json").read_text()):
        x, y, w, h = p["bbox"]
        P[str(p["image_id"])].append([FUSION.get(p["category_id"], p["category_id"]), p["score"], x, y, x + w, y + h])
    tp, conf, pcls, tcls = [], [], [], []
    for im in gt["images"]:
        v = np.array(G[im["id"]], float).reshape(-1, 5)
        q = np.array(P.get(Path(im["file_name"]).stem, []), float).reshape(-1, 6)
        iou = box_iou(torch.tensor(v[:, 1:]), torch.tensor(q[:, 2:])).numpy() if len(v) and len(q) else np.zeros((len(v), len(q)))
        tp.append(apparier(q[:, 0], v[:, 0], iou)); conf.append(q[:, 1]); pcls.append(q[:, 0]); tcls.append(v[:, 0])
    tp, conf, pcls, tcls = map(np.concatenate, (tp, conf, pcls, tcls))
    r = ap_per_class(tp, conf, pcls, tcls, names=noms)
    p, rr, ap, cl = r[2], r[3], r[5], r[6].astype(int)
    n = np.array([(tcls == c).sum() for c in cl])
    s = conf >= 0.5
    v = np.array([noms[c] != "autre" for c in cl])  # « autre » n'est pas une classe : hors des moyennes simples
    m = {"P": float(p[v].mean()), "R": float(rr[v].mean()), "mAP50": float(ap[v, 0].mean()), "mAP50-95": float(ap[v].mean()), "classes_moyennees": int(v.sum()),
         "P_pondere": float((p * n).sum() / n.sum()), "R_pondere": float((rr * n).sum() / n.sum()),
         "micro_0.5": {"P": float(tp[s, 0].mean()), "R": float(tp[s, 0].sum() / len(tcls))}, "n": int(n.sum()),
         "par_classe": {noms[c]: {"n": int(k), "P": float(a), "R": float(b), "mAP50": float(e[0]), "mAP50-95": float(e.mean())} for c, k, a, b, e in zip(cl, n, p, rr, ap)}}
    (d / f"metrics_{Path(sys.argv[1]).stem}.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{d.name:28s} mAP50 {m['mAP50']:.3f}  mAP50-95 {m['mAP50-95']:.3f} | simple P {m['P']:.3f} R {m['R']:.3f} | pondéré P {m['P_pondere']:.3f} R {m['R_pondere']:.3f}"
          f" | micro à 0,5 P {m['micro_0.5']['P']:.3f} R {m['micro_0.5']['R']:.3f} | n {m['n']}")
