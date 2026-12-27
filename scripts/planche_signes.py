"""Planche des 16 classes de signes, avec de vrais signes gravés tirés de VT-12.

Seules les feuilles annotées à la main par le stage (gold : F6, F8, F165) sont utilisées.
Pour montrer les variantes d'une même classe (maison en triangle ou en petite maison…),
les signes de chaque classe sont regroupés en k groupes (k-moyennes sur la vignette
réduite en niveaux de gris, plus la taille de la boîte tracée à la main) et on montre le signe le plus central de chaque groupe.

Usage : uv run python scripts/planche_signes.py [--k 4] [--out outputs/planche_signes.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.windows import Window

FEUILLES = ["f006", "f008", "f165"]
NOMS = {"hameau": "hameau", "moulin_a_eau": "moulin à eau", "clocher": "clocher", "chateau": "château",
        "abbaye": "abbaye", "maison": "maison", "chapelle": "chapelle", "bourg": "bourg",
        "calvaire_ou_oratoire": "calvaire ou oratoire", "gentilhommiere": "gentilhommière", "justice": "justice",
        "ville": "ville", "cabane": "cabane", "prieure": "prieuré", "moulin_a_vent": "moulin à vent",
        "fort": "fort", "autre": "autre"}
FOND = (246, 245, 241)
POIDS_TAILLE = 40  # poids de la taille de boîte face aux 400 pixels normalisés
# Variante imposée : la moitié des maisons montrées sont des « triangles » (boîte tracée basse et large : < 26 px de haut, > 1,3 × plus large que haute),
# la forme la plus fréquente sur F8, que les k-moyennes noient sinon.
VARIANTES = {"maison": lambda an: an.get("bbox_stage", an["bbox"])[3] < 26 and an.get("bbox_stage", an["bbox"])[2] > 1.3 * an.get("bbox_stage", an["bbox"])[3]}


def kmedoides(X, k, rng, n_iter=30):
    """k-moyennes simples, puis l'élément le plus proche de chaque centre."""
    if len(X) <= k:
        return list(range(len(X)))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(n_iter):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
    lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    tailles = np.bincount(lab, minlength=k)
    out = []
    for j in np.argsort(-tailles):  # groupe le plus fréquent d'abord
        idx = np.where(lab == j)[0]
        if len(idx):
            out.append(int(idx[((X[idx] - C[j]) ** 2).sum(-1).argmin()]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tuile", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("outputs/planche_signes.png"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    signes = {c: [] for c in NOMS}
    for f in FEUILLES:
        d = json.load(open(f"data/verites_terrain/vt12/{f}.json"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        src = rasterio.open(f"data/sources/cassini_loc/cs000{f[1:]}.jp2")
        for an in d["annotations"]:
            signes[an.get("classe_stage", cats[an["category_id"]])].append((src, an))

    tuiles = {}
    for c, L in signes.items():
        if len(L) > 300:
            L = [L[i] for i in rng.choice(len(L), 300, replace=False)]
        ims, feats = [], []
        for src, an in L:
            x, y, w, h = an["bbox"]
            cx, cy = an["centre"]
            r = int(max(w, h) * 0.65) + 4  # signe entier + un peu de contexte
            arr = src.read(window=Window(int(cx - r), int(cy - r), 2 * r, 2 * r), boundless=True, fill_value=255)
            im = Image.fromarray(np.moveaxis(arr[:3], 0, -1))
            ims.append(im)
            g = np.asarray(im.convert("L").resize((20, 20), Image.BILINEAR), dtype=float)
            f = ((g - g.mean()) / (g.std() + 1e-6)).ravel()
            # taille de la boîte tracée à la main : sépare les variantes (maison en triangle bas ou en petite maison)
            bw, bh = an.get("bbox_stage", an["bbox"])[2:]
            feats.append(np.concatenate([f, POIDS_TAILLE * np.array([bw, bh]) / max(w, h)]))
        X = np.array(feats)
        if c in VARIANTES and ims:
            m = np.array([VARIANTES[c](an) for _, an in L])
            choix = []
            for masque, k in ((m, a.k // 2), (~m, a.k - a.k // 2)):
                idx = np.where(masque)[0]
                # les k signes les plus typiques du sous-groupe (les plus proches de sa moyenne)
                d = ((X[idx] - X[idx].mean(0)) ** 2).sum(1)
                choix += [int(idx[i]) for i in np.argsort(d)[:k]]
        else:
            choix = kmedoides(X, a.k, rng) if ims else []
        tuiles[c] = [ims[i].resize((a.tuile, a.tuile), Image.LANCZOS) for i in choix]
        print(f"{c:22s} {len(signes[c]):5d} signes → {len(choix)} montrés")

    # 3 colonnes de classes × 6 rangées ; chaque case = nom + k vignettes
    T, g, lab = a.tuile, 8, 34
    case_w, case_h = a.k * T + (a.k - 1) * g, lab + T
    col_g, row_g = 56, 22
    W, H = 3 * case_w + 2 * col_g, 6 * case_h + 5 * row_g
    P = Image.new("RGB", (W, H), FOND)
    dr = ImageDraw.Draw(P)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
    for n, c in enumerate(c for c in NOMS if c != "cabane"):  # classe supprimée le 2026-12-27 (fondue dans « autre »)
        col, row = n // 6, n % 6
        x0, y0 = col * (case_w + col_g), row * (case_h + row_g)
        dr.text((x0, y0), NOMS[c], fill=(12, 12, 13), font=font)
        for k, t in enumerate(tuiles[c]):
            xx, yy = x0 + k * (T + g), y0 + lab
            P.paste(t, (xx, yy))
            dr.rectangle([xx, yy, xx + T - 1, yy + T - 1], outline=(12, 12, 13), width=2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    P.save(a.out)
    print(a.out, P.size)


if __name__ == "__main__":
    main()
