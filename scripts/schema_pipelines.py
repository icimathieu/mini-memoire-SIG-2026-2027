"""Schéma des stratégies envisagées (A, B1, B2) : traitements dans des boîtes, données sur les flèches → context/docs/schema_pipelines.png.

Remplace l'ancien artifact « Pictogrammes et toponymes » (context/docs/schema_taches.html reste comme archive).
Usage : uv run python scripts/schema_pipelines.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("context/docs/schema_pipelines.png")
INK, MUTED = "#1d1d1f", "#5f6368"
LANES = {"A": "#7b5ea7", "B1": "#1f6fb2", "B2": "#2e8b57", "C": "#444444"}

fig, ax = plt.subplots(figsize=(19.2, 9.6), dpi=150)
ax.set_xlim(0, 192)
ax.set_ylim(0, 96)
ax.axis("off")


def box(x, y, w, h, title, sub="", color=INK, tag=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=color, lw=2))
    ax.text(x + w / 2, y + h - 3.4 if sub else y + h / 2, title, ha="center", va="center", fontsize=10, weight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h - 5.6, sub, ha="center", va="top", fontsize=8.2, color=MUTED, linespacing=1.3)
    if tag:
        ax.text(x + w - 0.6, y + h - 0.4, tag, ha="right", va="top", fontsize=7.5, color=color, weight="bold")
    return (x, y, w, h)


def arrow(p, q, label="", color=INK, dashed=False, rad=0.0, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                 linestyle=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=8, style="italic", color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fbfaf7", ec="none"), linespacing=1.2)


R = lambda b: (b[0] + b[2] + 0.4, b[1] + b[3] / 2)  # noqa: E731
Lf = lambda b: (b[0] - 0.4, b[1] + b[3] / 2)  # noqa: E731
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3] + 0.4)  # noqa: E731
B = lambda b: (b[0] + b[2] / 2, b[1] - 0.4)  # noqa: E731

ax.text(2, 93.5, "Lieux symbolisés sur Cassini : trois stratégies pour passer de la feuille à la base de lieux nommés",
        fontsize=15, weight="bold", color=INK, va="center")
ax.text(2, 89.6, "Boîtes = traitements ; texte sur les flèches = données échangées. T1 détection et T2 classification des pictogrammes, "
        "T3 détection + lecture des toponymes, T4 liage pictogramme ↔ toponyme.", fontsize=9.5, color=MUTED, va="center")

# entrée
e = box(2, 42, 20, 14, "Feuille Cassini", "raster ~11 000 × 7 500 px\n(LoC, BnF, Didomena F52)")
d = box(28, 42, 20, 14, "Découpage SAHI", "tuiles 1 280 × 1 280\nrecouvrement 0,6")
arrow(R(e), Lf(d), "image\nentière", ly=6)

for name, y, lab in [("A", 84, "A · Bout en bout"), ("B1", 64, "B1 · Pipeline parallèle"), ("B2", 23.5, "B2 · Pipeline séquentiel")]:
    ax.text(56, y, lab, fontsize=11.5, weight="bold", color=LANES[name], va="center")
a = box(56, 70, 62, 11, "Modèle unique", "VLM sur chaque tuile, ou détecteur à têtes multiples :\nboîte + classe + texte + lien en une prédiction",
        LANES["A"], "T1 · T2 · T3 · T4")

# B1 : parallèle
y1 = box(56, 49, 35, 11, "YOLO : détection + classification", "best.pt du stage (YOLOv10x, 17 classes)", LANES["B1"], "T1 · T2")
s1 = box(56, 32, 35, 11, "Spotting + OCR", "tout le texte de la tuile\n(détecteur de texte + lecture)", LANES["B1"], "T3")
l1 = box(107, 36, 38, 21, "Liage géométrique", "règles de proximité A-D = niveau de référence\n(oracle F52 : 66 % → 87 %)\n+ classe ↔ typographie, affectation\nun-à-un, ± raisonnement",
         LANES["B1"], "T4")
arrow(R(y1), (107.6, 52), "boîtes de signes\n+ classes + scores", LANES["B1"], ly=3.4)
arrow(R(s1), (107.6, 41), "boîtes de texte\n+ transcriptions", LANES["B1"], ly=-3.6)
arrow((125, 57.4), (82, 60.4), "nom lu sans signe voisin → 2ᵉ passe YOLO à seuil bas", LANES["B1"], dashed=True, rad=0.28, ly=5.2)

# B2 : séquentiel
y2 = box(56, 7, 26, 12, "YOLO", "détection + classification\n(même modèle que B1)", LANES["B2"], "T1 · T2")
v2 = box(97, 7, 24, 12, "Découpe de vignettes", "signe + contexte\n(~ 300 px autour)", LANES["B2"])
m2 = box(134, 7, 26, 12, "VLM lit le nom", "T3 et T4 en une question :\n« quel nom désigne ce signe ? »", LANES["B2"], "T3 · T4")
arrow(R(y2), Lf(v2), "boîtes de signes\n+ classes", LANES["B2"], ly=4.6)
arrow(R(v2), Lf(m2), "vignette + classe\n+ signes voisins", LANES["B2"], ly=4.6)

# entrée → stratégies
arrow(R(d), Lf(a), "", LANES["A"], rad=-0.18)
arrow(R(d), Lf(y1), "tuiles", LANES["B1"], ly=1.5, lx=-1.5)
arrow(R(d), Lf(s1), "", LANES["B1"])
arrow(R(d), Lf(y2), "", LANES["B2"], rad=0.18)

# sortie
f = box(160, 40, 30, 18, "Fusion des tuiles", "doublons des recouvrements (NMS)\npixels → coordonnées carte\n(Lambert 93, GeoTIFF)\n→ base géohistorique (gpkg)", LANES["C"])
arrow(R(a), T(f), "signes + classes\n+ noms + liens", LANES["A"], rad=-0.25, lx=8, ly=4)
arrow(R(l1), Lf(f), "paires signe – nom\n(+ signes sans nom)", LANES["B1"], ly=4)
arrow(T(m2), (166, 39.6), "nom (ou aucun)\n+ confiance", LANES["B2"], rad=-0.2, lx=-6, ly=3)
ev = box(163, 6, 27, 21, "Évaluation sur la F52", "vérité terrain Didomena\n(4 638 lieux, 4 061 noms)\n+ celle du stage (LoC)\nT1-T2 : P, R, F1\nT3 : CER, noms exacts\nT4 : P, R des paires\nF1 des triplets", LANES["C"])
arrow((176.5, 39.6), (176.5, 27.4), "triplets (position,\nclasse, nom)", LANES["C"], lx=0)

ax.text(2, 2, "Données d'entraînement (T1-T2) : Cocass = 3 000 extraits réels + 3 000 synthétiques (« chimère » QGIS), Cocass_aug = + 20 % de copies retouchées. "
        "Pour T3-T4 : synthétiques à régénérer avec la position des noms (TODO).", fontsize=8.3, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="#fbfaf7")
print(f"→ {OUT}")
