"""Typologie des cas (Jaeger, 1789) → `context/docs/typologie_cas_jaeger.xlsx`.

**Même forme que `context/docs/typologie_cas_cassini.xlsx`** : mêmes feuilles, mêmes tableaux, mêmes noms de colonnes, mêmes largeurs,
lus dans le classeur Cassini au moment de la construction (le classeur Cassini doit donc exister). Seules les cellules changent :
la plupart des tableaux sont laissés vides (à remplir plus tard) ; sont pré-remplis :
- 1_Pictogrammes : les 34 signes de la légende (feuille LXXXI), avec vignette et classe du modèle la plus proche (hypothèse) ;
- 2_Toponymes et 3_Picto-toponymes : les constats faits à l'œil (feuille VII, 2026-11-24) ;
- 4_Erreurs_YOLO_étapes_1-2, tableau « Types d'erreur » : les constats du zéro-shot sur la feuille VIII (étape 2), avec vignettes.
Remplace l'ancien `context/docs/jaeger_observations.txt`.
Entrées : JP2 Rumsey `data/sources/jaeger_rumsey/{084_feuille_81_LXXXI,011_feuille_08_VIII}/image.jp2`,
`outputs/chauffage/zeroshot_jaeger_VIII*/detections.json`.
Usage : uv run python scripts/build_typologie_jaeger.py [--out context/docs/typologie_cas_jaeger.xlsx]
"""

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from copy import copy

from openpyxl import Workbook, load_workbook
from PIL import Image as PImage
from PIL import ImageDraw
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).parent))
from build_typologie import notes, table  # noqa: E402  (mêmes styles et même mise en page que le classeur Cassini)

MODELE = Path("context/docs/typologie_cas_cassini.xlsx")

LEGENDE = Path("data/sources/jaeger_rumsey/084_feuille_81_LXXXI/image.jp2")
F8 = Path("data/sources/jaeger_rumsey/011_feuille_08_VIII/image.jp2")
ZS = {0.5: Path("outputs/chauffage/zeroshot_jaeger_VIII/detections.json"),
      0.25: Path("outputs/chauffage/zeroshot_jaeger_VIII_conf0.25/detections.json"),
      0.1: Path("outputs/chauffage/zeroshot_jaeger_VIII_conf0.1/detections.json")}
_IMGDIR = Path(tempfile.mkdtemp(prefix="jaeger_"))
_N = itertools.count()

# ---------------------------------------------------------------- 1. légende de la feuille LXXXI (lue le 2026-12-15 sur le JP2 Rumsey)
# (libellé gravé, colonne de la légende, ordonnée du centre de la ligne en px du JP2, classe Cassini la plus proche, remarque)
# Colonne gauche : x 8 602 → 9 802 ; colonne droite : x 9 762 → 11 012.
G, D = (8602, 9802), (9762, 11012)
SIGNES = [
    ("une grande Ville", G, 3897, "ville", "plan de ville ceint, rues gravées"),
    ("une Ville Libre Impériale", G, 4070, "ville", "aigle bicéphale ; statut politique, pas une forme d'habitat"),
    ("une Ville Royale", G, 4250, "ville", "couronne ; statut politique"),
    ("une Ville Commerçante", G, 4401, "ville", "caducée ailé (Mercure) ; statut économique"),
    ("une Académie", G, 4563, "— (sans équivalent)", "caducée ; université"),
    ("une Ville commune", G, 4737, "ville ou bourg", "petit plan de ville"),
    ("une Ville fortifiée", G, 4888, "ville (+ fort ?)", "enceinte bastionnée ; Cassini a une classe « fort » à part"),
    ("un Bourg", G, 5078, "bourg", "église + deux bâtiments"),
    ("un Village avec Église", G, 5213, "clocher", "≈ clocher de Cassini (paroisse)"),
    ("un Village Simple", G, 5370, "hameau", "maison à pignon, sans croix"),
    ("une Cour", G, 5521, "maison ou gentilhommière", "toit seul ; « cour » = ferme isolée ?"),
    ("un Archevêché", G, 5650, "— (sans équivalent)", "mitre et crosse ; statut, s'ajoute au signe de la ville"),
    ("un Évêché", G, 5801, "— (sans équivalent)", "mitre ; recouvre en partie l'archevêché dans la légende"),
    ("une Abbaye", G, 5997, "abbaye", "église + bâtiment"),
    ("un Château", G, 6142, "château", "tour à drapeau"),
    ("un bain", D, 3718, "— (sans équivalent)", "baquet"),
    ("une mine", D, 3852, "— (sans équivalent)", "marteau et pic croisés"),
    ("une mine de fer", D, 3970, "— (sans équivalent)", "bâtiment + symbole alchimique du fer (♂)"),
    ("une bataille", D, 4093, "— (sans équivalent)", "deux sabres croisés"),
    ("une Station des Postes", D, 4210, "— (sans équivalent)", "cor de poste"),
    ("l'Ordre Teutonique", D, 4367, "— (sans équivalent)", "croix pattée ; commanderie (Cassini : « autre » ?)"),
    ("un moulin", D, 4507, "moulin à eau", "roue étoilée ; confirmé par le zéro-shot (bien vu en « moulin à eau »)"),
    ("un moulin à vent", D, 4636, "moulin à vent", "ailes en croix sur un pied"),
    ("un Couvent", D, 4776, "prieuré ou abbaye", "proche du château (tour à drapeau) → confusion probable"),
    ("Fabrique de soufre", D, 4905, "— (sans équivalent)", "toit + fumée"),
    ("four de goudron", D, 5045, "— (sans équivalent)", "four voûté + fumée"),
    ("une Maison de chasse", D, 5179, "maison ou gentilhommière", "toit + bois de cerf"),
    ("pont", D, 5319, "— (hors pictogrammes de lieu)", "échelle ; signe linéaire"),
    ("chemin", D, 5448, "— (hors pictogrammes de lieu)", "double trait ; signe linéaire"),
    ("un Cabaret", D, 5594, "maison", "toit + enseigne"),
    ("Eau minérale", D, 5728, "— (sans équivalent)", "cruche"),
    ("forge de cuivre", D, 5874, "— (sans équivalent)", "toit + symbole du cuivre (♀)"),
    ("affinerie", D, 6008, "— (sans équivalent)", "petit cercle rayonnant ; très petit → difficile à détecter"),
    ("fabrique de Nitre", D, 6137, "— (sans équivalent)", "toit + symbole du salpêtre (Θ)"),
]


def crop(path: Path, box, maxw=260, maxh=110, rect=None) -> Path:
    """Extrait d'un JP2 (box = c0, r0, c1, r1 en px), rectangle rouge facultatif → JPEG temporaire."""
    with rasterio.open(path) as src:
        c0, r0, c1, r1 = (int(round(v)) for v in box)
        a = src.read([1, 2, 3], window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=255)
    im = PImage.fromarray(np.moveaxis(a, 0, -1))
    if rect:
        x, y, w, h = rect
        ImageDraw.Draw(im).rectangle([x - c0, y - r0, x - c0 + w, y - r0 + h], outline=(220, 0, 0), width=max(2, im.width // 90))
    k = min(maxw / im.width, maxh / im.height, 2.5)
    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), PImage.LANCZOS)
    out = _IMGDIR / f"{next(_N)}.jpg"
    im.save(out, quality=85)
    return out


def blocs(ws):
    """Structure d'une feuille du classeur Cassini : suite de ('titre', ligne, texte) et ('table', ligne, en-têtes)."""
    out = []
    for r in ws.iter_rows():
        vals = [c.value for c in r]
        if any(c.fill.fgColor.rgb and str(c.fill.fgColor.rgb).endswith("44546A") for c in r):
            out.append(("table", r[0].row, [v for v in vals if v is not None]))
        elif r[0].font.bold and r[0].value and not any(v is not None for v in vals[1:]):
            out.append(("titre", r[0].row, r[0].value))
    return out


def ecrire(ws, row, headers, contenu):
    """Écrit un tableau aux en-têtes du modèle ; contenu = liste de (dict en-tête → valeur, image ou None). Vide → 3 lignes vides."""
    imgs = "Exemple visuel" in headers
    note = headers[-1] == "Notes (à remplir)"
    logic = [h for h in headers if h not in ("Exemple visuel", "Notes (à remplir)")]
    contenu = contenu or [({}, None)] * 3
    rows = [[d.get(h) for h in logic] for d, _ in contenu]
    return table(ws, row, logic, rows, note_col=note, imgs=[im for _, im in contenu] if imgs else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="context/docs/typologie_cas_jaeger.xlsx")
    args = ap.parse_args()
    modele = load_workbook(MODELE)

    # ------------------------------------------------------------ contenus pré-remplis, indexés par (feuille, n° du tableau dans la feuille)
    C = {}
    C[("1_Pictogrammes", 0)] = [({"Type": lib, "Classe du modèle (17)": cas, "Signe gravé": rem},
                                 crop(LEGENDE, (x0, yc - 80, x1, yc + 80))) for lib, (x0, x1), yc, cas, rem in SIGNES]
    C[("2_Toponymes", 0)] = [({"Famille": f, "Cas": c, "Définition / règle de repérage": d, "Difficulté T3 (lecture)": t3, "Difficulté T4 (liage)": t4}, None)
                             for f, c, d, t3, t4 in [
        ("Langue", "allemand", "toponymes en allemand ; titre de chaque feuille en français", "modèle de lecture multilingue", ""),
        ("Typographie", "italique", "toponymes de lieux en italique (comme Cassini)", "", ""),
        ("Typographie", "capitales espacées", "hydronymes et régions en CAPITALES très espacées, qui traversent la feuille (« FRISCHE  HAFF », « P O M E R A N I E »)",
         "lettres isolées à regrouper", "à écarter des noms de lieux"),
        ("Mise en page", "deux lignes ou plus", "noms coupés (« Alt / Warp », « Warpi- / sche / See »)", "regrouper les lignes", ""),
        ("Abréviations", "Alt, N., Gr., Zieg., krug", "« N. » (Neu ?), « Gr. » (Gross ?), « Zieg. » (Ziegelei ?) ; lectures à confirmer ; inventaire à faire (Alt, Neu, Gross, Klein…)",
         "développer l'abréviation", ""),
        ("Abréviations", "Ob. / Mittel / Unter", "préfixes Ober- / Mittel- / Unter- (cas signalé par Mathieu) ; voir 3_Picto-toponymes", "", "radical partagé ?"),
        ("Bruit", "liseré de frontière", "limites rehaussées à la main (rouge, vert, bleu, jaune) : la couleur passe SUR des symboles et des toponymes", "lettres masquées", ""),
    ]]
    C[("3_Picto-toponymes", 0)] = [({"Famille": f, "Configuration": c, "Conséquence T1-T2 (signes)": t12, "Conséquence T4 (liage)": t4}, None)
                                   for f, c, t12, t4 in [
        ("Plusieurs signes, un nom", "radical écrit une seule fois pour plusieurs lieux (Ober-X, Mittel-X, Unter-X) ?", "", "reconstituer préfixe + radical, puis relier chaque lieu"),
        ("Plusieurs signes, un nom", "chaque signe ne porte que son préfixe abrégé (« Ob. ») ?", "", "à documenter avec exemples"),
        ("Signe + statut", "signes de statut (aigle, couronne, caducée, mitre…) à côté du signe de ville : un lieu, plusieurs signes, un nom",
         "étiquettes multiples pour un même lieu", "regrouper les signes d'un même lieu avant le liage"),
        ("Atlas relié", "le pli central traverse la carte : noms et signes coupés ou déformés", "zone d'exclusion ou feuille à plat (XLV, LIV)", "idem"),
    ]]
    Z = json.load(open(ZS[0.25]))
    nb = {s: sum(json.load(open(p))["counts"].values()) for s, p in ZS.items()}

    def best(c):
        d = max((d for d in Z["detections"] if d["category"] == c), key=lambda d: d["score"])
        x, y, w, h = d["bbox"]
        m = max(w, h) * 1.6
        return crop(F8, (x + w / 2 - 2 * m, y + h / 2 - m, x + w / 2 + 2 * m, y + h / 2 + m), rect=(x, y, w, h))

    src = "zéro-shot, feuille VIII (étape 2)"
    C[("4_Erreurs_YOLO_étapes_1-2", 1)] = [({"Type d'erreur": t, "Description / exemples": d, "Source": src, "Piste": p}, best(c) if c else None)
                                         for t, d, c, p in [
        ("Rappel faible", f"conf ≥ 0,5 : {nb[0.5]} détections, la majorité des villages (tour à hampe) manqués ; 0,25 : {nb[0.25]} ; 0,1 : {nb[0.1]}", "hameau",
         "fine-tuning ; seuil plus bas"),
        ("Classes sans équivalent", "village → « hameau », « château », « moulin à vent » : les 17 classes de Cassini n'ont pas de sens pour Jaeger", "chateau",
         "classes de la légende LXXXI (1_Pictogrammes) ; détection sans classe (T1)"),
        ("Fausses détections : relief", "hachures de relief « en taupinières » détectées comme des signes (ici « moulin à vent »)", "moulin_a_vent",
         "exemples négatifs au fine-tuning"),
        ("Doublons imbriqués", "à 0,1 : boîtes imbriquées sur un même signe", None, "NMS plus strict"),
        ("Villes en rouge", "villes fortifiées tantôt « ville », tantôt « bourg », tantôt manquées (ici « bourg »)", "bourg", ""),
        ("Bien reconnu", "moulin (roue étoilée) → « moulin à eau » : seul signe commun aux deux légendes", "moulin_a_eau", ""),
    ]]
    NOTES = {
        "1_Pictogrammes": ["Légende gravée de la feuille LXXXI (JP2 Rumsey), lue le 2026-12-15 ; vignettes = ligne de la légende en pleine résolution.",
                           "Classe du modèle : hypothèse à vérifier carte en main ; « — » = pas d'équivalent dans les 17 classes du stage.",
                           "Corpus : Rumsey, Pub List No 15954.000, 85 images ; à écarter : I (titre), X et XIX (mer), LXXIII (cartouche), 085 (échelle) ; "
                           "à plat : XLV, LIV ; feuille de travail : VIII."],
        "2_Toponymes": ["Constats à l'œil sur un extrait de la feuille VII (2026-11-24) ; colonnes de comptage vides : pas encore de vérité terrain Jaeger."],
        "3_Picto-toponymes": ["Questions ouvertes (2026-11-24), à documenter avec exemples (feuille, coordonnées px)."],
        "4_Erreurs_YOLO_étapes_1-2": ["Étape 2 (2026-12-01, chauffage) : best.pt du stage, SAHI tuiles 1 280 px, recouvrement 0,6, image entière non rognée.",
                                      "Vignette = détection de meilleur score au seuil 0,25 pour la classe citée (rectangle rouge), JP2 Rumsey de la feuille VIII.",
                                      "Tableau par classe laissé vide : pas de vérité terrain Jaeger."],
        "5_Erreurs_liage_règles": ["Vide : pas de vérité terrain Jaeger (toponymes et liens) pour l'instant."],
    }

    # ------------------------------------------------------------ même forme que le classeur Cassini
    wb = Workbook()
    wb.remove(wb.active)
    for m in modele:
        ws = wb.create_sheet(m.title)
        row, k = 1, 0
        for kind, _, val in blocs(m):
            if kind == "titre" and val == "Sources et méthode":
                row = notes(ws, row - 2, NOTES.get(m.title, [])) + 2
            elif kind == "titre":
                if val.startswith("Total"):
                    continue
                ws.cell(row, 1, val).font = copy(m.cell(_, 1).font)
                row += 1
            else:
                row = ecrire(ws, row, val, C.get((m.title, k))) + 2
                k += 1
        for col, dim in m.column_dimensions.items():
            ws.column_dimensions[col].width = dim.width
        ws.freeze_panes = m.freeze_panes
    wb.save(args.out)
    print(args.out, [ws.title for ws in wb])


if __name__ == "__main__":
    main()
