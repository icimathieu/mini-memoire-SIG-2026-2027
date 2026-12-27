"""Typologie des cas (Cassini, feuille 52) → `typologie_cas_cassini.xlsx`, 5 feuilles :

1. Pictogrammes : les 29 types de la table de symbologie Didomena / stage (`france_cassini_toponyms_types.csv`), colonnes refaites
   (signe, typographie du nom, classe du modèle, effectifs F52) ;
2. Toponymes : formes de noms (typographie, articles, saints, abréviations, « chez », noms d'eau…), repérées par règles sur la F52 ;
3. Picto-toponymes : combinaisons de pictogrammes voisins + configurations de liage (position du nom, sans nom, plusieurs noms…) ;
4. Erreurs YOLO : par classe (effectifs Cocass, mAP50-95 et confusions de notre validation) + types d'erreur ;
5. Erreurs liage : modes d'échec des règles de proximité A (plus proche lieu) et D (boîte de texte estimée), par distance et par classe.

Entrées : `data/intermediaires/f52_didomena_bnf/f52_gt.json` (scripts/build_f52_gt.py), `data/sources/cocass_release/Cocass/*.json`,
`outputs/chauffage/baseline_val/metrics.json`, CSV du dossier de stage (lecture seule).
Usage : uv run python scripts/build_typologie.py [--out context/docs/typologie_cas_cassini.xlsx]
"""

import argparse
import csv
import itertools
import math
import sqlite3
import tempfile
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, TwoCellAnchor
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU
from PIL import Image as PImage
from PIL import ImageDraw
from rasterio.windows import Window
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CSV = Path("context/Lieux_symbolisés_de_Cassini_(stage)/extraction de vignettes WMS/france_cassini_toponyms_types.csv")
GT = Path("data/intermediaires/f52_didomena_bnf/f52_gt.json")
COCASS = Path("data/sources/cocass_release/Cocass")
METRICS = Path("outputs/chauffage/baseline_val/metrics.json")
STAGE = Path("context/Lieux_symbolisés_de_Cassini_(stage)")
STAGE_GT = STAGE / "map-symbols-detection-in-historical-maps/resources/ground_truths/cleaned/f52_highres_detailed_cleaned.geojson"
FRANCE = STAGE / "extraction de vignettes WMS/france_cassini_toponyms.geojson"
GPKG = STAGE / "cassini.gpkg"
RASTER = Path("data/sources/cassini_f52_didomena/cassini52_total/qgis_project/data/original_georeferenced.tif")
SRC_F52 = "Didomena F52 (doi:10.25721/65a8-5q97), via data/intermediaires/f52_didomena_bnf/f52_gt.json"

# ---------------------------------------------------------------- 1. pictogrammes : description condensée de la table
# (signe, typographie du nom) d'après la colonne « commentaires » du CSV ; « — » = non renseigné dans le CSV
SIGNE = {
    1: ("tour surmontée d'une croix + cercle de levé à la base ; peut être accompagnée d'un château, d'un hameau, de maisons", "minuscules droites"),
    27: ("comme le clocher ; « succursale » ou « annexe » précisé par le texte", "grosses ou petites italiques"),
    2: ("crosse ouverte", "grosses ou petites italiques"),
    3: ("crosse fermée", "grosses ou petites italiques"),
    4: ("croix de Malte", "grosses ou petites italiques"),
    5: ("croix chrétienne", "grosses ou petites italiques"),
    6: ("une seule croix, plus rarement trois", "grosses ou petites italiques"),
    7: ("plus de trois croix", "grosses ou petites italiques"),
    9: ("chartreuse, couvent, temple, tombe… : tour ou maison surmontée d'un signe", "grosses ou petites italiques"),
    10: ("tour + hampe", "petites italiques"),
    11: ("tour + étendard", "petites italiques"),
    12: ("maison simple (ferme, grange, tuilerie, bergerie…)", "petites italiques"),
    13: ("maison simple + fanion", "petites italiques"),
    14: ("roue crénelée le long d'un cours d'eau ; roue + crosse = forge", "— (souvent « Mn » + nom)"),
    15: ("tour à quatre ailes ; tour droite = pierre, resserrée = bois", "—"),
    17: ("quadrilatère à quatre tourelles", "petits caractères italiques"),
    18: ("maison, parfois surmontée d'une flèche", "petits caractères italiques"),
    20: ("—", "—"),
    21: ("gibet (dessin `gallow.svg`)", "—"),
    26: ("—", "petits caractères italiques"),
    28: ("tout lieu hors légende", "—"),
    29: ("triangle", "nommée ou non"),
    30: ("polygone (îlot bâti) rouge ou orange", "MAJUSCULES DROITES"),
    31: ("polygone (îlot bâti) rouge ou orange", "minuscules droites"),
    19: ("—", "—"), 22: ("—", "—"), 23: ("—", "—"), 24: ("—", "—"), 25: ("—", "—"),
}
# type Cassini → classe du modèle (17) ; « (supposé) » = type absent des 17 classes et de la table Didomena → rattachement à vérifier
CLS = {1: "clocher", 27: "clocher (supposé)", 2: "abbaye", 3: "prieure", 4: "autre (supposé)", 5: "chapelle", 6: "calvaire_ou_oratoire",
       7: "autre (supposé)", 9: "autre (supposé)", 10: "hameau", 11: "chateau", 12: "maison", 13: "gentilhommiere", 14: "moulin_a_eau",
       15: "moulin_a_vent", 17: "fort (supposé)", 18: "autre (supposé)", 19: "autre", 20: "autre (supposé)", 21: "justice", 26: "fort",
       28: "autre", 29: "cabane", 30: "ville", 31: "bourg", 22: "hors classes", 23: "hors classes", 24: "hors classes", 25: "hors classes"}
# super-catégories « coarse » du stage (resources/ground_truths/SQL_f52_clean_supercategories.sql)
COARSE = {**{i: "built_area" for i in (30, 31)}, **{i: "manmade_struct" for i in (5, 6, 14, 15, 21, 29)},
          **{i: "settlement" for i in (1, 2, 3, 4, 10, 11, 12, 13)}}
# type Didomena (relative_entities.type ou triangulated_entities.typecart) → id Cassini
DIDO2ID = {"hameau": 10, "maison": 12, "moulin à eau": 14, "château": 11, "chapelle": 5, "autre": 28, "gentilhommière": 13,
           "calvaire ou oratoire": 6, "cabane": 29, "abbaye": 2, "justice": 21, "clocher": 1, "prieuré": 3, "port": 19,
           "moulin à vent": 15, "bourg": 31, "ville": 30}

# ---------------------------------------------------------------- 4. matrice de confusion (lue sur confusion_matrix_normalized.png)
# vraie classe → (rappel, {classe prédite: part}, part manquée) ; colonne « background » → part des fausses détections
CONF = {
    "hameau": (.97, {"chateau": .01, "maison": .01}, .01), "moulin_a_eau": (.96, {"hameau": .01}, .02),
    "clocher": (.96, {"hameau": .02, "maison": .01}, .01), "chateau": (.83, {"hameau": .12, "maison": .01, "bourg": .01}, .01),
    "abbaye": (.68, {"clocher": .13, "hameau": .07, "chapelle": .03, "moulin_a_vent": .03, "chateau": .02, "fort": .02}, .02),
    "maison": (.98, {"hameau": .01}, .01), "chapelle": (.87, {"maison": .09, "clocher": .01, "calvaire_ou_oratoire": .01}, .02),
    "bourg": (.97, {"ville": .01, "fort": .01}, 0),
    "calvaire_ou_oratoire": (.74, {"clocher": .03, "chapelle": .03, "moulin_a_eau": .01, "chateau": .01, "justice": .01, "moulin_a_vent": .01}, .15),
    "gentilhommiere": (.70, {"maison": .18, "chapelle": .10}, .01), "justice": (.71, {"maison": .10, "hameau": .05, "moulin_a_eau": .05}, .10),
    "ville": (.94, {"bourg": .04, "fort": .02}, 0), "cabane": (.65, {"maison": .12, "fort": .08, "moulin_a_vent": .06, "clocher": .04}, .06),
    "prieure": (.67, {"abbaye": .19, "hameau": .05, "moulin_a_eau": .05, "clocher": .05}, 0), "moulin_a_vent": (.93, {"hameau": .01}, .05),
    "fort": (.94, {}, .06), "autre": (.25, {"chateau": .50, "hameau": .25}, 0),
}
FP = {"hameau": .25, "maison": .23, "chateau": .12, "moulin_a_eau": .10, "chapelle": .07, "moulin_a_vent": .06, "clocher": .05,
      "calvaire_ou_oratoire": .02, "gentilhommiere": .02, "cabane": .02, "fort": .02, "abbaye": .01, "bourg": .01, "justice": .01,
      "ville": .01, "prieure": .01, "autre": .01}

HEAD = Font(name="Arial", bold=True, color="FFFFFF")
HFILL = PatternFill("solid", fgColor="44546A")
NOTE = PatternFill("solid", fgColor="FFF2CC")
BODY = Font(name="Arial", size=10)
TITLE = Font(name="Arial", bold=True, size=11)


def norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn").replace("-", " ").replace("'", " ")


VIDE = {"-", "?", "_", "---", ""}


def nom(p: dict) -> str:
    return p["nom"] if (p["nom"] or "").strip() not in VIDE else "(sans nom)"


def ex(items, n=4) -> str:
    return " ; ".join(items[:n])


IMG_COL = 3  # l'illustration est toujours la 3e colonne (les 3 premières restent figées)


def X(j: int) -> int:
    """Colonne physique d'une colonne logique de tableau illustré (la 3e est réservée à l'image)."""
    return j if j < IMG_COL else j + 1


def XL(j: int) -> str:
    return get_column_letter(X(j))


def table(ws, row0: int, headers: list[str], rows: list[list], widths: dict | None = None, note_col: bool = True, imgs: list | None = None) -> int:
    """Écrit un tableau (en-tête + lignes) à partir de row0 ; si imgs : colonne « Exemple visuel » en 3e position (colonnes suivantes décalées
    d'un cran, cf. X) ; colonne « Notes » jaune à remplir en dernier. Renvoie la dernière ligne."""
    pos = X if imgs is not None else (lambda j: j)
    hs = headers + (["Notes (à remplir)"] if note_col else [])
    for j, h in enumerate(hs, 1):
        c = ws.cell(row0, pos(j), h)
        c.font, c.fill, c.alignment = HEAD, HFILL, Alignment(wrap_text=True, vertical="center")
    last_col = pos(len(hs))
    for i, r in enumerate(rows, row0 + 1):
        for j, v in enumerate(r, 1):
            c = ws.cell(i, pos(j), v)
            c.font, c.alignment = BODY, Alignment(wrap_text=True, vertical="top")
        if note_col:
            ws.cell(i, last_col).fill = NOTE
    for j, w in (widths or {}).items():
        if j <= len(hs):
            ws.column_dimensions[get_column_letter(pos(j))].width = w
    if note_col:
        ws.column_dimensions[get_column_letter(last_col)].width = 30
    if imgs is not None:
        c = ws.cell(row0, IMG_COL, "Exemple visuel")
        c.font, c.fill, c.alignment = HEAD, HFILL, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(IMG_COL)].width = 40
        for i, pth in enumerate(imgs, row0 + 1):
            if not pth:
                continue
            im = XLImage(str(pth))
            # ancrage à deux cellules (« editAs=oneCell »), comme Excel : l'image reste dans sa cellule sous Numbers et LibreOffice
            im.anchor = TwoCellAnchor(editAs="oneCell",
                                      _from=AnchorMarker(col=IMG_COL - 1, row=i - 1, colOff=pixels_to_EMU(4), rowOff=pixels_to_EMU(3)),
                                      to=AnchorMarker(col=IMG_COL - 1, row=i - 1, colOff=pixels_to_EMU(4 + im.width), rowOff=pixels_to_EMU(3 + im.height)))
            ws.add_image(im)
            ws.row_dimensions[i].height = max(ws.row_dimensions[i].height or 15, (im.height + 8) * 0.75)
    # hauteurs explicites partout : Numbers place les images d'après les hauteurs enregistrées, sans tenir compte du retour à la ligne
    for i in range(row0, row0 + len(rows) + 1):
        lines = 1
        for c in ws[i]:
            if c.value is None or str(c.value).startswith("="):
                continue
            w = ws.column_dimensions[c.column_letter].width or 13
            lines = max(lines, sum(math.ceil(max(len(part), 1) / max(w * 1.05, 1)) for part in str(c.value).split("\n")))
        need = lines * (14 if i == row0 else 13) + 5
        ws.row_dimensions[i].height = max(ws.row_dimensions[i].height or 0, need)
    return row0 + len(rows)


_SRC = None
_IMGDIR = Path(tempfile.mkdtemp(prefix="typologie_"))
_N = itertools.count()
VERT, ROUGE, BLEU = (0, 150, 0), (220, 0, 0), (0, 90, 255)


def vignette(box, marks=(), maxw=230, maxh=120) -> Path:
    """Extrait du raster Didomena F52 (box = c0, r0, c1, r1 en px) avec repères (ligne / cercle / carré) → JPEG temporaire."""
    global _SRC
    _SRC = _SRC or rasterio.open(RASTER)
    c0, r0, c1, r1 = (int(round(v)) for v in box)
    a = _SRC.read([1, 2, 3], window=Window(c0, r0, max(c1 - c0, 8), max(r1 - r0, 8)), boundless=True, fill_value=255)
    im = PImage.fromarray(np.moveaxis(a, 0, -1))
    d = ImageDraw.Draw(im)
    w = max(2, int(im.width / 110))
    for kind, xy, col in marks:
        if kind == "line":
            d.line([xy[0] - c0, xy[1] - r0, xy[2] - c0, xy[3] - r0], fill=col, width=w)
        else:
            x, y, rr = xy[0] - c0, xy[1] - r0, (4 if kind == "circle" else 2) * w
            (d.ellipse if kind == "circle" else d.rectangle)([x - rr, y - rr, x + rr, y + rr], outline=col, width=w)
    k = min(maxw / im.width, maxh / im.height, 2.5)
    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), PImage.LANCZOS)
    out = _IMGDIR / f"{next(_N)}.jpg"
    im.save(out, quality=85)
    return out


def bbox(pts, pad=45):
    a = np.array(pts, dtype=float)
    return (*(a.min(0) - pad), *(a.max(0) + pad))


def notes(ws, row: int, lines: list[str]) -> int:
    row += 2
    ws.cell(row, 1, "Sources et méthode").font = TITLE
    for k, s in enumerate(lines, 1):
        ws.cell(row + k, 1, s).font = Font(name="Arial", size=9, italic=True)
    return row + len(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="context/docs/typologie_cas_cassini.xlsx")
    a = ap.parse_args()

    gt = json.loads(GT.read_text(encoding="utf-8"))
    P, L = gt["places"], gt["labels"]
    pid = {p["id"]: i for i, p in enumerate(P)}
    pxy = np.array([p["xy"] for p in P])
    tree = cKDTree(pxy)
    m = gt["m_par_px"]
    cls = np.array([p["cls"] for p in P])
    names_of = Counter(lb["place"] for lb in L)
    dense = np.array([len(n) - 1 for n in tree.query_ball_point(pxy, 60)])
    lab_of = defaultdict(list)
    for lb in L:
        lab_of[lb["place"]].append(lb)

    def v_place(i, r=60, mark=False):
        x, y = pxy[i]
        return vignette((x - r, y - r, x + r, y + r), [("circle", (x, y), ROUGE)] if mark else ())

    def v_label(lb):
        s_ = (lb["taille"] or 250) / 250
        x0, y0 = lb["xy"]
        w_ = max(15 * len(lb["text"]) * s_, 60)
        return vignette((x0 - 25, y0 - 70 * s_, x0 + w_ + 25, y0 + 25), [("square", (x0, y0), BLEU)], maxw=260)

    def v_link(lb, pred=None, extra=()):
        x0, y0 = lb["xy"]
        s_ = (lb["taille"] or 250) / 250
        pts = [(x0, y0), (x0 + 15 * len(lb["text"]) * s_, y0 - 40 * s_)]
        mk = [("square", (x0, y0), BLEU)]
        for lb2 in (lb, *extra):
            if lb2["place"] in pid:
                q = pxy[pid[lb2["place"]]]
                pts.append(q)
                mk += [("line", (*lb2["xy"], *q), VERT), ("circle", q, VERT), ("square", lb2["xy"], BLEU)]
        if pred is not None and pred >= 0:
            pts.append(pxy[pred])
            mk += [("line", (x0, y0, *pxy[pred]), ROUGE), ("circle", pxy[pred], ROUGE)]
        return vignette(bbox(pts), mk, maxw=260)

    def exemple_type(sel):
        """Lieu représentatif : nommé, isolé, pas en ruine."""
        sel = sorted(sel, key=lambda i: (P[i]["ruine"], dense[i], nom(P[i]) == "(sans nom)", P[i]["id"]))
        return sel[0] if sel else None

    wb = Workbook()
    wb.remove(wb.active)

    # ============================================================ 1. Pictogrammes
    rows_csv = list(csv.DictReader(CSV.open(encoding="utf-8")))
    n52, n52_cl, n52_sn, n52_ru = Counter(), Counter(), Counter(), Counter()
    for p in P:
        i = DIDO2ID.get(p["type_src"].lower())
        n52[i] += 1
        n52_cl[i] += p["source"] == "triangulated_entities"
        n52_sn[i] += p["id"] not in names_of
        n52_ru[i] += p["ruine"]
    stage = Counter(f["properties"]["category_id"] for f in json.loads(STAGE_GT.read_text(encoding="utf-8"))["features"])
    france = Counter(f["properties"]["type_id"] for f in json.loads(FRANCE.read_text(encoding="utf-8"))["features"])
    conf_txt = {k: ", ".join(f"{c} {v:.0%}" for c, v in sorted(d.items(), key=lambda x: -x[1]) if v >= .05) for k, (_, d, _) in CONF.items()}
    rows = []
    order = sorted(rows_csv, key=lambda r: (CLS[int(r["id"])].startswith("hors"), -n52[int(r["id"])], int(r["id"])))
    for r in order:
        i = int(r["id"])
        c = CLS[i]
        c0 = c.split(" ")[0]
        rows.append([i, r["type"], r["classe"] if r["classe"] != "NULL" else "—", c, COARSE.get(i, "other"), SIGNE[i][0], SIGNE[i][1],
                     "oui" if r["sym_nom_ruine"] != "NULL" else "non", n52[i] or 0, n52_cl[i] or 0, n52_sn[i] or 0, n52_ru[i] or 0,
                     stage[i], france[i], conf_txt.get(c0, "") if "(" not in c and c0 in CONF else "", r["sym_nom"], r["sym_taille"], r["sym_shift"]])
    imgs = []
    for r in order:
        j = exemple_type([k for k, p in enumerate(P) if DIDO2ID.get(p["type_src"].lower()) == int(r["id"])])
        imgs.append(None if j is None else v_place(j, 130 if cls[j] in ("ville", "bourg") else 60))
    ws = wb.create_sheet("1_Pictogrammes")
    hdr = ["id Cassini", "Type", "Regroupement (CSV)", "Classe du modèle (17)", "Super-catégorie (coarse)", "Signe gravé", "Typographie du nom",
           "Variante ruine", "Nb F52", "dont chefs-lieux", "dont sans nom", "dont ruines", "Nb F52 (vérité terrain du stage, LoC)",
           "Nb France (échantillon du stage)", "Confusions YOLO ≥ 5 % (notre validation)",
           "Dessin SVG (Didomena)", "Taille du dessin", "Décalage du dessin (dx,dy)"]
    last = table(ws, 1, hdr, rows, {1: 8, 2: 20, 3: 15, 4: 20, 5: 15, 6: 42, 7: 24, 8: 9, 9: 8, 10: 9, 11: 9, 12: 8, 13: 11, 14: 11, 15: 30,
                                    16: 16, 17: 9, 18: 12}, imgs=imgs)
    t = last + 1
    ws.cell(t, 2, "Total").font = Font(name="Arial", bold=True)
    for col in (9, 10, 11, 12, 13, 14):
        L_ = XL(col)
        ws.cell(t, X(col), f"=SUM({L_}2:{L_}{last})").font = Font(name="Arial", bold=True)
    # combinaisons : groupes de signes reliés de proche en proche à moins de 50 px (≈ 280 m)
    pr = np.array(sorted(tree.query_pairs(50)))
    adj = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P)))
    _, comp = connected_components(adj, directed=False)
    groups = defaultdict(list)
    for i, k in enumerate(comp):
        groups[k].append(i)
    grp, gsame, gone, gex, gmem = Counter(), Counter(), Counter(), defaultdict(list), defaultdict(list)
    for mem in groups.values():
        if len(mem) < 2:
            continue
        key = " + ".join(sorted(cls[i] for i in mem))
        grp[key] += 1
        noms = [norm(P[i]["nom"]) for i in mem if (P[i]["nom"] or "").strip() not in VIDE]
        gsame[key] += len(noms) == len(mem) and len(set(noms)) == 1
        gone[key] += sum(names_of[P[i]["id"]] for i in mem) <= 1
        cx, cy = pxy[mem].mean(0)
        gmem[key].append(mem)
        gex[key].append(f"{' / '.join(sorted(set(nom(P[i]) for i in mem)))} ({cx:.0f},{cy:.0f})")
    LECT = {
        "hameau + hameau": ("hameau en plusieurs îlots, ou hameaux voisins", "deux signes identiques collés : doublon ou deux lieux ?"),
        "hameau + maison": ("hameau et ferme isolée", "—"),
        "hameau + moulin_a_eau": ("moulin du hameau, sur le ruisseau", "le nom du hameau vaut parfois pour le moulin"),
        "maison + maison": ("groupe de fermes (souvent « chez … »)", "noms voisins concurrents"),
        "moulin_a_eau + moulin_a_eau": ("moulins en série sur un même bief (« Mns de … »)", "un seul nom pour plusieurs roues"),
        "maison + moulin_a_eau": ("moulin et sa maison", "—"),
        "chateau + clocher": ("paroisse avec son château (cas prévu par la légende)", "deux noms ou un seul (le château porte souvent le nom du village)"),
        "chapelle + hameau": ("chapelle du hameau", "—"),
        "chapelle + chateau": ("chapelle du château", "—"),
        "chateau + hameau": ("château et son hameau", "même nom fréquent"),
        "chateau + maison": ("château et dépendance", "—"),
        "clocher + moulin_a_eau": ("moulin du village", "—"),
        "clocher + hameau": ("village en plusieurs îlots", "—"),
    }
    crows, cimgs = [], []
    for key, v in grp.most_common():
        if v < 3 and not any(c in key for c in ("bourg", "ville")):
            continue
        lec, t4 = LECT.get(key, ("—", "—"))
        crows.append([key, v, gsame[key], gone[key], ex(gex[key][::max(1, len(gex[key]) // 4)]), lec, t4])
        mem = gmem[key][0]
        cimgs.append(vignette(bbox(pxy[mem], 60), [("circle", pxy[i], ROUGE) for i in mem]))
    tc = t + 3
    ws.cell(tc - 1, 1, "Combinaisons de pictogrammes : signes groupés à moins de 50 px (≈ 280 m) les uns des autres, F52").font = TITLE
    lastc = table(ws, tc, ["Combinaison", "Groupes F52", "dont tous du même nom", "dont un seul toponyme pour le groupe", "Exemples (nom, position px)",
                           "Lecture probable", "Conséquence liage"], crows, imgs=cimgs)
    t = lastc
    notes(ws, t, [
        f"Combinaisons : {sum(grp.values())} groupes de 2 signes ou plus, reliés de proche en proche à moins de 50 px ; lignes = combinaisons d'au moins 3 groupes,"
        " plus toutes celles avec bourg ou ville. « Lecture probable » = hypothèse à vérifier dans le visualiseur (recherche par nom ou position).",
        "Bourgs et villes sont des points (chefs-lieux) dans Didomena ; un château au bord de l'îlot est saisi à part (Beauregard l'Évêque), l'église dessinée sur l'îlot",
        "ne l'est en général pas (Billom) : combinaisons avec bourg / ville rares (22 bourgs et 16 villes sur la F52).",
        "Nb F52 (vérité terrain du stage) : f52_highres_detailed_cleaned.geojson (recalée sur l'exemplaire LoC, 4 566 points, catégories = id Cassini ; les 2 commanderies y sont isolées).",
        "Nb France : france_cassini_toponyms.geojson (dossier « extraction de vignettes WMS » du stage, 29 736 lieux typés : échantillon, pas un inventaire complet).",
        "Exemple visuel : extrait du raster Didomena (CC BY 3.0 FR) autour d'un lieu nommé et isolé du type ; combinaisons : cercles rouges = signes du groupe.",
        f"Types, regroupements, signes et typographie : {CSV.name} (dossier de stage), colonne « commentaires » condensée.",
        "Le CSV est la table de symbologie du projet QGIS Didomena : chaque lieu y est dessiné avec le SVG `sym_nom` (ou `sym_nom_ruine` si ruine),",
        "à la taille `sym_taille`, décalé de `sym_shift` pour que le pied du dessin tombe sur le point. Ces 3 colonnes servent au rendu, pas à l'analyse.",
        "Classe du modèle : table de passage de scripts/build_f52_gt.py ; « (supposé) » = type absent des 17 classes, rattachement à vérifier.",
        "Super-catégorie : SQL_f52_clean_supercategories.sql du stage. Effectifs F52 : " + SRC_F52 + ".",
        "Confusions : matrice normalisée de notre validation (outputs/chauffage/baseline_val/confusion_matrix_normalized.png), part des vrais objets de la classe.",
        "Colonne « Notes » (fond jaune) : à remplir carte en main (visualiseur F52).",
    ])
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(hdr) + 2)}{last}"

    # ============================================================ 2. Toponymes
    vis = [lb for lb in L]
    pc = lambda lb: P[pid[lb["place"]]]["cls"] if lb["place"] in pid else None  # noqa: E731
    RULES = [
        ("Typographie", "Capitales (villes)", "nom d'une ville. CSV : « majuscules droites » ; couche nationale du stage : surtout capitales italiques", lambda lb: pc(lb) == "ville",
         "facile à lire, mais grand corps et lettres espacées : boîte très large", "nom souvent éloigné du signe (îlot bâti)"),
        ("Typographie", "Minuscules droites (paroisses, bourgs)", "nom d'un clocher ou d'un bourg (chef-lieu)", lambda lb: lb["source"] == "triangulated_entities" and pc(lb) in ("clocher", "bourg"),
         "corps moyen à grand", "nom grand, centré sur le groupe d'habitat plutôt que sur le clocher"),
        ("Typographie", "Italiques (autres lieux)", "nom d'un lieu non chef-lieu", lambda lb: lb["source"] == "relative_entities_labels",
         "petit corps, italique penché, ligatures, s long (ſ)", "nom proche du signe, en général à droite"),
        ("Forme", "Article initial", "commence par le, la, les, l', du, des", lambda lb: re.match(r"(?i)(le|la|les|du|des)\b|l'", lb["text"]),
         "article parfois détaché ou plus petit", "—"),
        ("Forme", "Saint (St, Ste)", "contient St ou Ste", lambda lb: re.search(r"\bSte?\b", lb["text"]),
         "abréviation avec lettre suscrite (Sᵗ) à normaliser", "—"),
        ("Forme", "Abréviation (hors Saint)", "Mn, Gd, Pt, Ch, Chât., Fme, Succ.…", lambda lb: re.search(r"\b(Mn|Mns|Gd|Gde|Pt|Pte|Ch|Chau|Chât|Succ|Fme|Fe|Hau|Hx|Bg|Ab|Pr)\b\.?", lb["text"]),
         "à développer ou non : choix de transcription à fixer", "« Mn » annonce un moulin : indice de classe"),
        ("Forme", "« chez X »", "commence par chez", lambda lb: re.match(r"(?i)chez\b", lb["text"]),
         "—", "souvent plusieurs maisons « chez … » voisines : concurrents"),
        ("Forme", "Nom composé (près, lès, sur, sous)", "contient près / lès / sur / sous après le premier mot", lambda lb: re.search(r".\b(pr[eè]s|lès|sur|sous)(?![a-z])", lb["text"]),
         "souvent sur deux lignes", "deuxième ligne décalée"),
        ("Forme", "Notification (Succ., annexe…)", "mention de nature du lieu : Succ. (succursale), annexe ; souvent en italique sous le nom en romain",
         lambda lb: re.search(r"\b(Succ|[Aa]nnexe)", lb["text"]), "2e ligne d'un autre style que le nom, à ne pas lire comme un toponyme",
         "rattacher la mention au même lieu que le nom"),
        ("Forme", "Nom générique (moulin, forge, tuilerie…)", "commence par un nom commun de bâtiment", lambda lb: re.match(r"(?i)(Mn|Moulin|Forge|Tuilerie|Grange|Croix|Pont|Bois|Cabane|Chapelle|Justice|Calvaire|Chau|Château|Maison|Fme|Ferme|Bergerie)\b", lb["text"]),
         "désigne la fonction plus qu'un nom propre", "indice direct de la classe du signe"),
        ("Forme", "Nom d'eau rattaché à un lieu", "Canal, Étang, Lac, Fontaine, Source, Riv., Ruisseau", lambda lb: re.search(r"(?i)\b(canal|[eé]tang|lac|fontaine|font|source|riv|ruiss)", lb["text"]),
         "—", "le nom désigne l'eau, pas le signe (ex. Canal de la Barge → château)"),
        ("Mise en page", "Deux lignes", "chef-lieu avec 2e ligne, ou « $ » (retour à la ligne) dans la transcription Didomena",
         lambda lb: lb["lignes"] > 1 or "$" in lb["text"], "deux boîtes à réunir", "ancre sur la 1re ligne seulement"),
        ("Mise en page", "Nom long (> 15 caractères)", "plus de 15 caractères", lambda lb: len(lb["text"]) > 15,
         "risque de coupure par une route, une rivière, des hachures", "boîte longue : le signe peut être sous le nom"),
        ("Mise en page", "Nom court (≤ 3 caractères)", "3 caractères ou moins", lambda lb: len(lb["text"]) <= 3,
         "confusion possible avec un fragment de mot", "—"),
        ("Saisie", "Lecture incertaine", "champ « incertain » de Didomena", lambda lb: lb["incertain"], "transcription douteuse dans la vérité terrain", "—"),
        ("Saisie", "Non visible", "champ « visible » = faux", lambda lb: not lb["visible"], "nom connu mais non lisible sur la feuille", "—"),
    ]
    con = sqlite3.connect(GPKG)
    nat = {(ft, ca, gr): n for ft, ca, gr, n in con.execute("SELECT featuretype, casse, graphie, count(*) FROM villes_bourg_villages_abbayes GROUP BY 1, 2, 3")}
    con.close()
    fmt = lambda ft: " ; ".join(f"{ca} {gr} {n:,}".replace(",", " ") for (f_, ca, gr), n in sorted(nat.items(), key=lambda x: -x[1]) if f_ == ft and ca)  # noqa: E731
    FR = {"Capitales (villes)": "villes : " + fmt("ville"),
          "Minuscules droites (paroisses, bourgs)": "clochers : " + fmt("clocher") + " | bourgs : " + fmt("bourg"),
          "Italiques (autres lieux)": "abbayes : " + fmt("abbaye") + " (seuls autres lieux de la couche)"}
    rows, imgs = [], []
    for fam, cas, defi, f, t3, t4 in RULES:
        sel = [lb for lb in vis if f(lb)]
        rows.append([fam, cas, defi, len(sel), f"=E{len(rows) + 2}/{len(vis)}", ex([lb["text"] for lb in sel][::max(1, len(sel) // 4)]), t3, t4, FR.get(cas, "")])
        imgs.append(v_label(sel[0]) if sel else None)
    # graphie Cassini ≠ nom actuel (chefs-lieux)
    tri = {f["properties"]["gid"]: f["properties"] for f in json.loads(Path("data/sources/cassini_f52_didomena/cassini52_total/qgis_project/data/triangulated_entities.geojson").read_text(encoding="utf-8"))["features"]}
    diff, dlb = [], []
    nchef = 0
    for lb in L:
        if lb["source"] != "triangulated_entities":
            continue
        nchef += 1
        pr = tri.get(int(lb["place"][1:]))
        mod = (pr or {}).get("nom1999") or ""
        if mod and norm(lb["text"].split(" pr")[0]).replace(" ", "") != norm(mod).replace(" ", "").replace("saint", "st").replace("sainte", "ste"):
            diff.append(f"{lb['text']} → {mod}")
            dlb.append(lb)
    rows.append(["Forme", "Graphie Cassini ≠ nom actuel (chefs-lieux)", "étiquette ≠ nom de 1999 (accents, tirets, Saint ignorés)", len(diff), f"=E{len(rows) + 2}/{nchef}",
                 ex(diff[::max(1, len(diff) // 4)]), "un modèle de langue « corrige » vers la forme moderne : à éviter ou à mesurer", "liage à un référentiel (INSEE, Cassini EHESS)", ""])
    imgs.append(v_label(dlb[0]) if dlb else None)
    rows.append(["Absent de la vérité terrain", "Noms non liés à un lieu ponctuel", "rivières, forêts, régions, routes, mentions de carte", "non compté", "",
                 "Riv. d'Allier ; Forêt de … (à relever)", "faux positifs du spotting, à filtrer ou à annoter", "à exclure du liage", ""])
    imgs.append(None)
    for cas, defi, f, t3 in [
        ("s long et ligatures", "transcrits ſ, ß (= ſs), ﬅ (= ſt) ; β = faute de frappe pour ß ?", lambda t_: re.search("[ſßﬅβ]", t_),
         "règle de normalisation à fixer avant de mesurer le taux d'erreur (CER) ; un OCR moderne lira « f » ou « s »"),
        ("Accents", "au moins une lettre accentuée (Cassini en grave peu)", lambda t_: re.search("[àâçèéëêôüÉœ]", t_),
         "accents de la transcription ou de la gravure ? à vérifier"),
    ]:
        sel = [lb for lb in vis if f(lb["text"])]
        rows.append(["Transcription", cas, defi, len(sel), f"=E{len(rows) + 2}/{len(vis)}", ex([lb["text"] for lb in sel][::max(1, len(sel) // 4)]), t3, "—", ""])
        imgs.append(v_label(sel[0]) if sel else None)
    ws = wb.create_sheet("2_Toponymes")
    hdr = ["Famille", "Cas", "Définition / règle de repérage", "Nb F52", "Part des toponymes", "Exemples F52", "Difficulté T3 (lecture)", "Difficulté T4 (liage)",
           "France entière (cassini.gpkg du stage : casse, graphie)"]
    last = table(ws, 1, hdr, rows, {1: 16, 2: 30, 3: 36, 4: 8, 5: 10, 6: 44, 7: 34, 8: 34, 9: 34}, imgs=imgs)
    for r in range(2, last + 1):
        ws.cell(r, X(5)).number_format = "0.0%"
    notes(ws, last, [
        f"{len(vis)} toponymes de la F52 ({SRC_F52}). Cas repérés par règles simples (expressions régulières) : un toponyme peut relever de plusieurs cas.",
        "La part de « Graphie Cassini ≠ nom actuel » est rapportée aux toponymes de chefs-lieux (seuls à avoir un nom moderne, nom1999).",
        "France entière : couche villes_bourg_villages_abbayes de cassini.gpkg (dossier du stage, 42 093 lieux), champs casse (grande / petite / capitale) et graphie (romaine / italique).",
        "Exemple visuel : extrait du raster Didomena (CC BY 3.0 FR) autour du 1er exemple ; carré bleu = point d'ancrage du toponyme.",
        "Colonne « Notes » (fond jaune) : à remplir carte en main (visualiseur F52).",
    ])
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:K{last}"

    # ============================================================ 3. Picto-toponymes
    rows, imgs = [], []
    # configurations de liage
    sn = Counter(cls[i] for i, p in enumerate(P) if p["id"] not in names_of)
    for c, v in sn.most_common(6):
        sel = [i for i in range(len(P)) if cls[i] == c and P[i]["id"] not in names_of]
        rows.append(["Signe sans nom", c, v, ex([f"{nom(P[i])} ({P[i]['xy'][0]:.0f},{P[i]['xy'][1]:.0f})" for i in sel][::50]),
                     "rien pour confirmer le signe : seuil de confiance plus délicat", "ne doit recevoir aucun nom"])
        imgs.append(v_place(sel[0], 70, mark=True))
    mul = [P[pid[k]] for k, v in names_of.items() if v > 1 and k in pid]
    rows.append(["Signe à plusieurs noms", "tous types", len(mul), ex([" + ".join(lb["text"] for lb in lab_of[p["id"]]) for p in mul][::5]),
                 "—", "affectation un-à-un impossible"])
    lbs = lab_of[mul[0]["id"]]
    imgs.append(v_link(lbs[0], extra=lbs[1:]))
    QUAL = re.compile(r"(?i)^(Gd|Gde|Grand|Grande|Pt|Pte|Petit|Petite|Ht|Haut|Bas)\.?$")
    qsel = [lb for lb in L if QUAL.match(lb["text"].strip()) and lb["place"] in pid]
    rows.append(["Radical partagé", "qualificatif seul (Gd, Pt, Haut, Bas…)", len(qsel),
                 ex([f"{lb['text']} → {P[pid[lb['place']]]['nom']}" for lb in qsel][::max(1, len(qsel) // 4)]),
                 "deux signes voisins, un radical gravé une seule fois (ex. « Gd Martte Pt »)",
                 "reconstituer le nom (qualificatif + radical voisin) et le rattacher au bon signe ; équivalent de « Ob. / Mittel / Unter » chez Jaeger"])
    imgs.append(v_link(qsel[0]) if qsel else None)
    # position du nom par rapport au signe (boîte estimée, 15 px/caractère)
    pos = Counter()
    posx = defaultdict(list)
    for lb in L:
        if lb["place"] not in pid:
            continue
        x, y = P[pid[lb["place"]]]["xy"]
        s = (lb["taille"] or 250) / 250
        x0, y0 = lb["xy"]
        x1 = x0 + 15 * len(lb["text"]) * s
        if np.hypot(x - x0, y - y0) > 5000:
            continue
        dy = y - y0
        if x < x0 - 10:
            k = "signe à gauche du nom"
        elif x > x1 + 10:
            k = "signe à droite du nom"
        elif dy < -10:
            k = "signe au-dessus du nom"
        elif dy > 10:
            k = "signe sous le nom"
        else:
            k = "signe dans la boîte du nom"
        pos[k] += 1
        posx[k].append(lb)
    for k, v in pos.most_common():
        rows.append(["Position du signe par rapport au nom", k, v, ex([lb["text"] for lb in posx[k]][::max(1, len(posx[k]) // 4)]),
                     "—", "la règle « signe à gauche du début du nom » ne couvre pas tous les cas"])
        imgs.append(v_link(posx[k][0]))
    ws = wb.create_sheet("3_Picto-toponymes")
    hdr = ["Famille", "Configuration", "Nb F52", "Exemples F52", "Conséquence T1-T2 (signes)", "Conséquence T4 (liage)"]
    last = table(ws, 1, hdr, rows, {1: 30, 2: 34, 3: 8, 4: 50, 5: 36, 6: 36}, imgs=imgs)
    notes(ws, last, [
        f"{SRC_F52}. Les combinaisons de pictogrammes (signes groupés) sont dans la feuille 1_Pictogrammes.",
        "Position : boîte de texte estimée depuis le point d'ancrage (15 px par caractère × taille/250, hauteur nulle), tolérance 10 px.",
        "Exemple visuel : raster Didomena (CC BY 3.0 FR) ; carré bleu = point d'ancrage du nom, trait et cercle verts = lien vers son lieu, cercle rouge = signe sans nom.",
        "Colonne « Notes » (fond jaune) : à remplir carte en main (visualiseur F52).",
    ])
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:H{last}"

    # ============================================================ 4. Erreurs YOLO
    def count(f):
        j = json.loads((COCASS / f).read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in j["categories"]}
        return Counter(names[a["category_id"]] for a in j["annotations"]), names
    val, names = count("fraw_detailed_val.json")
    tr_r, _ = count("fraw_detailed_train.json")
    tr_s, _ = count("fsynth_detailed.json")
    met = json.loads(METRICS.read_text(encoding="utf-8"))["par_classe_mAP50-95"]
    f52 = Counter(cls)
    rows, imgs = [], []
    for i in sorted(names):
        c = names[i]
        j = exemple_type([k for k in range(len(P)) if cls[k] == c])
        imgs.append(None if j is None else v_place(j, 130 if c in ("ville", "bourg") else 60))
        rc, d, miss = CONF[c]
        rows.append([i, c, tr_r[c], tr_s[c], f"=E{len(rows) + 2}/(D{len(rows) + 2}+E{len(rows) + 2})", val[c], f52[c], round(met[c], 3), rc,
                     ", ".join(f"{k} {v:.0%}" for k, v in sorted(d.items(), key=lambda x: -x[1])) or "—", miss, FP[c]])
    ws = wb.create_sheet("4_Erreurs_YOLO_étapes_1-2")
    hdr = ["id", "Classe", "Entraînement réel", "Entraînement synthétique", "Part synthétique", "Validation (réel)", "F52 Didomena",
           "mAP50-95 (notre validation)", "Rappel (matrice)", "Confondue avec", "Manquée (fond)", "Part des fausses détections"]
    last = table(ws, 1, hdr, rows, {1: 5, 2: 20, 3: 11, 4: 12, 5: 10, 6: 10, 7: 9, 8: 11, 9: 9, 10: 40, 11: 9, 12: 11}, imgs=imgs)
    for r in range(2, last + 1):
        for col in (5, 9, 11, 12):
            ws.cell(r, X(col)).number_format = "0%"
    t = last + 1
    ws.cell(t, 2, "Total").font = Font(name="Arial", bold=True)
    for col in (3, 4, 6, 7):
        L_ = XL(col)
        ws.cell(t, X(col), f"=SUM({L_}2:{L_}{last})").font = Font(name="Arial", bold=True)
    ws.cell(t, X(5), f"=E{t}/(D{t}+E{t})").number_format = "0%"
    # types d'erreur
    t += 3
    ws.cell(t - 1, 1, "Types d'erreur").font = TITLE
    types = [
        ["Confusion entre signes voisins", "abbaye ↔ prieuré (crosse ouverte / fermée), gentilhommière → maison (fanion), château → hameau, autre → château",
         "matrice de confusion ; diaporama du stage", "classes rares : plus de données (synthétiques), ou classer en 2e passe sur vignette"],
        ["Signe manqué", "calvaire 15 %, justice 10 % : petits signes fins, proches de croix ou de traits", "matrice (ligne « background »)", "seuil plus bas + 2e passe"],
        ["Fausse détection", "surtout prédite hameau (25 %), maison (23 %), château (12 %)", "matrice (colonne « background »)",
         "à regarder : lettres, arbres, hachures ? ou signes réels non annotés"],
        ["Signe tronqué au bord d'une tuile", "boîte partielle ou classe fausse au bord", "diaporama du stage", "recouvrement SAHI (0,6) + fusion"],
        ["Détections imbriquées / doublons", "plusieurs boîtes pour un même signe", "diaporama ; filtres de tests.ipynb", "NMS par aire (iou 0,95) + filtre « inside » 0,2"],
        ["Signe effacé, en forêt, sous hachures", "signe peu contrasté ou recouvert", "diaporama du stage", "augmentation photométrique ; annotation ciblée"],
        ["Vérité terrain incomplète", "signe réel non annoté (ex. petit bâtiment du Canal de la Barge) → fausse détection apparente", "visualiseur F52", "relecture des fausses détections"],
        ["Boîtes de taille fixe", "boîte d'annotation carrée fixe : mAP50-95 pénalisé même si le signe est trouvé", "COCO_CASSINI_*.ipynb (bbox_size)", "mesurer aussi au point (centre dans la boîte)"],
    ]
    timgs = [None] * len(types)
    timgs[6] = vignette((9900, 4150, 10060, 4310), [("circle", (9952, 4230), ROUGE)])
    last2 = table(ws, t, ["Type d'erreur", "Description / exemples", "Source", "Piste"], types, note_col=True, imgs=timgs)
    notes(ws, last2, [
        "Effectifs : annotations de la release Cocass (fraw_detailed_train, fsynth_detailed, fraw_detailed_val) ; F52 : " + SRC_F52 + ".",
        "mAP50-95 : outputs/chauffage/baseline_val/metrics.json (best.pt du stage, ultralytics 8.4.221, imgsz 640) ; le run du stage annonçait 0,674 en moyenne.",
        "Rappel, confusions, manqués, fausses détections : relevés à la main sur confusion_matrix_normalized.png (colonnes = vraie classe), donc arrondis à 0,01.",
        "Exemple visuel : signe de la classe sur le raster Didomena F52 (CC BY 3.0 FR) ; pas encore de prédictions YOLO sur la F52 pour illustrer les erreurs.",
        "Colonne « Notes » (fond jaune) : à remplir.",
    ])
    ws.freeze_panes = "D2"

    # ============================================================ 5. Erreurs liage
    def predD(lb, k=15):
        s = (lb["taille"] or 250) / 250
        x0, y0 = lb["xy"]
        x1 = x0 + k * len(lb["text"]) * s
        cand = tree.query_ball_point([(x0 + x1) / 2, y0], (x1 - x0) / 2 + 300)
        if not cand:
            return -1, x1
        return min(cand, key=lambda j: np.hypot(max(x0 - pxy[j][0], 0, pxy[j][0] - x1), abs(pxy[j][1] - y0)) + 1e-3 * np.hypot(*(pxy[j] - lb["xy"]))), x1

    LL = [lb for lb in L if lb["visible"] and lb["place"] in pid and np.hypot(*(pxy[pid[lb["place"]]] - lb["xy"])) < 5000]
    modes = defaultdict(lambda: [0, 0, [], []])
    dist_rows = defaultdict(lambda: [0, 0, 0])
    cls_rows = defaultdict(lambda: [0, 0, 0])
    failA = failD = 0
    for lb in LL:
        t_ = pid[lb["place"]]
        a_ = int(tree.query(lb["xy"])[1])
        d_, x1 = predD(lb)
        okA, okD = a_ == t_, d_ == t_
        dist = float(np.hypot(*(pxy[t_] - lb["xy"])))
        b = "0-50" if dist < 50 else "50-100" if dist < 100 else "100-200" if dist < 200 else "> 200"
        for tab, key in ((dist_rows, b), (cls_rows, cls[t_])):
            tab[key][0] += 1
            tab[key][1] += okA
            tab[key][2] += okD
        failA += not okA
        failD += not okD
        if okA and okD:
            continue
        x, y = pxy[t_]
        x0, y0 = lb["xy"]
        tags = []
        if dist > 300:
            tags.append("Ancre très loin du signe (> 300 px) : saisie à vérifier")
        if lb["source"] == "triangulated_entities":
            tags.append("Chef-lieu (grand nom, ancrage bas-gauche)")
        if lb["lignes"] > 1:
            tags.append("Nom sur deux lignes")
        if x > x1 + 10:
            tags.append("Signe à droite de la fin du nom")
        elif x0 - 10 <= x <= x1 + 10 and abs(y - y0) > 40:
            tags.append("Signe au-dessus ou au-dessous du nom (> 40 px)")
        if dense[t_] >= 4:
            tags.append("Zone dense (≥ 4 lieux à moins de 60 px)")
        conc = {}
        for ok, pred, col in ((okA, a_, 0), (okD, d_, 1)):
            if not ok and pred >= 0:
                conc[col] = "Concurrent de même classe" if cls[pred] == cls[t_] else "Concurrent d'une autre classe"
        if re.search(r"(?i)\b(canal|[eé]tang|lac|fontaine|source|riv|ruiss)", lb["text"]):
            tags.append("Nom d'eau rattaché à un lieu")
        if P[t_]["incertain"]:
            tags.append("Lieu incertain")
        if names_of[lb["place"]] > 1:
            tags.append("Lieu à plusieurs noms")
        for tg in set(tags):
            modes[tg][0] += not okA
            modes[tg][1] += not okD
            if len(modes[tg][2]) < 40 and not okD:
                modes[tg][2].append(lb["text"])
                modes[tg][3].append((lb, d_))
        for col, tg in conc.items():
            modes[tg][col] += 1
            if col == 1 and len(modes[tg][2]) < 40:
                modes[tg][2].append(lb["text"])
                modes[tg][3].append((lb, d_))
    rows = []
    PISTE = {
        "Ancre très loin du signe (> 300 px) : saisie à vérifier": "relecture : erreur de Didomena (ex. St Flour près Courpière) ou vrai nom éloigné",
        "Chef-lieu (grand nom, ancrage bas-gauche)": "traiter à part : grand corps, droit ; viser le clocher / l'îlot rouge le plus proche du centre du nom",
        "Nom sur deux lignes": "réunir les deux lignes avant le liage",
        "Signe à droite de la fin du nom": "boîte vraie (spotting) au lieu de l'estimation ; tester les deux côtés",
        "Signe au-dessus ou au-dessous du nom (> 40 px)": "tenir compte de la hauteur du texte (h > 0) ; vraie boîte",
        "Zone dense (≥ 4 lieux à moins de 60 px)": "affectation globale (un-à-un) ; contexte visuel (VLM)",
        "Concurrent de même classe": "seule la géométrie peut trancher : affectation globale",
        "Concurrent d'une autre classe": "utiliser la classe : typographie ↔ type de lieu (italique ↔ hameau, droit ↔ clocher), « Mn » ↔ moulin",
        "Nom d'eau rattaché à un lieu": "décider : nom d'eau = pas un nom de lieu (à exclure) ou garder le rattachement Didomena",
        "Lieu incertain": "vérifier la vérité terrain",
        "Lieu à plusieurs noms": "autoriser plusieurs noms par signe",
    }
    imgs = []
    for k in PISTE:
        if k in modes:
            nA, nD, exs, objs = modes[k]
            rows.append([k, nA, nD, f"=D{len(rows) + 2}/{failD}", ex(exs[::max(1, len(exs) // 4)]), PISTE[k]])
            imgs.append(v_link(objs[0][0], objs[0][1]) if objs else None)
    ws = wb.create_sheet("5_Erreurs_liage_règles")
    hdr = ["Mode d'échec", "Échecs A (plus proche lieu)", "Échecs D (boîte estimée)", "Part des échecs D", "Exemples (échecs D)", "Piste de correction"]
    last = table(ws, 1, hdr, rows, {1: 40, 2: 12, 3: 12, 4: 10, 5: 44, 6: 50}, imgs=imgs)
    for r in range(2, last + 1):
        ws.cell(r, X(4)).number_format = "0%"
    t = last + 1
    ws.cell(t, 1, f"Total des échecs (toponymes visibles : {len(LL)})").font = Font(name="Arial", bold=True)
    ws.cell(t, 2, failA).font = Font(name="Arial", bold=True)
    ws.cell(t, X(3), failD).font = Font(name="Arial", bold=True)
    # par distance
    t += 3
    ws.cell(t - 1, 1, "Justesse selon la distance nom → signe").font = TITLE
    drows = [[f"{k} px", v[0], v[1], v[2]] for k, v in sorted(dist_rows.items(), key=lambda x: ["0-50", "50-100", "100-200", "> 200"].index(x[0]))]
    last2 = table(ws, t, ["Distance", "Toponymes", "Justes A", "Justes D"], drows, note_col=False)
    for r in range(t + 1, last2 + 1):
        ws.cell(r, 5, f"=C{r}/B{r}").number_format = "0%"
        ws.cell(r, 6, f"=D{r}/B{r}").number_format = "0%"
    ws.cell(t, 5, "Justesse A").font, ws.cell(t, 5).fill = HEAD, HFILL
    ws.cell(t, 6, "Justesse D").font, ws.cell(t, 6).fill = HEAD, HFILL
    # par classe
    t = last2 + 3
    ws.cell(t - 1, 1, "Justesse selon la classe du signe").font = TITLE
    crows = [[k, v[0], v[1], v[2]] for k, v in sorted(cls_rows.items(), key=lambda x: -x[1][0])]
    last3 = table(ws, t, ["Classe", "Toponymes", "Justes A", "Justes D"], crows, note_col=False)
    for r in range(t + 1, last3 + 1):
        ws.cell(r, 5, f"=C{r}/B{r}").number_format = "0%"
        ws.cell(r, 6, f"=D{r}/B{r}").number_format = "0%"
    ws.cell(t, 5, "Justesse A").font, ws.cell(t, 5).fill = HEAD, HFILL
    ws.cell(t, 6, "Justesse D").font, ws.cell(t, 6).fill = HEAD, HFILL
    notes(ws, last3, [
        f"{SRC_F52}. Positions vraies, lien masqué puis prédit (« oracle » : détection parfaite). Toponymes visibles, erreur de saisie « Chey » exclue.",
        "A = lieu le plus proche du point d'ancrage ; D = lieu le plus proche de la boîte de texte estimée (15 px par caractère × taille/250), comme scripts/link_oracle.py",
        "et le visualiseur, mais ici sur toute la feuille (pas de partage ouest / est). Un échec peut relever de plusieurs modes : les colonnes ne s'additionnent pas.",
        "« Concurrent » = lieu choisi à tort, compté séparément pour A et pour D (même classe que le vrai lieu, ou non).",
        "Exemple visuel : 1er échec de D (raster Didomena, CC BY 3.0 FR) ; carré bleu = ancrage du nom, vert = vrai lieu, rouge = lieu choisi par D.",
        "Colonne « Notes » (fond jaune) : à remplir.",
    ])
    ws.freeze_panes = "D2"

    for w in wb.worksheets:
        w.sheet_view.zoomScale = 110
    wb.save(a.out)
    print(f"→ {a.out}")
    print("groupes :", grp.most_common(8))
    print("position :", pos.most_common())
    print("échecs A/D :", failA, failD, {k: v[:2] for k, v in modes.items()})


if __name__ == "__main__":
    main()
