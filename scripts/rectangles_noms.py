"""Rectangles des noms de la feuille 52 : on refait le rendu des étiquettes de Didomena et on mesure leur emprise.

Didomena (doi:10.25721/65a8-5q97, CC BY 3.0 FR) ne donne pour chaque nom qu'un point d'ancrage et une taille de police : les
saisisseurs ont placé ces points pour que le texte dessiné par QGIS recouvre le nom gravé. En redessinant ce texte avec les mêmes
règles que leur projet QGIS (`qgis_project/Cassini52_local_20190620.qgz`), on obtient donc à peu près le rectangle du nom gravé.

Règles relues dans le .qgs (QGIS 3.4, 2019) :
- noms ordinaires (`relative_entities_labels`, filtre `visible` = vrai) : placement « autour du point » (placement 1) dans le quadrant
  droit (quadOffset 5) → bord gauche du texte sur le point, texte centré verticalement sur le point ; décalage yOffset = −85 unités carte
  (en QGIS un décalage Y positif descend : −85 m = le texte monte de 85 m) ; EB Garamond Medium Italic ; taille = `p_taille` en unités
  carte (m) ; espacement des lettres = `p_espacement` (m) ; `$` = retour à la ligne, interligne 0,7 ;
- chefs-lieux (`triangulated_entities`, règles « Première ligne » / « Deuxième ligne ») : position imposée `X_etiquette`/`Y_etiquette`,
  sans alignement imposé → coin bas-gauche de la boîte (défaut QGIS : gauche / bas) ; EB Garamond Medium, italique si `b_italique` = 1 ;
  `upper()` pour les villes ; taille `Taille_Police` ; espacements `Espacement_lettre` / `Espacement_mot` ; ligne 2 (`Etiquette_2`,
  toujours en italique) en (X + `dx_ligne2`, Y − `dy_ligne2`), taille `Ligne2_Taille_Police`.
- boîte QGIS : hauteur = ascent + descent de la police (hhea : 1,007 + 0,298 em) + (n − 1) × cette hauteur × interligne ; ligne de base
  de la dernière ligne à 0,25 × ascent au-dessus du bas de la boîte (heuristique de QgsTextRenderer).

Le rectangle retenu est l'emprise de l'encre du texte redessiné (glyphes réels de la police fournie par Didomena, `assets/fonts/`),
pas la boîte QGIS (qui ajoute les approches et l'interlignage).

Contrôle : pour chaque nom, corrélation (cv2.matchTemplate) entre le texte redessiné et le noir du raster dans une fenêtre de ±R px ;
on en tire le biais global (médiane des décalages), corrigé dans la sortie, et un repérage des noms inclinés (un texte tourné de
±8 à ±24° corrèle nettement mieux). Puis transport des 4 coins vers le JP2 LoC par la même plaque mince que
`scripts/recale_didomena_loc.py` (points d'appui `data/intermediaires/f52_didomena_loc/points_appui.npz`).

Sorties : `data/intermediaires/f52_noms_rectangles.json`, `outputs/rectangles_noms/controle_*.jpg`.
Usage : uv run python scripts/rectangles_noms.py [--rayon 40] [--sans-controle]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import RBFInterpolator

QGIS = Path("data/sources/cassini_f52_didomena/cassini52_total/qgis_project")
SRC = QGIS / "data"
FONTS = QGIS / "assets" / "fonts"
GT = Path("data/intermediaires/f52_didomena_bnf/f52_gt.json")
APPUI = Path("data/intermediaires/f52_didomena_loc/points_appui.npz")
LOC = Path("data/sources/cassini_loc/cs000052.jp2")
OUT = Path("data/intermediaires/f52_noms_rectangles.json")
IMG = Path("outputs/rectangles_noms")
ASC, DESC = 1.007, 0.298           # hhea EB Garamond (unités d'em)
LH = ASC + DESC                    # hauteur d'une ligne (QFontMetrics ascent + descent)
ANGLES = [-24, -16, -8, 8, 16, 24]  # essais d'inclinaison (degrés)
SEUIL, ECART = 0.40, 0.05          # calage local jugé fiable

_fonts: dict = {}


def police(italique: bool, px: float) -> ImageFont.FreeTypeFont:
    k = (italique, round(px * 4) / 4)
    if k not in _fonts:
        nom = "EBGaramond-MediumItalic.ttf" if italique else "EBGaramond-Medium.ttf"
        _fonts[k] = ImageFont.truetype(str(FONTS / nom), size=max(1, round(px)))
    return _fonts[k]


def ligne_encre(texte: str, italique: bool, em: float, esp_l: float, esp_m: float):
    """Dessine une ligne (ligne de base à l'origine) ; renvoie (masque uint8, x0, y0) avec (x0, y0) = coin haut-gauche du masque
    relativement à l'origine (bord gauche, ligne de base), en px. Espacements en px ajoutés après chaque caractère / espace."""
    f = police(italique, em)
    pos, x = [], 0.0
    for i, ch in enumerate(texte):
        pos.append(f.getlength(texte[:i]) + i * esp_l + texte[:i].count(" ") * esp_m)
    larg = int((pos[-1] if pos else 0) + 2 * em + 8)
    h_haut, h_bas = int(1.4 * em) + 4, int(0.6 * em) + 4
    im = Image.new("L", (larg + 8, h_haut + h_bas), 0)
    d = ImageDraw.Draw(im)
    for ch, x in zip(texte, pos):
        if ch != " ":
            d.text((4 + x, h_haut), ch, font=f, fill=255, anchor="ls")
    return np.asarray(im), -4.0, -float(h_haut)


def lignes_du_nom(e: dict, res: float, inv) -> list[dict]:
    """Liste des lignes à dessiner : texte, italique, em (px), espacements (px), origine de la ligne de base (px raster)."""
    out = []
    if e["kind"] == "ordinaire":
        c, r = inv * tuple(e["xy_carte"])
        S = e["taille"] / res
        txt = e["lignes_txt"]
        n = len(txt)
        H = LH * S + (n - 1) * LH * S * 0.7
        bas = r - 85.0 / res + H / 2            # yOffset −85 m → le texte monte de 85 m
        for i, t in enumerate(txt):
            yb = bas - 0.25 * ASC * S - (n - 1 - i) * LH * S * 0.7
            out.append(dict(t=t, it=True, em=S, el=e["esp_l"] / res, em_=0.0, x=c, y=yb))
    else:
        for L in e["lignes_cl"]:
            c, r = inv * (L["X"], L["Y"])
            S = L["taille"] / res
            n = len(L["txt"])
            for i, t in enumerate(L["txt"]):
                yb = r - 0.25 * ASC * S - (n - 1 - i) * LH * S * 0.7
                out.append(dict(t=t, it=L["it"], em=S, el=L["esp_l"] / res, em_=L["esp_m"] / res, x=c, y=yb))
    return out


def rendre(lignes: list[dict], echelle: float = 1.0):
    """Masque du nom entier en px raster : (masque, col0, row0, bbox [x, y, w, h]) ; échelle autour de l'origine de la 1re ligne."""
    parts = []
    ox, oy = lignes[0]["x"], lignes[0]["y"]
    for L in lignes:
        m, x0, y0 = ligne_encre(L["t"], L["it"], L["em"] * echelle, L["el"] * echelle, L["em_"] * echelle)
        bx = ox + (L["x"] - ox) * echelle + x0
        by = oy + (L["y"] - oy) * echelle + y0
        parts.append((m, bx, by))
    c0 = int(np.floor(min(p[1] for p in parts)))
    r0 = int(np.floor(min(p[2] for p in parts)))
    c1 = int(np.ceil(max(p[1] + p[0].shape[1] for p in parts)))
    r1 = int(np.ceil(max(p[2] + p[0].shape[0] for p in parts)))
    M = np.zeros((r1 - r0, c1 - c0), np.uint8)
    for m, bx, by in parts:
        cc, rr = int(round(bx)) - c0, int(round(by)) - r0
        sub = M[rr:rr + m.shape[0], cc:cc + m.shape[1]]
        np.maximum(sub, m[:sub.shape[0], :sub.shape[1]], out=sub)
    ys, xs = np.nonzero(M > 64)
    if len(xs) == 0:
        return None
    M = M[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    col0, row0 = c0 + xs.min(), r0 + ys.min()
    return M, col0, row0, [float(col0), float(row0), float(M.shape[1]), float(M.shape[0])]


def charger() -> list[dict]:
    gt = json.loads(GT.read_text(encoding="utf-8"))
    ids = {lb["id"]: lb for lb in gt["labels"]}
    noms = []
    for f in json.loads((SRC / "relative_entities_labels.geojson").read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        i = f"l{p['uid']}"
        if i not in ids:
            continue
        noms.append(dict(id=i, kind="ordinaire", texte=ids[i]["text"], visible=bool(p["visible"]), xy_carte=f["geometry"]["coordinates"],
                         taille=float(p["p_taille"]), esp_l=float(p["p_espacement"] or 0), lignes_txt=p["etiquette"].split("$")))
    for f in json.loads((SRC / "triangulated_entities.geojson").read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        i = f"lt{p['gid']}"
        if i not in ids:
            continue
        t1 = p["Etiquette_1"] or ""
        if p["typecart"] == "ville":
            t1 = t1.upper()
        L = [dict(txt=t1.split("$"), X=p["X_etiquette"], Y=p["Y_etiquette"], taille=float(p["Taille_Police"]),
                  it=p.get("b_italique") == 1, esp_l=float(p["Espacement_lettre"] or 0), esp_m=float(p["Espacement_mot"] or 0))]
        if (p.get("Etiquette_2") or "").strip():
            L.append(dict(txt=[p["Etiquette_2"]], X=p["X_etiquette"] + (p["dx_ligne2"] or 0), Y=p["Y_etiquette"] - (p["dy_ligne2"] or 0),
                          taille=float(p["Ligne2_Taille_Police"] or p["Taille_Police"]), it=True,
                          esp_l=float(p["Espacement_lettre"] or 0), esp_m=float(p["Espacement_mot"] or 0)))
        noms.append(dict(id=i, kind="chef-lieu", texte=ids[i]["text"], visible=True, lignes_cl=L))
    return noms


def correl(noir: np.ndarray, M: np.ndarray, col0: int, row0: int, R: int):
    """Meilleur décalage (dx, dy) du masque M sur le noir du raster dans ±R px, et scores (au décalage nul, au meilleur)."""
    H, W = noir.shape
    a, b = row0 - R, col0 - R
    if a < 0 or b < 0 or row0 + M.shape[0] + R > H or col0 + M.shape[1] + R > W or M.std() == 0:
        return None
    win = noir[a:row0 + M.shape[0] + R, b:col0 + M.shape[1] + R]
    T = cv2.GaussianBlur(M.astype(np.float32), (0, 0), 2.0)   # flou : tolère l'écart entre glyphes modernes et gravure
    sc = cv2.matchTemplate(win, T, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(sc)
    # second pic, hors d'un voisinage du premier (demi-hauteur, quart de largeur) : un calage fiable doit se détacher
    hy, hx = max(3, M.shape[0] // 2), max(3, M.shape[1] // 4)
    sc2 = sc.copy()
    sc2[max(0, loc[1] - hy):loc[1] + hy + 1, max(0, loc[0] - hx):loc[0] + hx + 1] = -1
    return loc[0] - R, loc[1] - R, float(sc[R, R]), float(mx), float(sc2.max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rayon", type=int, default=40)
    ap.add_argument("--sans-controle", action="store_true")
    a = ap.parse_args()
    src = rasterio.open(SRC / "original_georeferenced.tif")
    inv, res = ~src.transform, src.res[0]
    W, H = src.width, src.height
    noms = charger()
    print(f"noms : {len(noms)} ({dict(Counter(n['kind'] for n in noms))}) ; raster {W} × {H}, {res:.3f} m/px", flush=True)

    rgb = src.read([1, 2, 3])
    noir = np.clip(170.0 - rgb.max(axis=0).astype(np.float32), 0, 170)   # encre noire : sombre dans les 3 canaux (lavis, relief brun : non)
    del rgb

    # 1. rendu à la règle Didomena
    for n in noms:
        n["_lignes"] = lignes_du_nom(n, res, inv)
        r = rendre(n["_lignes"])
        n["_r"] = r
        n["hors_raster"] = r is None or not (0 <= r[3][0] < W and 0 <= r[3][1] < H)

    # 2. contrôle : décalage du texte redessiné vers le noir du raster, à plusieurs échelles (échantillon) puis pour tous
    ok = [n for n in noms if not n["hors_raster"] and n["visible"]]
    rng = np.random.default_rng(0)
    ech = rng.choice(len(ok), min(600, len(ok)), replace=False)
    scores_echelle = {}
    for s in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):
        v = []
        for k in ech:
            r = rendre(ok[k]["_lignes"], s)
            c = r and correl(noir, r[0], r[1], r[2], a.rayon)
            if c:
                v.append(c[3])
        scores_echelle[s] = round(float(np.median(v)), 3)
    print("score médian du meilleur calage selon l'échelle :", scores_echelle, flush=True)

    for n in ok:
        n["_c"] = correl(noir, *n["_r"][:3], a.rayon)
        c = n["_c"]
        n["_fiable"] = bool(c and c[3] >= SEUIL and c[3] - c[4] >= ECART)
    cs = [n for n in ok if n["_fiable"]]
    dx = np.array([n["_c"][0] for n in cs]); dy = np.array([n["_c"][1] for n in cs])
    bias = (float(np.median(dx)), float(np.median(dy)))
    ecart = np.hypot(dx - bias[0], dy - bias[1])
    print(f"calage local fiable (score ≥ {SEUIL}, pic détaché de {ECART}) : {len(cs)}/{len(ok)} ; biais médian dx {bias[0]:+.1f} px, "
          f"dy {bias[1]:+.1f} px ; écart résiduel médian {np.median(ecart):.1f} px, p75 {np.percentile(ecart, 75):.1f}, p90 {np.percentile(ecart, 90):.1f}", flush=True)
    iou = []
    for n in cs:
        w, h = n["_r"][3][2:]
        ix, iy = max(0, w - abs(n["_c"][0] - bias[0])), max(0, h - abs(n["_c"][1] - bias[1]))
        iou.append(ix * iy / (2 * w * h - ix * iy))
    iou = np.array(iou)
    print(f"recouvrement règle / calage local (IoU) : médiane {np.median(iou):.2f} ; ≥ 0,5 : {100 * np.mean(iou >= 0.5):.0f} % ; "
          f"≥ 0,7 : {100 * np.mean(iou >= 0.7):.0f} %", flush=True)

    # 3. noms inclinés : un masque tourné corrèle nettement mieux
    incl = 0
    for n in ok:
        c = n["_c"]
        if not c:
            continue
        M = n["_r"][0]
        best = (c[3], 0)
        for ang in ANGLES:
            h, w = M.shape
            dia = int(np.ceil(np.hypot(h, w))) + 2
            P = np.zeros((dia, dia), np.uint8)
            P[(dia - h) // 2:(dia - h) // 2 + h, (dia - w) // 2:(dia - w) // 2 + w] = M
            Rm = cv2.warpAffine(P, cv2.getRotationMatrix2D((dia / 2, dia / 2), ang, 1.0), (dia, dia))
            cr = correl(noir, Rm, n["_r"][1] - (dia - w) // 2, n["_r"][2] - (dia - h) // 2, a.rayon)
            if cr and cr[3] > best[0]:
                best = (cr[3], ang)
        n["inclinaison_deg"] = best[1] if best[0] > c[3] + 0.08 and best[0] >= SEUIL else 0
        incl += n["inclinaison_deg"] != 0
    print(f"noms probablement inclinés ou courbes (un texte tourné de 8 à 24° corrèle mieux de > 0,08) : {incl}", flush=True)

    # 4. sortie BnF (règle corrigée du biais global ; calage local si fiable) puis LoC par plaque mince
    d = np.load(APPUI)
    tps = RBFInterpolator(d["didomena"], d["loc"], kernel="thin_plate_spline", smoothing=1.0, neighbors=200)
    garde = [n for n in noms if n["_r"] is not None]
    coins = []
    for n in garde:
        x, y, w, h = n["_r"][3]
        boites = [(x + bias[0], y + bias[1])]
        if n.get("_fiable"):
            boites.append((x + n["_c"][0], y + n["_c"][1]))
        n["_b"] = [[round(u, 1), round(v, 1), round(w, 1), round(h, 1)] for u, v in boites]
        for u, v, _, _ in n["_b"]:
            coins.append([[u, v], [u + w, v], [u + w, v + h], [u, v + h]])
    C = iter(tps(np.array(coins, float).reshape(-1, 2)).reshape(-1, 4, 2))

    def loc_de(poly):
        x0, y0 = poly.min(axis=0); x1, y1 = poly.max(axis=0)
        return ([[round(float(u), 1), round(float(v), 1)] for u, v in poly],
                [round(float(x0), 1), round(float(y0), 1), round(float(x1 - x0), 1), round(float(y1 - y0), 1)])

    recs = []
    for n in garde:
        p_r, b_r = loc_de(next(C))
        rec = dict(id=n["id"], texte=n["texte"], type=n["kind"], visible=n["visible"], hors_raster=n["hors_raster"],
                   nb_lignes=len(n["_lignes"]), bbox_bnf=n["_b"][0], poly_loc=p_r, bbox_loc=b_r,
                   cale=bool(n.get("_fiable")), bbox_bnf_cale=None, poly_loc_cale=None, bbox_loc_cale=None,
                   calage=None, inclinaison_deg=n.get("inclinaison_deg"))
        c = n.get("_c")
        if c:
            rec["calage"] = dict(dx=round(c[0] - bias[0], 1), dy=round(c[1] - bias[1], 1), score_regle=round(c[2], 3),
                                 score_cale=round(c[3], 3), second_pic=round(c[4], 3))
        if n.get("_fiable"):
            p_c, b_c = loc_de(next(C))
            rec.update(bbox_bnf_cale=n["_b"][1], poly_loc_cale=p_c, bbox_loc_cale=b_c)
        recs.append(rec)
    sortie = dict(source="Didomena doi:10.25721/65a8-5q97 (CC BY 3.0 FR) ; rendu des étiquettes refait d'après Cassini52_local_20190620.qgz",
                  script="scripts/rectangles_noms.py", raster_bnf=str(SRC / "original_georeferenced.tif"), raster_loc=str(LOC),
                  biais_corrige_px_bnf=dict(dx=bias[0], dy=bias[1]), scores_echelle=scores_echelle, echelle_retenue=1.0,
                  note="bbox_bnf = emprise de l'encre du texte redessiné selon la règle Didomena [x, y, w, h] en px (colonne, ligne), horizontale, "
                       "corrigée du biais global ; poly_loc / bbox_loc = ses 4 coins transportés sur le JP2 LoC (plaque mince) et leur emprise ; "
                       "*_cale = même rectangle déplacé au meilleur calage local par corrélation avec l'encre du raster BnF, donné seulement si "
                       f"le calage est fiable (score ≥ {SEUIL}, pic détaché du second de ≥ {ECART}) ; calage = décalage résiduel et scores ; "
                       "inclinaison_deg ≠ 0 : nom probablement incliné ou courbe (rectangle horizontal approximatif) ; visible = faux : "
                       "étiquette masquée dans le projet QGIS (non dessinée)",
                  noms=recs)
    OUT.write_text(json.dumps(sortie, ensure_ascii=False), encoding="utf-8")
    print(f"→ {OUT} ({len(recs)} noms ; calés {sum(r['cale'] for r in recs)})", flush=True)
    if a.sans_controle:
        return

    # 5. images de contrôle : 4 tuiles BnF + les mêmes zones sur la LoC (rouge = règle, vert = calage local, orange = incliné, gris = étiquette masquée)
    IMG.mkdir(parents=True, exist_ok=True)
    centres = [(5200, 3600), (9000, 5200), (3000, 6000), (11500, 2600)]
    loc = rasterio.open(LOC)
    T = 1200
    for j, (cx, cy) in enumerate(centres):
        c0, r0 = cx - T // 2, cy - T // 2
        im = Image.fromarray(np.moveaxis(src.read([1, 2, 3], window=rasterio.windows.Window(c0, r0, T, T)), 0, -1)).convert("RGB")
        dr = ImageDraw.Draw(im)
        lc = tps(np.array([[cx, cy]], float))[0]
        lc0, lr0 = int(lc[0]) - T // 2, int(lc[1]) - T // 2
        iml = Image.fromarray(np.moveaxis(loc.read([1, 2, 3], window=rasterio.windows.Window(lc0, lr0, T, T), boundless=True, fill_value=255), 0, -1)).convert("RGB")
        dl = ImageDraw.Draw(iml)
        for rec in recs:
            x, y, w, h = rec["bbox_bnf"]
            if not (c0 - w < x < c0 + T and r0 - h < y < r0 + T):
                continue
            col = (150, 150, 150) if not rec["visible"] else (255, 140, 0) if rec["inclinaison_deg"] else (220, 0, 0)
            dr.rectangle([x - c0, y - r0, x - c0 + w, y - r0 + h], outline=col, width=2)
            dl.polygon([(u - lc0, v - lr0) for u, v in rec["poly_loc"]], outline=col, width=2)
            if rec["cale"]:
                x, y, w, h = rec["bbox_bnf_cale"]
                dr.rectangle([x - c0, y - r0, x - c0 + w, y - r0 + h], outline=(0, 170, 0), width=2)
                dl.polygon([(u - lc0, v - lr0) for u, v in rec["poly_loc_cale"]], outline=(0, 170, 0), width=2)
        im.save(IMG / f"controle_{j}_bnf.jpg", quality=88)
        iml.save(IMG / f"controle_{j}_loc.jpg", quality=88)
    print(f"→ {IMG}/controle_*_{{bnf,loc}}.jpg", flush=True)


if __name__ == "__main__":
    main()
