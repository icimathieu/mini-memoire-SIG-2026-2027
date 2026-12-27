"""De la tuile à la feuille : relocaliser les extraits Cocass dans les JP2 de la LoC.

But
---
Les annotations du stage 2024 (CRH-EHESS, release « Cocass ») n'existent que sur des extraits
de 1 280 × 1 280 px, tirés au hasard dans un GeoTIFF géoréférencé dérivé du JP2 de la Library of
Congress, sans la position de l'extrait dans la feuille. Ce script retrouve, pour chaque extrait,
la transformation affine extrait → JP2 (appariement SIFT + RANSAC), reporte les boîtes en pixels
du JP2, puis dédoublonne les signes vus dans plusieurs extraits. On obtient une annotation
« feuille entière » (sur la partie couverte par les extraits).

Méthode
-------
1. Vérification du JP2 : quelques extraits sont appariés au JP2 candidat et à ses voisins
   (± N numéros) ; on garde celui qui a le plus d'inliers.
2. Recalage grossier : points SIFT du JP2 sous-échantillonné (facteur 4) indexés une fois
   (FLANN) ; chaque extrait réduit à 320 px est apparié (test de Lowe 0,8) puis RANSAC
   (similitude, `estimateAffinePartial2D`). En cas d'échec (extrait peu texturé) : nouvel essai
   avec l'extrait à 640 px, puis contre un index du JP2 au facteur 2.
3. Raffinement : fenêtre du JP2 pleine résolution autour de l'emprise grossière ; l'extrait est
   ramené à la résolution du JP2 ; SIFT + RANSAC en **affine complète** (`estimateAffine2D`,
   seuil 2 px). Contrôles : inliers ≥ 20, échelle et anisotropie plausibles, écart au recalage
   grossier faible. Résidu = RMS des inliers en px du JP2.
4. Report : les 4 coins de chaque boîte sont transformés, on garde la boîte englobante.
   Une boîte qui touche le bord de l'extrait est marquée « tronquée ».
5. Dédoublonnage : boîtes non tronquées reliées si IoU ≥ 0,5 ou si leurs centres sont proches
   (< 0,35 × la plus petite dimension) ; composantes connexes, re-découpées avec un seuil plus
   strict si elles contiennent deux boîtes d'un même extrait. Boîte finale = médiane des
   coordonnées ; classe = vote majoritaire ; `conflit_classe` si plusieurs classes.
   Les boîtes tronquées sont rattachées au groupe **de même classe** qu'elles recouvrent le
   plus (intersection / aire de la boîte tronquée ≥ 0,5) ; sinon elles forment, par classe, des
   groupes « tronqués » (boîte = union, `tronquee: true`). `conflit_classe` ne reflète donc
   que des désaccords entre vues entières.

Entrées (lecture seule)
-----------------------
- `data/sources/cocass_release/Cocass/{fNNN}_detailed.json` et `data/sources/cocass_release/Cocass/images/`
- `data/sources/cassini_loc/csNNNNNN.jp2`

Sorties
-------
- `data/intermediaires/stage_cocass_loc/{fNNN}_loc.json` : COCO à une seule image (le JP2), annotations
  dédoublonnées en px du JP2 (+ `n_vues`, `n_vues_tronquees`, `n_extraits_couvrants`,
  `conflit_classe`, `votes`, `vues`), et `emprises` (polygone de chaque extrait retrouvé en px
  du JP2, inliers, résidu, transformation affine extrait → JP2), `echecs`, `verification_jp2`,
  `stats`.
- `outputs/cocass_sheets/{fNNN}_apercu_emprise.jpg` : la feuille avec la zone couverte.
- `outputs/cocass_sheets/{fNNN}_zone_K.jpg` : zones du JP2 avec les boîtes reportées.
- `outputs/cocass_sheets/{fNNN}_extrait_vs_jp2.jpg` : un extrait et ses boîtes d'origine à côté
  de la même zone du JP2 avec les boîtes reportées.

Usage
-----
    uv run python scripts/locate_cocass_crops.py f006
    uv run python scripts/locate_cocass_crops.py f052 --jp2 cs000052
    uv run python scripts/locate_cocass_crops.py f006 --reutiliser   # garde les recalages déjà
                                                                     # calculés, refait le reste
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

RACINE = Path(__file__).resolve().parents[1]
COCASS = RACINE / "data" / "cocass_release" / "Cocass"
LOC = RACINE / "data" / "cassini_loc"
SORTIE_DATA = RACINE / "data" / "intermediaires" / "stage_cocass_loc"
SORTIE_IMG = RACINE / "outputs" / "cocass_sheets"

F_GROSSIER = 4  # facteur de sous-échantillonnage du JP2 pour l'index SIFT
TAILLE_GROSSIER = 320  # taille de l'extrait réduit pour le recalage grossier
MIN_INLIERS_GROSSIER = 12
MIN_INLIERS = 20
SEUIL_RANSAC_FIN = 2.0  # px du JP2
BORD_TRONQUE = 2.0  # px de l'extrait

COULEURS = [  # BGR, une par classe (17)
    (60, 180, 75), (200, 130, 0), (25, 25, 230), (180, 30, 145), (48, 130, 245),
    (240, 240, 70), (230, 50, 240), (60, 245, 210), (190, 190, 250), (128, 128, 0),
    (255, 190, 230), (40, 110, 170), (200, 250, 255), (0, 0, 128), (195, 255, 170),
    (0, 128, 128), (128, 0, 0),
]


# --------------------------------------------------------------------------------------------
# Lecture du JP2


def lire_jp2_gris(chemin: Path, facteur: int = 1, bande_lignes: int = 1024) -> np.ndarray:
    """Lit le JP2 en niveaux de gris (par bandes à pleine résolution pour limiter la mémoire)."""
    with rasterio.open(chemin) as src:
        W, H = src.width, src.height
        if facteur > 1:
            a = src.read(out_shape=(3, H // facteur, W // facteur), resampling=Resampling.average)
            return cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2GRAY)
        g = np.empty((H, W), np.uint8)
        for y0 in range(0, H, bande_lignes):
            h = min(bande_lignes, H - y0)
            a = src.read(window=rasterio.windows.Window(0, y0, W, h))
            g[y0:y0 + h] = cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2GRAY)
        return g


def lire_jp2_couleur(chemin: Path, fenetre=None, facteur: int = 1) -> np.ndarray:
    """Lit une fenêtre (x, y, l, h) du JP2 en BGR, éventuellement sous-échantillonnée."""
    with rasterio.open(chemin) as src:
        if fenetre is None:
            fenetre = (0, 0, src.width, src.height)
        x, y, w, h = fenetre
        a = src.read(window=rasterio.windows.Window(x, y, w, h),
                     out_shape=(3, max(1, h // facteur), max(1, w // facteur)),
                     resampling=Resampling.average)
    return cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2BGR)


def taille_jp2(chemin: Path) -> tuple[int, int]:
    with rasterio.open(chemin) as src:
        return src.width, src.height


# --------------------------------------------------------------------------------------------
# Recalage


class IndexGrossier:
    """Points SIFT du JP2 sous-échantillonné, indexés pour FLANN."""

    def __init__(self, chemin_jp2: Path, facteur: int = F_GROSSIER):
        self.facteur = facteur
        self.sift = cv2.SIFT_create()
        g = lire_jp2_gris(chemin_jp2, facteur)
        kp, des = self.sift.detectAndCompute(g, None)
        self.pts = np.float32([k.pt for k in kp]) * facteur  # en px pleine résolution
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        self.flann.add([des])
        self.flann.train()
        self.n_points = len(kp)

    def recaler(self, gris_extrait: np.ndarray, taille: int = TAILLE_GROSSIER):
        """Similitude extrait (px de l'extrait) → JP2 (px pleine résolution), ou None."""
        n = gris_extrait.shape[1]
        petit = cv2.resize(gris_extrait, (taille, taille), interpolation=cv2.INTER_AREA)
        kp, des = self.sift.detectAndCompute(petit, None)
        if des is None or len(kp) < MIN_INLIERS_GROSSIER:
            return None, 0
        m = self.flann.knnMatch(des, k=2)
        bons = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
        if len(bons) < MIN_INLIERS_GROSSIER:
            return None, len(bons)
        src = np.float32([kp[b.queryIdx].pt for b in bons]) * (n / taille)
        dst = self.pts[[b.trainIdx for b in bons]]
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0 * self.facteur,
                                             maxIters=5000, confidence=0.999)
        if A is None:
            return None, 0
        ni = int(inl.sum())
        if ni < MIN_INLIERS_GROSSIER:
            return None, ni
        return A, ni


def params_affine(A: np.ndarray) -> dict:
    """Échelles, rotation, anisotropie et cisaillement d'une affine 2 × 3."""
    M = A[:, :2]
    sx = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    det = float(np.linalg.det(M))
    sy = det / sx
    shear = float((M[0, 0] * M[0, 1] + M[1, 0] * M[1, 1]) / det)
    return dict(echelle=float(np.sqrt(abs(det))), sx=sx, sy=sy, rotation_deg=rot,
                anisotropie=float(sx / sy - 1), cisaillement=shear)


def appliquer(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ A[:, :2].T + A[:, 2]


def recaler_fin(gris_extrait: np.ndarray, A0: np.ndarray, jp2: np.ndarray, sift):
    """Raffine A0 à pleine résolution (affine complète). Renvoie (A, inliers, rmse) ou None."""
    n = gris_extrait.shape[1]
    H, W = jp2.shape
    coins = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    q = appliquer(A0, coins)
    marge = 0.15 * np.ptp(q[:, 0])
    x0 = int(max(0, np.floor(q[:, 0].min() - marge)))
    y0 = int(max(0, np.floor(q[:, 1].min() - marge)))
    x1 = int(min(W, np.ceil(q[:, 0].max() + marge)))
    y1 = int(min(H, np.ceil(q[:, 1].max() + marge)))
    if x1 - x0 < 50 or y1 - y0 < 50:
        return None
    fen = jp2[y0:y1, x0:x1]
    s0 = params_affine(A0)["echelle"]
    # extrait ramené à la résolution du JP2 (légèrement plus fin : ×1,25)
    m = int(round(n * s0 * 1.25))
    r = n / m
    ext = cv2.resize(gris_extrait, (m, m), interpolation=cv2.INTER_AREA)
    kp1, d1 = sift.detectAndCompute(ext, None)
    kp2, d2 = sift.detectAndCompute(fen, None)
    if d1 is None or d2 is None or len(kp1) < MIN_INLIERS or len(kp2) < MIN_INLIERS:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    mm = bf.knnMatch(d1, d2, k=2)
    bons = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(bons) < MIN_INLIERS:
        return None
    src = np.float32([kp1[b.queryIdx].pt for b in bons]) * r
    dst = np.float32([kp2[b.trainIdx].pt for b in bons]) + np.float32([x0, y0])
    # on écarte les paires incohérentes avec le recalage grossier (> 25 px)
    ok = np.linalg.norm(appliquer(A0, src) - dst, axis=1) < 25
    src, dst = src[ok], dst[ok]
    if len(src) < MIN_INLIERS:
        return None
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                  ransacReprojThreshold=SEUIL_RANSAC_FIN,
                                  maxIters=5000, confidence=0.999, refineIters=20)
    if A is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < MIN_INLIERS:
        return None
    res = np.linalg.norm(appliquer(A, src[inl]) - dst[inl], axis=1)
    return A, int(inl.sum()), float(np.sqrt(np.mean(res ** 2)))


def controler(A: np.ndarray, A0: np.ndarray, n: int) -> str | None:
    """Renvoie une raison d'échec, ou None si la transformation est plausible."""
    p = params_affine(A)
    if not (0.02 < p["echelle"] < 5):
        return f"échelle implausible ({p['echelle']:.3f})"
    if abs(p["anisotropie"]) > 0.05 or abs(p["cisaillement"]) > 0.05:
        return f"affine trop déformée (aniso {p['anisotropie']:.3f}, cis {p['cisaillement']:.3f})"
    coins = np.float32([[0, 0], [n, 0], [n, n], [0, n], [n / 2, n / 2]])
    ecart = np.linalg.norm(appliquer(A, coins) - appliquer(A0, coins), axis=1).max()
    if ecart > 15:
        return f"écart au recalage grossier {ecart:.1f} px"
    return None


# --------------------------------------------------------------------------------------------
# Vérification du JP2


def verifier_jp2(feuille: str, candidat: str, images: list[dict], voisins: int, n_test: int):
    num = int(candidat[2:])
    noms = [f"cs{k:06d}" for k in range(num - voisins, num + voisins + 1)
            if (LOC / f"cs{k:06d}.jp2").exists()]
    rng = np.random.default_rng(0)
    test = [images[i] for i in rng.choice(len(images), min(n_test, len(images)), replace=False)]
    grises = [cv2.imread(str(COCASS / "images" / im["file_name"]), cv2.IMREAD_GRAYSCALE)
              for im in test]
    res = {}
    for nom in noms:
        idx = IndexGrossier(LOC / f"{nom}.jp2")
        inl = []
        for g in grises:
            A, ni = idx.recaler(g)
            inl.append(ni if A is not None else 0)
        res[nom] = dict(inliers_medians=float(np.median(inl)),
                        extraits_recales=int(sum(i >= MIN_INLIERS_GROSSIER for i in inl)),
                        n_testes=len(grises))
        print(f"  {nom} : inliers médians {res[nom]['inliers_medians']:.0f}, "
              f"{res[nom]['extraits_recales']}/{len(grises)} extraits recalés", flush=True)
        del idx
    meilleur = max(res, key=lambda k: (res[k]["extraits_recales"], res[k]["inliers_medians"]))
    return meilleur, res


# --------------------------------------------------------------------------------------------
# Report des boîtes et dédoublonnage


def reporter_boites(anns: list[dict], A: np.ndarray, n: int):
    out = []
    for a in anns:
        x, y, w, h = a["bbox"]
        tronquee = (x <= BORD_TRONQUE or y <= BORD_TRONQUE
                    or x + w >= n - BORD_TRONQUE or y + h >= n - BORD_TRONQUE)
        c = appliquer(A, np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        out.append(dict(x1=float(c[:, 0].min()), y1=float(c[:, 1].min()),
                        x2=float(c[:, 0].max()), y2=float(c[:, 1].max()),
                        cat=a["category_id"], src_ann=a["id"], src_img=a["image_id"],
                        tronquee=bool(tronquee)))
    return out


def iou_matrice(B: np.ndarray, C: np.ndarray | None = None):
    """IoU et intersection/aire(B) entre deux ensembles de boîtes x1, y1, x2, y2."""
    if C is None:
        C = B
    ix = np.clip(np.minimum(B[:, None, 2], C[None, :, 2]) - np.maximum(B[:, None, 0], C[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(B[:, None, 3], C[None, :, 3]) - np.maximum(B[:, None, 1], C[None, :, 1]), 0, None)
    inter = ix * iy
    aB = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    aC = (C[:, 2] - C[:, 0]) * (C[:, 3] - C[:, 1])
    union = aB[:, None] + aC[None, :] - inter
    return inter / np.maximum(union, 1e-9), inter / np.maximum(aB[:, None], 1e-9)


def composantes(n: int, aretes: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def trouver(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in aretes:
        ri, rj = trouver(i), trouver(j)
        if ri != rj:
            parent[ri] = rj
    groupes = defaultdict(list)
    for i in range(n):
        groupes[trouver(i)].append(i)
    return list(groupes.values())


def aretes_voisins(B: np.ndarray, seuil_iou: float, frac_centre: float, idx=None):
    """Arêtes entre boîtes proches (IoU ≥ seuil ou centres proches), par grille spatiale."""
    if idx is None:
        idx = np.arange(len(B))
    Bs = B[idx]
    ctr = (Bs[:, :2] + Bs[:, 2:4]) / 2
    dim = np.minimum(Bs[:, 2] - Bs[:, 0], Bs[:, 3] - Bs[:, 1])
    cell = 256.0
    grille = defaultdict(list)
    for k, (cx, cy) in enumerate(ctr):
        grille[(int(cx // cell), int(cy // cell))].append(k)
    aretes = []
    for (gx, gy), membres in grille.items():
        voisins = [v for dx in (-1, 0, 1) for dy in (-1, 0, 1) for v in grille.get((gx + dx, gy + dy), [])]
        m = np.array(membres)
        v = np.array(voisins)
        iou, _ = iou_matrice(Bs[m], Bs[v])
        d = np.linalg.norm(ctr[m][:, None] - ctr[v][None], axis=2)
        lim = frac_centre * np.minimum(dim[m][:, None], dim[v][None])
        ok = (iou >= seuil_iou) | (d < lim)
        for a, b in zip(*np.nonzero(ok)):
            i, j = m[a], v[b]
            if i < j:
                aretes.append((int(idx[i]), int(idx[j])))
    return aretes


def dedoublonner(boites: list[dict]):
    B = np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boites], np.float64)
    tron = np.array([b["tronquee"] for b in boites])
    src = np.array([b["src_img"] for b in boites])
    cats = np.array([b["cat"] for b in boites])
    entiers = np.nonzero(~tron)[0]

    # 1) groupes de boîtes entières
    ar = aretes_voisins(B, 0.5, 0.35, entiers)
    pos = {g: k for k, g in enumerate(entiers)}
    comps = composantes(len(entiers), [(pos[i], pos[j]) for i, j in ar])
    groupes, n_redecoupes, n_ambigus = [], 0, 0
    for c in comps:
        membres = entiers[c]
        if len(set(src[membres])) == len(membres):
            groupes.append(list(membres))
            continue
        # deux boîtes d'un même extrait dans un groupe : on resserre les seuils
        n_redecoupes += 1
        for s_iou, f_ctr in ((0.6, 0.25), (0.7, 0.15), (0.8, 0.08)):
            ar2 = aretes_voisins(B, s_iou, f_ctr, membres)
            p2 = {g: k for k, g in enumerate(membres)}
            sous = [list(membres[s]) for s in composantes(len(membres), [(p2[i], p2[j]) for i, j in ar2])]
            if all(len(set(src[s])) == len(s) for s in sous):
                break
        else:
            n_ambigus += 1
        groupes.extend(sous)

    # 2) rattachement des boîtes tronquées
    rattache = defaultdict(list)
    orphelines = []
    if len(groupes):
        G = np.array([np.median(B[g], axis=0) for g in groupes])
        catG = np.array([Counter(cats[g]).most_common(1)[0][0] for g in groupes])
        ctrG = (G[:, :2] + G[:, 2:]) / 2
        for t in np.nonzero(tron)[0]:
            ctr_t = (B[t, :2] + B[t, 2:]) / 2
            # même classe exigée : une vue tronquée d'un petit signe tombe souvent dans la
            # grande boîte d'un signe voisin (clocher dans une ville)
            proches = np.nonzero((np.linalg.norm(ctrG - ctr_t, axis=1) < 400) & (catG == cats[t]))[0]
            if len(proches):
                _, ioa = iou_matrice(B[t:t + 1], G[proches])
                k = int(np.argmax(ioa[0]))
                if ioa[0, k] >= 0.5:
                    rattache[int(proches[k])].append(int(t))
                    continue
            orphelines.append(int(t))
    else:
        orphelines = list(np.nonzero(tron)[0])
    groupes_t = []
    for c in sorted(set(cats[orphelines])) if orphelines else []:
        orph_c = [o for o in orphelines if cats[o] == c]
        ar_t = aretes_voisins(B, 0.3, 0.35, np.array(orph_c, int))
        po = {g: k for k, g in enumerate(orph_c)}
        groupes_t += [[orph_c[k] for k in comp]
                      for comp in composantes(len(orph_c), [(po[i], po[j]) for i, j in ar_t])]

    # 3) annotations finales
    finales = []
    for k, g in enumerate(groupes):
        tout = g + rattache.get(k, [])
        boite = np.median(B[g], axis=0)
        finales.append((boite, tout, len(g), len(rattache.get(k, [])), False))
    for g in groupes_t:
        boite = np.array([B[g, 0].min(), B[g, 1].min(), B[g, 2].max(), B[g, 3].max()])
        finales.append((boite, g, 0, len(g), True))
    stats = dict(groupes_redecoupes=n_redecoupes, groupes_ambigus=n_ambigus,
                 tronquees=int(tron.sum()), tronquees_rattachees=int(sum(len(v) for v in rattache.values())),
                 groupes_tronques_seuls=len(groupes_t))
    return finales, stats


def boite_dans_quad(boite: np.ndarray, quads: list[np.ndarray], centres: np.ndarray) -> int:
    """Nombre d'emprises d'extraits qui contiennent entièrement la boîte."""
    c = np.array([(boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2])
    proches = np.nonzero(np.linalg.norm(centres - c, axis=1) < 2000)[0]
    pts = [(boite[0], boite[1]), (boite[2], boite[1]), (boite[2], boite[3]), (boite[0], boite[3])]
    n = 0
    for k in proches:
        q = quads[k]
        if all(cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0 for x, y in pts):
            n += 1
    return n


# --------------------------------------------------------------------------------------------
# Images de contrôle


def dessiner_boites(img, annots, ox, oy, f=1.0, epaisseur=2):
    for a in annots:
        x, y, w, h = a["bbox"]
        p1 = (int((x - ox) * f), int((y - oy) * f))
        p2 = (int((x + w - ox) * f), int((y + h - oy) * f))
        col = (0, 0, 0) if a["conflit_classe"] else COULEURS[a["category_id"] % len(COULEURS)]
        if a.get("tronquee"):
            col = (128, 128, 128)
        cv2.rectangle(img, p1, p2, col, epaisseur + (2 if a["conflit_classe"] else 0))
        cv2.putText(img, f"{a['category_id']}/{a['n_vues']}", (p1[0], max(10, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def legende(img, categories):
    cv2.rectangle(img, (0, 0), (215, 17 * (len(categories) + 2) + 8), (255, 255, 255), -1)
    y = 18
    for c in categories:
        cv2.rectangle(img, (6, y - 11), (18, y + 1), COULEURS[c["id"] % len(COULEURS)], -1)
        cv2.putText(img, f"{c['id']} {c['name']}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
        y += 17
    cv2.rectangle(img, (6, y - 11), (18, y + 1), (0, 0, 0), -1)
    cv2.putText(img, "conflit de classe", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    y += 17
    cv2.rectangle(img, (6, y - 11), (18, y + 1), (128, 128, 128), -1)
    cv2.putText(img, "tronquee seulement", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def images_controle(feuille, chemin_jp2, coco, emprises, categories, n_zones=4):
    SORTIE_IMG.mkdir(parents=True, exist_ok=True)
    W, H = coco["images"][0]["width"], coco["images"][0]["height"]
    annots = coco["annotations"]

    # aperçu de la feuille avec l'emprise couverte
    f = 8
    ap = lire_jp2_couleur(chemin_jp2, facteur=f)
    voile = ap.copy()
    for e in emprises:
        q = (np.array(e["polygone"]) / f).astype(np.int32)
        cv2.fillPoly(voile, [q], (0, 200, 255))
    ap = cv2.addWeighted(voile, 0.35, ap, 0.65, 0)
    for e in emprises:
        q = (np.array(e["polygone"]) / f).astype(np.int32)
        cv2.polylines(ap, [q], True, (0, 90, 200), 1, cv2.LINE_AA)
    cv2.putText(ap, f"{feuille} : {len(emprises)} extraits relocalises, couverture "
                    f"{coco['stats']['couverture_jp2']:.1%} du JP2",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 160), 2, cv2.LINE_AA)
    cv2.imwrite(str(SORTIE_IMG / f"{feuille}_apercu_emprise.jpg"), ap, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # zones les plus denses (fenêtres 1 600 × 1 100 px) + une zone avec conflits
    zw, zh = 1600, 1100
    ctr = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in annots])
    conf = np.array([a["conflit_classe"] for a in annots])
    choix = []
    hist, xe, ye = np.histogram2d(ctr[:, 0], ctr[:, 1], bins=[max(1, W // zw), max(1, H // zh)])
    ordre = np.dstack(np.unravel_index(np.argsort(-hist.ravel()), hist.shape))[0]
    for i, j in ordre[: n_zones - 1 if conf.any() else n_zones]:
        choix.append((int(xe[i]), int(ye[j]), "dense"))
    if conf.any():
        histc, _, _ = np.histogram2d(ctr[conf, 0], ctr[conf, 1], bins=[xe, ye])
        i, j = np.unravel_index(np.argmax(histc), histc.shape)
        choix.append((int(xe[i]), int(ye[j]), "conflits"))
    for k, (x0, y0, nature) in enumerate(choix):
        x0, y0 = min(max(0, x0), W - zw), min(max(0, y0), H - zh)
        z = lire_jp2_couleur(chemin_jp2, (x0, y0, zw, zh))
        for e in emprises:
            q = np.array(e["polygone"]) - [x0, y0]
            cv2.polylines(z, [q.astype(np.int32)], True, (200, 200, 200), 1, cv2.LINE_AA)
        dedans = [a for a in annots if x0 <= a["bbox"][0] < x0 + zw and y0 <= a["bbox"][1] < y0 + zh]
        dessiner_boites(z, dedans, x0, y0)
        legende(z, categories)
        cv2.putText(z, f"{feuille} zone {k + 1} ({nature}) x={x0} y={y0} : {len(dedans)} boites",
                    (300, zh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 160), 2, cv2.LINE_AA)
        cv2.imwrite(str(SORTIE_IMG / f"{feuille}_zone_{k + 1}.jpg"), z, [cv2.IMWRITE_JPEG_QUALITY, 88])


def image_extrait_vs_jp2(feuille, chemin_jp2, coco, emprises, anns_par_img, images):
    """Extrait d'origine (boîtes du stage) à côté de la même zone du JP2 (boîtes reportées)."""
    e = max(emprises, key=lambda e: len(anns_par_img[e["image_id_source"]]))
    im = images[e["image_id_source"]]
    ext = cv2.imread(str(COCASS / "images" / im["file_name"]))
    for a in anns_par_img[e["image_id_source"]]:
        x, y, w, h = map(int, a["bbox"])
        cv2.rectangle(ext, (x, y), (x + w, y + h), COULEURS[a["category_id"]], 3)
    q = np.array(e["polygone"])
    x0, y0 = int(q[:, 0].min()), int(q[:, 1].min())
    x1, y1 = int(np.ceil(q[:, 0].max())), int(np.ceil(q[:, 1].max()))
    z = lire_jp2_couleur(chemin_jp2, (x0, y0, x1 - x0, y1 - y0))
    f = 1280 / max(z.shape[:2])
    z = cv2.resize(z, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    cv2.polylines(z, [((q - [x0, y0]) * f).astype(np.int32)], True, (255, 255, 255), 2)
    dedans = [a for a in coco["annotations"]
              if x0 <= a["bbox"][0] + a["bbox"][2] / 2 <= x1 and y0 <= a["bbox"][1] + a["bbox"][3] / 2 <= y1]
    dessiner_boites(z, dedans, x0, y0, f, 3)
    canvas = np.full((1330, 1280 * 2 + 20, 3), 255, np.uint8)
    canvas[50:1330, :1280] = cv2.resize(ext, (1280, 1280))
    canvas[50:50 + z.shape[0], 1300:1300 + z.shape[1]] = z
    cv2.putText(canvas, f"{im['file_name']} (boites du stage)", (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"JP2 x={x0} y={y0}, boites dedoublonnees (classe/n_vues), "
                        f"{e['inliers']} inliers, rmse {e['rmse_px']:.2f} px",
                (1300, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(SORTIE_IMG / f"{feuille}_extrait_vs_jp2.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


# --------------------------------------------------------------------------------------------
# Programme principal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("feuille", help="préfixe Cocass : f006, f008, f052, f165…")
    ap.add_argument("--jp2", help="JP2 candidat (défaut : cs000NNN d'après le numéro de feuille)")
    ap.add_argument("--voisins", type=int, default=2, help="numéros voisins testés (± N)")
    ap.add_argument("--n-verif", type=int, default=12, help="extraits utilisés pour la vérification")
    ap.add_argument("--sans-verif", action="store_true", help="ne pas tester les JP2 voisins")
    ap.add_argument("--reutiliser", action="store_true",
                    help="reprendre les recalages d'une sortie existante")
    ap.add_argument("--limite", type=int, default=0, help="n'utiliser que les N premiers extraits (test)")
    args = ap.parse_args()
    t0 = time.time()

    feuille = args.feuille
    coco_src = json.loads((COCASS / f"{feuille}_detailed.json").read_text())
    # chaque fichier de feuille ne liste que ses classes présentes (mêmes id) : on prend la
    # liste complète des 17 classes pour que toutes les sorties aient les mêmes catégories
    categories = json.loads((COCASS / "fraw_detailed_val.json").read_text())["categories"]
    assert {c["id"] for c in coco_src["categories"]} <= {c["id"] for c in categories}
    images = {im["id"]: im for im in coco_src["images"]}
    anns_par_img = defaultdict(list)
    for a in coco_src["annotations"]:
        anns_par_img[a["image_id"]].append(a)
    liste = sorted(images.values(), key=lambda im: im["id"])
    if args.limite:
        liste = liste[: args.limite]
    sortie = SORTIE_DATA / f"{feuille}_loc.json"
    ancien = json.loads(sortie.read_text()) if (args.reutiliser and sortie.exists()) else None

    candidat = args.jp2 or f"cs{int(feuille[1:]):06d}"
    if ancien:
        verif = ancien.get("verification_jp2", {})
        candidat = Path(ancien["images"][0]["file_name"]).stem
    elif args.sans_verif:
        verif = {}
    else:
        print(f"[{feuille}] vérification du JP2 autour de {candidat}", flush=True)
        meilleur, res = verifier_jp2(feuille, candidat, liste, args.voisins, args.n_verif)
        verif = dict(candidat=candidat, retenu=meilleur, resultats=res)
        if meilleur != candidat:
            print(f"  ⚠ {meilleur} colle mieux que {candidat} : on le retient", flush=True)
        candidat = meilleur
    chemin_jp2 = LOC / f"{candidat}.jp2"
    W, H = taille_jp2(chemin_jp2)
    print(f"[{feuille}] JP2 retenu : {candidat} ({W} × {H})", flush=True)

    emprises, echecs = [], []
    deja = {e["image_id_source"]: e for e in ancien["emprises"]} if ancien else {}
    a_faire = [im for im in liste if im["id"] not in deja]
    idx2 = None
    if a_faire:
        idx = IndexGrossier(chemin_jp2)
        print(f"[{feuille}] index grossier : {idx.n_points} points SIFT ({time.time() - t0:.0f} s)", flush=True)
        jp2 = lire_jp2_gris(chemin_jp2)
        print(f"[{feuille}] JP2 pleine résolution lu ({time.time() - t0:.0f} s)", flush=True)
    for k, im in enumerate(liste):
        if im["id"] in deja:
            emprises.append(deja[im["id"]])
            continue
        g = cv2.imread(str(COCASS / "images" / im["file_name"]), cv2.IMREAD_GRAYSCALE)
        n = g.shape[1]
        A0, ni0 = idx.recaler(g)
        if A0 is None:  # extraits peu texturés : seconde tentative plus fine
            A0, ni0 = idx.recaler(g, 640)
        if A0 is None:
            if idx2 is None:
                idx2 = IndexGrossier(chemin_jp2, 2)
                print(f"  index de secours (facteur 2) : {idx2.n_points} points", flush=True)
            A0, ni0 = idx2.recaler(g, 640)
        if A0 is None:
            echecs.append(dict(extrait=im["file_name"], image_id_source=im["id"],
                               raison=f"recalage grossier ({ni0} inliers)"))
            continue
        r = recaler_fin(g, A0, jp2, idx.sift)
        if r is None:
            echecs.append(dict(extrait=im["file_name"], image_id_source=im["id"],
                               raison=f"raffinement (grossier : {ni0} inliers)"))
            continue
        A, ni, rmse = r
        raison = controler(A, A0, n)
        if raison:
            echecs.append(dict(extrait=im["file_name"], image_id_source=im["id"], raison=raison))
            continue
        q = appliquer(A, np.float32([[0, 0], [n, 0], [n, n], [0, n]]))
        p = params_affine(A)
        emprises.append(dict(extrait=im["file_name"], image_id_source=im["id"],
                             polygone=[[round(float(x), 2), round(float(y), 2)] for x, y in q],
                             inliers=ni, inliers_grossier=ni0, rmse_px=round(rmse, 3),
                             affine=[[float(v) for v in row] for row in A],
                             **{c: round(p[c], 6) for c in ("echelle", "rotation_deg", "anisotropie", "cisaillement")}))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(liste)} extraits ({len(echecs)} échecs, {time.time() - t0:.0f} s)", flush=True)
    if a_faire:
        del jp2, idx, idx2

    # report des boîtes
    boites = []
    for e in emprises:
        A = np.array(e["affine"])
        boites += reporter_boites(anns_par_img[e["image_id_source"]], A, images[e["image_id_source"]]["width"])
    finales, st_dedup = dedoublonner(boites)

    quads = [np.array(e["polygone"], np.float32) for e in emprises]
    centres = np.array([q.mean(axis=0) for q in quads]) if quads else np.zeros((0, 2))
    annotations = []
    for i, (bt, membres, n_ent, n_tr, seulement_tronq) in enumerate(finales):
        votes = Counter(boites[m]["cat"] for m in membres)
        votes_ent = Counter(boites[m]["cat"] for m in membres if not boites[m]["tronquee"]) or votes
        cat = votes_ent.most_common(1)[0][0]
        x1, y1, x2, y2 = (float(v) for v in bt)
        annotations.append(dict(
            id=i, image_id=0, category_id=int(cat),
            bbox=[round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            area=round((x2 - x1) * (y2 - y1), 2), iscrowd=0, segmentation=[],
            n_vues=n_ent + n_tr, n_vues_entieres=n_ent, n_vues_tronquees=n_tr,
            n_extraits_couvrants=boite_dans_quad(bt, quads, centres),
            conflit_classe=len(votes) > 1,
            votes={str(k): v for k, v in sorted(votes.items())},
            tronquee=seulement_tronq,
            vues=[[boites[m]["src_img"], boites[m]["src_ann"]] for m in membres]))

    # couverture
    masque = np.zeros((H // 8 + 1, W // 8 + 1), np.uint8)
    for q in quads:
        cv2.fillPoly(masque, [(q / 8).astype(np.int32)], 1)
    couverture = float(masque.mean())

    ech = np.array([e["echelle"] for e in emprises])
    stats = dict(
        extraits_total=len(liste), extraits_localises=len(emprises), echecs=len(echecs),
        inliers_medians=float(np.median([e["inliers"] for e in emprises])) if emprises else 0,
        inliers_min=int(min(e["inliers"] for e in emprises)) if emprises else 0,
        rmse_median_px=float(np.median([e["rmse_px"] for e in emprises])) if emprises else 0,
        rmse_p95_px=float(np.percentile([e["rmse_px"] for e in emprises], 95)) if emprises else 0,
        echelles=dict(Counter(round(float(s), 2) for s in ech)),
        rotation_mediane_deg=float(np.median([e["rotation_deg"] for e in emprises])) if emprises else 0,
        boites_source=sum(len(anns_par_img[im["id"]]) for im in liste),
        boites_reportees=len(boites), boites_dedoublonnees=len(annotations),
        conflits_classe=int(sum(a["conflit_classe"] for a in annotations)),
        n_vues_median=float(np.median([a["n_vues"] for a in annotations])) if annotations else 0,
        couverture_jp2=couverture, **st_dedup)
    # cohérence entre vues (écart des centres à la boîte médiane, groupes ≥ 2 vues entières)
    ecarts = []
    for (bt, membres, n_ent, _, tq) in finales:
        if n_ent >= 2 and not tq:
            c0 = (bt[:2] + bt[2:]) / 2
            for m in membres:
                if not boites[m]["tronquee"]:
                    b = boites[m]
                    ecarts.append(np.hypot((b["x1"] + b["x2"]) / 2 - c0[0], (b["y1"] + b["y2"]) / 2 - c0[1]))
    # complétude : signes entièrement visibles dans k extraits mais annotés dans moins de k
    manque = [a["n_extraits_couvrants"] - a["n_vues_entieres"] for a in annotations if not a["tronquee"]]
    stats["groupes_vues_manquantes"] = int(sum(m > 0 for m in manque))
    stats["vues_manquantes"] = int(sum(m for m in manque if m > 0))
    stats["vues_attendues"] = int(sum(a["n_extraits_couvrants"] for a in annotations if not a["tronquee"]))
    if ecarts:
        stats["ecart_centres_vues_median_px"] = float(np.median(ecarts))
        stats["ecart_centres_vues_p95_px"] = float(np.percentile(ecarts, 95))

    coco = dict(
        info=dict(description=f"Annotations Cocass {feuille} reportées sur le JP2 LoC {candidat} "
                              "(dédoublonnées)",
                  source="CRH-EHESS, release Cocass (stage 2024) ; JP2 Library of Congress",
                  script="scripts/locate_cocass_crops.py", date=str(date.today())),
        images=[dict(id=0, file_name=str(chemin_jp2.relative_to(RACINE)), width=W, height=H)],
        categories=categories, annotations=annotations,
        emprises=emprises, echecs=echecs, verification_jp2=verif, stats=stats)
    SORTIE_DATA.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(coco, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)

    if emprises:
        images_controle(feuille, chemin_jp2, coco, emprises, categories)
        image_extrait_vs_jp2(feuille, chemin_jp2, coco, emprises, anns_par_img, images)
    print(f"[{feuille}] terminé en {time.time() - t0:.0f} s → {sortie.relative_to(RACINE)}", flush=True)


if __name__ == "__main__":
    main()
