"""Jeu d'entraînement « sans F165 » : mêmes extraits que le stage, étiquettes de VT-12, F165 tenue à l'écart pour le test.

Pourquoi : la validation du stage est contaminée (99 % des signes de ses 595 extraits de validation figurent aussi dans des
extraits d'entraînement qui se chevauchent). On retire donc une **feuille entière** de l'entraînement et on teste dessus.

Construction (images du stage, `data/sources/cocass_release/Cocass_aug/images/`) :
- les étiquettes viennent de `data/verites_terrain/vt12/` (boîtes à taille fixe par classe), pas des JSON du stage ;
- extraits réels : la boîte de la feuille est ramenée dans l'extrait par l'inverse de l'affine extrait → feuille trouvée
  par `scripts/locate_cocass_crops.py` (`emprises`) ; on garde une boîte si au moins 50 % de sa surface est dans l'extrait
  (rognée au bord) ;
- synthétiques : `vt12/synthetiques.json` ; images augmentées (`*_augmented.jpg`, retouche de couleur seulement) : mêmes
  étiquettes que leur image d'origine ;
- **train** = images d'entraînement du stage (`Cocass_aug/ffull_detailed_train.json`) sauf F165 ;
  **val** = extraits de validation du stage (`fraw_detailed_val.json`) sauf F165 — sert seulement à l'arrêt précoce ;
  **test** = tous les extraits réels de F165 (entraînement + validation du stage, sans augmentation).

Sortie : `data/verites_terrain/vt12/jeu_sans_f165/{train,val,test}.json` (COCO, `file_name` relatif au dossier d'images).
Usage : uv run python scripts/build_jeu_sans_f165.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
REL = RACINE / "data/sources/cocass_release"
VT12 = RACINE / "data/verites_terrain/vt12"
STAGE = RACINE / "data/intermediaires/stage_cocass_loc"
OUT = VT12 / "jeu_sans_f165"
TENU = "f165"
SEUIL = 0.5


def charge(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feuilles = {f: charge(VT12 / f"{f}.json") for f in ["f006", "f008", "f052", "f165"]}
    cats = feuilles["f006"]["categories"]
    boites = {f: (np.array([a["bbox"] for a in d["annotations"]]), [a["category_id"] for a in d["annotations"]])
              for f, d in feuilles.items()}
    affine = {}
    for f in feuilles:
        for e in charge(STAGE / f"{f}_loc.json")["emprises"]:
            A = np.vstack([np.array(e["affine"]), [0, 0, 1]])
            affine[e["extrait"]] = np.linalg.inv(A)  # feuille -> extrait
    synth = charge(VT12 / "synthetiques.json")
    s_ann = defaultdict(list)
    s_id = {i["id"]: Path(i["file_name"]).name for i in synth["images"]}
    for a in synth["annotations"]:
        s_ann[s_id[a["image_id"]]].append((a["category_id"], a["bbox"]))

    stats = Counter()

    def etiquettes(nom, W, H):
        src = nom.replace("_augmented", "")
        if src.startswith("synthetic"):
            return [(c, b) for c, b in s_ann.get(src, [])]
        if src not in affine:
            stats["extrait_non_localise"] += 1
            return None
        f = src.split("_")[0]
        B, C = boites[f]
        Ai = affine[src]
        x, y, w, h = B.T
        coins = np.stack([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])  # 4 x 2 x n
        px = Ai[0, 0] * coins[:, 0] + Ai[0, 1] * coins[:, 1] + Ai[0, 2]
        py = Ai[1, 0] * coins[:, 0] + Ai[1, 1] * coins[:, 1] + Ai[1, 2]
        x0, x1, y0, y1 = px.min(0), px.max(0), py.min(0), py.max(0)
        aire = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = np.clip(x0, 0, W), np.clip(y0, 0, H), np.clip(x1, 0, W), np.clip(y1, 0, H)
        vis = np.clip(cx1 - cx0, 0, None) * np.clip(cy1 - cy0, 0, None)
        keep = np.where(vis >= SEUIL * aire)[0]
        return [(C[k], [round(float(cx0[k]), 2), round(float(cy0[k]), 2), round(float(cx1[k] - cx0[k]), 2),
                        round(float(cy1[k] - cy0[k]), 2)]) for k in keep]

    def ecrit(nom_split, images):
        coco = {"info": {"description": f"Jeu sans F165, {nom_split} ; étiquettes VT-12", "script": "scripts/build_jeu_sans_f165.py",
                         "images": "data/sources/cocass_release/Cocass_aug/images"}, "images": [], "annotations": [], "categories": cats}
        for im in images:
            et = etiquettes(im["file_name"], im["width"], im["height"])
            if et is None:
                continue
            iid = len(coco["images"])
            coco["images"].append({"id": iid, "file_name": im["file_name"], "width": im["width"], "height": im["height"]})
            for c, b in et:
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": iid, "category_id": c, "bbox": b,
                                            "area": round(b[2] * b[3], 2), "iscrowd": 0})
        (OUT / f"{nom_split}.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
        par = Counter(i["file_name"].split("_")[0] for i in coco["images"])
        print(nom_split, len(coco["images"]), "images", len(coco["annotations"]), "boîtes", dict(par))

    train = charge(REL / "Cocass_aug/ffull_detailed_train.json")["images"]
    val = charge(REL / "Cocass/fraw_detailed_val.json")["images"]
    reels = charge(REL / "Cocass/fraw_detailed.json")["images"]
    ecrit("train", [i for i in train if not i["file_name"].startswith(TENU)])
    ecrit("val", [i for i in val if not i["file_name"].startswith(TENU)])
    ecrit("test", [i for i in reels if i["file_name"].startswith(TENU)])
    print(dict(stats))


if __name__ == "__main__":
    main()
