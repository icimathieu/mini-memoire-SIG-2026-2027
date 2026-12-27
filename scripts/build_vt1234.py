"""VT-1234 : vérité terrain des étapes 1 à 4 de la F52, sur le JP2 LoC (silver).

Assemble :
- les signes de `data/verites_terrain/vt12/f052.json` (lieux Didomena recalés, boîte de taille fixe par classe) ;
- les rectangles des noms de `data/intermediaires/f52_noms_rectangles.json` (rendu des étiquettes Didomena refait,
  reporté sur la LoC ; on prend le rectangle calé sur l'encre quand le calage est sûr, sinon celui de la règle) ;
- le texte et le lien nom → signe de `data/intermediaires/f52_didomena_loc/f52_gt.json`.

Format : COCO, une image (le JP2). Catégories 0-16 = les 17 classes du stage, 17 = « toponyme ».
Une annotation de toponyme porte `texte`, `lignes`, `type` (ordinaire / chef-lieu), `visible`, `cale`, `signe` (id de
l'annotation du signe relié, ou null). Les noms hors raster (1 erreur de saisie) sont écartés.

Sortie : `data/verites_terrain/vt1234/f52.json`. Usage : uv run python scripts/build_vt1234.py
"""
import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
VT12 = RACINE / "data/verites_terrain/vt12/f052.json"
NOMS = RACINE / "data/intermediaires/f52_noms_rectangles.json"
GT = RACINE / "data/intermediaires/f52_didomena_loc/f52_gt.json"
OUT = RACINE / "data/verites_terrain/vt1234/f52.json"


def main():
    s = json.loads(VT12.read_text(encoding="utf-8"))
    n = json.loads(NOMS.read_text(encoding="utf-8"))["noms"]
    g = json.loads(GT.read_text(encoding="utf-8"))
    W, H = s["images"][0]["width"], s["images"][0]["height"]
    lab = {l["id"]: l for l in g["labels"]}
    anns = [dict(a) for a in s["annotations"]]
    signe_de = {a["place"]: a["id"] for a in anns}
    cats = s["categories"] + [{"id": 17, "name": "toponyme", "supercategory": "texte", "metadata": {}}]
    stats = {"noms": 0, "cales": 0, "relies": 0, "ecartes_hors_raster": 0}
    for r in n:
        if r["hors_raster"]:
            stats["ecartes_hors_raster"] += 1
            continue
        b = r["bbox_loc_cale"] if r.get("cale") else r["bbox_loc"]
        x0, y0 = max(0, b[0]), max(0, b[1])
        x1, y1 = min(W, b[0] + b[2]), min(H, b[1] + b[3])
        b = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]
        l = lab[r["id"]]
        sid = signe_de.get(l.get("place"))
        anns.append({"id": len(anns), "image_id": 0, "category_id": 17, "bbox": b, "area": round(b[2] * b[3], 2),
                     "iscrowd": 0, "toponyme": r["id"], "texte": r["texte"], "lignes": r["nb_lignes"], "type": r["type"],
                     "visible": r["visible"], "cale": bool(r.get("cale")), "incertain": l.get("incertain", False),
                     "signe": sid, "centre": [round(b[0] + b[2] / 2, 2), round(b[1] + b[3] / 2, 2)], "ancre_didomena": l["xy"]})
        stats["noms"] += 1
        stats["cales"] += bool(r.get("cale"))
        stats["relies"] += sid is not None
    stats["signes"] = len(s["annotations"])
    stats["signes_sans_nom"] = stats["signes"] - len({a["signe"] for a in anns if a.get("category_id") == 17 and a["signe"] is not None})
    out = {"info": {"description": "VT-1234 F52 : signes (taille fixe par classe), noms (rectangle du rendu Didomena), liens nom → signe, "
                                   "sur le JP2 LoC cs000052 (silver : recalage par la gravure, erreur médiane 1,4 px)",
                    "script": "scripts/build_vt1234.py", "date": "2026-12-15", "stats": stats},
           "images": s["images"], "categories": cats, "annotations": anns}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
