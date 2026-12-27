"""Convertit un jeu COCO (images + JSON) en jeu YOLO pour `model.val()` / `model.train()` d'ultralytics.

Les images sont liées symboliquement (pas copiées). Les numéros des catégories COCO sont gardés
(0 hameau … 16 autre, même ordre que le modèle du stage) ; un numéro sans classe est déclaré « vide ».

Usage : uv run python scripts/coco2yolo.py ANNOTATIONS.json DOSSIER_IMAGES SORTIE [--split val]
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ann", type=Path)
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()

    coco = json.loads(a.ann.read_text(encoding="utf-8"))
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    noms = {c["id"]: c["name"] for c in cats}  # un numéro absent (12, ex-cabane) garde sa place : les numéros du stage ne bougent pas
    by_img = defaultdict(list)
    for an in coco["annotations"]:
        by_img[an["image_id"]].append(an)

    img_dir, lab_dir = a.out / "images" / a.split, a.out / "labels" / a.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    n_box = 0
    for im in coco["images"]:
        src = (a.images / im["file_name"]).resolve()
        dst = img_dir / im["file_name"]
        if not dst.exists():
            os.symlink(src, dst)
        W, H = im["width"], im["height"]
        lines = []
        for an in by_img[im["id"]]:
            x, y, w, h = an["bbox"]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)  # boîtes rognées au bord de l'extrait
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(f"{an['category_id']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (lab_dir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_box += len(lines)

    yaml = [f"path: {a.out.resolve()}", f"train: images/{a.split}", f"val: images/{a.split}", "names:"]
    yaml += [f"  {i}: {noms.get(i, 'vide')}" for i in range(max(noms) + 1)]
    (a.out / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"{len(coco['images'])} images, {n_box} boîtes → {a.out}/data.yaml")


if __name__ == "__main__":
    main()
