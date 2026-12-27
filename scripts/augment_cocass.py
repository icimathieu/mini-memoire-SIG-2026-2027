"""Régénère Cocass_aug (jeu d'entraînement augmenté du stage CRH-EHESS 2024) à partir de la release publique Cocass.

Reprise adaptée de `albu_coco_augmentation` et `merge_coco_json` (C. Sutty, 2024,
`notebooks/Sutty_pipeline/datasets/data_transform.py`, dépôt CRH-EHESS map-symbols-detection-in-historical-maps),
avec les paramètres de `data_processing.ipynb` (cellules 17 et 19). Changements : graine fixée (reproductible),
images d'origine liées en dur au lieu d'être copiées (pas de doublon disque), index des annotations par image.

Recette du stage : 20 % des images d'entraînement (`ffull_detailed_train.json`, réelles + synthétiques) sont dupliquées
avec UNE retouche photométrique tirée au hasard (flou, gris, égalisation, pixels effacés, teinte/saturation,
luminosité/contraste, gamma 10-130) ; les boîtes ne bougent pas. La validation (`fraw_detailed_val.json`) n'est pas augmentée.

Usage : uv run python scripts/augment_cocass.py [--src data/sources/cocass_release/Cocass] [--dst data/sources/cocass_release/Cocass_aug] [--seed 42]
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np


def merge_coco(files: list[Path], out: Path) -> dict:
    """Fusionne des COCO en renumérotant images et annotations (même logique que merge_coco_json du stage)."""
    merged = {"info": {}, "licenses": [], "images": [], "annotations": [], "categories": []}
    img_id = ann_id = 0
    names = set()
    for f in files:
        coco = json.loads(f.read_text(encoding="utf-8"))
        mapping = {}
        for im in coco["images"]:
            img_id += 1
            mapping[im["id"]] = img_id
            merged["images"].append({**im, "id": img_id})
        for an in coco["annotations"]:
            merged["annotations"].append({**an, "id": ann_id, "image_id": mapping[an["image_id"]]})
            ann_id += 1
        for c in coco["categories"]:
            if c["name"] not in names:
                names.add(c["name"])
                merged["categories"].append(c)
    merged["categories"].sort(key=lambda c: c["id"])
    merged["annotations"].sort(key=lambda a: a["image_id"])
    out.write_text(json.dumps(merged), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/sources/cocass_release/Cocass"))
    ap.add_argument("--dst", type=Path, default=Path("data/sources/cocass_release/Cocass_aug"))
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.dst.exists():
        raise SystemExit(f"{args.dst} existe déjà : le supprimer avant de régénérer.")
    (args.dst / "images").mkdir(parents=True)
    for p in (args.src / "images").iterdir():  # liens durs : mêmes fichiers, zéro octet de plus
        os.link(p, args.dst / "images" / p.name)

    transform = A.Compose(
        [A.OneOf([
            A.Blur(blur_limit=15),
            A.ToGray(),
            A.Equalize(mode="cv", by_channels=True),
            A.PixelDropout(dropout_prob=0.1),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=10),
            A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2)),
            A.RandomGamma(gamma_limit=(10, 130)),
        ], p=1)],
        p=args.ratio,
        seed=args.seed,
    )

    train = json.loads((args.src / "ffull_detailed_train.json").read_text(encoding="utf-8"))
    by_img = defaultdict(list)
    for an in train["annotations"]:
        by_img[an["image_id"]].append(an)

    aug_images, aug_anns = [], []
    for im in train["images"]:
        src = cv2.cvtColor(cv2.imread(str(args.src / "images" / im["file_name"])), cv2.COLOR_BGR2RGB)
        out = transform(image=src)["image"]
        if np.array_equal(out, src):
            continue
        name = Path(im["file_name"]).stem + "_augmented.jpg"
        cv2.imwrite(str(args.dst / "images" / name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        aug_images.append({**im, "file_name": name})
        aug_anns += [dict(an) for an in by_img[im["id"]]]

    tmp = args.dst / "aug_coco.json"
    tmp.write_text(json.dumps({"images": aug_images, "annotations": aug_anns, "categories": train["categories"]}))
    m = merge_coco([args.src / "ffull_detailed_train.json", tmp], args.dst / "ffull_detailed_train.json")
    tmp.unlink()
    shutil.copy(args.src / "fraw_detailed_val.json", args.dst / "fraw_detailed_val.json")
    full = merge_coco([args.dst / "fraw_detailed_val.json", args.dst / "ffull_detailed_train.json"], args.dst / "ffull_detailed.json")

    print(f"{len(aug_images)} images augmentées sur {len(train['images'])} ({len(aug_images) / len(train['images']):.1%}), "
          f"{len(aug_anns)} annotations dupliquées")
    print(f"train augmenté : {len(m['images'])} images, {len(m['annotations'])} annotations ; "
          f"ffull_detailed (train + val) : {len(full['images'])} images, {len(full['annotations'])} annotations")


if __name__ == "__main__":
    main()
