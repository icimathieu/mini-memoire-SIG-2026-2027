"""Bandes d'exemples de l'annexe « taxonomie des signes » : 5 vrais signes par classe, dont 2 formes simplifiées quand la classe en a.

Exemples choisis à l'œil parmi les annotations de VT-12 (F6, F8, F9, F165). Repérés par feuille et centre (px du JP2), donc stables
même si VT-12 est reconstruite. Sortie : outputs/annexe_signes/<classe>.jpg. Usage : uv run python scripts/annexe_signes.py
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.windows import Window

CHOIX = {  # classe : (formes complètes, formes simplifiées), en « feuille:identifiant » de VT-12
    "hameau": (["008:541", "008:764", "009:121"], ["008:3637", "008:3515"]),
    "maison": (["006:698", "008:2228", "009:2599"], ["008:3519", "008:3731"]),
    "moulin_a_eau": (["009:1593", "165:197", "009:534", "165:341", "008:2743"], []),
    "moulin_a_vent": (["006:91", "006:817", "006:255"], ["008:3540", "008:3588"]),
    "clocher": (["006:108", "165:1", "008:12"], ["006:1047", "008:3696"]),
    "chateau": (["006:312", "008:36", "006:651"], ["008:3542", "008:3390"]),
    "gentilhommiere": (["006:790", "165:502", "008:627"], ["008:2838", "009:2515"]),
    "chapelle": (["006:918", "006:752", "165:512"], ["008:3601", "165:496"]),
    "abbaye": (["006:147", "006:148", "006:208"], ["006:829", "008:3702"]),
    "prieure": (["165:72", "009:2476", "008:3174"], ["008:3341", "008:2969"]),
    "calvaire_ou_oratoire": (["006:709", "006:905", "008:908", "006:764", "165:401"], []),
    "justice": (["165:499", "008:3302", "009:2550", "009:2457", "165:498"], []),
    "fort": (["006:1003", "006:656", "006:998", "006:1067", "006:384"], []),
    "bourg": (["008:2536", "009:1", "008:3435", "008:216", "006:946"], []),
    "ville": (["165:221", "009:349", "009:2468", "006:283", "008:14"], []),
    "autre": (["006:718", "006:986", "008:3234", "006:1081", "165:526"], []),
}
RACINE = Path(__file__).resolve().parents[1]
OUT = RACINE / "outputs/annexe_signes"
T, G, ENTRE = 240, 12, 52  # côté d'une vignette, espace, espace entre les deux groupes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A, src = {}, {}
    for f in ("006", "008", "009", "165"):
        d = json.loads((RACINE / f"data/verites_terrain/vt12/f{f}.json").read_text(encoding="utf-8"))
        n = {c["id"]: c["name"] for c in d["categories"]}
        A.update({f"{f}:{a['id']}": (n[a["category_id"]], a) for a in d["annotations"]})
        src[f] = rasterio.open(RACINE / d["images"][0]["file_name"])
    police = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    for c, (pleins, simples) in CHOIX.items():
        im = Image.new("RGB", (5 * T + 4 * G + (ENTRE - G), 34 + T + 32), "white")
        dr = ImageDraw.Draw(im)
        x = 0
        for titre, L in (("Forme complète", pleins), ("Forme simplifiée", simples)):
            if L and simples:
                dr.text((x, 2), titre, fill=(20, 20, 20), font=police)
            for k in L:
                nom, a = A[k]
                assert nom == c, (k, nom, c)
                cx, cy = a["centre"]
                cote = int(max(76 if L is pleins else 56, 1.35 * max(a["bbox"][2:]) if c in ("bourg", "ville") else 0))
                t = src[k[:3]].read([1, 2, 3], window=Window(int(cx - cote / 2), int(cy - cote / 2), cote, cote), boundless=True, fill_value=255)
                im.paste(Image.fromarray(np.moveaxis(t, 0, -1)).resize((T, T), Image.LANCZOS), (x, 34))
                dr.rectangle([x, 34, x + T - 1, 33 + T], outline=(120, 120, 120))
                dr.text((x, 38 + T), f"feuille {int(k[:3])}", fill=(70, 70, 70), font=police)
                x += T + G
            x += ENTRE - G
        im.save(OUT / f"{c}.jpg", quality=90)


if __name__ == "__main__":
    main()
