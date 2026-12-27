"""Télécharge les feuilles du « Grand Atlas d'Allemagne » de J.W.A. Jaeger (1789)
depuis la David Rumsey Map Collection : métadonnées par l'API publique LUNA / IIIF,
image par le lien officiel « Full Image Download in JP2 Format ».

NB : la requête IIIF full/full est plafonnée à 1536 px par le serveur ; le JP2 est
l'image maître en pleine résolution (environ 12 700 x 8 800 px, 17 Mo par feuille).

Entrée  : data/sources/jaeger_rumsey/search_pub_list_no_15954.json (inventaire, voir README des données)
Sortie  : data/sources/jaeger_rumsey/<NNN>_<nom>/{image.jp2, manifest.json, metadata.json}

Reprise possible : une feuille dont image.jp2 existe déjà est sautée.
Usage   : uv run python scripts/download_jaeger_rumsey.py [--limit N] [--pause SECONDES]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "jaeger_rumsey"
INVENTORY = DEST / "search_pub_list_no_15954.json"
USER_AGENT = "mini-memoire-sig-research-script/0.1 (academic, non-commercial)"
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int:
    total = 0
    for i, c in enumerate(s):
        v = ROMAN[c]
        total += -v if i + 1 < len(s) and ROMAN[s[i + 1]] > v else v
    return total


def fields(record: dict) -> dict:
    out: dict = {}
    for group in record.get("fieldValues", []):
        for k, v in group.items():
            out[k] = v[0] if len(v) == 1 else v
    return out


def folder_name(f: dict) -> str:
    seq = int(str(f["List No"]).split(".")[1])
    m = re.search(r"Feuille ([IVXLC]+)\b", f.get("Short Title", ""))
    if m:
        return f"{seq:03d}_feuille_{roman_to_int(m.group(1)):02d}_{m.group(1)}"
    slug = re.sub(r"[^a-z0-9]+", "_", f.get("Type", "autre").lower()).strip("_")
    return f"{seq:03d}_{slug}"


def fetch(url: str, timeout: int = 300, tries: int = 5) -> bytes:
    """Télécharge une URL, avec réessais espacés (le serveur coupe parfois la connexion)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except OSError as e:  # URLError, timeout, connexion réinitialisée
            if attempt == tries:
                raise
            wait = 20 * attempt
            print(f"  réessai {attempt}/{tries - 1} dans {wait} s ({e})", flush=True)
            time.sleep(wait)
    raise RuntimeError("inatteignable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="nombre maximal de feuilles à télécharger")
    ap.add_argument("--pause", type=float, default=3.0, help="pause entre deux feuilles (s)")
    args = ap.parse_args()

    records = json.loads(INVENTORY.read_text())["results"]
    records.sort(key=lambda r: fields(r)["List No"])
    done = 0
    for rec in records:
        f = fields(rec)
        d = DEST / folder_name(f)
        img = d / "image.jp2"
        if img.exists():
            continue
        if args.limit is not None and done >= args.limit:
            break
        d.mkdir(parents=True, exist_ok=True)
        manifest_url = rec["iiifManifest"]
        manifest_raw = fetch(manifest_url, timeout=60)
        manifest = json.loads(manifest_raw)
        canvas = manifest["sequences"][0]["canvases"][0]
        service = canvas["images"][0]["resource"]["service"]["@id"]
        subdir = re.search(r"RUMSEY~8~1/(\d+)/", rec["urlSize4"]).group(1)
        image_url = f"https://www.davidrumsey.com/rumsey/download.pl?image=/{subdir}/{f['Image No']}"
        (d / "manifest.json").write_bytes(manifest_raw)
        meta = {
            "rumsey_id": rec["id"],
            "detail_url": manifest.get("related"),
            "iiif_manifest": manifest_url,
            "iiif_image_service": service,
            "jp2_url": image_url,
            "width": canvas.get("width"),
            "height": canvas.get("height"),
            "fields": f,
        }
        (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        t0 = time.time()
        data = fetch(image_url)
        if b"jP  " not in data[:12]:
            print(f"ÉCHEC {d.name} : la réponse n'est pas un JPEG 2000 ({len(data)} octets)", flush=True)
            time.sleep(args.pause)
            continue
        tmp = d / "image.jp2.part"
        tmp.write_bytes(data)
        tmp.rename(img)
        done += 1
        print(f"OK {d.name} {canvas.get('width')}x{canvas.get('height')} "
              f"{len(data) / 1e6:.1f} Mo en {time.time() - t0:.0f} s", flush=True)
        time.sleep(args.pause)
    total = sum(1 for p in DEST.glob("*/image.jp2"))
    print(f"Terminé : {done} téléchargée(s) cette fois, {total}/{len(records)} présentes.", flush=True)


if __name__ == "__main__":
    main()
