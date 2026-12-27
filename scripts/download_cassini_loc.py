"""Télécharge les feuilles de la Carte de Cassini, exemplaire de la Library of Congress.

Ressource : https://www.loc.gov/resource/g5830m.ghl00001/ (« Carte de France », 181 fichiers d'après la page).
Les pages www.loc.gov sont derrière une vérification Cloudflare, mais les liens « Download » de la
page pointent vers le stockage public tile.loc.gov, qui répond normalement :
  https://tile.loc.gov/storage-services/service/gmd/gmd5m/g5830m/g5830m/ghl00001/csNNNNNN.jp2
(JPEG 2000 pleine résolution, ~10 800 × 7 250 px, ~17 Mo ; le TIFF « master » fait ~235 Mo, non téléchargé.)
Numéros relevés le 2026-11-29 : cs000001 à cs000175, sauf cs000160 (404).

Sortie : data/sources/cassini_loc/csNNNNNN.jp2 ; reprend là où il s'est arrêté (fichiers complets ignorés).
Usage : uv run python scripts/download_cassini_loc.py [--first 1] [--last 175] [--pause 2]
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://tile.loc.gov/storage-services/service/gmd/gmd5m/g5830m/g5830m/ghl00001"
DEST = Path(__file__).resolve().parent.parent / "data" / "cassini_loc"
USER_AGENT = "mini-memoire-sig/0.1 (usage academique, telechargement ponctuel)"


def download(url: str, out: Path, tries: int = 5) -> str:
    """Renvoie 'ok', 'absent' (404) ou lève après `tries` échecs."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for k in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                expected = int(r.headers.get("Content-Length", 0))
                tmp = out.with_suffix(".part")
                with open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            if expected and tmp.stat().st_size != expected:
                raise OSError(f"taille {tmp.stat().st_size} au lieu de {expected}")
            tmp.rename(out)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "absent"
            err = e
        except OSError as e:
            err = e
        wait = 20 * k
        print(f"  réessai {k}/{tries - 1} dans {wait} s ({err})", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"échec définitif : {url}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=175)
    ap.add_argument("--pause", type=float, default=2.0, help="pause entre deux feuilles (s)")
    args = ap.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    index_path = DEST / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    got = absent = 0
    for i in range(args.first, args.last + 1):
        name = f"cs{i:06d}"
        out = DEST / f"{name}.jp2"
        if out.exists():
            continue
        url = f"{BASE}/{name}.jp2"
        t0 = time.time()
        status = download(url, out)
        if status == "ok":
            got += 1
            size = out.stat().st_size
            index[name] = {"url": url, "bytes": size}
            print(f"OK {name} {size / 1e6:.1f} Mo en {time.time() - t0:.0f} s", flush=True)
        else:
            absent += 1
            index[name] = {"url": url, "absent": True}
            print(f"-- {name} absent (404)", flush=True)
        index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
        time.sleep(args.pause)
    n = len(list(DEST.glob("cs*.jp2")))
    print(f"Terminé : {got} téléchargée(s), {absent} absente(s) cette fois ; {n} feuilles présentes.")


if __name__ == "__main__":
    main()
