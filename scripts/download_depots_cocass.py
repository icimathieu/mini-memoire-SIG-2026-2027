"""Télécharge les dépôts publiés par l'équipe du stage le 2026-12-21 (Zenodo + Hugging Face).

Données (25494598), détections sur 174 feuilles (25494568), modèles DETR / Faster R-CNN (25494594),
YOLASS 1.0 (Hugging Face). MD5 vérifiés pour Zenodo ; reprise possible (fichiers complets ignorés).
Usage : uv run python scripts/download_depots_cocass.py
"""
import hashlib, json, subprocess, urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent / "data/sources/depots_cocass_2026"
DEPOTS = {"25494598": "donnees", "25494568": "detections_174_feuilles", "25494594": "modeles_detr_fasterrcnn"}


def lire(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def prendre(url, dest, taille):
    if dest.exists() and dest.stat().st_size == taille:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
    part.rename(dest)


fichiers = []
for rec, nom in DEPOTS.items():
    for f in lire(f"https://zenodo.org/api/records/{rec}")["files"]:
        fichiers.append((f["size"], f["links"]["self"], RACINE / nom / f["key"], f["checksum"].split(":")[1]))
for f in lire("https://huggingface.co/api/models/crh-ehess/yolass-1.0/tree/main?recursive=true"):
    if f["type"] == "file":
        fichiers.append((f["size"], f"https://huggingface.co/crh-ehess/yolass-1.0/resolve/main/{f['path']}",
                         RACINE / "yolass-1.0" / f["path"], None))
for taille, url, dest, somme in sorted(fichiers, key=lambda x: x[0]):
    prendre(url, dest, taille)
    etat = "taille OK" if dest.stat().st_size == taille else "TAILLE FAUSSE"
    if somme:
        etat = "md5 OK" if md5(dest) == somme else "MD5 FAUX"
    print(f"{taille/1e6:9.1f} Mo  {etat}  {dest.relative_to(RACINE)}", flush=True)
print("FINI", flush=True)
