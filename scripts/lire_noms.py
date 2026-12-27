"""Étape 3 en mode oracle : lit les vignettes de `vignettes_noms.py` avec un outil, sur Mac (Apple Vision ou modèle MLX).

Usage : python lire_noms.py vision|IDENTIFIANT_HF DOSSIER_VIGNETTES SORTIE.jsonl [--consigne nom|ocr|html] [--n N]
Reprend où il s'est arrêté. Une ligne par nom : {"id", "lu", "s"}.
Garde-fou de chauffe (Mac sans ventilateur) : pause tant que la batterie est à 43 °C ou plus, si `sondes.py` est donné par --sondes.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

CONSIGNES = {
    "nom": "Voici un extrait d'une carte française du XVIIIe siècle. Lis le nom de lieu gravé au centre de l'image. Garde l'orthographe d'origine. Réponds uniquement par ce nom, sans rien ajouter.",
    "ocr": "OCR:",
    "html": "OCR this image to HTML.",
}
ap = argparse.ArgumentParser()
ap.add_argument("outil"); ap.add_argument("dossier", type=Path); ap.add_argument("sortie", type=Path)
ap.add_argument("--consigne", choices=CONSIGNES, default="nom"); ap.add_argument("--n", type=int); ap.add_argument("--sondes")
a = ap.parse_args()
noms = json.loads((a.dossier / "noms.json").read_text(encoding="utf-8"))[: a.n]
fait = {json.loads(l)["id"] for l in a.sortie.read_text(encoding="utf-8").splitlines()} if a.sortie.exists() else set()

if a.outil == "vision":
    import Vision
    from Foundation import NSURL

    def lire(p):
        r = Vision.VNRecognizeTextRequest.alloc().init()
        r.setRecognitionLevel_(0)
        r.setRecognitionLanguages_(["fr-FR"])
        r.setAutomaticallyDetectsLanguage_(False)
        r.setUsesLanguageCorrection_(False)
        Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(p.resolve())), None).performRequests_error_([r], None)
        L = [(o.boundingBox(), str(o.topCandidates_(1)[0].string())) for o in r.results() or []]
        L = [(1 - b.origin.y - b.size.height / 2, t) for b, t in L if b.origin.y < .72 and b.origin.y + b.size.height > .28]  # lignes qui passent par la bande centrale
        return " ".join(t for _, t in sorted(L))
else:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    modele, proc = load(a.outil)
    invite = apply_chat_template(proc, modele.config, CONSIGNES[a.consigne], num_images=1)

    def lire(p):
        r = generate(modele, proc, invite, image=[str(p)], max_tokens=60, temperature=0.0, verbose=False)
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", getattr(r, "text", r))).strip()

with open(a.sortie, "a", encoding="utf-8") as g:
    for k, q in enumerate(noms):
        if q["id"] in fait:
            continue
        if a.sondes and k % 20 == 0:
            while float(json.loads(subprocess.run([sys.executable, "-I", a.sondes], capture_output=True, text=True).stdout)["batterie"][0]) >= 43:
                print("pause : batterie à 43 °C ou plus", flush=True)
                time.sleep(120)
        t = time.time()
        g.write(json.dumps({"id": q["id"], "lu": lire(a.dossier / f"{q['id']}.png"), "s": round(time.time() - t, 2)}, ensure_ascii=False) + "\n")
        g.flush()
