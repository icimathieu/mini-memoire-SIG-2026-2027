"""Rejoue l'entraînement du YOLOv10x du stage CRH-EHESS 2024 (run `yolov10x_30_ep_640imgs_yolass_aug`).

Les hyperparamètres sont relus dans l'`args.yaml` du run du stage (copié à côté, non versionné) : on garde tout ce que
la version installée d'ultralytics connaît, et on ne remplace que ce qui dépend de la machine ou des chemins
(data, project, name, device, workers). Le modèle de départ reste `yolov10x.pt` (pré-entraîné COCO, téléchargé
par ultralytics). Les écarts de configuration (clés inconnues ignorées, clés nouvelles laissées par défaut)
sont écrits dans OUT/ecarts_config.json.

Usage : uv run python scripts/retrain_stage.py STAGE_ARGS.yaml DATA.yaml OUT_DIR [--device 0] [--workers 6] [--epochs N] [--patience N] [--model yolo26x.pt]
"""

import argparse
import json
import time
from pathlib import Path

import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

# Clés propres au run d'origine (chemins, mode) ou à la machine : remplacées, pas reprises.
REMPLACEES = {"task", "mode", "model", "data", "project", "name", "save_dir", "device", "workers", "exist_ok", "resume"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage_args", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default=None, help="poids de départ à la place de celui du stage (ex. yolo26x.pt)")
    ap.add_argument("--patience", type=int, default=None, help="remplace la patience du stage (2) ; ex. 100 = pas d'arrêt précoce sur 30 époques")
    ap.add_argument("--epochs", type=int, default=None, help="remplace le nombre d'époques du stage (30)")
    a = ap.parse_args()

    stage = yaml.safe_load(a.stage_args.read_text(encoding="utf-8"))
    kw = {k: v for k, v in stage.items() if k not in REMPLACEES and k in DEFAULT_CFG_DICT}
    kw.update(data=str(a.data.resolve()), project=str(a.out.parent.resolve()), name=a.out.name, exist_ok=False,
              device=a.device, workers=a.workers)
    if a.patience is not None:
        kw["patience"] = a.patience
    if a.epochs is not None:
        kw["epochs"] = a.epochs

    ecarts = {
        "ultralytics": ultralytics.__version__,
        "ignorees_inconnues": {k: stage[k] for k in stage if k not in REMPLACEES and k not in DEFAULT_CFG_DICT},
        "remplacees": {k: [stage.get(k), kw.get(k)] for k in sorted(REMPLACEES | {"patience", "epochs"}) if k in stage and stage.get(k) != kw.get(k)},
        "nouvelles_par_defaut": {k: v for k, v in DEFAULT_CFG_DICT.items() if k not in stage},
    }
    print(json.dumps(ecarts, indent=2, ensure_ascii=False, default=str))

    t0 = time.time()
    ecarts["modele_depart"] = a.model or stage.get("model", "yolov10x.pt")
    model = YOLO(ecarts["modele_depart"])
    model.train(**kw)
    duree = time.time() - t0

    a.out.mkdir(parents=True, exist_ok=True)
    ecarts["kwargs_train"] = kw
    ecarts["duree_s"] = round(duree)
    (a.out / "ecarts_config.json").write_text(json.dumps(ecarts, indent=2, ensure_ascii=False, default=str))
    print(f"durée totale : {duree / 3600:.2f} h → {a.out}")


if __name__ == "__main__":
    main()
