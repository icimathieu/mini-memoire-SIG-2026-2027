#!/bin/bash
# Réentraînement du YOLOv10x du stage CRH-EHESS 2024 et évaluation, sur la machine de calcul (GPU 32 Go), 2026-12-15.
#   0. conversion COCO -> YOLO : train = Cocass_aug/ffull_detailed_train (6 342 images), val = Cocass/fraw_detailed_val (595) ;
#   1. validation du best.pt du stage (ultralytics du projet) ;
#   2. entraînement avec les hyperparamètres de l'args.yaml du stage (workers 6, device 0) ;
#   3. validation de notre best.pt (même script, imgsz 640, iou 0,7).
#   (contrôle séparé : best.pt du stage validé avec ultralytics 8.2.55, la version du stage → run_retrain_stage.sh ul8255)
# Prérequis (copiés à côté du code, non versionnés) :
#   weights/best.pt                    poids YOLOv10x du stage
#   weights/stage_run/args.yaml        args.yaml du run du stage (yolov10x_30_ep_640imgs_yolass_aug)
#   data/sources/cocass_release/       release Cocass + Cocass_aug régénéré (rsync -aH : liens durs)
# Lancement (machine partagée : 6 threads, priorité basse, mémoire plafonnée, dans une session screen) :
#   screen -dmS mmsig_retrain bash -c 'nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash scripts/run_retrain_stage.sh > outputs/retrain_stage.log 2>&1'
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
OUT=outputs/retrain_stage
Y=data/yolo/yolass_aug
C=data/sources/cocass_release
mkdir -p "$OUT"
echo "== $(date '+%F %T') GPU avant : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

if [ "$1" = "ul8255" ]; then
  echo "== $(date '+%F %T') contrôle : best.pt du stage validé avec ultralytics 8.2.55 (environnement isolé, Python 3.11)"
  uv run --isolated --no-project --python 3.11 --with ultralytics==8.2.55 --with torch==2.3.1 --with torchvision==0.18.1 --with "numpy<2" \
    python scripts/baseline_val.py weights/best.pt "$Y/data.yaml" "$OUT/val_stage_bestpt_ul8255" --device 0 --batch 16 --workers 4
  echo "== $(date '+%F %T') FIN"; exit 0
fi

echo "== $(date '+%F %T') 0. conversion COCO -> YOLO"
uv run python scripts/coco2yolo.py "$C/Cocass_aug/ffull_detailed_train.json" "$C/Cocass_aug/images" "$Y" --split train
uv run python scripts/coco2yolo.py "$C/Cocass/fraw_detailed_val.json" "$C/Cocass/images" "$Y" --split val
sed -i 's#^train: .*#train: images/train#; s#^val: .*#val: images/val#' "$Y/data.yaml"
cat "$Y/data.yaml"

echo "== $(date '+%F %T') 1. validation du best.pt du stage"
uv run python scripts/baseline_val.py weights/best.pt "$Y/data.yaml" "$OUT/val_stage_bestpt" --device 0 --batch 16 --workers 4

echo "== $(date '+%F %T') 2. entraînement"
uv run python scripts/retrain_stage.py weights/stage_run/args.yaml "$Y/data.yaml" "$OUT/train" --device 0 --workers 6

echo "== $(date '+%F %T') 3. validation de notre best.pt"
uv run python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data.yaml" "$OUT/val_nous_bestpt" --device 0 --batch 16 --workers 4
echo "== $(date '+%F %T') FIN"
