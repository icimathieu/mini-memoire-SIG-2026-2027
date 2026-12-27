#!/bin/bash
# Entraînement « sans F165 » du YOLOv10x (hyperparamètres du stage CRH-EHESS 2024, ultralytics 8.2.55 comme le stage)
# sur les étiquettes VT-12, puis test sur la feuille F165, entièrement tenue à l'écart. Machine de calcul (GPU 32 Go), 2026-12-15.
#   0. conversion COCO -> YOLO de data/verites_terrain/vt12/jeu_sans_f165/{train,val,test}.json (scripts/build_jeu_sans_f165.py) ;
#   1. entraînement (scripts/retrain_stage.py, args.yaml du stage ; seuls changent data, project, name, device, workers) ;
#   2. évaluation de notre best.pt sur test (F165) et sur val.
# Prérequis (copiés à côté du code, non versionnés) :
#   weights/best.pt                    poids YOLOv10x du stage
#   weights/stage_run/args.yaml        args.yaml du run du stage (yolov10x_30_ep_640imgs_yolass_aug)
#   data/sources/cocass_release/Cocass_aug/images/   images du stage (rsync -aH : liens durs)
# Lancement (machine partagée : 6 threads, priorité basse, mémoire plafonnée, dans une session screen) :
#   screen -dmS mmsig_f165 bash -c 'nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash scripts/run_sans_f165.sh > outputs/sans_f165.log 2>&1'
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
OUT=outputs/sans_f165
Y=data/yolo/vt12_sans_f165
J=data/verites_terrain/vt12/jeu_sans_f165
IMG=data/sources/cocass_release/Cocass_aug/images
# ultralytics 8.2.55 (version du stage) dans un environnement isolé, sans toucher au venv du projet
UL="uv run --isolated --no-project --python 3.11 --with ultralytics==8.2.55 --with torch==2.3.1 --with torchvision==0.18.1 --with numpy<2"
mkdir -p "$OUT"
echo "== $(date '+%F %T') GPU avant : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

echo "== $(date '+%F %T') 0. conversion COCO -> YOLO"
for s in train val test; do uv run python scripts/coco2yolo.py "$J/$s.json" "$IMG" "$Y" --split "$s"; done
sed -i 's#^train: .*#train: images/train#; s#^val: .*#val: images/val#' "$Y/data.yaml"
sed 's#^val: .*#val: images/test#' "$Y/data.yaml" > "$Y/data_test.yaml"
cat "$Y/data.yaml"

echo "== $(date '+%F %T') 1. entraînement"
$UL python scripts/retrain_stage.py weights/stage_run/args.yaml "$Y/data.yaml" "$OUT/train" --device 0 --workers 6

echo "== $(date '+%F %T') 2. évaluations"
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data_test.yaml" "$OUT/test_a_nous" --device 0 --batch 16 --workers 4
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data.yaml" "$OUT/val_a_nous" --device 0 --batch 16 --workers 4
echo "== $(date '+%F %T') FIN"
