#!/bin/bash
# Variante de run_sans_f165.sh : mêmes données et hyperparamètres du stage (ultralytics 8.2.55), mais 30 époques complètes
# (patience 100 au lieu de 2 → pas d'arrêt précoce). Évaluation de notre best.pt sur test (F165) et val, + val au seuil 0,5.
# Prérequis : data/yolo/vt12_sans_f165/ déjà converti par run_sans_f165.sh (data.yaml, data_test.yaml).
# Lancement (machine partagée) :
#   screen -dmS mmsig_f165_30ep bash -c 'nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash scripts/run_sans_f165_30ep.sh > outputs/sans_f165_30ep.log 2>&1'
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
OUT=outputs/sans_f165_30ep
Y=data/yolo/vt12_sans_f165
UL="uv run --isolated --no-project --python 3.11 --with ultralytics==8.2.55 --with torch==2.3.1 --with torchvision==0.18.1 --with numpy<2 --with dill"
mkdir -p "$OUT"
echo "== $(date '+%F %T') GPU avant : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
echo "== $(date '+%F %T') 1. entraînement (30 époques, patience 100)"
$UL python scripts/retrain_stage.py weights/stage_run/args.yaml "$Y/data.yaml" "$OUT/train" --device 0 --workers 6 --patience 100
echo "== $(date '+%F %T') 2. évaluations"
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data_test.yaml" "$OUT/test" --device 0 --batch 16 --workers 4
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data.yaml" "$OUT/val" --device 0 --batch 16 --workers 4
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data.yaml" "$OUT/val_conf0.5" --device 0 --batch 16 --workers 4 --conf 0.5
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data_test.yaml" "$OUT/test_conf0.5" --device 0 --batch 16 --workers 4 --conf 0.5
echo "== $(date '+%F %T') FIN"
