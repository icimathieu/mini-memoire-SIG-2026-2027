#!/bin/bash
# Curiosité (Mathieu, 2026-12-15) : même run que run_sans_f165_30ep.sh (données sans F165, réglages du stage, 30 époques,
# patience 100 → meilleure époque gardée), mais avec le YOLO le plus récent : YOLO26x (ultralytics 8.4.239) au lieu de YOLOv10x (8.2.55).
# Résultats à donner dans la conversation, PAS dans le diaporama.
# Lancement (machine partagée) :
#   screen -dmS mmsig_yolo26 bash -c 'nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash scripts/run_sans_f165_yolo26.sh > outputs/sans_f165_yolo26.log 2>&1'
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
OUT=outputs/sans_f165_yolo26
Y=data/yolo/vt12_sans_f165
UL="uv run --isolated --no-project --python 3.12 --with ultralytics==8.4.239 --with pyyaml"
mkdir -p "$OUT"
echo "== $(date '+%F %T') GPU avant : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
$UL python -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics', ultralytics.__version__)"
echo "== $(date '+%F %T') 1. entraînement YOLO26x (30 époques, patience 100)"
$UL python scripts/retrain_stage.py weights/stage_run/args.yaml "$Y/data.yaml" "$OUT/train" --device 0 --workers 6 --patience 100 --model yolo26x.pt
echo "== $(date '+%F %T') 2. évaluations"
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data_test.yaml" "$OUT/test" --device 0 --batch 16 --workers 4
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data.yaml" "$OUT/val" --device 0 --batch 16 --workers 4
$UL python scripts/baseline_val.py "$OUT/train/weights/best.pt" "$Y/data_test.yaml" "$OUT/test_conf0.5" --device 0 --batch 16 --workers 4 --conf 0.5
echo "== $(date '+%F %T') FIN"
