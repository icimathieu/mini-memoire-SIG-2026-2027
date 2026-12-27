#!/bin/bash
# Étapes 1-2, comparaison unique sur le découpage de build_decoupage.py : YOLOv10x réentraîné et YOLO26x, mêmes données, mêmes réglages.
# Réglages du stage (args.yaml), sauf : 100 époques au plus, arrêt si 15 époques sans progrès sur la validation. Test = blocs de test des cinq feuilles (découpage 80 / 10 / 10).
# Le modèle du stage (YOLASS 1.0) est déjà passé sur le test (detecter_feuilles.py, Mac).
# Machine partagée : vérifier nvidia-smi avant, puis
#   screen -dmS mmsig_e12 bash -c 'nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash scripts/run_etapes12.sh > outputs/etapes12.log 2>&1'
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
OUT=outputs/etapes12; mkdir -p "$OUT"
UL="uv run --isolated --no-project --python 3.12 --with ultralytics==8.4.239 --with pyyaml --with rasterio"
libre=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$libre" -ge 20000 ] || { echo "GPU occupé ($libre Mo libres) : rien lancé"; exit 1; }
for m in yolov10x yolo26x; do
  [ -f "$OUT/$m.json" ] && continue
  echo "== $(date '+%F %T') entraînement $m"
  $UL python scripts/retrain_stage.py weights/stage_run/args.yaml data/yolo/decoupage/data.yaml "$OUT/$m" --device 0 --workers 6 --epochs 100 --patience 15 --model $m.pt
  echo "== $(date '+%F %T') test $m"
  $UL python scripts/detecter_feuilles.py "$OUT/$m/weights/best.pt" "$OUT/$m.json" data/etapes12/cs000{006,008,009,052,165}.jp2 --device 0 --batch 16
done
echo "== $(date '+%F %T') FIN"
