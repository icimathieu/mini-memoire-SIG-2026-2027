#!/bin/bash
# Test des détecteurs sur la feuille 9 (997 extraits du stage, jamais vus à l'entraînement), en local sur le Mac (MPS).
# ultralytics 8.2.55, comme le stage. Usage : bash scripts/run_test_f009.sh DATA.yaml SUFFIXE   (SUFFIXE = boites_stage ou boites_vt12)
# Poids absents (machine éteinte, etc.) : le modèle est sauté, relancer plus tard.
cd "$(dirname "$0")/.."
DATA=$1; SUF=$2; OUT=outputs/test_f009
STAGE=$(ls -d context/Lieux_symbolis*_de_Cassini*/yolov10x_30_ep_640imgs_yolass_aug/weights/best.pt | head -1)
export PYTORCH_ENABLE_MPS_FALLBACK=1
lance() {
  [ -f "$2" ] || { echo "== $1 : poids absents ($2)"; return; }
  [ -f "$OUT/${1}_$SUF/metrics.json" ] && { echo "== $1 : déjà fait"; return; }
  echo "== $(date '+%T') $1"
  uv run --isolated --no-project --python 3.11 --with ultralytics==8.2.55 --with torch==2.3.1 --with torchvision==0.18.1 --with "numpy<2" --with dill \
    python scripts/baseline_val.py "$2" "$DATA" "$OUT/${1}_$SUF" --device mps --batch 4 --workers 2 --save-json > "$OUT/${1}_$SUF.log" 2>&1
  grep -E "^ +all" "$OUT/${1}_$SUF.log" || tail -5 "$OUT/${1}_$SUF.log"
}
lance yolass_1.0 data/sources/depots_cocass_2026/yolass-1.0/yolass_1-0.pt
lance nous_30ep outputs/chauffage/sans_f165_30ep/train/weights/best.pt
lance nous_10ep outputs/chauffage/sans_f165/train/weights/best.pt
lance stage_best "$STAGE"
echo "== $(date '+%T') FIN"
