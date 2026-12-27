#!/bin/bash
# Étapes 1 et 2 du mini-mémoire SIG, telles que lancées sur la machine de calcul (GPU 32 Go) le 2026-12-01 :
#   1. validation du modèle du stage (best.pt) sur les 595 extraits réels de validation de Cocass ;
#   2. inférence SAHI en zéro-shot sur la feuille VIII de Jaeger (image entière, non rognée).
# Prérequis (copiés à côté du code, non versionnés) :
#   weights/best.pt                    poids YOLOv10x du stage CRH-EHESS 2024 (à demander aux auteurs)
#   data/cocass_val/                   fraw_detailed_val.json + images, tirés de data/sources/cocass_release/Cocass/
#   data/jaeger/jaeger_VIII.jp2        = data/sources/jaeger_rumsey/011_feuille_08_VIII/image.jp2
# Lancement (machine partagée : 6 threads, priorité basse, mémoire plafonnée, dans une session screen) :
#   screen -S mmsig nice -n 10 systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 bash run_etapes_1_2.sh
set -e
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$(dirname "$0")/.."
echo "== $(date +%H:%M:%S) GPU avant : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

echo "== $(date +%H:%M:%S) conversion COCO -> YOLO"
uv run python scripts/coco2yolo.py data/cocass_val/fraw_detailed_val.json data/cocass_val/images data/yolass_val

echo "== $(date +%H:%M:%S) étape 1 : validation"
uv run python scripts/baseline_val.py weights/best.pt data/yolass_val/data.yaml outputs/baseline_val --device 0 --batch 16 --workers 4

echo "== $(date +%H:%M:%S) étape 2 : zéro-shot SAHI sur Jaeger VIII (seuils 0,5 ; 0,25 ; 0,1)"
uv run python scripts/zeroshot_sahi.py weights/best.pt data/jaeger/jaeger_VIII.jp2 outputs/zeroshot_jaeger_VIII --conf 0.5 --device cuda:0
uv run python scripts/zeroshot_sahi.py weights/best.pt data/jaeger/jaeger_VIII.jp2 outputs/zeroshot_jaeger_VIII_conf0.25 --conf 0.25 --device cuda:0
uv run python scripts/zeroshot_sahi.py weights/best.pt data/jaeger/jaeger_VIII.jp2 outputs/zeroshot_jaeger_VIII_conf0.1 --conf 0.1 --device cuda:0
echo "== $(date +%H:%M:%S) FIN"
