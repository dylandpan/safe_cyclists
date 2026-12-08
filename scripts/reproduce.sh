#!/usr/bin/env bash
# Reproduce every number in the report, in order, one GPU job at a time.
# Assumes the datasets are downloaded and prepared (README, "Data").
# Steps whose output already exists are skipped; delete models/<file> to retrain.
# Logs go to logs/.  Usage:  bash scripts/reproduce.sh   (PYTHON=... to pick an interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p logs
step() { echo "[$(date +%T)] $*"; }

step "distance regressor (KITTI)"
$PY scripts/train_distance.py > logs/train_distance.log 2>&1

[ -f models/plate_yolov8n.pt ] || { step "train plate detector"; $PY scripts/train_detector.py plates > logs/train_plates.log 2>&1; }
[ -f models/vehicle_yolov8s_bdd.pt ] || { step "train vehicle detector"; $PY scripts/train_detector.py vehicles > logs/train_vehicles.log 2>&1; }

step "plate test set de-duplication"
$PY scripts/dedup_plates.py > logs/dedup_plates.log 2>&1
step "evaluate plates (classical vs YOLOv8n, full and clean test)"
$PY scripts/evaluate_all.py plates > logs/eval_plates.log 2>&1
step "evaluate vehicles (COCO vs fine-tuned)"
$PY scripts/evaluate_all.py vehicles > logs/eval_vehicles.log 2>&1
step "OCR comparison"
$PY scripts/eval_ocr.py --crops data/ocr_eval/crops --labels data/ocr_eval/crops/plate_text_labels.csv \
    --engines rapid easyocr --region any > logs/eval_ocr.log 2>&1

step "radar focal calibration + closing speed vs radar"
$PY scripts/calibrate_focal_radar.py data/varia/datchet_1080p.mp4 data/varia/staines_1080p.mp4 > logs/calibrate.log 2>&1
$PY scripts/eval_closing_radar.py data/varia/staines_1080p.mp4 data/varia/datchet_1080p.mp4 > logs/closing.log 2>&1

for v in windsor_720p staines_1080p datchet_1080p; do
  step "end-to-end run: $v"
  $PY run.py --video data/varia/$v.mp4 --out outputs/final_$v > logs/run_$v.log 2>&1
done
step "report figures"
$PY scripts/make_figures.py > logs/figures.log 2>&1
step "done"
