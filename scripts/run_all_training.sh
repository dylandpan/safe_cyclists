#!/usr/bin/env bash
# Sequential local pipeline (one GPU job at a time). Logs in logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
while pgrep -f "train_local.py plates" >/dev/null; do sleep 30; done   # plate run already started
[ -f models/plate_yolov8n.pt ] || $PY scripts/train_local.py plates > logs/train_plates.log 2>&1
echo "[$(date +%T)] plates trained"
$PY scripts/evaluate_all.py plates > logs/eval_plates.log 2>&1;     echo "[$(date +%T)] plates evaluated"
$PY scripts/train_local.py vehicles > logs/train_vehicles.log 2>&1; echo "[$(date +%T)] vehicles trained"
$PY scripts/evaluate_all.py vehicles > logs/eval_vehicles.log 2>&1; echo "[$(date +%T)] vehicles evaluated"
$PY scripts/calibrate_focal_radar.py data/varia/datchet_1080p.mp4 data/varia/staines_1080p.mp4 > logs/calibrate.log 2>&1
$PY scripts/eval_closing_radar.py data/varia/staines_1080p.mp4 data/varia/datchet_1080p.mp4 > logs/closing.log 2>&1
echo "[$(date +%T)] recalibrated"
for v in windsor_720p staines_1080p datchet_1080p; do
  $PY run.py --video data/varia/$v.mp4 --out outputs/final_$v > logs/run_$v.log 2>&1
done
echo "[$(date +%T)] ALL DONE"
