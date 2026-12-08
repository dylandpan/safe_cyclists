# Vision-Only Rear Safety Light for Cyclists

Zongwang Wang, Deng Pan. CS 5530 final project. The report is [`report/report.pdf`](report/report.pdf).

This project replaces a cyclist's rear radar light with computer vision on its rear camera. Given 16:9 video (Garmin Varia RCT715 format, 1920×1080 or 1280×720) or still images, it:
- detects vehicles behind the rider with a YOLOv8s fine-tuned on BDD100K, and tracks them with ByteTrack;
- estimates each vehicle's distance with a gradient-boosted regressor trained on KITTI;
- turns the distance history into closing speed, time-to-pass and a low/medium/high warning.

For near vehicles it also reads the licence plate (YOLOv8n + RapidOCR) and the colour, and saves an incident record (JSON, snapshot, plate crop, short clip). The Varia burns its own radar readings into the video. We use them to calibrate the camera and to measure how close vision gets to radar.

```
frame ─► YOLOv8s (BDD100K) ─► ByteTrack ─► distance (size-only GBR | pinhole) ─► closing speed, TTP, risk ─► overlay
                                   └──► near vehicles: plate YOLOv8n ─► RapidOCR (+UK format fix) · HSV colour ─► incident record
```

## 1. Environment setup

Tested on Linux with Python 3.14.4, CUDA 12.6 and a 4 GB Quadro P1000. For a Mac, see [`SETUP_MAC.md`](SETUP_MAC.md).

```bash
git clone https://github.com/dylandpan/safe_cyclists.git && cd safe_cyclists
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # or the CPU/Mac build
pip install -r requirements.txt        # exact versions used for the report
pytest -q tests                         # 18 tests
```

The first run downloads the RapidOCR models (a few MB). The trained weights are in `models/`, so the pipeline runs without downloading any dataset or training anything.

## 2. Run on a new folder of images (demo command)

```bash
python run.py --images path/to/folder --out outputs/demo
```

For each image this writes `<name>_annotated.jpg`, with each vehicle's box, class, distance, risk, colour and plate text. It also writes `detections.json` for the whole folder. A still image has no motion, so its risk comes from the distance alone (high < 6 m, medium < 15 m). Add `--device cpu` (or `mps` on Apple Silicon) if there is no CUDA GPU.

Other entry points:

```bash
python run.py --video data/varia/staines_1080p.mp4 --out outputs/staines   # annotated video + incidents/
python run.py --image street.jpg --out outputs/one
python app.py                      # Gradio app: upload → process → show, at http://127.0.0.1:7860
```

`run.py --help` lists the options: `--stride`, `--max_seconds`, `--ocr {rapid,easyocr,paddle,none}`, `--vehicle_weights`, `--plate_weights`, `--focal_px_1080p` and `--device`.

## 3. Data

Only small files are in the repository:
- the three Varia test clips with their radar readings (`data/varia/`);
- the KITTI distance CSV derived from the labels (`data/kitti_distance.csv`);
- the 100 labelled OCR crops (`data/ocr_eval/`).

The training datasets are downloaded into `data/`:

| dataset | used for | how to get it | prepare |
|---|---|---|---|
| BDD100K labelled 10K val set (FiftyOne export on Hugging Face) | vehicle detector | `python scripts/download_data.py bdd` | `python scripts/prepare_bdd.py` → `data/bdd_vehicles/` (6,000 / 1,000 / 3,000) |
| Roboflow licence plates (Hugging Face mirror, CC BY 4.0) | plate detector | `python scripts/download_data.py plates` | `python scripts/prepare_plates.py` then `python scripts/dedup_plates.py` → `data/plates/`, `data/plates_clean/` |
| KITTI 3D object labels + calib (account needed, ~30 MB, no images) | distance model | download `data_object_label_2.zip` and `data_object_calib.zip` from the KITTI 3D object page, unzip into `data/kitti/` | `python scripts/prepare_kitti.py` → `data/kitti_distance.csv` (already included) |

The official BDD100K 70K training labels weren't downloadable, so we fine-tune on the labelled official 10K val images and re-split them. Every split uses seed 0.

## 4. Training

| model | command | settings (defaults) | output |
|---|---|---|---|
| vehicle detector | `python scripts/train_detector.py vehicles` | YOLOv8s from COCO, 15 epochs, 640 px, batch 8, seed 0, AdamW (auto lr 1.1e-3), cosine LR, no mosaic in the last 3 epochs; 3.3 h on a P1000 | `models/vehicle_yolov8s_bdd.pt` |
| plate detector | `python scripts/train_detector.py plates` | YOLOv8n from COCO, 30 epochs, 512 px, batch 12, seed 0; 2.2 h | `models/plate_yolov8n.pt` |
| distance regressor | `python scripts/train_distance.py` | gradient boosting on log distance, 600 trees, depth 5, lr 0.05, subsample 0.8, seed 0 (depth/trees picked on KITTI val); seconds on CPU | `models/distance_gbr.joblib` (full), `models/distance_gbr_size.joblib` (size-only, deployed) |
| camera focal length | `python scripts/calibrate_focal_radar.py data/varia/datchet_1080p.mp4 data/varia/staines_1080p.mp4` | `f = f0 · median(radar / vision closing speed)` | `models/camera.json` (f = 1310 px at 1080p) |

`train_detector.py` takes `--epochs`, `--batch`, `--imgsz`, `--workers`, `--seed` and `--device`. It resumes an interrupted run from `runs/<name>/weights/last.pt`. The pipeline picks up whatever is in `models/`. If a file is missing, it falls back to the baselines: COCO YOLOv8s, the classical plate detector and pinhole distance.

## 5. Reproducing the report

With the data prepared, one command reruns every step after data prep, in order:

```bash
bash scripts/reproduce.sh
```

Training is skipped if the weights already exist. Logs go to `logs/`. The individual steps and where each number in the report comes from:

| report item | command | output |
|---|---|---|
| Table II, vehicle mAP@0.5 | `python scripts/evaluate_all.py vehicles` | `outputs/vehicle_map50.csv` |
| Table III, plate AP | `python scripts/evaluate_all.py plates` | `outputs/plates*/plate_ap.json` |
| Table III, OCR | `python scripts/eval_ocr.py --crops data/ocr_eval/crops --labels data/ocr_eval/crops/plate_text_labels.csv --engines rapid easyocr --region any` | `data/ocr_eval/crops/ocr_comparison.csv` |
| Table IV, KITTI distance | `python scripts/train_distance.py` | `outputs/distance_eval.csv` |
| Table V, closing speed vs radar | `python scripts/eval_closing_radar.py data/varia/staines_1080p.mp4 data/varia/datchet_1080p.mp4` | `logs/closing.log`, `outputs/closing_vs_radar_*.json` |
| Table VI, end-to-end runs | `python run.py --video data/varia/<clip>.mp4 --out outputs/final_<clip>` | `outputs/final_*/summary.json` |
| Report figures + warning-rule ablation | `python scripts/make_figures.py` | `report/figures/`, `outputs/alarm_ablation.csv` |
| PDF | `cd report && tectonic report.tex` (or `pdflatex`) | `report/report.pdf` |

The PaddleOCR row of the OCR table needs PaddlePaddle, which has no Python 3.14 build. It was produced in a separate Python 3.11 environment; the package versions are in the last lines of `requirements.txt`.

## 6. Main results

| | baseline | ours |
|---|---|---|
| vehicle mAP@0.5, BDD100K test (3,000 images) | 0.353 (COCO YOLOv8s) | **0.455** (fine-tuned) |
| plate AP@0.5, de-duplicated test | 0.016 (classical edges) | **0.975** (YOLOv8n) |
| OCR exact match, 97 crops | 17.5% (EasyOCR) | **91.8%** (RapidOCR; PaddleOCR 94.8%) |
| distance error on KITTI (mean abs. relative) | 0.180 (pinhole) | **0.062** (size-only GBR) |
| closing speed vs radar, day (MAE) | 1.75 m/s (pinhole) | **1.59 m/s** |
| HIGH alarms on the 3 Varia clips | 19 (before the box-shape check) | **3** (all real vehicles the radar also tracks) |

Speed: 7–16 fps on the 4 GB P1000 with plate reading on, depending on how many cars are in view. Night footage (headlights only) is the main weakness. The report discusses this and the other limitations.

## 7. Repository layout

```
cyclevision/          the pipeline package
  config.py           constants, camera model, calibration loading
  detect.py           YOLOv8 vehicle detector + ByteTrack (bytetrack_cyclist.yaml)
  distance.py         pinhole and gradient-boosted distance
  warn.py             closing speed (Theil–Sen), time-to-pass, risk levels
  plates.py ocr.py    plate detection (YOLO / classical) and OCR with UK-format cleanup
  color.py            dominant colour (k-means on HSV)
  incident.py         rolling frame buffer and incident records
  pipeline.py         end-to-end video/image processing and drawing
  metrics.py video_io.py
scripts/              data download/prep, training, evaluation, calibration, figures, reproduce.sh
run.py  app.py        command line and Gradio demo
models/               trained weights and camera calibration (used automatically)
data/varia/           the three Varia test clips + radar readings (*_overlay.csv)
data/ocr_eval/        100 plate crops with hand-labelled text
outputs/              result tables from the runs (CSV/JSON)
report/               report.tex, report.pdf, figures/
tests/                unit tests (pytest)
```

The trained weights (about 34 MB) and the three Varia test clips (about 40 MB) are committed on purpose, so the system runs straight after cloning. None of the training datasets are in the repository.
