# Project status: Vision-Only Rear Safety Light for Cyclists

Last updated: **2026-11-23**. Team: Zongwang Wang, Deng Pan (CS 5530).

Deadlines: code and report due Dec 8, demo Dec 15. The progress-update PDF was submitted from `progress_update/progress_update.tex`. It still has the *pre-training* numbers.

This file says where the project stands. `README.md` has the full results tables and how to run everything.

---

## 1. State

The whole pipeline is built, trained, evaluated and run on the three Varia clips. The remaining work is mostly evaluation extras, the report and the demo (see section 5).

| Area | Status | Key output |
|---|---|---|
| BDD100K vehicle data (6K/1K/3K re-split of the public 10K val set) | done | `data/bdd_vehicles/` |
| Vehicle detector: YOLOv8s fine-tuned 15 epochs | done | `models/vehicle_yolov8s_bdd.pt`, `outputs/vehicle_map50.csv` |
| Plate data, de-duplicated test split | done | `data/plates/`, `data/plates_clean/` |
| Plate detector: YOLOv8n, 30 epochs, vs the classical baseline | done | `models/plate_yolov8n.pt`, `outputs/plates*/plate_ap.json` |
| OCR comparison (Paddle / Rapid / EasyOCR) on 97 labelled crops | done | `data/ocr_eval/crops/ocr_comparison.csv` |
| KITTI distance: pinhole vs gradient-boosted regressor (full and size-only features) | done | `models/distance_gbr*.joblib`, `outputs/distance_eval.csv` |
| Radar focal-length calibration (f = 1310 px at 1080p) | done | `models/camera.json`, `outputs/radar_calibration.json` |
| Closing speed vs radar | done | `logs/closing.log` |
| Tracking, warning model, incident recorder, colour, plate merge | done | `cyclevision/` |
| Final runs on the 3 Varia clips | done | `outputs/final_{windsor_720p,staines_1080p,datchet_1080p}/` |
| CLI (`run.py`) and Gradio app (`app.py`), upload → process → show | done | |
| Unit tests | 18 passing | `tests/test_core.py` |
| README with final results | done | `README.md` |

## 2. Headline numbers (for the report)

- **Vehicle mAP@0.5**, BDD test set of 3,000 images:

  | | car | truck | bus | motorcycle | bicycle | mean |
  |---|---|---|---|---|---|---|
  | COCO YOLOv8s | 0.567 | 0.308 | 0.398 | 0.207 | 0.287 | 0.353 |
  | Fine-tuned YOLOv8s | 0.735 | 0.508 | 0.484 | 0.258 | 0.289 | **0.455** |

- **Plate AP@0.5**:

  | Test split | Classical | YOLOv8n |
  |---|---|---|
  | Full | 0.028 | **0.984** |
  | De-duplicated (39% of test images removed as possibly seen in training) | 0.016 | **0.975** |

- **OCR**, exact match / character accuracy: PaddleOCR 94.8% / 98.6%, RapidOCR (the deployed engine) 91.8% / 95.0%, EasyOCR 17.5% / 77.3%.
- **Distance on KITTI**, mean absolute relative error: pinhole 0.180, regressor with full features 0.053, regressor with size-only features (deployed) 0.062.
- **Closing speed vs radar**, mean absolute error: Staines (day) pinhole 1.75, full 3.93, **size-only 1.59 m/s**. Datchet (night) 5.91 / 7.22 / **4.89**.
- **Varia clips**:
  - False HIGH alarms went from 17 to 3 after the box-shape check; all 3 remaining are real cars.
  - UK plate OCR: 9 of 12 readable plates read exactly.
  - Speed: 7–16 fps on a Quadro P1000 (4 GB).

## 3. Decisions made, and why (don't re-litigate)

- **Varia RCT715 clips replace our own rides.** They are the product we compare against, and the overlay gives radar ground truth for closing speed. We keep the 16:9 frame everywhere.
- **Train locally, not on Colab.** Runs on the Quadro P1000 can resume after an interruption. Colab notebooks are in `notebooks/` as a backup.
- **BDD100K uses the public 10K val set, re-split.** The official 70K train labels couldn't be downloaded. The user approved this.
- **Plates come from a public mirror of a Roboflow set** (CC BY 4.0, 8,823 images, mostly Vietnamese plates). It replaces the 10K set, which needs an API key.
- **The deployed distance model is the size-only regressor.** The full-feature version wins on KITTI but loses on the Varia. Its road-contact feature doesn't transfer from a 1.65 m roof camera to a 0.75 m bike light.
- **The focal length comes from the radar, not the lens spec.** The 140° spec gives f = 401 px, which makes distances about 3× too short.
- **Risk is based on motion.** A box is not used for speed if it is:
  - clipped by the frame edge;
  - shorter than 20 px at 1080p;
  - narrower than its class allows (`MIN_ASPECT` in `cyclevision/pipeline.py`).

  The last rule fixed parked cars entering from the edge, which the regressor puts far too far away.
- **OCR uses RapidOCR** (Paddle models via ONNX), because PaddlePaddle has no Python 3.14 build. Real PaddleOCR runs only in `.venv-paddle` (Python 3.11), for the comparison. OCR stops for a track after the same valid UK plate is read twice.
- **Demo is upload → process → show**, not live.
- **AI disclosure line, exactly:** "We used Claude to generate the code."

## 4. Bugs found and fixed (useful for the report's "lessons" section)

1. **Baseline mAP read 0.002 for cars.** Ultralytics resolves the dataset directory, so a symlinked `coco_ids/images/test` made it read the 5-class labels under COCO names. Fixed with hard links; the prep scripts are updated too.
2. **11 false HIGH alarms on Windsor** came from partial side views of parked cars, which made the regressor's distance drop from 30 m to 13 m in 0.5 s. Fixed by the class aspect-ratio check. Ablation:
   - the COCO detector showed the same problem, so the cause is the distance model, not the detector;
   - pinhole distance gave 0 false alarms.
3. **The full pipeline ran at only 1.9 fps on Windsor.** OCR ran on every plate every 3 frames. Fixed by stopping once the plate is confirmed; it now runs at 7.2 fps.
4. Earlier (before training):
   - EasyOCR read two-line plates bottom line first. Fixed by grouping lines by reading order.
   - Whole-image hashing can't de-duplicate fixed-camera scenes. Replaced by comparing the plate crops.
   - Distance-only risk gave 25 false alarms. Replaced by the motion-based rules.

## 5. What's left (owner as split in the progress update)

| Due | Owner | Task | Notes |
|---|---|---|---|
| Dec 3 | Zongwang | Label 200 Varia frames (vehicle boxes) and score both detectors on them | The real bike-height test. Nothing done yet. |
| Dec 3 | Zongwang | 1080p vs 720p comparison; check the warning thresholds | Can reuse `outputs/final_*`. |
| Dec 3 | Deng | Run the pipeline on 50 unseen street/web photos (`run.py --images`) and build a failure-case table | Nothing done yet. |
| Dec 3 | Deng | OCR on UK Varia crops | Done informally: 9 of 12 exact (see README). Could add more clips. |
| Dec 6 | Both | IEEE report draft. Zongwang: Methods/Results (detection, distance, warning). Deng: Intro/Data/Plates/OCR | Numbers are in `README.md`. |
| Dec 8 | Both | Tag the code | |
| Dec 8–14 | Both | Final figures; one-command demo on a held-out folder | `run.py --images <folder>` already works. |

Optional improvements, if time allows:
- Train the vehicle detector longer: validation mAP was still rising at epoch 15.
- Allow old-format and private UK plates in `cyclevision/ocr.py` `clean_text`: M700DAJ is currently forced into MT00DAJ.
- Pad the vehicle crop before the plate search; some plates are cut off at the box edge.
- Get more daytime Varia clips with the radar overlay. The calibration rests on 70 pairs, and leave-one-clip-out gives 6.4–10.7 m/s error.
- Night: headlight-only cars are missed or their speed is overestimated. The demo is scoped to daylight.
- Optionally refresh the progress-update PDF with the final numbers.

## 6. How to resume

```bash
cd ~/Documents/5530/final_project
source .venv/bin/activate          # Python 3.14, torch cu126; use .venv/bin/python (no `python` on PATH)
pytest -q tests                    # 18 tests
python app.py                      # demo
python run.py --video data/varia/staines_1080p.mp4 --out outputs/test
python run.py --images some_folder/ --out outputs/photos   # for the 50-photo task
```

- Re-run the steps after training: run `scripts/run_all_training.sh`. It skips finished training because `train_local.py` resumes or skips based on `results.csv`. Logs go to `logs/`.
- Re-score the detectors: `python scripts/evaluate_all.py vehicles` and `python scripts/evaluate_all.py plates`.
- Re-check against the radar: `scripts/calibrate_focal_radar.py`, then `scripts/eval_closing_radar.py`. Delete `outputs/calib_cache` and `outputs/box_cache` after changing the detector or the box rules.
- Training run folders: `runs/bdd_v8s/` (vehicles, 3.3 h) and `runs/plates_v8n/` (plates, 2.2 h).
- Data folders:
  - `data/varia/`: the clips and their `*_overlay.csv` radar readings. Windsor has no radar car readings.
  - `data/kitti/`, `data/bdd_vehicles/`, `data/plates*/`, `data/ocr_eval/`.
