"""Generates the Colab notebooks (keeps them diff-friendly as plain Python).

    python notebooks/make_notebooks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells):
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}}}


SETUP = r'''
# Runtime -> Change runtime type -> T4 GPU
from google.colab import drive
drive.mount('/content/drive')
import os, sys, subprocess
PROJ = '/content/drive/MyDrive/cv_final'          # <- upload the project folder here (cyclevision/, scripts/)
os.makedirs(PROJ, exist_ok=True)
sys.path.insert(0, PROJ)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install ultralytics lap
'''

VEHICLE = [
    ("markdown", r'''
# 01 · Vehicle detector: YOLOv8s fine-tuned on BDD100K (Colab T4)

**Trimmed plan:** 10K BDD100K training images, 20 epochs, imgsz 640. Official val split → 5K val / 5K test.
Baseline = COCO-pretrained YOLOv8s (not fine-tuned) evaluated on the same 5K test images.

**Aspect ratio.** BDD100K frames are 1280×720, the same 16:9 as the Garmin Varia. The prep script resizes them to 640×360, which keeps 16:9.
Validation and inference use ultralytics' rectangular letterbox (`rect=True`), so the network sees 640×384, not a padded 640×640 square.
Training uses the default mosaic augmentation, which stitches crops of several images together. It is not tied to one aspect ratio, and it gives better accuracy than rect training.

**Before running:** register at the BDD100K site and download to `MyDrive/cv_final/bdd100k/`:
* `bdd100k_images_100k.zip` **or** `100k_images_train.zip` + `100k_images_val.zip`
* `bdd100k_det_20_labels_trainval.zip`

Also copy the project's `cyclevision/` and `scripts/` folders to `MyDrive/cv_final/`.

Checkpoints are saved to Drive after every epoch. If Colab disconnects, re-run everything and the training cell resumes.
'''),
    ("code", SETUP),
    ("code", r'''
import glob
BDD = f'{PROJ}/bdd100k'
img_zips = sorted(glob.glob(f'{BDD}/*images*.zip'))
lab_zip = glob.glob(f'{BDD}/*det_20_labels*.zip')[0]
print(img_zips, lab_zip)
# extract to the Colab local SSD (much faster than training from Drive). ~10 min.
!python {PROJ}/scripts/prepare_bdd.py --images_zip {' '.join(img_zips)} --labels_zip {lab_zip} --out /content/bdd_vehicles --n_train 10000
!mkdir -p {PROJ}/results && cp /content/bdd_vehicles/counts.csv {PROJ}/results/bdd_counts.csv
'''),
    ("markdown", "## Baseline: COCO-pretrained YOLOv8s (no fine-tuning) on the 5K test split"),
    ("code", r'''
from ultralytics import YOLO
import pandas as pd
base = YOLO('yolov8s.pt')
mb = base.val(data='/content/bdd_vehicles/bdd_test_cocoids.yaml', split='test', imgsz=640, rect=True,
              batch=32, project=f'{PROJ}/runs', name='baseline_coco', exist_ok=True)
coco2ours = {2: 'car', 7: 'truck', 5: 'bus', 3: 'motorcycle', 1: 'bicycle'}
base_rows = {coco2ours[c]: mb.box.ap50[i] for i, c in enumerate(mb.box.ap_class_index) if c in coco2ours}
base_rows['all'] = mb.box.map50
print(base_rows)
'''),
    ("markdown", "## Fine-tune (resumes automatically from Drive)"),
    ("code", r'''
RUN = f'{PROJ}/runs/bdd_v8s'
last = f'{RUN}/weights/last.pt'
if os.path.exists(last):
    try:
        YOLO(last).train(resume=True)
    except Exception as e:  # raised if the run already finished
        print('not resuming:', e)
else:
    model = YOLO('yolov8s.pt')
    model.train(data='/content/bdd_vehicles/bdd_vehicles.yaml', epochs=20, imgsz=640, batch=32,
                workers=2, cos_lr=True, close_mosaic=3, patience=50, seed=0,
                project=f'{PROJ}/runs', name='bdd_v8s', exist_ok=True, save_period=1, plots=True)
'''),
    ("markdown", "## Evaluate fine-tuned vs baseline on the test split"),
    ("code", r'''
best = YOLO(f'{RUN}/weights/best.pt')
mf = best.val(data='/content/bdd_vehicles/bdd_vehicles.yaml', split='test', imgsz=640, rect=True, batch=32,
              project=f'{PROJ}/runs', name='finetuned_test', exist_ok=True)
names = best.names
ft_rows = {names[c]: mf.box.ap50[i] for i, c in enumerate(mf.box.ap_class_index)}
ft_rows['all'] = mf.box.map50
tab = pd.DataFrame({'COCO YOLOv8s (baseline)': base_rows, 'BDD fine-tuned YOLOv8s': ft_rows}).round(3)
tab['gain'] = (tab.iloc[:, 1] - tab.iloc[:, 0]).round(3)
tab.to_csv(f'{PROJ}/results/vehicle_map50.csv'); display(tab)
import shutil; os.makedirs(f'{PROJ}/models', exist_ok=True)
shutil.copy(f'{RUN}/weights/best.pt', f'{PROJ}/models/vehicle_yolov8s_bdd.pt')
print('-> download MyDrive/cv_final/models/vehicle_yolov8s_bdd.pt into the local models/ folder')
'''),
    ("code", r'''
# training curves for the report
from IPython.display import Image, display
for f in ['results.png', 'confusion_matrix_normalized.png', 'PR_curve.png']:
    p = f'{RUN}/{f}'
    if os.path.exists(p): display(Image(p, width=900))
'''),
    ("code", r'''
# 16:9 sanity check on a Varia frame (upload one of the Varia videos to MyDrive/cv_final/varia/ first)
import cv2, glob
vids = glob.glob(f'{PROJ}/varia/*.mp4')
if vids:
    cap = cv2.VideoCapture(vids[0]); cap.set(1, 450); ok, fr = cap.read()
    r = best.predict(fr, imgsz=640, conf=0.3, verbose=False)[0]
    print('frame', r.orig_shape, '-> letterboxed to 384x640 (16:9) for the network')
    display(Image(data=cv2.imencode('.jpg', r.plot())[1].tobytes(), width=900))
'''),
]

PLATES = [
    ("markdown", r'''
# 02 · Plate detector: YOLOv8n vs classical baseline, and OCR comparison (Colab T4)

* Dataset: Roboflow Universe **License Plate Recognition**, about 10K images, YOLOv8 export. Get a free API key at roboflow.com → Settings → API.
* Pooled, then re-split 70/15/15 with seed 0 (`scripts/prepare_plates.py`).
* **Trimmed plan:** YOLOv8n, 30 epochs, imgsz 512 (about 1 h on a T4).
* Baseline: classical pipeline (bilateral filter → Canny → contours with 2:1–5.5:1 aspect ratio), from `cyclevision/plates.py`.
* OCR: EasyOCR vs PaddleOCR on hand-labelled crops. The UK postprocessing fixes letters and digits by position.
'''),
    ("code", SETUP + "\n!pip -q install roboflow easyocr\n"),
    ("code", r'''
from getpass import getpass
from roboflow import Roboflow
rf = Roboflow(api_key=getpass('Roboflow API key: '))
# If the version number changes on Roboflow Universe, update it here.
proj = rf.workspace('roboflow-universe-projects').project('license-plate-recognition-rxg4e')
ds = proj.version(4).download('yolov8', location='/content/rf_plates')
!python {PROJ}/scripts/prepare_plates.py --src /content/rf_plates --out /content/plates
'''),
    ("code", r'''
from ultralytics import YOLO
RUN = f'{PROJ}/runs/plates_v8n'
last = f'{RUN}/weights/last.pt'
if os.path.exists(last):
    try:
        YOLO(last).train(resume=True)
    except Exception as e:  # raised if the run already finished
        print('not resuming:', e)
else:
    YOLO('yolov8n.pt').train(data='/content/plates/plates.yaml', epochs=30, imgsz=512, batch=64, workers=2,
                             project=f'{PROJ}/runs', name='plates_v8n', exist_ok=True, save_period=1, seed=0)
'''),
    ("code", r'''
# AP@0.5 on the test split: YOLOv8n (ultralytics val) and both methods with the same AP code
best = YOLO(f'{RUN}/weights/best.pt')
m = best.val(data='/content/plates/plates.yaml', split='test', imgsz=512, project=f'{PROJ}/runs', name='plates_test', exist_ok=True)
print('YOLOv8n test mAP@0.5 (ultralytics):', m.box.map50)
!python {PROJ}/scripts/eval_plate_classical.py --data /content/plates --split test --yolo {RUN}/weights/best.pt --out {PROJ}/results/plates
import shutil; os.makedirs(f'{PROJ}/models', exist_ok=True)
shutil.copy(f'{RUN}/weights/best.pt', f'{PROJ}/models/plate_yolov8n.pt')
from IPython.display import Image, display
display(Image(f'{PROJ}/results/plates/plate_examples.jpg', width=1000))
print('green = GT, red = classical, blue = YOLOv8n.  -> download models/plate_yolov8n.pt')
'''),
    ("markdown", r'''
## OCR comparison
1. The next cell exports 300 test-split plate crops plus a blank `labels_TODO.csv` to Drive.
2. Fill in the `text` column (no spaces, leave blank if unreadable) and save it as `plate_text_labels.csv`.
3. Run the scoring cell. PaddleOCR is pinned to the 2.x API used in `cyclevision/ocr.py`.

The Roboflow images are from many countries, so score with `--region any` (no UK position fixes).
For the Varia (UK) crops, export them with `scripts/eval_ocr.py --export outputs/*/incidents` and score with `--region uk`.
'''),
    ("code", r'''
import cv2, glob, csv
crops = f'{PROJ}/plate_crops'; os.makedirs(crops, exist_ok=True)
rows = []
for p in sorted(glob.glob('/content/plates/images/test/*'))[:600]:
    lab = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    img = cv2.imread(p); h, w = img.shape[:2]
    for k, line in enumerate(open(lab).read().split('\n')):
        if not line.strip(): continue
        _, xc, yc, bw, bh = map(float, line.split()[:5])
        x1, y1, x2, y2 = int((xc-bw/2)*w), int((yc-bh/2)*h), int((xc+bw/2)*w), int((yc+bh/2)*h)
        c = img[max(0,y1):y2, max(0,x1):x2]
        if c.size == 0 or c.shape[1] < 40: continue
        name = os.path.basename(p).rsplit('.', 1)[0] + f'_{k}.jpg'
        cv2.imwrite(f'{crops}/{name}', c); rows.append({'file': name, 'text': ''})
    if len(rows) >= 300: break
with open(f'{crops}/labels_TODO.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=['file', 'text']); wr.writeheader(); wr.writerows(rows)
print(len(rows), 'crops ->', crops)
'''),
    ("code", r'''
# after filling plate_text_labels.csv
!pip -q install "paddlepaddle==2.6.2" "paddleocr==2.8.1"
!python {PROJ}/scripts/eval_ocr.py --crops {PROJ}/plate_crops --labels {PROJ}/plate_crops/plate_text_labels.csv --engines easyocr paddle --region any
'''),
]

DEMO = [
    ("markdown", r'''
# 03 · Run the full demo on Colab (optional)
Use this if the local machine is too slow. It starts the Gradio app with a public link. Upload a video, run it, and watch the result.
Put the project folder (with `models/`) in `MyDrive/cv_final/`.
'''),
    ("code", SETUP + "\n!pip -q install easyocr gradio imageio-ffmpeg scikit-learn joblib\n%cd {PROJ}\n"),
    ("code", "!python app.py --share\n"),
]

for name, cells in [("01_train_vehicle_detector.ipynb", VEHICLE), ("02_train_plate_detector_and_ocr.ipynb", PLATES),
                    ("03_demo_colab.ipynb", DEMO)]:
    (HERE / name).write_text(json.dumps(nb(cells), indent=1))
    print("wrote", HERE / name)
