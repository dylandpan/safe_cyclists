"""BDD100K -> YOLO vehicle dataset (5 classes), extracted straight from the zips.

Inputs (from the official BDD100K download page, after registering):
  * images: either bdd100k_images_100k.zip, or 100k_images_train.zip + 100k_images_val.zip
  * labels: bdd100k_det_20_labels_trainval.zip (det_train.json / det_val.json)

What it does:
  1. keeps car, truck, bus, motorcycle, bicycle boxes
  2. samples --n_train training images (default 10K, seed 0) that contain a vehicle
  3. splits the official 10K val into 5K val / 5K test (seed 0)
  4. extracts only those images and resizes them to 640x360. That is still
     16:9, the Varia/BDD ratio, and it makes Colab's 2-CPU dataloader about
     4x faster. YOLO labels are normalized, so they don't change.
  5. writes bdd_vehicles.yaml, a COCO-id label copy of the test split (for the
     COCO-pretrained baseline), and counts.csv (images and boxes per split/class)

Usage:
  python prepare_bdd.py --images_zip /content/drive/MyDrive/cv_final/bdd100k/100k_images_train.zip \
      /content/drive/MyDrive/cv_final/bdd100k/100k_images_val.zip \
      --labels_zip /content/drive/MyDrive/cv_final/bdd100k/bdd100k_det_20_labels_trainval.zip \
      --out /content/bdd_vehicles
"""
from __future__ import annotations

import argparse
import shutil
import os
import collections
import csv
import io
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
COCO_IDS = {"car": 2, "truck": 7, "bus": 5, "motorcycle": 3, "bicycle": 1}
COCO80 = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
          "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella "
          "handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
          "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange "
          "broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop "
          "mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors "
          "teddy_bear hair_drier toothbrush").split()
assert len(COCO80) == 80
W0, H0 = 1280, 720
OUT_W, OUT_H = 640, 360


def load_labels(labels_zip: str) -> dict[str, list]:
    out = {}
    with zipfile.ZipFile(labels_zip) as z:
        for name in z.namelist():
            base = Path(name).name
            if base in ("det_train.json", "det_val.json"):
                split = "train" if "train" in base else "val"
                print("reading", name)
                out[split] = json.loads(z.read(name))
    if set(out) != {"train", "val"}:
        raise SystemExit(f"det_train.json / det_val.json not found in {labels_zip}")
    return out


def to_yolo(entry) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for lab in entry.get("labels") or []:
        c = lab.get("category")
        if c not in CLASSES or "box2d" not in lab:
            continue
        b = lab["box2d"]
        x1, y1, x2, y2 = max(0, b["x1"]), max(0, b["y1"]), min(W0, b["x2"]), min(H0, b["y2"])
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        rows.append((CLASSES.index(c), (x1 + x2) / 2 / W0, (y1 + y2) / 2 / H0, (x2 - x1) / W0, (y2 - y1) / H0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_zip", nargs="+", required=True)
    ap.add_argument("--labels_zip", required=True)
    ap.add_argument("--out", default="/content/bdd_vehicles")
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_resize", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    rnd = random.Random(a.seed)

    labels = load_labels(a.labels_zip)
    train = [e for e in labels["train"] if to_yolo(e)]
    rnd.shuffle(train)
    train = train[:a.n_train]
    val_all = list(labels["val"])
    rnd.shuffle(val_all)
    half = len(val_all) // 2
    splits = {"train": train, "val": val_all[:half], "test": val_all[half:]}

    # index image members across the given zips by basename
    members = {}
    zips = [zipfile.ZipFile(p) for p in a.images_zip]
    for z in zips:
        for info in z.infolist():
            if info.filename.endswith(".jpg"):
                sub = "train" if "/train/" in info.filename else "val" if "/val/" in info.filename else "test"
                members[(sub, Path(info.filename).name)] = (z, info)
    print(f"indexed {len(members)} images in {len(zips)} zip(s)")

    counts = collections.Counter()
    img_counts = collections.Counter()
    for split, entries in splits.items():
        src_sub = "train" if split == "train" else "val"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        jobs = []
        for e in entries:
            key = (src_sub, e["name"])
            if key not in members:
                continue
            rows = to_yolo(e)
            stem = Path(e["name"]).stem
            with open(out / "labels" / split / f"{stem}.txt", "w") as f:
                f.writelines(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows)
            for r in rows:
                counts[(split, CLASSES[r[0]])] += 1
            img_counts[split] += 1
            jobs.append((key, out / "images" / split / e["name"]))

        def work(job):
            (key, dst) = job
            if dst.exists():
                return
            z, info = members[key]
            data = z.read(info)  # ZipFile.read is thread-safe for reading members
            if a.no_resize:
                dst.write_bytes(data)
                return
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

        with ThreadPoolExecutor(8) as ex:
            for i, _ in enumerate(ex.map(work, jobs)):
                if i % 2000 == 0:
                    print(f"  {split}: {i}/{len(jobs)}")
        print(f"{split}: {len(jobs)} images")

    # COCO-id copy of the test split (images hard-linked) for the pretrained baseline
    coco = out / "coco_ids"
    (coco / "labels" / "test").mkdir(parents=True, exist_ok=True)
    img_link = coco / "images" / "test"
    # real files (hard links), not a directory symlink: ultralytics resolves the
    # dataset dir, which would follow the symimg_link and read the 5-class labels instead
    img_link.mkdir(parents=True, exist_ok=True)
    for p in (out / "images" / "test").iterdir():
        d = img_link / p.name
        if not d.exists():
            try:
                os.img_link(p.resolve(), d)
            except OSError:
                shutil.copy(p, d)
    for p in (out / "labels" / "test").glob("*.txt"):
        lines = []
        for line in p.read_text().splitlines():
            c, *rest = line.split()
            lines.append(" ".join([str(COCO_IDS[CLASSES[int(c)]])] + rest) + "\n")
        (coco / "labels" / "test" / p.name).write_text("".join(lines))

    (out / "bdd_vehicles.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    # all 80 COCO names so nc matches the pretrained model
    coco_names = COCO80
    (out / "bdd_test_cocoids.yaml").write_text(
        f"path: {coco}\ntrain: images/test\nval: images/test\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(coco_names)))

    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "images"] + CLASSES)
        for s in splits:
            w.writerow([s, img_counts[s]] + [counts[(s, c)] for c in CLASSES])
    print(open(out / "counts.csv").read())


if __name__ == "__main__":
    main()
