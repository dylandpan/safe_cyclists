"""BDD100K (labelled official 10K val set) -> 5-class YOLO vehicle dataset, 16:9.

The official 70K train labels need an account and their download failed for us,
so we use the labelled official 10K val images, mirrored publicly as a FiftyOne
export at huggingface.co/datasets/dgural/bdd100k, and re-split them 6K train /
1K val / 3K test (seed 0). Images are resized to 640x360, keeping the 16:9
ratio shared by BDD100K and the Garmin Varia.

Writes to --out: images/ and labels/ per split, bdd_vehicles.yaml, counts.csv,
and coco_ids/ + bdd_test_cocoids.yaml (the test split labelled with COCO class
ids, so the COCO-pretrained baseline can be scored on the same images).

Download first:  python scripts/download_data.py bdd
Usage:           python scripts/prepare_bdd.py --src data/bdd100k_val_fo --out data/bdd_vehicles
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.config import COCO_TO_VEHICLE, VEHICLE_CLASSES  # noqa: E402

CLASSES = VEHICLE_CLASSES
COCO_IDS = {name: cid for cid, name in COCO_TO_VEHICLE.items()}
COCO80 = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
          "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella "
          "handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
          "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange "
          "broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop "
          "mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors "
          "teddy_bear hair_drier toothbrush").split()
OUT_W, OUT_H = 640, 360  # half of BDD's 1280x720: still 16:9

ALIASES = {"motor": "motorcycle", "bike": "bicycle"}  # BDD's older label names


def det_field(sample: dict):
    """The detection list of one FiftyOne sample (the field name varies between exports)."""
    for k, v in sample.items():
        if isinstance(v, dict) and v.get("_cls") == "Detections":
            return v.get("detections", [])
    return []


def main():
    """Re-split, convert labels, resize images and write the dataset YAMLs and counts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/bdd100k_val_fo")
    ap.add_argument("--out", default="data/bdd_vehicles")
    ap.add_argument("--split", default="6000,1000,3000")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    samples = json.loads((src / "samples.json").read_text())["samples"]
    samples = [s for s in samples if (src / s["filepath"]).exists()]
    samples.sort(key=lambda s: s["filepath"])
    random.Random(a.seed).shuffle(samples)
    n_tr, n_va, n_te = map(int, a.split.split(","))
    splits = {"train": samples[:n_tr], "val": samples[n_tr:n_tr + n_va], "test": samples[n_tr + n_va:n_tr + n_va + n_te]}
    counts, img_counts = collections.Counter(), collections.Counter()
    labels_seen = collections.Counter()
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        jobs = []
        for s in items:
            rows = []
            for d in det_field(s):
                lab = ALIASES.get(d["label"], d["label"])
                labels_seen[lab] += 1
                if lab not in CLASSES:
                    continue
                x, y, w, h = d["bounding_box"]  # normalised, top-left origin
                if w * 1280 < 2 or h * 720 < 2:
                    continue
                rows.append((CLASSES.index(lab), x + w / 2, y + h / 2, w, h))
                counts[(split, lab)] += 1
            p = src / s["filepath"]
            (out / "labels" / split / f"{p.stem}.txt").write_text(
                "".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in rows))
            img_counts[split] += 1
            jobs.append((p, out / "images" / split / p.name))

        def work(job):
            """Resize one image to 640x360 (skipped if already done)."""
            s, d = job
            if not d.exists():
                img = cv2.imread(str(s))
                cv2.imwrite(str(d), cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(work, jobs))
        print(f"{split}: {len(jobs)} images")
    print("labels in source:", dict(labels_seen.most_common()))

    coco = out / "coco_ids"
    (coco / "labels" / "test").mkdir(parents=True, exist_ok=True)
    link = coco / "images" / "test"
    # real files (hard links), not a directory symlink: ultralytics resolves the
    # dataset dir, which would follow the symlink and read the 5-class labels instead
    link.mkdir(parents=True, exist_ok=True)
    for p in (out / "images" / "test").iterdir():
        d = link / p.name
        if not d.exists():
            try:
                os.link(p.resolve(), d)
            except OSError:
                shutil.copy(p, d)
    for p in (out / "labels" / "test").glob("*.txt"):
        (coco / "labels" / "test" / p.name).write_text("".join(
            " ".join([str(COCO_IDS[CLASSES[int(l.split()[0])]])] + l.split()[1:]) + "\n"
            for l in p.read_text().splitlines()))
    out_abs = out.resolve()
    (out / "bdd_vehicles.yaml").write_text(
        f"path: {out_abs}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (out / "bdd_test_cocoids.yaml").write_text(
        f"path: {coco.resolve()}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(COCO80)))
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "images"] + CLASSES)
        for s in splits:
            w.writerow([s, img_counts[s]] + [counts[(s, c)] for c in CLASSES])
    print((out / "counts.csv").read_text())


if __name__ == "__main__":
    main()
