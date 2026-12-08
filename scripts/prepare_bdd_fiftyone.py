"""BDD100K official val split (FiftyOne export on Hugging Face) -> YOLO vehicle dataset.

The official BDD100K *train* labels need an account, so this is the fallback
we used: the labelled official 10K val images, mirrored publicly (BSD) at
huggingface.co/datasets/dgural/bdd100k, re-split 6K train / 1K val / 3K test
with seed 0. Images are resized to 640x360, keeping the 16:9 BDD/Varia ratio.
The output layout matches scripts/prepare_bdd.py: bdd_vehicles.yaml,
bdd_test_cocoids.yaml (COCO-id labels for the pretrained baseline) and counts.csv.

Download:
  python -c "from huggingface_hub import snapshot_download as s; s('dgural/bdd100k', repo_type='dataset', local_dir='data/bdd100k_val_fo', allow_patterns=['data/*','samples.json'])"
Usage:
  python scripts/prepare_bdd_fiftyone.py --src data/bdd100k_val_fo --out data/bdd_vehicles
"""
from __future__ import annotations

import argparse
import shutil
import os
import collections
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from prepare_bdd import CLASSES, COCO80, COCO_IDS, OUT_H, OUT_W

ALIASES = {"motor": "motorcycle", "bike": "bicycle"}  # BDD's older label names


def det_field(sample: dict):
    for k, v in sample.items():
        if isinstance(v, dict) and v.get("_cls") == "Detections":
            return v.get("detections", [])
    return []


def main():
    ap = argparse.ArgumentParser()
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
