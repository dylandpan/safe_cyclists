"""KITTI 3D Object labels -> CSV of 2D boxes, class and ground-truth distance.

The images are NOT needed (12 GB). Download only these two small files from
https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
(account required):
    data_object_label_2.zip   (~5 MB)
    data_object_calib.zip     (~25 MB)
and unzip both into data/kitti/ so that you have
    data/kitti/training/label_2/000000.txt ...
    data/kitti/training/calib/000000.txt ...

Usage:  python scripts/prepare_kitti.py --root data/kitti --out data/kitti_distance.csv
Distance = sqrt(x^2 + z^2) of the object centre in camera coordinates.
The split is 70/15/15 by image with a fixed seed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

CLASS_MAP = {"Car": "car", "Van": "car", "Truck": "truck", "Cyclist": "bicycle"}


def read_calib(p: Path):
    """Focal length and principal point (fx, cx, cy) of the left colour camera (P2) from a KITTI calib file."""
    for line in p.read_text().splitlines():
        if line.startswith("P2:"):
            P = np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)
            return P[0, 0], P[0, 2], P[1, 2]
    raise ValueError(p)


def main():
    """Convert KITTI labels to one CSV row per box with distance and a seeded 70/15/15 image split."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/kitti")
    ap.add_argument("--out", default="data/kitti_distance.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_trunc", type=float, default=0.3)
    ap.add_argument("--max_occl", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root) / "training"
    labels = sorted((root / "label_2").glob("*.txt"))
    if not labels:
        raise SystemExit(f"no labels under {root/'label_2'}; see docstring for download")
    rng = np.random.default_rng(a.seed)
    ids = [p.stem for p in labels]
    perm = rng.permutation(len(ids))
    n_tr, n_va = int(0.70 * len(ids)), int(0.15 * len(ids))
    split = {}
    for k, i in enumerate(perm):
        split[ids[i]] = "train" if k < n_tr else "val" if k < n_tr + n_va else "test"
    rows = []
    for p in labels:
        f, cx, cy = read_calib(root / "calib" / p.name)
        for line in p.read_text().splitlines():
            v = line.split()
            if v[0] not in CLASS_MAP:
                continue
            trunc, occl = float(v[1]), int(v[2])
            if trunc > a.max_trunc or occl > a.max_occl:
                continue
            x1, y1, x2, y2 = map(float, v[4:8])
            if y2 - y1 < 10:
                continue
            X, Y, Z = map(float, v[11:14])
            rows.append({"image": p.stem, "split": split[p.stem], "cls": CLASS_MAP[v[0]],
                         "kitti_cls": v[0], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "trunc": trunc, "occl": occl, "f": f, "cx": cx, "cy": cy,
                         "dist": float(np.hypot(X, Z))})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import collections
    c = collections.Counter((r["split"], r["cls"]) for r in rows)
    print(f"wrote {len(rows)} boxes from {len(ids)} images -> {a.out}")
    for s in ("train", "val", "test"):
        print(s, {k[1]: n for k, n in c.items() if k[0] == s})


if __name__ == "__main__":
    main()
