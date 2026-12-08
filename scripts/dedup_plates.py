"""Build a de-duplicated ("clean") plate test split.

The plate dataset is largely frames from a few fixed garage cameras, so the same
vehicle shows up in train and test (consecutive frames, augmented copies). A
whole-image hash is the wrong tool here: different motorbikes in the same garage
scene hash almost identically. Identity lives in the plate itself, so we compare
plate crops instead. Each ground-truth plate is resized to 64x32 grayscale and
normalised, and a test image counts as "possibly seen" if its plate's normalised
cross-correlation with any training plate is >= --thr. At 0.80 this removes
same-vehicle repeats (checked visually; >= 0.9 is always the same vehicle) at the
cost of also dropping some look-alikes, so it is conservative.

Usage: python scripts/dedup_plates.py --data data/plates --thr 0.80
Writes data/plates_clean/ (images symlinked) + plates_clean.yaml.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def plate_vectors(root: Path, split: str):
    """For each image in a split, the first ground-truth plate as a zero-mean, unit-norm 64x32 grey vector (None if no plate)."""
    names, vecs = [], []
    for p in sorted((root / "images" / split).iterdir()):
        lines = (root / "labels" / split / (p.stem + ".txt")).read_text().split("\n")
        v = None
        if lines and len(lines[0].split()) >= 5:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape
            _, xc, yc, bw, bh = map(float, lines[0].split()[:5])
            c = img[max(0, int((yc - bh / 2) * h)):int((yc + bh / 2) * h),
                    max(0, int((xc - bw / 2) * w)):int((xc + bw / 2) * w)]
            if c.size:
                v = cv2.resize(c, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                v -= v.mean()
                v /= np.linalg.norm(v) + 1e-6
        names.append(p)
        vecs.append(v)
    return names, vecs


def main():
    """Flag test images whose plate matches a training plate (NCC >= thr) and write the clean split."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/plates")
    ap.add_argument("--out", default="data/plates_clean")
    ap.add_argument("--thr", type=float, default=0.80)
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    _, vtr = plate_vectors(root, "train")
    tr = np.stack([v for v in vtr if v is not None])
    nte, vte = plate_vectors(root, "test")
    clean = []
    for p, v in zip(nte, vte):
        if v is None or float((tr @ v).max()) < a.thr:  # images without plates are kept
            clean.append(p)
    print(f"test images: {len(nte)}, possibly seen in train: {len(nte) - len(clean)} "
          f"({100 * (len(nte) - len(clean)) / len(nte):.0f}%), clean: {len(clean)}")
    for sub in ("images", "labels"):
        (out / sub / "test").mkdir(parents=True, exist_ok=True)
    for p in clean:
        d = out / "images" / "test" / p.name
        if not d.exists():
            d.symlink_to(p.resolve())
        lab = root / "labels" / "test" / (p.stem + ".txt")
        (out / "labels" / "test" / lab.name).write_text(lab.read_text())
    (out / "plates_clean.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: plate\n")


if __name__ == "__main__":
    main()
