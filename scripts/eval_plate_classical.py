"""Plate-detection AP@0.5 for the classical baseline (and optionally a YOLO model)
on a YOLO-format split, plus a grid of example detections.

Usage:
  python scripts/eval_plate_classical.py --data data/plates --split test [--yolo models/plate_yolov8n.pt] --out outputs/plates
(scripts/evaluate_all.py plates runs this for both the full and the de-duplicated split.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.metrics import average_precision  # noqa: E402
from cyclevision.plates import classical_plates  # noqa: E402


def load_gt(lab: Path, w: int, h: int):
    """Ground-truth plate boxes (pixels, x1 y1 x2 y2) from a YOLO label file."""
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            _, xc, yc, bw, bh = map(float, line.split()[:5])
            out.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
    return out


def main():
    """Score the classical detector (and optionally YOLO) with AP@0.5 and save an example grid."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--yolo", default=None)
    ap.add_argument("--out", default="plate_eval")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.data)
    imgs = sorted((root / "images" / a.split).iterdir())
    if a.limit:
        imgs = imgs[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo)
    gts, pc, py = {}, {}, {}
    examples = []
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts[p.stem] = load_gt(root / "labels" / a.split / (p.stem + ".txt"), w, h)
        pc[p.stem] = [(b, s) for b, s in classical_plates(img)]
        if model is not None:
            r = model.predict(img, conf=0.01, verbose=False)[0]
            py[p.stem] = [(tuple(b), float(s)) for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        if len(examples) < 10 and gts[p.stem]:
            examples.append((p, img))
        if i % 500 == 0:
            print(f"{i}/{len(imgs)}")
    res = {"classical": average_precision(pc, gts)}
    if model is not None:
        res["yolov8n"] = average_precision(py, gts)
    print(json.dumps(res, indent=2))
    (out / "plate_ap.json").write_text(json.dumps(res, indent=2))

    # example grid: green = GT, red = classical, blue = YOLO
    tiles = []
    for p, img in examples:
        vis = img.copy()
        for b in gts[p.stem]:
            cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), 2)
        for b, s in pc[p.stem][:1]:
            cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2)
        if model is not None and py[p.stem]:
            b, s = max(py[p.stem], key=lambda t: t[1])
            cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (255, 0, 0), 2)
        tiles.append(cv2.resize(vis, (320, 320)))
    if tiles:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        cv2.imwrite(str(out / "plate_examples.jpg"), grid)
        print("saved", out / "plate_examples.jpg")


if __name__ == "__main__":
    main()
