"""Compare OCR engines on hand-labelled plate crops.

Labels CSV: two columns, `file,text`. `file` is relative to --crops, and
`text` is the plate with no spaces, e.g. AB12CDE. Leave text empty for
unreadable crops; those are skipped. Make crops with --export, either from a
YOLO plate dataset split or from pipeline incident folders.

Usage:
    python scripts/eval_ocr.py --crops plate_crops --labels plate_text_labels.csv --engines easyocr paddle
    python scripts/eval_ocr.py --export outputs/*/incidents --crops plate_crops   # collect *_plate.jpg + blank CSV
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.metrics import ocr_scores  # noqa: E402


def export(srcs: list[str], crops: Path):
    """Copy every *_plate.jpg from pipeline incident folders into `crops` and write a blank labels CSV."""
    crops.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in srcs:
        for p in sorted(Path(s).rglob("*_plate.jpg")):
            name = f"{p.parent.parent.name}_{p.name}"
            shutil.copy(p, crops / name)
            rows.append({"file": name, "text": ""})
    with open(crops / "labels_TODO.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "text"])
        w.writeheader()
        w.writerows(rows)
    print(f"exported {len(rows)} crops to {crops}; fill in {crops/'labels_TODO.csv'}")


def main():
    """Score each OCR engine on the labelled crops and merge the results into ocr_comparison.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--engines", nargs="+", default=["easyocr"])
    ap.add_argument("--region", default="uk", help="'uk' applies AA00AAA position fixes; 'any' does not")
    ap.add_argument("--export", nargs="*")
    a = ap.parse_args()
    crops = Path(a.crops)
    if a.export:
        export(a.export, crops)
        return
    from cyclevision.ocr import PlateReader
    with open(a.labels) as f:
        items = [r for r in csv.DictReader(f) if r["text"].strip()]
    gt = [r["text"].strip().upper().replace(" ", "") for r in items]
    out_rows = []
    for eng in a.engines:
        reader = PlateReader(eng, region=a.region)
        pred = [reader.read(cv2.imread(str(crops / r["file"])))[0] for r in items]
        s = ocr_scores(pred, gt)
        s["engine"] = eng
        s["region"] = a.region
        out_rows.append(s)
        with open(crops / f"preds_{eng}_{a.region}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "gt", "pred"])
            w.writerows((r["file"], g, p) for r, g, p in zip(items, gt, pred))
        print(f"{eng:8s}  exact={s['exact_match']:.3f}  char_acc={s['char_accuracy']:.3f}  n={s['n']}")
    # merge with rows from other runs (engines may live in different venvs)
    path = crops / "ocr_comparison.csv"
    old = []
    if path.exists():
        with open(path) as f:
            old = [r for r in csv.DictReader(f)
                   if (r["engine"], r.get("region")) not in {(o["engine"], o["region"]) for o in out_rows}]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["engine", "region", "exact_match", "char_accuracy", "n"])
        w.writeheader()
        w.writerows(old + out_rows)


if __name__ == "__main__":
    main()
