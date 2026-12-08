"""Roboflow License Plate Recognition (YOLOv8 export) -> 70/15/15 re-split.

Roboflow ships its own train/valid/test folders. Following the proposal, we
pool them all and re-split 70/15/15 with a fixed seed. All classes are mapped
to 0 = plate. Images are symlinked, not copied.

Usage:  python prepare_plates.py --src /content/License-Plate-Recognition-4 --out /content/plates
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def coco_pairs(src: Path, out: Path) -> list:
    """Convert every */_annotations.coco.json under src to YOLO txt files.
    Category 0 in Roboflow COCO exports is the parent 'supercategory'; every
    real category is mapped to class 0 = plate."""
    import json
    pairs = []
    lab_dir = out / "_coco_labels"
    for ann in sorted(src.rglob("_annotations.coco.json")):
        d = json.loads(ann.read_text())
        boxes = {}
        for a in d["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
        lab_dir.mkdir(parents=True, exist_ok=True)
        for im in d["images"]:
            w, h = im["width"], im["height"]
            lines = [f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n"
                     for x, y, bw, bh in boxes.get(im["id"], []) if bw > 1 and bh > 1]
            lab = lab_dir / (ann.parent.name + "__" + Path(im["file_name"]).stem + ".txt")
            lab.write_text("".join(lines))
            pairs.append((ann.parent / im["file_name"], lab))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="/content/plates")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    pairs = coco_pairs(src, out)  # Roboflow COCO export (e.g. the Hugging Face mirror)
    for img in ([] if pairs else src.rglob("*")):
        if img.suffix.lower() in EXTS and img.parent.name == "images":
            lab = img.parent.parent / "labels" / (img.stem + ".txt")
            pairs.append((img, lab if lab.exists() else None))
    pairs.sort()
    random.Random(a.seed).shuffle(pairs)
    n = len(pairs)
    cut = {"train": (0, int(0.7 * n)), "val": (int(0.7 * n), int(0.85 * n)), "test": (int(0.85 * n), n)}
    for split, (lo, hi) in cut.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        nb = 0
        for img, lab in pairs[lo:hi]:
            dst = out / "images" / split / img.name
            if not dst.exists():
                dst.symlink_to(img.resolve())
            lines = []
            if lab is not None:
                for line in lab.read_text().splitlines():
                    v = line.split()
                    if len(v) == 5:  # boxes only (skip polygons)
                        lines.append("0 " + " ".join(v[1:]) + "\n")
            nb += len(lines)
            (out / "labels" / split / (img.stem + ".txt")).write_text("".join(lines))
        print(f"{split}: {hi - lo} images, {nb} plates")
    (out / "plates.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\n")
    print("wrote", out / "plates.yaml")


if __name__ == "__main__":
    main()
