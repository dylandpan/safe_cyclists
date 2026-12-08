"""Licence-plate dataset (Roboflow COCO export) -> single-class YOLO dataset, 70/15/15 split.

Source: the Hugging Face mirror keremberke/license-plate-object-detection of a
Roboflow plate set (CC BY 4.0, 8,823 images). Roboflow ships its own
train/valid/test folders; following our proposal we pool all of them and
re-split 70/15/15 with a fixed seed. Every category becomes class 0 = plate.
Images are symlinked, not copied.

Download first:  python scripts/download_data.py plates
Usage:           python scripts/prepare_plates.py --src data/plates_hf/raw --out data/plates
Then run scripts/dedup_plates.py to build the de-duplicated test split.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def coco_pairs(src: Path, out: Path) -> list[tuple[Path, Path]]:
    """Convert every */_annotations.coco.json under `src` into YOLO txt files.

    Returns (image path, label path) pairs. Category 0 in Roboflow COCO exports is the
    parent "supercategory"; every real category is mapped to class 0 = plate.
    """
    pairs = []
    lab_dir = out / "_coco_labels"
    lab_dir.mkdir(parents=True, exist_ok=True)
    for ann in sorted(src.rglob("_annotations.coco.json")):
        d = json.loads(ann.read_text())
        boxes = {}
        for a in d["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
        for im in d["images"]:
            w, h = im["width"], im["height"]
            lines = [f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n"
                     for x, y, bw, bh in boxes.get(im["id"], []) if bw > 1 and bh > 1]
            # prefix with the source split: file names are only unique within a split
            lab = lab_dir / (ann.parent.name + "__" + Path(im["file_name"]).stem + ".txt")
            lab.write_text("".join(lines))
            pairs.append((ann.parent / im["file_name"], lab))
    return pairs


def main():
    """Pool, shuffle (seeded) and split the plate images, then write plates.yaml."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/plates_hf/raw")
    ap.add_argument("--out", default="data/plates")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    pairs = coco_pairs(src, out)
    if not pairs:
        raise SystemExit(f"no _annotations.coco.json found under {src}")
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
            text = lab.read_text()
            nb += text.count("\n")
            (out / "labels" / split / (img.stem + ".txt")).write_text(text)
        print(f"{split}: {hi - lo} images, {nb} plates")
    (out / "plates.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\n")
    print("wrote", out / "plates.yaml")


if __name__ == "__main__":
    main()
