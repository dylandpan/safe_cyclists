"""Small evaluation helpers: AP@IoU for single-class boxes and OCR scores."""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def average_precision(preds: dict, gts: dict, iou_thr: float = 0.5) -> dict:
    """VOC-style all-point AP for one class.

    preds: {image_id: [(box, score), ...]};  gts: {image_id: [box, ...]}
    """
    n_gt = sum(len(v) for v in gts.values())
    flat = [(s, img, b) for img, lst in preds.items() for b, s in lst]
    flat.sort(key=lambda t: -t[0])
    used = {img: np.zeros(len(v), bool) for img, v in gts.items()}
    tp = np.zeros(len(flat))
    for k, (s, img, b) in enumerate(flat):
        g = gts.get(img, [])
        if not g:
            continue
        ious = [iou(b, gb) for gb in g]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not used[img][j]:
            tp[k] = 1
            used[img][j] = True
    fp = 1 - tp
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "n_gt": n_gt, "n_pred": len(flat),
            "recall": float(rec[-1]) if len(rec) else 0.0,
            "precision": float(prec[-1]) if len(prec) else 0.0}


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insertions, deletions, substitutions) between two strings."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_scores(pred: list[str], gt: list[str]) -> dict:
    """Exact-match rate and mean character accuracy (1 - edit distance / length of truth, floored at 0)."""
    exact = np.mean([p == g for p, g in zip(pred, gt)]) if gt else 0.0
    char = np.mean([1 - levenshtein(p, g) / max(len(g), 1) for p, g in zip(pred, gt)]) if gt else 0.0
    return {"exact_match": float(exact), "char_accuracy": float(max(char, 0.0)), "n": len(gt)}
