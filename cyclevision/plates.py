"""License-plate detection on vehicle crops.

Primary: YOLOv8n fine-tuned on a Roboflow licence-plate dataset (8,823 images; see README).
Baseline: classical pipeline (grayscale, bilateral filter, Canny, contours
filtered by a 2:1 to 5.5:1 aspect ratio).

Plates are searched inside the vehicle box, cropped from the full-resolution
frame. This keeps small plates sharp, and the crops look like the close-up car
images in the Roboflow dataset.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import PLATE_WEIGHTS


def classical_plates(img: np.ndarray, max_out: int = 3,
                     aspect=(2.0, 5.5)) -> list[tuple[tuple[int, int, int, int], float]]:
    """Return [(x1,y1,x2,y2), score] boxes, best first. Score is in [0, 1]."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape[:2]
    cands = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < 8 or w < 20 or w * h < 0.002 * W * H or w * h > 0.25 * W * H:
            continue
        ar = w / h
        if not (aspect[0] <= ar <= aspect[1]):
            continue
        rect_fill = cv2.contourArea(cv2.convexHull(c)) / (w * h)
        approx = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        quad_bonus = 0.2 if len(approx) == 4 else 0.0
        # plates are high-contrast inside: std of the gray patch
        contrast = float(gray[y:y + h, x:x + w].std()) / 80.0
        score = float(np.clip(0.5 * rect_fill + quad_bonus + 0.3 * min(contrast, 1.0), 0, 1))
        cands.append(((x, y, x + w, y + h), score))
    cands.sort(key=lambda t: -t[1])
    # simple NMS
    keep = []
    for b, s in cands:
        if all(_iou(b, k[0]) < 0.3 for k in keep):
            keep.append((b, s))
        if len(keep) >= max_out:
            break
    return keep


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class PlateDetector:
    """Finds the best plate in a vehicle crop: YOLOv8n if weights exist, else the classical baseline.

    imgsz=416 is enough because the input is already a vehicle crop, not a full frame.
    """
    def __init__(self, weights: str | Path | None = None, conf: float = 0.35,
                 imgsz: int = 416, device: str | None = None):
        if weights is None and Path(PLATE_WEIGHTS).exists():
            weights = PLATE_WEIGHTS
        self.model = None
        if weights is not None:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device = conf, imgsz, device

    @property
    def method(self) -> str:
        """'yolo' or 'classical'."""
        return "yolo" if self.model is not None else "classical"

    def detect(self, crop: np.ndarray):
        """Best plate in a vehicle crop: ((x1,y1,x2,y2), score), or None."""
        if crop.size == 0:
            return None
        if self.model is None:
            # plates sit in the lower 2/3 of a rear/front vehicle view
            off = crop.shape[0] // 3
            res = classical_plates(crop[off:])
            if not res:
                return None
            (x1, y1, x2, y2), s = res[0]
            return (x1, y1 + off, x2, y2 + off), s
        r = self.model.predict(crop, imgsz=self.imgsz, conf=self.conf, device=self.device,
                               verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return None
        i = int(r.boxes.conf.argmax())
        b = r.boxes.xyxy[i].cpu().numpy().astype(int)
        return tuple(int(v) for v in b), float(r.boxes.conf[i])


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian; higher = sharper."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())
