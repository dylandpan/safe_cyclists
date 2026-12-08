"""Dominant vehicle colour: k-means on HSV pixels of the vehicle crop."""
from __future__ import annotations

import cv2
import numpy as np


def hsv_to_name(h: float, s: float, v: float) -> str:
    """OpenCV HSV (H in 0-180, S/V in 0-255) -> coarse colour name."""
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 180 else "silver" if v > 120 else "grey"
    h2 = h * 2  # degrees
    if h2 < 15 or h2 >= 340:
        return "red"
    if h2 < 40:
        return "orange" if v > 120 else "brown"
    if h2 < 70:
        return "yellow"
    if h2 < 165:
        return "green"
    if h2 < 255:
        return "blue"
    if h2 < 290:
        return "purple"
    return "pink"


def dominant_color(crop: np.ndarray, k: int = 3) -> tuple[str, tuple[int, int, int]]:
    """Return (name, BGR) of the largest k-means cluster.

    Only the central part of the box is used, which drops road, background
    and most of the windows.
    """
    if crop is None or crop.size == 0:
        return "unknown", (0, 0, 0)
    h, w = crop.shape[:2]
    core = crop[int(0.25 * h):int(0.75 * h), int(0.15 * w):int(0.85 * w)]
    if core.size == 0:
        core = crop
    core = cv2.resize(core, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(hsv, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    best = int(np.bincount(labels.ravel(), minlength=k).argmax())
    hh, ss, vv = centers[best]
    bgr = cv2.cvtColor(np.uint8([[[hh, ss, vv]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return hsv_to_name(hh, ss, vv), tuple(int(c) for c in bgr)
