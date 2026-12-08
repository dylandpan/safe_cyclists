"""Monocular distance estimation.

Baseline: pinhole formula, d = f * H_class / h_box.

Learned model: gradient-boosted trees trained on KITTI 3D labels. To carry the
model from KITTI's car-roof camera to a bike-mounted camera, every pixel
feature is divided by the focal length, which turns it into a viewing angle.
The ground-contact feature is also rescaled by the ratio of camera heights:

    h/f, w/f, (x_c - c_x)/f, (y_bottom - c_y)/f * (H_kitti / H_bike), class

The model predicts log(distance), so its training loss treats errors as
relative rather than absolute.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import CLASS_HEIGHT_M, DISTANCE_MODEL, Camera

KITTI_CAM_HEIGHT_M = 1.65
GBR_CLASSES = ["car", "truck", "bicycle"]  # classes KITTI actually covers
CLASS_ALIAS = {"bus": "truck"}  # closest KITTI class; motorcycle uses pinhole
SIZE_ONLY_DROP = 3  # column index of the ground-contact feature


def pinhole_distance(box, cls: str, cam: Camera) -> float:
    h = max(box[3] - box[1], 1.0)
    return float(cam.focal_px * CLASS_HEIGHT_M.get(cls, 1.5) / h)


def make_features(boxes: np.ndarray, classes: list[str], focal: float, cx: float, cy: float,
                  cam_height_m: float) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    xc = (boxes[:, 0] + boxes[:, 2]) / 2
    yb = boxes[:, 3]
    ground = (yb - cy) / focal * (KITTI_CAM_HEIGHT_M / cam_height_m)
    onehot = np.array([[CLASS_ALIAS.get(c, c) == k for k in GBR_CLASSES] for c in classes],
                      dtype=float).reshape(-1, len(GBR_CLASSES))
    return np.column_stack([h / focal, w / focal, (xc - cx) / focal, ground, onehot])


class DistanceEstimator:
    def __init__(self, cam: Camera, model_path: str | Path | None = DISTANCE_MODEL):
        self.cam = cam
        self.model = None
        if model_path is not None and Path(model_path).exists():
            import joblib
            self.model = joblib.load(model_path)

    @property
    def method(self) -> str:
        return "gbr" if self.model is not None else "pinhole"

    def estimate(self, box, cls: str) -> float:
        return self.estimate_many([box], [cls])[0]

    def estimate_many(self, boxes, classes: list[str]) -> list[float]:
        if len(classes) == 0:
            return []
        out = [pinhole_distance(b, c, self.cam) for b, c in zip(boxes, classes)]
        if self.model is None:
            return out
        idx = [i for i, c in enumerate(classes) if CLASS_ALIAS.get(c, c) in GBR_CLASSES]
        if idx:
            X = make_features(np.array([boxes[i] for i in idx]), [classes[i] for i in idx],
                              self.cam.focal_px, self.cam.cx, self.cam.cy, self.cam.mount_height_m)
            if getattr(self.model, "n_features_in_", X.shape[1]) == X.shape[1] - 1:
                X = np.delete(X, SIZE_ONLY_DROP, axis=1)  # size-only model: no ground-contact feature
            pred = np.exp(self.model.predict(X))
            for i, d in zip(idx, pred):
                out[i] = float(d)
        return out


def estimate_distance(box, cls: str, cam: Camera | None = None) -> float:
    """Convenience function from the proposal: distance in metres for one box."""
    cam = cam or Camera()
    return DistanceEstimator(cam).estimate(box, cls)
