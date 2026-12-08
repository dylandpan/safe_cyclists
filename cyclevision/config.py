"""Shared constants and camera configuration.

All geometry assumes 16:9 frames, the Garmin Varia RCT715 recording format
(1920x1080 or 1280x720). BDD100K is also 1280x720, so training and test
frames share an aspect ratio.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Class set used by the fine-tuned vehicle detector (order = YOLO class id).
VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]

# COCO ids for the same classes, used by the out-of-the-box baseline.
COCO_TO_VEHICLE = {2: "car", 7: "truck", 5: "bus", 3: "motorcycle", 1: "bicycle"}

# Average real-world height / width (m) per class, used by the pinhole baseline.
CLASS_HEIGHT_M = {"car": 1.50, "truck": 3.20, "bus": 3.10, "motorcycle": 1.40, "bicycle": 1.10}
CLASS_WIDTH_M = {"car": 1.80, "truck": 2.50, "bus": 2.55, "motorcycle": 0.80, "bicycle": 0.60}

# Inference size: long side 640 -> ultralytics letterboxes 16:9 to 640x384
# (rect, minimal padding) instead of a square 640x640.
DEFAULT_IMGSZ = 640

# Default weight locations (fall back to COCO / classical baselines if absent).
VEHICLE_WEIGHTS = MODELS_DIR / "vehicle_yolov8s_bdd.pt"
PLATE_WEIGHTS = MODELS_DIR / "plate_yolov8n.pt"
# size-only GBR: best closing-speed match to the Varia radar (see scripts/eval_closing_radar.py);
# the full model (with the ground-contact feature) is models/distance_gbr.joblib
DISTANCE_MODEL = MODELS_DIR / "distance_gbr_size.joblib"
CAMERA_CALIB = MODELS_DIR / "camera.json"  # written by scripts/calibrate_focal_radar.py

# Distance bands (m) for near / mid / far reporting.
NEAR_M = 15.0
MID_M = 40.0


@dataclass
class Camera:
    """Pinhole approximation of the rear camera.

    The Varia RCT715 lens is reported at about 140 degrees (diagonal). A wide lens is
    not a true pinhole, so this is approximate. It is best near the image
    centre, which is where following traffic usually is. Override `focal_px`
    after calibrating with scripts/calibrate_focal_radar.py
    (the pipeline does this automatically from models/camera.json).
    """

    width: int = 1920
    height: int = 1080
    diag_fov_deg: float = 140.0
    mount_height_m: float = 0.75  # seat-post light height above the road
    focal_px: float | None = None
    horizon_frac: float = 0.43  # horizon row (fraction of height), measured on Varia frames

    def __post_init__(self):
        if self.focal_px is None:
            diag = math.hypot(self.width, self.height)
            self.focal_px = (diag / 2) / math.tan(math.radians(self.diag_fov_deg) / 2)

    @property
    def cx(self) -> float:
        """Principal point x (image centre)."""
        return self.width / 2

    @property
    def cy(self) -> float:
        """Principal point y, placed on the measured horizon row rather than the image centre."""
        return self.height * self.horizon_frac

    def scaled(self, width: int, height: int) -> "Camera":
        """Same lens at another resolution (e.g. 720p vs 1080p)."""
        s = width / self.width
        return Camera(width, height, self.diag_fov_deg, self.mount_height_m,
                      self.focal_px * s, self.horizon_frac)


def load_calibration() -> dict:
    """Calibrated focal length (px at 1080p) etc., or {} if not calibrated yet."""
    import json
    if CAMERA_CALIB.exists():
        return json.loads(CAMERA_CALIB.read_text())
    return {}


def distance_band(d: float | None) -> str:
    """Map a distance in metres to 'near' (< 15 m), 'mid' (< 40 m), 'far', or 'unknown'."""
    if d is None:
        return "unknown"
    if d < NEAR_M:
        return "near"
    if d < MID_M:
        return "mid"
    return "far"
