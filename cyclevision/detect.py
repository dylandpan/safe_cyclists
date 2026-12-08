"""Vehicle detection + ByteTrack tracking (ultralytics YOLOv8).

If fine-tuned BDD100K weights exist in models/, they are used. Otherwise it
falls back to COCO-pretrained YOLOv8s (the proposal's baseline) and maps the
COCO classes to our five vehicle classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TRACKER_CFG = str(Path(__file__).with_name("bytetrack_cyclist.yaml"))

from .config import COCO_TO_VEHICLE, DEFAULT_IMGSZ, MODELS_DIR, VEHICLE_CLASSES, VEHICLE_WEIGHTS


@dataclass
class Detection:
    """One detected vehicle in frame pixels, with its class, confidence and (when tracking) a ByteTrack ID.

    `extra` carries per-frame annotations added later in the pipeline (plate box, plate text, colour).
    """
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
    cls: str
    conf: float
    track_id: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def w(self) -> float:
        """Box width in pixels."""
        return self.box[2] - self.box[0]

    @property
    def h(self) -> float:
        """Box height in pixels."""
        return self.box[3] - self.box[1]


class VehicleDetector:
    """YOLOv8 vehicle detector that returns our five classes, with optional ByteTrack tracking.

    With no weights given it loads models/vehicle_yolov8s_bdd.pt, or falls back to COCO YOLOv8s.
    A COCO model (80 classes) is detected automatically and its class ids are mapped to ours.
    """
    def __init__(self, weights: str | Path | None = None, imgsz: int = DEFAULT_IMGSZ,
                 conf: float = 0.3, device: str | None = None):
        from ultralytics import YOLO

        if weights is None:
            coco = MODELS_DIR / "yolov8s.pt"
            weights = VEHICLE_WEIGHTS if Path(VEHICLE_WEIGHTS).exists() else (coco if coco.exists() else "yolov8s.pt")
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        names = self.model.names
        # Decide whether this is a COCO model or our 5-class model.
        self.is_coco = len(names) == 80
        if self.is_coco:
            self.id_map = dict(COCO_TO_VEHICLE)
        else:
            self.id_map = {i: n for i, n in names.items() if n in VEHICLE_CLASSES}
        self.classes = sorted(self.id_map)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def _parse(self, result) -> list[Detection]:
        out = []
        if result.boxes is None or len(result.boxes) == 0:
            return out
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        conf = result.boxes.conf.cpu().numpy()
        ids = result.boxes.id
        ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(cls)
        for b, c, p, t in zip(xyxy, cls, conf, ids):
            if c in self.id_map:
                out.append(Detection(tuple(map(float, b)), self.id_map[c], float(p),
                                     None if t is None else int(t)))
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect vehicles in one image (no tracking); used for still images."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.classes,
                               device=self.device, verbose=False)[0]
        return self._parse(r)

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Call once per frame, in order. ByteTrack keeps IDs across calls."""
        # low conf here on purpose: ByteTrack uses low-score boxes to keep tracks alive
        r = self.model.track(frame, imgsz=self.imgsz, conf=min(self.conf, 0.1), classes=self.classes,
                             device=self.device, persist=True, tracker=TRACKER_CFG,
                             verbose=False)[0]
        return self._parse(r)

    def reset_tracker(self):
        """Clear tracker state between videos."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()
