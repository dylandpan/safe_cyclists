"""End-to-end pipeline: detect -> track -> distance -> warn -> plate/OCR -> incidents."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .color import dominant_color
from .config import Camera, distance_band, load_calibration
from .detect import Detection, VehicleDetector
from .distance import DistanceEstimator
from .incident import IncidentRecorder
from .ocr import is_valid_uk
from .plates import PlateDetector, sharpness
from .video_io import VideoWriter
from .warn import TrackState, WarningModel

PLATE_PAD_X, PLATE_PAD_Y = 0.05, 0.15  # plate-search margin, as a fraction of the vehicle box
RISK_BGR = {"low": (80, 200, 80), "medium": (0, 190, 255), "high": (40, 40, 230)}


@dataclass
class PipelineConfig:
    """All pipeline settings. The defaults are the values used for every result in the report."""
    vehicle_weights: str | None = None
    plate_weights: str | None = None
    distance_model: str | None = "default"
    ocr_engine: str = "rapid"  # "rapid" (PaddleOCR via ONNX) | "paddle" | "easyocr" | "none"
    imgsz: int = 640
    conf: float = 0.3
    fov_deg: float = 140.0
    mount_height_m: float = 0.75
    focal_px_1080p: float | None = None  # overrides fov if set (from calibration)
    plate_max_dist_m: float = 20.0
    plate_min_box_px: int = 60  # vehicle box height needed before plate search
    plate_every: int = 3  # run plate search on a track every N processed frames
    color_every: int = 10
    stride: int = 1  # process every Nth frame
    max_seconds: float | None = None
    out_width: int | None = 1280  # annotated video width (None = original)
    device: str | None = None


class Pipeline:
    """End-to-end pipeline. Build once (models load in the constructor), then call
    process_video() or process_image() as often as needed.
    """
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg = cfg or PipelineConfig()
        self.detector = VehicleDetector(cfg.vehicle_weights, imgsz=cfg.imgsz, conf=cfg.conf, device=cfg.device)
        self.plates = PlateDetector(cfg.plate_weights, device=cfg.device)
        self.reader = None
        if cfg.ocr_engine != "none":
            from .ocr import PlateReader
            self.reader = PlateReader(cfg.ocr_engine)
        self._dist_model_path = cfg.distance_model

    # ------------------------------------------------------------------
    def _camera(self, w: int, h: int) -> Camera:
        calib = load_calibration()
        f = self.cfg.focal_px_1080p or calib.get("focal_px_1080p")
        base = Camera(1920, 1080, self.cfg.fov_deg, self.cfg.mount_height_m, f,
                      calib.get("horizon_frac", 0.43))
        return base.scaled(w, h)

    def _estimator(self, cam: Camera) -> DistanceEstimator:
        if self._dist_model_path == "default":
            return DistanceEstimator(cam)
        return DistanceEstimator(cam, self._dist_model_path)

    def _plate(self, frame: np.ndarray, det: Detection):
        """Search the vehicle crop for a plate and read it.

        Returns (text, conf, sharpness, crop) or None.
        """
        x1, y1, x2, y2 = (int(round(c)) for c in det.box)
        H, W = frame.shape[:2]
        # Pad the search crop: vehicle boxes often stop at the bumper and cut the plate in half.
        px, py = int(PLATE_PAD_X * (x2 - x1)), int(PLATE_PAD_Y * (y2 - y1))
        x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
        crop = frame[y1:y2, x1:x2]
        found = self.plates.detect(crop)
        if found is None:
            return None
        (px1, py1, px2, py2), pconf = found
        pc = crop[max(0, py1):py2, max(0, px1):px2]
        if pc.size == 0:
            return None
        det.extra["plate_box"] = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
        text, conf = ("", 0.0)
        if self.reader is not None and pc.shape[1] >= 30:
            text, conf = self.reader.read(pc)
            if len(text) < 4:  # too short to be a plate
                text, conf = "", 0.0
        return text, conf, sharpness(pc), pc

    # ------------------------------------------------------------------
    def process_video(self, src: str | Path, out_dir: str | Path,
                      progress: Callable[[float, str], None] | None = None) -> dict:
        """Run the full pipeline on a video and write results to `out_dir`.

        Writes the annotated video, frames.json (per-frame tracks), summary.json and an incidents/
        folder. `progress(fraction, message)` is called after each processed frame.
        Returns the summary dict (also saved as summary.json).
        """
        cfg = self.cfg
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise IOError(f"cannot open {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if cfg.max_seconds:
            n_total = min(n_total, int(cfg.max_seconds * fps)) if n_total else int(cfg.max_seconds * fps)
        cam = self._camera(W, H)
        est = self._estimator(cam)
        warn = WarningModel()
        out_fps = fps / cfg.stride
        rec = IncidentRecorder(out_dir / "incidents", out_fps, source=Path(src).name,
                               meta={"distance_method": est.method, "plate_method": self.plates.method,
                                     "detector": Path(self.detector.weights).name})
        ow = cfg.out_width or W
        ow = min(ow, W)
        oh = int(round(H * ow / W / 2) * 2)
        out_video = out_dir / f"{Path(src).stem}_annotated.mp4"
        writer = VideoWriter(out_video, out_fps, (ow, oh))
        self.detector.reset_tracker()
        last_plate: dict[int, int] = {}
        plate_reads: dict[int, list[str]] = {}  # valid UK reads per track
        plate_done: set[int] = set()  # tracks with a confirmed read: skip further OCR
        last_color: dict[int, tuple[int, str]] = {}
        frame_log = []
        idx = proc = 0
        t0 = time.time()
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (n_total and idx >= n_total):
                    break
                if idx % cfg.stride:
                    idx += 1
                    continue
                t = idx / fps
                dets = self.detector.track(frame)
                dists = est.estimate_many([d.box for d in dets], [d.cls for d in dets])
                states: list[TrackState] = []
                for d, dist in zip(dets, dists):
                    if d.track_id is None:
                        st = warn.static(dist)
                    else:
                        st = warn.update(d.track_id, t, dist, reliable=box_reliable(d.box, W, H, d.cls))
                    states.append(st)
                    if d.track_id is None:
                        continue
                    tid = d.track_id
                    plate = None
                    if (st.distance <= cfg.plate_max_dist_m and d.h >= cfg.plate_min_box_px * H / 1080
                            and proc - last_plate.get(tid, -10**9) >= cfg.plate_every
                            and tid not in plate_done):
                        last_plate[tid] = proc
                        plate = self._plate(frame, d)
                        if plate and plate[0]:
                            d.extra["plate_text"] = plate[0]
                            if is_valid_uk(plate[0]):
                                reads = plate_reads.setdefault(tid, [])
                                if plate[0] in reads:  # same valid plate twice: confirmed
                                    plate_done.add(tid)
                                reads.append(plate[0])
                    color = None
                    if proc - last_color.get(tid, (-10**9, ""))[0] >= cfg.color_every:
                        x1, y1, x2, y2 = (int(round(c)) for c in d.box)
                        color, _ = dominant_color(frame[max(0, y1):y2, max(0, x1):x2])
                        last_color[tid] = (proc, color)
                    d.extra["color"] = last_color[tid][1]
                    v = rec.update(t, tid, d.cls, st.distance, st.closing_mps, st.ttp_s, st.risk,
                                   frame, d.box, color, plate)
                    if v.plate_text:
                        d.extra["plate_text"] = v.plate_text
                vis = draw(frame, dets, states, t)
                vis = cv2.resize(vis, (ow, oh), interpolation=cv2.INTER_AREA) if ow != W else vis
                writer.write(vis)
                rec.push_frame(t, vis)
                frame_log.append({"t": round(t, 3), "vehicles": [
                    {"id": d.track_id, "cls": d.cls, "conf": round(d.conf, 3),
                     "box": [round(c, 1) for c in d.box], "dist_m": round(s.distance, 2),
                     "closing_mps": None if s.closing_mps is None else round(s.closing_mps, 2),
                     "ttp_s": None if s.ttp_s is None else round(s.ttp_s, 2), "risk": s.risk}
                    for d, s in zip(dets, states)]})
                idx += 1
                proc += 1
                if progress and n_total:
                    progress(min(idx / n_total, 1.0), f"frame {idx}/{n_total}")
        finally:
            cap.release()
            writer.close()
        elapsed = time.time() - t0
        incidents = rec.finalize()
        summary = {
            "source": str(src), "frames_processed": proc, "seconds": round(elapsed, 1),
            "fps_processing": round(proc / max(elapsed, 1e-6), 2), "resolution": [W, H],
            "focal_px": round(cam.focal_px, 1), "distance_method": est.method,
            "plate_method": self.plates.method, "detector": Path(self.detector.weights).name,
            "annotated_video": str(out_video), "incidents": incidents,
            "config": asdict(cfg),
        }
        with open(out_dir / "frames.json", "w") as f:
            json.dump(frame_log, f)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return summary

    # ------------------------------------------------------------------
    def process_image(self, img: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Run detection, distance, plate reading and colour on one image.

        A single image has no motion, so risk comes from the distance band alone.
        Returns the annotated image and one dict per detected vehicle.
        """
        H, W = img.shape[:2]
        cam = self._camera(W, H)
        est = self._estimator(cam)
        warn = WarningModel()
        dets = self.detector.detect(img)
        dists = est.estimate_many([d.box for d in dets], [d.cls for d in dets])
        states, rows = [], []
        for d, dist in zip(dets, dists):
            st = warn.static(dist)
            states.append(st)
            plate = None
            if dist <= self.cfg.plate_max_dist_m and d.h >= self.cfg.plate_min_box_px * H / 1080:
                plate = self._plate(img, d)
                if plate and plate[0]:
                    d.extra["plate_text"] = plate[0]
            x1, y1, x2, y2 = (int(round(c)) for c in d.box)
            color, _ = dominant_color(img[max(0, y1):y2, max(0, x1):x2])
            d.extra["color"] = color
            rows.append({"cls": d.cls, "conf": round(d.conf, 3), "box": [round(c, 1) for c in d.box],
                         "distance_m": round(dist, 1), "band": distance_band(dist), "risk": st.risk,
                         "color": color, "plate_text": d.extra.get("plate_text"),
                         "plate_conf": round(plate[1], 2) if plate and plate[0] else None})
        return draw(img, dets, states, None), rows


# ----------------------------------------------------------------------
def touches_border(box, W: int, H: int, margin: float = 0.01) -> bool:
    """Box clipped by the left/right/bottom edge: its size is not the car's size."""
    x1, y1, x2, y2 = box
    return x1 <= margin * W or x2 >= (1 - margin) * W or y2 >= (1 - margin) * H


# Minimum box width/height per class: roughly the 1st percentile of KITTI boxes
# (car 0.93, truck 0.63, bicycle 0.36; bus/motorcycle borrow truck/bicycle).
# Narrower boxes are partial views, e.g. a parked car entering from the frame edge
# with only its near side visible. The distance regressor never saw such shapes
# and badly overestimates their distance, which then looks like fast approach.
MIN_ASPECT = {"car": 0.9, "truck": 0.6, "bus": 0.6, "motorcycle": 0.33, "bicycle": 0.33}


def box_reliable(box, W: int, H: int, cls: str | None = None, min_h_1080: float = 20.0) -> bool:
    """Usable for closing speed: not clipped, a plausible shape for its class, and
    big enough that 1 px jitter is small."""
    w, h = box[2] - box[0], box[3] - box[1]
    if cls is not None and w < MIN_ASPECT.get(cls, 0.0) * h:
        return False
    return not touches_border(box, W, H) and h >= min_h_1080 * H / 1080


def draw(frame: np.ndarray, dets: list[Detection], states: list[TrackState], t: float | None) -> np.ndarray:
    """Draw boxes, labels, the distance strip and the warning banner on a copy of the frame."""
    vis = frame.copy()
    H, W = vis.shape[:2]
    s = max(H, 540) / 1080  # text scale; floored so labels stay legible on small images
    th = max(1, int(round(2 * s)))
    fs = 0.7 * s
    for d, st in zip(dets, states):
        col = RISK_BGR[st.risk]
        x1, y1, x2, y2 = (int(round(c)) for c in d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, th + (1 if st.risk == "high" else 0))
        label = f"{d.cls} {st.distance:.0f}m"
        if d.track_id is not None:
            label = f"#{d.track_id} " + label
        if st.closing_mps is not None and st.closing_mps > 1:
            label += f" {st.closing_mps * 3.6:.0f}km/h"
        if st.ttp_s is not None:
            label += f" {st.ttp_s:.1f}s"
        _label(vis, label, (x1, y1), col, fs, th)
        if "plate_box" in d.extra:
            px1, py1, px2, py2 = d.extra["plate_box"]
            cv2.rectangle(vis, (px1, py1), (px2, py2), (255, 255, 0), th)
        sub = " ".join(x for x in [d.extra.get("color"), d.extra.get("plate_text")] if x)
        if sub:
            _label(vis, sub, (x1, y2 + int(26 * s)), (60, 60, 60), fs * 0.9, th)
    _radar_strip(vis, states, s)
    worst = max((st.risk for st in states), key=lambda r: {"low": 0, "medium": 1, "high": 2}[r], default=None)
    if t is None:  # still image: no motion, risk comes from distance alone
        banner = {"high": "VEHICLE VERY CLOSE", "medium": "VEHICLE NEAR"}.get(worst)
    else:
        banner = {"high": "VEHICLE CLOSING FAST", "medium": "VEHICLE APPROACHING"}.get(worst)
    if banner:
        (tw, tht), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, th + 1)
        cv2.rectangle(vis, (W // 2 - tw // 2 - 14, 10), (W // 2 + tw // 2 + 14, 24 + tht), RISK_BGR[worst], -1)
        cv2.putText(vis, banner, (W // 2 - tw // 2, 16 + tht), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s,
                    (255, 255, 255), th + 1, cv2.LINE_AA)
    if t is not None:
        cv2.putText(vis, f"t={t:6.1f}s", (int(12 * s), H - int(14 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), th, cv2.LINE_AA)
    return vis


def _label(img, text, org, col, fs, th):
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = org
    y = max(y, tht + 6)
    cv2.rectangle(img, (x, y - tht - 8), (x + tw + 8, y), col, -1)
    cv2.putText(img, text, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def _radar_strip(img, states: list[TrackState], s: float, max_m: float = 60.0):
    """Vertical distance strip on the right edge: rider at the bottom, 60 m at the top."""
    H, W = img.shape[:2]
    bw = int(34 * s)
    x0 = W - bw - int(12 * s)
    top, bot = int(70 * s), H - int(70 * s)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, top), (x0 + bw, bot), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for m in (15, 40):
        y = int(bot - (bot - top) * m / max_m)
        cv2.line(img, (x0, y), (x0 + bw, y), (180, 180, 180), 1)
    cv2.circle(img, (x0 + bw // 2, bot), int(7 * s), (255, 255, 255), -1)
    for st in states:
        if st.distance > max_m:
            continue
        y = int(bot - (bot - top) * st.distance / max_m)
        cv2.circle(img, (x0 + bw // 2, y), int(10 * s), RISK_BGR[st.risk], -1)
        cv2.circle(img, (x0 + bw // 2, y), int(10 * s), (255, 255, 255), 1)
