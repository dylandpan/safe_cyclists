"""Incident records: a rolling frame buffer plus per-vehicle evidence.

For each tracked vehicle we keep the evidence gathered so far: class and
colour votes, closest distance, highest closing speed, worst risk, and the
best plate read (highest OCR confidence, ties broken by crop sharpness).

When a vehicle first reaches HIGH risk, a clip is scheduled covering
`pre_s` seconds before and `post_s` seconds after the trigger. It is cut
from the rolling buffer. Frames in the buffer are stored downscaled and
JPEG-encoded, so 30 s at 30 fps takes about 30 MB, not about 5 GB of raw
1080p frames.

At the end, every flagged vehicle is written as <id>.json plus a snapshot,
a plate crop and a clip.
"""
from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import distance_band
from .video_io import VideoWriter

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class VehicleEvidence:
    """Everything gathered about one tracked vehicle across frames; becomes one incident record."""
    track_id: int
    first_t: float
    last_t: float = 0.0
    cls_votes: Counter = field(default_factory=Counter)
    color_votes: Counter = field(default_factory=Counter)
    min_distance: float = float("inf")
    max_closing: float | None = None
    min_ttp: float | None = None
    risk: str = "low"
    n_obs: int = 0
    trigger_t: float | None = None
    plate_text: str = ""
    plate_conf: float = 0.0
    plate_sharp: float = 0.0
    plate_crop: np.ndarray | None = None
    snapshot: np.ndarray | None = None
    snapshot_dist: float = float("inf")
    merged_ids: list = field(default_factory=list)

    @property
    def cls(self) -> str:
        """Majority-vote class over all frames."""
        return self.cls_votes.most_common(1)[0][0] if self.cls_votes else "unknown"

    @property
    def color(self) -> str:
        """Majority-vote colour over all colour samples."""
        return self.color_votes.most_common(1)[0][0] if self.color_votes else "unknown"


class IncidentRecorder:
    """Collects per-vehicle evidence during a video and writes incident records at the end.

    A vehicle is flagged if it reached `trigger_risk` (default HIGH) or, with
    `save_plate_reads`, if its plate was read. Tracks seen in fewer than `min_obs` frames are
    ignored, which drops one-off false detections.
    """
    def __init__(self, out_dir: str | Path, fps: float, buffer_s: float = 30.0,
                 pre_s: float = 5.0, post_s: float = 3.0, buffer_width: int = 960,
                 trigger_risk: str = "high", save_plate_reads: bool = True,
                 source: str = "", meta: dict | None = None, min_obs: int = 8):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.buffer: deque = deque(maxlen=max(1, int(buffer_s * fps)))
        self.pre_s, self.post_s = pre_s, post_s
        self.buffer_width = buffer_width
        self.trigger_risk = trigger_risk
        self.save_plate_reads = save_plate_reads
        self.source = source
        self.meta = meta or {}
        self.min_obs = min_obs  # ignore flickering tracks shorter than this
        self.vehicles: dict[int, VehicleEvidence] = {}
        self.pending_clips: list[tuple[int, float]] = []  # (track_id, trigger_t)
        self.clips: dict[int, str] = {}

    # ---------- frame buffer ----------
    def push_frame(self, t: float, frame: np.ndarray):
        """Add an annotated frame to the rolling buffer and write any clip whose post-trigger window has passed."""
        h, w = frame.shape[:2]
        if w > self.buffer_width:
            frame = cv2.resize(frame, (self.buffer_width, int(h * self.buffer_width / w)))
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.buffer.append((t, jpg))
        still = []
        for tid, tt in self.pending_clips:
            if t >= tt + self.post_s:
                self._write_clip(tid, tt)
            else:
                still.append((tid, tt))
        self.pending_clips = still

    def _write_clip(self, tid: int, trigger_t: float):
        frames = [jpg for (t, jpg) in self.buffer if trigger_t - self.pre_s <= t <= trigger_t + self.post_s]
        if not frames:
            return
        first = cv2.imdecode(frames[0], cv2.IMREAD_COLOR)
        path = self.out_dir / f"track{tid:04d}_clip.mp4"
        with VideoWriter(path, self.fps, (first.shape[1], first.shape[0])) as vw:
            for jpg in frames:
                vw.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
        self.clips[tid] = path.name

    # ---------- evidence ----------
    def update(self, t: float, track_id: int, cls: str, distance: float, closing: float | None,
               ttp: float | None, risk: str, frame: np.ndarray, box, color: str | None = None,
               plate: tuple[str, float, float, np.ndarray] | None = None):
        """Fold one frame's measurements for `track_id` into its evidence and return the updated record.

        `plate` is (text, confidence, sharpness, crop) from the plate reader, or None if no plate
        search ran this frame.
        """
        v = self.vehicles.get(track_id)
        if v is None:
            v = self.vehicles[track_id] = VehicleEvidence(track_id, first_t=t)
        v.last_t = t
        v.n_obs += 1
        v.cls_votes[cls] += 1
        if color:
            v.color_votes[color] += 1
        v.min_distance = min(v.min_distance, distance)
        if closing is not None:
            v.max_closing = closing if v.max_closing is None else max(v.max_closing, closing)
        if ttp is not None:
            v.min_ttp = ttp if v.min_ttp is None else min(v.min_ttp, ttp)
        if RISK_ORDER[risk] > RISK_ORDER[v.risk]:
            v.risk = risk
        if (v.trigger_t is None and v.n_obs >= self.min_obs
                and RISK_ORDER[risk] >= RISK_ORDER[self.trigger_risk]):
            v.trigger_t = t
            self.pending_clips.append((track_id, t))
        if distance < v.snapshot_dist:
            x1, y1, x2, y2 = (int(round(c)) for c in box)
            pad = int(0.15 * max(x2 - x1, y2 - y1))
            H, W = frame.shape[:2]
            v.snapshot = frame[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)].copy()
            v.snapshot_dist = distance
        if plate is not None:
            text, conf, sharp, crop = plate
            if text and (conf > v.plate_conf + 0.05 or (abs(conf - v.plate_conf) <= 0.05 and sharp > v.plate_sharp)):
                v.plate_text, v.plate_conf, v.plate_sharp = text, conf, sharp
                v.plate_crop = crop.copy()
            elif v.plate_crop is None and crop is not None and crop.size:
                v.plate_crop, v.plate_sharp = crop.copy(), sharp  # keep a crop even if unreadable
        return v

    def is_flagged(self, v: VehicleEvidence) -> bool:
        """True if the vehicle should be written out as an incident."""
        if v.n_obs < self.min_obs:
            return False
        return v.trigger_t is not None or (self.save_plate_reads and bool(v.plate_text))

    def _merge_same_plate(self, max_edit: int = 2, max_gap_s: float = 5.0):
        """ByteTrack can split one car into several IDs (glare, occlusion).
        Tracks whose plate reads are within `max_edit` characters of each other,
        and that were seen within `max_gap_s` of each other, are merged. The
        kept read prefers a format-valid UK plate, then higher confidence."""
        from .metrics import levenshtein
        from .ocr import is_valid_uk

        def score(v):
            return (is_valid_uk(v.plate_text), v.plate_conf)

        groups: list[VehicleEvidence] = []
        for tid in sorted(self.vehicles):
            v = self.vehicles[tid]
            if len(v.plate_text) < 4:
                continue
            keep = next((g for g in groups
                         if levenshtein(g.plate_text, v.plate_text) <= max_edit
                         and v.first_t - g.last_t <= max_gap_s), None)
            if keep is None:
                groups.append(v)
                continue
            keep.last_t = max(keep.last_t, v.last_t)
            keep.n_obs += v.n_obs
            keep.cls_votes.update(v.cls_votes)
            keep.color_votes.update(v.color_votes)
            if v.min_distance < keep.snapshot_dist and v.snapshot is not None:
                keep.snapshot, keep.snapshot_dist = v.snapshot, v.min_distance
            keep.min_distance = min(keep.min_distance, v.min_distance)
            if v.max_closing is not None:
                keep.max_closing = max(keep.max_closing or v.max_closing, v.max_closing)
            if v.min_ttp is not None:
                keep.min_ttp = min(keep.min_ttp or v.min_ttp, v.min_ttp)
            if RISK_ORDER[v.risk] > RISK_ORDER[keep.risk]:
                keep.risk = v.risk
            if keep.trigger_t is None and v.trigger_t is not None:
                keep.trigger_t = v.trigger_t
                if v.track_id in self.clips:
                    self.clips[keep.track_id] = self.clips[v.track_id]
            if score(v) > score(keep):
                keep.plate_text, keep.plate_conf, keep.plate_crop = v.plate_text, v.plate_conf, v.plate_crop
            keep.merged_ids.append(v.track_id)
            del self.vehicles[tid]

    # ---------- output ----------
    def finalize(self) -> list[dict]:
        """Flush pending clips, merge split tracks, and write <id>.json, images and incidents.json.

        Returns the list of incident records.
        """
        for tid, tt in self.pending_clips:
            self._write_clip(tid, tt)
        self.pending_clips = []
        self._merge_same_plate()
        records = []
        for tid, v in sorted(self.vehicles.items()):
            if not self.is_flagged(v):
                continue
            stem = f"track{tid:04d}"
            snap = plate = None
            if v.snapshot is not None and v.snapshot.size:
                snap = f"{stem}_snapshot.jpg"
                cv2.imwrite(str(self.out_dir / snap), v.snapshot)
            if v.plate_crop is not None and v.plate_crop.size:
                plate = f"{stem}_plate.jpg"
                cv2.imwrite(str(self.out_dir / plate), v.plate_crop)
            rec = {
                "incident_id": stem,
                "source": self.source,
                "track_id": tid,
                "merged_track_ids": v.merged_ids,
                "first_seen_s": round(v.first_t, 2),
                "last_seen_s": round(v.last_t, 2),
                "trigger_s": None if v.trigger_t is None else round(v.trigger_t, 2),
                "reason": "high_risk" if v.trigger_t is not None else "plate_read",
                "class": v.cls,
                "color": v.color,
                "min_distance_m": round(v.min_distance, 1),
                "distance_band": distance_band(v.min_distance),
                "max_closing_speed_mps": None if v.max_closing is None else round(v.max_closing, 1),
                "min_time_to_pass_s": None if v.min_ttp is None else round(v.min_ttp, 1),
                "max_risk": v.risk,
                "plate_text": v.plate_text or None,
                "plate_conf": round(v.plate_conf, 2) if v.plate_text else None,
                "snapshot": snap,
                "plate_crop": plate,
                "clip": self.clips.get(tid),
                **self.meta,
            }
            with open(self.out_dir / f"{stem}.json", "w") as f:
                json.dump(rec, f, indent=2)
            records.append(rec)
        with open(self.out_dir / "incidents.json", "w") as f:
            json.dump(records, f, indent=2)
        return records
