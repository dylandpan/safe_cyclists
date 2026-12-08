"""Closing speed, time-to-pass and risk level from tracked distances."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .config import NEAR_M

# Risk thresholds (tunable)
HIGH_TTP_S = 3.0
MED_TTP_S = 6.0
HIGH_DIST_M = 6.0
MIN_CLOSING_MPS = 1.0  # below this, treat as not approaching
WINDOW_S = 1.0  # regression window for closing speed
FAR_WINDOW_M = 25.0  # beyond this, closing speed uses a 2x longer window
PERSIST_S = 0.5  # approach must last this long before it raises risk
MAX_CLOSING_MPS = 35.0  # ~125 km/h relative; above this it's a tracking glitch


@dataclass
class TrackState:
    """Warning-model output for one vehicle at one time step."""
    distance: float  # smoothed distance (m)
    closing_mps: float | None  # +ve = approaching the rider
    ttp_s: float | None  # time to pass (s)
    risk: str  # "low" | "medium" | "high"


def risk_level(distance: float, closing: float | None, ttp: float | None) -> str:
    """Risk from motion first: a parked car 3 m away is not a threat, a car
    closing at 10 m/s from 25 m is (TTP 2.5 s)."""
    approaching = closing is not None and closing > MIN_CLOSING_MPS
    if not approaching:
        return "low"
    if distance < HIGH_DIST_M or (ttp is not None and ttp < HIGH_TTP_S):
        return "high"
    if distance < NEAR_M or (ttp is not None and ttp < MED_TTP_S):
        return "medium"
    return "low"


def static_risk(distance: float) -> str:
    """Single image (no motion): distance band only."""
    if distance < HIGH_DIST_M:
        return "high"
    return "medium" if distance < NEAR_M else "low"


def theil_sen_slope(ts: np.ndarray, ds: np.ndarray) -> float:
    """Median of pairwise slopes: robust to the odd box jump (glare, partial occlusion)."""
    i, j = np.triu_indices(len(ts), 1)
    dt = ts[j] - ts[i]
    ok = dt > 1e-6
    return float(np.median((ds[j] - ds[i])[ok] / dt[ok])) if ok.any() else 0.0


class WarningModel:
    """Turns per-track distance samples into closing speed, time-to-pass and risk.

    Per track: distances are smoothed with an EMA in log space (`ema` = weight of the new
    sample); closing speed is the negative Theil-Sen slope over the last `window_s` seconds
    (doubled beyond 25 m); and an approach must last `persist_s` seconds before it raises the risk.
    """
    def __init__(self, window_s: float = WINDOW_S, ema: float = 0.4, persist_s: float = PERSIST_S):
        self.window_s = window_s
        self.ema = ema
        self.persist_s = persist_s
        self.hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=120))
        self.smooth: dict[int, float] = {}
        self.approach_since: dict[int, float] = {}
        self.last: dict[int, TrackState] = {}

    def update(self, track_id: int, t: float, distance: float, reliable: bool = True) -> TrackState:
        """Feed one distance sample.

        Pass reliable=False for boxes clipped by the image border. They still
        update the displayed distance, but not the closing-speed history,
        because a car sliding into view looks like it is growing (approaching).
        """
        if not reliable:
            prev = self.last.get(track_id)
            st = TrackState(distance, None, None, "low") if prev is None else \
                TrackState(distance, prev.closing_mps, prev.ttp_s, prev.risk)
            return st

        # EMA in log space damps box jitter without a constant metre bias.
        prev = self.smooth.get(track_id)
        logd = np.log(max(distance, 0.5))
        s = logd if prev is None else self.ema * logd + (1 - self.ema) * prev
        self.smooth[track_id] = s
        d = float(np.exp(s))

        h = self.hist[track_id]
        h.append((t, d))
        # far vehicles have tiny boxes (1 px = several % of distance): use a longer window
        window = self.window_s * (2.0 if d > FAR_WINDOW_M else 1.0)
        while h and t - h[0][0] > max(window, 2 * self.window_s):
            h.popleft()
        pts = [p for p in h if t - p[0] <= window]

        closing = ttp = None
        if len(pts) >= 4 and pts[-1][0] - pts[0][0] >= 0.3 * window:
            ts = np.array([p[0] for p in pts])
            ds = np.array([p[1] for p in pts])
            closing = -theil_sen_slope(ts, ds)
            if abs(closing) > MAX_CLOSING_MPS:
                closing = None  # physically implausible -> tracking glitch
        approaching = closing is not None and closing > MIN_CLOSING_MPS
        if approaching:
            self.approach_since.setdefault(track_id, t)
            ttp = d / closing
        else:
            self.approach_since.pop(track_id, None)
        sustained = approaching and t - self.approach_since[track_id] >= self.persist_s
        risk = risk_level(d, closing, ttp) if sustained else "low"
        st = TrackState(d, closing, ttp, risk)
        self.last[track_id] = st
        return st

    def static(self, distance: float) -> TrackState:
        """Single image: no motion, so risk comes from distance alone."""
        return TrackState(distance, None, None, static_risk(distance))
