"""Read the Garmin Varia speed overlay (rider speed + radar vehicle speed).

The RCT715 burns a status bar into the bottom of each frame, for example:
    GARMIN <date> <time> <lat> <lon> [bike] 10 MPH [car] 21 MPH
The car value appears only while the radar is tracking a vehicle. We take it
as that vehicle's ground speed, so the radar closing speed is car - bike.
This gives us radar ground truth for the vision-only closing-speed estimate.

Usage:
    python scripts/varia_overlay.py data/varia/datchet_1080p.mp4 --every 10
    -> data/varia/datchet_1080p_overlay.csv  (t_s, bike_mph, car_mph, closing_mps)
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2

MPH = 0.44704
PAT = re.compile(r"(\d{1,2})\s*MPH")


def read_overlay(video: str, every: int = 10, reader=None) -> list[dict]:
    """OCR the bottom strip of every `every`-th frame; return rider speed, radar vehicle speed and closing speed per sample."""
    import easyocr
    reader = reader or easyocr.Reader(["en"], verbose=False)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    rows, idx = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % every == 0:
            _, f = cap.retrieve()
            strip = f[int(H * 0.95):, int(W * 0.45):int(W * 0.80)]
            strip = cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            toks = reader.readtext(strip, detail=1)
            toks.sort(key=lambda r: r[0][0][0])
            text = " ".join(t[1] for t in toks).upper().replace("MPN", "MPH")
            speeds = [int(m) for m in PAT.findall(text)]
            bike = speeds[0] if speeds else None
            car = speeds[1] if len(speeds) > 1 else None
            rows.append({"t_s": round(idx / fps, 3), "bike_mph": bike, "car_mph": car,
                         "closing_mps": round((car - bike) * MPH, 2) if (car is not None and bike is not None) else None})
        idx += 1
    return rows


def load_csv(path) -> list[dict]:
    """Load a cached *_overlay.csv as a list of dicts (empty speeds become None)."""
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append({k: (float(v) if v not in ("", "None") else None) for k, v in r.items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--every", type=int, default=10, help="sample every N frames")
    a = ap.parse_args()
    import easyocr
    reader = easyocr.Reader(["en"], verbose=False)
    for v in a.videos:
        rows = read_overlay(v, a.every, reader)
        out = Path(v).with_name(Path(v).stem + "_overlay.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        n_car = sum(r["car_mph"] is not None for r in rows)
        print(f"{out}: {len(rows)} samples, radar vehicle present in {n_car}")
