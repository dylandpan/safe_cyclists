"""Calibrate the camera focal length against the Varia's own radar.

With the pinhole model, distance = f * H / h_box, so estimated distance and
estimated closing speed both scale linearly with f. That means

    f_true = f0 * median(radar_closing / vision_closing)

We run the tracker once at a nominal f0, pair each radar sample (from
scripts/varia_overlay.py) with the vision track that is closing fastest at
that moment, and take the median ratio. Leave-one-video-out results show
how well the calibration carries over between rides.

Usage:
    python scripts/calibrate_focal_radar.py data/varia/datchet_1080p.mp4 data/varia/staines_1080p.mp4
Writes models/camera.json and outputs/radar_calibration.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.config import CAMERA_CALIB, ROOT, Camera  # noqa: E402
from cyclevision.detect import VehicleDetector  # noqa: E402
from cyclevision.distance import DistanceEstimator  # noqa: E402
from cyclevision.pipeline import box_reliable  # noqa: E402
from cyclevision.warn import WarningModel  # noqa: E402
from varia_overlay import load_csv, read_overlay  # noqa: E402

F0_1080 = Camera().focal_px  # nominal f from the 140 degree spec


def vision_tracks(video: str, det: VehicleDetector) -> list[dict]:
    """Per-frame closing speeds at f0 (pinhole). Cached to outputs/."""
    cache = ROOT / "outputs" / "calib_cache" / (Path(video).stem + f"_{Path(det.weights).stem}.json")
    if cache.exists():
        return json.loads(cache.read_text())
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    cam = Camera(1920, 1080, focal_px=F0_1080).scaled(W, H)
    est = DistanceEstimator(cam, model_path=None)  # pinhole: exactly linear in f
    warn = WarningModel()
    det.reset_tracker()
    out, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        dets = det.track(frame)
        rows = []
        for d, dist in zip(dets, est.estimate_many([d.box for d in dets], [d.cls for d in dets])):
            if d.track_id is None:
                continue
            st = warn.update(d.track_id, t, dist, reliable=box_reliable(d.box, W, H, d.cls))
            rows.append({"id": d.track_id, "cls": d.cls, "d": st.distance, "closing": st.closing_mps,
                         "xc": (d.box[0] + d.box[2]) / 2 / W})
        out.append({"t": t, "tracks": rows})
        idx += 1
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def pair(radar: list[dict], vision: list[dict], min_closing: float = 0.15):  # f0 units (~0.5 m/s real)
    """(radar_closing, vision_closing_at_f0) pairs for samples where both see an approaching vehicle."""
    ts = np.array([v["t"] for v in vision])
    pairs, missed = [], 0
    for r in radar:
        if r["closing_mps"] is None or r["closing_mps"] <= 0.5:
            continue
        i = int(np.abs(ts - r["t_s"]).argmin())
        cands = [tr["closing"] for tr in vision[i]["tracks"] if tr["closing"] and tr["closing"] > min_closing]
        if not cands:
            missed += 1
            continue
        pairs.append((r["closing_mps"], max(cands)))
    return pairs, missed


def main():
    """Pair radar and vision closing speeds per video, fit the scale, and write models/camera.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    det = VehicleDetector(a.weights)
    data = {}
    for v in a.videos:
        csvp = Path(v).with_name(Path(v).stem + "_overlay.csv")
        radar = load_csv(csvp) if csvp.exists() else read_overlay(v)
        vis = vision_tracks(v, det)
        p, missed = pair(radar, vis)
        data[Path(v).stem] = {"pairs": p, "missed": missed}
        print(f"{Path(v).stem}: {len(p)} paired radar samples, {missed} radar samples with no approaching vision track")

    def fit(names):
        """Median radar/vision closing-speed ratio over the given videos' pairs."""
        ratios = [rc / vc for n in names for rc, vc in data[n]["pairs"]]
        return float(np.median(ratios)) if ratios else None

    report = {"f0_1080p": F0_1080, "videos": {}, "detector": Path(det.weights).name}
    names = [n for n in data if data[n]["pairs"]]
    for n in names:
        others = [m for m in names if m != n] or [n]
        k = fit(others)
        rc = np.array([p[0] for p in data[n]["pairs"]])
        vc = np.array([p[1] for p in data[n]["pairs"]])
        report["videos"][n] = {
            "n_pairs": len(rc), "missed": data[n]["missed"],
            "ratio_own": float(np.median(rc / vc)),
            "calibrated_on": others,
            "mae_closing_mps_uncalibrated": float(np.abs(vc - rc).mean()),
            "mae_closing_mps_calibrated": float(np.abs(vc * k - rc).mean()),
            "mean_radar_closing_mps": float(rc.mean()),
        }
    k_all = fit(names)
    if k_all is None:
        print("no radar pairs, nothing to calibrate")
        return
    f_cal = F0_1080 * k_all
    W = 1920
    report["scale_all"] = k_all
    report["focal_px_1080p"] = f_cal
    report["implied_hfov_deg"] = float(np.degrees(2 * np.arctan(W / 2 / f_cal)))
    print(json.dumps(report, indent=2))
    CAMERA_CALIB.parent.mkdir(exist_ok=True)
    CAMERA_CALIB.write_text(json.dumps({"focal_px_1080p": f_cal, "horizon_frac": 0.43,
                                        "source": "radar closing-speed calibration",
                                        "videos": names}, indent=2))
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "radar_calibration.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {CAMERA_CALIB}")


if __name__ == "__main__":
    main()
