"""Closing-speed accuracy of each distance method against the Varia radar.

The tracked boxes are cached once per video and detector. Each distance
method (pinhole / GBR full / GBR size-only) is then replayed through the same
warning model at the calibrated focal length. Each radar sample with a
vehicle is paired with the fastest-closing vision track at that time.

Usage: python scripts/eval_closing_radar.py data/varia/staines_1080p.mp4 data/varia/datchet_1080p.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.config import MODELS_DIR, ROOT, Camera, load_calibration  # noqa: E402
from cyclevision.detect import VehicleDetector  # noqa: E402
from cyclevision.distance import DistanceEstimator  # noqa: E402
from cyclevision.pipeline import box_reliable  # noqa: E402
from cyclevision.warn import WarningModel  # noqa: E402
from varia_overlay import load_csv  # noqa: E402


def tracked_boxes(video, det):
    """Run detection + tracking once over a video and cache the per-frame boxes as JSON."""
    cache = ROOT / "outputs" / "box_cache" / f"{Path(video).stem}_{Path(det.weights).stem}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    det.reset_tracker()
    frames, idx = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append({"t": idx / fps, "d": [[x.track_id, x.cls, list(x.box)] for x in det.track(f) if x.track_id is not None]})
        idx += 1
    out = {"W": W, "H": H, "frames": frames}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def replay(data, est):
    """Feed cached boxes through one distance estimator and the warning model; return per-frame closing speeds."""
    W, H = data["W"], data["H"]
    warn = WarningModel()
    out = []
    for fr in data["frames"]:
        ds = est.estimate_many([b for _, _, b in fr["d"]], [c for _, c, _ in fr["d"]])
        out.append((fr["t"], [warn.update(i, fr["t"], d, reliable=box_reliable(b, W, H, c)).closing_mps
                              for (i, c, b), d in zip(fr["d"], ds)]))
    return out


def score(radar, vision):
    """Pair each radar sample with the fastest-closing vision track at that time; return MAE, bias and miss count."""
    ts = np.array([t for t, _ in vision])
    err, miss = [], 0
    for r in radar:
        if r["closing_mps"] is None or r["closing_mps"] <= 0.5:
            continue
        c = [x for x in vision[int(np.abs(ts - r["t_s"]).argmin())][1] if x is not None and x > 0.5]
        if not c:
            miss += 1
            continue
        err.append(max(c) - r["closing_mps"])
    e = np.array(err)
    return {"n": len(e), "missed": miss, "mae_mps": float(np.abs(e).mean()) if len(e) else None,
            "bias_mps": float(e.mean()) if len(e) else None,
            "median_abs_mps": float(np.median(np.abs(e))) if len(e) else None}


def main():
    """Score pinhole, full GBR and size-only GBR closing speeds against the radar for each video."""
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--weights")
    a = ap.parse_args()
    det = VehicleDetector(a.weights)
    calib = load_calibration()
    methods = {"pinhole": None, "gbr_full": MODELS_DIR / "distance_gbr.joblib",
               "gbr_size": MODELS_DIR / "distance_gbr_size.joblib"}
    report = {"detector": Path(det.weights).name, "focal_px_1080p": calib.get("focal_px_1080p")}
    for v in a.videos:
        data = tracked_boxes(v, det)
        radar = load_csv(Path(v).with_name(Path(v).stem + "_overlay.csv"))
        cam = Camera(1920, 1080, focal_px=calib.get("focal_px_1080p"),
                     horizon_frac=calib.get("horizon_frac", 0.43)).scaled(data["W"], data["H"])
        report[Path(v).stem] = {}
        for name, path in methods.items():
            if path is not None and not Path(path).exists():
                continue
            s = score(radar, replay(data, DistanceEstimator(cam, path)))
            report[Path(v).stem][name] = s
            print(f"{Path(v).stem:15s} {name:9s} n={s['n']:3d} missed={s['missed']:3d} "
                  f"MAE={s['mae_mps'] if s['mae_mps'] is None else round(s['mae_mps'], 2)} m/s "
                  f"bias={s['bias_mps'] if s['bias_mps'] is None else round(s['bias_mps'], 2)}")
    (ROOT / "outputs" / f"closing_vs_radar_{Path(det.weights).stem}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
