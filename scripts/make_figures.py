"""Make the report figures from the final pipeline outputs (run after scripts/reproduce.sh).

  python scripts/make_figures.py --out report/figures

Reads outputs/final_*/ (frames.json, summary.json, incidents/, annotated videos) and the
radar readings in data/varia/*_overlay.csv. Writes:
  examples.jpg     annotated Varia frames (a HIGH alarm in day and at night, parked cars)
  closing.pdf      vision closing speed vs the Varia radar over time
  partial_view.pdf distance of a parked car entering from the frame edge: GBR vs pinhole
  parked_seq.jpg   the same car in four frames, box drawn as used (green) or ignored (red)
  alarms.pdf       warned vehicles per clip under each version of our warning rules
                   (numbers also in outputs/alarm_ablation.csv)
  calibration.pdf  radar vs vision closing speed at the lens-spec focal length
  plate_det.jpg    plate detector examples (copied from outputs/plates_clean/)
  plates_uk.jpg    UK plate crops from the Varia clips with the OCR read
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cyclevision.config import Camera, load_calibration  # noqa: E402
from cyclevision.distance import DistanceEstimator  # noqa: E402
from cyclevision.pipeline import box_reliable, touches_border  # noqa: E402
from cyclevision.warn import WarningModel, static_risk  # noqa: E402
from calibrate_focal_radar import F0_1080, pair  # noqa: E402
from varia_overlay import load_csv  # noqa: E402

CLIPS = ["staines_1080p", "datchet_1080p", "windsor_720p"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def run_dir(clip: str) -> Path:
    """Output folder of the final run on one clip."""
    return ROOT / "outputs" / f"final_{clip}"


def frame_at(clip: str, t: float) -> np.ndarray:
    """Annotated frame of a final run at time t (seconds)."""
    cap = cv2.VideoCapture(str(run_dir(clip) / f"{clip}_annotated.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"no frame at {t}s in {clip}")
    return img


def high_moment(clip: str) -> float:
    """Middle of the longest run of consecutive frames with a HIGH-risk vehicle."""
    best, run = (0, 0.0), []
    for fr in json.loads((run_dir(clip) / "frames.json").read_text()):
        if any(v["risk"] == "high" for v in fr["vehicles"]):
            run.append(fr["t"])
            if len(run) > best[0]:
                best = (len(run), run[len(run) // 2])
        else:
            run = []
    if not best[0]:
        raise ValueError(f"no HIGH frame in {clip}")
    return best[1]


def examples(out: Path):
    """2x2 grid: day HIGH alarm, night HIGH alarm, and two parked-car street frames (no alarm)."""
    tiles = [frame_at("staines_1080p", high_moment("staines_1080p")),
             frame_at("datchet_1080p", high_moment("datchet_1080p")),
             frame_at("windsor_720p", 9.0), frame_at("windsor_720p", 16.0)]
    # crop the Varia status bar (bottom ~6%): it shows date and GPS position
    tiles = [cv2.resize(t[:int(0.94 * t.shape[0])], (960, 508), interpolation=cv2.INTER_AREA) for t in tiles]
    for t, lab in zip(tiles, "abcd"):
        cv2.putText(t, f"({lab})", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(t, f"({lab})", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(out / "examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def closing(out: Path):
    """Radar closing speed vs the fastest-closing vision track, per clip with radar."""
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.9), sharex=True)
    for ax, clip, title in zip(axes, ["staines_1080p", "datchet_1080p"], ["Staines (day)", "Datchet (night)"]):
        radar = [r for r in load_csv(ROOT / "data" / "varia" / f"{clip}_overlay.csv")]
        rt = [r["t_s"] for r in radar if r["closing_mps"] is not None]
        rc = [r["closing_mps"] for r in radar if r["closing_mps"] is not None]
        frames = json.loads((run_dir(clip) / "frames.json").read_text())
        vt, vc = [], []
        for fr in frames:
            c = [v["closing_mps"] for v in fr["vehicles"] if v["closing_mps"] is not None and v["closing_mps"] > 0.5]
            vt.append(fr["t"])
            vc.append(max(c) if c else np.nan)
        ax.plot(vt, vc, lw=0.8, color="#d62728", label="vision (max over tracks)")
        ax.scatter(rt, rc, s=5, color="#1f77b4", zorder=3, label="Varia radar")
        ax.set_ylabel("closing (m/s)")
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_ylim(0, 25)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(fontsize=6.5, loc="upper right", frameon=False)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout(h_pad=0.3)
    fig.savefig(out / "closing.pdf")
    plt.close(fig)


def partial_view(out: Path, clip: str = "windsor_720p"):
    """Distance of one parked car entering from the left edge, by method, with gated frames shaded.

    Among tracks that enter at the left border as a narrow (partial-view) box, picks the one
    whose regressor distance falls most in its first 0.7 s: the false "approach" that the
    shape gate removes.
    """
    frames = json.loads((run_dir(clip) / "frames.json").read_text())
    W, H = json.loads((run_dir(clip) / "summary.json").read_text())["resolution"]
    tracks: dict[int, list] = {}
    for fr in frames:
        for v in fr["vehicles"]:
            if v["id"] is not None and v["cls"] == "car":
                tracks.setdefault(v["id"], []).append((fr["t"], v["box"]))

    def narrow_edge_start(tr):
        (_, b) = tr[0]
        return b[0] < 0.03 * W and (b[2] - b[0]) < 0.6 * (b[3] - b[1])

    cands = [tr for tr in tracks.values() if narrow_edge_start(tr) and tr[-1][0] - tr[0][0] > 1.0]
    if not cands:
        print("no partial-view track found; skipping partial_view.pdf")
        return None
    calib = load_calibration()
    cam = Camera(1920, 1080, focal_px=calib.get("focal_px_1080p"),
                 horizon_frac=calib.get("horizon_frac", 0.43)).scaled(W, H)
    gbr, pin = DistanceEstimator(cam), DistanceEstimator(cam, None)

    def early_drop(tr):
        d = gbr.estimate_many([b for _, b in tr[:21]], ["car"] * min(len(tr), 21))
        return max(d[:5]) - min(d)

    tr = max(cands, key=early_drop)[:45]  # first 1.5 s of the track
    t = np.array([p[0] for p in tr]) - tr[0][0]
    boxes = [p[1] for p in tr]
    dg = gbr.estimate_many(boxes, ["car"] * len(boxes))
    dp = pin.estimate_many(boxes, ["car"] * len(boxes))
    gated = [not box_reliable(b, W, H, "car") for b in boxes]
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    for ti, g in zip(t, gated):
        if g:
            ax.axvspan(ti - 1 / 60, ti + 1 / 60, color="0.85", lw=0)
    ax.plot(t, dg, color="#d62728", lw=1, label="GBR (size-only)")
    ax.plot(t, dp, color="#1f77b4", lw=1, label="pinhole")
    ax.set_xlabel("time since the car entered the frame (s)")
    ax.set_ylabel("distance (m)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(out / "partial_view.pdf")
    plt.close(fig)
    print(f"partial_view: track starts at {tr[0][0]:.2f}s, {sum(gated)} of {len(gated)} frames gated")
    return tr, gated


def parked_seq(out: Path, tr: list, gated: list, clip: str = "windsor_720p", picks=(0, 6, 12, 24)):
    """Four raw frames of the partial-view track, cropped to the same region.

    The tracked box (what the pipeline uses) is green if it feeds the closing speed and red
    if the box check ignores it; the raw detector box on the same frame is drawn thin yellow.
    ByteTrack's Kalman filter smooths the box shape, so while a car sweeps into view the
    tracked box lags behind the detection and is much narrower.
    """
    from cyclevision.detect import VehicleDetector
    from cyclevision.metrics import iou
    det = VehicleDetector()
    boxes = [tr[i][1] for i in picks]
    x1 = max(0, int(min(b[0] for b in boxes)) - 20)
    y1 = max(0, int(min(b[1] for b in boxes)) - 20)
    x2 = int(max(b[2] for b in boxes)) + 20
    y2 = int(max(b[3] for b in boxes)) + 20
    cap = cv2.VideoCapture(str(ROOT / "data" / "varia" / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wanted = {int(round(tr[i][0] * fps)): i for i in picks}
    frames, idx = {}, 0
    while len(frames) < len(wanted):  # read sequentially: seeking in MP4 lands on the wrong frame
        ok, img = cap.read()
        if not ok:
            break
        if idx in wanted:
            frames[wanted[idx]] = img
        idx += 1
    tiles = []
    for i in picks:
        t, b = tr[i]
        img = frames[i].copy()
        raw = [d.box for d in det.detect(frames[i])]
        if raw:
            r = max(raw, key=lambda rb: iou(rb, b))
            if iou(r, b) > 0.1:
                cv2.rectangle(img, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), (0, 230, 255), 2)
        col = (40, 40, 230) if gated[i] else (60, 200, 60)
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 3)
        crop = img[y1:y2, x1:min(x2, img.shape[1])]
        crop = cv2.resize(crop, (360, int(360 * crop.shape[0] / crop.shape[1])))
        lab = f"+{t - tr[0][0]:.1f} s  {'ignored' if gated[i] else 'used'}"
        cv2.putText(crop, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(crop, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    cap.release()
    h = min(t.shape[0] for t in tiles)
    cv2.imwrite(str(out / "parked_seq.jpg"), np.hstack([t[:h] for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 90])


RULES = {  # label -> which boxes may feed the closing-speed estimate (None = distance-only rules)
    "distance only": None,
    "motion": lambda b, c, W, H: True,
    "+ border/size check": lambda b, c, W, H: not touches_border(b, W, H) and b[3] - b[1] >= 20 * H / 1080,
    "+ shape check (final)": lambda b, c, W, H: box_reliable(b, W, H, c),
}


def alarm_ablation(out: Path, min_obs: int = 8):
    """Replay the saved tracks of each final run under each version of the warning rules.

    Counts vehicles (tracks seen in >= min_obs frames, as in the incident recorder) that reach
    HIGH, and that reach MEDIUM or HIGH. The final rule set reproduces the pipeline's HIGH alarms.
    """
    calib = load_calibration()
    rows = []
    for clip in ["staines_1080p", "windsor_720p", "datchet_1080p"]:
        frames = json.loads((run_dir(clip) / "frames.json").read_text())
        W, H = json.loads((run_dir(clip) / "summary.json").read_text())["resolution"]
        cam = Camera(1920, 1080, focal_px=calib.get("focal_px_1080p"),
                     horizon_frac=calib.get("horizon_frac", 0.43)).scaled(W, H)
        est = DistanceEstimator(cam)
        for name, rule in RULES.items():
            warn, seen, high, warned = WarningModel(), {}, set(), set()
            for fr in frames:
                vs = [v for v in fr["vehicles"] if v["id"] is not None]
                for v, d in zip(vs, est.estimate_many([v["box"] for v in vs], [v["cls"] for v in vs])):
                    seen[v["id"]] = seen.get(v["id"], 0) + 1
                    if rule is None:
                        risk = static_risk(d)
                    else:
                        risk = warn.update(v["id"], fr["t"], d, reliable=rule(v["box"], v["cls"], W, H)).risk
                    if seen[v["id"]] >= min_obs and risk != "low":
                        warned.add(v["id"])
                        if risk == "high":
                            high.add(v["id"])
            rows.append({"clip": clip.split("_")[0], "rules": name, "high": len(high), "medium_or_high": len(warned)})
    with open(ROOT / "outputs" / "alarm_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
    names, clips = list(RULES), ["staines", "windsor", "datchet"]
    colors = {"staines": "#4c72b0", "windsor": "#dd8452", "datchet": "#55a868"}
    x = np.arange(len(names))
    for ax, key, title in zip(axes, ["high", "medium_or_high"], ["HIGH", "MEDIUM or HIGH"]):
        for k, c in enumerate(clips):
            vals = [next(r[key] for r in rows if r["clip"] == c and r["rules"] == n) for n in names]
            ax.bar(x + (k - 1) * 0.26, vals, 0.26, color=colors[c], label=c)
        ax.set_xticks(x, ["dist.\nonly", "motion", "+edge,\nsize", "+shape"], fontsize=6)
        ax.set_title(title, fontsize=8, pad=2)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
    axes[0].set_ylabel("vehicles warned")
    axes[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(out / "alarms.pdf")
    plt.close(fig)
    for r in rows:
        print("ablation", r)


def calibration(out: Path):
    """Radar closing speed vs vision closing speed computed at the lens-spec focal length f0."""
    cal = json.loads((ROOT / "outputs" / "radar_calibration.json").read_text())
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    for clip, col, lab in [("staines_1080p", "#4c72b0", "Staines (day)"), ("datchet_1080p", "#55a868", "Datchet (night)")]:
        cache = ROOT / "outputs" / "calib_cache" / f"{clip}_{Path(cal['detector']).stem}.json"
        vision = json.loads(cache.read_text())
        pairs, _ = pair(load_csv(ROOT / "data" / "varia" / f"{clip}_overlay.csv"), vision)
        ax.scatter([v for _, v in pairs], [r for r, _ in pairs], s=7, color=col, label=lab, alpha=0.8)
    xs = np.linspace(0, 3.5, 10)
    ax.plot(xs, xs, "k:", lw=0.8, label="lens spec ($f_0$ = %d px)" % round(F0_1080))
    ax.plot(xs, cal["scale_all"] * xs, color="#c44e52", lw=1,
            label="calibrated (x%.2f, f = %d px)" % (cal["scale_all"], round(cal["focal_px_1080p"])))
    ax.set_xlabel("vision closing speed at $f_0$ (m/s)")
    ax.set_ylabel("radar closing speed (m/s)")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 18)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(out / "calibration.pdf")
    plt.close(fig)


def plates_uk(out: Path, cols: int = 4):
    """Grid of the plate crops saved with each Varia incident, captioned with the OCR read."""
    tiles = []
    for clip in ["windsor_720p", "staines_1080p", "datchet_1080p"]:
        for r in json.loads((run_dir(clip) / "summary.json").read_text())["incidents"]:
            if not r.get("plate_crop"):
                continue
            im = cv2.imread(str(run_dir(clip) / "incidents" / r["plate_crop"]))
            im = cv2.resize(im, (240, max(1, int(240 * im.shape[0] / im.shape[1]))))[:80]
            t = np.full((112, 250, 3), 255, np.uint8)
            t[:im.shape[0], :im.shape[1]] = im
            cv2.putText(t, r["plate_text"] or "(no read)", (4, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 0, 160), 2, cv2.LINE_AA)
            tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full((112, 250, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out / "plates_uk.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    """Write all figures to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "report" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    examples(out)
    closing(out)
    res = partial_view(out)
    if res:
        parked_seq(out, *res)
    alarm_ablation(out)
    calibration(out)
    src = ROOT / "outputs" / "plates_clean" / "plate_examples.jpg"
    if src.exists():
        shutil.copy(src, out / "plate_det.jpg")
    plates_uk(out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
