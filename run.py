"""Command-line pipeline.

  python run.py --video data/varia/windsor_720p.mp4 --out outputs/windsor
  python run.py --image street.jpg --out outputs/img
  python run.py --images demo_folder/ --out outputs/demo      # a folder of images (Dec 15 demo)

Uses fine-tuned weights in models/ when present. Otherwise it falls back to
COCO YOLOv8s, the classical plate detector and pinhole distance, so it runs
before any training has been done.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from cyclevision.pipeline import Pipeline, PipelineConfig

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    """Parse arguments and run the pipeline on a video, one image, or a folder of images."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video")
    g.add_argument("--image")
    g.add_argument("--images", help="folder of images")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--vehicle_weights")
    ap.add_argument("--plate_weights")
    ap.add_argument("--ocr", default="rapid", choices=["rapid", "easyocr", "paddle", "none"])
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--max_seconds", type=float)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--focal_px_1080p", type=float, help="override calibrated focal length")
    ap.add_argument("--device", default=None, help="e.g. cpu, 0")
    a = ap.parse_args()

    cfg = PipelineConfig(vehicle_weights=a.vehicle_weights, plate_weights=a.plate_weights,
                         ocr_engine=a.ocr, stride=a.stride, max_seconds=a.max_seconds,
                         imgsz=a.imgsz, focal_px_1080p=a.focal_px_1080p, device=a.device)
    pipe = Pipeline(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.video:
        def prog(f, msg):
            print(f"\r{msg} ({100 * f:.0f}%)", end="", flush=True)
        s = pipe.process_video(a.video, out, prog)
        print()
        print(f"annotated video: {s['annotated_video']}")
        print(f"{s['frames_processed']} frames in {s['seconds']} s ({s['fps_processing']} fps); "
              f"distance={s['distance_method']} plates={s['plate_method']} detector={Path(s['detector']).name}")
        print(f"{len(s['incidents'])} incidents -> {out/'incidents'}")
        for r in s["incidents"]:
            print(f"  #{r['track_id']:>4} {r['class']:<10} {r['color']:<7} min {r['min_distance_m']:>5} m "
                  f"risk={r['max_risk']:<6} plate={r['plate_text'] or '-'}")
        return

    paths = [Path(a.image)] if a.image else sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXTS)
    all_rows, times = {}, []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print("skip", p)
            continue
        t0 = time.time()
        vis, rows = pipe.process_image(img)
        times.append(time.time() - t0)
        cv2.imwrite(str(out / f"{p.stem}_annotated.jpg"), vis)
        all_rows[p.name] = rows
        print(f"{p.name}: " + ", ".join(f"{r['cls']} {r['distance_m']}m {r['risk']}"
                                         + (f" [{r['plate_text']}]" if r['plate_text'] else "") for r in rows))
    (out / "detections.json").write_text(json.dumps(all_rows, indent=2))
    if times:
        print(f"mean time per image: {1000 * sum(times) / len(times):.0f} ms; results in {out}")


if __name__ == "__main__":
    main()
