"""Train (fine-tune) the YOLOv8 vehicle or plate detector.

  python scripts/train_detector.py vehicles   # YOLOv8s, 15 epochs @640 on data/bdd_vehicles
  python scripts/train_detector.py plates     # YOLOv8n, 30 epochs @512 on data/plates

Defaults are the settings used in the report (sized for a 4 GB GPU; about 3.3 h and
2.2 h on a Quadro P1000). Any of them can be overridden, e.g. --epochs 30 --batch 16.
An interrupted run resumes from runs/<name>/weights/last.pt. The best checkpoint is
copied to models/, where the pipeline picks it up automatically.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
JOBS = {
    "vehicles": dict(model="yolov8s.pt", data="data/bdd_vehicles/bdd_vehicles.yaml", epochs=15, imgsz=640,
                     batch=8, name="bdd_v8s", out="vehicle_yolov8s_bdd.pt"),
    "plates": dict(model="yolov8n.pt", data="data/plates/plates.yaml", epochs=30, imgsz=512, batch=12,
                   name="plates_v8n", out="plate_yolov8n.pt"),
}


def epochs_done(run: Path) -> int:
    """Number of finished epochs, from the run's results.csv (0 if none)."""
    csv = run / "results.csv"
    return max(0, len(csv.read_text().splitlines()) - 1) if csv.exists() else 0


def main():
    """Parse arguments, train or resume, and copy best.pt into models/."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=sorted(JOBS))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps")
    a = ap.parse_args()
    job = dict(JOBS[a.job])
    for k in ("epochs", "imgsz", "batch"):
        if getattr(a, k) is not None:
            job[k] = getattr(a, k)

    run = ROOT / "runs" / job["name"]
    last = run / "weights" / "last.pt"
    if last.exists() and epochs_done(run) < job["epochs"]:  # interrupted run -> resume
        YOLO(str(last)).train(resume=True)
    else:
        # starts from COCO-pretrained weights (downloaded by ultralytics if not in models/)
        start = ROOT / "models" / job["model"]
        YOLO(str(start) if start.exists() else job["model"]).train(
            data=str(ROOT / job["data"]), epochs=job["epochs"], imgsz=job["imgsz"], batch=job["batch"],
            workers=a.workers, seed=a.seed, device=a.device,
            cos_lr=True,       # cosine LR decay: smoother end of a short schedule
            close_mosaic=3,    # last 3 epochs without mosaic, so the model sees whole 16:9 frames
            amp=True, plots=True, project=str(ROOT / "runs"), name=job["name"], exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", ROOT / "models" / job["out"])
    print("best weights ->", ROOT / "models" / job["out"])


if __name__ == "__main__":  # guard required: Python 3.14 dataloader workers use forkserver
    main()
