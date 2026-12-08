"""Local (small-GPU) training runs that replace the Colab notebooks.

  python scripts/train_local.py plates     # YOLOv8n, 30 epochs @512
  python scripts/train_local.py vehicles   # YOLOv8s, 15 epochs @640 on data/bdd_vehicles
Resumes from runs/<name>/weights/last.pt if present. Copies best.pt to models/.
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
JOBS = {
    "plates": dict(model="yolov8n.pt", data="data/plates/plates.yaml", epochs=30, imgsz=512, batch=12,
                   name="plates_v8n", out="plate_yolov8n.pt"),
    "vehicles": dict(model="yolov8s.pt", data="data/bdd_vehicles/bdd_vehicles.yaml", epochs=15, imgsz=640,
                     batch=8, name="bdd_v8s", out="vehicle_yolov8s_bdd.pt"),
}


def main():
    job = JOBS[sys.argv[1]]
    run = ROOT / "runs" / job["name"]
    last = run / "weights" / "last.pt"
    done_epochs = max(0, len((run / "results.csv").read_text().splitlines()) - 1) if (run / "results.csv").exists() else 0
    if last.exists() and done_epochs < job["epochs"]:  # interrupted run -> resume
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(ROOT / "models" / job["model"])).train(
            data=str(ROOT / job["data"]), epochs=job["epochs"], imgsz=job["imgsz"], batch=job["batch"],
            workers=6, cos_lr=True, close_mosaic=3, seed=0, project=str(ROOT / "runs"), name=job["name"],
            exist_ok=True, plots=True, amp=True)
    shutil.copy(run / "weights" / "best.pt", ROOT / "models" / job["out"])
    print("DONE ->", ROOT / "models" / job["out"])


if __name__ == "__main__":  # required: Python 3.14 dataloader workers use forkserver
    main()
