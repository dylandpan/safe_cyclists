"""Evaluate trained models on held-out test splits and write the report tables.

  python scripts/evaluate_all.py vehicles   -> outputs/vehicle_map50.csv
  python scripts/evaluate_all.py plates     -> outputs/plates/plate_ap.json + plate_examples.jpg
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
COCO2OURS = {2: "car", 7: "truck", 5: "bus", 3: "motorcycle", 1: "bicycle"}


def vehicles():
    """mAP@0.5 per class on the BDD test split: COCO YOLOv8s vs the fine-tuned model -> outputs/vehicle_map50.csv."""
    d = ROOT / "data" / "bdd_vehicles"
    kw = dict(split="test", imgsz=640, rect=True, batch=8, plots=True, project=str(ROOT / "runs"), exist_ok=True)
    mb = YOLO(str(ROOT / "models" / "yolov8s.pt")).val(data=str(d / "bdd_test_cocoids.yaml"), name="eval_baseline_coco", **kw)
    base = {COCO2OURS[c]: mb.box.ap50[i] for i, c in enumerate(mb.box.ap_class_index) if c in COCO2OURS}
    base["all"] = sum(base.values()) / len(base)  # mean over our 5 classes only
    ft_model = YOLO(str(ROOT / "models" / "vehicle_yolov8s_bdd.pt"))
    mf = ft_model.val(data=str(d / "bdd_vehicles.yaml"), name="eval_finetuned", **kw)
    ft = {ft_model.names[c]: mf.box.ap50[i] for i, c in enumerate(mf.box.ap_class_index)}
    ft["all"] = mf.box.map50
    tab = pd.DataFrame({"COCO YOLOv8s (baseline)": base, "BDD fine-tuned YOLOv8s": ft})
    tab["gain"] = tab.iloc[:, 1] - tab.iloc[:, 0]
    tab = tab.round(3)
    OUT.mkdir(exist_ok=True)
    tab.to_csv(OUT / "vehicle_map50.csv")
    print(tab.to_string())


def plates():
    """Plate AP@0.5, classical vs YOLOv8n, on the full and the de-duplicated test split."""
    m = YOLO(str(ROOT / "models" / "plate_yolov8n.pt")).val(
        data=str(ROOT / "data" / "plates" / "plates.yaml"), split="test", imgsz=512, batch=16,
        project=str(ROOT / "runs"), name="eval_plates", exist_ok=True)
    print("YOLOv8n plate test mAP@0.5 (ultralytics):", m.box.map50)
    for data, tag in ((ROOT / "data" / "plates", "plates"), (ROOT / "data" / "plates_clean", "plates_clean")):
        if not data.exists():
            continue
        subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_plate_classical.py"), "--data", str(data),
                        "--split", "test", "--yolo", str(ROOT / "models" / "plate_yolov8n.pt"), "--out", str(OUT / tag)],
                       check=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["vehicles", "plates"])
    {"vehicles": vehicles, "plates": plates}[ap.parse_args().what]()
