"""Gradio demo: upload a rear-camera video (or image), process it, then show the result.

  python app.py            # local, http://127.0.0.1:7860
  python app.py --share    # public link
  python app.py --device mps   # pick the device (cpu, 0, mps)
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

from cyclevision.pipeline import Pipeline, PipelineConfig

ROOT = Path(__file__).resolve().parent
EXAMPLES = sorted(str(p) for p in (ROOT / "data" / "varia").glob("*.mp4"))
_PIPE: dict[str, Pipeline] = {}


DEVICE: str | None = None  # set from --device


def get_pipe(ocr: str) -> Pipeline:
    """Return a cached Pipeline for this OCR engine (only one is kept loaded, to fit a small GPU)."""
    if ocr not in _PIPE:
        _PIPE.clear()  # keep only one loaded on a small GPU
        _PIPE[ocr] = Pipeline(PipelineConfig(ocr_engine=ocr, device=DEVICE))
    return _PIPE[ocr]


INC_COLS = ["track_id", "class", "color", "plate_text", "min_distance_m", "distance_band",
            "max_closing_speed_mps", "min_time_to_pass_s", "max_risk", "first_seen_s", "reason"]


def run_video(video, stride, max_seconds, ocr, progress=gr.Progress()):
    """Gradio callback: process an uploaded video; return the annotated video, summary, incident table, evidence gallery and files."""
    if not video:
        raise gr.Error("Upload a video first")
    pipe = get_pipe(ocr)
    pipe.cfg.stride = int(stride)
    pipe.cfg.max_seconds = float(max_seconds) if max_seconds else None
    out = Path(tempfile.mkdtemp(prefix="cyclevision_"))
    progress(0, desc="loading")
    s = pipe.process_video(video, out, lambda f, m: progress(f, desc=m))
    inc = s["incidents"]
    df = pd.DataFrame(inc)[INC_COLS] if inc else pd.DataFrame(columns=INC_COLS)
    gallery = []
    for r in inc:
        cap = f"#{r['track_id']} {r['class']} {r['color']} | {r['plate_text'] or 'no plate read'} | " \
              f"min {r['min_distance_m']} m | {r['max_risk']}"
        if r["snapshot"]:
            gallery.append((str(out / "incidents" / r["snapshot"]), cap))
        if r["plate_crop"]:
            gallery.append((str(out / "incidents" / r["plate_crop"]), f"plate #{r['track_id']}: {r['plate_text'] or '?'}"))
    info = (f"**{s['frames_processed']} frames** in {s['seconds']} s ({s['fps_processing']} fps) · "
            f"detector `{Path(s['detector']).name}` · distance `{s['distance_method']}` "
            f"(f = {s['focal_px']} px) · plates `{s['plate_method']}` · **{len(inc)} incidents**")
    files = [str(out / "incidents" / "incidents.json"), str(out / "summary.json")]
    files += [str(out / "incidents" / r["clip"]) for r in inc if r.get("clip")]
    return s["annotated_video"], info, df, gallery, files


def run_image(img, ocr):
    """Gradio callback: process one uploaded image; return the annotated image, detections table and timing."""
    if img is None:
        raise gr.Error("Upload an image first")
    pipe = get_pipe(ocr)
    t0 = time.time()
    vis, rows = pipe.process_image(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["cls", "distance_m", "risk"])
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), df, f"{1000 * (time.time() - t0):.0f} ms"


def build() -> gr.Blocks:
    """Build the two-tab (video / image) Gradio interface."""
    with gr.Blocks(title="Vision-only rear safety light") as demo:
        gr.Markdown("## Vision-only rear safety light\nVehicle detection, distance, closing speed and risk, "
                    "plus plate capture, from a rear bike camera (16:9 Varia-style footage).")
        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    vin = gr.Video(label="Rear-camera video", sources=["upload"])
                    with gr.Row():
                        stride = gr.Slider(1, 4, 1, step=1, label="Process every Nth frame")
                        maxs = gr.Number(0, label="Max seconds (0 = all)")
                    ocr = gr.Radio(["rapid", "easyocr", "none"], value="rapid", label="Plate OCR")
                    btn = gr.Button("Run", variant="primary")
                    if EXAMPLES:
                        gr.Examples(EXAMPLES, inputs=vin)
                with gr.Column(scale=2):
                    vout = gr.Video(label="Annotated")
                    info = gr.Markdown()
            table = gr.Dataframe(label="Incidents", wrap=True)
            gal = gr.Gallery(label="Evidence (snapshot + plate crop)", columns=6, height=260)
            files = gr.File(label="Downloads (JSON + incident clips)", file_count="multiple")
            btn.click(run_video, [vin, stride, maxs, ocr], [vout, info, table, gal, files])
        with gr.Tab("Image"):
            with gr.Row():
                iin = gr.Image(label="Image", type="numpy")
                iout = gr.Image(label="Result")
            iocr = gr.Radio(["rapid", "easyocr", "none"], value="rapid", label="Plate OCR")
            ibtn = gr.Button("Run", variant="primary")
            itab = gr.Dataframe(label="Detections")
            itime = gr.Markdown()
            ibtn.click(run_image, [iin, iocr], [iout, itab, itime])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps (default: auto)")
    a = ap.parse_args()
    DEVICE = a.device
    build().queue().launch(share=a.share, server_port=a.port)
