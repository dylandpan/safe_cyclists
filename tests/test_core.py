"""Unit tests for the parts that don't need model weights."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cyclevision.color import dominant_color, hsv_to_name
from cyclevision.config import Camera, distance_band
from cyclevision.distance import DistanceEstimator, make_features, pinhole_distance
from cyclevision.incident import IncidentRecorder
from cyclevision.metrics import average_precision, levenshtein, ocr_scores
from cyclevision.ocr import clean_text, is_valid_uk
from cyclevision.plates import classical_plates
from cyclevision.warn import WarningModel, risk_level, static_risk


# ---------------- distance ----------------
def test_pinhole_inverse_to_box_height():
    cam = Camera(focal_px=1000)
    d1 = pinhole_distance((0, 0, 100, 100), "car", cam)
    d2 = pinhole_distance((0, 0, 100, 200), "car", cam)
    assert d1 == pytest.approx(15.0)
    assert d2 == pytest.approx(d1 / 2)


def test_camera_scaling_keeps_fov():
    c = Camera(1920, 1080, focal_px=1300)
    c720 = c.scaled(1280, 720)
    assert c720.focal_px == pytest.approx(1300 * 1280 / 1920)
    # same box, scaled to 720p, must give the same pinhole distance
    b1080 = (900, 500, 1000, 600)
    b720 = tuple(v * 720 / 1080 for v in b1080)
    assert pinhole_distance(b1080, "car", c) == pytest.approx(pinhole_distance(b720, "car", c720))


def test_features_are_resolution_invariant():
    f1 = make_features(np.array([[900, 500, 1000, 600]]), ["car"], 1300, 960, 464.4, 0.75)
    s = 720 / 1080
    f2 = make_features(np.array([[900 * s, 500 * s, 1000 * s, 600 * s]]), ["car"], 1300 * s, 960 * s, 464.4 * s, 0.75)
    np.testing.assert_allclose(f1, f2)


def test_estimator_falls_back_to_pinhole(tmp_path):
    est = DistanceEstimator(Camera(focal_px=1000), model_path=tmp_path / "missing.joblib")
    assert est.method == "pinhole"
    assert est.estimate((0, 0, 100, 100), "car") == pytest.approx(15.0)


def test_distance_band():
    assert distance_band(5) == "near" and distance_band(20) == "mid" and distance_band(80) == "far"


# ---------------- warning ----------------
def test_approaching_car_becomes_high_risk():
    w = WarningModel()
    st = None
    for k in range(46):  # car closing at 10 m/s from 40 m, 30 fps (1.5 s)
        t = k / 30
        st = w.update(1, t, 40 - 10 * t)
    assert st.closing_mps == pytest.approx(10, rel=0.25)
    assert st.risk in ("medium", "high")
    for k in range(46, 90):
        t = k / 30
        st = w.update(1, t, 40 - 10 * t)
    assert st.risk == "high" and st.ttp_s < 3


def test_parked_car_is_low_risk():
    w = WarningModel()
    for k in range(60):  # rider moves away from a parked car: distance grows
        st = w.update(2, k / 30, 4 + 4 * k / 30)
    assert st.risk == "low"
    assert risk_level(3.0, None, None) == "low"
    assert static_risk(3.0) == "high"


# ---------------- OCR text ----------------
def test_uk_cleanup():
    assert clean_text("rf68 xku") == "RF68XKU"
    assert clean_text("RF6B XKU") == "RF68XKU"  # B in digit slot -> 8
    assert clean_text("0L04PER") == "OL04PER"  # 0 in letter slot -> O
    assert is_valid_uk("CL04PER") and not is_valid_uk("CL04PE")


def test_ocr_scores():
    assert levenshtein("ABC", "ABD") == 1
    s = ocr_scores(["AB12CDE", "AB12CDF"], ["AB12CDE", "AB12CDE"])
    assert s["exact_match"] == 0.5 and s["char_accuracy"] == pytest.approx(1 - 0.5 / 7)


# ---------------- AP ----------------
def test_average_precision_perfect_and_fp():
    gts = {"a": [(0, 0, 10, 10)], "b": [(5, 5, 20, 20)]}
    perfect = {"a": [((0, 0, 10, 10), 0.9)], "b": [((5, 5, 20, 20), 0.8)]}
    assert average_precision(perfect, gts)["ap"] == pytest.approx(1.0)
    with_fp = {"a": [((0, 0, 10, 10), 0.9), ((50, 50, 60, 60), 0.95)], "b": [((5, 5, 20, 20), 0.8)]}
    assert average_precision(with_fp, gts)["ap"] < 1.0


# ---------------- plates / colour ----------------
def _synthetic_car():
    img = np.full((300, 400, 3), (40, 40, 160), np.uint8)  # red-ish car body (BGR)
    img[200:240, 120:280] = 255  # white plate, 4:1
    import cv2
    cv2.putText(img, "AB12CDE", (128, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return img


def test_classical_plate_finds_plate():
    res = classical_plates(_synthetic_car())
    assert res, "no plate found"
    (x1, y1, x2, y2), s = res[0]
    from cyclevision.metrics import iou
    assert iou((x1, y1, x2, y2), (120, 200, 280, 240)) > 0.5


def test_dominant_color():
    img = np.full((100, 100, 3), (30, 30, 200), np.uint8)
    assert dominant_color(img)[0] == "red"
    assert hsv_to_name(0, 0, 20) == "black"
    assert hsv_to_name(110, 200, 200) == "blue"


# ---------------- incident record ----------------
def test_incident_record_written(tmp_path):
    rec = IncidentRecorder(tmp_path, fps=10, pre_s=1, post_s=0.5, min_obs=3, source="unit.mp4")
    frame = np.zeros((360, 640, 3), np.uint8)
    plate = np.full((20, 80, 3), 255, np.uint8)
    for k in range(30):
        t = k / 10
        rec.update(t, 7, "car", 30 - t * 9, 9.0, (30 - t * 9) / 9, "high" if t > 1 else "medium",
                   frame, (100, 100, 200, 180), "red",
                   ("AB12CDE", 0.9, 100.0, plate) if k == 20 else None)
        rec.push_frame(t, frame)
    # a short, low-risk track without plate must not be recorded
    rec.update(0.0, 8, "car", 40, None, None, "low", frame, (0, 0, 10, 10))
    out = rec.finalize()
    assert len(out) == 1
    r = out[0]
    assert r["track_id"] == 7 and r["plate_text"] == "AB12CDE" and r["max_risk"] == "high"
    assert r["color"] == "red" and r["reason"] == "high_risk"
    for k in ("snapshot", "plate_crop", "clip"):
        assert r[k] and (tmp_path / r[k]).exists(), k
    assert json.loads((tmp_path / "track0007.json").read_text())["class"] == "car"


def test_incident_merges_split_tracks(tmp_path):
    rec = IncidentRecorder(tmp_path, fps=10, min_obs=2)
    frame = np.zeros((100, 100, 3), np.uint8)
    crop = np.full((10, 40, 3), 255, np.uint8)
    for tid, d0 in ((3, 20), (9, 10)):
        for k in range(5):
            rec.update(k / 10, tid, "car", d0 - k, 2.0, None, "medium", frame, (10, 10, 50, 50), "blue",
                       ("CL04PER", 0.8, 50.0, crop))
    out = rec.finalize()
    assert len(out) == 1 and out[0]["merged_track_ids"] == [9] and out[0]["min_distance_m"] == 6


def test_glitch_and_border_do_not_raise_risk():
    w = WarningModel()
    # steady following car at 10 m with one bad box (distance halves for a frame)
    for k in range(60):
        d = 5.0 if k == 40 else 10.0
        st = w.update(3, k / 30, d)
    assert st.risk == "low"
    # a parked car sliding in from the edge: clipped boxes are marked unreliable
    w2 = WarningModel()
    for k in range(15):
        st = w2.update(4, k / 30, 20 - k, reliable=False)
    assert st.risk == "low" and st.closing_mps is None


def test_touches_border():
    from cyclevision.pipeline import touches_border
    assert touches_border((0, 100, 200, 300), 1280, 720)
    assert not touches_border((300, 100, 500, 300), 1280, 720)


def test_partial_view_box_unreliable():
    from cyclevision.pipeline import box_reliable
    # Windsor #139 entering from the left edge: tall, narrow car box (side view)
    assert not box_reliable((25, 250, 77, 503), 1280, 720, "car")
    assert box_reliable((300, 250, 500, 380), 1280, 720, "car")
    assert box_reliable((300, 200, 360, 360), 1280, 720, "bicycle")  # bikes are tall


def test_reading_order_two_line_plate():
    from cyclevision.ocr import reading_order
    # bottom line listed first and further left: must still read top line first
    items = [([[0, 50], [80, 50], [80, 90], [0, 90]], "22189", 0.9),
             ([[10, 0], [70, 0], [70, 40], [10, 40]], "59T1", 0.8)]
    text, conf = reading_order(items)
    assert text == "59T122189" and conf == pytest.approx(0.85)
