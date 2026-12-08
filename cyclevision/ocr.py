"""Plate text reading: RapidOCR (PaddleOCR models, default), PaddleOCR or EasyOCR, with UK-format cleanup.

The Varia test footage is from the UK, where current plates are AA00AAA
(two letters, two digits, three letters). When a read has 7 characters,
letters and digits that look alike (O/0, I/1, S/5, B/8, Z/2, G/6) are fixed
by position. Other strings are returned uppercase with non-alphanumerics
removed.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
TO_ALPHA = {v: k for k, v in {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"}.items()}
UK_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")
UK_LAYOUT = "AADDAAA"


def clean_text(raw: str, region: str = "uk") -> str:
    """Upper-case and strip everything but A-Z/0-9; for region 'uk', fix 7-character reads by position.

    UK plates since 2001 are AA00AAA, so a digit in a letter slot (or a letter in a digit
    slot) is swapped for its look-alike, e.g. 0->O, 1->I, 5->S, 8->B in letter slots and the
    reverse in digit slots (TO_ALPHA / TO_DIGIT).
    """
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if region == "uk" and len(s) == 7:
        fixed = []
        for ch, kind in zip(s, UK_LAYOUT):
            if kind == "D" and not ch.isdigit():
                ch = TO_DIGIT.get(ch, ch)
            elif kind == "A" and ch.isdigit():
                ch = TO_ALPHA.get(ch, ch)
            fixed.append(ch)
        s = "".join(fixed)
    return s


def is_valid_uk(s: str) -> bool:
    """True if the string matches the current UK format AA00AAA."""
    return bool(UK_PATTERN.match(s))


def preprocess(crop: np.ndarray, target_h: int = 96) -> np.ndarray:
    """Upscale small plates and pad: text detectors miss characters touching the edge."""
    h, w = crop.shape[:2]
    scale = target_h / max(h, 1)
    img = cv2.resize(crop, (max(int(w * scale), 1), target_h), interpolation=cv2.INTER_CUBIC)
    p = int(0.15 * target_h)
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)


def reading_order(items: list[tuple[np.ndarray, str, float]]) -> tuple[str, float]:
    """(quad, text, score) boxes -> text in reading order: top line first, then left to right.
    Two-line plates (motorbikes, square plates) need this; sorting by x alone interleaves the lines."""
    if not items:
        return "", 0.0
    boxes = []
    for quad, t, sc in items:
        q = np.asarray(quad, dtype=float).reshape(-1, 2)
        boxes.append((q[:, 1].mean(), q[:, 0].mean(), q[:, 1].max() - q[:, 1].min(), t, sc))
    boxes.sort()
    lines: list[list] = []
    for yc, xc, h, t, sc in boxes:
        if lines and abs(yc - lines[-1][0]) < 0.5 * max(h, 1):
            lines[-1][1].append((xc, t))
        else:
            lines.append([yc, [(xc, t)]])
    text = "".join(t for _, ws in lines for _, t in sorted(ws))
    return text, float(np.mean([b[4] for b in boxes]))


class PlateReader:
    """engine: 'rapid' (PaddleOCR models via ONNX Runtime; default, best in our comparison),
    'paddle' (PaddleOCR 2.x, needs Python <= 3.12) or 'easyocr'."""

    def __init__(self, engine: str = "rapid", gpu: bool | None = None, region: str = "uk"):
        self.engine, self.region = engine, region
        if engine == "easyocr":
            if gpu is None:
                try:
                    import torch
                    gpu = torch.cuda.is_available()
                except ImportError:
                    gpu = False
            import easyocr
            self._r = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        elif engine == "paddle":
            from paddleocr import PaddleOCR
            self._r = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        elif engine == "rapid":
            from rapidocr import RapidOCR
            self._r = RapidOCR()
        else:
            raise ValueError(engine)

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """Return (text, confidence). Empty text if nothing readable."""
        if crop is None or crop.size == 0:
            return "", 0.0
        img = preprocess(crop)
        if self.engine == "easyocr":
            res = self._r.readtext(img, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1, paragraph=False)
            raw, conf = reading_order([(b, t, sc) for b, t, sc in res])
        elif self.engine == "paddle":
            res = self._r.ocr(img, cls=False)
            lines = (res[0] or []) if res else []
            raw, conf = reading_order([(l[0], l[1][0], l[1][1]) for l in lines])
        else:
            r = self._r(img)
            if r.txts is None or len(r.txts) == 0:
                raw, conf = "", 0.0
            else:
                raw, conf = reading_order(list(zip(r.boxes, r.txts, r.scores)))
        text = clean_text(raw, self.region)
        if self.region == "uk" and is_valid_uk(text):
            conf = min(1.0, conf + 0.1)  # small bonus for a format-valid read
        return text, conf

