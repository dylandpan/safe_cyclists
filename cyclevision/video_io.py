"""Browser-playable (H.264) video writing via imageio-ffmpeg, with cv2 fallback."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = str(path)
        self.size = size  # (w, h)
        self._gen = None
        self._cv = None
        try:
            import imageio_ffmpeg
            self._gen = imageio_ffmpeg.write_frames(
                self.path, size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p", quality=None,
                output_params=["-crf", "23", "-preset", "veryfast", "-movflags", "+faststart"],
                macro_block_size=2)
            self._gen.send(None)
        except Exception:
            self._gen = None
            self._cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(frame))
        else:
            self._cv.write(frame)

    def close(self):
        if self._gen is not None:
            self._gen.close()
        if self._cv is not None:
            self._cv.release()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
