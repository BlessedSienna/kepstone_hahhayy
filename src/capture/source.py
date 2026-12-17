"""Baca video file sebagai deretan frame dengan waktu media."""
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoError(Exception):
    pass


@dataclass(frozen=True)
class Frame:
    index: int  # indeks frame asli di file
    media_time: float  # detik, dari timestamp video
    image: np.ndarray


class VideoFileSource:
    """Bisa diiterasi berulang. Video panjang diambil tiap frame ke-n."""

    def __init__(self, path, max_frames=1800):
        self.path = Path(path)
        if not self.path.is_file():
            raise VideoError(f"File tidak ditemukan: {self.path}")
        capture = self._open()
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        readable = capture.grab()
        capture.release()
        if not readable:
            raise VideoError(f"Video tidak berisi gambar yang bisa dibaca: {self.path.name}")
        self.stride = max(1, math.ceil(total / max_frames))
        self.frame_count = math.ceil(max(total, 1) / self.stride)

    def _open(self):
        capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            raise VideoError(f"File ini tidak bisa dibuka sebagai video: {self.path.name}")
        return capture

    def __iter__(self):
        capture = self._open()
        try:
            index = 0
            while capture.grab():
                if index % self.stride == 0:
                    media_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    ok, image = capture.retrieve()
                    if ok:
                        yield Frame(index, media_time, image)
                index += 1
        finally:
            capture.release()
