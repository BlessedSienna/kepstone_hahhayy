"""Rekam frame WebRTC sambil mencatat clock monotonic server tiap frame."""
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from capture.source import VideoError

NOMINAL_FPS = 30  # hanya untuk header file; waktu sebenarnya ada di wall_times


@dataclass(frozen=True)
class CameraClip:
    path: Path
    wall_times: np.ndarray
    timestamp_label: str = "timestamp frame WebRTC"


class LiveRecorder:
    """Thread-safe recorder called by streamlit-webrtc's video callback."""

    def __init__(self):
        self._lock = threading.Lock()
        self._writer = None
        self._path = None
        self._times = []
        self._arrivals = []
        self.active = False
        self.clip = None
        self._duration_s = None
        self._started_at = None

    def start(self, path, duration_s=70):
        with self._lock:
            if self._writer is not None:
                self._writer.release()
            self._path = Path(path)
            self._times = []
            self._arrivals = []
            self.clip = None
            self._duration_s = float(duration_s)
            self._started_at = None
            self.active = True

    def push(self, image, frame_time=None):
        with self._lock:
            if not self.active:
                return
            if self._writer is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                height, width = image.shape[:2]
                self._writer = cv2.VideoWriter(
                    str(self._path), cv2.VideoWriter_fourcc(*"mp4v"), NOMINAL_FPS,
                    (width, height),
                )
                if not self._writer.isOpened():
                    self.active = False
                    raise VideoError("Tidak bisa menyimpan rekaman kamera.")
            self._writer.write(image)
            self._times.append(frame_time)
            now = time.monotonic()
            self._arrivals.append(now)
            if self._started_at is None:
                self._started_at = now
            if self._duration_s is not None and now - self._started_at >= self._duration_s:
                self._finish_locked()

    def stop(self):
        with self._lock:
            self._finish_locked()
            return self.clip

    def _finish_locked(self):
        self.active = False
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if len(self._times) >= 2:
            timestamps = np.asarray(self._times, dtype=object)
            use_frame_clock = all(value is not None for value in timestamps)
            if use_frame_clock:
                timestamps = timestamps.astype(float)
                use_frame_clock = bool(np.all(np.diff(timestamps) > 0))
            if use_frame_clock:
                self.clip = CameraClip(self._path, timestamps)
            else:
                self.clip = CameraClip(
                    self._path, np.asarray(self._arrivals, dtype=float),
                    "clock monotonic server saat frame diterima (fallback)",
                )


def record_camera(index, duration_s, out_path, open_camera=cv2.VideoCapture, clock=time.time,
                  on_progress=None) -> CameraClip:
    """Frame langsung ditulis ke file, karena satu menit video tidak muat di memori."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    camera = open_camera(index)
    writer, wall_times = None, []
    try:
        if not camera.isOpened():
            raise VideoError(f"Kamera {index} tidak bisa dibuka. Periksa nomor kamera, "
                             "izin kamera, atau aplikasi lain yang memakainya.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while not wall_times or wall_times[-1] - wall_times[0] < duration_s:
            grabbed = camera.grab()
            now = clock()
            ok, image = camera.retrieve() if grabbed else (False, None)
            if not ok:
                raise VideoError("Kamera berhenti mengirim gambar sebelum rekaman selesai.")
            if writer is None:
                size = image.shape[1::-1]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         NOMINAL_FPS, size)
                if not writer.isOpened():
                    raise VideoError(f"Tidak bisa menulis rekaman ke {out_path}")
            writer.write(image)
            wall_times.append(now)
            if on_progress:
                on_progress(min((now - wall_times[0]) / duration_s, 1.0))
    finally:
        camera.release()
        if writer is not None:
            writer.release()
    return CameraClip(out_path, np.array(wall_times))
