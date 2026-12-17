"""Rekam kamera live ke file sambil mencatat clock laptop tiap frame."""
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
