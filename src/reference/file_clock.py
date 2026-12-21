"""Acuan relatif dari timestamp media yang tersimpan pada video."""
import numpy as np

from reference.base import FrameTimes


class FileClockReference:
    def resolve(self, source) -> FrameTimes:
        timestamps = np.array([frame.media_time for frame in source], dtype=float)
        if len(timestamps) < 2 or not np.all(np.isfinite(timestamps)):
            raise ValueError("Video tidak menyediakan timestamp frame yang bisa dipakai.")
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "Timestamp frame tidak meningkat secara konsisten. Coba ekspor ulang video "
                "dengan timestamp media yang valid."
            )
        return FrameTimes(
            t_ref=timestamps,
            label="timestamp media video (relatif)",
            absolute=False,
            sigma_s=0.0,
        )
