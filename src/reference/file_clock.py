"""Acuan cadangan: timestamp video, yaitu clock kamera."""
import numpy as np

from reference.base import FrameTimes


class FileClockReference:
    def resolve(self, source) -> FrameTimes:
        return FrameTimes(
            t_ref=np.array([frame.media_time for frame in source]),
            label="estimasi, acuan clock kamera",
            absolute=False,
            sigma_s=0.0,
        )
