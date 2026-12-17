"""Acuan kamera live: clock laptop saat frame diterima, ditambah offset NTP."""
import numpy as np

from reference.base import FrameTimes
from reference.ntp import NtpSync

CAMERA_LATENCY_SIGMA_S = 0.1


class NtpLiveReference:
    def __init__(self, sync: NtpSync, wall_times):
        self.sync = sync
        self.wall_times = np.asarray(wall_times, float)

    def resolve(self, source) -> FrameTimes:
        indexes = [frame.index for frame in source]
        return FrameTimes(
            t_ref=self.wall_times[indexes] + self.sync.offset_s,
            label="NTP (kamera live)",
            absolute=True,
            sigma_s=CAMERA_LATENCY_SIGMA_S,
        )
