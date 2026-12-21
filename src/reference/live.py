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


class LiveFrameReference:
    """Durasi relatif dari timestamp per-frame yang ikut diterima lewat WebRTC."""

    def __init__(self, frame_times, label="timestamp frame WebRTC"):
        self.frame_times = np.asarray(frame_times, dtype=float)
        self.label = label

    def resolve(self, source) -> FrameTimes:
        indexes = [frame.index for frame in source]
        if not indexes or max(indexes) >= len(self.frame_times):
            raise ValueError("Jumlah frame rekaman tidak cocok dengan timestamp kamera.")
        times = self.frame_times[indexes]
        return FrameTimes(
            t_ref=times - times[0],
            label=self.label,
            absolute=False,
            sigma_s=0.0,
        )
