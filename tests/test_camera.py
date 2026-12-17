import numpy as np
import pytest

from capture.camera import record_camera
from capture.source import VideoError, VideoFileSource


class FakeCamera:
    def __init__(self, frames=10**6, opened=True):
        self.left, self.opened, self.released = frames, opened, False

    def isOpened(self):
        return self.opened

    def set(self, *_):
        return True

    def grab(self):
        self.left -= 1
        return self.left >= 0

    def retrieve(self):
        return True, np.full((120, 160, 3), 90, np.uint8)

    def release(self):
        self.released = True


def ticking(step=0.05, start=1000.0):
    now = [start - step]

    def clock():
        now[0] += step
        return now[0]

    return clock


def test_record_camera_timestamps_match_frames(tmp_path):
    camera = FakeCamera()
    clip = record_camera(0, 2.0, tmp_path / "a.mp4", open_camera=lambda _: camera, clock=ticking())
    assert len(clip.wall_times) == len(list(VideoFileSource(clip.path, max_frames=10**6)))
    assert clip.wall_times[-1] - clip.wall_times[0] == pytest.approx(2.0, abs=0.1)
    assert camera.released


def test_progress_reaches_one(tmp_path):
    seen = []
    record_camera(0, 1.0, tmp_path / "a.mp4", open_camera=lambda _: FakeCamera(),
                  clock=ticking(), on_progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_camera_not_available(tmp_path):
    with pytest.raises(VideoError):
        record_camera(7, 1.0, tmp_path / "a.mp4", open_camera=lambda _: FakeCamera(opened=False))


def test_camera_disconnected_while_recording(tmp_path):
    camera = FakeCamera(frames=5)
    with pytest.raises(VideoError):
        record_camera(0, 2.0, tmp_path / "a.mp4", open_camera=lambda _: camera, clock=ticking())
    assert camera.released
