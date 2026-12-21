from dataclasses import replace

import numpy as np
import pytest

from capture.source import Frame
from tools.synthetic_watch import WatchParams, render_frame, true_dial
from vision.dial import Dial
from vision.motion import moved_during_recording


class Clip(list):
    @property
    def frame_count(self):
        return len(self)


def clip(**kwargs):
    p = WatchParams(**{"noise_sigma": 6, "blur_px": 2, **kwargs})
    times = np.arange(60) * p.duration_s / 60
    return Clip(Frame(i, t, render_frame(p.start_unix + t, p)) for i, t in enumerate(times)), p


@pytest.mark.parametrize("tilt", [0, 8])
@pytest.mark.parametrize("dark", [False, True])
def test_still_camera_gives_no_alarm(tilt, dark):
    frames, p = clip(tilt_deg=tilt, dark_dial=dark, minute_hand=0.88, slim_indices=True)
    assert not moved_during_recording(frames, Dial(*true_dial(p)))


def test_blank_first_frame_gives_no_alarm():
    frames, p = clip()
    frames[0] = replace(frames[0], image=np.full_like(frames[0].image, 255))
    assert not moved_during_recording(frames, Dial(*true_dial(p)))


@pytest.mark.parametrize("movement", [
    dict(shift_px=12, moved_during=(0.4, 0.6)),
    dict(shift_px=12, moved_during=(0.0, 0.2)),
    dict(turn_deg=1, moved_during=(0.5, 1.0)),
])
def test_small_movement_is_detected(movement):
    frames, p = clip(**movement)
    assert moved_during_recording(frames, Dial(*true_dial(p)))


def test_view_that_cannot_be_compared_is_reported():
    frames, p = clip()
    rng = np.random.default_rng(0)
    for i in range(20, 60):
        noise = rng.integers(0, 255, frames[i].image.shape, np.uint8)
        frames[i] = replace(frames[i], image=noise)
    assert moved_during_recording(frames, Dial(*true_dial(p)))
