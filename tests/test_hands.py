import numpy as np
import pytest

from capture.source import Frame, VideoFileSource
from tools.synthetic_watch import true_dial, watch_seconds
from vision.dial import Dial
from vision.hands import track_second_hand


def run(make_clip, **kwargs):
    path, p = make_clip(**kwargs)
    source = VideoFileSource(path)
    t_ref = np.array([p.start_unix + f.media_time for f in source])
    track = track_second_hand(source, t_ref, Dial(*true_dial(p)))
    expected = np.array([watch_seconds(t, p) * 6 % 360 for t in track.t_ref])
    error = (track.angle_deg - expected + 180) % 360 - 180
    return track, error


@pytest.mark.parametrize("dark", [False, True])
def test_tracks_hand(make_clip, dark):
    track, error = run(make_clip, noise_sigma=6, blur_px=2, dark_dial=dark, offset_s=10)
    assert track.read_fraction > 0.9
    assert np.median(np.abs(error)) < 0.5


def test_not_confused_by_minute_hand(make_clip):
    _, error = run(make_clip, noise_sigma=6, blur_px=2, offset_s=10)
    assert np.percentile(np.abs(error), 99) < 3


def test_tracks_fast_watch(make_clip):
    track, error = run(make_clip, rate_s_per_day=600, noise_sigma=6, blur_px=2)
    assert track.read_fraction > 0.9
    assert np.median(np.abs(error)) < 0.5


def test_short_recording(make_clip):
    track, error = run(make_clip, duration_s=20, noise_sigma=6, blur_px=2)
    assert track.read_fraction > 0.8  # zona jarum menit dilewati, porsinya besar di 20 detik
    assert np.median(np.abs(error)) < 0.5


def test_static_image_has_low_read_fraction(make_clip):
    path, p = make_clip(duration_s=4)
    still = next(iter(VideoFileSource(path))).image
    rng = np.random.default_rng(0)
    frames = [
        Frame(i, i / 15, np.clip(still + rng.normal(0, 6, still.shape), 0, 255).astype(np.uint8))
        for i in range(300)
    ]
    t_ref = p.start_unix + np.arange(300) / 15
    track = track_second_hand(frames, t_ref, Dial(*true_dial(p)))
    assert track.read_fraction < 0.5


def test_paused_recording_does_not_crash(make_clip):
    """HP di-pause 45 detik: waktu acuan melompat, waktu video tidak."""
    path, p = make_clip(duration_s=20, noise_sigma=6, blur_px=2)
    frames = list(VideoFileSource(path))
    t_ref = np.array([p.start_unix + f.media_time + (45 if i >= 150 else 0)
                      for i, f in enumerate(frames)])
    track = track_second_hand(frames, t_ref, Dial(*true_dial(p)))
    assert 0 <= track.read_fraction <= 1


def test_quartz_hand_resting_on_minute_hand_is_not_misread(make_clip):
    """Jarum quartz diam sedetik di atas jarum menit; noise di dekatnya tidak boleh dibaca."""
    track, error = run(make_clip, beats_per_s=1, fps=10, dark_dial=True, minute_hand=0.88,
                       slim_indices=True, noise_sigma=6, blur_px=2, offset_s=10.6)
    assert track.read_fraction > 0.85
    assert np.abs(error).max() < 1.5
