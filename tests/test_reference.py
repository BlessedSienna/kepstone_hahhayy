import numpy as np
import pytest

from beacon.image import render_beacon
from capture.source import Frame, VideoFileSource
from reference.beacon import BeaconNotFound, BeaconReference
from reference.file_clock import FileClockReference
from reference.live import NtpLiveReference
from reference.ntp import NtpSync

START = 1_797_500_000.0


def truth(source, p):
    return np.array([p.start_unix + f.media_time / p.media_speed for f in source])


def code_frames(real_times, media_times):
    """Source tiruan: hanya kode waktu, dengan waktu media yang bebas diatur."""
    frames = []
    for i, (real, media) in enumerate(zip(real_times, media_times)):
        code = render_beacon(int(round((START + real) * 1000)) // 100 * 100)
        frames.append(Frame(i, media, np.repeat(code[..., None], 3, axis=2)))
    return frames


def test_beacon_reference_matches_truth(make_clip):
    path, p = make_clip(duration_s=8, noise_sigma=6, blur_px=2, tilt_deg=8)
    source = VideoFileSource(path)
    times = BeaconReference().resolve(source)
    assert np.abs(times.t_ref - truth(source, p)).max() < 0.03
    assert times.absolute
    assert times.label == "NTP (kode waktu)"
    assert times.warnings == []


def test_beacon_reference_handles_slow_motion(make_clip):
    path, p = make_clip(duration_s=4, media_speed=8)
    source = VideoFileSource(path)
    times = BeaconReference().resolve(source)
    assert np.abs(times.t_ref - truth(source, p)).max() < 0.03


def test_speed_change_interpolates_and_warns():
    real = np.arange(0, 10, 1 / 15)
    media = np.where(real < 5, real, 5 + (real - 5) * 4)
    times = BeaconReference().resolve(code_frames(real, media))
    assert times.warnings
    assert np.abs(times.t_ref - (START + real)).max() < 0.1


def test_few_misread_codes_do_not_shift_time():
    real = np.arange(0, 10, 1 / 15)
    frames = code_frames(real, real)
    wrong = code_frames(real + 500, real)
    for i in (10, 60, 61):
        frames[i] = wrong[i]
    times = BeaconReference().resolve(frames)
    assert np.abs(times.t_ref - (START + real)).max() < 0.03


def test_missing_beacon_raises(make_clip):
    path, _ = make_clip(duration_s=4, beacon=False)
    with pytest.raises(BeaconNotFound):
        BeaconReference().resolve(VideoFileSource(path))


def test_beacon_visible_only_briefly_raises():
    real = np.arange(0, 10, 1 / 15)
    frames = code_frames(real, real)
    blank = np.full_like(frames[0].image, 127)
    frames = [f if f.media_time < 2 else Frame(f.index, f.media_time, blank) for f in frames]
    with pytest.raises(BeaconNotFound):
        BeaconReference().resolve(frames)


def test_live_applies_offset_by_frame_index():
    image = np.zeros((2, 2, 3), np.uint8)
    wall = START + np.arange(6) * 0.1
    frames = [Frame(i, 0.0, image) for i in (0, 2, 4)]
    times = NtpLiveReference(NtpSync(0.25, 0.01, "x", START), wall).resolve(frames)
    assert np.allclose(times.t_ref, wall[[0, 2, 4]] + 0.25)
    assert times.absolute and times.label == "NTP (kamera live)"


def test_file_clock_is_not_absolute(make_clip):
    path, _ = make_clip(duration_s=4)
    times = FileClockReference().resolve(VideoFileSource(path))
    assert not times.absolute
    assert times.label == "estimasi, acuan clock kamera"
    assert np.allclose(times.t_ref, np.arange(60) / 15, atol=1e-3)
