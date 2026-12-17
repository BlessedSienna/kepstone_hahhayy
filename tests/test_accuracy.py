from dataclasses import replace

import numpy as np
import pytest

from analysis.metrics import pair_rate
from capture.source import VideoFileSource
from pipeline import MeasurementRejected, measure, measure_with_fallback, propose_dial
from reference.beacon import BeaconReference
from tools.synthetic_watch import WatchParams
from vision.dial import Dial

REAL = dict(tilt_deg=8, noise_sigma=6, blur_px=2)
START = WatchParams.start_unix


def run(make_clip, **kwargs):
    path, _ = make_clip(**{**REAL, **kwargs})
    source = VideoFileSource(path)
    return measure_with_fallback(source, propose_dial(source))


@pytest.fixture(scope="module")
def morning(make_clip):
    return run(make_clip, rate_s_per_day=5, offset_s=10)


def test_two_sessions_error_below_one_second_per_day(make_clip, morning):
    noon = run(make_clip, rate_s_per_day=5, offset_s=11.25, start_unix=START + 21600)
    result = pair_rate(morning.fit.t_mid, morning.offset_s, morning.sigma_offset,
                       noon.fit.t_mid, noon.offset_s, noon.sigma_offset)
    print("laju dua sesi", result)
    assert abs(result.rate_s_per_day - 5) < 1


def test_offset_error_below_100ms(morning):
    print("selisih", morning.offset_s)
    assert abs(morning.offset_s - 10) < 0.1
    assert morning.times.label == "NTP (kode waktu)"
    assert morning.warnings == []


def test_single_recording_within_reported_uncertainty(make_clip):
    m = run(make_clip, rate_s_per_day=600)
    print("laju satu rekaman", m.fit.rate_s_per_day, m.fit.sigma_rate)
    assert abs(m.fit.rate_s_per_day - 600) <= 2 * m.fit.sigma_rate
    assert any("salah deteksi" in w for w in m.warnings)


def test_no_beacon_falls_back_without_offset(make_clip):
    m = run(make_clip, beacon=False)
    assert m.offset_s is None
    assert m.times.label == "estimasi, acuan clock kamera"
    assert any("Kode waktu" in w for w in m.warnings)


def test_unreadable_hand_rejected(make_clip):
    path, _ = make_clip(duration_s=4)
    with pytest.raises(MeasurementRejected):
        measure(VideoFileSource(path), BeaconReference(), Dial(1000, 120, 60))


def test_very_short_recording_rejected(make_clip):
    path, _ = make_clip(duration_s=1)
    source = VideoFileSource(path)
    with pytest.raises(MeasurementRejected):
        measure_with_fallback(source, propose_dial(source))


def test_short_recording_warns(make_clip):
    m = run(make_clip, duration_s=20)
    assert any("55 detik" in w for w in m.warnings)


@pytest.mark.parametrize("movement", [
    dict(shift_px=40),
    dict(shift_px=15, moved_during=(1 / 3, 2 / 3)),
    dict(turn_deg=3, moved_during=(1 / 3, 2 / 3)),
    dict(turn_deg=3),
])
def test_camera_movement_warns(make_clip, movement):
    m = run(make_clip, fps=10, **movement)
    assert any("bergeser" in w for w in m.warnings)


def test_quartz_tick_is_corrected(make_clip):
    m = run(make_clip, beats_per_s=1, offset_s=10)
    assert m.offset_s == pytest.approx(10, abs=0.1)
    assert any("sekali per detik" in n for n in m.notes)


def test_mechanical_watch_has_no_quartz_note(morning):
    assert morning.notes == []


def test_unknown_twelve_widens_offset_and_warns(make_clip):
    path, _ = make_clip(rate_s_per_day=5, offset_s=10, **REAL)
    source = VideoFileSource(path)
    dial = replace(propose_dial(source), theta12_sigma_deg=1.5)
    m = measure_with_fallback(source, dial)
    assert m.sigma_offset > 0.25
    assert any("angka 12" in w for w in m.warnings)


def test_errors_are_relative_to_reference(morning):
    assert len(morning.errors) == len(morning.track.t_ref)
    assert np.median(morning.errors) == pytest.approx(10, abs=0.3)
