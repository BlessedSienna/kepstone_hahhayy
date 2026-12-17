import numpy as np
import pytest

from analysis.regression import fit_rate

T0 = 1_797_500_000.0


def line(rate=0.0, start=3.0, duration=60.0, fps=30):
    t = T0 + np.arange(0, duration, 1 / fps)
    return t, (t - T0) * (1 + rate / 86400) + start


def test_fit_recovers_rate_with_tilt_harmonics():
    t, w = line(rate=600)
    w = w + 0.08 * np.sin(2 * np.pi * w / 60) + 0.05 * np.cos(4 * np.pi * w / 60)
    fit = fit_rate(t, w)
    assert fit.harmonics_used
    assert fit.rate_s_per_day == pytest.approx(600, abs=1)


def test_fit_ignores_outliers():
    t, w = line()
    w = w + np.random.default_rng(1).normal(0, 0.02, len(w))
    w[-90:] += 15
    assert abs(fit_rate(t, w).rate_s_per_day) < 5


def test_short_recording_skips_harmonics():
    assert not fit_rate(*line(duration=30)).harmonics_used


def test_single_recording_sigma_has_floor():
    assert fit_rate(*line()).sigma_rate >= 15.0


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("beats", [1, 5, 6, 8, 10])
def test_stepping_hand_stays_within_reported_uncertainty(fps, beats):
    """Detak jarum dan frame rate saling beririsan, sehingga laju bias walau bacaan sempurna."""
    rng = np.random.default_rng(0)
    inside = []
    for _ in range(25):
        t, w = line(rate=8, start=rng.uniform(0, 60), fps=fps)
        fit = fit_rate(t, np.floor(w * beats) / beats)
        inside.append(abs(fit.rate_s_per_day - 8) <= 2 * fit.sigma_rate)
    assert np.mean(inside) >= 0.9


def test_offset_is_relative_to_utc_second():
    t, w = line(start=T0 % 60 + 12.4)
    fit = fit_rate(t, w)
    assert fit.offset_s == pytest.approx(12.4, abs=1e-3)
    assert fit.sigma_offset >= 0.05


def test_offset_not_biased_by_harmonics():
    t, w = line(start=T0 % 60 + 12.4)
    w = w + 0.2 * np.sin(2 * np.pi * w / 60)
    assert fit_rate(t, w).offset_s == pytest.approx(12.4, abs=0.01)


def test_correlated_noise_widens_uncertainty():
    t, w = line()
    noise = np.random.default_rng(2).normal(0, 3, len(w))
    smooth = np.convolve(noise, np.ones(15) / 15, "same")
    shuffled = np.random.default_rng(3).permutation(smooth)
    assert fit_rate(t, w + smooth).sigma_rate > 1.5 * fit_rate(t, w + shuffled).sigma_rate


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        fit_rate(np.arange(5.0), np.arange(5.0))
