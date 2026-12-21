import pytest

from analysis.metrics import cosc_status, error_amplitude, pair_rate

HOUR = 3600


def test_pair_rate_six_hours():
    r = pair_rate(0, 10.0, 0.05, 6 * HOUR, 11.25, 0.05)
    assert r.rate_s_per_day == pytest.approx(5.0)
    assert r.u95 == pytest.approx(0.566, abs=0.01)
    assert r.gap_days == pytest.approx(0.25)
    assert r.warnings == []


def test_pair_rate_crosses_wrap():
    assert pair_rate(0, 29.5, 0.05, 12 * HOUR, -29.5, 0.05).rate_s_per_day == pytest.approx(2.0)


def test_pair_rate_orders_sessions():
    assert pair_rate(6 * HOUR, 11.25, 0.05, 0, 10.0, 0.05).rate_s_per_day == pytest.approx(5.0)


def test_pair_rate_warns_over_twelve_hours():
    assert pair_rate(0, 0, 0.05, 50000, 1, 0.05).warnings


def test_pair_rate_same_time_raises():
    with pytest.raises(ValueError):
        pair_rate(5, 0, 0.05, 5, 1, 0.05)


@pytest.mark.parametrize("rate,u,expected", [
    (2, 0.5, "di dalam rentang"),
    (9, 0.5, "di luar rentang"),
    (5.8, 0.5, "belum dapat dipastikan"),
    (-4.2, 0.5, "belum dapat dipastikan"),
])
def test_cosc(rate, u, expected):
    assert cosc_status(rate, u) == expected


def test_error_amplitude_is_half_peak_to_peak():
    assert error_amplitude([-1.0, 0.0, 3.0]) == 2.0
