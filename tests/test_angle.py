import numpy as np
import pytest

from vision.angle import angle_to_seconds, unwrap_seconds, wrap30


def test_angle_uses_twelve_position():
    assert angle_to_seconds(100.0, 10.0) == pytest.approx(15.0)
    assert angle_to_seconds(5.0, 10.0) == pytest.approx(59.1667, abs=1e-3)


def test_unwrap_crosses_sixty():
    assert np.allclose(unwrap_seconds([58, 59, 0, 1], [0, 1, 2, 3]), [58, 59, 60, 61])


def test_unwrap_survives_long_unreadable_gap():
    assert np.allclose(unwrap_seconds([50, 51, 35, 36], [0, 1, 45, 46]), [50, 51, 95, 96])


def test_unwrap_when_offset_is_near_thirty():
    t = np.arange(6.0)
    seconds = (t + [29.9, 30.1, 29.9, 30.1, 30.1, 29.9]) % 60
    assert np.ptp(unwrap_seconds(seconds, t) - t) < 0.3


@pytest.mark.parametrize("value,expected", [(0, 0), (29.5, 29.5), (30, -30), (59, -1), (-31, 29)])
def test_wrap30(value, expected):
    assert wrap30(value) == pytest.approx(expected)
