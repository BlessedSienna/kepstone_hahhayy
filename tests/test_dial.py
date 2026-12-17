from math import hypot

import cv2
import numpy as np
import pytest

from tools.synthetic_watch import BEACON_ORIGIN, WatchParams, render_frame, true_dial
from vision.dial import Dial, detect_dial, dial_from_clicks, estimate_twelve, snap_twelve


def frames(**kwargs):
    p = WatchParams(noise_sigma=6, blur_px=1, **kwargs)
    return [render_frame(p.start_unix + t, p) for t in (0, 13, 27, 41, 55)], p


def rotate(image, angle_cw, center):
    matrix = cv2.getRotationMatrix2D(center, -angle_cw, 1)
    return cv2.warpAffine(image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("tilt", [0, 8])
def test_detects_dial(dark, tilt):
    images, p = frames(dark_dial=dark, tilt_deg=tilt)
    cx, cy, r = true_dial(p)
    dial = detect_dial(images)
    # Pada kamera miring, pusat elips di citra memang tidak berimpit dengan poros jarum.
    assert hypot(dial.cx - cx, dial.cy - cy) < (0.03 if tilt else 0.02) * r
    assert abs(dial.r - r) < 0.05 * r
    assert dial.theta12_deg == pytest.approx(0, abs=0.5)


@pytest.mark.parametrize("angle", [8, -12])
def test_twelve_on_rotated_watch(angle):
    images, p = frames(beacon=False)
    cx, cy, _ = true_dial(p)
    dial = detect_dial([rotate(i, angle, (cx, cy)) for i in images])
    assert dial.theta12_deg == pytest.approx(angle, abs=0.5)


def test_portrait_4k_photo():
    images, p = frames()
    big = [cv2.resize(cv2.copyMakeBorder(i, 780, 780, 0, 0, cv2.BORDER_REPLICATE), None,
                      fx=1.7, fy=1.7) for i in images]
    cx, cy, r = true_dial(p)
    dial = detect_dial(big)
    assert hypot(dial.cx - cx * 1.7, dial.cy - (cy + 780) * 1.7) < 0.02 * r * 1.7


def test_excluded_region_is_ignored():
    images, _ = frames()
    x, y = BEACON_ORIGIN
    for image in images:
        cv2.circle(image, (x + 180, y + 180), 170, (0, 0, 0), -1)
        image[:, :700] = 127
    box = np.float32([[x, y], [x + 360, y], [x + 360, y + 360], [x, y + 360]])
    assert detect_dial(images) is not None
    assert detect_dial(images, exclude=box) is None


def test_no_dial():
    blank = np.full((720, 1280, 3), 127, np.uint8)
    noise = np.random.default_rng(0).integers(110, 140, blank.shape).astype(np.uint8)
    assert detect_dial([blank]) is None
    assert detect_dial([noise]) is None


def test_plain_disc_has_no_twelve():
    disc = np.full((400, 400), 90, np.uint8)
    cv2.circle(disc, (200, 200), 150, 230, -1)
    assert estimate_twelve(disc, 200, 200, 150) is None


def test_clicks():
    dial = dial_from_clicks((100, 100), (100, 50), (150, 100))
    assert (dial.r, dial.theta12_deg) == (50, 90)


def test_rough_twelve_click_snaps_to_index():
    images, p = frames(beacon=False)
    cx, cy, r = true_dial(p)
    clicked = Dial(cx, cy, r, 4.0)
    assert snap_twelve(images[0], clicked).theta12_deg == pytest.approx(0, abs=0.5)


def test_twelve_click_on_sideways_watch():
    images, p = frames(beacon=False)
    cx, cy, r = true_dial(p)
    turned = rotate(images[0], 90, (cx, cy))
    assert snap_twelve(turned, Dial(cx, cy, r, 87.0)).theta12_deg == pytest.approx(90, abs=0.5)


def test_twelve_click_far_from_any_index_is_kept():
    images, p = frames(beacon=False)
    assert snap_twelve(images[0], Dial(*true_dial(p), 14.0)).theta12_deg == 14.0


def test_long_minute_hand_does_not_pull_twelve():
    errors = []
    for k in range(20):
        p = WatchParams(start_unix=WatchParams.start_unix + 187 * k, slim_indices=True,
                        minute_hand=0.88, noise_sigma=6, blur_px=1, tilt_deg=8 * (k % 2))
        images = [render_frame(p.start_unix + t, p) for t in (0, 13, 27, 41, 55)]
        errors.append(detect_dial(images).theta12_deg)
    assert np.sqrt(np.mean(np.square(errors))) < 0.2  # 0,2 derajat = 0,03 detik
    assert np.abs(errors).max() < 0.5


def test_twelve_uncertainty_is_small_when_indices_are_seen():
    images, _ = frames()
    assert detect_dial(images).theta12_sigma_deg < 0.3


def test_twelve_uncertainty_is_large_without_indices():
    disc = np.full((720, 1280, 3), 90, np.uint8)
    cv2.circle(disc, (400, 360), 250, (230, 230, 230), -1, cv2.LINE_AA)
    assert detect_dial([disc]).theta12_sigma_deg >= 1


def test_unsnapped_click_has_large_uncertainty():
    images, p = frames(beacon=False)
    assert snap_twelve(images[0], Dial(*true_dial(p), 14.0)).theta12_sigma_deg >= 1
    assert snap_twelve(images[0], Dial(*true_dial(p), 4.0)).theta12_sigma_deg < 0.3
