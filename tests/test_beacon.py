import cv2
import numpy as np
import pytest

from beacon.codec import crc16, decode_bits, encode_time
from beacon.image import decode_beacon, render_beacon

T = 1_797_500_000_100


def photo(code, angle=20.0, blur=3, noise=8.0):
    """Letakkan kode di foto 1280x720 dengan perspektif, blur, dan noise."""
    h, w = code.shape
    skew = np.sin(np.radians(angle)) * 0.25 * w
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32([[0, 0], [w, skew], [w, h - skew], [0, h]]) + np.float32([300, 200])
    matrix = cv2.getPerspectiveTransform(source, target)
    image = cv2.warpPerspective(code, matrix, (1280, 720), borderValue=90)
    image = cv2.GaussianBlur(image, (blur, blur), 0).astype(float)
    image += np.random.default_rng(0).normal(0, noise, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def test_crc_vector():
    assert crc16(b"123456789") == 0x29B1


def test_roundtrip():
    bits = encode_time(T)
    assert bits.shape == (8, 8)
    assert decode_bits(bits) == T


def test_any_single_bit_flip_rejected():
    for i in range(64):
        bits = encode_time(T)
        bits[i // 8, i % 8] ^= 1
        assert decode_bits(bits) is None


def test_decode_perspective_blur_noise():
    reading = decode_beacon(photo(render_beacon(T)))
    assert reading.unix_ms == T
    assert reading.corners.shape == (4, 2)


def test_blended_codes_rejected():
    mix = cv2.addWeighted(render_beacon(T), 0.5, render_beacon(T + 100), 0.5, 0)
    reading = decode_beacon(photo(mix))
    assert reading is None or reading.unix_ms in (T, T + 100)


def test_no_beacon():
    assert decode_beacon(np.full((480, 640), 127, np.uint8)) is None


def test_hidden_marker_is_not_decoded():
    code = render_beacon(T)
    code[:80, :80] = 255
    assert decode_beacon(photo(code)) is None


def test_time_out_of_range_rejected():
    with pytest.raises(ValueError):
        encode_time(2**48)
