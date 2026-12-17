"""Gambar dan baca kode waktu. Satuan tata letak: unit, kanvas 20x20 unit."""
from dataclasses import dataclass

import cv2
import numpy as np

from beacon.codec import decode_bits, encode_time

CANVAS_UNITS = 20
MARKER_UNITS = 4
MARKER_ORIGINS = ((1, 1), (15, 1), (15, 15), (1, 15))  # (x, y), id 0-3 searah jarum jam
GRID_ORIGIN = 6
MARKER_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

_PX = 10  # piksel per unit pada citra yang sudah diluruskan


@dataclass(frozen=True)
class BeaconReading:
    unix_ms: int
    corners: np.ndarray  # 4x2, sudut luar kode di citra asli


def marker_modules(marker_id: int) -> np.ndarray:
    """Pola penanda 6x6 modul, 1 = hitam."""
    return (cv2.aruco.generateImageMarker(MARKER_DICT, marker_id, 6) == 0).astype(np.uint8)


def render_beacon(unix_ms: int, unit_px: int = 12) -> np.ndarray:
    canvas = np.full((CANVAS_UNITS * unit_px,) * 2, 255, np.uint8)
    size = MARKER_UNITS * unit_px
    for marker_id, (x, y) in enumerate(MARKER_ORIGINS):
        marker = cv2.aruco.generateImageMarker(MARKER_DICT, marker_id, size)
        canvas[y * unit_px:y * unit_px + size, x * unit_px:x * unit_px + size] = marker
    cells = np.kron(encode_time(unix_ms), np.ones((unit_px, unit_px), np.uint8))
    start, stop = GRID_ORIGIN * unit_px, (GRID_ORIGIN + 8) * unit_px
    canvas[start:stop, start:stop] = np.where(cells, 0, 255)
    return canvas


def _make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(MARKER_DICT, params)


_DETECTOR = _make_detector()


def decode_beacon(gray) -> BeaconReading | None:
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return None
    found = {int(i): c.reshape(4, 2) for i, c in zip(np.ravel(ids), corners)}
    if not all(i in found for i in range(4)):
        return None

    layout, image = [], []
    for marker_id, (x, y) in enumerate(MARKER_ORIGINS):
        m = MARKER_UNITS
        layout += [(x, y), (x + m, y), (x + m, y + m), (x, y + m)]
        image += list(found[marker_id])
    to_layout, _ = cv2.findHomography(np.float32(image), np.float32(layout) * _PX)
    if to_layout is None:
        return None

    side = CANVAS_UNITS * _PX
    flat = cv2.warpPerspective(gray, to_layout, (side, side)).astype(float)
    unix_ms = decode_bits(_cell_means(flat) < _black_white_midpoint(flat))
    if unix_ms is None:
        return None
    outline = np.float32([[[0, 0], [side, 0], [side, side], [0, side]]])
    outer = cv2.perspectiveTransform(outline, np.linalg.inv(to_layout))[0]
    return BeaconReading(unix_ms, outer)


def _cell_means(flat):
    start = GRID_ORIGIN * _PX
    grid = flat[start:start + 8 * _PX, start:start + 8 * _PX]
    cells = grid.reshape(8, _PX, 8, _PX)
    margin = _PX // 4
    return cells[:, margin:-margin, :, margin:-margin].mean(axis=(1, 3))


def _black_white_midpoint(flat):
    """Ambang dari bingkai hitam penanda dan tepi putih di antaranya."""
    half = _PX // 2
    black, white = [], []
    for x, y in MARKER_ORIGINS:
        black.append(flat[y * _PX + 3:y * _PX + 5, (x + 1) * _PX:(x + 3) * _PX].mean())
    for a in range(7, 13):
        white.append(flat[2 * _PX + half, a * _PX + half])
        white.append(flat[17 * _PX + half, a * _PX + half])
    return (np.mean(black) + np.mean(white)) / 2
