"""Deteksi dial jam dan arah angka 12."""
from dataclasses import dataclass, replace
from math import atan2, degrees, hypot

import cv2
import numpy as np

WORK_SIZE = 640  # sisi panjang citra untuk deteksi
N_ANGLES = 720
MIN_TWELVE_STRENGTH = 0.08
MAX_TWELVE_SNAP_DEG = 8.0


@dataclass(frozen=True)
class Dial:
    cx: float
    cy: float
    r: float
    theta12_deg: float = 0.0


def detect_dial(images, exclude=None) -> Dial | None:
    grays = [_gray(image) for image in images]
    scale = WORK_SIZE / max(grays[0].shape)
    if exclude is not None:
        polygon = np.round(np.asarray(exclude)).astype(np.int32)
        for i, gray in enumerate(grays):
            grays[i] = cv2.fillConvexPoly(gray.copy(), polygon, int(np.median(gray)))

    circles = [c for c in (_find_circle(gray, scale) for gray in grays) if c is not None]
    if 2 * len(circles) <= len(grays):
        return None
    cx, cy, r = np.median(circles, axis=0)

    still = np.median(np.stack(grays), axis=0).astype(np.uint8)
    cx, cy, r = _refine(still, cx, cy, r)
    return Dial(cx, cy, r, estimate_twelve(still, cx, cy, r) or 0.0)


def dial_from_clicks(center, edge, twelve) -> Dial:
    (cx, cy), (ex, ey), (tx, ty) = center, edge, twelve
    angle = degrees(atan2(tx - cx, cy - ty))
    return Dial(cx, cy, hypot(ex - cx, ey - cy), angle)


def snap_twelve(image, dial: Dial) -> Dial:
    """Rapatkan klik angka 12 yang kira-kira ke indeks jam terdekat."""
    index = estimate_twelve(_gray(image), dial.cx, dial.cy, dial.r)
    if index is None:
        return dial
    shift = (index - dial.theta12_deg + 15) % 30 - 15
    if abs(shift) > MAX_TWELVE_SNAP_DEG:
        return dial
    return replace(dial, theta12_deg=dial.theta12_deg + shift)


def estimate_twelve(gray, cx, cy, r) -> float | None:
    """Arah 12 dari pola 12 indeks, dengan anggapan 12 kira-kira di atas (+-15 derajat)."""
    polar = polar_unwrap(gray, cx, cy, r, 0.75, 0.98, N_ANGLES, 40).astype(float)
    profile = np.abs(polar - np.median(polar, axis=0)).mean(axis=1)
    if profile.sum() < N_ANGLES:  # praktis polos
        return None
    theta = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
    harmonic = np.sum(profile * np.exp(-12j * theta))
    if abs(harmonic) < MIN_TWELVE_STRENGTH * profile.sum():
        return None
    return float(np.degrees(-np.angle(harmonic) / 12))


def polar_unwrap(gray, cx, cy, r, start, stop, n_angles, n_radii) -> np.ndarray:
    """Citra (sudut, radius) pada pita start*r sampai stop*r; sudut 0 = atas, searah jarum jam."""
    theta = 2 * np.pi * np.arange(n_angles) / n_angles
    radii = r * np.linspace(start, stop, n_radii)
    x = cx + np.outer(np.sin(theta), radii)
    y = cy - np.outer(np.cos(theta), radii)
    return cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _find_circle(gray, scale):
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    side = min(small.shape)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=side / 4,
                               param1=120, param2=60,
                               minRadius=int(side * 0.12), maxRadius=int(side * 0.5))
    if circles is None:
        return None
    return np.ravel(circles[0])[:3] / scale


def _refine(gray, cx, cy, r):
    """Cocokkan lingkaran ke tepi dial yang paling tegas di sekitar tebakan awal."""
    start, stop, n_radii = 0.75, 1.25, 200
    radii = np.linspace(start, stop, n_radii)
    theta = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
    for window in (0.06, 0.03):
        polar = polar_unwrap(gray, cx, cy, r, start, stop, N_ANGLES, n_radii).astype(float)
        slope = cv2.GaussianBlur(np.gradient(polar, axis=1), (9, 1), 0)
        edge = np.argmax(np.abs(slope.mean(axis=0)))
        near = np.abs(radii - radii[edge]) <= window
        found = r * radii[near][np.argmax(np.abs(slope[:, near]), axis=1)]
        # jarak tepi per sudut = r + dx sin - dy cos
        design = np.column_stack([np.ones(N_ANGLES), np.sin(theta), -np.cos(theta)])
        keep = np.abs(found - np.median(found)) <= 0.04 * r
        shift = np.linalg.lstsq(design[keep], found[keep], rcond=None)[0]
        r, cx, cy = float(shift[0]), float(cx + shift[1]), float(cy + shift[2])
    return cx, cy, r
