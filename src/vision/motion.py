"""Deteksi kamera atau jam yang bergerak selama rekaman."""
import cv2
import numpy as np

from vision.dial import Dial, polar_unwrap

SAMPLES = 40
PATCH_PX = 256
PATCH_RADIUS = 1.4  # setengah sisi potongan, pecahan radius dial
RING = (0.8, 1.2)  # indeks jam dan tepi casing, di luar jangkauan sebagian besar jarum
RING_ANGLES = 1440
MAX_SHIFT = 0.03  # pecahan radius
MAX_TURN_DEG = 0.5  # setara 0,08 detik
TURN_SEARCH_DEG = 3.0  # garis menit berulang tiap 6 derajat, jadi putaran lebih jauh ambigu
MIN_RESPONSE = 0.05


def moved_during_recording(source, dial: Dial) -> bool:
    """Bandingkan potongan citra di sekitar dial dengan pertengahan rekaman, sepanjang video."""
    step = max(1, source.frame_count // SAMPLES)
    views = []
    for i, frame in enumerate(source):
        if i % step == 0:
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            views.append((_patch(gray, dial), _ring(gray, dial)))

    # Frame tengah lebih aman sebagai pembanding: di awal, fokus atau gambar sering belum siap.
    middle_patch, middle_ring = views[len(views) // 2]
    window = cv2.createHanningWindow((PATCH_PX, PATCH_PX), cv2.CV_32F)
    moved = unmatched = 0
    for patch, ring in views:
        (dx, dy), seen_shift = cv2.phaseCorrelate(middle_patch, patch, window)
        if seen_shift < MIN_RESPONSE:
            unmatched += 1
            continue
        shift = np.hypot(dx, dy) * 2 * PATCH_RADIUS / PATCH_PX
        moved += bool(shift > MAX_SHIFT or abs(_turn(middle_ring, ring)) > MAX_TURN_DEG)
    # Satu frame buram tidak dihitung; citra yang umumnya tidak bisa dibandingkan dianggap berubah.
    return moved >= 2 or unmatched > len(views) / 2


def _turn(reference, ring):
    """Putaran (derajat) yang paling cocok di antara kedua cincin."""
    reach = round(TURN_SEARCH_DEG * RING_ANGLES / 360)
    lags = np.arange(-reach, reach + 1)
    match = [np.sum(reference * np.roll(ring, -lag, axis=0)) for lag in lags]
    return lags[int(np.argmax(match))] * 360 / RING_ANGLES


def _patch(gray, dial):
    scale = PATCH_PX / (2 * PATCH_RADIUS * dial.r)
    matrix = np.float32([[scale, 0, PATCH_PX / 2 - scale * dial.cx],
                         [0, scale, PATCH_PX / 2 - scale * dial.cy]])
    return cv2.warpAffine(gray, matrix, (PATCH_PX, PATCH_PX), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _ring(gray, dial):
    ring = polar_unwrap(gray, dial.cx, dial.cy, dial.r, *RING, RING_ANGLES, 64).astype(np.float32)
    return ring - ring.mean(axis=0)  # lingkaran casing tidak membawa informasi putaran
