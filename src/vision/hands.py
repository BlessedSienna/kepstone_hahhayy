"""Pelacakan jarum detik: satu-satunya benda di dial yang bergerak 6 derajat per detik."""
from dataclasses import dataclass

import cv2
import numpy as np

from vision.dial import Dial, polar_unwrap

N_ANGLES = 1440
BINS_PER_DEG = N_ANGLES / 360
BAND = (0.5, 0.9)  # pecahan radius; mulai 0,5 supaya ekor jarum tidak ikut terbaca
N_RADII = 80
HAND_SPEED_DEG_S = 6.0
BACKGROUND_WINDOW_S = 20.0  # jarum menit bergeser 6 derajat per menit, jadi latar harus lokal
BACKGROUND_FRAMES = 60
SEARCH_DEG = 12.0
CENTROID_DEG = 3.0
MIN_PEAK_MAD = 4.0
MIN_PEAK_LEVEL = 4.0  # tingkat keabuan
MIN_RELATIVE_PEAK = 0.5  # jarum detik yang tertutup jarum lain jauh lebih lemah dari biasanya
SLOW_HAND_WINDOW_S = 4.0
MAX_SLOW_ZONE = 0.25  # lebih luas dari ini berarti cahaya atau kamera yang berubah, bukan jarum


@dataclass(frozen=True)
class HandTrack:
    t_ref: np.ndarray  # hanya frame yang terbaca
    angle_deg: np.ndarray  # searah jarum jam dari atas citra
    read_fraction: float


def track_second_hand(source, t_ref, dial: Dial) -> HandTrack:
    t_ref = np.asarray(t_ref, float)
    polars = np.stack([
        polar_unwrap(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY),
                     dial.cx, dial.cy, dial.r, *BAND, N_ANGLES, N_RADII)
        for frame in source
    ])
    profiles = _motion_profiles(polars, t_ref)

    # Luruskan tiap frame sepanjang gerak jarum, sehingga jarum menumpuk di satu sudut.
    travel = HAND_SPEED_DEG_S * (t_ref - t_ref[0])
    shift = np.round(travel * BINS_PER_DEG).astype(int)
    bins = (np.arange(N_ANGLES) + shift[:, None]) % N_ANGLES
    aligned = np.take_along_axis(profiles, bins, axis=1)
    start = int(np.argmax(aligned.sum(axis=0)))

    reach = int(SEARCH_DEG * BINS_PER_DEG)
    near = int(CENTROID_DEG * BINS_PER_DEG)
    offsets = np.arange(-reach - near, reach + near + 1)
    blocked = _slow_hand_zone(polars, t_ref, float(np.median(aligned[:, start])))
    angles, peaks = np.zeros(len(t_ref)), np.zeros(len(t_ref))
    valid = np.zeros(len(t_ref), bool)
    for i, profile in enumerate(profiles):
        bins = (start + shift[i] + offsets) % N_ANGLES
        window = np.where(blocked[bins], 0, profile[bins])
        peak = near + int(np.argmax(window[near:-near]))
        local = slice(peak - near, peak + near + 1)
        peaks[i] = window[peak]
        threshold = MIN_PEAK_MAD * 1.4826 * np.median(np.abs(profile - np.median(profile)))
        valid[i] = (peaks[i] > max(threshold, MIN_PEAK_LEVEL)) and not blocked[bins[local]].any()
        if valid[i]:
            weight = np.clip(window[local] - window[peak] / 2, 0, None)
            center = np.sum(weight * offsets[local]) / weight.sum()
            angles[i] = (start + shift[i] + center) / BINS_PER_DEG % 360
    if valid.any():
        valid &= peaks > MIN_RELATIVE_PEAK * np.median(peaks[valid])
    return HandTrack(t_ref[valid], angles[valid], float(valid.mean()))


def _slow_hand_zone(polars, t_ref, hand_level):
    """Sudut yang dilewati jarum menit. Tepinya bisa lebih kontras daripada jarum detik."""
    first = polars[t_ref <= t_ref[0] + SLOW_HAND_WINDOW_S]
    last = polars[t_ref >= t_ref[-1] - SLOW_HAND_WINDOW_S]
    before, after = (np.median(part[::max(1, len(part) // BACKGROUND_FRAMES)], axis=0)
                     for part in (first, last))
    change = _smooth(np.abs(after - before).mean(axis=1)[None])[0]
    zone = change - np.median(change) > 0.15 * hand_level
    return zone if zone.mean() <= MAX_SLOW_ZONE else np.zeros(N_ANGLES, bool)


def _smooth(profiles):
    width = int(BINS_PER_DEG) | 1
    padded = np.concatenate([profiles[:, -width:], profiles, profiles[:, :width]], axis=1)
    return cv2.blur(padded, (width, 1))[:, width:-width]


def _motion_profiles(polars, t_ref):
    """Beda tiap frame terhadap latar di waktu terdekat, dirata-ratakan sepanjang radius."""
    elapsed = t_ref - t_ref[0]
    half = BACKGROUND_WINDOW_S / 2
    centers = np.arange(half, max(elapsed[-1] - half, half) + half, half)
    near = [np.flatnonzero(np.abs(elapsed - center) <= half) for center in centers]
    filled = [i for i, members in enumerate(near) if len(members)]  # kosong saat rekaman di-pause
    centers = centers[filled]
    backgrounds = []
    for members in (near[i] for i in filled):
        picks = members[np.linspace(0, len(members) - 1, BACKGROUND_FRAMES).astype(int)]
        backgrounds.append(np.median(polars[np.unique(picks)], axis=0))

    profiles = np.empty((len(polars), N_ANGLES))
    for i, polar in enumerate(polars):
        background = backgrounds[int(np.argmin(np.abs(centers - elapsed[i])))]
        profiles[i] = np.abs(polar - background).mean(axis=1)
    profiles -= np.median(profiles, axis=1, keepdims=True)
    return _smooth(profiles)
