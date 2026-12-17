"""Pelacakan jarum detik: satu-satunya benda di dial yang bergerak 6 derajat per detik."""
from dataclasses import dataclass

import cv2
import numpy as np

from vision.dial import Dial, polar_unwrap

N_ANGLES = 1440
BINS_PER_DEG = N_ANGLES / 360
BAND = (0.5, 0.9)  # pecahan radius; ekor jarum berada di dalam pita ini
N_RADII = 80
HAND_SPEED_DEG_S = 6.0
BACKGROUND_WINDOW_S = 20.0  # jarum menit bergeser 6 derajat per menit, jadi latar harus lokal
BACKGROUND_FRAMES = 60
SEARCH_DEG = 12.0
CENTROID_DEG = 3.0
MIN_PEAK_MAD = 4.0
MIN_PEAK_LEVEL = 4.0  # tingkat keabuan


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
    angles, valid = np.zeros(len(t_ref)), np.zeros(len(t_ref), bool)
    for i, profile in enumerate(profiles):
        window = profile[(start + shift[i] + offsets) % N_ANGLES]
        peak = near + int(np.argmax(window[near:-near]))
        threshold = MIN_PEAK_MAD * 1.4826 * np.median(np.abs(profile - np.median(profile)))
        valid[i] = window[peak] > max(threshold, MIN_PEAK_LEVEL)
        local = slice(peak - near, peak + near + 1)
        weight = np.clip(window[local] - window[peak] / 2, 0, None)
        if valid[i]:
            center = np.sum(weight * offsets[local]) / weight.sum()
            angles[i] = (start + shift[i] + center) / BINS_PER_DEG % 360
    return HandTrack(t_ref[valid], angles[valid], float(valid.mean()))


def _motion_profiles(polars, t_ref):
    """Beda tiap frame terhadap latar di sekitarnya, dirata-ratakan sepanjang radius."""
    elapsed = t_ref - t_ref[0]
    half = BACKGROUND_WINDOW_S / 2
    centers = np.arange(half, max(elapsed[-1] - half, half) + half, half)
    backgrounds = []
    for center in centers:
        members = np.flatnonzero(np.abs(elapsed - center) <= half)
        picks = members[np.linspace(0, len(members) - 1, BACKGROUND_FRAMES).astype(int)]
        backgrounds.append(np.median(polars[np.unique(picks)], axis=0))

    profiles = np.empty((len(polars), N_ANGLES))
    for i, polar in enumerate(polars):
        background = backgrounds[int(np.argmin(np.abs(centers - elapsed[i])))]
        profiles[i] = np.abs(polar - background).mean(axis=1)
    profiles -= np.median(profiles, axis=1, keepdims=True)
    width = int(BINS_PER_DEG) | 1
    padded = np.concatenate([profiles[:, -width:], profiles, profiles[:, :width]], axis=1)
    return cv2.blur(padded, (width, 1))[:, width:-width]
