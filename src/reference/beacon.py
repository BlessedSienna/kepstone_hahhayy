"""Acuan utama: kode waktu NTP yang ikut terekam di video."""
import cv2
import numpy as np

from beacon.codec import CODE_PERIOD_MS
from beacon.image import decode_beacon
from reference.base import FrameTimes

MIN_READINGS = 10
MIN_COVERAGE = 0.5
HALF_PERIOD_S = CODE_PERIOD_MS / 2000
MAX_LINE_RESIDUAL_S = 0.08
SIGMA_S = 0.02


class BeaconNotFound(Exception):
    pass


class BeaconReference:
    def resolve(self, source) -> FrameTimes:
        media, read_media, read_time = [], [], []
        for frame in source:
            media.append(frame.media_time)
            reading = decode_beacon(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY))
            if reading:
                read_media.append(frame.media_time)
                read_time.append(reading.unix_ms / 1000 + HALF_PERIOD_S)
        media, read_media, read_time = map(np.array, (media, read_media, read_time))

        if len(read_media) < MIN_READINGS or np.ptp(read_media) < MIN_COVERAGE * np.ptp(media):
            raise BeaconNotFound("Kode waktu tidak terbaca di sebagian besar video.")

        line, residuals = _fit_line(read_media, read_time)
        warnings = []
        if np.percentile(np.abs(residuals), 95) <= MAX_LINE_RESIDUAL_S:
            t_ref = line(media)
        else:
            t_ref = _interpolate(media, read_media, read_time)
            warnings.append(
                "Kecepatan video berubah di tengah rekaman. Waktu diinterpolasi antar kode, "
                "sehingga hasilnya kurang teliti."
            )
        return FrameTimes(t_ref, "NTP (kode waktu)", True, SIGMA_S, warnings)


def _fit_line(x, y):
    """Garis robust; kode yang salah baca dibuang lewat median kemiringan."""
    x0, y0 = np.median(x), np.median(y)
    half = len(x) // 2
    slope = np.median((y[half:half * 2] - y[:half]) / (x[half:half * 2] - x[:half]))
    intercept = np.median(y - y0 - slope * (x - x0))
    for _ in range(3):
        residuals = y - y0 - slope * (x - x0) - intercept
        keep = np.abs(residuals) <= 2 * HALF_PERIOD_S
        if keep.sum() < MIN_READINGS:
            break
        slope, intercept = np.polyfit(x[keep] - x0, y[keep] - y0, 1)
    residuals = y - y0 - slope * (x - x0) - intercept
    return (lambda m: y0 + intercept + slope * (m - x0)), residuals


def _interpolate(media, read_media, read_time):
    codes = np.unique(read_time)
    centers = np.array([read_media[read_time == code].mean() for code in codes])
    order = np.argsort(centers)
    return np.interp(media, centers[order], codes[order])
