"""Alur pengukuran satu video: waktu acuan -> jarum detik -> selisih dan laju."""
from dataclasses import dataclass

import cv2
import numpy as np

from analysis.regression import MIN_HARMONIC_DURATION_S, MIN_POINTS, RateFit, fit_rate
from beacon.image import decode_beacon
from reference.base import FrameTimes, TimeReference
from reference.beacon import BeaconNotFound, BeaconReference
from reference.file_clock import FileClockReference
from vision.angle import angle_to_seconds, unwrap_seconds, wrap30
from vision.dial import Dial, detect_dial
from vision.hands import HandTrack, track_second_hand

MIN_READ_FRACTION = 0.5
MAX_PLAUSIBLE_RATE = 300.0
MAX_DIAL_SHIFT = 0.03  # pecahan radius


class MeasurementRejected(Exception):
    pass


@dataclass(frozen=True)
class Measurement:
    fit: RateFit
    times: FrameTimes
    track: HandTrack
    errors: np.ndarray  # selisih jam terhadap acuan per frame terbaca, detik
    offset_s: float | None  # None jika acuannya tidak absolut
    sigma_offset: float
    warnings: list[str]


def propose_dial(source, samples=9) -> Dial | None:
    positions = np.linspace(0, source.frame_count - 1, samples).astype(int)
    return _dial_in(list(_pick(source, positions).values()))


def measure_with_fallback(source, dial: Dial) -> Measurement:
    """Pakai kode waktu; jika tidak ada, hanya laju dari clock kamera."""
    try:
        return measure(source, BeaconReference(), dial)
    except BeaconNotFound:
        warning = ("Kode waktu NTP tidak terbaca. Hasil memakai clock kamera, "
                   "sehingga selisih terhadap NTP tidak diketahui.")
        return measure(source, FileClockReference(), dial, [warning])


def measure(source, reference: TimeReference, dial: Dial, warnings=()) -> Measurement:
    times = reference.resolve(source)
    warnings = [*warnings, *times.warnings]
    track = track_second_hand(source, times.t_ref, dial)
    if track.read_fraction < MIN_READ_FRACTION or len(track.t_ref) < MIN_POINTS:
        raise MeasurementRejected(
            f"Jarum detik hanya terbaca di {track.read_fraction:.0%} frame. Pastikan lingkaran "
            "dial tepat, jam terlihat tajam tanpa pantulan, dan rekaman cukup panjang."
        )

    seconds = angle_to_seconds(track.angle_deg, dial.theta12_deg)
    watch = unwrap_seconds(seconds, track.t_ref)
    fit = fit_rate(track.t_ref, watch)

    if np.ptp(track.t_ref) < MIN_HARMONIC_DURATION_S:
        warnings.append("Rekaman kurang dari 55 detik, sehingga efek kamera miring tidak "
                        "bisa dikoreksi. Rekam 1 menit penuh untuk hasil yang lebih baik.")
    if abs(fit.rate_s_per_day) > MAX_PLAUSIBLE_RATE:
        warnings.append("Laju di luar ±300 s/d, kemungkinan salah deteksi.")
    if _camera_moved(source):
        warnings.append("Posisi jam di video bergeser selama rekaman. Pakai penyangga HP "
                        "lalu rekam ulang.")

    center = fit.offset_s
    raw = seconds - track.t_ref % 60
    return Measurement(
        fit=fit,
        times=times,
        track=track,
        errors=center + wrap30(raw - center),
        offset_s=fit.offset_s if times.absolute else None,
        sigma_offset=float(np.hypot(fit.sigma_offset, times.sigma_s)),
        warnings=warnings,
    )


def _camera_moved(source) -> bool:
    last = source.frame_count - 1
    images = _pick(source, [0, 1, 2, last - 3, last - 2, last - 1])
    first = _dial_in([image for i, image in images.items() if i <= 2])
    final = _dial_in([image for i, image in images.items() if i > 2])
    if first is None or final is None:
        return False
    return np.hypot(first.cx - final.cx, first.cy - final.cy) > MAX_DIAL_SHIFT * first.r


def _pick(source, positions) -> dict[int, np.ndarray]:
    wanted = {int(p) for p in positions}
    return {i: frame.image for i, frame in enumerate(source) if i in wanted}


def _dial_in(images) -> Dial | None:
    if not images:
        return None
    readings = (decode_beacon(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in images)
    beacon = next((r.corners for r in readings if r), None)
    return detect_dial(images, exclude=beacon)
