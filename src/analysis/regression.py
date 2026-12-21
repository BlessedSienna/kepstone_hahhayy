"""Regresi waktu jam terhadap waktu acuan dalam satu rekaman."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from vision.angle import wrap30

SECONDS_PER_DAY = 86400.0
MIN_HARMONIC_DURATION_S = 55.0
SYSTEMATIC_OFFSET_S = 0.05
# Detak jarum beririsan dengan frame rate: walau bacaan sempurna, laju dari satu menit video
# 30 fps tetap meleset sekitar 14 s/d (rms) dengan sebaran tidak normal, jadi dipakai 20 s/d.
BEAT_SIGMA_RATE = 20.0
BEAT_SIGMA_FPS = 30.0
BEAT_SIGMA_DURATION_S = 60.0
MIN_POINTS = 20


@dataclass(frozen=True)
class RateFit:
    rate_s_per_day: float
    sigma_rate: float
    offset_s: float
    sigma_offset: float
    t_mid: float
    residuals: np.ndarray
    r2: float
    harmonics_used: bool


def fit_rate(t_ref, watch_seconds) -> RateFit:
    t = np.asarray(t_ref, float)
    watch = np.asarray(watch_seconds, float)
    if len(t) < MIN_POINTS:
        raise ValueError(f"Perlu minimal {MIN_POINTS} titik, hanya ada {len(t)}")

    t_mid = (t.min() + t.max()) / 2
    dt = t - t_mid
    error = watch - dt
    harmonics = bool(np.ptp(t) >= MIN_HARMONIC_DURATION_S)

    # Fase awal dari pembacaan yang masih terdistorsi, lalu diperbaiki dari garis hasil fit.
    true_watch = watch
    for _ in range(3 if harmonics else 1):
        design = _design_matrix(dt, true_watch if harmonics else None)
        coef, keep = _robust_solve(design, error)
        true_watch = dt + coef[0] + coef[1] * dt
    residuals = error - design @ coef

    kept = residuals[keep]
    dof = max(len(kept) - design.shape[1], 1)
    variance = kept @ kept / dof
    covariance = np.linalg.pinv(design[keep].T @ design[keep]) * variance
    inflation = _autocorrelation_inflation(kept)
    sigma_rate = np.sqrt(covariance[1, 1]) * inflation * SECONDS_PER_DAY
    sigma_offset = np.sqrt(covariance[0, 0]) * inflation

    spread = np.sum((watch[keep] - watch[keep].mean()) ** 2)
    return RateFit(
        rate_s_per_day=float(coef[1] * SECONDS_PER_DAY),
        sigma_rate=float(np.hypot(sigma_rate, _beat_sigma(t))),
        offset_s=float(wrap30(coef[0] - t_mid % 60)),
        sigma_offset=float(np.hypot(sigma_offset, SYSTEMATIC_OFFSET_S)),
        t_mid=float(t_mid),
        residuals=residuals,
        r2=float(1 - kept @ kept / spread),
        harmonics_used=harmonics,
    )


def ticks_once_per_second(t_ref, residuals) -> bool:
    """Jarum quartz diam selama satu detik, sehingga residualnya berbentuk gigi gergaji 1 Hz."""
    if np.std(residuals) < 0.15:  # gigi gergaji 1 detik punya simpangan 0,29
        return False
    phases = np.arange(0, 1, 0.05)
    teeth = -np.mod(np.asarray(t_ref)[:, None] + phases, 1.0)
    teeth -= teeth.mean(axis=0)
    centered = residuals - np.mean(residuals)
    correlation = centered @ teeth / (np.linalg.norm(teeth, axis=0) * np.linalg.norm(centered))
    return bool(correlation.max() > 0.8)


def _design_matrix(dt, watch):
    columns = [np.ones_like(dt), dt]
    if watch is not None:
        # Pusat dial meleset muncul sekali per putaran, kamera miring dua kali.
        phase = 2 * np.pi * watch / 60
        columns += [np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase)]
    return np.column_stack(columns)


def _robust_solve(design, target):
    start = np.zeros(design.shape[1])
    start[0] = np.median(target)
    coef = least_squares(
        lambda c: design @ c - target, start, loss="soft_l1", f_scale=0.05, x_scale="jac"
    ).x
    keep = np.ones(len(target), bool)
    for _ in range(5):
        residuals = target - design @ coef
        center = np.median(residuals[keep])
        scale = 1.4826 * np.median(np.abs(residuals[keep] - center))
        updated = np.abs(residuals - center) <= max(5 * scale, 0.05)
        coef = np.linalg.lstsq(design[updated], target[updated], rcond=None)[0]
        if np.array_equal(updated, keep):
            break
        keep = updated
    return coef, updated


def _beat_sigma(t):
    duration = np.ptp(t)
    fps = len(t) / duration
    return (BEAT_SIGMA_RATE * max(1.0, BEAT_SIGMA_FPS / fps)
            * max(1.0, BEAT_SIGMA_DURATION_S / duration))


def _autocorrelation_inflation(residuals):
    """Residual antar frame saling terkait, jadi jumlah data efektifnya lebih kecil."""
    power = residuals @ residuals
    if power == 0:
        return 1.0
    rho = np.clip(residuals[:-1] @ residuals[1:] / power, 0.0, 0.95)
    return float(np.sqrt((1 + rho) / (1 - rho)))
