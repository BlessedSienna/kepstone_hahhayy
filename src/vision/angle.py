"""Konversi sudut jarum ke detik. Sudut searah jarum jam, 0 = atas citra."""
import numpy as np


def angle_to_seconds(angle_deg, theta12_deg):
    return np.mod(np.asarray(angle_deg, float) - theta12_deg, 360.0) / 6.0


def unwrap_seconds(seconds, t_ref):
    """Detik kontinu melewati 60 -> 0. Waktu acuan dipakai supaya jeda panjang tetap benar."""
    t = np.asarray(t_ref, float)
    elapsed = t - t[0]
    gap = np.asarray(seconds, float) - elapsed
    center = np.angle(np.mean(np.exp(2j * np.pi * gap / 60))) * 60 / (2 * np.pi) % 60
    return elapsed + center + wrap30(gap - center)


def wrap30(value):
    """Bungkus selisih ke [-30, 30), karena jarum detik berulang tiap 60 detik."""
    return (value + 30.0) % 60.0 - 30.0
