"""Interface sumber waktu acuan.

Sumber baru, misalnya LED ESP32, cukup menyediakan resolve() dengan bentuk yang sama.
"""
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from capture.source import Frame


@dataclass(frozen=True)
class FrameTimes:
    t_ref: np.ndarray  # satu nilai per frame, detik
    label: str
    absolute: bool  # True jika t_ref adalah waktu Unix, bukan sekadar waktu relatif
    sigma_s: float
    warnings: list[str] = field(default_factory=list)


class TimeReference(Protocol):
    def resolve(self, source: Iterable[Frame]) -> FrameTimes: ...
