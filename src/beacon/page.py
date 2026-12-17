"""Halaman kode waktu untuk layar laptop, dengan jam simulasi opsional."""
import json
from dataclasses import dataclass
from pathlib import Path

from beacon.codec import CODE_PERIOD_MS
from beacon.image import CANVAS_UNITS, GRID_ORIGIN, MARKER_ORIGINS, marker_modules
from beacon.image import MARKER_UNITS
from reference.ntp import MAX_AGE_S, NtpSync
from vision.angle import wrap30

TEMPLATE = Path(__file__).with_name("beacon.html")
SIM_ANCHOR = 1_767_225_600.0  # 2026-01-01 00:00 UTC


@dataclass(frozen=True)
class SimWatch:
    rate_s_per_day: float


def sim_offset(now, sim: SimWatch) -> float:
    """Selisih jam simulasi; jangkar tetap membuat dua rekaman berjauhan tetap konsisten."""
    return wrap30(sim.rate_s_per_day * (now - SIM_ANCHOR) / 86400)


def build_page(sync: NtpSync, sim: SimWatch | None = None) -> str:
    config = {
        "offsetMs": sync.offset_s * 1000,
        "syncedAtMs": sync.synced_at * 1000,
        "maxAgeMs": MAX_AGE_S * 1000,
        "codePeriodMs": CODE_PERIOD_MS,
        "canvasUnits": CANVAS_UNITS,
        "markerUnits": MARKER_UNITS,
        "gridOrigin": GRID_ORIGIN,
        "markers": [
            {"origin": origin, "modules": marker_modules(i).tolist()}
            for i, origin in enumerate(MARKER_ORIGINS)
        ],
        "sim": sim and {"rate": sim.rate_s_per_day, "anchorMs": SIM_ANCHOR * 1000},
    }
    text = json.dumps(config).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf8").replace("__CONFIG__", text)
