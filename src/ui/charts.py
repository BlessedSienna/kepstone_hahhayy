"""Grafik statis. Satu seri per grafik, jadi judul menggantikan legenda."""
from datetime import datetime

import matplotlib.dates as mdates
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from analysis.regression import SECONDS_PER_DAY
from ui.format import signed
from vision.angle import wrap30

SERIES, INK, MUTED, AXIS, GRID = "#257de0", "#191919", "#666666", "#c2c2c2", "#ececec"


def error_chart(measurement) -> Figure:
    fit, track = measurement.fit, measurement.track
    elapsed = track.t_ref - track.t_ref[0]
    line = fit.offset_s + fit.rate_s_per_day / SECONDS_PER_DAY * (track.t_ref - fit.t_mid)
    figure, axes = _axes("Selisih jam terhadap acuan", "detik sejak awal rekaman", "detik")
    axes.plot(elapsed, measurement.errors, ".", ms=4, color=SERIES, alpha=0.5, mew=0)
    axes.plot(elapsed, line, color=INK, lw=2)
    axes.annotate("garis regresi", (elapsed[-1], line[-1]), xytext=(0, 8), ha="right",
                  textcoords="offset points", color=INK, fontsize=9)
    _zoom(axes, measurement.errors)
    return figure


def residual_chart(measurement) -> Figure:
    track, residuals = measurement.track, measurement.fit.residuals
    figure, axes = _axes("Residual: sisa galat setelah regresi", "detik sejak awal rekaman",
                         "detik")
    axes.axhline(0, color=AXIS, lw=1)
    axes.plot(track.t_ref - track.t_ref[0], residuals, ".", ms=4, color=SERIES, alpha=0.5, mew=0)
    _zoom(axes, residuals)
    return figure


def offset_chart(sessions) -> Figure:
    """Selisih tiap sesi, disambung melewati batas -30/+30 detik."""
    offsets = [sessions[0].offset_s]
    for session in sessions[1:]:
        offsets.append(offsets[-1] + wrap30(session.offset_s - offsets[-1]))
    times = [datetime.fromtimestamp(s.t_mid) for s in sessions]
    figure, axes = _axes("Selisih terhadap NTP di tiap sesi", "", "detik")
    axes.plot(times, offsets, "-o", color=SERIES, lw=2, ms=8, mec="white", mew=2)
    for i in {0, len(sessions) - 1}:
        axes.annotate(signed(sessions[i].offset_s, 2), (times[i], offsets[i]), xytext=(0, 10),
                      textcoords="offset points", ha="center", color=INK, fontsize=10)
    axes.margins(x=0.12, y=0.25)
    locator = mdates.AutoDateLocator(maxticks=7)
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H.%M"))
    return figure


def _axes(title, xlabel, ylabel):
    figure = Figure(figsize=(6.4, 3.4), dpi=150, layout="constrained", facecolor="white")
    axes = figure.subplots()
    axes.set_title(title, loc="left", color=INK, fontsize=11)
    axes.set_xlabel(xlabel, color=MUTED, fontsize=9)
    axes.set_ylabel(ylabel, color=MUTED, fontsize=9)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    axes.grid(axis="y", color=GRID, lw=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.5g}".replace(".", ",")))
    return figure, axes


def _zoom(axes, values):
    """Beberapa titik salah baca tidak boleh memampatkan sisa grafik."""
    low, high = np.percentile(values, [1, 99])
    pad = max((high - low) * 0.5, 0.05)
    axes.set_ylim(low - pad, high + pad)
