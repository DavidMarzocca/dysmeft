"""Common figure style for confidence contours and likelihood profiles from saved scans.

This module needs Matplotlib, an optional dependency (``pip install "dysmeft[plots]"``).
It draws results that were already computed: it never evaluates the likelihood.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from .likelihood import analysis_label

ANALYSIS_COLORS = {
    "ATLAS_ll_Run2": "#76ad88",
    "ATLAS_lnu_Run2": "#9b7cb8",
    "ATLAS_tautau_Run2": "#b5a253",
    "CMS_ll_Run2": "#de9b63",
    "CMS_lnu_Run2": "#c4708f",
    "CMS_taunu_Run2": "#4fa3a5",
    "CMS_ll_Run3": "#70a7ce",
}
ANALYSIS_WIDTH = 1.7
COMBINED_WIDTH = 2.5
STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 13,
    "axes.titlesize": 12,
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
}
# Panel geometry in points, shared by every figure so that their axes have equal sizes.
_WIDTH, _HEIGHT = 466.127421875, 369.705546875
_PANEL = (47.29375, 40.871875, 411.633672, 306.633672)


def series_style(
    members: Sequence[str], *, combined_label: str = "Combination"
) -> tuple[str, Any, float]:
    """Legend label, colour and line width of a selection of analyses.

    A single analysis gets its typeset name and its own light colour; a combination is a
    thicker black line.
    """
    if len(members) == 1:
        (name,) = members
        return (
            analysis_label(name, typeset=True),
            ANALYSIS_COLORS.get(name, "#8f8f8f"),
            ANALYSIS_WIDTH,
        )
    return combined_label, "black", COMBINED_WIDTH


def _figure(n_legend: int, per_row: int):
    rows = ceil(n_legend / per_row)
    ncols = ceil(n_legend / rows)
    legend_height = 16 + 13 * rows
    height = _HEIGHT + legend_height
    fig = plt.figure(figsize=(_WIDTH / 72, height / 72))
    ax = fig.add_axes(
        [
            _PANEL[0] / _WIDTH,
            (_PANEL[1] + legend_height) / height,
            _PANEL[2] / _WIDTH,
            _PANEL[3] / height,
        ]
    )
    ax.set_axisbelow(True)
    ax.grid(color=".88", lw=0.6)
    return fig, ax, ncols, height


def _finish(fig, ax, handles, ncols, height, target):
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=ncols,
        bbox_to_anchor=(0.5, 4 / height),
        frameon=False,
        handlelength=2.8,
        columnspacing=1.6,
        fontsize=8.5,
    )
    # Keep the panel dimensions when the y tick labels are wider than in the W,Y figure.
    fig.canvas.draw()
    label_box = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    extra = max(0.0, 5.0 - 72 * label_box.x0 / fig.dpi)
    if extra:
        pos = ax.get_position()
        fig.set_size_inches((_WIDTH + extra) / 72, height / 72)
        ax.set_position(
            [
                (pos.x0 * _WIDTH + extra) / (_WIDTH + extra),
                pos.y0,
                pos.width * _WIDTH / (_WIDTH + extra),
                pos.height,
            ]
        )
    target = Path(target)
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=180)
    plt.close(fig)


def plot_contours(
    target: str | Path,
    series: Sequence[tuple[dict[str, Any], str, Any, float]],
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    xlabel: str,
    ylabel: str,
    title: str,
    x_step: float | None = None,
    y_step: float | None = None,
) -> None:
    """Draw saved two-parameter confidence boundaries and write ``target``.pdf and .png.

    Each entry of series is (scan, label, colour, width), where scan is a result of
    ``Likelihood.scan_plane`` or ``scan_2d``. Every boundary path is drawn in its saved
    order, including open paths that end on the scan rectangle. A scan without a boundary
    inside the rectangle draws nothing; its legend entry is marked "(no bound)".
    """
    with plt.rc_context(STYLE):
        fig, ax, ncols, height = _figure(len(series), 3)
        ax.set(xlim=x_range, ylim=y_range, xlabel=xlabel, ylabel=ylabel, title=title)
        if x_step is not None:
            ax.xaxis.set_major_locator(MultipleLocator(x_step))
        if y_step is not None:
            ax.yaxis.set_major_locator(MultipleLocator(y_step))
        ax.axhline(0, color=".35", lw=0.8)
        ax.axvline(0, color=".35", lw=0.8)
        handles = []
        for scan, label, color, width in series:
            for path in scan["contours"]:
                ax.plot(*np.asarray(path).T, color=color, ls="-", lw=width)
            if not scan["contours"]:
                label += " (no bound)"
            handles.append(Line2D([], [], color=color, ls="-", lw=width, label=label))
        _finish(fig, ax, handles, ncols, height, target)


def plot_profiles(
    target: str | Path,
    series: Sequence[tuple[dict[str, Any], str, Any, float]],
    *,
    x_range: tuple[float, float],
    xlabel: str,
    title: str,
    y_max: float = 10.0,
    x_step: float | None = None,
) -> None:
    """Draw saved one-parameter Δχ² profiles and write ``target``.pdf and .png.

    Each entry of series is (scan, label, colour, width), where scan is a result of
    ``Likelihood.scan_line`` or ``scan_1d``. Every curve is measured from its own minimum.
    The dotted line is the confidence threshold of the scans, which must agree.
    """
    thresholds = {round(scan["threshold"], 12) for scan, *_ in series}
    if len(thresholds) != 1:
        raise ValueError("The profiles use different confidence thresholds")
    (threshold,) = thresholds
    confidence = series[0][0]["confidence"]
    with plt.rc_context(STYLE):
        fig, ax, ncols, height = _figure(len(series) + 1, 3)
        ax.set(
            xlim=x_range,
            ylim=(0, y_max),
            xlabel=xlabel,
            ylabel=r"$\Delta\chi^2$",
            title=title,
        )
        if x_step is not None:
            ax.xaxis.set_major_locator(MultipleLocator(x_step))
        ax.axvline(0, color=".35", lw=0.8)
        ax.axhline(threshold, color=".35", lw=1.0, ls=":")
        handles = []
        for scan, label, color, width in series:
            x = np.asarray(scan["x"], dtype=float)
            y = np.asarray(
                [np.nan if v is None else v for v in scan["delta_chi2"]], dtype=float
            )
            ax.plot(x, y, color=color, ls="-", lw=width)
            handles.append(Line2D([], [], color=color, ls="-", lw=width, label=label))
        handles.append(
            Line2D([], [], color=".35", ls=":", lw=1.0, label=f"{confidence:.0%} CL")
        )
        _finish(fig, ax, handles, ncols, height, target)
