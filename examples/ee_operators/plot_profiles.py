"""Draw the dielectron Wilson-coefficient profiles from saved scan results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, ScalarFormatter
from scipy.interpolate import PchipInterpolator

from dysmeft import analysis_label
from dysmeft.plots import ANALYSIS_COLORS, STYLE

HERE = Path(__file__).resolve().parent
OPERATOR_LABELS = {
    "Clq1": r"C_{\ell q}^{(1)}",
    "Clq3": r"C_{\ell q}^{(3)}",
    "Clu": r"C_{\ell u}",
    "Cld": r"C_{\ell d}",
    "Cqe": r"C_{qe}",
    "Ceu": r"C_{eu}",
    "Ced": r"C_{ed}",
    "Cledq": r"C_{\ell edq}",
    "Clequ1": r"C_{\ell equ}^{(1)}",
    "Clequ3": r"C_{\ell equ}^{(3)}",
}
COMPLEX_OPERATORS = {"Cledq", "Clequ1", "Clequ3"}
ANALYSIS_STYLES = {
    "ATLAS_ll_Run2": "-",
    "ATLAS_lnu_Run2": (0, (5, 2)),
    "CMS_ll_Run2": "-",
    "CMS_ll_Run3": "-",
    "CMS_lnu_Run2": (0, (2, 1.7)),
}
LEVELS = {"68": 0.988946481478023, "95": 3.8414588206941205}
SUMMARY_STYLES = {"95": ("#c1d5e5", 7.0), "68": ("#245a83", 3.4)}
TEXT = "#233441"
MUTED = "#52616e"
GRID = "#dbe2e8"
UNIT = r"TeV$^{-2}$"


def coefficient_label(name):
    operator, indices = name.split("_", maxsplit=1)
    label = rf"[{OPERATOR_LABELS[operator]}]_{{{indices}}}"
    if operator in COMPLEX_OPERATORS:
        label = rf"\mathrm{{Re}}\,{label}"
    return f"${label}$"


def _format_x_axis(ax, bins=7):
    ax.xaxis.set_major_locator(MaxNLocator(nbins=bins))
    formatter = ScalarFormatter(useOffset=False, useMathText=True)
    formatter.set_powerlimits((-3, 4))
    ax.xaxis.set_major_formatter(formatter)


def _profile_extent(x, y, level):
    """Return the visible extent including linearly interpolated level crossings."""
    below = y <= level
    crosses = (below[:-1] != below[1:]) & np.isfinite(y[:-1]) & np.isfinite(y[1:])
    start = np.flatnonzero(crosses)
    finish = start + 1
    crossing_x = x[start] + (x[finish] - x[start]) * (level - y[start]) / (
        y[finish] - y[start]
    )
    return np.concatenate((x[below], crossing_x))


def _interpolate_profile(x, y):
    # Keep every saved point and preserve monotonicity between adjacent points.
    steps = np.diff(x)
    if len(x) < 3 or not np.isfinite(y).all() or np.any(steps <= 0):
        return x, y
    fractions = np.linspace(0.0, 1.0, 12, endpoint=False)
    dense = np.r_[np.ravel(x[:-1, None] + steps[:, None] * fractions), x[-1]]
    return dense, PchipInterpolator(x, y)(dense)


def _padded_limits(endpoints):
    lower = min(0.0, min(endpoints, default=0.0))
    upper = max(0.0, max(endpoints, default=0.0))
    padding = 0.045 * (upper - lower)
    return (lower - padding, upper + padding) if padding else (-1.0, 1.0)


def _format_profile_axes(ax, levels, *, bins):
    ax.set_ylim(0, 10)
    _format_x_axis(ax, bins)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.axvline(0, color="#9ba7b1", lw=0.75, zorder=1)
    for level in levels.values():
        ax.axhline(level, color="#a6b0b8", lw=0.65, linestyle=(0, (2, 2)), zorder=1.1)


def _profile_plot(entry, target, levels, subtitle):
    name = entry["name"]
    profiles = entry["profiles"]
    curves = []
    extent = []
    global_extent = []
    for analysis in ("Global", *(key for key in profiles if key != "Global")):
        profile = profiles[analysis]
        x = np.asarray(profile["x"], dtype=float)
        y = np.asarray(profile["delta_chi2"], dtype=float)
        crossings = [
            endpoint
            for interval in profile.get("visible_intervals", [])
            for endpoint in interval
        ]
        visible = crossings if crossings else _profile_extent(x, y, 10.0)
        extent.extend(visible)
        if analysis == "Global":
            global_extent.extend(visible)
            style = dict(color="black", lw=2.6, zorder=4, label="Global fit")
        else:
            style = dict(
                color=ANALYSIS_COLORS[analysis],
                lw=1.65,
                ls=ANALYSIS_STYLES[analysis],
                zorder=3,
                label=analysis_label(analysis, typeset=True),
            )
        curves.append((*_interpolate_profile(x, y), style))

    zoom = np.ptp(extent) > 7 * np.ptp(global_extent)
    left = 0.085 if zoom else 0.105
    fig, ax = plt.subplots(figsize=(9.4 if zoom else 7.1, 4.7))
    fig.subplots_adjust(
        left=left, right=0.574 if zoom else 0.91, bottom=0.245, top=0.795
    )
    fig.text(left, 0.945, coefficient_label(name), color=TEXT, fontsize=19, va="top")
    fig.text(left, 0.853, subtitle, color=MUTED, fontsize=9, va="top")
    ax.set_ylabel(r"$\Delta\chi^2$")
    _format_profile_axes(ax, levels, bins=6 if zoom else 7)
    ax.set_xlim(_padded_limits(extent))
    handles = [ax.plot(x, y, **style)[0] for x, y, style in curves]
    label_axis = ax
    if zoom:
        detail = fig.add_axes((0.654, 0.245, 0.27, 0.55), sharey=ax)
        detail.set_title("Global range", color=MUTED, fontsize=9, loc="left", pad=6)
        _format_profile_axes(detail, levels, bins=4)
        detail.tick_params(axis="y", labelleft=False)
        detail.set_xlim(_padded_limits(global_extent))
        for x, y, style in curves:
            detail.plot(x, y, **style)
        label_axis = detail
        fig.supxlabel(f"Wilson coefficient [{UNIT}]", y=0.128, fontsize=13)
    else:
        ax.set_xlabel(f"Wilson coefficient [{UNIT}]")

    for confidence, level in levels.items():
        label_axis.text(
            1.015,
            level,
            f"{confidence}%",
            transform=label_axis.get_yaxis_transform(),
            color=MUTED,
            fontsize=8,
            va="center",
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncols=len(handles) if len(handles) <= 3 else (len(handles) + 1) // 2,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.8,
        fontsize=9,
    )
    fig.savefig(target, metadata={"Title": f"{name} observed likelihood profile"})
    if name in {"Ced_1111", "Ced_1122"}:
        fig.savefig(target.with_suffix(".png"), dpi=160)
    plt.close(fig)


def _summary_plot(entries, target, subtitle):
    fig_height = 1.8 + 0.275 * len(entries)
    fig, ax = plt.subplots(figsize=(8, fig_height))
    fig.subplots_adjust(
        left=0.155,
        right=0.957,
        bottom=0.71 / fig_height,
        top=1 - 1.12 / fig_height,
    )
    fig.text(
        0.155,
        1 - 0.27 / fig_height,
        "Global confidence intervals",
        color=TEXT,
        fontsize=18,
        va="top",
    )
    fig.text(0.155, 1 - 0.61 / fig_height, subtitle, color=MUTED, fontsize=9, va="top")
    y = np.arange(len(entries))
    ax.set(ylim=(len(entries) - 0.5, -0.5), xlabel=f"Wilson coefficient [{UNIT}]")
    ax.set_yticks(y, [coefficient_label(entry["name"]) for entry in entries])
    ax.tick_params(axis="y", length=0, pad=9, labelsize=10)
    _format_x_axis(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.55)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.axvline(0, color="#7c8994", lw=0.85, zorder=2.1)
    bounds = []
    for row, entry in zip(y, entries, strict=True):
        if row % 2 == 0:
            ax.axhspan(row - 0.5, row + 0.5, color="#f4f7f9", linewidth=0, zorder=0)
        intervals = entry["profiles"]["Global"]["intervals"]
        for confidence, (color, width) in SUMMARY_STYLES.items():
            for lower, upper in intervals[confidence]:
                ax.plot(
                    (lower, upper),
                    (row, row),
                    color=color,
                    lw=width,
                    solid_capstyle="butt",
                    zorder=3,
                )
                bounds.extend((lower, upper))
    ax.set_xlim(_padded_limits(bounds))

    handles = [
        Line2D(
            [], [], color=color, lw=width, solid_capstyle="butt", label=f"{level}% CL"
        )
        for level, (color, width) in reversed(SUMMARY_STYLES.items())
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 1.005),
        ncols=2,
        frameon=False,
        borderaxespad=0,
        fontsize=9,
        columnspacing=1.5,
    )
    fig.savefig(
        target, metadata={"Title": "Dielectron Wilson-coefficient confidence intervals"}
    )
    plt.close(fig)


def write_plots(results, output_dir):
    """Write one PDF per coefficient and a summary of the global confidence sets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    levels = results.get("confidence_thresholds", LEVELS)
    floating = results["profile_ckm"]
    ckm = f"CKM profiled ({', '.join(floating)})" if floating else "CKM fixed"
    subtitle = f"Warsaw down basis  ·  PDF4LHC21 profiled  ·  {ckm}"
    with plt.rc_context({**STYLE, "axes.unicode_minus": True}):
        for entry in results["coefficients"]:
            _profile_plot(entry, output_dir / f"{entry['name']}.pdf", levels, subtitle)
        _summary_plot(results["coefficients"], output_dir / "summary.pdf", subtitle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, nargs="?", default=HERE / "profiles.json",
        help="saved likelihood profiles (default: profiles.json beside this script)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="figure directory (default: beside the input JSON)"
    )
    args = parser.parse_args()
    write_plots(json.loads(args.results.read_text()), args.output_dir or args.results.parent)
