"""Draw the saved scalar–tensor τ τ c b contours."""

import argparse
import json
from pathlib import Path

from dysmeft.plots import plot_contours, series_style
from scan_rd_st import HERE, SELECTIONS, X_RANGE, Y_RANGE, scan_name


def load(directory, members, mode):
    """Read one saved scan and check that it belongs to this selection and PDF treatment."""
    scan = json.loads((directory / scan_name(members, mode)).read_text())
    card = scan["metadata"]["card"]
    if tuple(card["analyses"]) != members or card["profile_pdf"] != (mode == "profiled"):
        raise ValueError(f"Unexpected analyses or PDF treatment in {scan_name(members, mode)}")
    return scan


def plot(directory, mode="profiled"):
    """Each τ dataset alone as a light curve and their combination in black."""
    plot_contours(
        directory / ("rd_st_95cl" if mode == "profiled" else f"rd_st_95cl_{mode}"),
        [(load(directory, members, mode), *series_style(members)) for members in SELECTIONS],
        x_range=X_RANGE,
        y_range=Y_RANGE,
        xlabel=r"$[C_{\ell equ}^{(1)}]_{3332}$ [TeV$^{-2}$]",
        ylabel=r"$[C_{\ell equ}^{(3)}]_{3332}$ [TeV$^{-2}$]",
        title=f"Scalar–tensor τ τ c b · observed 95% CL, PDFs {mode}",
        x_step=0.2,
        y_step=0.2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--pdf", choices=("fixed", "profiled"), default="profiled")
    args = parser.parse_args()
    plot(args.output_dir, args.pdf)
