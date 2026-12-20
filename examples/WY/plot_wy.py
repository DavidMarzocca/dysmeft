"""Draw the observed W,Y overlay from the saved numerical confidence contours."""

import argparse
import json
from pathlib import Path

from dysmeft.plots import plot_contours, series_style
from scan_wy import ALL, HERE, X_RANGE, Y_RANGE, scan_name


def load(directory, members, mode):
    """Read one saved scan and check that it belongs to this selection and PDF treatment."""
    scan = json.loads((directory / scan_name(members, mode)).read_text())
    card = scan["metadata"]["card"]
    if tuple(card["analyses"]) != members or card["profile_pdf"] != (mode == "profiled"):
        raise ValueError(f"Unexpected analyses or PDF treatment in {scan_name(members, mode)}")
    return scan


def plot(directory):
    """Each analysis alone as a light curve and the combination of all of them in black."""
    selections = (*((name,) for name in ALL), ALL)
    plot_contours(
        directory / "wy_95cl",
        [
            (
                load(directory, members, "profiled"),
                *series_style(members, combined_label="Global combination"),
            )
            for members in selections
        ],
        x_range=X_RANGE,
        y_range=Y_RANGE,
        x_step=5,
        y_step=5,
        xlabel=r"$W \times 10^{4}$",
        ylabel=r"$Y \times 10^{4}$",
        title=r"$(W,Y)$ observed 95% CL, PDFs profiled",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    plot(parser.parse_args().output_dir)
