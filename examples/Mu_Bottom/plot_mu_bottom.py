"""Draw the saved muon–bottom singlet–triplet contours."""

import argparse
import json
from pathlib import Path

from dysmeft.plots import plot_contours, series_style
from scan_mu_bottom import HERE, SELECTIONS, X_RANGE, Y_RANGE, scan_name


def load(directory, members, mode):
    """Read one saved scan and check that it belongs to this selection and PDF treatment."""
    scan = json.loads((directory / scan_name(members, mode)).read_text())
    card = scan["metadata"]["card"]
    if tuple(card["analyses"]) != members or card["profile_pdf"] != (mode == "profiled"):
        raise ValueError(f"Unexpected analyses or PDF treatment in {scan_name(members, mode)}")
    return scan


def plot(directory, mode="profiled"):
    """Each analysis alone as a light curve and their combination in black."""
    plot_contours(
        directory / ("mu_bottom_95cl" if mode == "profiled" else f"mu_bottom_95cl_{mode}"),
        [(load(directory, members, mode), *series_style(members)) for members in SELECTIONS],
        x_range=X_RANGE,
        y_range=Y_RANGE,
        xlabel=r"$[C_{\ell q}^{(1)}]_{2233}$ [TeV$^{-2}$]",
        ylabel=r"$[C_{\ell q}^{(3)}]_{2233}$ [TeV$^{-2}$]",
        title=f"Muon–bottom singlet–triplet · observed 95% CL, PDFs {mode}",
        x_step=2,
        y_step=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--pdf", choices=("fixed", "profiled"), default="profiled")
    args = parser.parse_args()
    plot(args.output_dir, args.pdf)
