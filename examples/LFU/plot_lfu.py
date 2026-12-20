"""Draw the observed LFU 95% overlays from their saved numerical boundaries."""

import argparse
import json
from pathlib import Path

from dysmeft.plots import plot_contours, series_style
from scan_lfu import ALL, CC, HERE, NC, X_RANGE, Y_RANGE, scan_name


def load(directory, members, mode):
    """Read one saved scan and check that it belongs to this selection and PDF treatment."""
    scan = json.loads((directory / scan_name(members, mode)).read_text())
    card = scan["metadata"]["card"]
    if tuple(card["analyses"]) != members or card["profile_pdf"] != (mode == "profiled"):
        raise ValueError(f"Unexpected analyses or PDF treatment in {scan_name(members, mode)}")
    return scan

from dysmeft.plots import ANALYSIS_WIDTH, COMBINED_WIDTH

LABELS = {
    "xlabel": r"$[C_{\ell q}^{(1)}]_{\ell\ell11}$ [TeV$^{-2}$]",
    "ylabel": r"$[C_{\ell q}^{(3)}]_{\ell\ell11}$ [TeV$^{-2}$]",
    "x_range": X_RANGE,
    "y_range": Y_RANGE,
    "x_step": 0.01,
    "y_step": 0.01,
}


def plot(directory, modes=("fixed", "profiled")):
    """Two figures per PDF treatment: every analysis with the combination, and NC against CC."""
    for mode in modes:
        plot_contours(
            directory / f"lfu_95cl_{mode}",
            [
                (
                    load(directory, members, mode),
                    *series_style(members, combined_label="Global combination"),
                )
                for members in (*((name,) for name in ALL), ALL)
            ],
            title=f"Lepton-flavour universal · observed 95% CL, PDFs {mode}",
            **LABELS,
        )
        plot_contours(
            directory / f"lfu_95cl_nc_cc_{mode}",
            [
                (load(directory, NC, mode), "NC only", "#4a8c72", ANALYSIS_WIDTH),
                (load(directory, CC, mode), "CC only", "#9b7cb8", ANALYSIS_WIDTH),
                (load(directory, ALL, mode), "Global combination", "black", COMBINED_WIDTH),
            ],
            title=f"LFU NC vs CC · observed 95% CL, PDFs {mode}",
            **LABELS,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--pdf", choices=("fixed", "profiled", "both"), default="both")
    args = parser.parse_args()
    plot(args.output_dir, ("fixed", "profiled") if args.pdf == "both" else (args.pdf,))
