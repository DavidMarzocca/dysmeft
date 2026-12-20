"""Observed scalar–tensor (Clequ1_3332, Clequ3_3332) contours from the two τ datasets alone.

These are the τ τ c b operators of the R(D) and R(D*) anomalies. CMS_taunu_Run2
probes b c̄ → τ⁻ ν̄_τ and its charge conjugate. ATLAS_tautau_Run2 probes the
CKM-suppressed c c̄ and u c̄ channels and their charge conjugates.
"""

import argparse
import json
from pathlib import Path

import dysmeft as dy
import numpy as np

HERE = Path(__file__).resolve().parent
TAU_NC = "ATLAS_tautau_Run2"
TAU_CC = "CMS_taunu_Run2"
SELECTIONS = ((TAU_NC,), (TAU_CC,), (TAU_NC, TAU_CC))
X_RANGE = (-0.9, 0.9)
Y_RANGE = (-0.6, 0.6)
COORDINATES = ("Clequ1_3332", "Clequ3_3332")


def rd_st_coefficients(x, y):
    """Real scalar and tensor with τ τ, third-generation doublet and charm (down basis)."""
    return dy.Coefficients(basis="down", values={"Clequ1_3332": x, "Clequ3_3332": y})


def is_open_expected(members):
    """The tau-pair measurement alone does not constrain these coefficients in this window."""
    return members == (TAU_NC,)


def scan_name(members, mode):
    return f"{'__'.join(members)}_{mode}.json"


def scan_selection(members, mode, points, profile_ckm=()):
    """Observed 95% region of one selection, with PDFs fixed or profiled.

    profile_ckm lists CKM parameters to leave floating within their PDG uncertainties;
    the saved scans keep all four fixed.
    """
    fit = dy.Likelihood(
        dy.Card(
            basis="down",
            analyses=members,
            profile_pdf=mode == "profiled",
            profile_ckm=profile_ckm,
        )
    )
    axes = [np.linspace(*bounds, points) for bounds in (X_RANGE, Y_RANGE)]
    # A closed region must lie inside the scanned rectangle: enlarge it if needed.
    open_expected = is_open_expected(members)
    scan = fit.scan_plane(
        rd_st_coefficients, axes, expand=(1.0,) if open_expected else (1.0, 1.6, 2.56)
    )
    if scan["touches_bounds"] and not open_expected:
        raise ArithmeticError("The confidence set reaches the scan boundary")
    sm = fit.profile_point(rd_st_coefficients(0.0, 0.0)).chi2
    return {
        **scan,
        "coordinates": list(COORDINATES),
        "units": "TeV^-2 per real Warsaw coefficient",
        "display_ranges": [X_RANGE, Y_RANGE],
        "delta_chi2_SM": sm - scan["chi2_min"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--grid-points", type=int, default=41)
    parser.add_argument("--pdf", choices=("fixed", "profiled", "both"), default="profiled")
    parser.add_argument(
        "--selection", nargs="+", help="Scan only this joint fit of analysis IDs"
    )
    parser.add_argument(
        "--profile-ckm",
        nargs="+",
        default=(),
        choices=dy.CKM_PARAMETERS,
        help="CKM parameters left floating with their PDG priors (default: all fixed)",
    )
    args = parser.parse_args()
    if args.grid_points < 9:
        parser.error("Use at least nine grid points per axis")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    modes = ("fixed", "profiled") if args.pdf == "both" else (args.pdf,)
    for members in [tuple(args.selection)] if args.selection else SELECTIONS:
        for mode in modes:
            scan = scan_selection(
                members, mode, args.grid_points, tuple(args.profile_ckm)
            )
            target = args.output_dir / scan_name(members, mode)
            target.write_text(json.dumps(scan, indent=2, allow_nan=False) + "\n")
            print(
                f"{target.name}  minimum {scan['chi2_min']:.6f} at {scan['best']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
