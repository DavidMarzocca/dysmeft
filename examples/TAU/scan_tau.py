"""Observed τ singlet–triplet (Clq1_3311, Clq3_3311) contours from the two τ datasets alone.

The likelihood is built from an explicit subset of the installed analyses:
ATLAS_tautau_Run2 (neutral current), CMS_taunu_Run2 (charged current) and their combination.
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
X_RANGE = (-0.10, 0.10)
Y_RANGE = (-0.09, 0.05)
COORDINATES = ("Clq1_3311", "Clq3_3311")


def tau_coefficients(x, y):
    """Real τ-lepton, first-generation-quark singlet and triplet in TeV^-2 (down basis)."""
    return dy.Coefficients(basis="down", values={"Clq1_3311": x, "Clq3_3311": y})


def is_cc_only(members):
    return all(dy.describe_analysis(m)["channel_type"] == "cc" for m in members)


def is_open_expected(members):
    """A charged-current selection does not depend on the singlet: its region is a band."""
    return is_cc_only(members)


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
        tau_coefficients, axes, expand=(1.0,) if open_expected else (1.0, 1.6, 2.56)
    )
    if scan["touches_bounds"] and not open_expected:
        raise ArithmeticError("The confidence set reaches the scan boundary")
    sm = fit.profile_point(tau_coefficients(0.0, 0.0)).chi2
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
