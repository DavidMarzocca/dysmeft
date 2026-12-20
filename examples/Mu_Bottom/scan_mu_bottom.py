"""Observed muon–bottom singlet–triplet (Clq1_2233, Clq3_2233) contours without the τ datasets.

Neutral currents see b b̄ → μμ, which depends on Clq1 + Clq3. Charged currents see b c → μν
through V_cb, which depends on Clq3 alone and is about thirty times weaker.
"""

import argparse
import json
from pathlib import Path

import dysmeft as dy
import numpy as np

HERE = Path(__file__).resolve().parent
# Every default analysis without τ leptons, each alone and all together.
TAU = ("ATLAS_tautau_Run2", "CMS_taunu_Run2")
ANALYSES = tuple(name for name in dy.Card(basis="down").analyses if name not in TAU)
SELECTIONS = (*((name,) for name in ANALYSES), ANALYSES)
X_RANGE = (-4.0, 4.0)
Y_RANGE = (-4.0, 4.0)
COORDINATES = ("Clq1_2233", "Clq3_2233")


def mu_bottom_coefficients(x, y):
    """Real muon, third-generation-quark-doublet singlet and triplet in TeV^-2 (down basis)."""
    return dy.Coefficients(basis="down", values={"Clq1_2233": x, "Clq3_2233": y})


def is_cc_only(members):
    return all(dy.describe_analysis(m)["channel_type"] == "cc" for m in members)


def is_open_expected(members):
    """One channel type leaves a flat direction: only NC and CC together close the region."""
    types = {dy.describe_analysis(m)["channel_type"] for m in members}
    return types != {"nc", "cc"}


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
        mu_bottom_coefficients, axes, expand=(1.0,) if open_expected else (1.0, 1.6, 2.56)
    )
    if scan["touches_bounds"] and not open_expected:
        raise ArithmeticError("The confidence set reaches the scan boundary")
    sm = fit.profile_point(mu_bottom_coefficients(0.0, 0.0)).chi2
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
    parser.add_argument("--grid-points", type=int, default=81)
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
