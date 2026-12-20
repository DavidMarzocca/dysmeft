"""Observed W,Y contours from every default analysis and their combinations."""

import argparse
import json
from pathlib import Path

import dysmeft as dy
import numpy as np

HERE = Path(__file__).resolve().parent
# The seven default analyses, each alone, per experiment, and all together.
ALL = dy.Card(basis="down").analyses
ATLAS = tuple(name for name in ALL if name.startswith("ATLAS"))
CMS = tuple(name for name in ALL if name.startswith("CMS"))
SELECTIONS = (*((name,) for name in ALL), ATLAS, CMS, ALL)
# Plotted window. Both axes are displayed in units of 10^-4.
X_RANGE = (-9.896474915922262, 16.237694372317932)
Y_RANGE = (-15.28535956341067, 21.694646422757835)
COORDINATES = ("W_times_1e4", "Y_times_1e4")


def wy_coefficients(w, y, *, basis="down"):
    """Match dimensionless W and Y to diagonal Warsaw coefficients in TeV^-2."""
    ew = dy.load_sm_inputs().electroweak
    mw2 = (ew.mW_GeV / 1000) ** 2
    gp2 = ew.g2 * ew.sw2 / (1 - ew.sw2)
    hypercharge = -gp2 * y / mw2
    ell, e, q, u, d = -1 / 2, -1, 1 / 6, 2 / 3, -1 / 3
    c = dy.Coefficients(basis=basis)
    for p in (1, 2, 3):
        for i in (1, 2, 3):
            c.Clq3[p, p, i, i] = -ew.g2 * w / (4 * mw2)
            c.Clq1[p, p, i, i] = hypercharge * ell * q
            c.Clu[p, p, i, i] = hypercharge * ell * u
            c.Cld[p, p, i, i] = hypercharge * ell * d
            c.Cqe[i, i, p, p] = hypercharge * q * e
            c.Ceu[p, p, i, i] = hypercharge * e * u
            c.Ced[p, p, i, i] = hypercharge * e * d
    return c


def plane_point(x, y):
    """Warsaw coefficients at the plotted coordinates (10^4 W, 10^4 Y)."""
    return wy_coefficients(x * 1e-4, y * 1e-4)


def is_cc_only(members):
    return all(dy.describe_analysis(m)["channel_type"] == "cc" for m in members)


def is_open_expected(members):
    """Charged currents do not depend on Y; the tau-pair measurement alone is weak here."""
    return is_cc_only(members) or members == ("ATLAS_tautau_Run2",)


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
        plane_point, axes, expand=(1.0,) if open_expected else (1.0, 1.6, 2.56)
    )
    if scan["touches_bounds"] and not open_expected:
        raise ArithmeticError("The confidence set reaches the scan boundary")
    sm = fit.profile_point(plane_point(0.0, 0.0)).chi2
    return {
        **scan,
        "coordinates": list(COORDINATES),
        "units": "W and Y in units of 10^-4",
        "display_ranges": [X_RANGE, Y_RANGE],
        "delta_chi2_SM": sm - scan["chi2_min"],
        "electroweak_inputs": dy.load_sm_inputs().electroweak._asdict(),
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
