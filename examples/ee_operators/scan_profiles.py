"""One-coefficient electron-sector scans of the public DYSMEFT likelihood."""

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dysmeft as dy
import jax.numpy as jnp
import numpy as np
from dysmeft.scans import scan_line
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
BASIS = "down"
PDF_SET = "PDF4LHC21_40"
ANALYSES = (
    "ATLAS_ll_Run2",
    "CMS_ll_Run2",
    "CMS_ll_Run3",
    "ATLAS_lnu_Run2",
    "CMS_lnu_Run2",
)
CONFIDENCE = {"68": 0.68, "95": 0.95}
PLOT_LEVEL = 10.0
FAMILIES = (
    "Clq1",
    "Clq3",
    "Clu",
    "Cld",
    "Cqe",
    "Ceu",
    "Ced",
    "Cledq",
    "Clequ1",
    "Clequ3",
)
UP_SINGLET = {"Clu", "Ceu", "Clequ1", "Clequ3"}
COEFFICIENTS = tuple(
    f"{family}_{j}{j}11" if family == "Cqe" else f"{family}_11{j}{j}"
    for family in FAMILIES
    for j in ((1, 2) if family in UP_SINGLET else (1, 2, 3))
)


def make_fit(analyses, profile_ckm=()):
    return dy.Likelihood(
        dy.Card(
            basis=BASIS,
            analyses=analyses,
            pdf_set=PDF_SET,
            eft_terms="quadratic",
            profile_pdf=True,
            profile_experimental=True,
            profile_ckm=profile_ckm,
        )
    )


def line_kernel(central, positive, negative):
    """Interpolate the exact fixed-CKM, quadratic signed kernel through C=0, ±1."""
    interference = (positive - negative) / 2
    square = ((positive - central) + (negative - central)) / 2

    def kernel(x):
        return jnp.asarray(central + x * interference + x**2 * square)

    return kernel


def survey(profile, sm):
    """Find a scan scale and look beyond the first crossing on both sides."""
    history = [[sm], [sm]]
    first_crossing = None
    for radius in 0.0125 * 2.0 ** np.arange(21):
        for side, sign in enumerate((-1, 1)):
            history[side].append(profile(float(sign * radius)).chi2)
        minimum = min(map(min, history))
        if first_crossing is None and any(
            branch[-1] > minimum + PLOT_LEVEL for branch in history
        ):
            first_crossing = float(radius)
        if all(
            len(branch) >= 4
            and branch[-2] > minimum + PLOT_LEVEL
            and branch[-1] > minimum + PLOT_LEVEL + 6
            and branch[-1] >= branch[-2] >= branch[-3]
            for branch in history
        ):
            return float(radius), first_crossing
    raise ArithmeticError("Could not enclose the Δχ² = 10 profile")


def profile_line(fit, name, kernel, sm, points):
    outer_confidence = float(chi2.cdf(PLOT_LEVEL, 1))
    if fit.card.profile_ckm:
        # A floating CKM changes the kernels at every nuisance trial. Use the
        # coefficient-level scanner and its independent nuisance starts.
        @cache
        def at(value):
            point = dy.Coefficients(basis=BASIS, values={name: value})
            try:
                return fit.profile_point(point)
            except RuntimeError as error:
                selection = ", ".join(fit.card.analyses)
                raise RuntimeError(f"{selection}, {name} = {value:g} TeV^-2: {error}") from error

        radius, scale = survey(at, sm)
        bounds = (-radius, radius)
        # Match the central spacing of the fixed-CKM asinh grid on a linear grid.
        half_steps = (points - 1) / 2 * (radius / scale) / np.arcsinh(radius / scale)
        points = 2 * int(np.ceil(half_steps)) + 1
        x = float
        to_grid = np.asarray
        zero = dy.Coefficients(basis=BASIS)

        def interval_scan(confidence):
            return fit.scan_1d(zero, name, bounds, points=points, confidence=confidence)

        outer = interval_scan(outer_confidence)
    else:
        profile = fit.model.scan_profiles(kernel, pdf_free=True, exp_free=True)
        radius, scale = survey(profile, sm)

        def to_grid(values):
            return np.arcsinh(values / scale)

        def x(point):
            return float(scale * np.sinh(point))

        # Resolve the central region and search the tails for secondary minima.
        limit = float(to_grid(radius))
        bounds = (-limit, limit)
        outer, at = fit.model.scan_profile_line(
            lambda point: kernel(x(point)),
            bounds,
            points=points,
            confidence=outer_confidence,
            pdf_free=True,
            exp_free=True,
        )

        def interval_scan(confidence):
            return scan_line(
                lambda point: at(point).chi2, bounds, points=points, confidence=confidence
            )
    if any(outer["touches_bounds"]):
        raise ArithmeticError("The Δχ² = 10 confidence set reaches the scan boundary")

    samples = set(outer["x"]) | {0.0, outer["best"]}
    samples.update(edge for component in outer["intervals"] for edge in component)
    # A particularly narrow component may have few points on the search grid.
    # Evaluate extra points in coefficient units so the displayed shape resolves it.
    for lower, upper in outer["intervals"]:
        if sum(lower <= point <= upper for point in samples) < 16:
            midpoints = np.linspace(x(lower), x(upper), 21)[1:-1]
            samples.update(float(point) for point in to_grid(midpoints))
    intervals = {}
    for label, confidence in CONFIDENCE.items():
        result = interval_scan(confidence)
        if (
            any(result["touches_bounds"])
            or abs(result["chi2_min"] - outer["chi2_min"]) > 3e-4
        ):
            raise ArithmeticError("Inconsistent confidence interval scan")
        intervals[label] = [[x(a), x(b)] for a, b in result["intervals"]]
        for pair in result["intervals"]:
            for edge in pair:
                if abs(at(edge).chi2 - outer["chi2_min"] - result["threshold"]) > 3e-4:
                    raise ArithmeticError(
                        "Confidence endpoint does not reproduce its threshold"
                    )
                samples.add(edge)

    grid = sorted(samples)
    deltas = [at(point).chi2 - outer["chi2_min"] for point in grid]
    if (
        min(deltas) < -3e-4
        or abs(at(outer["best"]).chi2 - outer["chi2_min"]) > 3e-4
        or abs(at(0.0).chi2 - sm) > 3e-4
    ):
        raise ArithmeticError(
            "The profile minimum or Standard Model reference did not reproduce"
        )
    return {
        "x": [x(point) for point in grid],
        "delta_chi2": [
            max(0.0, value) if np.isfinite(value) else None for value in deltas
        ],
        "best_fit": x(outer["best"]),
        "chi2_min": outer["chi2_min"],
        "delta_chi2_sm": max(0.0, at(0.0).chi2 - outer["chi2_min"]),
        "intervals": intervals,
        "visible_intervals": [[x(a), x(b)] for a, b in outer["intervals"]],
        "profile_checks": outer["profile_checks"],
    }


def scan_coefficients(combined, names, points):
    zero = dy.Coefficients(basis=BASIS)
    central = np.asarray(combined.kernel(zero))
    sm = {"Global": combined.profile_point(zero).chi2}
    datasets = {}
    start = 0
    for analysis, block in zip(ANALYSES, combined.template_blocks, strict=True):
        stop = start + len(block.reference)
        datasets[analysis] = slice(start, stop)
        start = stop
    individual = {}

    for name in names:
        print(f"Starting {name}", flush=True)
        positive, negative = (
            np.asarray(
                combined.kernel(dy.Coefficients(basis=BASIS, values={name: sign}))
            )
            for sign in (1, -1)
        )
        active = [
            analysis
            for analysis, bins in datasets.items()
            if not (
                np.array_equal(central[bins], positive[bins])
                and np.array_equal(central[bins], negative[bins])
            )
        ]
        if not active:
            raise ArithmeticError(f"No template depends on {name}")
        profiles = {
            "Global": profile_line(
                combined,
                name,
                line_kernel(central, positive, negative),
                sm["Global"],
                points,
            )
        }
        for analysis in active:
            bins = datasets[analysis]
            if analysis not in individual:
                individual[analysis] = make_fit((analysis,), combined.card.profile_ckm)
                sm[analysis] = individual[analysis].profile_point(zero).chi2
            profiles[analysis] = profile_line(
                individual[analysis],
                name,
                line_kernel(central[bins], positive[bins], negative[bins]),
                sm[analysis],
                points,
            )
            print(
                f"  {analysis}: Δχ²(SM) = {profiles[analysis]['delta_chi2_sm']:.4f}",
                flush=True,
            )
        print(
            f"Finished {name}: global 95% {profiles['Global']['intervals']['95']}",
            flush=True,
        )
        yield {"name": name, "profiles": profiles}


def make_results(combined, coefficients, points):
    return {
        "basis": BASIS,
        "coefficient_units": "TeV^-2",
        "coordinate": "real, other coefficients zero",
        "pdf_set": PDF_SET,
        "profile_pdf": True,
        "profile_experimental": True,
        "profile_ckm": list(combined.card.profile_ckm),
        "eft_terms": "quadratic",
        "global_analyses": list(ANALYSES),
        "confidence_thresholds": {
            k: float(chi2.ppf(v, 1)) for k, v in CONFIDENCE.items()
        },
        "grid_points": points,
        "metadata": combined.metadata(dy.Coefficients(basis=BASIS)),
        "coefficients": coefficients,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="destination JSON file")
    parser.add_argument("--points", type=int, default=51)
    parser.add_argument(
        "--coefficient", nargs="+", choices=COEFFICIENTS, default=COEFFICIENTS
    )
    parser.add_argument(
        "--profile-ckm",
        nargs="+",
        choices=dy.CKM_PARAMETERS,
        default=(),
        help="CKM parameters to profile with their PDG priors (default: all fixed)",
    )
    args = parser.parse_args()
    if args.points < 31 or args.points % 2 == 0:
        parser.error("The scan needs an odd number of points, at least 31")
    nominal = (
        tuple(args.coefficient) == COEFFICIENTS and not args.profile_ckm and args.points == 51
    )
    target = args.output or (HERE if nominal else HERE / "custom") / "profiles.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    combined = make_fit(ANALYSES, tuple(args.profile_ckm))
    coefficients = list(scan_coefficients(combined, args.coefficient, args.points))
    # Publish only a completed scan, including when a rerun is interrupted.
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / "profiles.json"
        result = make_results(combined, coefficients, args.points)
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
