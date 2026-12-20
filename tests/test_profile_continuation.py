"""Coverage for clipped profile optima, continuation and finite-support intervals."""

import dysmeft as dy
import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.scans import scan_line
from dysmeft.statistics import CountingModel, Profile
from scipy.special import lambertw


def test_one_event_minimum_between_grid_and_infinite_boundary():
    def deviance(x):
        return float(2 * (200 * x - 1 - np.log(200 * x))) if x > 0 else np.inf

    scan = scan_line(deviance, (-1, 3), points=51)
    assert scan["chi2_min"] == pytest.approx(0, abs=1e-12)
    assert scan["best"] == pytest.approx(1 / 200, abs=1e-9)
    # Invert t - 1 - log(t) = threshold / 2 on its two real branches.
    arg = -np.exp(-1 - scan["threshold"] / 2)
    ends = [-lambertw(arg, branch).real / 200 for branch in (0, -1)]
    np.testing.assert_allclose(scan["intervals"], [ends], atol=2e-9)
    assert scan["touches_bounds"] == [False, False]


def test_discontinuous_support_and_disconnected_finite_regions():
    def restricted(x):
        return 0.25 * x**2 if x < -0.03 or x > 0.04 else np.inf

    scan = scan_line(restricted, (-1, 1), points=21)
    np.testing.assert_allclose(scan["intervals"], [[-1, -0.03], [0.04, 1]], atol=1e-8)
    assert scan["touches_bounds"] == [True, True]


def test_real_atlas_empty_bin_has_a_nonsmooth_profile_minimum():
    fit = dy.Likelihood(
        dy.Card(basis="down", analyses=("ATLAS_ll_Run2",), eft_terms="linear")
    )
    sm = fit.kernel(dy.Coefficients(basis="down"))
    unit = fit.kernel(dy.Coefficients(basis="down", values={"Clu_1111": 1}))
    i = fit.labels.index("ee__m2132.1to2215.4")
    assert fit.model.counts[i] == 0
    slope = unit[i] - sm[i]
    # Tune the interference near a face and retain the largest-slope PDF mode.
    x = -0.99999 * sm[i, 0, 0] / slope[0, 0]
    mat = np.asarray(sm[i] + x * slope)
    band = [0, 1 + int(np.argmax(abs(mat[0, 1:])))]
    reduced = mat[np.ix_(band, band)]
    reference = float(sm[i, 0, 0])
    signal = float(fit.model.dy[i])
    other = float(fit.model.other[i])
    model = CountingModel([fit.labels[i]], [0], [signal], [other], [[0]], [reference])
    # Exhaust the analytic piecewise-quadratic candidates on the whole real line.
    a, b, c = reduced[1, 1], 2 * reduced[0, 1], reduced[0, 0]
    roots = np.roots([a, b, c])
    assert np.isreal(roots).all()
    candidates = [
        *roots.real,
        0.0,
        -(signal / reference) * b / (1 + 2 * signal * a / reference),
    ]

    def exact(lam):
        return (
            2 * (other + signal * max(0.0, a * lam**2 + b * lam + c) / reference)
            + lam**2
        )

    solution = min(candidates, key=exact)
    assert min(abs(roots - solution)) < 1e-12
    for start in (-0.1, 0.0, 0.1):
        best = model.profile(
            jnp.asarray(reduced[None]),
            exp_free=False,
            start=np.array([start]),
            multistart=False,
        )
        assert best.pdf[0] == pytest.approx(solution, abs=2e-8)
        assert best.chi2 == pytest.approx(exact(solution), abs=1e-10)
        assert best.gradient_norm < 2e-4
        assert min(exact(solution - 1e-6), exact(solution + 1e-6)) > best.chi2


def test_two_sided_branches_and_off_grid_query_order(monkeypatch):
    model = CountingModel(["bin"], [0], [1], [0], [[0]], [1])

    def fake_kernel(x):
        return jnp.array([[[x]]])

    def local(kernel, *, start, **options):
        x = float(kernel[0, 0, 0])
        right = x >= 1 or (start is not None and start[0] > 0)
        # Right-hand basin is found at the upper grid edge only.
        chi = (x - 0.1) ** 2 if right else (x + 1) ** 2 + 0.1
        return Profile(chi, np.array([1.0 if right else -1.0]), np.zeros(1), 0, 1)

    monkeypatch.setattr(model, "profile", local)
    grid = np.linspace(-2, 2, 5)
    expected = lambda x: min((x - 0.1) ** 2, (x + 1) ** 2 + 0.1)
    probes = [-0.3, -1.0, 0.0, 0.5, -2.0]
    for ordered in (probes, probes[::-1]):
        at = model.scan_profiles(
            fake_kernel, pdf_free=True, exp_free=False, axes=(grid,)
        )
        for x in ordered:
            assert at(x).chi2 == pytest.approx(expected(x))


def test_plane_warm_start_uses_axis_spans(monkeypatch):
    model = CountingModel(["bin"], [0], [1], [0], [[0]], [1])
    starts = []

    def local(k, *, start, **options):
        x, _ = k
        starts.append(None if start is None else start[0])
        return Profile(0.0, np.array([x]), np.zeros(1), 0.0, 1)

    monkeypatch.setattr(model, "profile", local)
    at = model.scan_profiles(
        lambda x, y: (x, y), pdf_free=True, exp_free=False, axes=([0, 1], [0, 100])
    )
    at(0.0, 4.0)
    at(0.9, 0.0)
    at(0.95, 3.8)
    assert starts == [None, 0.0, 0.9]


def test_cms3_coupled_kink_profiles_for_equivalent_warsaw_kernels():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=("CMS_ll_Run3",)))

    def direct(x, y):
        point = dy.Coefficients(
            basis="down",
            values={
                f"{op}_{p}{p}11": value
                for op, value in (("Clq1", x), ("Clq3", y))
                for p in (1, 2, 3)
            },
        )
        return fit.kernel(point)

    sm, xp, xm, yp, ym, both = [
        direct(*p) for p in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1))
    ]
    x, y = 0.015675, -0.02565
    poly = (
        sm
        + x * ((xp - xm) / 2)
        + y * ((yp - ym) / 2)
        + x**2 * ((xp + xm) / 2 - sm)
        + y**2 * ((yp + ym) / 2 - sm)
        + x * y * (both - xp - yp + sm)
    )
    for kernel in (direct(x, y), poly):
        best = fit.fit_kernel(kernel)
        assert best.chi2 == pytest.approx(237.6120887329, abs=1e-6)
        raw, _, score = fit.model.values(kernel, best.pdf, best.experimental)
        assert float(score) == pytest.approx(best.chi2, abs=1e-10)
        assert best.gradient_norm < 2e-4
        empty = np.asarray(fit.model.counts) == 0
        assert min(abs(np.asarray(raw / fit.model.reference)[empty])) < 1e-8


def test_independent_endpoint_audit_propagates_a_lower_basin(monkeypatch):
    model = CountingModel(["sample"], [0], [1], [0], [[0]], [1])

    def branch(x, right):
        chi = 4 + (3 * (x - 0.3) ** 2 - 0.15 if right else 4 * x * x)
        return Profile(chi, np.array([1.0 if right else -1.0]), np.zeros(1), 0.0, 1)

    # The pilot scan missed the second basin. A fresh start at the positive
    # confidence endpoint can find it; the repaired minimum is inside it.
    monkeypatch.setattr(
        model, "scan_profiles", lambda *args, **kwargs: lambda x: branch(x, False)
    )

    def local(x, *, start, **kwargs):
        if start is None:
            return min((branch(x, False), branch(x, True)), key=lambda p: p.chi2)
        return branch(x, start[0] > 0)

    monkeypatch.setattr(model, "profile", local)
    scan, at = model.scan_profile_line(
        lambda x: x, (-2.0, 2.0), points=15, exp_free=False
    )
    assert scan["profile_checks"]["additional_branch_passes"] == 1
    assert scan["best"] == pytest.approx(0.3, abs=1e-6)
    assert scan["chi2_min"] == pytest.approx(3.85)
    assert scan["profile_checks"]["max_endpoint_delta_chi2_error"] < 1e-6
    assert at(scan["best"]).pdf[0] == 1


def test_support_insertion_keeps_upper_grid_extremum():
    scan = scan_line(
        lambda x: (x - 2.4) ** 2 if x > 0 else np.inf, (-1.0, 3.0), points=9
    )
    assert scan["best"] == pytest.approx(2.4, abs=1e-8)
    assert scan["chi2_min"] < 1e-15


def test_global_linear_and_square_profile_can_leave_an_empty_bin_face():
    fit = dy.Likelihood(
        dy.Card(basis="down", analyses=("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3"))
    )
    zero = fit.kernel(dy.Coefficients(basis="down"))
    plus, minus = [
        fit.kernel(
            dy.Coefficients(basis="down", values={"Ced_1111": sign, "Ced_2211": sign})
        )
        for sign in (1.0, -1.0)
    ]
    x = -0.11142857142857142
    kernel = zero + x * ((plus - minus) / 2) + x**2 * ((plus + minus) / 2 - zero)
    best = fit.fit_kernel(kernel)
    _, _, independent = fit.model.values(kernel, best.pdf, best.experimental)
    assert float(independent) == pytest.approx(best.chi2, abs=2e-10)
    # Warm starts can reach the clipping face near 568.72. The original
    # unmodified deviance also has this lower, smooth solution.
    assert best.chi2 <= 565.524903
