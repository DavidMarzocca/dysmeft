"""CKM parameters left floating in the likelihood with their PDG priors."""

from pathlib import Path

import dysmeft as dy
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from dysmeft.statistics import CKMProfileModel
from scipy.optimize import minimize_scalar

CC = ("CMS_lnu_Run2",)
POINT = dy.Coefficients(basis="down", values={"Clq3_1111": 0.002})


@pytest.fixture(scope="module")
def fixed():
    return dy.Likelihood(dy.Card(basis="down", analyses=CC))


@pytest.fixture(scope="module")
def floating():
    return dy.Likelihood(dy.Card(basis="down", analyses=CC, profile_ckm=dy.CKM_PARAMETERS))


def test_packaged_uncertainties_and_card_defaults():
    inputs = dy.load_sm_inputs()
    # PDG 2026, Eq. (12.28): central values and one standard deviation below and above.
    assert inputs.ckm == dy.CKMInputs(0.22517, 0.003763, 0.04189, 1.154)
    packaged = dy.load_ckm_uncertainty()
    assert packaged == dy.CKMUncertainty(
        (0.00068, 0.00068), (0.000083, 0.000088), (0.00069, 0.00081), (0.025, 0.025)
    )
    assert dy.CKM_PARAMETERS == ("s12", "s13", "s23", "delta_rad")
    card = dy.Card(basis="down")
    assert card.profile_ckm == () and card.ckm_uncertainty == packaged
    assert len(inputs) == 3  # the central inputs and their loader are unchanged
    # The order of CKMInputs is kept whatever order is given; a single name is accepted.
    assert dy.Card(basis="down", profile_ckm=("s23", "s12")).profile_ckm == ("s12", "s23")
    assert dy.Card(basis="down", profile_ckm="delta_rad").profile_ckm == ("delta_rad",)
    for bad in (("s12", "s12"), ("Vus",)):
        with pytest.raises(ValueError, match="profile_ckm"):
            dy.Card(basis="down", profile_ckm=bad)
    with pytest.raises(ValueError, match="uncertainties"):
        dy.Card(basis="down", ckm_uncertainty=packaged._replace(s12=(0.0, 0.1)))


def test_card_file(tmp_path):
    path = tmp_path / "card.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "basis": "down",
                "analyses": list(CC),
                "profile_ckm": ["s23", "s12"],
                "ckm_uncertainty": {"s12": 0.001, "s23": {"minus": 0.002, "plus": 0.003}},
            }
        )
    )
    card = dy.load_card(path)
    default = dy.load_ckm_uncertainty()
    assert card.profile_ckm == ("s12", "s23")
    assert card.ckm_uncertainty == default._replace(s12=(0.001, 0.001), s23=(0.002, 0.003))
    recorded = dy.Likelihood(card).metadata(POINT)["card"]
    assert recorded["profile_ckm"] == ["s12", "s23"]
    assert recorded["ckm_uncertainty"]["s23"] == {"minus": 0.002, "plus": 0.003}
    packaged = Path(__file__).resolve().parents[1] / "config/likelihood_card.yaml"
    assert dy.load_card(packaged).profile_ckm == ()


def test_fixed_ckm_is_the_default_and_unchanged(fixed):
    assert fixed.ckm_model is None
    best = fixed.profile_point(POINT)
    assert best.chi2 == fixed.fit_kernel(fixed.kernel(POINT)).chi2 and len(best.ckm) == 0
    result = fixed.profile(POINT)
    assert result["profiled"] == ["PDF", "experimental"] and "ckm" not in result
    assert fixed.metadata(POINT)["card"]["profile_ckm"] == []
    # Explicit CKM values change the prediction; no prior applies to fixed parameters.
    shifted = fixed.card.ckm._replace(s12=0.23)
    assert fixed.chi2(POINT, ckm=shifted) != fixed.chi2(POINT)
    assert fixed.ckm_penalty(shifted) == 0.0
    np.testing.assert_array_equal(fixed.kernel(POINT, fixed.card.ckm), fixed.kernel(POINT))


def test_prior_is_gaussian_with_the_width_of_each_side(fixed, floating):
    central = floating.card.ckm
    assert floating.ckm_penalty(central) == 0.0
    for shift, expected in ((+0.00081, 1.0), (-0.00069, 1.0), (+0.00162, 4.0), (-0.00138, 4.0)):
        moved = central._replace(s23=central.s23 + shift)
        assert floating.ckm_penalty(moved) == pytest.approx(expected, rel=1e-12)
        # The χ² at explicit values is the prediction term plus this prior.
        assert floating.chi2(POINT, ckm=moved) == pytest.approx(
            fixed.chi2(POINT, ckm=moved) + expected, abs=1e-9
        )
    everywhere = central._replace(s12=central.s12 + 0.00068, delta_rad=central.delta_rad - 0.05)
    assert floating.ckm_penalty(everywhere) == pytest.approx(1.0 + 4.0, rel=1e-12)
    result = floating.evaluate(POINT, ckm=everywhere)
    assert result["ckm_penalty"] == pytest.approx(5.0) and result["ckm"]["s12"] == everywhere.s12


def test_floating_fit_matches_an_independent_nested_fit(fixed):
    """One floating parameter: compare with a scalar minimisation over independent fits."""
    for width, bounds in ((0.00068, (-1.0, 1.0)), (0.2, (0.0, 1.0))):
        card = dy.Card(
            basis="down",
            analyses=CC,
            profile_ckm=("s12",),
            ckm_uncertainty=fixed.card.ckm_uncertainty._replace(s12=(width, width)),
        )
        fit = dy.Likelihood(card)
        best = fit.profile_point(POINT)

        def total(z, width=width):
            ckm = fixed.card.ckm._replace(s12=fixed.card.ckm.s12 + width * z)
            return fixed.model.profile(fixed.kernel(POINT, ckm)).chi2 + z * z

        brute = minimize_scalar(total, bounds=bounds, method="bounded", options={"xatol": 1e-9})
        assert best.chi2 == pytest.approx(brute.fun, abs=1e-7)
        assert best.ckm[0] == pytest.approx(brute.x, abs=2e-4)
        assert best.chi2 <= fixed.profile_point(POINT).chi2 + 1e-9
        result = fit.profile(POINT)
        assert result["profiled"] == ["PDF", "experimental", "CKM"]
        assert result["chi2"] == pytest.approx(best.chi2, abs=1e-9)
        assert result["ckm"]["s12"] == pytest.approx(0.22517 + width * best.ckm[0])
        assert result["ckm_pulls"]["s12"] == pytest.approx(best.ckm[0])
        assert result["ckm"]["s23"] == 0.04189
    # With a prior 300 times wider than the PDG one the data move the parameter visibly.
    assert abs(best.ckm[0]) > 0.1 and fixed.profile_point(POINT).chi2 - best.chi2 > 0.05


def test_pdg_priors_leave_the_fit_almost_unchanged(fixed, floating):
    best = floating.profile_point(POINT)
    reference = fixed.profile_point(POINT)
    assert 0 <= reference.chi2 - best.chi2 < 1e-4
    assert best.ckm.shape == (4,) and np.max(abs(best.ckm)) < 0.05
    assert best.gradient_norm < 1e-4
    with pytest.raises(ValueError, match="profile_point"):
        floating.fit_kernel(floating.kernel(POINT))
    # Only the nuisance groups of the card are fitted: here the CKM parameters alone.
    alone = dy.Likelihood(
        dy.Card(
            basis="down",
            analyses=CC,
            profile_pdf=False,
            profile_experimental=False,
            profile_ckm=("s12", "s23"),
        )
    )
    only = alone.profile(POINT)
    assert only["profiled"] == ["CKM"] and not any(only["pdf_nuisance"])
    assert only["chi2"] <= fixed.chi2(POINT) + 1e-12


@pytest.mark.parametrize(
    "names, explicit_gradient",
    [((name,), False) for name in dy.CKM_PARAMETERS]
    + [(("s13", "delta_rad"), False), (dy.CKM_PARAMETERS, False), (dy.CKM_PARAMETERS, True)],
)
def test_joint_ckm_and_pdf_minimum_on_clipping_boundaries(names, explicit_gradient):
    # Two empty bins have signed rates b + A z + p. A third has a positive
    # rate 2 + h z. All priors on the CKM shifts z and PDF shifts p are unit Gaussians.
    columns = [dy.CKM_PARAMETERS.index(name) for name in names]
    a = np.array([[1.0, -0.5, 0.3, 0.8], [-0.4, 0.7, 1.0, 0.2]])[:, columns]
    h = np.array([0.10, -0.04, 0.05, -0.08])[columns]
    b = np.array([0.4, 0.65])
    response = np.vstack([a, h])
    offsets = np.r_[b, 2.0]
    base = np.zeros((3, 3, 3))
    base[:, 0, 0] = offsets
    base[0, 0, 1] = base[0, 1, 0] = 0.5
    base[1, 0, 2] = base[1, 2, 0] = 0.5
    matrices = jnp.asarray(base)

    def kernel(z):
        return matrices.at[:, 0, 0].add(response @ z)

    class ExplicitGradient:
        def __call__(self, z):
            return kernel(np.asarray(z))

        def gradient(self, z, pdf, experimental):
            raw = offsets + response @ np.asarray(z) + np.r_[pdf, 0.0]
            return 2 * response.T @ (raw > 0)

    # The exact convex minimum has both rates pinned to zero. The weights must
    # be interior to [0, 1] for this solution, giving slopes between 0 and 2.
    weights = np.linalg.solve(np.eye(2) + a @ a.T, b - a @ h)
    assert np.all((0 < weights) & (weights < 1))
    z = -a.T @ weights - h
    p = -weights
    model = dy.CountingModel(
        ["a", "b", "c"], [0] * 3, [1] * 3, [0] * 3, np.zeros((3, 3)), [1] * 3
    )
    fit = CKMProfileModel(model, np.ones((len(z), 2)), pdf_free=True, exp_free=False)
    best = fit.profile(ExplicitGradient() if explicit_gradient else kernel)
    np.testing.assert_allclose(best.ckm, z, rtol=0, atol=1e-5)
    np.testing.assert_allclose(best.pdf, p, rtol=0, atol=1e-5)
    assert best.chi2 == pytest.approx(2 * (2 + h @ z) + p @ p + z @ z, abs=1e-8)
    assert best.gradient_norm < 1e-4


def test_scans_with_floating_ckm(fixed, floating):
    sm = dy.Coefficients(basis="down")
    reference = fixed.scan_1d(sm, "Clq3_1111", (-0.01, 0.01), points=21)
    scan = floating.scan_1d(sm, "Clq3_1111", (-0.01, 0.01), points=21)
    np.testing.assert_allclose(scan["intervals"], reference["intervals"], atol=1e-6)
    assert scan["chi2_min"] <= reference["chi2_min"] + 1e-9
    assert scan["metadata"]["card"]["profile_ckm"] == list(dy.CKM_PARAMETERS)
    for end in np.ravel(scan["intervals"]):
        q = floating.profile_point(dy.Coefficients(basis="down", values={"Clq3_1111": float(end)}))
        assert q.chi2 - scan["chi2_min"] == pytest.approx(scan["threshold"], abs=2e-3)

    def universal(x):
        return dy.Coefficients(basis="down", values={"Clq3_1111": x, "Clq3_2211": x})

    line = floating.scan_line(universal, (-0.006, 0.006), points=13)
    assert sum(b - a for a, b in line["intervals"]) > 0

    def plane(x, y):
        return dy.Coefficients(basis="down", values={"Clq3_1111": x, "Clq3_2211": y})

    axes = (np.linspace(-0.004, 0.006, 7), np.linspace(-0.02, 0.02, 7))
    region = floating.scan_plane(plane, axes, refine=False, verify=2)
    same = fixed.scan_plane(plane, axes, refine=False, verify=2)
    assert region["chi2_min"] == pytest.approx(same["chi2_min"], abs=1e-4)
    assert len(region["contours"]) == len(same["contours"]) > 0
    for a, b in zip(region["contours"], same["contours"], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)
