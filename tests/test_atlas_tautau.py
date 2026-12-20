"""ATLAS Run 2 unfolded tau-tau visible mass (ATLAS_tautau_Run2): inputs, uncertainty model and fit."""

from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np
import pytest
from scipy.stats import chi2

NAME = "ATLAS_tautau_Run2"


def arrays():
    with as_file(files("dysmeft.data").joinpath(NAME, "measurements.npz")) as path, np.load(path) as a:
        return {k: a[k] for k in a.files}


def test_card_and_inputs():
    info = dy.describe_analysis(NAME)
    assert info["channel_type"] == "nc" and info["likelihood_type"] == "gaussian"
    assert info["overlap_group"] == "ATLAS_Run2_tautau" and info["default"]
    a = arrays()
    assert a["labels"].tolist() == info["labels"] and len(info["labels"]) == 13
    assert np.all(a["lepton"] == 3)
    labels = a["nuisance_labels"].tolist() + a["absolute_labels"].tolist()
    assert labels == info["nuisance_labels"] and len(labels) == len(set(labels)) == 55
    assert labels[0] == "luminosity" and labels[-1] == "MEPS@NLO scale"
    # Only the Drell-Yan part of the SM prediction is rescaled.
    fraction = a["dy_prediction"] / a["sm_prediction"]
    assert 0.64 < fraction.min() < fraction.max() < 0.92


def test_uncertainty_model_is_the_atlas_construction():
    a = arrays()
    stat = a["stat_covariance"]
    assert np.count_nonzero(stat - np.diag(np.diag(stat))) == 0
    sources, scale = a["absolute_response"][:, :-1], a["absolute_response"][:, -1]
    assert sources.shape == (13, 53) and np.all(sources >= 0)
    # The per-source variances add up to the published systematic variance in every bin.
    published = np.diag(a["total_covariance_reference"] - a["data_stat_covariance"])
    np.testing.assert_allclose((sources**2).sum(axis=1), published, rtol=2e-6)
    np.testing.assert_allclose(scale, a["theory_scale"])
    # Covariance-only chi^2 of the SM prediction: ATLAS quotes p = 0.78 for its own construction,
    # which also has the (small) MEPS@NLO PDF uncertainty that the shared Hessian replaces here.
    cov = stat + a["absolute_response"] @ a["absolute_response"].T
    r = a["observed"] - a["sm_prediction"]
    value = float(r @ np.linalg.solve(cov, r))
    assert value == pytest.approx(8.92, abs=0.01)
    assert chi2.sf(value, 13) == pytest.approx(0.78, abs=0.005)


@pytest.mark.parametrize(("pdf_set", "expected"), [("PDF4LHC21_40", 8.879), ("CT18NNLO_sym", 8.871)])
def test_sm_fit(pdf_set, expected):
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(NAME,), pdf_set=pdf_set))
    assert len(fit.labels) == 13 and fit.model.n_experimental == 55
    sm = dy.Coefficients(basis="down")
    fixed = fit.evaluate(sm)
    np.testing.assert_allclose(fixed["ratio"], 1.0, rtol=0, atol=2e-15)
    best = fit.profile(sm)
    assert best["valid"] and best["chi2"] == pytest.approx(expected, abs=2e-3)
    # Electron and muon coefficients do not enter a tau dataset.
    other = dy.Coefficients(basis="down", values={"Clq3_1111": 0.01, "Clu_2211": -0.02})
    np.testing.assert_array_equal(fit.kernel(other), fit.kernel(sm))


def test_readme_profiled_bound():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(NAME,)))
    scan = fit.scan_1d(dy.Coefficients(basis="down"), "Clq3_3311", (-0.1, 0.1), points=81)
    assert not any(scan["touches_bounds"])
    (lo, hi), = scan["intervals"]
    assert lo == pytest.approx(-0.02467, abs=2e-5) and hi == pytest.approx(0.02949, abs=2e-5)
