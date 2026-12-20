"""CMS Run 2 hadronic tau + p_T^miss counting search (CMS_taunu_Run2): inputs and combinations."""

from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np
import pytest

TAU_CC = "CMS_taunu_Run2"
TAU_NC = "ATLAS_tautau_Run2"
DEFAULT = (
    "ATLAS_ll_Run2",
    "ATLAS_lnu_Run2",
    TAU_NC,
    "CMS_ll_Run2",
    "CMS_lnu_Run2",
    TAU_CC,
    "CMS_ll_Run3",
)


def test_card_and_inputs():
    info = dy.describe_analysis(TAU_CC)
    assert info["channel_type"] == "cc" and info["likelihood_type"] == "poisson"
    assert info["overlap_group"] == "CMS_Run2_CC_tau" and info["default"]
    with as_file(files("dysmeft.data").joinpath(TAU_CC, "yields.npz")) as path, np.load(path) as a:
        labels = a["labels"].tolist()
        assert labels == info["labels"] and len(labels) == 52
        assert np.all(a["lepton"] == 3) and np.all(a["charge"] == 0)
        assert [int(np.sum(a["year"] == y)) for y in (2016, 2017, 2018)] == [18, 17, 17]
        assert a["observed"].dtype.kind == "i"
        assert [int(a["observed"][a["year"] == y].sum()) for y in (2016, 2017, 2018)] == [1228, 1107, 1547]
        np.testing.assert_allclose(a["background_components"].sum(1), a["non_dy"], rtol=1e-12)
        np.testing.assert_allclose(a["process_fractions"].sum(1), 1.0, rtol=1e-12)
        cov = a["covariance"]
        assert cov.shape == (52, 52) and np.allclose(cov, cov.T)
        total = a["dy"] + a["non_dy"]
        assert np.linalg.eigvalsh(np.log1p(cov / np.outer(total, total))).min() > 0
        # Different years are nearly uncorrelated in the published covariance.
        i = labels.index("tau_2016__mT640to680")
        j = labels.index("tau_2017__mT640to680")
        assert abs(cov[i, j] / np.sqrt(cov[i, i] * cov[j, j])) < 0.1
        assert np.all(a["mt_bounds_GeV"][:, 1] > a["mt_bounds_GeV"][:, 0])


@pytest.mark.parametrize(("pdf_set", "n_pdf"), [("PDF4LHC21_40", 40), ("CT18NNLO_sym", 29)])
def test_central_closure_basis_and_ckm(pdf_set, n_pdf):
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,), pdf_set=pdf_set))
    sm = dy.Coefficients(basis="down")
    result = fit.evaluate(sm)
    np.testing.assert_allclose(result["ratio"], 1.0, rtol=0, atol=1e-14)
    comps = np.asarray(fit.model.components)
    np.testing.assert_allclose(result["mean"], comps.sum(1), rtol=1e-13)
    assert fit.kernel(sm).shape == (52, n_pdf + 1, n_pdf + 1)
    assert fit.model.n_experimental == 52

    v = dy.ckm_matrix(fit.card.ckm)
    c_down = dy.Coefficients(
        basis="down",
        values={
            "Clq3_3311": 0.004,
            "Clq3_3323": {"re": 0.2, "im": -0.1},
            "Clq3_1311": {"re": 0.01, "im": 0.004},
            "Clequ1_3332": {"re": 0.2, "im": 0.1},
            "Clequ3_3332": {"re": -0.1, "im": 0.03},
            "Cledq_3311": 0.02,
        },
    )
    tpl = fit.templates
    k_down = tpl.bin_kernel(dy.contacts(c_down, v), v)
    rot = dy.rotate_basis(c_down.tensors(), "down", "up", v)
    k_up = tpl.bin_kernel(dy.mass_couplings(rot, "up", v), v)
    np.testing.assert_allclose(k_down, k_up, rtol=1e-12, atol=1e-12)

    # A CKM override moves the numerator; the reference keeps the PDG matrix.
    alt = dy.Card(
        basis="down",
        analyses=(TAU_CC,),
        pdf_set=pdf_set,
        ckm=fit.card.ckm._replace(s12=0.22584, s13=0.00387, s23=0.04264, delta_rad=1.181),
    )
    shifted = dy.Likelihood(alt).evaluate(sm)
    np.testing.assert_array_equal(shifted["reference_fb"], result["reference_fb"])
    assert not np.allclose(shifted["ratio"], 1.0, rtol=0, atol=1e-6)


def test_tau_index_and_neutrino_flavours():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,)))
    sm = dy.Coefficients(basis="down")
    k0 = np.asarray(fit.kernel(sm))
    # Electron and muon coefficients do not enter a tau-only dataset.
    for name in ("Clq3_1111", "Clq3_2211", "Clequ3_2211"):
        np.testing.assert_array_equal(np.asarray(fit.kernel(dy.Coefficients(basis="down", values={name: 0.1}))), k0)
    # A contact with another neutrino flavour has no SM interference: even in the coefficient.
    plus = np.asarray(fit.kernel(dy.Coefficients(basis="down", values={"Clq3_1311": 0.05})))
    minus = np.asarray(fit.kernel(dy.Coefficients(basis="down", values={"Clq3_1311": -0.05})))
    np.testing.assert_allclose(plus, minus, rtol=1e-12, atol=1e-18)
    assert np.all(plus[:, 0, 0] > k0[:, 0, 0])
    # The diagonal tau triplet interferes with the SM.
    tp = np.asarray(fit.kernel(dy.Coefficients(basis="down", values={"Clq3_3311": 0.005})))[:, 0, 0]
    tm = np.asarray(fit.kernel(dy.Coefficients(basis="down", values={"Clq3_3311": -0.005})))[:, 0, 0]
    assert np.all(tp != tm)
    # Rows of 2017 and 2018 share the selection and therefore the kernels; 2016 differs.
    labels = fit.labels
    i17, i18 = labels.index("tau_2017__mT800to900"), labels.index("tau_2018__mT800to900")
    np.testing.assert_array_equal(k0[i17], k0[i18])
    i16, j17 = labels.index("tau_2016__mT400to440"), labels.index("tau_2017__mT400to440")
    assert not np.allclose(k0[i16], k0[j17], rtol=1e-6)


def test_poisson_value_matches_independent_numpy():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,)))
    model = fit.model
    c = dy.Coefficients(basis="down", values={"Clq3_3311": 0.003, "Clequ3_3332": {"re": 0.2, "im": 0.1}})
    rng = np.random.default_rng(20261128)
    k = np.asarray(fit.kernel(c))
    pdf = rng.normal(0, 0.4, k.shape[-1] - 1)
    exp = rng.normal(0, 0.4, model.n_experimental)
    u = np.r_[1.0, pdf]
    raw = np.einsum("a,iab,b->i", u, k, u)
    comps = np.asarray(model.components)
    f = np.exp(np.einsum("ips,s->ip", np.asarray(model.response), exp))
    mu = (comps[:, 0] * np.maximum(raw, 0) / np.asarray(model.reference) + comps[:, 1:].sum(1)) * f[:, 0]
    n = np.asarray(model.counts, float)
    dev = 2 * np.sum(mu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0))
    assert fit.chi2(c, pdf=pdf, experimental=exp) == pytest.approx(dev + pdf @ pdf + exp @ exp, rel=1e-12)


@pytest.mark.parametrize("pdf_set", ["PDF4LHC21_40", "CT18NNLO_sym"])
def test_combinations_share_one_pdf_penalty(pdf_set):
    c = dy.Coefficients(basis="down", values={"Clq3_3311": 0.002, "Clq1_3311": 0.01, "Clequ3_3311": 0.005})
    cc = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,), pdf_set=pdf_set))
    nc = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_NC,), pdf_set=pdf_set))
    rng = np.random.default_rng(11)
    lam = rng.normal(0, 0.2, cc.kernel(c).shape[-1] - 1)
    z_cc = rng.normal(0, 0.3, cc.model.n_experimental)
    z_nc = rng.normal(0, 0.3, nc.model.n_experimental)
    both = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_NC, TAU_CC), pdf_set=pdf_set))
    assert type(both.model).__name__ == "JointModel"
    assert len(both.labels) == 65 and both.model.n_experimental == 107
    assert both.chi2(c, pdf=lam, experimental=np.r_[z_nc, z_cc]) == pytest.approx(
        nc.chi2(c, pdf=lam, experimental=z_nc) + cc.chi2(c, pdf=lam, experimental=z_cc) - lam @ lam, abs=1e-8
    )
    joint = dy.Likelihood(dy.Card(basis="down", pdf_set=pdf_set))
    assert joint.card.analyses == DEFAULT
    assert len(joint.labels) == 421 and joint.model.n_experimental == 265
    cms_cc = dy.Likelihood(dy.Card(basis="down", analyses=("CMS_lnu_Run2", TAU_CC), pdf_set=pdf_set))
    assert type(cms_cc.model).__name__ == "CountingModel" and len(cms_cc.labels) == 90


def test_profile_and_recovery():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,)))
    sm = dy.Coefficients(basis="down")
    best = fit.profile(sm)
    assert best["valid"] and best["chi2"] < fit.chi2(sm)
    scan = fit.scan_1d(sm, "Clq3_3311", (-0.02, 0.03), points=41)
    assert not any(scan["touches_bounds"])
    (lo, hi), = scan["intervals"]
    assert lo < 0 < hi and hi - lo < 0.03
