"""CMS Run 2 lepton + p_T^miss counting search (CMS_lnu_Run2): inputs and combinations."""

from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np
import pytest

CMS_CC = "CMS_lnu_Run2"
ATLAS_CC = "ATLAS_lnu_Run2"
NC_ALL = ("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")
TAU_CC = "CMS_taunu_Run2"
DEFAULT = ("ATLAS_ll_Run2", ATLAS_CC, "ATLAS_tautau_Run2", "CMS_ll_Run2", CMS_CC, TAU_CC, "CMS_ll_Run3")


def test_card_and_inputs():
    info = dy.describe_analysis(CMS_CC)
    assert info["channel_type"] == "cc" and info["likelihood_type"] == "poisson"
    assert info["overlap_group"] == "CMS_Run2_CC_e_mu" and info["default"]
    assert info["nuisance_labels"][-2:] == ["residual_e", "residual_mu"]
    with as_file(files("dysmeft.data").joinpath(CMS_CC, "yields.npz")) as path, np.load(path) as a:
        labels = a["labels"].tolist()
        assert labels == info["labels"] and len(labels) == 38
        assert np.all(a["charge"] == 0)
        assert np.sum(a["lepton"] == 1) == 21 and np.sum(a["lepton"] == 2) == 17
        assert a["observed"].dtype.kind == "i"
        assert a["observed"][a["lepton"] == 1].sum() == 12795
        assert a["observed"][a["lepton"] == 2].sum() == 14287
        total = a["dy"] + a["non_dy"]
        np.testing.assert_allclose(total, a["sm_hepdata"], rtol=2e-4)
        np.testing.assert_allclose(a["background_components"].sum(1), a["non_dy"], rtol=1e-12)
        assert a["log_response"].shape == (38, 5, 12)
        assert np.all(a["mt_bounds_GeV"][:, 1] > a["mt_bounds_GeV"][:, 0])


@pytest.mark.parametrize(("pdf_set", "n_pdf"), [("PDF4LHC21_40", 40), ("CT18NNLO_sym", 29)])
def test_central_closure_basis_and_ckm(pdf_set, n_pdf):
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(CMS_CC,), pdf_set=pdf_set))
    sm = dy.Coefficients(basis="down")
    result = fit.evaluate(sm)
    np.testing.assert_allclose(result["ratio"], 1.0, rtol=0, atol=1e-14)
    comps = np.asarray(fit.model.components)
    np.testing.assert_allclose(result["mean"], comps.sum(1), rtol=1e-14)
    assert fit.kernel(sm).shape == (38, n_pdf + 1, n_pdf + 1)

    v = dy.ckm_matrix(fit.card.ckm)
    c_down = dy.Coefficients(
        basis="down",
        values={
            "Clq3_1111": 0.004,
            "Clq3_2212": {"re": 0.003, "im": -0.002},
            "Clq3_1211": {"re": 0.01, "im": 0.004},
            "Clequ1_2211": {"re": 0.02, "im": 0.01},
            "Clequ3_2211": {"re": -0.01, "im": 0.003},
            "Cledq_1111": 0.02,
        },
    )
    tpl = fit.templates
    k_down = tpl.bin_kernel(dy.contacts(c_down, v), v)
    rot = dy.rotate_basis(c_down.tensors(), "down", "up", v)
    k_up = tpl.bin_kernel(dy.mass_couplings(rot, "up", v), v)
    np.testing.assert_allclose(k_down, k_up, rtol=1e-12, atol=1e-12)

    # A CKM override moves the numerator; the reference keeps the PDG 2026 matrix.
    alt = dy.Card(
        basis="down",
        analyses=(CMS_CC,),
        pdf_set=pdf_set,
        ckm=fit.card.ckm._replace(s12=0.22584, s13=0.00387, s23=0.04264, delta_rad=1.181),
    )
    shifted = dy.Likelihood(alt).evaluate(sm)
    np.testing.assert_array_equal(shifted["reference_fb"], result["reference_fb"])
    assert not np.allclose(shifted["ratio"], 1.0, rtol=0, atol=1e-6)


def test_poisson_value_matches_independent_numpy():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(CMS_CC,)))
    model = fit.model
    c = dy.Coefficients(basis="down", values={"Clq3_1111": 0.003, "Clequ3_2211": {"re": 0.02, "im": 0.01}})
    rng = np.random.default_rng(20261126)
    k = np.asarray(fit.kernel(c))
    pdf = rng.normal(0, 0.4, k.shape[-1] - 1)
    exp = rng.normal(0, 0.4, model.n_experimental)
    u = np.r_[1.0, pdf]
    raw = np.einsum("a,iab,b->i", u, k, u)
    comps = np.asarray(model.components)
    f = np.exp(np.einsum("ips,s->ip", np.asarray(model.response), exp))
    mu = comps[:, 0] * np.maximum(raw, 0) / np.asarray(model.reference) * f[:, 0] + (comps[:, 1:] * f[:, 1:]).sum(1)
    n = np.asarray(model.counts, float)
    dev = 2 * np.sum(mu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0))
    assert fit.chi2(c, pdf=pdf, experimental=exp) == pytest.approx(dev + pdf @ pdf + exp @ exp, rel=1e-12)


@pytest.mark.parametrize("pdf_set", ["PDF4LHC21_40", "CT18NNLO_sym"])
def test_combinations_share_one_pdf_penalty(pdf_set):
    c = dy.Coefficients(basis="down", values={"Clq3_1111": 0.002, "Clu_1111": 0.01, "Clequ3_2211": 0.01})
    cms = dy.Likelihood(dy.Card(basis="down", analyses=(CMS_CC,), pdf_set=pdf_set))
    atlas = dy.Likelihood(dy.Card(basis="down", analyses=(ATLAS_CC,), pdf_set=pdf_set))
    nc = dy.Likelihood(dy.Card(basis="down", analyses=NC_ALL, pdf_set=pdf_set))
    rng = np.random.default_rng(7)
    lam = rng.normal(0, 0.2, cms.kernel(c).shape[-1] - 1)
    z_cms = rng.normal(0, 0.3, cms.model.n_experimental)
    z_atlas = rng.normal(0, 0.3, atlas.model.n_experimental)
    z_nc = rng.normal(0, 0.3, nc.model.n_experimental)
    both_cc = dy.Likelihood(dy.Card(basis="down", analyses=(ATLAS_CC, CMS_CC), pdf_set=pdf_set))
    assert both_cc.chi2(c, pdf=lam, experimental=np.r_[z_atlas, z_cms]) == pytest.approx(
        atlas.chi2(c, pdf=lam, experimental=z_atlas) + cms.chi2(c, pdf=lam, experimental=z_cms) - lam @ lam, abs=1e-8
    )
    joint = dy.Likelihood(dy.Card(basis="down", pdf_set=pdf_set))
    assert joint.card.analyses == DEFAULT
    assert len(joint.labels) == 421 and joint.model.n_experimental == 265
    # Default order: ATLAS ll Run 2 (20), ATLAS lnu Run 2 (84), ATLAS tautau (55), CMS ll Run 2 (24), CMS lnu Run 2 (12),
    # CMS tau nu (52), CMS Run 3 (18).
    tau = dy.Likelihood(dy.Card(basis="down", analyses=("ATLAS_tautau_Run2",), pdf_set=pdf_set))
    z_tau = rng.normal(0, 0.3, tau.model.n_experimental)
    tau_cc = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,), pdf_set=pdf_set))
    z_tau_cc = rng.normal(0, 0.3, tau_cc.model.n_experimental)
    z = np.r_[z_nc[:20], z_atlas, z_tau, z_nc[20:44], z_cms, z_tau_cc, z_nc[44:]]
    assert joint.chi2(c, pdf=lam, experimental=z) == pytest.approx(
        nc.chi2(c, pdf=lam, experimental=z_nc)
        + atlas.chi2(c, pdf=lam, experimental=z_atlas)
        + tau.chi2(c, pdf=lam, experimental=z_tau)
        + cms.chi2(c, pdf=lam, experimental=z_cms)
        + tau_cc.chi2(c, pdf=lam, experimental=z_tau_cc)
        - 4 * (lam @ lam),
        abs=1e-8,
    )
    nc_cms = dy.Likelihood(dy.Card(basis="down", analyses=("CMS_ll_Run2", CMS_CC), pdf_set=pdf_set))
    assert type(nc_cms.model).__name__ == "CountingModel"


def test_readme_profiled_bound():
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(CMS_CC,)))
    scan = fit.scan_1d(dy.Coefficients(basis="down"), "Clq3_1111", (-0.01, 0.01), points=41)
    assert not any(scan["touches_bounds"]) and len(scan["intervals"]) == 1
    lo, hi = scan["intervals"][0]
    assert lo == pytest.approx(-0.00163, abs=2e-5)
    assert hi == pytest.approx(0.00389, abs=2e-5)
