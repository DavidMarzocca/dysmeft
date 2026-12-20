"""Regression tests for the ATLAS spectrum and the global common-PDF likelihood."""

from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np
import pytest

ATLAS = "ATLAS_ll_Run2"


@pytest.mark.parametrize(
    ("pdf_set", "n_pdf"), [("PDF4LHC21_40", 40), ("CT18NNLO_sym", 29)]
)
def test_atlas_and_global_deviance(pdf_set, n_pdf):
    card = dy.Card(basis="down", pdf_set=pdf_set)
    joint = dy.Likelihood(card)
    packaged = files("dysmeft.config").joinpath("likelihood_card.yaml")
    with as_file(packaged) as path:
        assert dy.load_card(path).analyses == card.analyses
    single = [
        dy.Likelihood(dy.Card(basis="down", analyses=(name,), pdf_set=pdf_set))
        for name in card.analyses
    ]
    atlas = single[card.analyses.index(ATLAS)]
    c = dy.Coefficients(
        basis="down",
        values={"Clu_1111": 0.014, "Ced_2211": -0.021, "Clequ3_2212": 0.015 + 0.008j},
    )
    rng = np.random.default_rng(11916)
    lam = rng.normal(0, 0.13, n_pdf)
    z = rng.normal(0, 0.23, joint.model.n_experimental)
    assert len(joint.labels) == 421  # 369 + 52 CMS_taunu_Run2 bins (28 Nov 2026)
    assert atlas.model.n_experimental == 20
    assert joint.model.n_experimental == sum(fit.model.n_experimental for fit in single)
    parts = np.split(z, np.cumsum([fit.model.n_experimental for fit in single])[:-1])
    score = sum(
        fit.chi2(c, pdf=lam, experimental=nuisance)
        for fit, nuisance in zip(single, parts, strict=True)
    )
    assert joint.chi2(c, pdf=lam, experimental=z) == pytest.approx(
        score - (len(single) - 1) * (lam @ lam), abs=1e-9
    )
    raw = files("dysmeft.data").joinpath(ATLAS, "yields.npz")
    with as_file(raw) as path, np.load(path) as a:
        assert np.array_equal(a["mass_edges_GeV"][[0, -1]], [497.07, 6000])
        assert [a["observed"][a["lepton"] == p].sum() for p in (1, 2)] == [12366, 8646]
        assert (a["observed"] == 0).sum() == 42 and len(atlas.labels) == 130
        assert a["log_response"].shape == (130, 4, 20) and not any(
            "pdf" in n.lower() for n in a["nuisance_labels"]
        )
        n = np.column_stack((a["dy"], a["background_components"]))
        deriv = np.einsum("ip,ipk->ik", n, a["log_response"])
        np.testing.assert_allclose(
            deriv @ deriv.T, a["sm_cov_linear"], rtol=2e-14, atol=1e-16
        )
        np.testing.assert_allclose(
            atlas.evaluate(dy.Coefficients(basis="down"))["mean"],
            a["background"],
            rtol=2e-14,
        )
        source = files("dysmeft.data").joinpath(ATLAS, pdf_set + ".npz")
        with as_file(source) as template_path, np.load(template_path) as t:
            np.testing.assert_array_equal(t["nuisance_labels"], a["nuisance_labels"])
            response = t["log_response"]
            assert np.isfinite(response).all() and response.shape == (130, 4, 20)
            np.testing.assert_array_equal(atlas.model.response, response)
            varied = set(
                a["nuisance_labels"][np.any(response != a["log_response"], axis=(0, 1))]
            )
            assert varied == (
                {"dy_qcd_scales", "dy_alpha_s", "dy_ew"}
                if pdf_set == "CT18NNLO_sym"
                else set()
            )
            np.testing.assert_array_equal(response[:, 1:], a["log_response"][:, 1:])
        at = atlas.evaluate(c, pdf=lam, experimental=parts[card.analyses.index(ATLAS)])
        n[:, 0] *= np.asarray(at["ratio"])
        np.testing.assert_allclose(
            at["mean"],
            (n * np.exp(response @ parts[card.analyses.index(ATLAS)])).sum(axis=1),
            rtol=2e-14,
        )
    if pdf_set == "CT18NNLO_sym":
        with (
            as_file(files("dysmeft.data").joinpath(ATLAS, "CT18NNLO_sym.npz")) as path,
            np.load(path) as a,
        ):
            assert a["ct18_midpoint_sm_relative"].shape == (130, 29)
            assert np.max(abs(a["ct18_midpoint_sm_relative"])) == pytest.approx(
                0.10121967993419312
            )


def test_card_declares_the_overflow_convention():
    card = dy.describe_analysis(ATLAS)
    assert card["last_bin_includes_reconstructed_overflow"]
    assert set(card["file_sha256"]) == {card["data_file"], *card["templates"].values()}
