"""Regression checks for the CMS Run 3 component likelihood and common PDF prior."""

from collections import ChainMap
from importlib.resources import as_file, files

import dysmeft as dy
import jax
import jax.numpy as jnp
import numpy as np
import pytest

RUN2, RUN3 = "CMS_ll_Run2", "CMS_ll_Run3"


@pytest.mark.parametrize(
    ("pdf_set", "dim"), [("PDF4LHC21_40", 40), ("CT18NNLO_sym", 29)]
)
def test_component_model_and_shared_pdf_penalty(pdf_set, dim):
    def load(*names):
        return dy.Likelihood(dy.Card(basis="down", analyses=names, pdf_set=pdf_set))

    two, three, joint = load(RUN2), load(RUN3), load(RUN2, RUN3)
    assert (
        three.analysis["analysis_id"] == three.templates.metadata["analysis_id"] == RUN3
    )
    assert three.analysis["report"] == "CMS-PAS-EXO-25-021"
    assert files("dysmeft.data").joinpath(RUN3, "README.md").is_file()
    c = dy.Coefficients(basis="down", values={"Clu_1111": 0.014, "Ced_2211": -0.021})
    g = np.random.default_rng(20261124)
    pdf = g.normal(0, 0.18, dim)
    z2, z3 = g.normal(0, 0.13, 24), g.normal(0, 0.28, 18)
    k = three.kernel(c)
    raw, mean, score = three.model.values(k, jnp.asarray(pdf), jnp.asarray(z3))
    document = files("dysmeft.data").joinpath(RUN3, "yields.npz")
    with as_file(document) as path, np.load(path) as a:
        assert a["observed"].sum() == 49914 and sum(a["observed"] == 0) == 15
        assert len(a["labels"]) == 116 and a["log_response"].shape == (116, 3, 18)
        np.testing.assert_allclose(
            three.evaluate(dy.Coefficients(basis="down"))["mean"], a["background"]
        )
        assert not any("pdf" in x.lower() for x in a["nuisance_labels"])
        r = np.maximum(raw, 0) / three.model.reference
        components = np.column_stack((a["dy"] * r, a["background_components"]))
        np.testing.assert_allclose(
            mean,
            (components * np.exp(three.templates.responses(a) @ z3)).sum(axis=1),
            rtol=2e-14,
        )
        response = three.templates.responses(a)
        with pytest.raises(ValueError, match="nuisance labels disagree"):
            three.templates.responses(
                ChainMap({"nuisance_labels": a["nuisance_labels"][::-1]}, a)
            )
        with pytest.raises(ValueError, match="process and nuisance axes"):
            three.templates.responses(
                ChainMap(
                    {"background_components": a["background_components"][:, :1]}, a
                )
            )
        if pdf_set == "CT18NNLO_sym":
            assert not np.allclose(response[:, 0, 6], a["log_response"][:, 0, 6])
        else:
            np.testing.assert_array_equal(response, a["log_response"])
        edges = a["mass_edges_GeV"]
        mass = np.tile((edges[:-1] + edges[1:]) / 2, 2)
        assert np.all(response[mass < 1500, :, 14:] == 0)
        assert np.all(response[:, 1:, 10:14] == 0)
        np.testing.assert_allclose(
            response[:, 0, 10] + response[:, 0, 11] / np.sqrt(3),
            np.log1p(0.10) * np.clip(np.log(mass / 300) / np.log(5000 / 300), 0, 1),
        )
        for i, pct, mask, col in [
            (0, 0.1, np.ones(116, bool), 1),
            (1, 0.5, a["lepton"] == 1, 2),
            (2, 0.5, a["lepton"] == 2, 2),
        ]:
            delta = np.zeros(18)
            delta[i] = 1
            h = three.model.values(k, jnp.asarray(pdf), jnp.asarray(delta))[1]
            np.testing.assert_allclose(
                h - components.sum(axis=1), pct * components[:, col] * mask, atol=1e-10
            )
    e = jnp.asarray(z3)
    objective = lambda p: three.model.values(k, p, e)[2]
    v = g.normal(size=dim)
    exact = float(jax.grad(objective)(jnp.asarray(pdf)) @ v)
    step = 1e-5
    finite = (float(objective(pdf + step * v)) - float(objective(pdf - step * v))) / (
        2 * step
    )
    assert exact == pytest.approx(finite, rel=3e-6, abs=2e-7)
    assert joint.model.n_experimental == 42
    assert joint.chi2(c, pdf=pdf, experimental=np.r_[z2, z3]) == pytest.approx(
        two.chi2(c, pdf=pdf, experimental=z2) + float(score) - pdf @ pdf, abs=5e-10
    )


def test_default_selection_and_duplicate_guard():
    assert dy.Card(basis="up").analyses == (
        "ATLAS_ll_Run2",
        "ATLAS_lnu_Run2",
        "ATLAS_tautau_Run2",
        RUN2,
        "CMS_lnu_Run2",
        "CMS_taunu_Run2",
        RUN3,
    )
    with pytest.raises(ValueError, match="distinct"):
        dy.Card(basis="down", analyses=(RUN3, RUN3))
    with pytest.raises(ValueError, match="dimension"):
        dy.Likelihood(dy.Card(basis="down", analyses=(RUN3,))).evaluate(
            dy.Coefficients(basis="down"), experimental=np.zeros(116)
        )
