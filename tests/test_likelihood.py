"""Regression tests for final rates, the Poisson boundary and public likelihood entry points."""

import json
from dataclasses import replace
from hashlib import sha256
from importlib.resources import as_file, files

import dysmeft as dy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.cli import main
from dysmeft.scans import scan_line, scan_plane
from dysmeft.statistics import CountingModel, poisson_deviance


@pytest.fixture(scope="module")
def fit():
    return dy.Likelihood(
        dy.Card(
            analyses=("CMS_ll_Run2",),
            basis="down",
            profile_pdf=False,
            profile_experimental=False,
        )
    )


def test_templates_were_built_with_the_packaged_sm_inputs():
    config = files("dysmeft.config").joinpath("sm_inputs.yaml").read_bytes()
    # An archive built before the CKM uncertainties were added records the file without
    # them; one built or republished afterwards records the present file.
    accepted = set(dy.sm_inputs_fingerprints())
    assert len(accepted) == 2 and sha256(config).hexdigest() in accepted
    electroweak = dy.load_sm_inputs().electroweak._asdict()
    archives = 0
    for name in dy.Card(basis="down").analyses:
        card = dy.describe_analysis(name)
        root = files("dysmeft.data").joinpath(name)
        for filename in card["templates"].values():
            with (
                as_file(root.joinpath(filename)) as path,
                np.load(path, allow_pickle=False) as data,
            ):
                metadata = json.loads(str(data["metadata"]))
            assert metadata["source_sha256"]["config/sm_inputs.yaml"] in accepted
            for key in ("ew", "electroweak_inputs"):
                if key in metadata:
                    assert metadata[key] == electroweak
            archives += 1
    assert archives == 14


def test_cms_run2_release_resources():
    name = "CMS_ll_Run2"
    card = dy.describe_analysis(name)
    assert dy.describe_analysis() == card
    assert card["analysis_id"] == name and card["publication_id"] == "CMS-EXO-19-019"
    root = files("dysmeft.data").joinpath(name)
    assert root.joinpath("README.md").is_file()
    assert root.joinpath(card["data_file"]).is_file()
    for pdf_set, filename in card["templates"].items():
        with (
            as_file(root.joinpath(filename)) as path,
            np.load(path, allow_pickle=False) as data,
        ):
            metadata = json.loads(str(data["metadata"]))
        assert (metadata["analysis_id"], metadata["set"]) == (name, pdf_set)
        assert metadata["labels"] == card["labels"]
        sources = metadata["source_sha256"]
        assert "config/sm_inputs.yaml" in sources
        for relative, digest in sources.items():
            package, resource = relative.split("/", 1)
            published = files(f"dysmeft.{package}").joinpath(resource).read_bytes()
            accepted = {sha256(published).hexdigest()}
            if relative == "config/sm_inputs.yaml":
                accepted.update(dy.sm_inputs_fingerprints())
            assert digest in accepted


def test_cms_run2_covariance_diagonal_follows_table_37():
    """The published Table 39 matrix carries the Table 37 uncertainty of each bin on its diagonal."""
    name = "CMS_ll_Run2"
    card = dy.describe_analysis(name)
    with (
        as_file(files("dysmeft.data").joinpath(name, card["data_file"])) as path,
        np.load(path, allow_pickle=False) as data,
    ):
        covariance, added, background = (
            data[k] for k in ("covariance", "uncorrelated_variance", "background")
        )
        labels = data["labels"].tolist()
    assert added.shape == (24,) and np.all(added > 0)
    table39 = covariance - np.diag(added)
    np.testing.assert_allclose(table39, table39.T, rtol=0, atol=1e-9)
    assert np.linalg.eigvalsh(table39).min() > 0
    relative = np.sqrt(added) / background
    last = np.array(["m3500to10000" in label for label in labels])
    high = np.array(["m1900to3500" in label for label in labels])
    assert 0.012 < relative[~last & ~high].min() and relative[~last & ~high].max() < 0.026
    assert 0.019 < relative[high].min() and relative[high].max() < 0.052
    assert 0.49 < relative[last].min() and relative[last].max() < 0.58
    np.testing.assert_allclose(
        (np.sqrt(covariance.diagonal()) / background)[last], [0.553, 0.517, 0.592, 0.582], atol=5e-4
    )


def test_clip_after_full_sum_and_fixed_denominator():
    x = jnp.array([-2.0, 0.0, 3.0, jnp.nan, jnp.inf])
    np.testing.assert_allclose(
        dy.final_dy(x), [0, 0, 3, np.nan, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        dy.dy_ratio(x[:3], jnp.array([1, -1, 2])), [0, np.nan, 1.5], equal_nan=True
    )
    np.testing.assert_array_equal(jax.vmap(jax.grad(dy.final_dy))(x[:3]), [0, 0, 1])
    # CKM contraction finishes before clipping, including signed channel kernels.
    k = jnp.array([[-1.0, 4.0], [4.0, -1.0], [0.0, 0.0]])
    ref = jnp.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert dy.cc_sm_ratio(k, jnp.eye(3), ref) == 0
    assert np.isnan(dy.cc_sm_ratio(k, ref, jnp.eye(3)))


def test_poisson_exact_boundary_and_gaussian_penalty():
    f = jax.jit(poisson_deviance)
    np.testing.assert_allclose(
        f(jnp.array([0.0, 2.0, 0.0, 2.0, 5.0]), jnp.array([0.0, 0.0, -1.0, 2.0, 1.0])),
        [0, np.inf, np.inf, 0, 2 * (1 - 5 + 5 * np.log(5))],
    )
    assert jax.grad(lambda m: poisson_deviance(jnp.array(0.0), m))(0.0) == 2
    assert np.isinf(f(jnp.array(-1.0), jnp.array(1.0)))
    for reference in (-0.1, 0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="backward"):
            CountingModel(["backward"], [0], [1], [0], [[0]], [reference])
    m = CountingModel(
        ["empty", "occupied"], [0, 1], [1, 1], [0, 0], np.zeros((2, 2)), [1, 1]
    )
    k = jnp.array([[[-1.0]], [[-1.0]]])
    assert np.isinf(m.values(k, jnp.empty(0), jnp.zeros(2))[2])
    assert np.isinf(m.profile(k, pdf_free=False).chi2)
    # A clipped DY numerator still leaves a non-DY penalty in an empty bin.
    keep = CountingModel(["tail"], [0], [1], [0.2], [[0.01]], [1])
    _, mean, stat = keep.values(jnp.array([[[-1.0]]]), jnp.empty(0), jnp.zeros(1))
    assert mean[0] == pytest.approx(0.2) and float(stat) == pytest.approx(0.4)
    m = CountingModel(["occupied"], [1], [1], [0], [[0]], [1])
    p = m.profile(jnp.array([[[-1.0, 0.0], [0.0, 1.0]]]), exp_free=False)
    # mu=lambda²-1 and the Gaussian constraint give the stationary solution mu=2/3.
    assert abs(p.pdf[0]) == pytest.approx(np.sqrt(5 / 3), abs=1e-6)


def test_measured_negative_dimuon_point(fit):
    c = dy.Coefficients(basis="down", values={"Clq1_2212": 0.015, "Clq3_2212": 0.015})
    pdf = np.zeros(40)
    pdf[13] = -1
    result = fit.evaluate(c, pdf=pdf)
    i = result["labels"].index("dimuon__m3500to10000__cosThetaNeg")
    assert (
        result["labels"] == fit.labels
        and len(result["mean"]) == len(result["ratio"]) == 24
    )
    empty = np.array(fit.model.counts) == 0
    assert empty.sum() == 4 and (np.array(result["reference_fb"])[empty] > 0).all()
    expected = np.array(result["mean"])[empty]
    np.testing.assert_array_equal(
        poisson_deviance(fit.model.counts[empty], jnp.asarray(expected)), 2 * expected
    )
    assert result["valid"] and result["clipped_bins"] == [result["labels"][i]]
    assert result["raw_dy_fb"][i] == pytest.approx(-0.00058682451, rel=1e-7)
    assert result["dy_fb"][i] == result["ratio"][i] == result["mean"][i] == 0
    assert result["chi2"] == pytest.approx(fit.chi2(c, pdf=pdf))
    assert fit.evaluate(c)["dy_fb"][i] == pytest.approx(0.00352952, rel=3e-6)
    np.testing.assert_array_equal(
        result["reference_fb"], fit.evaluate(c)["reference_fb"]
    )
    json.dumps(result, allow_nan=False)


def test_both_public_inputs_and_probabilities(fit):
    sm = dy.Coefficients(basis="down")
    for f, d in (
        (fit, 40),
        (dy.Likelihood(replace(fit.card, pdf_set="CT18NNLO_sym")), 29),
    ):
        data = f.evaluate(sm)
        assert "validation" not in data["metadata"]
        assert len(data["labels"]) == 24 and len(data["pdf_nuisance"]) == d
        np.testing.assert_allclose(data["ratio"], 1, rtol=2e-15)
        assert sum(data["mean"]) == pytest.approx(50946.51568, rel=1e-8)
        assert data["chi2"] == pytest.approx(65.1302111, abs=3e-7)
    prof = dy.Likelihood(dy.Card(analyses=("CMS_ll_Run2",), basis="down")).profile(sm)
    # 20.92045 with the Table 39 covariance alone; the diagonal follows Table 37 since 29 November 2026.
    assert prof["chi2"] == pytest.approx(15.97659080, abs=2e-6)
    assert prof["gradient_norm"] < 1e-4 and prof["starts"] >= 2
    linear = dy.Likelihood(
        replace(fit.card, eft_terms="linear", ckm=fit.card.ckm._replace(s12=0.22584))
    )
    c = dy.Coefficients(basis="down", values={"Clq3_1111": -0.6})
    assert np.any(np.array(linear.evaluate(c)["raw_dy_fb"]) < 0)
    assert np.all(np.array(linear.evaluate(c)["dy_fb"]) >= 0)
    np.testing.assert_allclose(
        linear.evaluate(sm)["reference_fb"], fit.evaluate(sm)["reference_fb"]
    )
    with pytest.raises(ValueError, match="basis"):
        fit.evaluate(dy.Coefficients(basis="up"))
    with pytest.raises(ValueError, match="dimension"):
        fit.evaluate(sm, pdf=[1.0])


def test_profiled_electron_wilson_interval_for_three_searches():
    analyses = ("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")
    fit = dy.Likelihood(dy.Card(basis="down", analyses=analyses))
    sm = dy.Coefficients(basis="down")
    scan = fit.scan_1d(sm, "Clu_1111", (-0.06, 0.06), points=31)

    assert not any(scan["touches_bounds"])
    np.testing.assert_allclose(
        scan["intervals"], [[-0.01135778, 0.02338102]], atol=2e-7, rtol=0
    )
    for endpoint in scan["intervals"][0]:
        c = dy.Coefficients(basis="down", values={"Clu_1111": endpoint})
        delta_chi2 = fit.profile(c)["chi2"] - scan["chi2_min"]
        assert delta_chi2 == pytest.approx(3.84145882, abs=2e-5)


def test_disconnected_scans_and_scan_edges():
    # A double well whose central barrier is above the 95% confidence threshold.
    q = lambda x: 10 * (x * x - 1) ** 2
    s = scan_line(q, (-2.0, 2.0), points=18)
    assert len(s["intervals"]) == 2 and s["touches_bounds"] == [False, False]
    for a, b in s["intervals"]:
        np.testing.assert_allclose([q(a), q(b)], s["threshold"], atol=3e-8)
    f = lambda x, y: q(x) + y * y
    r = scan_plane(f, (np.linspace(-2, 2, 41), np.linspace(-3, 3, 35)))
    assert len(r["contours"]) == 2 and not r["touches_bounds"]
    assert scan_line(q, (0.97, 1.03), points=7)["touches_bounds"] == [True, True]
    with pytest.raises(ValueError, match="no finite"):
        scan_line(lambda x: np.inf, (-1, 1), points=5)


def test_public_scan_and_cli(fit, capsys):
    c = dy.Coefficients(basis="down")
    s = fit.scan_1d(c, "Clu_1111", (-0.06, 0.06), points=13)
    assert len(s["intervals"]) and not any(s["touches_bounds"])
    t = fit.scan_2d(
        c,
        ("Clu_1111", "Ced_2211"),
        (np.linspace(-0.08, 0.08, 7), np.linspace(-0.15, 0.15, 7)),
    )
    assert len(t["contours"]) and t["threshold"] == pytest.approx(5.99146455)
    with pytest.raises(ValueError, match="distinct"):
        fit.scan_2d(c, ("Clu_1112", "Clu_1121.re"), ([], []))
    main(["evaluate", "--basis", "down", "--set", "Clu_1111=.005", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["coefficients_TeV_m2"] == {"Clu_1111": 0.005}
    main(["capabilities", "--json"])
    assert "CMS_ll_Run2" in json.loads(capsys.readouterr().out)["analyses"]
