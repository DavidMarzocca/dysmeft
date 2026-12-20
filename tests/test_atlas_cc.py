"""Regression tests for ATLAS_lnu_Run2 (unfolded CC) and mixed NC+CC combinations."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib.resources import as_file, files

import dysmeft as dy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.cli import main

ATLAS_CC = "ATLAS_lnu_Run2"
NC_ALL = ("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")


@pytest.mark.parametrize(
    ("pdf_set", "n_pdf", "expected_prof"),
    [("PDF4LHC21_40", 40, 24.696435), ("CT18NNLO_sym", 29, 23.543338)],
)
def test_atlas_cc_standalone_and_shared_pdf_joint(pdf_set, n_pdf, expected_prof):
    card = dy.Card(basis="down", analyses=(ATLAS_CC,), pdf_set=pdf_set)
    cc_fit = dy.Likelihood(card)
    sm = dy.Coefficients(basis="down")

    info = dy.describe_analysis(ATLAS_CC)
    assert info["channel_type"] == "cc" and info["likelihood_type"] == "gaussian"
    assert info["overlap_group"] == "ATLAS_Run2_CC_e_mu"
    assert len(cc_fit.labels) == 48 and cc_fit.model.n_experimental == 84

    resource = files("dysmeft.data").joinpath(ATLAS_CC, info["data_file"])
    with as_file(resource) as path, np.load(path, allow_pickle=False) as data:
        assert data["observed"].shape == (48,)
        assert data["response_up"].shape == (48, 84)
        np.testing.assert_allclose(data["observed"][:12].sum(), 2032.7662, atol=1e-4)
        np.testing.assert_allclose(data["sm_prediction"][:12].sum(), 1988.7751, atol=1e-4)

        fixed = cc_fit.evaluate(sm)
        assert fixed["valid"]
        np.testing.assert_array_equal(fixed["labels"], data["labels"])
        np.testing.assert_allclose(fixed["ratio"], 1.0, rtol=1e-14)
        np.testing.assert_allclose(fixed["mean"], data["sm_prediction"], rtol=1e-14)
        np.testing.assert_allclose(fixed["chi2"], 152.3334405178, rtol=0, atol=1e-7)

    prof = cc_fit.profile(sm)
    assert prof["valid"] and prof["gradient_norm"] < 1e-4
    assert prof["chi2"] == pytest.approx(expected_prof, abs=1e-4)

    # Verify JAX autodiff gradient on Gaussian + CC templates
    c = dy.Coefficients(
        basis="down",
        values={"Clq3_1111": 0.004, "Clq3_2211": -0.003, "Cledq_1111": 0.015 - 0.01j},
    )
    rng = np.random.default_rng(250221)
    lam = rng.normal(0, 0.15, n_pdf)
    theta = rng.normal(0, 0.2, 84)
    k = cc_fit.kernel(c)
    obj = lambda p, e: cc_fit.model.values(k, p, e)[2]
    gp, ge = jax.grad(obj, argnums=(0, 1))(jnp.asarray(lam), jnp.asarray(theta))
    vp, ve = rng.normal(size=n_pdf), rng.normal(size=84)
    eps = 1e-5
    fd_p = (
        float(obj(jnp.asarray(lam + eps * vp), jnp.asarray(theta)))
        - float(obj(jnp.asarray(lam - eps * vp), jnp.asarray(theta)))
    ) / (2 * eps)
    fd_e = (
        float(obj(jnp.asarray(lam), jnp.asarray(theta + eps * ve)))
        - float(obj(jnp.asarray(lam), jnp.asarray(theta - eps * ve)))
    ) / (2 * eps)
    assert float(gp @ vp) == pytest.approx(fd_p, rel=1e-5, abs=1e-6)
    assert float(ge @ ve) == pytest.approx(fd_e, rel=1e-5, abs=1e-6)

    # Mixed NC + CC joint likelihood shares exactly one PDF penalty
    four = ("ATLAS_ll_Run2", ATLAS_CC, "CMS_ll_Run2", "CMS_ll_Run3")
    joint = dy.Likelihood(dy.Card(basis="down", analyses=four, pdf_set=pdf_set))
    assert len(joint.labels) == 318 and joint.model.n_experimental == 146
    nc_only = dy.Likelihood(dy.Card(basis="down", analyses=NC_ALL, pdf_set=pdf_set))
    z_all = rng.normal(0, 0.15, joint.model.n_experimental)
    # Experimental order follows analyses order: ATLAS_ll (20), ATLAS_lnu (84), CMS_ll_Run2 (24), CMS_ll_Run3 (18)
    z_nc = np.concatenate([z_all[:20], z_all[104:]])
    z_cc = z_all[20:104]
    assert joint.chi2(c, pdf=lam, experimental=z_all) == pytest.approx(
        nc_only.chi2(c, pdf=lam, experimental=z_nc)
        + cc_fit.chi2(c, pdf=lam, experimental=z_cc)
        - float(lam @ lam),
        abs=1e-8,
    )

    if pdf_set == "CT18NNLO_sym":
        with (
            as_file(files("dysmeft.data").joinpath(ATLAS_CC, "CT18NNLO_sym.npz")) as tp,
            np.load(tp, allow_pickle=False) as t,
        ):
            assert t["ct18_midpoint_sm_relative"].shape == (48, 29)
            assert np.max(np.abs(t["ct18_midpoint_sm_relative"])) == pytest.approx(
                0.01819515985382525
            )


def test_cc_physics_invariants_ckm_basis_lfv_and_flat_directions():
    cc_down = dy.Likelihood(dy.Card(basis="down", analyses=(ATLAS_CC,)))
    cc_up = dy.Likelihood(dy.Card(basis="up", analyses=(ATLAS_CC,)))
    sm_down = dy.Coefficients(basis="down")
    v_ref = dy.ckm_matrix(dy.load_sm_inputs().ckm)

    # 1. Flat directions: pure NC operators and singlet Clq1 have zero effect on CC
    nc_only_c = dy.Coefficients(
        basis="down",
        values={"Clu_1111": 0.05, "Ced_2211": -0.08, "Clq1_1111": 0.04, "Clq1_2211": -0.04},
    )
    np.testing.assert_allclose(cc_down.kernel(nc_only_c), cc_down.kernel(sm_down), atol=1e-15)

    # 2. LFV neutrino coefficients contribute quadratically (zero in linear truncation):
    #    Hermitian Clq3_2111 populates both e nu_mu and mu nu_e; Clq3_3111 populates only e nu_tau.
    lfv_emu = dy.Coefficients(basis="down", values={"Clq3_2111": 0.03 + 0.02j})
    assert np.all(np.asarray(cc_down.evaluate(lfv_emu)["ratio"]) > 1.0)
    lfv_etau = dy.Coefficients(basis="down", values={"Clq3_3111": 0.03 + 0.02j})
    r_etau = np.asarray(cc_down.evaluate(lfv_etau)["ratio"])
    assert np.all(r_etau[:24] > 1.0)
    np.testing.assert_allclose(r_etau[24:], 1.0, atol=1e-15)
    # Linear truncation has zero LFV interference
    cc_lin = dy.Likelihood(dy.Card(basis="down", analyses=(ATLAS_CC,), eft_terms="linear"))
    np.testing.assert_allclose(cc_lin.evaluate(lfv_emu)["ratio"], 1.0, atol=1e-15)
    np.testing.assert_allclose(cc_lin.evaluate(lfv_etau)["ratio"], 1.0, atol=1e-15)

    # 3. Exact down/up basis equivalence on dense complex CC coefficients
    c_d = dy.Coefficients(
        basis="down",
        values={
            "Clq3_1111": 0.008,
            "Clq3_1112": 0.015 - 0.02j,
            "Cledq_2211": 0.03 + 0.01j,
            "Clequ1_1111": 0.025,
            "Clequ3_1111": -0.012 + 0.005j,
        },
    )
    up_t = dy.rotate_basis(c_d.tensors(), "down", "up", v_ref)
    vals_up = {}
    for op_i, op in enumerate(dy.OPERATORS):
        for idx, real, _ in dy.independent_entries(op):
            z = complex(up_t[op_i, idx[0] - 1, idx[1] - 1, idx[2] - 1, idx[3] - 1])
            if abs(z) > 1e-15:
                key = op.name + "_" + "".join(map(str, idx))
                vals_up[key] = z.real if real else {"re": z.real, "im": z.imag}
    c_u = dy.Coefficients(basis="up", values=vals_up)
    np.testing.assert_allclose(cc_down.kernel(c_d), cc_up.kernel(c_u), rtol=1e-13, atol=1e-15)

    # 4. Measured-range (~1 sigma PDG) CKM variation modifies numerator while
    # keeping the reference CKM fixed in the SM denominator
    alt_ckm = cc_down.card.ckm._replace(
        s12=0.22584, s13=0.00387, s23=0.04264, delta_rad=1.181
    )
    cc_alt = dy.Likelihood(replace(cc_down.card, ckm=alt_ckm))
    ev_ref = cc_down.evaluate(sm_down)
    ev_alt = cc_alt.evaluate(sm_down)
    np.testing.assert_allclose(ev_alt["reference_fb"], ev_ref["reference_fb"], rtol=1e-15)
    ratios = np.asarray(ev_alt["ratio"])
    assert not np.allclose(ratios, 1.0, atol=1e-5)
    assert 1e-4 < float(np.max(np.abs(ratios - 1.0))) < 5e-3


def test_atlas_cc_cli_and_standalone_scan(capsys, tmp_path):
    main(["list-analyses", "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert any(item["analysis_id"] == ATLAS_CC and item["default"] for item in listed)

    main(["describe", ATLAS_CC, "--json"])
    desc = json.loads(capsys.readouterr().out)
    assert desc["report"] == "STDM-2018-41" and desc["HEPData"]["version"] == 3

    card_path = tmp_path / "cc_card.yaml"
    card_path.write_text(
        "basis: down\nanalyses:\n  - ATLAS_lnu_Run2\nprofile_pdf: true\nprofile_experimental: true\n"
    )
    main(["profile", "--card", str(card_path), "--json"])
    prof = json.loads(capsys.readouterr().out)
    assert prof["valid"] and prof["chi2"] == pytest.approx(24.696435, abs=1e-4)

    main(["scan", "--card", str(card_path), "--axis", "Clq3_1111", "-0.01", "0.01", "15", "--json"])
    scan = json.loads(capsys.readouterr().out)
    assert len(scan["intervals"]) == 1 and not any(scan["touches_bounds"])
    lo, hi = scan["intervals"][0]
    assert -0.008 < lo < 0.0 < hi < 0.005


def test_asymmetric_nuisance_multistart_escapes_secondary_basin():
    cc_fit = dy.Likelihood(dy.Card(basis="down", analyses=(ATLAS_CC,)))
    k = cc_fit.kernel(
        dy.Coefficients(
            basis="down", values={"Clq3_1111": -0.0044, "Clq3_2211": 0.0029}
        )
    )
    ref = cc_fit.model.profile(k, pdf_free=True, exp_free=True, multistart=True)
    idx = cc_fit.model.nuisance_labels.index("DYTurbo_Scale")
    alt_start = np.r_[ref.pdf, ref.experimental]
    alt_start[len(ref.pdf) + idx] = -ref.experimental[idx]
    local_only = cc_fit.model.profile(
        k, pdf_free=True, exp_free=True, start=alt_start, multistart=False
    )
    recovered = cc_fit.model.profile(
        k, pdf_free=True, exp_free=True, start=alt_start, multistart=True
    )
    assert local_only.chi2 > ref.chi2 + 1e-2
    assert recovered.chi2 == pytest.approx(ref.chi2, abs=1e-7)
