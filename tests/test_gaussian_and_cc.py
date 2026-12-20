"""Unit tests for CKM-free CC templates, GaussianModel and mixed NC+CC JointModel."""

from __future__ import annotations

import json
from pathlib import Path

import dysmeft as dy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.statistics import (
    CountingModel,
    GaussianModel,
    JointModel,
    asymmetric_response,
    combine_models,
)
from dysmeft.templates import CCTemplates


def test_asymmetric_response_smoothness_and_values():
    r_up = jnp.array([[0.10, -0.05, 0.0]])
    r_down = jnp.array([[-0.10, 0.08, -0.04]])
    sym = 0.5 * (r_up - r_down)
    asym = 0.5 * (r_up + r_down)

    np.testing.assert_allclose(asymmetric_response(jnp.zeros(3), sym, asym), [0.0], atol=1e-15)
    np.testing.assert_allclose(asymmetric_response(jnp.array([1.0, 0.0, 0.0]), sym, asym), [0.10])
    np.testing.assert_allclose(asymmetric_response(jnp.array([-1.0, 0.0, 0.0]), sym, asym), [-0.10])
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, 1.0, 0.0]), sym, asym), [-0.05])
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, -1.0, 0.0]), sym, asym), [0.08])
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, 0.0, 1.0]), sym, asym), [0.0])
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, 0.0, -1.0]), sym, asym), [-0.04])
    # Linear continuation outside [-1, 1]
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, 0.0, 2.5]), sym, asym), [0.0])
    np.testing.assert_allclose(asymmetric_response(jnp.array([0.0, 0.0, -2.5]), sym, asym), [-0.10])

    # C^2 continuity across theta = +/-1 checked against finite differences
    f = lambda t: asymmetric_response(t, sym, asym)[0]
    g = jax.grad(f)
    for t0 in (-1.0, -0.35, 0.0, 0.6, 1.0, 1.5):
        pt = jnp.array([t0, t0, t0])
        grad_ad = np.asarray(g(pt))
        eps = 1e-6
        grad_fd = np.array(
            [
                (float(f(pt.at[k].add(eps))) - float(f(pt.at[k].add(-eps)))) / (2 * eps)
                for k in range(3)
            ]
        )
        np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-6, atol=1e-8)


def test_small_gaussian_exact_analytic_solution():
    # Additive symmetric linear Gaussian problem has a closed-form GLS solution:
    # min_theta (x - sm - A theta)^T Sigma^-1 (x - sm - A theta) + theta^T theta
    rng = np.random.default_rng(7)
    n, m = 4, 2
    sm = np.array([10.0, 5.0, 2.0, 1.0])
    obs = np.array([10.6, 4.7, 2.15, 0.92])
    raw_c = rng.normal(size=(n, n))
    cov = raw_c @ raw_c.T + np.diag([0.2, 0.1, 0.05, 0.02])
    rel = np.array([[0.05, -0.02], [0.04, 0.01], [0.03, 0.04], [0.02, 0.06]])
    ref = np.array([8.0, 4.0, 1.5, 0.8])
    model = GaussianModel(
        [f"b{i}" for i in range(n)],
        obs,
        sm,
        cov,
        ref,
        rel,
        nuisance_labels=["s0", "s1"],
        mode="additive",
    )
    # Closed-form solution for fixed PDF (dim 0)
    a_mat = sm[:, None] * rel
    inv_cov = np.linalg.inv(cov)
    lhs = a_mat.T @ inv_cov @ a_mat + np.eye(m)
    rhs = a_mat.T @ inv_cov @ (obs - sm)
    theta_star = np.linalg.solve(lhs, rhs)
    mu_star = sm + a_mat @ theta_star
    chi2_star = float(
        (obs - mu_star) @ inv_cov @ (obs - mu_star) + theta_star @ theta_star
    )

    kernel = jnp.asarray(ref[:, None, None])
    prof = model.profile(kernel, pdf_free=False, exp_free=True)
    np.testing.assert_allclose(prof.experimental, theta_star, rtol=1e-7, atol=1e-9)
    assert prof.chi2 == pytest.approx(chi2_star, abs=1e-10)
    assert prof.gradient_norm < 1e-6

    # Check JAX gradient of multiplicative mode against finite differences
    mult = GaussianModel(
        [f"b{i}" for i in range(n)],
        obs,
        sm,
        cov,
        ref,
        rel,
        response_down=-0.8 * rel,
        nuisance_labels=["s0", "s1"],
        mode="multiplicative",
    )
    k_pdf = jnp.zeros((n, 3, 3), dtype=jnp.float64).at[:, 0, 0].set(ref)
    k_pdf = k_pdf.at[:, 0, 1].set(0.05 * ref).at[:, 1, 0].set(0.05 * ref)
    k_pdf = k_pdf.at[:, 1, 1].set(0.01 * ref).at[:, 2, 2].set(0.02 * ref)
    pdf_pt = jnp.array([0.3, -0.4])
    exp_pt = jnp.array([0.5, -0.7])
    val_fn = lambda p, e: mult.values(k_pdf, p, e)[2]
    gp, ge = jax.grad(val_fn, argnums=(0, 1))(pdf_pt, exp_pt)
    eps = 1e-6
    for idx in range(2):
        fd_p = (
            float(val_fn(pdf_pt.at[idx].add(eps), exp_pt))
            - float(val_fn(pdf_pt.at[idx].add(-eps), exp_pt))
        ) / (2 * eps)
        fd_e = (
            float(val_fn(pdf_pt, exp_pt.at[idx].add(eps)))
            - float(val_fn(pdf_pt, exp_pt.at[idx].add(-eps)))
        ) / (2 * eps)
        assert float(gp[idx]) == pytest.approx(fd_p, rel=1e-6, abs=1e-8)
        assert float(ge[idx]) == pytest.approx(fd_e, rel=1e-6, abs=1e-8)


def test_synthetic_cc_templates_ckm_and_mixed_joint_model(tmp_path: Path):
    # Build a synthetic 2-bin CC archive (e+, e-) with 2 PDF eigenvectors (dim=3, P=6)
    dim = 3
    a, b = np.triu_indices(dim)
    n_pack = len(a)
    pairs = np.array([(i, j) for i in range(3) for j in range(2)], dtype=int)
    s = np.zeros((2, 6, n_pack))
    l = np.zeros((2, 12, n_pack))
    q = np.zeros((2, 24, n_pack))
    # Give (d,u) pair index 0 and (s,u) pair index 2 positive SM/lin/quad entries
    s[0, 0, 0], s[1, 0, 0] = 100.0, 60.0
    s[0, 2, 0], s[1, 2, 0] = 20.0, 12.0
    s[:, 0, 1] = [4.0, -2.5]  # (0,1) PDF term
    s[:, 0, 3] = [0.2, 0.15]  # (1,1) PDF term
    l[:, 0, 0] = [500.0, 300.0]  # Re(V_ud eps_V)
    l[:, 1, 0] = [-15.0, +9.0]  # Im(V_ud eps_V), opposite sign for W+ vs W-
    q[:, 0, 0] = [4000.0, 2400.0]  # V^2
    q[:, 1, 0] = [1500.0, 900.0]  # S^2
    q[:, 2, 0] = [8000.0, 4800.0]  # T^2
    q[:, 3, 0] = [-1200.0, +720.0]  # ST interference

    path = tmp_path / "cc_test.npz"
    meta = {
        "analysis_id": "SYNTH_CC",
        "set": "SYNTH_PDF",
        "labels": ["e_plus", "e_minus"],
        "hessian_dimension": dim,
        "approximations": [],
    }
    np.savez_compressed(
        path,
        S=s,
        L=l,
        Q=q,
        quark_pairs=pairs,
        pdf_a=a,
        pdf_b=b,
        charges=np.array([+1, -1]),
        metadata=json.dumps(meta),
    )

    ref_ckm = dy.load_sm_inputs().ckm
    v_ref = dy.ckm_matrix(ref_ckm)
    tpl = CCTemplates(path, ["e_plus", "e_minus"], [1, 1], [+1, -1], v_ref)

    # 1. Central SM ratio is 1 with reference CKM, and shifts properly when CKM changes
    sm_c = dy.Coefficients(basis="down")
    k_sm = tpl.bin_kernel(dy.contacts(sm_c, v_ref), v_ref)
    np.testing.assert_allclose(k_sm[:, 0, 0], tpl.reference, rtol=1e-15)

    alt_v = dy.ckm_matrix(
        ref_ckm._replace(s12=0.22584, s13=0.00387, s23=0.04264, delta_rad=1.181)
    )
    k_alt = tpl.bin_kernel(dy.contacts(sm_c, alt_v), alt_v)
    assert not np.allclose(k_alt[:, 0, 0], tpl.reference, atol=0, rtol=1e-5)

    # 2. Up/down basis invariance for dense complex point including LFV neutrino & S-T
    c_down = dy.Coefficients(
        basis="down",
        values={
            "Clq3_1111": 0.01,
            "Clq3_2111": {"re": 0.02, "im": -0.015},  # LFV neutrino!
            "Clequ1_1111": {"re": 0.03, "im": 0.01},
            "Clequ3_1111": {"re": -0.02, "im": 0.005},
        },
    )
    rot = dy.rotate_basis(c_down.tensors(), "down", "up", v_ref)
    k_down = tpl.bin_kernel(dy.contacts(c_down, v_ref), v_ref)
    k_up = tpl.bin_kernel(dy.mass_couplings(rot, "up", v_ref), v_ref)
    np.testing.assert_allclose(k_down, k_up, rtol=1e-13, atol=1e-13)

    # 3. Verify LFV neutrino term enters quadratically and vanishes in linear-only
    c_lfv = dy.Coefficients(basis="down", values={"Clq3_2111": {"re": 0.04, "im": 0.03}})
    k_lfv_lin = tpl.bin_kernel(dy.contacts(c_lfv, v_ref), v_ref, quadratic=False)
    k_lfv_quad = tpl.bin_kernel(dy.contacts(c_lfv, v_ref), v_ref, quadratic=True)
    np.testing.assert_allclose(k_lfv_lin, k_sm, rtol=1e-15)
    assert np.all(k_lfv_quad[:, 0, 0] > k_sm[:, 0, 0])

    # 4. Mixed NC (Poisson) + CC (Gaussian) JointModel shares ONE PDF penalty
    nc_block = CountingModel(
        ["nc0"], [100.0], [90.0], [10.0], [[4.0]], [50.0], nuisance_labels=["nc_exp"]
    )
    cc_block = GaussianModel(
        ["e_plus", "e_minus"],
        np.asarray(tpl.reference),
        np.asarray(tpl.reference),
        np.diag([4.0, 2.0]),
        tpl.reference,
        np.array([[0.03], [0.03]]),
        nuisance_labels=["cc_lumi"],
    )
    joint = combine_models([nc_block, cc_block], ("NC", "CC"))
    assert isinstance(joint, JointModel)
    assert joint.n_experimental == 2
    assert joint.nuisance_labels == ["NC/nc_exp", "CC/cc_lumi"]

    k_nc = jnp.zeros((1, 3, 3)).at[0, 0, 0].set(50.0).at[0, 0, 1].set(2.0).at[0, 1, 0].set(2.0)
    k_joint = jnp.concatenate([k_nc, k_sm], axis=0)
    pdf = jnp.array([0.4, -0.3])
    exp = jnp.array([0.2, -0.5])
    _, _, chi_joint = joint.values(k_joint, pdf, exp)
    _, _, chi_nc = nc_block.values(k_nc, pdf, exp[:1])
    _, _, chi_cc = cc_block.values(k_sm, pdf, exp[1:])
    # Shared PDF penalty counted ONCE: chi_joint == chi_nc + chi_cc - pdf @ pdf
    assert float(chi_joint) == pytest.approx(
        float(chi_nc + chi_cc - pdf @ pdf), abs=1e-12
    )

    # Asimov SM injection gives chi2_min = 0 at C = 0
    prof_sm = joint.profile(k_joint, pdf_free=True, exp_free=True)
    assert prof_sm.chi2 == pytest.approx(0.0, abs=1e-11)

    # Nonzero triplet injection recovered cleanly by 1D scan
    c_inj = dy.Coefficients(basis="down", values={"Clq3_1111": 0.008})
    k_inj = jnp.concatenate([k_nc, tpl.bin_kernel(dy.contacts(c_inj, v_ref), v_ref)], axis=0)
    cc_inj = GaussianModel(
        ["e_plus", "e_minus"],
        np.asarray(k_inj[1:, 0, 0]),
        np.asarray(tpl.reference),
        np.diag([4.0, 2.0]),
        tpl.reference,
        np.array([[0.03], [0.03]]),
        nuisance_labels=["cc_lumi"],
    )
    joint_inj = combine_models([nc_block, cc_inj], ("NC", "CC"))
    k0 = k_joint
    kp = jnp.concatenate(
        [k_nc, tpl.bin_kernel(dy.contacts(dy.Coefficients(basis="down", values={"Clq3_1111": 1.0}), v_ref), v_ref)],
        axis=0,
    )
    km = jnp.concatenate(
        [k_nc, tpl.bin_kernel(dy.contacts(dy.Coefficients(basis="down", values={"Clq3_1111": -1.0}), v_ref), v_ref)],
        axis=0,
    )
    lin_k, quad_k = (kp - km) / 2, (kp + km) / 2 - k0
    scan, _ = joint_inj.scan_profile_line(
        lambda x: k0 + x * lin_k + x * x * quad_k, (-0.05, 0.05), points=25
    )
    assert scan["best"] == pytest.approx(0.008, abs=1e-5)
    assert scan["chi2_min"] == pytest.approx(0.0, abs=1e-9)
