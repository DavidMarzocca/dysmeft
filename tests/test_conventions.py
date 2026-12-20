import itertools
import json

import dysmeft as dy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.coefficients import partner
from scipy.linalg import svdvals
from wilson import wcxf


def reference_ckm():
    return dy.ckm_matrix(dy.load_sm_inputs().ckm)


def dense_random(seed=1601):
    rng = np.random.default_rng(seed)
    values = {}
    for op in dy.OPERATORS:
        for idx, real, _ in dy.independent_entries(op):
            z = rng.normal() if real else complex(*rng.normal(size=2))
            values[op.name + "_" + "".join(map(str, idx))] = z
    return dy.Coefficients(basis="down", values=values)


def test_container_and_units():
    c = dense_random()
    assert len(c.to_wcxf()["values"]) == 7 * 45 + 3 * 81
    restored = dy.Coefficients.from_wcxf(json.loads(json.dumps(c.to_wcxf())))
    np.testing.assert_allclose(restored.tensors(), c.tensors(), atol=1e-15)
    np.testing.assert_array_equal(
        dy.Coefficients(basis="down", values=c.to_mapping()).tensors(), c.tensors()
    )
    c.Clq1[2, 1, 3, 1] = 3 + 2j
    assert c["Clq1_1213"] == 3 - 2j
    assert c.to_wcxf()["values"]["lq1_1213"] == {"Re": 3e-6, "Im": -2e-6}
    with pytest.raises(ValueError, match="real"):
        c.Clu[1, 1, 1, 1] = 2j
    with pytest.raises(ValueError, match="Hermitian"):
        dy.Coefficients(basis="up", values={"Clq1_1212": 1j, "Clq1_2121": 1j})
    for ix in ((0, 1, 1, 1), (1, 2, 3, 4), (1, 1.0, 1, 2), (True, 1, 1, 1)):
        with pytest.raises(IndexError):
            c.Cqe[ix]
    with pytest.raises(TypeError):
        dy.Coefficients()
    with pytest.raises(ValueError):
        dy.Coefficients(basis="helicity")
    count = np.array(
        [
            (
                sum(1 if real else 2 for _, real, _ in dy.independent_entries(op)),
                sum(
                    1 if real else 2 for _, real, on in dy.independent_entries(op) if on
                ),
            )
            for op in dy.OPERATORS
        ]
    )
    np.testing.assert_array_equal(count.sum(axis=0), (1053, 855))


def test_ckm_and_charge_conjugation():
    sm = dy.load_sm_inputs()
    v = reference_ckm()
    np.testing.assert_allclose(v @ v.conj().T, np.eye(3), atol=2e-15)
    np.testing.assert_allclose(
        abs(np.asarray(v)[[0, 1, 2], [0, 0, 1]]),
        [0.97431, 0.22503, 0.04116],
        atol=5.1e-6,
    )
    jarlskog = (v[0, 0] * v[1, 1] * v[0, 1].conj() * v[1, 0].conj()).imag
    np.testing.assert_allclose(jarlskog, 3.16e-5, rtol=4e-3)
    alt = dy.ckm_matrix(sm.ckm._replace(delta_rad=0.8, s12=0.31))
    for charge in (False, True):
        f = dy.cc_sm(0.01, alt, sm.electroweak, conjugate=charge)
        w = sm.electroweak
        expected = (
            w.g2
            / 2
            / (0.01 - (w.mW_GeV / 1000) ** 2 + 1j * w.mW_GeV * w.gammaW_GeV * 1e-6)
        )
        np.testing.assert_allclose(
            f, expected * (alt[:2].T if charge else alt[:2].conj().T)
        )
    kernel = np.arange(1, 7).reshape(3, 2)
    denominator = np.sum(kernel * abs(v[:2].T) ** 2)
    assert dy.cc_sm_ratio(kernel, v, v) == 1
    np.testing.assert_allclose(
        dy.cc_sm_ratio(kernel, alt, v),
        np.sum(kernel * abs(alt[:2].T) ** 2) / denominator,
    )
    c = dy.Coefficients(basis="up", values={"Clq3_1111": 1})
    np.testing.assert_allclose(
        dy.contacts(c, alt).cc.vector[0, 0, :, 0], 2 * alt[0].conj()
    )
    assert not np.allclose(dy.contacts(c, v).cc.vector, dy.contacts(c, alt).cc.vector)


def test_su2_signs_flavour_order():
    c = dy.Coefficients(
        basis="down",
        values={
            "Clq1_1111": 3,
            "Clq3_1111": 2,
            "Cqe_1122": 7,
            "Clu_1111": 11,
            "Cld_1111": 13,
            "Ceu_1111": 17,
            "Ced_1111": 19,
            "Cledq_1212": 1 + 3j,
            "Clequ1_1212": 2 - 4j,
            "Clequ3_1212": -2 + 1j,
        },
    )
    z = dy.contacts(c, jnp.eye(3))
    for nc, ll, rl, rr in [(z.up, 1, 11, 17), (z.down, 5, 13, 19)]:
        assert nc.vector[0, 0, 0, 0, 0, 0] == ll
        assert nc.vector[1, 0, 0, 0, 0, 0] == rl
        assert nc.vector[1, 1, 0, 0, 0, 0] == rr
        assert nc.vector[0, 1, 1, 1, 0, 0] == 7
    assert z.cc.vector[0, 0, 0, 0] == 4
    ix = (0, 1, 0, 1)
    assert z.down.scalar[ix] == z.cc.scalar_ledq[ix] == 1 + 3j
    assert z.up.scalar[ix] == -z.cc.scalar_lequ[ix] == -(2 - 4j)
    assert z.up.tensor[ix] == -z.cc.tensor[ix] == -(-2 + 1j)


def test_basis_and_wcxf_against_wilson():
    c = dense_random()
    v = np.asarray(reference_ckm())
    up = dy.rotate_basis(c.tensors(), "down", "up", v)
    np.testing.assert_allclose(
        dy.rotate_basis(up, "up", "down", v), c.tensors(), atol=5e-15
    )
    for a, b in zip(
        jax.tree.leaves(dy.mass_couplings(up, "up", v)),
        jax.tree.leaves(dy.contacts(c, v)),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, atol=5e-15)
    record = wcxf.WC(**c.to_wcxf())
    record.validate()
    pars = {
        "Vus": abs(v[0, 1]),
        "Vub": abs(v[0, 2]),
        "Vcb": abs(v[1, 2]),
        "gamma": np.angle(-v[0, 0] * v[0, 2].conj() / (v[1, 0] * v[1, 2].conj())),
    }
    result = record.translate("Warsaw up", parameters=pars)
    result.validate()
    comparison = dy.Coefficients.from_wcxf(
        {
            "eft": result.eft,
            "basis": result.basis,
            "scale": result.scale,
            "values": result.values,
        }
    )
    np.testing.assert_allclose(up, comparison.tensors(), atol=2e-13, rtol=2e-13)


def real_columns(operators):
    columns = []
    for op in operators:
        k = dy.OPERATORS.index(op)
        for idx, real, _ in dy.independent_entries(op):
            for value in (1,) if real else (1, 1j):
                c = np.zeros((10, 3, 3, 3, 3), complex)
                c[(k, *(i - 1 for i in idx))] = value
                if op.hermitian:
                    c[(k, *(i - 1 for i in partner(idx)))] = np.conj(value)
                columns.append(c)
    return np.asarray(columns)


@pytest.mark.parametrize("basis", ["up", "down"])
def test_full_and_stage_one_ranks(basis):
    v = reference_ckm()
    op = dy.OPERATORS
    ranks = []
    for ops, expected in [
        (op[:2], (153, 99)),
        (op[2:7], (315, 105)),
        (op[7:8], (162, 126)),
        (op[8:], (216, 216)),
    ]:
        columns = real_columns(ops)
        out = jax.vmap(lambda c: dy.mass_couplings(c, basis, v))(columns)
        rank = []
        for stage_one in (False, True):
            pieces = []
            for block in (out.up, out.down):
                for item in block:
                    t = np.asarray(item)
                    if stage_one:
                        t = np.diagonal(t, axis1=-4, axis2=-3)
                    pieces.append(t.reshape(len(columns), -1))
            pieces.extend(np.asarray(t).reshape(len(columns), -1) for t in out.cc)
            matrix = np.column_stack(pieces)
            matrix = np.column_stack((matrix.real, matrix.imag))
            matrix = matrix[:, np.any(matrix != 0, axis=0)]
            rank.append(int((svdvals(matrix) > 1e-10).sum()))
        assert tuple(rank) == expected
        ranks.append(rank)
    np.testing.assert_array_equal(np.sum(ranks, axis=0), (846, 546))


@pytest.mark.parametrize("basis", ["up", "down"])
def test_nine_null_directions(basis):
    v = reference_ckm()
    n = 0
    for p, r in itertools.combinations_with_replacement(range(1, 4), 2):
        for z in (1,) if p == r else (1, 1j):
            c = dy.Coefficients(basis="up")
            c.Clq1[p, r, 3, 3] = z
            c.Clq3[p, r, 3, 3] = -z
            t = dy.rotate_basis(c.tensors(), "up", basis, v)
            for block in jax.tree.leaves(dy.mass_couplings(t, basis, v)):
                np.testing.assert_allclose(block, 0, atol=3e-15)
            n += 1
    assert n == 9


def test_compiled_map_gradient_and_cc_interference():
    v = reference_ckm()
    ew = dy.load_sm_inputs().electroweak
    c = dy.Coefficients(basis="up", values={"Clq3_1112": {"re": 0.02, "im": 0.1}})
    tensors = c.tensors()

    def rate(x):
        eps = dy.mass_couplings(tensors * x, "up", v).cc.vector[0, 0]
        return jnp.sum(abs(dy.cc_sm(0.8, v, ew) + eps) ** 2)

    grad = jax.jit(jax.grad(rate))(jnp.float64(0.7))
    np.testing.assert_allclose(
        grad, (rate(0.700001) - rate(0.699999)) / 0.000002, rtol=5e-9
    )
    eps = complex(dy.contacts(c, v).cc.vector[0, 0, 1, 0])
    mw, width = ew.mW_GeV / 1000, ew.gammaW_GeV / 1000
    ds, im = 0.8 - mw**2, mw * width
    z = v[0, 1] * eps
    predicted = ew.g2 * (ds * z.real - im * z.imag) / (ds**2 + im**2)
    np.testing.assert_allclose(
        2 * (dy.cc_sm(0.8, v, ew)[1, 0].conj() * eps).real, predicted
    )
