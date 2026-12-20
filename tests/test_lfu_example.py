"""Check the LFU slice and directly reprofile its published 95% boundaries."""

import runpy
from pathlib import Path

import dysmeft as dy
import numpy as np
import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples/LFU"
EXAMPLE = runpy.run_path(str(EXAMPLE_DIR / "scan_lfu.py"))


def test_unnormalised_lfu_doublets():
    x, y = 0.017, -0.009
    c = EXAMPLE["lfu_coefficients"](x, y)
    expected = {
        f"{op}_{l}{l}11": v for op, v in (("Clq1", x), ("Clq3", y)) for l in range(1, 4)
    }
    assert c.basis == "down" and c.to_mapping() == expected
    down = np.diag([1, 0, 0])
    ck = np.asarray(dy.ckm_matrix(dy.load_sm_inputs().ckm))
    v = ck[:2, 0]
    mass = dy.contacts(c)
    np.testing.assert_allclose(
        mass.down.vector[0, 0],
        (x + y) * np.einsum("pr,ij->prij", np.eye(3), down),
        atol=1e-15,
    )
    np.testing.assert_allclose(
        mass.up.vector[0, 0],
        (x - y) * np.einsum("pr,i,j->prij", np.eye(3), v, v.conj()),
        atol=1e-15,
    )
    np.testing.assert_allclose(
        mass.cc.vector,
        2 * y * np.einsum("pr,i,j->prij", np.eye(3), down[0], v.conj()),
        atol=1e-15,
    )


def test_selections_use_every_default_analysis():
    default = dy.Card(basis="down").analyses
    nc, cc = EXAMPLE["NC"], EXAMPLE["CC"]
    assert EXAMPLE["ALL"] == default and len(default) == 7
    assert EXAMPLE["SELECTIONS"] == (*((name,) for name in default), nc, cc, default)
    assert set(nc) | set(cc) == set(default) and not set(nc) & set(cc)
    assert all(dy.describe_analysis(m)["channel_type"] == "cc" for m in cc)
    # Charged currents do not depend on the singlet; e/mu data do not depend on tau entries.
    sm = EXAMPLE["lfu_coefficients"](0, 0)
    fit = dy.Likelihood(dy.Card(basis="down", analyses=cc))
    np.testing.assert_allclose(
        fit.kernel(EXAMPLE["lfu_coefficients"](0.02, 0.0)), fit.kernel(sm), atol=1e-15
    )
    fit = dy.Likelihood(dy.Card(basis="down", analyses=("CMS_ll_Run3",)))
    tau_only = dy.Coefficients(basis="down", values={"Clq1_3311": 0.017, "Clq3_3311": -0.009})
    np.testing.assert_array_equal(fit.kernel(tau_only), fit.kernel(sm))
