"""Cross-check the W,Y example's Warsaw matching against the electroweak currents."""

import runpy
from pathlib import Path

import dysmeft as dy
import numpy as np
import pytest

DIRECTORY = Path(__file__).resolve().parents[1] / "examples/WY"
EXAMPLE = runpy.run_path(str(DIRECTORY / "scan_wy.py"))


@pytest.mark.parametrize("basis", ["up", "down"])
@pytest.mark.parametrize(("w", "y"), [(1e-4, 0.0), (0.0, -2e-4), (-3e-4, 2e-4)])
def test_universal_electroweak_currents(basis, w, y):
    inputs = dy.load_sm_inputs()
    ew = inputs.electroweak
    v2 = (ew.v_GeV / 1000) ** 2
    tan2 = ew.sw2 / (1 - ew.sw2)
    c = EXAMPLE["wy_coefficients"](w, y, basis=basis)
    ck = dy.ckm_matrix(inputs.ckm)
    mass = dy.contacts(c, ck)

    # The lepton has T3 = -1/2 on the left and zero on the right.
    # Leading minus and factors of four follow directly from mW = g v / 2.
    for neutral, flavours, t3, h_right in (
        (mass.up, 2, 0.5, 2 / 3),
        (mass.down, 3, -0.5, -1 / 3),
    ):
        for q in (0, 1):
            for l in (0, 1):
                weak = t3 * (-0.5) if q == l == 0 else 0
                hyper = (1 / 6, h_right)[q] * (-0.5, -1)[l]
                strength = -4 / v2 * (w * weak + tan2 * y * hyper)
                identity = np.einsum("pr,ij->prij", np.eye(3), np.eye(flavours))
                np.testing.assert_allclose(
                    neutral.vector[q, l], strength * identity, atol=1e-15
                )
        np.testing.assert_array_equal(neutral.scalar, 0)
        np.testing.assert_array_equal(neutral.tensor, 0)
    cc = (-2 * w / v2) * np.einsum("pr,ij->prij", np.eye(3), ck.conj()[:2, :].T)
    np.testing.assert_allclose(mass.cc.vector, cc, atol=1e-15)


def test_selections_use_every_default_analysis():
    default = dy.Card(basis="down").analyses
    assert EXAMPLE["ALL"] == default and len(default) == 7
    singles = tuple((name,) for name in default)
    assert EXAMPLE["SELECTIONS"] == (*singles, EXAMPLE["ATLAS"], EXAMPLE["CMS"], default)
    assert set(EXAMPLE["ATLAS"]) | set(EXAMPLE["CMS"]) == set(default)
    # Charged currents do not depend on Y: the kernels are exactly flat along it.
    fit = dy.Likelihood(dy.Card(basis="down", analyses=("ATLAS_lnu_Run2", "CMS_taunu_Run2")))
    np.testing.assert_allclose(
        fit.kernel(EXAMPLE["wy_coefficients"](0.0, 5e-4)),
        fit.kernel(EXAMPLE["wy_coefficients"](0.0, 0.0)),
        atol=1e-15,
    )
