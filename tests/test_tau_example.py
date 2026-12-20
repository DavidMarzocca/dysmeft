"""Check the selections and coordinates of the τ singlet–triplet example."""

import json
import runpy
from pathlib import Path

import dysmeft as dy
import numpy as np

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples/TAU"
EXAMPLE = runpy.run_path(str(EXAMPLE_DIR / "scan_tau.py"))
TAU_NC, TAU_CC = EXAMPLE["TAU_NC"], EXAMPLE["TAU_CC"]


def test_selections_and_coordinates():
    assert EXAMPLE["SELECTIONS"] == ((TAU_NC,), (TAU_CC,), (TAU_NC, TAU_CC))
    c = EXAMPLE["tau_coefficients"](0.017, -0.009)
    assert c.basis == "down" and c.to_mapping() == {"Clq1_3311": 0.017, "Clq3_3311": -0.009}
    # The subset is independent of the default card: a tau-only likelihood has 65 bins.
    fit = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_NC, TAU_CC)))
    assert len(fit.labels) == 65 and set(fit.datasets) == {TAU_NC, TAU_CC}
    # The charged current is blind to the singlet.
    cc = dy.Likelihood(dy.Card(basis="down", analyses=(TAU_CC,)))
    np.testing.assert_allclose(
        cc.kernel(EXAMPLE["tau_coefficients"](0.05, 0.0)),
        cc.kernel(EXAMPLE["tau_coefficients"](0.0, 0.0)),
        atol=1e-15,
    )


def test_combination_is_inside_both_single_dataset_regions():
    both = json.loads((EXAMPLE_DIR / EXAMPLE["scan_name"]((TAU_NC, TAU_CC), "profiled")).read_text())
    band = json.loads((EXAMPLE_DIR / EXAMPLE["scan_name"]((TAU_CC,), "profiled")).read_text())
    assert len(band["contours"]) == 2 and band["checks"]["open_components"] == 2
    (path,) = both["contours"]
    y = np.asarray(path)[:, 1]
    lo, hi = sorted(float(np.asarray(p)[0, 1]) for p in band["contours"])
    assert lo - 1e-3 < y.min() and y.max() < hi + 1e-3
