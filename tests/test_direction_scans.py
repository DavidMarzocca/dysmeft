"""Scans along directions that move several Wilson coefficients together."""

import dysmeft as dy
import numpy as np
import pytest

KEYS = ("Clu_1111", "Ced_2211")


@pytest.fixture(scope="module")
def fit():
    return dy.Likelihood(dy.Card(basis="down", analyses=("CMS_ll_Run2",), profile_pdf=False))


def single(x, y):
    return dy.Coefficients(basis="down", values={KEYS[0]: x, KEYS[1]: y})


def test_scan_plane_reproduces_scan_2d(fit):
    axes = (np.linspace(-0.05, 0.05, 7), np.linspace(-0.1, 0.1, 7))
    reference = fit.scan_2d(dy.Coefficients(basis="down"), KEYS, axes, refine=False)
    scan = fit.scan_plane(single, axes, refine=False, verify=4)
    assert scan["chi2_min"] == pytest.approx(reference["chi2_min"], abs=1e-8)
    assert len(scan["contours"]) == len(reference["contours"]) > 0
    for a, b in zip(scan["contours"], reference["contours"], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7)
    assert scan["expansion"] == 1.0 and scan["touches_bounds"] == reference["touches_bounds"]
    assert scan["checks"]["direct_vertices_per_component"] == 4
    assert scan["checks"]["direct_minimum_chi2_difference"] < 1e-3
    assert scan["points_TeV_m2"] == {"origin": {}, "x": {KEYS[0]: 1.0}, "y": {KEYS[1]: 1.0}}
    assert scan["metadata"]["coefficients_TeV_m2"] == {}


def test_scan_plane_expands_a_rectangle_that_cuts_the_region(fit):
    small = (np.linspace(-0.004, 0.004, 9), np.linspace(-0.01, 0.01, 9))
    cut = fit.scan_plane(single, small, refine=False, verify=0)
    assert cut["touches_bounds"] and cut["expansion"] == 1.0
    grown = fit.scan_plane(single, small, expand=(1.0, 12.0), verify=2)
    assert grown["expansion"] == 12.0 and not grown["touches_bounds"]
    assert grown["x"][0] == pytest.approx(-0.048) and grown["y"][-1] == pytest.approx(0.12)
    assert grown["checks"]["closed_components"] == len(grown["contours"]) >= 1
    assert grown["checks"]["max_direct_vertex_delta_chi2_error"] < 1e-3
    # Unrefined vertices are not on the likelihood level: only the minimum is rechecked.
    assert cut["checks"]["max_direct_vertex_delta_chi2_error"] is None


def test_scan_line_reproduces_scan_1d_and_moves_several_coefficients(fit):
    reference = fit.scan_1d(dy.Coefficients(basis="down"), KEYS[0], (-0.06, 0.06), points=21)
    scan = fit.scan_line(lambda x: single(x, 0.0), (-0.06, 0.06), points=21)
    np.testing.assert_allclose(scan["intervals"], reference["intervals"], atol=1e-7)
    assert scan["chi2_min"] == pytest.approx(reference["chi2_min"], abs=1e-8)

    def universal(x):
        return dy.Coefficients(basis="down", values={"Clu_1111": x, "Clu_2211": x})

    both = fit.scan_line(universal, (-0.06, 0.06), points=21)
    assert both["points_TeV_m2"]["x"] == {"Clu_1111": 1.0, "Clu_2211": 1.0}
    width = sum(b - a for a, b in both["intervals"])
    assert 0 < width < sum(b - a for a, b in reference["intervals"])
    for end in np.ravel(both["intervals"]):
        q = fit.profile_point(universal(float(end))).chi2 - both["chi2_min"]
        assert q == pytest.approx(both["threshold"], abs=2e-3)


def test_non_affine_points_are_refused(fit):
    with pytest.raises(ValueError, match="affine"):
        fit.scan_line(lambda x: single(x * x, 0.0), (-0.05, 0.05), points=9)
    with pytest.raises(ValueError, match="affine"):
        fit.scan_plane(
            lambda x, y: single(x * y, y), (np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
        )


def test_figure_names_and_plots(tmp_path):
    pytest.importorskip("matplotlib")
    from dysmeft.plots import plot_contours, plot_profiles, series_style

    label, colour, width = series_style(("CMS_lnu_Run2",))
    assert label == dy.analysis_label("CMS_lnu_Run2", typeset=True) and colour != "black"
    assert series_style(("CMS_ll_Run2", "CMS_ll_Run3")) == ("Combination", "black", 2.5)
    assert series_style(("A", "B"), combined_label="Global combination")[0] == "Global combination"
    loop = [[0, 1], [1, 0], [0, -1], [-1, 0], [0, 1]]
    plot_contours(
        tmp_path / "plane",
        [({"contours": [loop]}, label, colour, width), ({"contours": []}, "none", "black", 2.5)],
        x_range=(-2, 2),
        y_range=(-2, 2),
        xlabel="x",
        ylabel="y",
        title="test",
    )
    line = {"x": [-1, 0, 1], "delta_chi2": [4.0, 0.0, None], "threshold": 3.84, "confidence": 0.95}
    plot_profiles(tmp_path / "line", [(line, "curve", "black", 2.5)], x_range=(-1, 1), xlabel="x", title="t")
    for stem in ("plane", "line"):
        assert (tmp_path / f"{stem}.png").stat().st_size > 0
        assert (tmp_path / f"{stem}.pdf").stat().st_size > 0
