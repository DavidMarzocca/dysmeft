"""Confidence boundaries on sub-grid islands, cut domains and unequal axes."""

import json

import numpy as np
import pytest
from dysmeft.scans import scan_plane


def check_levels(scan, function):
    target = scan["chi2_min"] + scan["threshold"]
    for path, cut in zip(
        scan["contours"], scan["support_boundary_vertices"], strict=True
    ):
        points = np.asarray(path)
        regular = np.ones(len(points), dtype=bool)
        regular[cut] = False
        for point in points[regular]:
            assert abs(function(*point) - target) <= 2e-6
        for mid in ((points[1:] + points[:-1]) / 2)[regular[:-1] & regular[1:]]:
            assert abs(function(*mid) - target) <= 0.0150001
    json.dumps(scan, allow_nan=False)


def test_two_off_grid_islands_and_unequal_axis_units():
    x = np.linspace(-1.5, 1.5, 7) * 1e-7
    y = np.array([-1.5, -0.8, -0.5, 0, 0.5, 1.5]) * 1e4

    def score(a, b):
        u, v = a / 1e-7, b / 1e4
        return min(
            ((u - 0.53) / 0.018) ** 2 + ((v - 0.46) / 0.014) ** 2,
            ((u + 1.04) / 0.021) ** 2 + ((v + 0.76) / 0.009) ** 2 + 1.0,
        )

    r = scan_plane(score, (x, y))
    assert np.min(r["delta_chi2"]) > r["threshold"]
    assert r["chi2_min"] == pytest.approx(0, abs=1e-8)
    assert len(r["contours"]) == 2 and not r["touches_bounds"]
    for p in r["contours"]:
        np.testing.assert_array_equal(p[0], p[-1])
    check_levels(r, score)


def test_boundary_sliver_and_entirely_allowed_domain():
    x, y = np.linspace(0, 2, 11), np.linspace(0, 2, 9)

    def score(a, b):
        assert 0 <= a <= 2 and 0 <= b <= 2
        return ((a - 0.072) / 0.03) ** 2 + ((b - 0.97) / 0.015) ** 2

    r = scan_plane(score, (x, y))
    assert r["touches_bounds"] and len(r["contours"]) == 1
    p = r["contours"][0]
    assert p[0][0] == p[-1][0] == 0 and p[0][1] != p[-1][1]
    check_levels(r, score)
    flat = scan_plane(lambda a, b: 4.0, (x, y))
    assert flat["touches_bounds"] and flat["contours"] == []


@pytest.mark.parametrize("discontinuous", [False, True])
def test_infinite_objective_and_support_edges(discontinuous):
    def score(a, b):
        if a >= 0.12:
            return np.inf
        barrier = 0 if discontinuous else -0.5 * np.log(0.12 - a)
        return 10 * (a * a + b * b) + barrier

    r = scan_plane(score, (np.linspace(-1, 1, 10), np.linspace(-1, 1, 11)))
    assert any(v is None for row in r["delta_chi2"] for v in row)
    assert len(r["contours"]) == 1 and not r["touches_bounds"]
    cut = r["support_boundary_vertices"][0]
    assert bool(cut) == discontinuous
    if cut:
        np.testing.assert_allclose(
            np.asarray(r["contours"][0])[cut, 0], 0.12, atol=2e-10
        )
    check_levels(r, score)


def test_coarse_opt_out_and_invalid_objective():
    x = np.linspace(-2, 2, 7)
    r = scan_plane(lambda a, b: 5 * (a * a + b * b), (x, x), refine=False)
    assert r["contours"] and not r["refined"]
    assert r["max_contour_vertex_delta_chi2_error"] is None
    for value in (np.nan, -np.inf, np.inf):
        with pytest.raises(ValueError):
            scan_plane(lambda a, b, v=value: v, (x, x))


def test_thin_tilted_ellipse_resolved_from_coarse_grid():
    sx, sy = 0.18, 0.0001
    sin, cos = np.sin(0.7), np.cos(0.7)

    def score(x, y):
        u, v = x - 0.21, y + 0.24
        return ((u * cos + v * sin) / sx) ** 2 + ((v * cos - u * sin) / sy) ** 2

    r = scan_plane(score, (np.linspace(-1, 1, 8), np.linspace(-1, 1, 7)))
    assert len(r["contours"]) == 1
    x, y = np.asarray(r["contours"][0]).T
    area = abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])) / 2
    assert area == pytest.approx(np.pi * r["threshold"] * sx * sy, rel=0.003)
    check_levels(r, score)
