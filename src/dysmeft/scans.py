"""Finite-domain profile scans, including disconnected confidence sets."""

import itertools
from collections.abc import Callable, Sequence
from typing import Any, cast

import contourpy
import numpy as np
from scipy.ndimage import label, minimum_filter  # type: ignore[import-untyped]
from scipy.optimize import brentq, minimize, minimize_scalar  # type: ignore[import-untyped]
from scipy.stats import chi2  # type: ignore[import-untyped]


def scan_line(
    function: Callable[[float], float],
    bounds: tuple[float, float],
    *,
    points: int = 51,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Find all sampled components within bounds, marking endpoints at the scan edges."""
    low, high = bounds
    if (
        points < 5
        or not np.all(np.isfinite(bounds))
        or low >= high
        or not 0 < confidence < 1
    ):
        raise ValueError("Invalid 1D scan settings")
    cache: dict[float, float] = {}

    def value(x: float) -> float:
        if x not in cache:
            score = float(function(float(x)))
            if np.isnan(score) or np.isneginf(score):
                raise ValueError("A scan deviance must be finite or positive infinity")
            cache[x] = score
        return cache[x]

    grid = np.linspace(low, high, points)
    heights = np.array([value(x) for x in grid])
    if not np.isfinite(heights).any():
        raise ValueError("The 1D scan contains no finite likelihood point")
    # Resolve the finite side of each sampled support edge. A minimum can
    # lie between the first finite grid point and an infinite neighbour.
    xtol = max(1e-13, (high - low) * 1e-10)

    def finite_edge(finite: float, forbidden: float) -> float:
        for _ in range(64):
            mid = finite + (forbidden - finite) / 2
            if abs(finite - forbidden) <= xtol or mid in (finite, forbidden):
                break
            if np.isfinite(value(mid)):
                finite = mid
            else:
                forbidden = mid
        return finite

    support = []
    for a, b in itertools.pairwise(grid):
        if np.isfinite(value(a)) != np.isfinite(value(b)):
            allowed, forbidden = (a, b) if np.isfinite(value(a)) else (b, a)
            support.append(finite_edge(allowed, forbidden))
    if support:
        grid = np.unique(np.r_[grid, support])
        heights = np.array([value(x) for x in grid])
    extrema = []
    for i in range(1, len(grid) - 1):
        for sign in (1, -1):
            if (
                np.isfinite(heights[i - 1 : i + 2]).all()
                and sign * heights[i] < sign * heights[i - 1]
                and sign * heights[i] <= sign * heights[i + 1]
            ):
                opt = minimize_scalar(
                    lambda x, sign=sign: sign * value(x),
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": max(1e-12, (high - low) * 1e-9)},
                )
                extrema.append(float(opt.x))
    # Refine finite boundary intervals as well as three-point extrema. A
    # shallow monotonic grid sample can hide the minimum inside the end cell.
    for i, h in enumerate(heights):
        if not np.isfinite(h):
            continue
        for direction in (-1, 1):
            neighbour, outside = i + direction, i - direction
            if (
                0 <= neighbour < len(grid)
                and np.isfinite(heights[neighbour])
                and (
                    (outside < 0 or outside >= len(grid))
                    and h <= heights[neighbour]
                    or 0 <= outside < len(grid)
                    and not np.isfinite(heights[outside])
                )
            ):
                ends = sorted([grid[i], grid[neighbour]])
                opt = minimize_scalar(
                    value, bounds=ends, method="bounded", options={"xatol": xtol}
                )
                if np.isfinite(opt.fun):
                    extrema.append(float(opt.x))
    search = np.unique(np.r_[grid, extrema])
    best = min(search, key=value)
    threshold = float(chi2.ppf(confidence, 1))

    def distance(x: float) -> float:
        return value(x) - value(best) - threshold

    roots = []
    for a, b in itertools.pairwise(search):
        da, db = distance(a), distance(b)
        if (da <= 0) == (db <= 0):
            continue
        if not np.isfinite(da) or not np.isfinite(db):
            finite, forbidden = (a, b) if np.isfinite(da) else (b, a)
            edge = finite_edge(finite, forbidden)
            if distance(edge) <= 0:
                # The confidence set reaches a discontinuous support edge.
                roots.append(edge)
                continue
            a, b = sorted([finite, edge])
        roots.append(brentq(distance, a, b, xtol=xtol))
    edges = np.unique([low, *roots, high])
    intervals = [
        [float(a), float(b)]
        for a, b in itertools.pairwise(edges)
        if distance((a + b) / 2) <= 0
    ]
    return {
        "best": float(best),
        "chi2_min": value(best),
        "threshold": threshold,
        "confidence": confidence,
        "intervals": intervals,
        "touches_bounds": [distance(low) <= 0, distance(high) <= 0],
        "x": search.tolist(),
        "delta_chi2": [
            value(v) - value(best) if np.isfinite(value(v)) else None for v in search
        ],
        "construction": "asymptotic profile likelihood, finite scan domain",
    }


def _plane_contours(axes, values, score, level, threshold, refine, minima):
    """Trace on indexed cells, then solve on the actual objective in scaled coordinates."""
    # Infinite likelihood penalties lie on the excluded side. A finite stand-in is
    # used only to identify crossed edges. Every refined root uses the original score.
    residuals = values - level
    mesh = np.where(np.isposinf(residuals), max(threshold, 1.0), residuals)
    paths = cast(
        list[np.ndarray],
        contourpy.contour_generator(z=mesh, line_type="Separate").lines(0),
    )
    root_tol = 2e-6
    mid_tol = min(0.015, threshold * 0.01)
    midpoint_errors, vertex_errors = [], []
    support_vertices = []

    def residual(p):
        return score(*p) - level

    def crossing(a, b):
        """Return a threshold crossing, or the allowed side of a discontinuous support edge."""
        fa, fb = residual(a), residual(b)
        if fa > 0:
            a, b, fa, fb = b, a, fb, fa
        if fa == 0:
            return a, False
        if fb == 0:
            return b, False
        if not fa < 0 < fb:
            raise ArithmeticError(
                "Contour edge lost its bracket. Check the profile or refine the grid."
            )
        while not np.isfinite(fb):
            mid = (a + b) / 2
            if np.array_equal(mid, a) or np.array_equal(mid, b):
                return a, True
            fm = residual(mid)
            if fm <= 0:
                a, fa = mid, fm
            else:
                b, fb = mid, fm
        direction = b - a
        t = brentq(lambda t: residual(a + t * direction), 0, 1, xtol=1e-14)
        root = a + t * direction
        if abs(residual(root)) > root_tol:
            raise ArithmeticError(
                "Discontinuous profile at the confidence level. Check nuisance fits and scan resolution."
            )
        return root, False

    def grid_vertex(index):
        p = np.array(
            [
                np.interp(v, np.arange(len(axis)), axis)
                for v, axis in zip(index, axes, strict=True)
            ]
        )
        if not refine:
            return p, False
        nearest = np.rint(index).astype(int)
        fixed = int(np.argmin(abs(index - nearest)))
        moving = 1 - fixed
        if index[moving] == nearest[moving] and abs(residual(p)) <= root_tol:
            return p, False
        i = int(np.clip(np.floor(index[moving]), 0, len(axes[moving]) - 2))
        a, b = p.copy(), p.copy()
        a[fixed] = b[fixed] = axes[fixed][nearest[fixed]]
        a[moving], b[moving] = axes[moving][i : i + 2]
        return crossing(a, b)

    def segment(a, b, depth=0):
        p, cut_a = a
        q, cut_b = b
        mid = (p + q) / 2
        error = abs(residual(mid))
        if not (cut_a or cut_b) and error <= mid_tol:
            midpoint_errors.append(error)
            return [b]
        chord = q - p
        if np.array_equal(p, q) or ((cut_a or cut_b) and np.linalg.norm(chord) <= 2e-6):
            return [b]
        if depth >= 24:
            raise ArithmeticError(
                "Unresolved contour segment. Increase the scan grid resolution."
            )
        normal = np.array([-chord[1], chord[0]])
        if depth >= 3 and not (cut_a or cut_b) and residual(mid) < 0:
            # For a strongly elongated island a Euclidean normal can run nearly
            # tangent to the likelihood. Radial bisection from its fitted minimum
            # splits even a very eccentric ellipse evenly in the likelihood metric.
            centre = min(minima, key=lambda v: np.linalg.norm(v - mid))
            radial = mid - centre
            if np.linalg.norm(radial) > 0:
                normal = radial * (np.linalg.norm(chord) / np.linalg.norm(radial))
        # Span-normalised coordinates keep the search invariant to coefficient units.
        # Limit every probe to the requested domain, including at open contour ends.
        start_value = residual(mid)
        # An eccentric closed component can extend many chord lengths along its
        # normal, especially when its minimum was inserted between grid nodes.
        step = 0.125
        limits = []
        for ray in (normal, -normal):
            nonzero = ray != 0
            wall = np.where(ray[nonzero] > 0, 1.0, 0.0)
            limits.append(float(np.min((wall - mid[nonzero]) / ray[nonzero])))
        while True:
            for ray, limit in zip((normal, -normal), limits, strict=True):
                if limit == 0 or (step > 0.125 and limit <= step / 2):
                    continue
                end = np.clip(mid + min(step, limit) * ray, 0, 1)
                if (start_value <= 0) == (residual(end) <= 0):
                    continue
                v, cut = crossing(mid, end)
                if (
                    cut
                    and (cut_a or cut_b)
                    and (
                        np.linalg.norm(v - mid) < 1e-7
                        or (
                            cut_a
                            and cut_b
                            and np.linalg.norm(v - mid) <= 0.005 * np.linalg.norm(chord)
                        )
                    )
                ):
                    return [b]
                return segment(a, (v, cut), depth + 1) + segment((v, cut), b, depth + 1)
            if step >= max(limits):
                break
            step *= 2
        raise ArithmeticError(
            "Could not resolve the confidence boundary inside the scan domain. Increase the grid resolution."
        )

    curves = []
    for path in paths:
        vertices = [grid_vertex(row) for row in path]
        unique = [vertices[0]]
        for vertex in vertices[1:]:
            if not np.array_equal(unique[-1][0], vertex[0]):
                unique.append(vertex)
        if len(unique) < 2:
            continue
        result = [unique[0]]
        for a, b in itertools.pairwise(unique):
            result.extend(segment(a, b) if refine else [b])
        if refine:
            vertex_errors.extend(abs(residual(p)) for p, cut in result if not cut)
        curves.append(np.asarray([p for p, _ in result]))
        support_vertices.append([i for i, (_, cut) in enumerate(result) if cut])
    return (
        curves,
        support_vertices,
        max(midpoint_errors, default=0.0),
        max(vertex_errors, default=0.0),
    )


def scan_plane(
    function: Callable[[float, float], float],
    axes: Sequence[Sequence[float]],
    *,
    confidence: float = 0.95,
    refine: bool = True,
) -> dict[str, Any]:
    """Profile a finite rectangle and return confidence boundaries in input units.

    The rectangular map uses the requested axes. Contouring also samples optimised
    minima missed between grid nodes. By default vertices solve the likelihood level
    and segment midpoints are checked to 0.015 in Δχ². An open path ends at the scan
    boundary. A discontinuous cutoff to +inf is identified by its vertex indices.
    """
    x, y = (np.asarray(v, dtype=float) for v in axes)
    if (
        any(
            v.ndim != 1
            or len(v) < 3
            or not np.all(np.isfinite(v))
            or np.any(np.diff(v) <= 0)
            for v in (x, y)
        )
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Use two strictly increasing axes with at least three values each"
        )
    origin = np.array([x[0], y[0]])
    span = np.array([x[-1], y[-1]]) - origin
    norm_axes = [
        (v - lo) / width for v, lo, width in zip((x, y), origin, span, strict=True)
    ]

    def physical(p):
        # Interpolation returns the supplied endpoints and grid nodes exactly.
        return np.stack(
            [
                np.interp(p[..., i], axis, raw)
                for i, (axis, raw) in enumerate(zip(norm_axes, (x, y), strict=True))
            ],
            axis=-1,
        )

    cache = {}

    def score(a, b):
        key = (float(a), float(b))
        if key not in cache:
            p = physical(np.array(key))
            value = float(function(*p))
            if np.isnan(value) or value == -np.inf:
                raise ValueError("The 2D likelihood returned NaN or negative infinity")
            cache[key] = value
        return cache[key]

    def grid(ax, ay):
        return np.array([[score(a, b) for a in ax] for b in ay])

    ax, ay = norm_axes
    z = grid(ax, ay)
    if not np.isfinite(z).any():
        raise ValueError("The 2D scan contains no finite likelihood point")
    # Adjacent sampled minima can only have equal heights. Use one seed per
    # connected plateau to avoid thousands of identical fits on a flat plane.
    local = np.isfinite(z) & (z == minimum_filter(z, size=3, mode="nearest"))
    groups, n_groups = label(local, structure=np.ones((3, 3)))
    minima = []
    for group in range(1, n_groups + 1):
        j, i = np.argwhere(groups == group)[0]
        p = np.array([ax[i], ay[j]])
        simplex = np.tile(p, (3, 1))
        simplex[1, 0] += 0.25 * (
            ax[i + 1] - ax[i] if i + 1 < len(ax) else ax[i - 1] - ax[i]
        )
        simplex[2, 1] += 0.25 * (
            ay[j + 1] - ay[j] if j + 1 < len(ay) else ay[j - 1] - ay[j]
        )
        opt = minimize(
            lambda v: score(*v),
            p,
            method="Nelder-Mead",
            bounds=[(0, 1), (0, 1)],
            options={"initial_simplex": simplex, "xatol": 1e-10, "fatol": 1e-10},
        )
        minima.append(opt.x if opt.fun < z[j, i] else p)
    best = min(minima, key=lambda p: score(*p))
    minimum = score(*best)
    threshold = float(chi2.ppf(confidence, 2))
    level = minimum + threshold
    # Resolve an island around each optimised minimum whose enclosing grid cell
    # has no accepted corner, even if a different component was already sampled.
    added: list[list[float]] = [[], []]
    for p in minima:
        i, j = [
            int(np.clip(np.searchsorted(axis, v), 1, len(axis) - 1))
            for axis, v in zip(norm_axes, p, strict=True)
        ]
        if score(*p) < level and np.min(z[j - 1 : j + 1, i - 1 : i + 1]) >= level:
            added[0].append(p[0])
            added[1].append(p[1])
    for fixed, moving in ((0, 1), (1, 0)):
        for ix, boundary in ((0, 0.0), (-1, 1.0)):
            heights = z[:, ix] if fixed == 0 else z[ix, :]
            # A sliver can enter and exit the same edge between exterior grid nodes.
            for j, height in enumerate(heights):
                lo, hi = max(0, j - 1), min(j + 1, len(heights) - 1)
                neighbours = heights[lo : hi + 1]
                if (
                    height <= level
                    or not np.isfinite(height)
                    or height != neighbours.min()
                    or height == neighbours.max()
                ):
                    continue

                def edge(t, fixed=fixed, boundary=boundary):
                    return score(boundary, t) if fixed == 0 else score(t, boundary)

                with np.errstate(invalid="ignore"):
                    opt = minimize_scalar(
                        edge,
                        bounds=(norm_axes[moving][lo], norm_axes[moving][hi]),
                        method="bounded",
                        options={"xatol": 1e-12},
                    )
                if opt.fun < level:
                    added[moving].append(opt.x)
                    point = np.zeros(2)
                    point[fixed], point[moving] = boundary, opt.x
                    minima.append(point)
    best = min(minima, key=lambda p: score(*p))
    minimum = score(*best)
    level = minimum + threshold
    contour_axes = [
        np.unique(np.r_[axis, extra])
        for axis, extra in zip(norm_axes, added, strict=True)
    ]
    surface = grid(*contour_axes) if any(added) else z
    curves, cut, midpoint_error, vertex_error = _plane_contours(
        contour_axes,
        surface,
        score,
        level,
        threshold,
        refine,
        [p for p in minima if score(*p) < level],
    )
    touches_bounds = bool(
        min(
            surface[0].min(),
            surface[-1].min(),
            surface[:, 0].min(),
            surface[:, -1].min(),
        )
        <= level
    )
    if not curves and not touches_bounds:
        raise ArithmeticError(
            "The confidence set contains an interior minimum but no resolved boundary. Refine the grid around the minimum."
        )
    delta = z - minimum
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "delta_chi2": [
            [float(v) if np.isfinite(v) else None for v in row] for row in delta
        ],
        "best": physical(best).tolist(),
        "chi2_min": minimum,
        "confidence": confidence,
        "threshold": threshold,
        "contours": [physical(path).tolist() for path in curves],
        "touches_bounds": touches_bounds,
        "refined": refine,
        "support_boundary_vertices": cut,
        "max_contour_midpoint_delta_chi2_error": midpoint_error if refine else None,
        "max_contour_vertex_delta_chi2_error": vertex_error if refine else None,
        "construction": "asymptotic profile likelihood, finite scan domain",
    }
