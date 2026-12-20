"""Poisson counting, unfolded Gaussian and joint nuisance-profiled likelihoods."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.optimize import lsq_linear, minimize  # type: ignore[import-untyped]

from .rates import dy_ratio
from .scans import scan_line

_STATIONARITY_TOL = 2e-4


def poisson_deviance(n: Array, mu: Array) -> Array:
    """Binwise saturated Poisson deviance, including its exact boundary at zero."""
    n, mu = jnp.asarray(n), jnp.asarray(mu)
    count = jnp.where(n > 0, n, 1.0)
    safe_mu = jnp.where(mu > 0, mu, 1.0)
    delta = safe_mu / count - 1.0
    near = jnp.abs(delta) < 0.25
    log_ratio = jnp.where(
        near, jnp.log1p(jnp.where(near, delta, 0.0)), jnp.log(safe_mu) - jnp.log(count)
    )
    term = jnp.where(n == 0, mu, safe_mu - n - n * log_ratio)
    valid = (
        jnp.isfinite(n)
        & (n >= 0)
        & jnp.isfinite(mu)
        & (mu >= 0)
        & ((mu > 0) | (n == 0))
    )
    return jnp.where(valid, 2 * term, jnp.inf)


def signed_xsec(kernel: Array, pdf: Array) -> Array:
    u = jnp.concatenate((jnp.ones(1, dtype=kernel.dtype), pdf))
    return jnp.einsum("a,iab,b->i", u, kernel, u)


def expected(
    raw: Array, reference: Array, components: Array, shifts: Array, additive: bool
) -> Array:
    """Apply a bin- and process-dependent log-rate shift, with DY in column zero."""
    signal = components[:, 0] * dy_ratio(raw, reference)
    if additive:
        return (
            signal
            + components[:, 1:].sum(axis=1)
            + (components * jnp.expm1(shifts)).sum(axis=1)
        )
    factors = jnp.broadcast_to(jnp.exp(shifts), components.shape)
    return signal * factors[:, 0] + (components[:, 1:] * factors[:, 1:]).sum(axis=1)


def asymmetric_response(theta: Array, sym: Array, asym: Array) -> Array:
    """Smooth C^2 quintic-linear interpolation of asymmetric/one-sided shifts.

    Given sym = (r_up - r_down)/2 and asym = (r_up + r_down)/2 of shape (N, M),
    returns sum_k [sym_ik * theta_k + asym_ik * g(theta_k)], matching r_up at +1,
    r_down at -1, 0 at 0, and linear for |theta| > 1.
    """
    t = jnp.asarray(theta, dtype=jnp.float64)
    abs_t = jnp.abs(t)
    t2 = t * t
    poly = 0.125 * t2 * (15.0 - 10.0 * t2 + 3.0 * t2 * t2)
    g = jnp.where(abs_t <= 1.0, poly, abs_t)
    return sym @ t + asym @ g


def gaussian_expected(
    raw: Array,
    reference: Array,
    sm: Array,
    sym: Array,
    asym: Array,
    theta: Array,
    mode: Literal["multiplicative", "relative_linear", "additive"],
    dy: Array | None = None,
    residual: Array | None = None,
    absolute: Array | None = None,
) -> Array:
    """Predicted unfolded cross section after final-bin clipping and systematics.

    Without components the whole SM prediction is rescaled (sm · R). With `dy` the rescaled
    Drell–Yan part is `dy` and the fixed `residual` (non-DY) part is added; relative nuisance
    responses act on both. `absolute` holds additive responses in cross-section units for the
    trailing entries of `theta` beyond the relative ones.
    """
    ratio = dy_ratio(raw, reference)
    k = sym.shape[1]
    shift = asymmetric_response(theta[:k], sym, asym)
    scale = sm if dy is None else dy
    if mode == "multiplicative":
        mu = scale * ratio * jnp.exp(shift)
        rest = None if residual is None else residual * jnp.exp(shift)
    elif mode == "relative_linear":
        mu = scale * ratio * (1.0 + shift)
        rest = None if residual is None else residual * (1.0 + shift)
    else:
        mu = scale * (ratio + shift)
        rest = None if residual is None else residual * (1.0 + shift)
    if rest is not None:
        mu = mu + rest
    if absolute is not None:
        mu = mu + absolute @ theta[k:]
    return mu


def gaussian_chi2(observed: Array, mu: Array, inv_chol: Array) -> Array:
    """Multivariate Gaussian chi^2 = (x - mu)^T Sigma^-1 (x - mu), Sigma = L L^T."""
    whitened = inv_chol @ (observed - mu)
    score = whitened @ whitened
    valid = jnp.all(jnp.isfinite(mu)) & jnp.all(mu >= 0) & jnp.isfinite(score)
    return jnp.where(valid, score, jnp.inf)


def _objective(
    z: Array,
    kernel: Array,
    ref: Array,
    components: Array,
    counts: Array,
    response: Array,
    fixed_pdf: Array,
    fixed_exp: Array,
    *,
    pdf_free: bool,
    exp_free: bool,
    additive: bool,
) -> Array:
    dim = len(fixed_pdf) if pdf_free else 0
    pdf = z[:dim] if pdf_free else fixed_pdf
    exp = z[dim:] if exp_free else fixed_exp
    raw = signed_xsec(kernel, pdf)
    mu = expected(raw, ref, components, response @ exp, additive)
    return poisson_deviance(counts, mu).sum() + pdf @ pdf + exp @ exp


_value_grad = jax.jit(
    jax.value_and_grad(_objective), static_argnames=("pdf_free", "exp_free", "additive")
)


def _gauss_objective(
    z: Array,
    kernel: Array,
    ref: Array,
    sm: Array,
    observed: Array,
    inv_chol: Array,
    sym: Array,
    asym: Array,
    dy: Array | None,
    residual: Array | None,
    absolute: Array | None,
    fixed_pdf: Array,
    fixed_exp: Array,
    *,
    pdf_free: bool,
    exp_free: bool,
    mode: Literal["multiplicative", "relative_linear", "additive"],
) -> Array:
    dim = len(fixed_pdf) if pdf_free else 0
    pdf = z[:dim] if pdf_free else fixed_pdf
    exp = z[dim:] if exp_free else fixed_exp
    raw = signed_xsec(kernel, pdf)
    mu = gaussian_expected(raw, ref, sm, sym, asym, exp, mode, dy, residual, absolute)
    return gaussian_chi2(observed, mu, inv_chol) + pdf @ pdf + exp @ exp


_gauss_value_grad = jax.jit(
    jax.value_and_grad(_gauss_objective),
    static_argnames=("pdf_free", "exp_free", "mode"),
)


@dataclass
class Profile:
    """A nuisance fit: χ² with every constraint term, and the fitted coordinates.

    ckm holds the shifts of the floating CKM parameters in units of their mean standard
    deviation; it is empty when the CKM matrix is fixed.
    """

    chi2: float
    pdf: np.ndarray
    experimental: np.ndarray
    gradient_norm: float
    starts: int
    ckm: np.ndarray = field(default_factory=lambda: np.zeros(0))


class _ClippingStationarity(NamedTuple):
    smooth: np.ndarray
    normals: np.ndarray
    residual: np.ndarray
    slopes: np.ndarray  # dχ²/d(raw) on resolved bins, NaN elsewhere


class _ProfileMixin:
    """Shared deterministic profiling, 1D/2D continuation and endpoint audits."""

    labels: list[str]
    nuisance_labels: list[str]
    n_experimental: int
    reference: Array

    def values(
        self, kernel: Array, pdf: Array, experimental: Array
    ) -> tuple[Array, Array, Array]:
        raise NotImplementedError

    def invalid_mask(self, mu: Array) -> np.ndarray:
        raise NotImplementedError

    def _make_fun(
        self,
        kernel: Array,
        fp: np.ndarray,
        fe: np.ndarray,
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> Callable[..., tuple[float, np.ndarray]]:
        raise NotImplementedError

    def _has_impossible_zero_mean(
        self, kernel: Array, fp: np.ndarray, fe: np.ndarray
    ) -> tuple[bool, float]:
        return False, 0.0

    def _start_of(
        self, profile: Profile, *, pdf_free: bool, exp_free: bool
    ) -> np.ndarray:
        """Free coordinates of a fit, in the order of a start vector."""
        return np.r_[
            profile.pdf if pdf_free else [],
            profile.experimental if exp_free else [],
        ]

    def _asymmetric_exp_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (all_asymmetric, twosided_asymmetric) boolean masks over experimental modes."""
        empty = np.zeros(self.n_experimental, dtype=bool)
        return empty, empty

    def _face_weights(
        self,
        kernel: Array,
        x: np.ndarray,
        npdf: int,
        fe: np.ndarray,
        *,
        exp_free: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (active_mask, d(chi2)/d(raw_i) on active_mask) for kink checks."""
        return np.zeros(len(self.labels), dtype=bool), np.zeros(0, dtype=float)

    def _clipping_stationarity(
        self,
        kernel: Array,
        x: np.ndarray,
        npdf: int,
        fe: np.ndarray,
        fun: Callable[..., tuple[float, np.ndarray]],
        *,
        exp_free: bool,
    ) -> _ClippingStationarity | None:
        """Resolve the slopes of empty bins held at zero DY by the fitted PDFs."""
        active, scale = self._face_weights(kernel, x, npdf, fe, exp_free=exp_free)
        if not np.any(active):
            return None
        matrices = np.asarray(kernel)
        u = np.r_[1.0, x[:npdf]]
        normals = np.zeros((len(scale), len(x)))
        normals[:, :npdf] = 2 * scale[:, None] * (matrices[active, 1:, :] @ u)
        used = np.any(normals != 0, axis=1)
        if not np.any(used):
            return None
        normals = normals[used]
        bins = np.flatnonzero(active)[used]
        masked = matrices.copy()
        masked[bins] = 0.0
        _, smooth = fun(x, jnp.asarray(masked))
        weights = lsq_linear(normals.T, -smooth, bounds=(0.0, 1.0), tol=1e-12).x
        residual = smooth + weights @ normals
        # A finite entry replaces the one-sided autodiff derivative dχ²/d(raw).
        slopes = np.full(len(active), np.nan)
        slopes[bins] = scale[used] * weights
        return _ClippingStationarity(smooth, normals, residual, slopes)

    def _ckm_objective(
        self, kernel: Array, pdf: Array, exp: Array, face_slopes: Array | None
    ) -> Array:
        """Value of χ² with its stationary CKM derivative at resolved clipping boundaries."""
        if face_slopes is None:
            return self.values(kernel, pdf, exp)[2]
        active = jnp.isfinite(face_slopes)
        # Differentiate the smooth bins normally. Supply the active bins' derivatives
        # with the same weights that make the inner nuisance fit stationary.
        frozen = jnp.where(active[:, None, None], jax.lax.stop_gradient(kernel), kernel)
        score = self.values(frozen, pdf, exp)[2]
        raw = signed_xsec(kernel, pdf)
        slopes = jnp.where(active, face_slopes, 0.0)
        return score + slopes @ (raw - jax.lax.stop_gradient(raw))

    def _polish_face(
        self,
        kernel: Array,
        seed: np.ndarray,
        npdf: int,
        dim: int,
        fe: np.ndarray,
        fun: Callable[..., tuple[float, np.ndarray]],
        checked_result: Callable[
            [np.ndarray, bool], tuple[float, np.ndarray, float] | None
        ],
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> tuple[float, np.ndarray, float] | None:
        return None

    def profile(
        self,
        kernel: Array,
        *,
        pdf_free: bool = True,
        exp_free: bool = True,
        start: np.ndarray | None = None,
        multistart: bool = True,
        fixed_pdf: Any = None,
        fixed_exp: Any = None,
    ) -> Profile:
        """Minimise the exact clipped objective, retaining the best converged start."""
        npdf = kernel.shape[-1] - 1
        fp = np.zeros(npdf) if fixed_pdf is None else np.asarray(fixed_pdf, dtype=float)
        fe = (
            np.zeros(self.n_experimental)
            if fixed_exp is None
            else np.asarray(fixed_exp, dtype=float)
        )
        if (
            fp.shape != (npdf,)
            or fe.shape != (self.n_experimental,)
            or not np.all(np.isfinite(np.r_[fp, fe]))
        ):
            raise ValueError("Invalid fixed nuisance vectors")
        dim = (npdf if pdf_free else 0) + (len(fe) if exp_free else 0)
        fun = self._make_fun(kernel, fp, fe, pdf_free=pdf_free, exp_free=exp_free)

        if dim and not pdf_free:
            impossible, val = self._has_impossible_zero_mean(kernel, fp, fe)
            if impossible:
                return Profile(float(val), fp, fe, 0.0, 1)
        if dim == 0:
            return Profile(
                float(self.values(kernel, jnp.asarray(fp), jnp.asarray(fe))[2]),
                fp,
                fe,
                0.0,
                1,
            )
        zero = np.zeros(dim)
        seeds = [zero if start is None else np.asarray(start, dtype=float)]
        if seeds[0].shape != (dim,) or not np.isfinite(seeds[0]).all():
            raise ValueError("Incorrect nuisance start dimension")
        if multistart:
            rng = np.random.default_rng(1738)
            if np.any(seeds[0]):
                seeds.append(zero)
            seeds.extend([rng.normal(0, 0.22, dim), rng.normal(0, 0.35, dim)])
        if not any(np.isfinite(fun(seed)[0]) for seed in seeds):
            rng = np.random.default_rng(1738)
            directions = np.vstack((np.eye(dim), rng.normal(size=(6, dim))))
            for radius in (1.0, 2.0, 4.0, 8.0, 16.0):
                feasible = [
                    (fun(z)[0], z)
                    for d in directions
                    for z in (radius * d, -radius * d)
                ]
                feasible = sorted(
                    (item for item in feasible if np.isfinite(item[0])),
                    key=lambda item: item[0],
                )
                if feasible:
                    seeds = [z for _, z in feasible[:3]]
                    break
            else:
                raise RuntimeError(
                    "No feasible nuisance start for this parameter point"
                )

        def checked_result(
            x: np.ndarray, success: bool
        ) -> tuple[float, np.ndarray, float] | None:
            score, grad = fun(x)
            if not np.isfinite(score) or not np.isfinite(grad).all():
                return None
            norm = float(np.max(abs(grad)))
            if norm < 2e-5 or not pdf_free or not npdf:
                return (score, x, norm) if success or norm < 2e-5 else None
            face = self._clipping_stationarity(
                kernel, x, npdf, fe, fun, exp_free=exp_free
            )
            if face is None:
                # L-BFGS can stop on relative function change just short of a
                # clipping boundary. Send this seed to the constrained polish.
                return (score, x, norm) if success and norm <= _STATIONARITY_TOL else None
            stationarity = float(np.max(abs(face.residual)))
            if stationarity > _STATIONARITY_TOL:
                return None
            for direction in (face.smooth, face.residual, *face.normals):
                length = np.linalg.norm(direction)
                if length < 1e-12:
                    continue
                step = 1e-6 * max(1.0, float(np.linalg.norm(x))) / length
                for sign in (-1, 1):
                    other = fun(x + sign * step * direction)[0]
                    if other < score - 1e-8:
                        return None
            return score, x, stationarity

        candidates = []
        failed = []
        attempted = len(seeds)
        for seed in seeds:
            if not np.isfinite(fun(seed)[0]):
                continue
            ans = minimize(
                fun,
                seed,
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 3e-14, "gtol": 1e-7, "maxiter": 450, "maxls": 45},
            )
            checked = checked_result(ans.x, ans.success)
            if checked is not None:
                candidates.append(checked)
            elif np.isfinite(fun(ans.x)[0]):
                failed.append(ans.x)

        if multistart and exp_free and candidates:
            all_asym, twosided_asym = self._asymmetric_exp_masks()
            if np.any(all_asym):
                split = npdf if pdf_free else 0
                _, best_x, _ = min(candidates, key=lambda a: a[0])
                masks = [m for m in (twosided_asym, all_asym) if np.any(m)]
                if len(masks) == 2 and np.array_equal(masks[0], masks[1]):
                    masks = masks[:1]
                for idx_m, mask in enumerate(masks):
                    coords = split + np.flatnonzero(mask)
                    reflected = best_x.copy()
                    fallback = -0.7 if idx_m == 0 else 0.7
                    reflected[coords] = np.where(
                        np.abs(best_x[coords]) > 0.05, -best_x[coords], fallback
                    )
                    if not np.isfinite(fun(reflected)[0]):
                        continue
                    attempted += 1
                    ans = minimize(
                        fun,
                        reflected,
                        jac=True,
                        method="L-BFGS-B",
                        options={
                            "ftol": 3e-14,
                            "gtol": 1e-7,
                            "maxiter": 450,
                            "maxls": 45,
                        },
                    )
                    checked = checked_result(ans.x, ans.success)
                    if checked is not None:
                        candidates.append(checked)
                    elif np.isfinite(fun(ans.x)[0]):
                        failed.append(ans.x)

        if failed:
            seed = min(failed, key=lambda point: fun(point)[0])
            if not candidates or fun(seed)[0] < min(row[0] for row in candidates):
                polished = self._polish_face(
                    kernel,
                    seed,
                    npdf,
                    dim,
                    fe,
                    fun,
                    checked_result,
                    pdf_free=pdf_free,
                    exp_free=exp_free,
                )
                if polished is not None:
                    candidates.append(polished)
        if not candidates:
            alt = minimize(
                lambda z: fun(z)[0],
                min([*seeds, *failed], key=lambda z: fun(z)[0]),
                method="Powell",
                options={"maxiter": 60, "ftol": 1e-8},
            )
            ans = minimize(
                fun,
                alt.x,
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 1e-14, "maxls": 55},
            )
            for attempt in (alt, ans):
                checked = checked_result(
                    attempt.x, attempt.success if attempt is ans else False
                )
                if checked is not None:
                    candidates.append(checked)
            if not candidates:
                polished = self._polish_face(
                    kernel,
                    alt.x,
                    npdf,
                    dim,
                    fe,
                    fun,
                    checked_result,
                    pdf_free=pdf_free,
                    exp_free=exp_free,
                )
                if polished is not None:
                    candidates.append(polished)
        if not candidates:
            raise RuntimeError("Nuisance profiling failed at this point")
        score, optimum, stationarity = min(candidates, key=lambda a: a[0])
        split = npdf if pdf_free else 0
        return Profile(
            score,
            optimum[:split].copy() if pdf_free else fp,
            optimum[split:].copy() if exp_free else fe,
            stationarity,
            attempted,
        )

    def scan_profiles(
        self,
        kernel: Callable[..., Array],
        *,
        pdf_free: bool,
        exp_free: bool,
        axes: Sequence[Sequence[float] | np.ndarray] | None = None,
    ) -> Callable[..., Profile]:
        """Cache profiles, sweeping a supplied 1D grid both ways before refinement."""
        grid_axes = (
            [np.asarray(a, dtype=float) for a in axes] if axes is not None else []
        )
        if any(
            a.ndim != 1
            or len(a) < 2
            or not np.all(np.isfinite(a))
            or np.any(np.diff(a) <= 0)
            for a in grid_axes
        ):
            raise ValueError("Profile axes must be finite, strictly increasing grids")
        spans = np.array([a[-1] - a[0] for a in grid_axes])
        fits: dict[tuple[float, ...], Profile] = {}
        anchors: list[Profile] = []
        cached_keys: list[tuple[float, ...]] = []
        scaled_positions = np.empty((128, len(spans)))

        def optimize(
            coordinates: tuple[float, ...],
            k: Array,
            previous: Profile | None = None,
            *,
            thorough: bool = True,
        ) -> Profile:
            start = None
            if previous is not None and np.isfinite(previous.chi2):
                start = self._start_of(previous, pdf_free=pdf_free, exp_free=exp_free)
            try:
                return self.profile(
                    k,
                    pdf_free=pdf_free,
                    exp_free=exp_free,
                    start=start,
                    multistart=thorough,
                )
            except RuntimeError as error:
                # A warm start can end on a clipped-rate face from which no stationary
                # point is certified. Restart from the nominal point with every seed
                # before giving up on this scan coordinate.
                try:
                    return self.profile(
                        k, pdf_free=pdf_free, exp_free=exp_free, multistart=True
                    )
                except RuntimeError:
                    raise RuntimeError(
                        f"Profiling failed at scan coordinates {coordinates}: {error}"
                    ) from error

        def prepare_line(grid: np.ndarray) -> None:
            previous = None
            forward: list[Profile] = []
            for x in grid:
                previous = optimize((float(x),), kernel(float(x)), previous)
                forward.append(previous)
            anchors.extend(forward)
            previous = anchors[-1]
            for i in reversed(range(len(grid) - 1)):
                try:
                    candidate = optimize(
                        (float(grid[i]),),
                        kernel(float(grid[i])),
                        previous,
                        thorough=False,
                    )
                except RuntimeError:
                    previous = anchors[i]
                    continue
                previous = candidate
                if candidate.chi2 < anchors[i].chi2:
                    anchors[i] = candidate
            fits.update(
                {(float(x),): result for x, result in zip(grid, anchors, strict=True)}
            )

        def at(*coordinates: float) -> Profile:
            nonlocal scaled_positions
            if spans.size and len(coordinates) != spans.size:
                raise ValueError("Incorrect number of profile coordinates")
            if coordinates in fits:
                return fits[coordinates]
            varying = pdf_free or exp_free
            if len(grid_axes) == 1 and varying:
                grid = grid_axes[0]
                if not anchors:
                    prepare_line(grid)
                if coordinates in fits:
                    return fits[coordinates]
                (x,) = coordinates
                index = int(np.searchsorted(grid, x))
                indices = sorted(
                    {max(0, index - 1), min(index, len(grid) - 1)},
                    key=lambda i: (abs(x - grid[i]), i),
                )
                k = kernel(x)
                try:
                    best = optimize(coordinates, k, anchors[indices[0]])
                except RuntimeError:
                    if len(indices) < 2:
                        raise
                    best = optimize(coordinates, k, anchors[indices[1]])
                else:
                    if len(indices) == 2:
                        try:
                            alternative = optimize(
                                coordinates, k, anchors[indices[1]], thorough=False
                            )
                        except RuntimeError:
                            alternative = best
                        if alternative.chi2 < best.chi2:
                            best = alternative
            else:
                start = None
                if fits and varying:
                    if spans.size:
                        offset = (
                            scaled_positions[: len(cached_keys)]
                            - np.asarray(coordinates) / spans
                        )
                        nearest = cached_keys[
                            int(np.argmin(np.einsum("ij,ij->i", offset, offset)))
                        ]
                    else:
                        nearest = min(
                            fits,
                            key=lambda p: sum(
                                (a - b) ** 2
                                for a, b in zip(p, coordinates, strict=True)
                            ),
                        )
                    start = fits[nearest]
                best = optimize(coordinates, kernel(*coordinates), start)
                if spans.size and varying:
                    if len(cached_keys) == len(scaled_positions):
                        scaled_positions = np.vstack(
                            (scaled_positions, np.empty_like(scaled_positions))
                        )
                    scaled_positions[len(cached_keys)] = np.asarray(coordinates) / spans
                    cached_keys.append(coordinates)
            fits[coordinates] = best
            return best

        return at

    def scan_profile_line(
        self,
        kernel: Callable[[float], Array],
        bounds: tuple[float, float],
        *,
        points: int = 51,
        confidence: float = 0.95,
        pdf_free: bool = True,
        exp_free: bool = True,
    ) -> tuple[dict[str, Any], Callable[[float], Profile]]:
        """Verify sampled extrema and confidence endpoints with fresh profile starts."""
        grid = np.linspace(*bounds, points)
        at = self.scan_profiles(
            kernel, pdf_free=pdf_free, exp_free=exp_free, axes=(grid,)
        )
        span = bounds[1] - bounds[0]
        extra_seeds: list[np.ndarray] = []

        def start_of(profile: Profile) -> np.ndarray:
            return self._start_of(profile, pdf_free=pdf_free, exp_free=exp_free)

        def try_start(k: Array, start: np.ndarray | None) -> Profile | None:
            try:
                return self.profile(
                    k,
                    pdf_free=pdf_free,
                    exp_free=exp_free,
                    start=start,
                    multistart=start is None,
                )
            except RuntimeError:
                return None

        for attempt in range(4):
            cache: dict[float, Profile] = {}

            def envelope(x: float, cache=cache) -> Profile:
                if x not in cache:
                    best = at(x)
                    if extra_seeds:
                        k = kernel(x)
                        for seed in extra_seeds:
                            other = try_start(k, seed)
                            if other is not None and other.chi2 < best.chi2:
                                best = other
                    cache[x] = best
                return cache[x]

            result = scan_line(
                lambda x: envelope(x).chi2, bounds, points=points, confidence=confidence
            )
            if not pdf_free and not exp_free:
                return result, envelope
            ends = {x for interval in result["intervals"] for x in interval}
            locations = set(ends) | {result["best"]}
            xs, ys = result["x"], result["delta_chi2"]
            for i in range(1, len(xs) - 1):
                a, b, c = ys[i - 1 : i + 2]
                if (
                    a is not None
                    and b is not None
                    and c is not None
                    and (b - a) * (c - b) < 0
                ):
                    locations.add(xs[i])

            new_seeds = []
            repeat_errors, endpoint_errors = [], []
            for x in sorted(locations):
                baseline = envelope(x)
                if not np.isfinite(baseline.chi2):
                    continue
                k = kernel(x)
                incumbent = start_of(baseline)
                repeats = [try_start(k, None), try_start(k, 0.997 * incumbent)]
                for side in (-1.0, 1.0):
                    neighbour = x + side * 0.002 * span
                    if bounds[0] <= neighbour <= bounds[1]:
                        near = try_start(kernel(neighbour), None)
                        if near is not None and np.isfinite(near.chi2):
                            repeats.append(try_start(k, start_of(near)))
                finite = [p for p in repeats if p is not None and np.isfinite(p.chi2)]
                if not finite:
                    raise RuntimeError(
                        f"No independent profile converged at scan coordinate {x}"
                    )
                best_repeat = min(finite, key=lambda p: p.chi2)
                if best_repeat.chi2 < baseline.chi2 - 1e-5:
                    new_seeds.append(start_of(best_repeat))
                repeat_errors.append(min(abs(p.chi2 - baseline.chi2) for p in finite))
                if x in ends and x not in bounds:
                    nearby = (x - 1e-8 * span, x + 1e-8 * span)
                    if all(np.isfinite(envelope(y).chi2) for y in nearby):
                        endpoint_errors.append(
                            abs(
                                baseline.chi2 - result["chi2_min"] - result["threshold"]
                            )
                        )

            if new_seeds:
                extra_seeds.extend(new_seeds)
                continue
            if (
                max(repeat_errors, default=0.0) > 3e-4
                or max(endpoint_errors, default=0.0) > 3e-4
            ):
                raise RuntimeError(
                    "Independent 1D profile checks did not reproduce an extremum or endpoint"
                )
            result["profile_checks"] = {
                "points": len(repeat_errors),
                "additional_branch_passes": attempt,
                "max_repeat_chi2_error": max(repeat_errors, default=0.0),
                "max_endpoint_delta_chi2_error": max(endpoint_errors, default=0.0),
            }
            return result, envelope
        raise RuntimeError(
            "Fresh nuisance starts continued to lower the 1D profile after three repairs"
        )


class CountingModel(_ProfileMixin):
    """A labelled Poisson experiment with relative log-normal systematics."""

    def __init__(
        self,
        labels: list[str],
        observed: Any,
        dy: Any,
        other: Any,
        covariance: Any,
        reference: Any,
        *,
        additive: bool = False,
        backgrounds: Any = None,
        log_response: Any = None,
        nuisance_labels: list[str] | None = None,
    ) -> None:
        self.labels = list(labels)
        n = len(labels)
        arrays = [
            np.asarray(arr, dtype=float) for arr in (observed, dy, other, reference)
        ]
        if any(a.shape != (n,) for a in arrays) or not all(
            np.all(np.isfinite(a)) for a in arrays[:3]
        ):
            raise ValueError("Nonfinite or misaligned bin inputs")
        counts, dy, other, ref = arrays
        bad = ~np.isfinite(ref) | (ref <= 0)
        if np.any(bad):
            raise ValueError(
                f"Undefined clipped SM reference in {np.asarray(labels)[bad].tolist()}"
            )
        if (
            np.any(counts < 0)
            or np.any(dy < 0)
            or np.any(other < 0)
            or np.any(dy + other <= 0)
        ):
            raise ValueError("Invalid counts or component yields")
        backgrounds = (
            other[:, None]
            if backgrounds is None
            else np.asarray(backgrounds, dtype=float)
        )
        if (
            backgrounds.ndim != 2
            or backgrounds.shape[0] != n
            or not np.all(np.isfinite(backgrounds))
            or np.any(backgrounds < 0)
        ):
            raise ValueError("Invalid process yields")
        np.testing.assert_allclose(
            backgrounds.sum(axis=1), other, rtol=1e-12, atol=1e-15
        )
        self.components = jnp.asarray(np.column_stack((dy, backgrounds)))
        if log_response is None:
            factor = self.covariance_factor(covariance, dy + other)
            self.chol = jnp.asarray(factor)
            response = factor[:, None, :]
        else:
            response = np.asarray(log_response, dtype=float)
            if (
                covariance is not None
                or response.ndim != 3
                or response.shape[0] != n
                or response.shape[1] not in (1, self.components.shape[1])
                or not np.all(np.isfinite(response))
            ):
                raise ValueError("Invalid component log-rate response")
        self.response = jnp.asarray(response)
        self.n_experimental = response.shape[2]
        self.nuisance_labels = list(
            labels if nuisance_labels is None else nuisance_labels
        )
        if (
            len(self.nuisance_labels) != self.n_experimental
            or len(set(self.nuisance_labels)) != self.n_experimental
        ):
            raise ValueError("Misaligned or duplicate experimental nuisance labels")
        self.counts, self.dy, self.other, self.reference = map(jnp.asarray, arrays)
        self.additive = additive

    @staticmethod
    def covariance_factor(covariance: Any, total: np.ndarray) -> np.ndarray:
        n = len(total)
        cov = np.asarray(covariance, dtype=float)
        if (
            cov.shape != (n, n)
            or not np.all(np.isfinite(cov))
            or not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-15)
        ):
            raise ValueError("Invalid yield covariance")
        relative = cov / np.outer(total, total)
        if np.any(relative <= -1):
            raise ValueError("Undefined elementwise covariance logarithm")
        sigma = np.log1p(relative)
        try:
            factor = np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError:
            eig, axes = np.linalg.eigh(sigma)
            tol = np.finfo(float).eps * n * np.max(np.abs(eig))
            if eig.min() < -tol:
                raise ValueError("Indefinite log-normal covariance") from None
            factor = axes * np.sqrt(np.maximum(eig, 0))
        return factor

    @classmethod
    def combine(
        cls, blocks: list[CountingModel], names: tuple[str, ...]
    ) -> CountingModel:
        """Stack independent experiments, sharing the PDF coordinates in the kernel."""
        if len(blocks) == 1:
            return blocks[0]
        n = sum(len(b.labels) for b in blocks)
        p = max(b.components.shape[1] for b in blocks)
        d = sum(b.n_experimental for b in blocks)
        parts = np.zeros((n, p))
        responses = np.zeros((n, p, d))
        bin_labels: list[str] = []
        nuisance_labels: list[str] = []
        i = j = 0
        for name, block in zip(names, blocks, strict=True):
            nb, nc = block.components.shape
            bins, modes = slice(i, i + nb), slice(j, j + block.n_experimental)
            parts[bins, :nc] = block.components
            responses[bins, :nc, modes] = block.response
            bin_labels.extend(f"{name}/{label}" for label in block.labels)
            nuisance_labels.extend(f"{name}/{label}" for label in block.nuisance_labels)
            i, j = bins.stop, modes.stop
        return cls(
            bin_labels,
            np.concatenate([b.counts for b in blocks]),
            parts[:, 0],
            parts[:, 1:].sum(axis=1),
            None,
            np.concatenate([b.reference for b in blocks]),
            backgrounds=parts[:, 1:],
            log_response=responses,
            nuisance_labels=nuisance_labels,
            additive=blocks[0].additive,
        )

    def block_values(self, raw: Array, experimental: Array) -> tuple[Array, Array]:
        mu = expected(
            raw,
            self.reference,
            self.components,
            self.response @ experimental,
            self.additive,
        )
        return mu, poisson_deviance(self.counts, mu).sum()

    def values(
        self, kernel: Array, pdf: Array, experimental: Array
    ) -> tuple[Array, Array, Array]:
        raw = signed_xsec(kernel, pdf)
        mu, data_term = self.block_values(raw, experimental)
        return raw, mu, data_term + pdf @ pdf + experimental @ experimental

    def invalid_mask(self, mu: Array) -> np.ndarray:
        x = np.asarray(mu)
        n = np.asarray(self.counts)
        return (~np.isfinite(x)) | (x < 0) | ((x == 0) & (n > 0))

    def _make_fun(
        self,
        kernel: Array,
        fp: np.ndarray,
        fe: np.ndarray,
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> Callable[..., tuple[float, np.ndarray]]:
        kwargs = {"pdf_free": pdf_free, "exp_free": exp_free, "additive": self.additive}
        fixed = (
            self.reference,
            self.components,
            self.counts,
            self.response,
            jnp.asarray(fp),
            jnp.asarray(fe),
        )

        def fun(
            x: np.ndarray, selected_kernel: Array = kernel
        ) -> tuple[float, np.ndarray]:
            val, grad = _value_grad(jnp.asarray(x), selected_kernel, *fixed, **kwargs)
            return float(val), np.asarray(grad, dtype=float)

        return fun

    def _has_impossible_zero_mean(
        self, kernel: Array, fp: np.ndarray, fe: np.ndarray
    ) -> tuple[bool, float]:
        if self.additive:
            return False, 0.0
        _, mu, v = self.values(kernel, jnp.asarray(fp), jnp.asarray(fe))
        return bool(jnp.any((mu == 0) & (self.counts > 0))), float(v)

    def _face_weights(
        self,
        kernel: Array,
        x: np.ndarray,
        npdf: int,
        fe: np.ndarray,
        *,
        exp_free: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        u = np.r_[1.0, x[:npdf]]
        matrices = np.asarray(kernel)
        ref = np.asarray(self.reference)
        raw = np.einsum("a,iab,b->i", u, matrices, u)
        active = (np.asarray(self.counts) == 0) & (abs(raw) < 1e-9 * ref)
        if not np.any(active):
            return active, np.zeros(0, dtype=float)
        exp = x[npdf:] if exp_free else fe
        scale = 2 * np.asarray(self.dy)[active] / ref[active]
        if not self.additive:
            shifts = np.asarray(self.response)[active, 0, :] @ exp
            scale = scale * np.exp(shifts)
        return active, scale

    def _polish_face(
        self,
        kernel: Array,
        seed: np.ndarray,
        npdf: int,
        dim: int,
        fe: np.ndarray,
        fun: Callable[..., tuple[float, np.ndarray]],
        checked_result: Callable[
            [np.ndarray, bool], tuple[float, np.ndarray, float] | None
        ],
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> tuple[float, np.ndarray, float] | None:
        if not pdf_free or not npdf:
            return None
        matrices = np.asarray(kernel)
        ref = np.asarray(self.reference)
        u = np.r_[1.0, seed[:npdf]]
        raw = np.einsum("a,iab,b->i", u, matrices, u)
        derivative = np.linalg.norm(2 * (matrices[:, 1:, :] @ u), axis=1)
        scales = np.maximum(ref, derivative)
        nearby = (
            (np.asarray(self.counts) == 0)
            & (np.asarray(self.dy) > 0)
            & (abs(raw) < 0.15 * scales)
        )
        if not np.any(nearby):
            return None
        forms = matrices[nearby] / scales[nearby, None, None]
        weights = 2 * np.asarray(self.dy)[nearby] * scales[nearby] / ref[nearby]
        shifts = np.asarray(self.response)[nearby, 0, :]
        masked = jnp.asarray(np.where(nearby[:, None, None], 0.0, matrices))
        eye = np.eye(len(forms))

        def faces(x: np.ndarray) -> np.ndarray:
            v = np.r_[1.0, x[:npdf]]
            return np.einsum("a,iab,b->i", v, forms, v)

        def normals(x: np.ndarray) -> np.ndarray:
            return 2 * (forms[:, 1:, :] @ np.r_[1.0, x[:npdf]])

        def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
            x, t = v[:dim], v[dim:]
            score, grad = fun(x, masked)
            factors = (
                weights
                if self.additive
                else weights * np.exp(shifts @ (x[npdf:] if exp_free else fe))
            )
            if not self.additive and exp_free:
                grad = grad.copy()
                grad[npdf:] += (factors * t) @ shifts
            return score + float(factors @ t), np.r_[grad, factors]

        def constraints(v: np.ndarray) -> np.ndarray:
            return v[dim:] - faces(v)

        def jac_constraint(v: np.ndarray) -> np.ndarray:
            jac = np.zeros((len(forms), dim + len(forms)))
            jac[:, :npdf] = -normals(v)
            jac[:, dim:] = eye
            return jac

        constrained = minimize(
            objective,
            np.r_[seed, np.maximum(0.0, faces(seed))],
            jac=True,
            method="SLSQP",
            bounds=[(None, None)] * dim + [(0.0, None)] * len(forms),
            constraints=[{"type": "ineq", "fun": constraints, "jac": jac_constraint}],
            options={"ftol": 2e-12, "maxiter": 160},
        )
        point = constrained.x[:dim].copy()
        for _ in range(2):
            f = faces(point)
            active = (abs(f) < 1e-8) & (constrained.x[dim:] < 1e-8)
            if not np.any(active):
                break
            point[:npdf] -= np.linalg.lstsq(
                normals(point)[active], f[active], rcond=None
            )[0]
        checked = checked_result(point, constrained.success)
        if checked is not None:
            return checked
        smooth_fit = minimize(
            fun,
            point,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 3e-14, "gtol": 1e-7, "maxiter": 450, "maxls": 55},
        )
        return checked_result(smooth_fit.x, smooth_fit.success)


class GaussianModel(_ProfileMixin):
    """Unfolded cross-section Gaussian likelihood with named nuisance responses."""

    def __init__(
        self,
        labels: list[str],
        observed: Any,
        sm_prediction: Any,
        stat_covariance: Any,
        reference: Any,
        response_up: Any,
        *,
        response_down: Any = None,
        nuisance_labels: list[str] | None = None,
        mode: Literal["multiplicative", "relative_linear", "additive"] = "multiplicative",
        dy_prediction: Any = None,
        absolute_response: Any = None,
        absolute_labels: list[str] | None = None,
    ) -> None:
        self.labels = list(labels)
        n = len(labels)
        obs, sm, ref = (
            np.asarray(arr, dtype=float) for arr in (observed, sm_prediction, reference)
        )
        if (
            obs.shape != (n,)
            or sm.shape != (n,)
            or ref.shape != (n,)
            or not np.all(np.isfinite(obs))
            or not np.all(np.isfinite(sm))
            or np.any(sm <= 0)
        ):
            raise ValueError("Invalid unfolded measurement or SM prediction inputs")
        bad = ~np.isfinite(ref) | (ref <= 0)
        if np.any(bad):
            raise ValueError(
                f"Undefined clipped SM reference in {np.asarray(labels)[bad].tolist()}"
            )
        cov = np.asarray(stat_covariance, dtype=float)
        if (
            cov.shape != (n, n)
            or not np.all(np.isfinite(cov))
            or not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-15)
        ):
            raise ValueError("Invalid statistical covariance matrix")
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Statistical covariance matrix must be positive definite") from exc

        r_up = np.asarray(response_up, dtype=float)
        if r_up.ndim != 2 or r_up.shape[0] != n or not np.all(np.isfinite(r_up)):
            raise ValueError("Invalid nuisance response_up matrix")
        r_down = -r_up if response_down is None else np.asarray(response_down, dtype=float)
        if r_down.shape != r_up.shape or not np.all(np.isfinite(r_down)):
            raise ValueError("Invalid nuisance response_down matrix")
        if mode not in ("multiplicative", "relative_linear", "additive"):
            raise ValueError(f"Unknown Gaussian response mode {mode!r}")
        if mode == "multiplicative":
            if np.any(r_up <= -1.0) or np.any(r_down <= -1.0):
                raise ValueError(
                    "Multiplicative log-normal response requires relative shifts > -1"
                )
            eff_up = np.log1p(r_up)
            eff_down = np.log1p(r_down)
        else:
            eff_up = r_up
            eff_down = r_down

        self.observed = jnp.asarray(obs)
        self.sm_prediction = jnp.asarray(sm)
        self.stat_covariance = jnp.asarray(cov)
        self.chol = jnp.asarray(chol)
        self.inv_chol = jnp.asarray(np.linalg.inv(chol))
        self.reference = jnp.asarray(ref)
        self.response_up = jnp.asarray(r_up)
        self.response_down = jnp.asarray(r_down)
        sym_arr = 0.5 * (eff_up - eff_down)
        asym_arr = 0.5 * (eff_up + eff_down)
        self.sym = jnp.asarray(sym_arr)
        self.asym = jnp.asarray(asym_arr)
        self._all_asym_mask = np.max(np.abs(asym_arr), axis=0) > 0.1 * np.maximum(
            np.max(np.abs(sym_arr), axis=0), 1e-12
        )
        self._twosided_asym_mask = self._all_asym_mask & np.any(
            (r_up != 0.0) & (r_down != 0.0), axis=0
        )
        self.mode: Literal["multiplicative", "relative_linear", "additive"] = mode
        # Optional composition: only `dy` is rescaled by R, the residual (non-DY) SM is fixed.
        self.dy: Array | None = None
        self.residual: Array | None = None
        if dy_prediction is not None:
            dy = np.asarray(dy_prediction, dtype=float)
            residual = sm - dy
            if dy.shape != (n,) or not np.all(np.isfinite(dy)) or np.any(dy <= 0):
                raise ValueError("Invalid Drell-Yan component of the SM prediction")
            if np.any(residual < -1e-12 * sm):
                raise ValueError("Drell-Yan component exceeds the SM prediction")
            self.dy = jnp.asarray(dy)
            self.residual = jnp.asarray(np.maximum(residual, 0.0))
        # Optional additive responses in cross-section units (standard-normal nuisances).
        self.absolute: Array | None = None
        n_abs = 0
        if absolute_response is not None:
            ab = np.asarray(absolute_response, dtype=float)
            if ab.ndim != 2 or ab.shape[0] != n or not np.all(np.isfinite(ab)):
                raise ValueError("Invalid absolute response matrix")
            self.absolute = jnp.asarray(ab)
            n_abs = ab.shape[1]
            self._all_asym_mask = np.r_[self._all_asym_mask, np.zeros(n_abs, bool)]
            self._twosided_asym_mask = np.r_[self._twosided_asym_mask, np.zeros(n_abs, bool)]
        self.n_experimental = r_up.shape[1] + n_abs
        if nuisance_labels is None:
            nuisance_labels = [f"nuisance_{i}" for i in range(r_up.shape[1])]
        if n_abs:
            nuisance_labels = list(nuisance_labels) + list(
                [f"absolute_{i}" for i in range(n_abs)] if absolute_labels is None else absolute_labels
            )
        self.nuisance_labels = list(nuisance_labels)
        if (
            len(self.nuisance_labels) != self.n_experimental
            or len(set(self.nuisance_labels)) != self.n_experimental
        ):
            raise ValueError("Misaligned or duplicate experimental nuisance labels")

    def _asymmetric_exp_masks(self) -> tuple[np.ndarray, np.ndarray]:
        return self._all_asym_mask, self._twosided_asym_mask

    def block_values(self, raw: Array, experimental: Array) -> tuple[Array, Array]:
        mu = gaussian_expected(
            raw,
            self.reference,
            self.sm_prediction,
            self.sym,
            self.asym,
            experimental,
            self.mode,
            self.dy,
            self.residual,
            self.absolute,
        )
        return mu, gaussian_chi2(self.observed, mu, self.inv_chol)

    def values(
        self, kernel: Array, pdf: Array, experimental: Array
    ) -> tuple[Array, Array, Array]:
        raw = signed_xsec(kernel, pdf)
        mu, data_term = self.block_values(raw, experimental)
        return raw, mu, data_term + pdf @ pdf + experimental @ experimental

    def invalid_mask(self, mu: Array) -> np.ndarray:
        x = np.asarray(mu)
        return (~np.isfinite(x)) | (x < 0)

    def _make_fun(
        self,
        kernel: Array,
        fp: np.ndarray,
        fe: np.ndarray,
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> Callable[..., tuple[float, np.ndarray]]:
        kwargs = {"pdf_free": pdf_free, "exp_free": exp_free, "mode": self.mode}
        fixed = (
            self.reference,
            self.sm_prediction,
            self.observed,
            self.inv_chol,
            self.sym,
            self.asym,
            self.dy,
            self.residual,
            self.absolute,
            jnp.asarray(fp),
            jnp.asarray(fe),
        )

        def fun(
            x: np.ndarray, selected_kernel: Array = kernel
        ) -> tuple[float, np.ndarray]:
            val, grad = _gauss_value_grad(
                jnp.asarray(x), selected_kernel, *fixed, **kwargs
            )
            return float(val), np.asarray(grad, dtype=float)

        return fun


class JointModel(_ProfileMixin):
    """Combine independent Poisson and Gaussian likelihood blocks on one shared PDF."""

    def __init__(
        self,
        blocks: Sequence[CountingModel | GaussianModel],
        names: Sequence[str],
    ) -> None:
        self.blocks = tuple(blocks)
        self.names = tuple(names)
        self.labels = [
            f"{name}/{label}"
            for name, block in zip(self.names, self.blocks, strict=True)
            for label in block.labels
        ]
        self.nuisance_labels = [
            f"{name}/{label}"
            for name, block in zip(self.names, self.blocks, strict=True)
            for label in block.nuisance_labels
        ]
        self.n_experimental = sum(b.n_experimental for b in self.blocks)
        self.reference = jnp.concatenate([b.reference for b in self.blocks])

        self._bin_slices: list[slice] = []
        self._exp_slices: list[slice] = []
        bi = ei = 0
        for b in self.blocks:
            nb = len(b.labels)
            ne = b.n_experimental
            self._bin_slices.append(slice(bi, bi + nb))
            self._exp_slices.append(slice(ei, ei + ne))
            bi += nb
            ei += ne

        self._jit_cache: dict[tuple[bool, bool], Any] = {}

    def _asymmetric_exp_masks(self) -> tuple[np.ndarray, np.ndarray]:
        pairs = [b._asymmetric_exp_masks() for b in self.blocks]
        return (
            np.concatenate([p[0] for p in pairs]),
            np.concatenate([p[1] for p in pairs]),
        )

    def values(
        self, kernel: Array, pdf: Array, experimental: Array
    ) -> tuple[Array, Array, Array]:
        raw = signed_xsec(kernel, pdf)
        mus = []
        total_data = jnp.asarray(0.0, dtype=jnp.float64)
        for block, bs, es in zip(
            self.blocks, self._bin_slices, self._exp_slices, strict=True
        ):
            mu_b, chi2_b = block.block_values(raw[bs], experimental[es])
            mus.append(mu_b)
            total_data = total_data + chi2_b
        mu = jnp.concatenate(mus)
        return raw, mu, total_data + pdf @ pdf + experimental @ experimental

    def invalid_mask(self, mu: Array) -> np.ndarray:
        return np.concatenate(
            [
                block.invalid_mask(mu[bs])
                for block, bs in zip(self.blocks, self._bin_slices, strict=True)
            ]
        )

    def _get_val_grad(self, pdf_free: bool, exp_free: bool) -> Any:
        key = (pdf_free, exp_free)
        if key not in self._jit_cache:

            def obj(z: Array, k: Array, fp: Array, fe: Array) -> Array:
                dim = len(fp) if pdf_free else 0
                pdf = z[:dim] if pdf_free else fp
                exp = z[dim:] if exp_free else fe
                return self.values(k, pdf, exp)[2]

            self._jit_cache[key] = jax.jit(jax.value_and_grad(obj))
        return self._jit_cache[key]

    def _make_fun(
        self,
        kernel: Array,
        fp: np.ndarray,
        fe: np.ndarray,
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> Callable[..., tuple[float, np.ndarray]]:
        vg = self._get_val_grad(pdf_free, exp_free)
        fp_j, fe_j = jnp.asarray(fp), jnp.asarray(fe)

        def fun(
            x: np.ndarray, selected_kernel: Array = kernel
        ) -> tuple[float, np.ndarray]:
            val, grad = vg(jnp.asarray(x), selected_kernel, fp_j, fe_j)
            return float(val), np.asarray(grad, dtype=float)

        return fun

    def _has_impossible_zero_mean(
        self, kernel: Array, fp: np.ndarray, fe: np.ndarray
    ) -> tuple[bool, float]:
        raw = signed_xsec(kernel, jnp.asarray(fp))
        for block, bs, es in zip(
            self.blocks, self._bin_slices, self._exp_slices, strict=True
        ):
            if isinstance(block, CountingModel) and not block.additive:
                mu_b, _ = block.block_values(raw[bs], jnp.asarray(fe[es]))
                if bool(jnp.any((mu_b == 0) & (block.counts > 0))):
                    return True, float(
                        self.values(kernel, jnp.asarray(fp), jnp.asarray(fe))[2]
                    )
        return False, 0.0

    def _face_weights(
        self,
        kernel: Array,
        x: np.ndarray,
        npdf: int,
        fe: np.ndarray,
        *,
        exp_free: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        active = np.zeros(len(self.labels), dtype=bool)
        scales_list = []
        exp = x[npdf:] if exp_free else fe
        for block, bs, es in zip(
            self.blocks, self._bin_slices, self._exp_slices, strict=True
        ):
            if isinstance(block, CountingModel):
                sub_x = np.r_[x[:npdf], exp[es]] if exp_free else x[:npdf]
                sub_act, sub_scale = block._face_weights(
                    kernel[bs], sub_x, npdf, fe[es], exp_free=exp_free
                )
                active[bs] = sub_act
                if len(sub_scale):
                    scales_list.append(sub_scale)
        return active, (
            np.concatenate(scales_list) if scales_list else np.zeros(0, dtype=float)
        )

    def _polish_face(
        self,
        kernel: Array,
        seed: np.ndarray,
        npdf: int,
        dim: int,
        fe: np.ndarray,
        fun: Callable[..., tuple[float, np.ndarray]],
        checked_result: Callable[
            [np.ndarray, bool], tuple[float, np.ndarray, float] | None
        ],
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> tuple[float, np.ndarray, float] | None:
        if not pdf_free or not npdf:
            return None
        matrices = np.asarray(kernel)
        ref = np.asarray(self.reference)
        u = np.r_[1.0, seed[:npdf]]
        raw = np.einsum("a,iab,b->i", u, matrices, u)
        derivative = np.linalg.norm(2 * (matrices[:, 1:, :] @ u), axis=1)
        scales = np.maximum(ref, derivative)

        # Collect nearby empty Poisson bins across all counting blocks.
        nearby = np.zeros(len(self.labels), dtype=bool)
        dy_full = np.zeros(len(self.labels), dtype=float)
        shifts_full = np.zeros((len(self.labels), self.n_experimental), dtype=float)
        additive_flags = np.zeros(len(self.labels), dtype=bool)
        for block, bs, es in zip(
            self.blocks, self._bin_slices, self._exp_slices, strict=True
        ):
            if isinstance(block, CountingModel):
                c_zero = np.asarray(block.counts) == 0
                dy_b = np.asarray(block.dy)
                nearby[bs] = c_zero & (dy_b > 0) & (abs(raw[bs]) < 0.15 * scales[bs])
                dy_full[bs] = dy_b
                shifts_full[bs, es] = np.asarray(block.response)[:, 0, :]
                additive_flags[bs] = block.additive
        if not np.any(nearby):
            return None
        forms = matrices[nearby] / scales[nearby, None, None]
        weights = 2 * dy_full[nearby] * scales[nearby] / ref[nearby]
        shifts = shifts_full[nearby]
        is_add = additive_flags[nearby]
        masked = jnp.asarray(np.where(nearby[:, None, None], 0.0, matrices))
        eye = np.eye(len(forms))

        def faces(x: np.ndarray) -> np.ndarray:
            v = np.r_[1.0, x[:npdf]]
            return np.einsum("a,iab,b->i", v, forms, v)

        def normals(x: np.ndarray) -> np.ndarray:
            return 2 * (forms[:, 1:, :] @ np.r_[1.0, x[:npdf]])

        def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
            x, t = v[:dim], v[dim:]
            score, grad = fun(x, masked)
            exp = x[npdf:] if exp_free else fe
            mult = np.where(is_add, 1.0, np.exp(shifts @ exp))
            factors = weights * mult
            if exp_free:
                grad = grad.copy()
                grad[npdf:] += (np.where(is_add, 0.0, factors) * t) @ shifts
            return score + float(factors @ t), np.r_[grad, factors]

        def constraints(v: np.ndarray) -> np.ndarray:
            return v[dim:] - faces(v)

        def jac_constraint(v: np.ndarray) -> np.ndarray:
            jac = np.zeros((len(forms), dim + len(forms)))
            jac[:, :npdf] = -normals(v)
            jac[:, dim:] = eye
            return jac

        constrained = minimize(
            objective,
            np.r_[seed, np.maximum(0.0, faces(seed))],
            jac=True,
            method="SLSQP",
            bounds=[(None, None)] * dim + [(0.0, None)] * len(forms),
            constraints=[{"type": "ineq", "fun": constraints, "jac": jac_constraint}],
            options={"ftol": 2e-12, "maxiter": 160},
        )
        point = constrained.x[:dim].copy()
        for _ in range(2):
            f = faces(point)
            active = (abs(f) < 1e-8) & (constrained.x[dim:] < 1e-8)
            if not np.any(active):
                break
            point[:npdf] -= np.linalg.lstsq(
                normals(point)[active], f[active], rcond=None
            )[0]
        checked = checked_result(point, constrained.success)
        if checked is not None:
            return checked
        smooth_fit = minimize(
            fun,
            point,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 3e-14, "gtol": 1e-7, "maxiter": 450, "maxls": 55},
        )
        return checked_result(smooth_fit.x, smooth_fit.success)


class CKMProfileModel(_ProfileMixin):
    """Fit floating CKM parameters around the nuisance fit of a model.

    The CKM parameters change the kernels themselves, so they are fitted in an outer
    minimisation: each step evaluates the kernels at trial CKM values and profiles the PDF
    and experimental nuisances with the wrapped model. Here a "kernel" is a function of the
    CKM shifts z, in units of the mean standard deviation of each parameter, that returns
    the kernels of the wrapped model. The gradient of the profiled χ² uses the envelope
    theorem. On a clipping boundary, the same bin slopes must satisfy stationarity in
    the nuisance coordinates and enter the CKM derivative.
    """

    def __init__(
        self,
        model: _ProfileMixin,
        sigma: np.ndarray,
        *,
        pdf_free: bool,
        exp_free: bool,
    ) -> None:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.ndim != 2 or sigma.shape[1] != 2 or not len(sigma):
            raise ValueError("Give (minus, plus) standard deviations per CKM parameter")
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError("CKM standard deviations must be finite and positive")
        self.model = model
        self.pdf_free, self.exp_free = pdf_free, exp_free
        self.scale = sigma.mean(axis=1)
        self._ratio = self.scale[:, None] / sigma
        self.n_ckm = len(sigma)
        self.labels = model.labels
        self.nuisance_labels = model.nuisance_labels
        self.n_experimental = model.n_experimental
        self.reference = model.reference

    def penalty(self, z: Any) -> tuple[float, np.ndarray]:
        """Gaussian prior, with its own width on each side of the central value."""
        z = np.asarray(z, dtype=float)
        pull = z * np.where(z < 0, self._ratio[:, 0], self._ratio[:, 1])
        slope = 2 * pull * np.where(z < 0, self._ratio[:, 0], self._ratio[:, 1])
        return float(pull @ pull), slope

    def values(
        self, kernel: Array, pdf: Array, experimental: Array
    ) -> tuple[Array, Array, Array]:
        return self.model.values(kernel, pdf, experimental)

    def invalid_mask(self, mu: Array) -> np.ndarray:
        return self.model.invalid_mask(mu)

    def _start_of(
        self, profile: Profile, *, pdf_free: bool, exp_free: bool
    ) -> np.ndarray:
        return np.r_[
            profile.pdf if self.pdf_free else [],
            profile.experimental if self.exp_free else [],
            profile.ckm,
        ]

    def _data_gradient(self, kernel: Any, z: np.ndarray, k: Array, fit: Profile) -> Array:
        """CKM derivative of the nuisance-profiled data term, excluding the CKM prior."""
        pdf, exp = jnp.asarray(fit.pdf), jnp.asarray(fit.experimental)
        slopes = None
        if self.pdf_free and len(fit.pdf):
            flags = {"pdf_free": True, "exp_free": self.exp_free}
            x = self.model._start_of(fit, **flags)
            fun = self.model._make_fun(k, fit.pdf, fit.experimental, **flags)
            face = self.model._clipping_stationarity(
                k, x, len(fit.pdf), fit.experimental, fun, exp_free=self.exp_free
            )
            if face is not None:
                slopes = jnp.asarray(face.slopes)

        if hasattr(kernel, "profile_gradient"):
            return kernel.profile_gradient(z, pdf, exp, slopes)
        if not hasattr(kernel, "gradient"):
            return jax.grad(lambda v: self.model._ckm_objective(kernel(v), pdf, exp, slopes))(
                jnp.asarray(z, dtype=jnp.float64)
            )
        if slopes is None:
            return kernel.gradient(z, pdf, exp)

        # A custom kernel with a fixed-nuisance gradient may be opaque to JAX.
        # Contract its kernel differences with the resolved likelihood derivative.
        cotangent = jax.grad(self.model._ckm_objective)(k, pdf, exp, slopes)
        steps = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(z))
        gradient = []
        for offset, step in zip(np.diag(steps), steps, strict=True):
            change = kernel(z + offset) - kernel(z - offset)
            gradient.append(jnp.vdot(cotangent, change) / (2 * step))
        return jnp.asarray(gradient)

    def profile(
        self,
        kernel: Any,
        *,
        pdf_free: bool = True,
        exp_free: bool = True,
        start: np.ndarray | None = None,
        multistart: bool = True,
        fixed_pdf: Any = None,
        fixed_exp: Any = None,
    ) -> Profile:
        """Minimise over the CKM shifts and the nuisances selected at construction.

        The pdf_free and exp_free arguments are ignored: the scan routines pass them, and
        this object always fits what it was built for.
        """
        n = self.n_ckm
        z0, inner_start = np.zeros(n), None
        if start is not None:
            start = np.asarray(start, dtype=float)
            if start.ndim != 1 or len(start) < n or not np.isfinite(start).all():
                raise ValueError("Incorrect nuisance start dimension")
            z0 = start[len(start) - n :].copy()
            inner_start = start[: len(start) - n] if len(start) > n else None
        flags = {"pdf_free": self.pdf_free, "exp_free": self.exp_free}
        fixed = {"fixed_pdf": fixed_pdf, "fixed_exp": fixed_exp}
        inner_free = self.pdf_free or self.exp_free
        evaluated: dict[bytes, tuple[float, np.ndarray, Profile, np.ndarray]] = {}
        latest: list[Profile] = []

        def inner(k: Array) -> Profile:
            if not inner_free:
                return self.model.profile(k, **flags, **fixed)
            warm = (
                self.model._start_of(latest[-1], **flags) if latest else inner_start
            )
            try:
                return self.model.profile(
                    k,
                    start=warm,
                    multistart=multistart and not latest,
                    **flags,
                    **fixed,
                )
            except RuntimeError:
                return self.model.profile(k, multistart=True, **flags, **fixed)

        def fun(z: np.ndarray) -> tuple[float, np.ndarray]:
            key = np.asarray(z, dtype=float).tobytes()
            if key not in evaluated:
                k = kernel(jnp.asarray(z))
                fit = inner(k)
                prior, slope = self.penalty(z)
                if np.isfinite(fit.chi2):
                    latest.append(fit)
                    data = self._data_gradient(kernel, z, k, fit)
                    grad = np.asarray(data, dtype=float) + slope
                    value = fit.chi2 + prior
                else:
                    grad, value = np.zeros(n), np.inf
                evaluated[key] = (value, grad, fit, np.array(z, dtype=float))
            return evaluated[key][:2]

        if not np.isfinite(fun(z0)[0]) and np.any(z0):
            z0 = np.zeros(n)
        if np.isfinite(fun(z0)[0]):
            # In these units the prior alone has Hessian 2: start from its inverse.
            minimize(
                fun,
                z0,
                jac=True,
                method="BFGS",
                options={"gtol": 1e-5, "maxiter": 30, "hess_inv0": 0.5 * np.eye(n)},
            )
        value, grad, fit, z = min(evaluated.values(), key=lambda row: row[0])
        if not np.isfinite(value):
            return Profile(np.inf, fit.pdf, fit.experimental, 0.0, fit.starts, z)
        ckm_norm = float(np.max(abs(grad)))
        if not np.isfinite(ckm_norm) or ckm_norm > 1e-4:
            raise RuntimeError("The fit of the CKM parameters did not converge")
        norm = max(float(fit.gradient_norm), ckm_norm)
        return Profile(value, fit.pdf, fit.experimental, norm, fit.starts, z)


def combine_models(
    blocks: list[CountingModel | GaussianModel], names: tuple[str, ...]
) -> CountingModel | GaussianModel | JointModel:
    """Combine independent dataset blocks on one shared PDF vector."""
    if len(blocks) == 1:
        return blocks[0]
    if all(isinstance(b, CountingModel) for b in blocks):
        return CountingModel.combine(blocks, names)  # type: ignore[arg-type]
    return JointModel(blocks, names)
