"""GaussianModel with a Drell-Yan/residual split and additive responses in cross-section units."""

import jax.numpy as jnp
import numpy as np
import pytest
from dysmeft.statistics import GaussianModel


def _kernel(raw):
    """Diagonal PDF kernel (bins, 3, 3) whose central value is `raw`; two PDF directions."""
    k = np.zeros((len(raw), 3, 3))
    k[:, 0, 0] = raw
    k[:, 1, 1] = 0.01 * raw
    k[:, 2, 2] = 0.02 * raw
    return jnp.asarray(k)


def _model(**kw):
    sm = np.array([10.0, 4.0, 1.0])
    rng = np.random.default_rng(3)
    a = rng.normal(size=(3, 3))
    stat = np.diag([0.5, 0.3, 0.2]) ** 2
    defaults = {
        "labels": ["a", "b", "c"],
        "observed": sm * np.array([1.1, 0.9, 1.3]),
        "sm_prediction": sm,
        "stat_covariance": stat,
        "reference": np.array([2.0, 1.0, 0.5]),
        "response_up": np.zeros((3, 0)),
        "mode": "multiplicative",
    }
    defaults.update(kw)
    return GaussianModel(**defaults), sm, stat, a


def test_dy_residual_composition_is_exact():
    dy = np.array([6.0, 3.6, 0.2])  # 60%, 90% and 20% Drell-Yan
    model, sm, _, _ = _model(dy_prediction=dy)
    ref = np.asarray(model.reference)
    for ratio in (1.0, 2.5, 0.3, 0.0):
        mu, _ = model.block_values(jnp.asarray(ratio * ref), jnp.zeros(0))
        np.testing.assert_allclose(np.asarray(mu), sm + dy * (ratio - 1.0), rtol=1e-14, atol=1e-14)


def test_without_components_whole_sm_is_rescaled():
    model, sm, _, _ = _model()
    ref = np.asarray(model.reference)
    mu, _ = model.block_values(jnp.asarray(1.7 * ref), jnp.zeros(0))
    np.testing.assert_allclose(np.asarray(mu), 1.7 * sm, rtol=1e-15)


def test_relative_response_acts_on_residual_too():
    dy = np.array([6.0, 3.6, 0.2])
    model, sm, _, _ = _model(dy_prediction=dy, response_up=np.full((3, 1), 0.02), mode="relative_linear")
    ref = np.asarray(model.reference)
    mu, _ = model.block_values(jnp.asarray(2.0 * ref), jnp.asarray([1.0]))
    np.testing.assert_allclose(np.asarray(mu), (sm + dy) * 1.02, rtol=1e-14)


@pytest.mark.parametrize("ratio", [1.0, 1.8])
def test_profiling_absolute_modes_reproduces_full_covariance(ratio):
    dy = np.array([6.0, 3.6, 0.2])
    model, sm, stat, a = _model(dy_prediction=dy, absolute_response=None)
    _, _, _, a = _model()
    model = GaussianModel(
        ["a", "b", "c"], model.observed, sm, stat, model.reference, np.zeros((3, 0)),
        dy_prediction=dy, absolute_response=a, absolute_labels=["m1", "m2", "m3"],
    )
    assert model.nuisance_labels == ["m1", "m2", "m3"] and model.n_experimental == 3
    kernel = _kernel(ratio * np.asarray(model.reference))
    best = model.profile(kernel, pdf_free=False, exp_free=True)
    mu0 = sm + dy * (ratio - 1.0)
    r = np.asarray(model.observed) - mu0
    expected = r @ np.linalg.solve(stat + a @ a.T, r)
    assert best.chi2 == pytest.approx(expected, rel=1e-8, abs=1e-9)
