"""Final-bin DY rates in fb and their dimensionless rescaling factors."""

import jax
import jax.numpy as jnp
from jax import Array


def final_dy(raw: Array) -> Array:
    """Apply final-bin clipping after summing the selected EFT terms, in fb.

    Nonfinite inputs propagate as NaN. At the kink JAX uses derivative zero.
    """
    raw = jnp.asarray(raw, dtype=jnp.float64)
    return jnp.where(jnp.isfinite(raw), jax.nn.relu(raw), jnp.nan)


def dy_ratio(raw: Array, reference: Array) -> Array:
    """Return P(raw)/P(reference). An undefined reference gives NaN under JIT."""
    den = final_dy(reference)
    return final_dy(raw) / jnp.where(den > 0, den, jnp.nan)
