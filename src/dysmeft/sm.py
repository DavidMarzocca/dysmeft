"""Reference electroweak inputs and the complex CKM matrix."""

import math
from importlib.resources import files
from typing import NamedTuple

import jax.numpy as jnp
import yaml
from jax import Array

from .rates import dy_ratio


class CKMInputs(NamedTuple):
    """PDG angle sines and CP phase in radians."""

    s12: float
    s13: float
    s23: float
    delta_rad: float


class Electroweak(NamedTuple):
    """Gμ scheme. Input masses and widths are in GeV, GF in GeV⁻²."""

    GF_GeV_m2: float
    mZ_GeV: float
    mW_GeV: float
    gammaZ_GeV: float
    gammaW_GeV: float

    @property
    def sw2(self) -> float:
        return 1 - (self.mW_GeV / self.mZ_GeV) ** 2

    @property
    def v_GeV(self) -> float:
        return (math.sqrt(2) * self.GF_GeV_m2) ** -0.5

    @property
    def g2(self) -> float:
        return (2 * self.mW_GeV / self.v_GeV) ** 2

    @property
    def alpha_gmu(self) -> float:
        return self.g2 * self.sw2 / (4 * math.pi)


class SMInputs(NamedTuple):
    electroweak: Electroweak
    ckm: CKMInputs
    scale_GeV: float


def load_sm_inputs() -> SMInputs:
    """Read the packaged reference inputs; the coefficient scale is a label in GeV."""
    card = yaml.safe_load(
        files("dysmeft.config").joinpath("sm_inputs.yaml").read_text()
    )
    return SMInputs(
        Electroweak(**card["electroweak"]), CKMInputs(**card["ckm"]), card["scale_GeV"]
    )


def ckm_matrix(angles: CKMInputs) -> Array:
    """Return V[up, down] in the PDG convention, using zero-based array indices."""
    a, b, d, phase = angles
    ca, cb, cd = jnp.sqrt(1 - jnp.asarray([a, b, d], dtype=jnp.float64) ** 2)
    e = jnp.exp(1j * phase)
    return jnp.array(
        [
            [ca * cb, a * cb, b * e.conj()],
            [-a * cd - ca * d * b * e, ca * cd - a * d * b * e, d * cb],
            [a * d - ca * cd * b * e, -ca * d - a * cd * b * e, cd * cb],
        ],
        dtype=jnp.complex128,
    )


def cc_sm(
    shat: float, vckm: Array, ew: Electroweak, *, conjugate: bool = False
) -> Array:
    """SM CC form factor in TeV⁻² for equal lepton flavours; axes are (d,s,b) × (u,c).

    shat is in TeV². Conjugating the charge conjugates the weak factor alone.
    """
    v = vckm[:2, :].T
    denominator = shat - (ew.mW_GeV / 1000) ** 2 + 1j * ew.mW_GeV * ew.gammaW_GeV * 1e-6
    return ew.g2 * (v if conjugate else v.conj()) / (2 * denominator)


def cc_sm_ratio(kernels: Array, vckm: Array, reference_vckm: Array) -> Array:
    """Contract CKM-free SM kernels (..., down, up) using a fixed reference denominator."""
    if kernels.shape[-2:] != (3, 2):
        raise ValueError("CC SM kernels must end in the down × up axes (3, 2).")

    def contract(v: Array) -> Array:
        return jnp.einsum("...ij,ij->...", kernels, abs(v[:2, :].T) ** 2)

    return dy_ratio(contract(vckm), contract(reference_vckm))
