"""Weak-to-mass basis maps. Axes p,r always label leptons in the returned objects."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .coefficients import Basis, Coefficients, checked_basis
from .sm import ckm_matrix, load_sm_inputs


class Neutral(NamedTuple):
    vector: Array  # quark chirality, lepton chirality, p, r, i, j
    scalar: Array  # barred lepton p, unbarred r, barred quark i, unbarred j
    tensor: Array


class Charged(NamedTuple):
    vector: Array  # neutrino p, charged lepton r, barred down i, up j
    scalar_ledq: Array
    scalar_lequ: Array
    tensor: Array


class Contacts(NamedTuple):
    up: Neutral
    down: Neutral
    cc: Charged


def _both(c: Array, left: Array, right: Array) -> Array:
    return jnp.einsum("si,prst,tj->prij", left.conj(), c, right)


def _bar(c: Array, left: Array) -> Array:
    return jnp.einsum("si,prst->prit", left.conj(), c)


def _unbar(c: Array, right: Array) -> Array:
    return jnp.einsum("prst,tj->prsj", c, right)


def rotate_basis(tensors: Array, source: Basis, target: Basis, vckm: Array) -> Array:
    """Rotate full Warsaw tensors between explicit quark bases. Units are TeV⁻²."""
    checked_basis(source)
    checked_basis(target)
    if source == target:
        return tensors
    u = vckm if source == "up" else vckm.conj().T
    l1, l3, lu, ld, qe, eu, ed, ledq, lequ1, lequ3 = tensors
    qe = _both(qe.transpose(2, 3, 0, 1), u, u).transpose(2, 3, 0, 1)
    return jnp.stack(
        [
            _both(l1, u, u),
            _both(l3, u, u),
            lu,
            ld,
            qe,
            eu,
            ed,
            _unbar(ledq, u),
            _bar(lequ1, u),
            _bar(lequ3, u),
        ]
    )


def mass_couplings(tensors: Array, basis: Basis, vckm: Array) -> Contacts:
    """Map complex Warsaw tensors in TeV⁻² to five-flavour NC and CC contacts.

    The pure array function supports JAX jit (static basis), vmap and differentiation.
    Each quark axis runs over (u,c) or (d,s,b). Chirality axes are (L,R).
    """
    checked_basis(basis)
    identity = jnp.eye(3, dtype=jnp.complex128)
    vu, vd = (vckm.conj().T, identity) if basis == "down" else (identity, vckm)
    vu = vu[:, :2]
    l1, l3, lu, ld, qe, eu, ed, ledq, lequ1, lequ3 = tensors
    qe = qe.transpose(2, 3, 0, 1)

    def vectors(ll: Array, lr: Array, rl: Array, rr: Array) -> Array:
        return jnp.stack([jnp.stack([ll, lr]), jnp.stack([rl, rr])])

    up = Neutral(
        vectors(
            _both(l1 - l3, vu, vu),
            _both(qe, vu, vu),
            lu[:, :, :2, :2],
            eu[:, :, :2, :2],
        ),
        -_bar(lequ1[..., :2], vu),
        -_bar(lequ3[..., :2], vu),
    )
    ds = _unbar(ledq, vd)
    down = Neutral(
        vectors(_both(l1 + l3, vd, vd), _both(qe, vd, vd), ld, ed),
        ds,
        jnp.zeros_like(ds),
    )
    cc = Charged(
        2 * _both(l3, vd, vu),
        _unbar(ledq, vu),
        _bar(lequ1[..., :2], vd),
        _bar(lequ3[..., :2], vd),
    )
    return Contacts(up, down, cc)


def contacts(coefficients: Coefficients, vckm: Array | None = None) -> Contacts:
    """Return mass-basis contact couplings in TeV⁻² for a coefficient container.

    Examples
    --------
    >>> c = Coefficients(basis="up", values={"Clq3_1111": 0.2})
    >>> float(contacts(c).up.vector[0, 0, 0, 0, 0, 0].real)
    -0.2
    """
    v = ckm_matrix(load_sm_inputs().ckm) if vckm is None else vckm
    return mass_couplings(coefficients.tensors(), coefficients.basis, v)
