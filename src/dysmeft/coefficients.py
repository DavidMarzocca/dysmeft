"""Warsaw coefficients, Hermitian flavour orbits and WCxf I/O."""

from __future__ import annotations

import difflib
import itertools
import math
import operator
from collections.abc import Iterator, Mapping
from typing import Any, Literal, NamedTuple

import jax.numpy as jnp
from jax import Array

from .sm import load_sm_inputs

Basis = Literal["down", "up"]
Indices = tuple[int, int, int, int]


class Operator(NamedTuple):
    name: str
    wcxf: str
    hermitian: bool


OPERATORS = tuple(
    Operator(n, n[1:].lower(), i < 7)
    for i, n in enumerate(
        ("Clq1", "Clq3", "Clu", "Cld", "Cqe", "Ceu", "Ced", "Cledq", "Clequ1", "Clequ3")
    )
)
BY_NAME = {op.name: op for op in OPERATORS}
BY_WCXF = {op.wcxf: op for op in OPERATORS}
WCXF_BASIS = {"down": "Warsaw", "up": "Warsaw up"}


def checked_basis(basis: str) -> Basis:
    if basis == "up":
        return "up"
    if basis == "down":
        return "down"
    raise ValueError("Specify basis='up' or basis='down' for the quark doublets.")


def partner(indices: Indices) -> Indices:
    p, r, s, t = indices
    return r, p, t, s


def independent_entries(op: Operator) -> Iterator[tuple[Indices, bool, bool]]:
    """Yield 1-based indices, reality, and five-flavour DY relevance."""
    for p, r, s, t in itertools.product(range(1, 4), repeat=4):
        indices = p, r, s, t
        other = partner(indices)
        if op.hermitian and indices > other:
            continue
        relevant = not (
            (op.name in ("Clu", "Ceu") and 3 in (s, t))
            or (op.name in ("Clequ1", "Clequ3") and t == 3)
        )
        yield indices, op.hermitian and indices == other, relevant


def checked_indices(indices: Indices) -> Indices:
    if not isinstance(indices, tuple) or len(indices) != 4:
        raise IndexError(
            "Use four 1-based flavour indices, for example Cqe[1,1,2,2] (quarks first)."
        )
    try:
        p, r, s, t = (operator.index(i) for i in indices)
    except TypeError as exc:
        raise IndexError("Flavour indices must be integers from 1 to 3.") from exc
    if any(isinstance(i, bool) or not 1 <= i <= 3 for i in indices):
        raise IndexError(
            "Flavour indices run from 1 to 3. Cqe has quark indices first."
        )
    return p, r, s, t


def _number(value: Any) -> complex:
    if isinstance(value, Mapping):
        if not value or not set(value) <= {"re", "im"}:
            raise ValueError(
                "Use a number or an object with numeric re and/or im fields."
            )
        value = complex(value.get("re", 0), value.get("im", 0))
    z = complex(value)
    if not math.isfinite(z.real) or not math.isfinite(z.imag):
        raise ValueError("Coefficient values must be finite.")
    return z


def _parse(key: str, registry: dict[str, Operator]) -> tuple[Operator, Indices]:
    name, _, digits = key.partition("_")
    if name not in registry:
        matches = difflib.get_close_matches(name, registry)
        raise KeyError(
            f"Unknown operator {name!r}. Recognised alternatives: {matches or list(registry)}"
        )
    if len(digits) != 4 or any(d not in "123" for d in digits):
        raise ValueError(
            f"Invalid key {key!r}. Use four indices from 1 to 3, as in {name}_1122."
        )
    return registry[name], (
        int(digits[0]),
        int(digits[1]),
        int(digits[2]),
        int(digits[3]),
    )


class CoefficientView:
    def __init__(self, owner: Coefficients, op: Operator) -> None:
        self.owner = owner
        self.op = op

    def __getitem__(self, indices: Indices) -> complex:
        indices = checked_indices(indices)
        other = partner(indices)
        if self.op.hermitian and indices > other:
            return self.owner._values.get((self.op, other), 0j).conjugate()
        return self.owner._values.get((self.op, indices), 0j)

    def __setitem__(self, indices: Indices, value: complex) -> None:
        self.owner._set(self.op, checked_indices(indices), _number(value))


class Coefficients:
    """Complex Warsaw coefficients in TeV⁻², with an explicit basis and 1-based indices.

    Examples
    --------
    >>> c = Coefficients(basis="up")
    >>> c.Clq1[1, 2, 1, 1] = 1 + 2j
    >>> c.Clq1[2, 1, 1, 1]
    (1-2j)
    """

    def __init__(
        self,
        *,
        basis: Basis,
        values: Mapping[str, Any] | None = None,
        scale_GeV: float | None = None,
    ) -> None:
        self._basis = checked_basis(basis)
        self._scale_GeV = (
            load_sm_inputs().scale_GeV if scale_GeV is None else float(scale_GeV)
        )
        if not math.isfinite(self.scale_GeV) or self.scale_GeV <= 0:
            raise ValueError(
                "The coefficient scale must be positive and finite in GeV."
            )
        self._values: dict[tuple[Operator, Indices], complex] = {}
        seen = set()
        for key, value in (values or {}).items():
            op, indices = _parse(key, BY_NAME)
            z = _number(value)
            canonical = (
                op,
                min(indices, partner(indices)) if op.hermitian else indices,
            )
            if canonical in seen and CoefficientView(self, op)[indices] != z:
                raise ValueError(
                    f"Inconsistent Hermitian pair at {key}: C[prst] = C[rpts]*."
                )
            self._set(op, indices, z)
            seen.add(canonical)

    @property
    def basis(self) -> Basis:
        return self._basis

    @property
    def scale_GeV(self) -> float:
        return self._scale_GeV

    def __getattr__(self, name: str) -> CoefficientView:
        if name in BY_NAME:
            return CoefficientView(self, BY_NAME[name])
        raise AttributeError(name)

    def __getitem__(self, key: str) -> complex:
        op, indices = _parse(key, BY_NAME)
        return CoefficientView(self, op)[indices]

    def __setitem__(self, key: str, value: complex) -> None:
        op, indices = _parse(key, BY_NAME)
        self._set(op, indices, _number(value))

    def _set(self, op: Operator, indices: Indices, z: complex) -> None:
        if op.hermitian:
            other = partner(indices)
            if indices == other and z.imag:
                raise ValueError(
                    f"{op.name}{indices} must be real by Hermiticity (C[prst] = C[rpts]*)."
                )
            if indices > other:
                indices, z = other, z.conjugate()
        if z:
            self._values[op, indices] = z
        else:
            self._values.pop((op, indices), None)

    def tensors(self) -> Array:
        """Expand to complex128 (operator, p,r,s,t), with zero-based array axes."""
        positions, entries = [], []
        for (op, indices), z in self._values.items():
            for idx, entry in [(indices, z)] + (
                [(partner(indices), z.conjugate())]
                if op.hermitian and indices != partner(indices)
                else []
            ):
                positions.append((OPERATORS.index(op), *(i - 1 for i in idx)))
                entries.append(entry)
        out = jnp.zeros((len(OPERATORS), 3, 3, 3, 3), dtype=jnp.complex128)
        if positions:
            out = out.at[tuple(jnp.array(axis) for axis in zip(*positions))].set(
                jnp.array(entries)
            )
        return out

    def to_wcxf(self) -> dict[str, Any]:
        """Return a WCxf SMEFT record. Scale is in GeV and coefficients in GeV⁻²."""
        values: dict[str, Any] = {}
        for (op, idx), z in self._values.items():
            k = op.wcxf + "_" + "".join(map(str, idx))
            z *= 1e-6
            values[k] = {"Re": z.real, "Im": z.imag} if z.imag else z.real
        return {
            "eft": "SMEFT",
            "basis": WCXF_BASIS[self.basis],
            "scale": self.scale_GeV,
            "values": values,
        }

    def to_mapping(self) -> dict[str, Any]:
        """Return nonzero independent project keys with JSON-compatible TeV⁻² values."""
        return {
            op.name + "_" + "".join(map(str, idx)): (
                {"re": z.real, "im": z.imag} if z.imag else z.real
            )
            for (op, idx), z in self._values.items()
        }

    @classmethod
    def from_wcxf(cls, record: Mapping[str, Any]) -> Coefficients:
        """Read WCxf dimension-six coefficients in GeV⁻² without scale evolution."""
        if (
            record.get("eft") != "SMEFT"
            or record.get("basis") not in WCXF_BASIS.values()
        ):
            raise ValueError(
                "Use a WCxf SMEFT record in the Warsaw or Warsaw up basis."
            )
        values = {}
        for key, value in record["values"].items():
            op, idx = _parse(key, BY_WCXF)
            if isinstance(value, Mapping):
                value = {k.lower(): v for k, v in value.items()}
            z = _number(value)
            # External unitary rotations can leave a few ulps on a real diagonal.
            if (
                op.hermitian
                and idx == partner(idx)
                and abs(z.imag) <= 8 * math.ulp(z.real)
            ):
                z = complex(z.real)
            values[op.name + "_" + "".join(map(str, idx))] = z * 1e6
        return cls(
            basis="down" if record["basis"] == "Warsaw" else "up",
            values=values,
            scale_GeV=record["scale"],
        )
