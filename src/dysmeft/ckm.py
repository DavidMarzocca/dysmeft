"""Uncertainties of the CKM parameters, used as priors when a card leaves them floating."""

from __future__ import annotations

from hashlib import sha256
from importlib.resources import files
from typing import NamedTuple

import yaml


class CKMUncertainty(NamedTuple):
    """One standard deviation (below, above) the central value of each CKM parameter."""

    s12: tuple[float, float]
    s13: tuple[float, float]
    s23: tuple[float, float]
    delta_rad: tuple[float, float]

    @classmethod
    def from_mapping(
        cls, values: dict, base: CKMUncertainty | None = None
    ) -> CKMUncertainty:
        """Read {name: {minus, plus}} or {name: sigma}; names left out keep the base values."""
        unknown = set(values) - set(cls._fields)
        if unknown or (base is None and set(values) != set(cls._fields)):
            raise ValueError(f"CKM uncertainties need the entries {cls._fields}")
        entries = {} if base is None else base._asdict()
        for name, value in values.items():
            if isinstance(value, dict):
                if set(value) != {"minus", "plus"}:
                    raise ValueError(
                        "Give a CKM uncertainty as a number or as minus and plus"
                    )
                entries[name] = (float(value["minus"]), float(value["plus"]))
            else:
                entries[name] = (float(value), float(value))
        return cls(**entries)

    def as_mapping(self) -> dict[str, dict[str, float]]:
        return {
            name: {"minus": minus, "plus": plus}
            for name, (minus, plus) in self._asdict().items()
        }


def _sm_inputs() -> bytes:
    return files("dysmeft.config").joinpath("sm_inputs.yaml").read_bytes()


def load_ckm_uncertainty() -> CKMUncertainty:
    """Read the packaged PDG uncertainties of the four CKM parameters."""
    return CKMUncertainty.from_mapping(yaml.safe_load(_sm_inputs())["ckm_uncertainty"])


def sm_inputs_fingerprints() -> tuple[str, str]:
    """SHA-256 of sm_inputs.yaml, and of the same file without the CKM uncertainties.

    Template archives record the hash of the sm_inputs.yaml they were built with. The CKM
    uncertainties do not enter the templates, so an archive may record either value. A
    recorded hash equal to the second value shows that every input the templates depend on
    is unchanged.
    """
    current = _sm_inputs()
    lines = current.decode().splitlines(keepends=True)
    first = lines.index(
        "# One standard deviation below (minus) and above (plus) each central value,"
        " PDG Eq. (12.28).\n"
    )
    last = lines.index("  delta_rad: {minus: 0.025, plus: 0.025}\n")
    if lines[first + 2] != "ckm_uncertainty:\n" or last != first + 6:
        raise ValueError("Unexpected layout of the CKM uncertainties in sm_inputs.yaml")
    kept = lines[:first] + lines[last + 1 :]
    added = [line for line in kept if line.startswith("  ckm_eq_12_28_sha256: ")]
    if len(added) != 1:
        raise ValueError("Unexpected source record of the CKM review in sm_inputs.yaml")
    kept.remove(added[0])
    as_built = "".join(kept).encode()
    return sha256(current).hexdigest(), sha256(as_built).hexdigest()
