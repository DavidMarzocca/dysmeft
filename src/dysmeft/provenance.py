"""Reproducible identifiers for installed source files and shared PDF coordinates."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib.metadata import version
from importlib.resources import files
from typing import Any


@cache
def _source_sha256() -> str:
    """Hash the installed Python sources, shared configuration and dataset cards once."""
    manifest = {}
    for package in ("dysmeft", "dysmeft.config", "dysmeft.data"):
        for item in files(package).iterdir():
            if item.is_file() and item.name.endswith((".py", ".yaml")):
                manifest[f"{package}/{item.name}"] = hashlib.sha256(
                    item.read_bytes()
                ).hexdigest()
            elif package == "dysmeft.data" and item.is_dir():
                card = item.joinpath("card.yaml")
                if card.is_file():
                    manifest[f"{package}/{item.name}/card.yaml"] = hashlib.sha256(
                        card.read_bytes()
                    ).hexdigest()
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def build_info() -> dict[str, str]:
    """Identify a build independently of the installation path and of Git."""
    return {"package_version": version("dysmeft"), "source_sha256": _source_sha256()}


def pdf_basis(name: str) -> dict[str, Any]:
    """Ordered LHAPDF pairs (positive, negative) and divisor for a one-sigma shift."""
    if name == "PDF4LHC21_40":
        grid, count, kind, cl = name, 41, "symmhessian", None
        pairs = [[i, 0] for i in range(1, count)]
        divisor = 1.0
    elif name == "CT18NNLO_sym":
        grid, count, kind, cl = "CT18NNLO", 59, "hessian", 90
        pairs = [[i, i + 1] for i in range(1, count, 2)]
        divisor = 2 * 1.645
    else:
        raise ValueError(f"Unknown PDF basis {name!r}")
    return {
        "name": grid,
        "members": count,
        "ErrorType": kind,
        "ErrorConfLevel": cl,
        "force_positive": 0,
        "central_member": 0,
        "directions": pairs,
        "divisor": divisor,
    }
