"""Command line interface for the Drell–Yan SMEFT likelihood."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .coefficients import OPERATORS, Coefficients, checked_basis, independent_entries
from .likelihood import (
    CKM_PARAMETERS,
    Card,
    Likelihood,
    analysis_label,
    available_analyses,
    describe_analysis,
    load_card,
)
from .provenance import build_info


def _assignments(items: list[str]) -> dict[str, complex]:
    """Keep simultaneous --set assignments distinct until Hermiticity is checked."""
    values: dict[str, complex] = {}
    for item in items:
        key, _, number = item.partition("=")
        key = key.strip()
        if not key or not number.strip():
            raise ValueError(f"Expected --set KEY=NUMBER, got {item!r}")
        if key in values:
            raise ValueError(f"Duplicate --set for {key}. Supply each key once.")
        try:
            values[key] = complex(number)
        except ValueError as exc:
            raise ValueError(f"Invalid number for --set {key}: {number!r}") from exc
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dysmeft", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "capabilities",
        "list-analyses",
        "describe",
        "list-coefficients",
        "evaluate",
        "profile",
        "scan",
    ):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--json", action="store_true", help="emit compact machine-readable JSON"
        )
        if name == "describe":
            sub.add_argument("analysis", choices=available_analyses())
        if name == "list-coefficients":
            sub.add_argument(
                "--relevant", action="store_true", help="retain five-flavour DY entries"
            )
        if name in ("evaluate", "profile", "scan"):
            sub.add_argument(
                "--card", type=Path, help="likelihood YAML, including the quark basis"
            )
            sub.add_argument(
                "--basis",
                choices=("up", "down"),
                help="quark basis, required unless a card supplies it",
            )
            sub.add_argument(
                "--set",
                dest="values",
                action="append",
                default=[],
                metavar="KEY=NUMBER",
                help="Wilson coefficient in TeV^-2, once per key, complex values allowed",
            )
        if name == "evaluate":
            sub.add_argument(
                "--pdf", type=json.loads, help="fixed PDF vector as a JSON array"
            )
            sub.add_argument(
                "--experimental",
                type=json.loads,
                help="fixed experimental vector as a JSON array",
            )
        if name == "scan":
            sub.add_argument(
                "--axis",
                action="append",
                nargs=4,
                required=True,
                metavar=("KEY", "LOW", "HIGH", "N"),
                help="repeat for a two-dimensional scan",
            )
            sub.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)
    try:
        result: Any
        if args.command in ("capabilities", "list-analyses"):
            infos = [describe_analysis(name) for name in available_analyses()]
        if args.command == "capabilities":
            result = {
                **build_info(),
                "analyses": [i["analysis_id"] for i in infos],
                "PDF_sets": list(infos[0]["templates"]),
                "EFT_terms": ["linear", "quadratic"],
                "CKM_parameters": list(CKM_PARAMETERS),
                "statistics": [
                    "evaluate",
                    "profile",
                    "scan_1d",
                    "scan_2d",
                    "scan_line",
                    "scan_plane",
                ],
            }
        elif args.command == "list-analyses":
            result = [
                {
                    "analysis_id": info["analysis_id"],
                    "label": analysis_label(info["analysis_id"]),
                    **{
                        k: info[k]
                        for k in ("title", "arXiv", "energy_TeV", "kind", "default")
                    },
                }
                for info in infos
            ]
        elif args.command == "describe":
            result = describe_analysis(args.analysis)
        elif args.command == "list-coefficients":
            result = [
                {
                    "key": op.name + "_" + "".join(map(str, indices)),
                    "real": real,
                    "five_flavour_DY": relevant,
                }
                for op in OPERATORS
                for indices, real, relevant in independent_entries(op)
                if relevant or not args.relevant
            ]
        else:
            if args.card:
                card = load_card(args.card)
                if args.basis:
                    card = replace(card, basis=checked_basis(args.basis))
            else:
                card = Card(basis=checked_basis(args.basis))
            c = Coefficients(basis=card.basis, values=_assignments(args.values))
            fit = Likelihood(card)
            if args.command == "evaluate":
                result = fit.evaluate(c, pdf=args.pdf, experimental=args.experimental)
            elif args.command == "profile":
                result = fit.profile(c)
            elif len(args.axis) == 1:
                key, low, high, n = args.axis[0]
                result = fit.scan_1d(
                    c,
                    key,
                    (float(low), float(high)),
                    points=int(n),
                    confidence=args.confidence,
                )
            elif len(args.axis) == 2:
                keys = tuple(a[0] for a in args.axis)
                axes = tuple(
                    np.linspace(float(a[1]), float(a[2]), int(a[3])) for a in args.axis
                )
                result = fit.scan_2d(
                    c,
                    (keys[0], keys[1]),
                    (axes[0], axes[1]),
                    confidence=args.confidence,
                )
            else:
                raise ValueError("Supply one or two --axis arguments")
        print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
