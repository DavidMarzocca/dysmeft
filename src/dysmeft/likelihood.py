"""Public neutral- and charged-current Drell–Yan likelihood in the Warsaw basis."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from jax import Array

from .ckm import CKMUncertainty, load_ckm_uncertainty
from .coefficients import Basis, Coefficients, checked_basis
from .flavour import contacts, mass_couplings
from .provenance import build_info, pdf_basis
from .rates import dy_ratio, final_dy
from .scans import scan_plane
from .sm import CKMInputs, ckm_matrix, load_sm_inputs
from .statistics import (
    CKMProfileModel,
    CountingModel,
    GaussianModel,
    JointModel,
    Profile,
    combine_models,
)
from .templates import CCTemplates, NCTemplates


def _verify(path: Path, expected_hash: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError(f"Checksum mismatch for {path.name}")


def available_analyses() -> tuple[str, ...]:
    """List the analyses installed with this copy of the public package."""
    return tuple(
        sorted(
            entry.name
            for entry in files("dysmeft.data").iterdir()
            if entry.joinpath("card.yaml").is_file()
        )
    )


# Particle names used in the final-state part of an analysis identifier, longest first.
_PARTICLES = {"tau": r"\tau", "mu": r"\mu", "nu": r"\nu", "l": r"\ell", "e": "e"}


def analysis_label(analysis: str, *, typeset: bool = False) -> str:
    """Display name of an analysis: its identifier written with spaces.

    Documents use the plain name. Figures use ``typeset=True``, which writes the final state
    with Matplotlib math symbols (``ll`` as ℓℓ, ``lnu`` as ℓν, ``tautau`` as ττ, ``taunu`` as τν).

    Examples
    --------
    >>> analysis_label("CMS_ll_Run2")
    'CMS ll Run 2'
    >>> analysis_label("ATLAS_tautau_Run2")
    'ATLAS tautau Run 2'
    >>> analysis_label("CMS_taunu_Run2", typeset=True)
    'CMS $\\tau\\nu$ Run 2'
    """
    words = re.sub(r"\bRun(\d+)\b", r"Run \1", analysis.replace("_", " ")).split(" ")
    if typeset:
        pattern = "|".join(_PARTICLES)
        words = [
            "$" + re.sub(pattern, lambda m: _PARTICLES[m.group()], word) + "$"
            if i > 0 and re.fullmatch(f"(?:{pattern})+", word)
            else word
            for i, word in enumerate(words)
        ]
    return " ".join(words)


# The four parameters of the standard CKM parametrisation, in the order of CKMInputs.
CKM_PARAMETERS = CKMInputs._fields


def _defaults() -> tuple[str, ...]:
    cards = sorted(
        (describe_analysis(name) for name in available_analyses()),
        key=lambda c: (c["run"], c["analysis_id"]),
    )
    return tuple(c["analysis_id"] for c in cards if c["default"])


@dataclass(frozen=True)
class Card:
    basis: Basis
    pdf_set: str = "PDF4LHC21_40"
    eft_terms: Literal["linear", "quadratic"] = "quadratic"
    experimental_model: Literal["multiplicative", "additive"] = "multiplicative"
    profile_pdf: bool = True
    profile_experimental: bool = True
    analyses: tuple[str, ...] = field(default_factory=_defaults)
    ckm: CKMInputs = field(default_factory=lambda: load_sm_inputs().ckm)
    profile_ckm: tuple[str, ...] = ()
    ckm_uncertainty: CKMUncertainty = field(default_factory=load_ckm_uncertainty)

    def __post_init__(self) -> None:
        checked_basis(self.basis)
        floating = (self.profile_ckm,) if isinstance(self.profile_ckm, str) else self.profile_ckm
        if len(set(floating)) != len(floating) or not set(floating) <= set(CKM_PARAMETERS):
            raise ValueError(
                f"profile_ckm lists distinct CKM parameters from {CKM_PARAMETERS}"
            )
        # Keep the floating parameters in the order of CKMInputs, whatever order was given.
        object.__setattr__(
            self, "profile_ckm", tuple(n for n in CKM_PARAMETERS if n in floating)
        )
        widths = np.asarray(self.ckm_uncertainty, dtype=float)
        if widths.shape != (4, 2) or not np.all(np.isfinite(widths)) or np.any(widths <= 0):
            raise ValueError(
                "CKM uncertainties need a positive (minus, plus) pair per parameter"
            )
        if self.eft_terms not in (
            "linear",
            "quadratic",
        ) or self.experimental_model not in ("multiplicative", "additive"):
            raise ValueError("Unknown EFT truncation or experimental nuisance model")
        available = available_analyses()
        if (
            not self.analyses
            or len(set(self.analyses)) != len(self.analyses)
            or not set(self.analyses).issubset(available)
        ):
            raise ValueError(
                f"Select one or more distinct installed analyses from {available}"
            )
        cards = [describe_analysis(name) for name in self.analyses]
        groups = [c["overlap_group"] for c in cards if c.get("overlap_group")]
        if len(groups) != len(set(groups)) or len({c["kind"] for c in cards}) != 1:
            raise ValueError(
                "The selected analyses overlap or mix data and projections"
            )
        if not all(np.isfinite(self.ckm)) or any(abs(x) > 1 for x in self.ckm[:3]):
            raise ValueError(
                "CKM inputs require finite angles and physical mixing sines"
            )
        if (
            type(self.profile_pdf) is not bool
            or type(self.profile_experimental) is not bool
        ):
            raise ValueError("Nuisance profile flags must be booleans")


# Entries every analysis card must define. The reader never fills in a default for them.
_REQUIRED_CARD_KEYS = frozenset(
    {
        "analysis_id",
        "experiment",
        "status",
        "kind",
        "channel_type",
        "likelihood_type",
        "run",
        "energy_TeV",
        "luminosity_fb_m1",
        "overlap_group",
        "default",
        "labels",
        "data_file",
        "templates",
        "HEPData",
        "approximations",
        "file_sha256",
    }
)


def load_card(path: str | Path) -> Card:
    """Read a likelihood card with an explicit quark basis and optional CKM settings.

    ``ckm`` overrides central values, ``profile_ckm`` lists the parameters left floating and
    ``ckm_uncertainty`` overrides their standard deviations; entries left out keep the
    packaged PDG values.
    """
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or "basis" not in data:
        raise ValueError("Supply a card with an explicit quark basis")
    if "analyses" in data:
        data["analyses"] = tuple(data["analyses"])
    if "ckm" in data:
        data["ckm"] = load_sm_inputs().ckm._replace(**data["ckm"])
    if "profile_ckm" in data:
        listed = data["profile_ckm"]
        data["profile_ckm"] = (listed,) if isinstance(listed, str) else tuple(listed or ())
    if "ckm_uncertainty" in data:
        data["ckm_uncertainty"] = CKMUncertainty.from_mapping(
            data["ckm_uncertainty"], load_ckm_uncertainty()
        )
    return Card(**data)


def describe_analysis(analysis: str = "CMS_ll_Run2") -> dict[str, Any]:
    """Return the card of a packaged analysis: sources, binning, inputs and approximations."""
    if analysis not in available_analyses():
        raise ValueError(
            f"Unknown analysis {analysis!r}. Available: {available_analyses()}"
        )
    root = files("dysmeft.data").joinpath(analysis)
    card = yaml.safe_load(root.joinpath("card.yaml").read_text())
    missing = sorted(_REQUIRED_CARD_KEYS.difference(card)) if isinstance(card, dict) else []
    if not isinstance(card, dict) or missing:
        raise ValueError(f"The card of {analysis} lacks required entries: {missing}")
    if card["analysis_id"] != analysis:
        raise ValueError(f"The card in {analysis} describes {card['analysis_id']!r}")
    if card["channel_type"] not in ("nc", "cc") or card["likelihood_type"] not in (
        "poisson",
        "gaussian",
    ):
        raise ValueError(f"Unsupported channel or likelihood type in the card of {analysis}")
    return card


def _pdf_fingerprint(meta: dict[str, Any]) -> tuple[Any, ...]:
    """Compare grid files in physical direction order, independent of JSON key order."""
    pdf = meta.get("pdf") or {}
    basis = pdf_basis(meta["set"])
    dim = 1 + len(basis["directions"])
    for key in ("name", "members", "ErrorType", "ErrorConfLevel", "force_positive"):
        if key not in pdf or pdf[key] != basis[key]:
            raise ValueError(f"Incompatible PDF {key} for {meta['set']}")
    if meta["hessian_dimension"] != dim:
        raise ValueError("Incompatible Hessian dimension")
    grid = basis["name"]
    hashes = pdf.get("file_sha256")
    filenames = [f"{grid}_{i:04d}.dat" for i in range(basis["members"])]
    if not isinstance(hashes, dict) or set(hashes) != {f"{grid}.info", *filenames}:
        raise ValueError(f"Missing or unexpected PDF grid fingerprints for {grid}")
    if not all(
        isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()
    ):
        raise ValueError(f"Invalid PDF grid fingerprints for {grid}")
    members = [hashes[f] for f in filenames]
    directions = tuple((members[i], members[j]) for i, j in basis["directions"])
    return hashes[f"{grid}.info"], members[0], directions, basis["divisor"]


class _CKMKernel:
    """Kernels at one coefficient point as a function of the floating CKM shifts."""

    def __init__(self, tensors: Array, kernels: Any, gradient: Any) -> None:
        self._tensors, self._kernels, self._gradient = tensors, kernels, gradient

    def __call__(self, z: Any) -> Array:
        return self._kernels(self._tensors, jnp.asarray(z, dtype=jnp.float64))

    def gradient(self, z: Any, pdf: Any, experimental: Any) -> Array:
        """CKM derivative with the nuisance coordinates held fixed."""
        return self.profile_gradient(z, pdf, experimental, None)

    def profile_gradient(
        self, z: Any, pdf: Any, experimental: Any, face_slopes: Array | None
    ) -> Array:
        """CKM derivative with optional bin slopes from the nuisance optimum."""
        return self._gradient(
            jnp.asarray(z, dtype=jnp.float64),
            self._tensors,
            jnp.asarray(pdf),
            jnp.asarray(experimental),
            face_slopes,
        )


class Likelihood:
    """Observed Drell–Yan likelihood for Wilson coefficients in TeV⁻².

    Examples
    --------
    >>> c = Coefficients(basis="down")
    >>> Likelihood(Card(basis="down")).evaluate(c)["valid"]
    True
    """

    def __init__(self, card: Card) -> None:
        self.card = card
        self.datasets = {name: describe_analysis(name) for name in card.analyses}
        self.template_blocks: list[NCTemplates | CCTemplates] = []
        models: list[CountingModel | GaussianModel] = []
        ref_vckm = ckm_matrix(load_sm_inputs().ckm)
        for name, info in self.datasets.items():
            resource = files("dysmeft.data").joinpath(name)
            available = info["templates"]
            if card.pdf_set not in available:
                raise ValueError(
                    f"Select a supported PDF set for {name} from {list(available)}"
                )

            data_name, template_name = info["data_file"], available[card.pdf_set]
            with as_file(resource.joinpath(data_name)) as path:
                _verify(path, info["file_sha256"][data_name])
                with np.load(path, allow_pickle=False) as archive:
                    data = dict(archive)
            labels = data["labels"].tolist()
            if labels != info["labels"]:
                raise ValueError("Analysis and yield labels disagree")
            channel_type = info["channel_type"]
            likelihood_type = info["likelihood_type"]
            with as_file(resource.joinpath(template_name)) as path:
                _verify(path, info["file_sha256"][template_name])
                templates: NCTemplates | CCTemplates
                if channel_type == "cc":
                    templates = CCTemplates(
                        path, labels, data["lepton"], data["charge"], ref_vckm
                    )
                elif channel_type == "nc":
                    templates = NCTemplates(path, labels, data["lepton"])
                else:
                    raise ValueError(f"Unsupported channel_type {channel_type!r}")
            if (
                templates.metadata["set"] != card.pdf_set
                or templates.metadata["analysis_id"] != name
            ):
                raise ValueError(f"Template archive does not match {name} and {card.pdf_set}")
            self.template_blocks.append(templates)
            if likelihood_type == "gaussian":
                models.append(
                    GaussianModel(
                        labels,
                        data["observed"],
                        data["sm_prediction"],
                        data["stat_covariance"],
                        templates.reference,
                        data["response_up"],
                        response_down=data.get("response_down"),
                        nuisance_labels=(
                            data["nuisance_labels"].tolist()
                            if "nuisance_labels" in data
                            else None
                        ),
                        mode=card.experimental_model,
                        dy_prediction=data.get("dy_prediction"),
                        absolute_response=data.get("absolute_response"),
                        absolute_labels=(
                            data["absolute_labels"].tolist()
                            if "absolute_labels" in data
                            else None
                        ),
                    )
                )
            elif likelihood_type == "poisson":
                models.append(
                    CountingModel(
                        labels,
                        data["observed"],
                        data["dy"],
                        data["non_dy"],
                        data.get("covariance"),
                        templates.reference,
                        additive=card.experimental_model == "additive",
                        backgrounds=data.get("background_components"),
                        log_response=templates.responses(data),
                        nuisance_labels=(
                            data["nuisance_labels"].tolist()
                            if "nuisance_labels" in data
                            else None
                        ),
                    )
                )
            else:
                raise ValueError(f"Unsupported likelihood_type {likelihood_type!r}")

        fingerprints = {_pdf_fingerprint(t.metadata) for t in self.template_blocks}
        if len(fingerprints) > 1:
            raise ValueError(
                "PDF grid member fingerprints disagree across combined analyses"
            )
        self.model: CountingModel | GaussianModel | JointModel = combine_models(
            models, card.analyses
        )
        self.labels = self.model.labels
        self.vckm = ckm_matrix(card.ckm)
        # Floating CKM parameters are fitted around the nuisance fit of the model.
        self.ckm_model: CKMProfileModel | None = None
        self._compiled: tuple[Any, Any] | None = None
        if card.profile_ckm:
            self.ckm_model = CKMProfileModel(
                self.model,
                np.asarray([getattr(card.ckm_uncertainty, n) for n in card.profile_ckm]),
                pdf_free=card.profile_pdf,
                exp_free=card.profile_experimental,
            )

    def kernel(self, c: Coefficients, ckm: Any = None) -> Array:
        """Return signed bin-by-PDF matrices in fb before PDF contraction.

        ckm gives the four CKM parameters to use in place of the card's central values.
        """
        if c.basis != self.card.basis:
            raise ValueError("Coefficient basis must match the likelihood card")
        vckm = self.vckm if ckm is None else ckm_matrix(CKMInputs(*ckm))
        couplings = contacts(c, vckm)
        quad = self.card.eft_terms == "quadratic"
        kernels = [
            t.bin_kernel(couplings, vckm, quadratic=quad) for t in self.template_blocks
        ]
        return kernels[0] if len(kernels) == 1 else jnp.concatenate(kernels, axis=0)

    def _ckm_at(self, z: Any) -> Any:
        """CKM parameters at shifts z of the floating ones, in units of their mean σ."""
        assert self.ckm_model is not None
        values = list(self.card.ckm)
        for i, name in enumerate(self.card.profile_ckm):
            index = CKM_PARAMETERS.index(name)
            values[index] = values[index] + self.ckm_model.scale[i] * z[i]
        return values

    def _ckm_kernel(self, c: Coefficients) -> _CKMKernel:
        """Kernels at a coefficient point as a function of the floating CKM shifts."""
        if c.basis != self.card.basis:
            raise ValueError("Coefficient basis must match the likelihood card")
        if self._compiled is None:
            quad = self.card.eft_terms == "quadratic"

            def kernels(tensors: Array, z: Array) -> Array:
                vckm = ckm_matrix(CKMInputs(*self._ckm_at(z)))
                couplings = mass_couplings(tensors, self.card.basis, vckm)
                blocks = [
                    t.bin_kernel(couplings, vckm, quadratic=quad)
                    for t in self.template_blocks
                ]
                return blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=0)

            def chi2(
                z: Array, tensors: Array, pdf: Array, exp: Array, face_slopes: Array | None
            ) -> Array:
                return self.model._ckm_objective(kernels(tensors, z), pdf, exp, face_slopes)

            # Compiled once per likelihood and reused at every coefficient point.
            self._compiled = (jax.jit(kernels), jax.jit(jax.grad(chi2)))
        return _CKMKernel(c.tensors(), *self._compiled)

    def ckm_penalty(self, ckm: Any = None) -> float:
        """Prior χ² of the floating CKM parameters at the given values (zero if none float)."""
        if self.ckm_model is None or ckm is None:
            return 0.0
        given = CKMInputs(*ckm)
        z = [
            (getattr(given, name) - getattr(self.card.ckm, name)) / scale
            for name, scale in zip(self.card.profile_ckm, self.ckm_model.scale, strict=True)
        ]
        return self.ckm_model.penalty(z)[0]

    def _fitted_ckm(self, best: Profile) -> dict[str, Any]:
        """Fitted CKM parameters and their pulls, for the results of a fit."""
        if self.ckm_model is None:
            return {}
        fitted = CKMInputs(*(float(x) for x in self._ckm_at(best.ckm)))
        widths = self.card.ckm_uncertainty
        pulls = {
            name: float(
                (getattr(fitted, name) - getattr(self.card.ckm, name))
                / getattr(widths, name)[int(z > 0)]
            )
            for name, z in zip(self.card.profile_ckm, best.ckm, strict=True)
        }
        return {
            "ckm": fitted._asdict(),
            "ckm_pulls": pulls,
            "ckm_penalty": self.ckm_model.penalty(best.ckm)[0],
        }

    @property
    def templates(self) -> NCTemplates | CCTemplates:
        """Templates for a single selected dataset."""
        if len(self.template_blocks) != 1:
            raise ValueError("Use template_blocks for a multi-analysis selection")
        return self.template_blocks[0]

    @property
    def analysis(self) -> dict[str, Any]:
        """Card for a single selected dataset."""
        if len(self.datasets) != 1:
            raise ValueError("Use datasets for a multi-analysis selection")
        return next(iter(self.datasets.values()))

    def metadata(self, c: Coefficients) -> dict[str, Any]:
        card = {
            **asdict(self.card),
            "ckm": self.card.ckm._asdict(),
            "profile_ckm": list(self.card.profile_ckm),
            "ckm_uncertainty": self.card.ckm_uncertainty.as_mapping(),
        }

        def field_for_selection(key: str) -> Any:
            if len(self.datasets) == 1:
                return self.analysis[key]
            return {name: info[key] for name, info in self.datasets.items()}

        has_counting = any(
            info["likelihood_type"] == "poisson"
            for info in self.datasets.values()
        )
        has_gaussian = any(
            info["likelihood_type"] == "gaussian"
            for info in self.datasets.values()
        )
        units: dict[str, str] = {
            "Wilson_coefficients": "TeV^-2",
            "cross_sections": "fb",
        }
        if has_counting:
            units["yields"] = "events"
        if has_gaussian:
            units["unfolded_cross_sections"] = "fb"

        return {
            **build_info(),
            "git_hash": None,
            "card": card,
            "pdf_basis": pdf_basis(self.card.pdf_set),
            "datasets": {
                name: {
                    "run": info["run"],
                    "energy_TeV": info["energy_TeV"],
                    "status": info["status"],
                    "luminosity_fb_m1": info["luminosity_fb_m1"],
                    **(
                        {"report": info["report"], "spectrum": info["SM_composition"]}
                        if info["HEPData"] is None else {}
                    ),
                }
                for name, info in self.datasets.items()
            },
            "HEPData": field_for_selection("HEPData"),
            "input_sha256": field_for_selection("file_sha256"),
            "coefficients_TeV_m2": c.to_mapping(),
            "scale_GeV": c.scale_GeV,
            "units": units,
            "approximations": list(
                dict.fromkeys(
                    item
                    for info, t in zip(
                        self.datasets.values(), self.template_blocks, strict=True
                    )
                    for item in info["approximations"] + t.metadata["approximations"]
                )
            ),
        }

    def _result(
        self, c: Coefficients, k: Array, pdf: Any, experimental: Any
    ) -> dict[str, Any]:
        p, e = jnp.asarray(pdf), jnp.asarray(experimental)
        if p.shape != (k.shape[-1] - 1,) or e.shape != (self.model.n_experimental,):
            raise ValueError("Incorrect nuisance dimension")
        raw, mu, value = self.model.values(k, p, e)
        valid = bool(jnp.isfinite(value))

        def numbers(a: Array) -> list[float | None]:
            return [float(x) if np.isfinite(x) else None for x in np.asarray(a)]

        invalid = self.model.invalid_mask(mu)
        return {
            "valid": valid,
            "chi2": float(value) if valid else None,
            "labels": self.labels,
            "raw_dy_fb": numbers(raw),
            "dy_fb": numbers(final_dy(raw)),
            "reference_fb": numbers(final_dy(self.model.reference)),
            "ratio": numbers(dy_ratio(raw, self.model.reference)),
            "mean": numbers(mu),
            "clipped_bins": [
                s for s, x in zip(self.labels, np.asarray(raw), strict=True) if x < 0
            ],
            "invalid_bins": [
                s for s, bad in zip(self.labels, invalid, strict=True) if bad
            ],
            "pdf_nuisance": numbers(p),
            "experimental_nuisance": numbers(e),
            "experimental_nuisance_labels": self.model.nuisance_labels,
            "metadata": self.metadata(c),
        }

    def chi2(
        self,
        c: Coefficients,
        *,
        pdf: Any = None,
        experimental: Any = None,
        ckm: Any = None,
    ) -> float:
        """Return the fixed-nuisance deviance/chi^2 plus constraints, including +infinity.

        ckm gives explicit CKM parameters; the prior of the floating ones is included.
        """
        k = self.kernel(c, ckm)
        p = jnp.asarray(np.zeros(k.shape[-1] - 1) if pdf is None else pdf)
        e = jnp.asarray(
            np.zeros(self.model.n_experimental)
            if experimental is None
            else experimental
        )
        if p.shape != (k.shape[-1] - 1,) or e.shape != (self.model.n_experimental,):
            raise ValueError("Incorrect nuisance dimension")
        return float(self.model.values(k, p, e)[2]) + self.ckm_penalty(ckm)

    def evaluate(
        self,
        c: Coefficients,
        *,
        pdf: Any = None,
        experimental: Any = None,
        ckm: Any = None,
    ) -> dict[str, Any]:
        """Evaluate at fixed nuisance coordinates, defaulting to their central values.

        ckm gives explicit CKM parameters in the order of CKMInputs. The χ² includes the
        prior of the parameters that the card leaves floating.
        """
        k = self.kernel(c, ckm)
        result = self._result(
            c,
            k,
            np.zeros(k.shape[-1] - 1) if pdf is None else pdf,
            np.zeros(self.model.n_experimental)
            if experimental is None
            else experimental,
        )
        penalty = self.ckm_penalty(ckm)
        if penalty and result["valid"]:
            result["chi2"] += penalty
        if ckm is not None:
            result["ckm"] = CKMInputs(*(float(x) for x in ckm))._asdict()
            result["ckm_penalty"] = penalty
        result["profiled"] = []
        return result

    def fit_kernel(self, k: Array, *, multistart: bool = True) -> Profile:
        """Profile PDF and experimental nuisances for fixed kernels.

        Fixed kernels cannot follow floating CKM parameters: with profile_ckm use
        profile_point, which works for every card.
        """
        if self.ckm_model is not None:
            raise ValueError(
                "This card floats CKM parameters: use profile_point(coefficients)"
            )
        return self.model.profile(
            k,
            pdf_free=self.card.profile_pdf,
            exp_free=self.card.profile_experimental,
            multistart=multistart,
        )

    def profile_point(self, c: Coefficients, *, multistart: bool = True) -> Profile:
        """Fit every nuisance group selected by the card at fixed Wilson coefficients.

        Returns the compact fit: χ² with all constraint terms, the PDF and experimental
        coordinates, and the shifts of any floating CKM parameters.
        """
        if self.ckm_model is None:
            return self.fit_kernel(self.kernel(c), multistart=multistart)
        return self.ckm_model.profile(self._ckm_kernel(c), multistart=multistart)

    def profile(self, c: Coefficients) -> dict[str, Any]:
        """Profile the nuisance groups selected by the card at fixed Wilson coefficients."""
        best = self.profile_point(c)
        fitted = self._fitted_ckm(best)
        k = self.kernel(c, tuple(fitted["ckm"].values()) if fitted else None)
        result = self._result(c, k, best.pdf, best.experimental)
        if fitted and result["valid"]:
            result["chi2"] += fitted["ckm_penalty"]
        result.update(
            fitted,
            profiled=[
                name
                for name, on in (
                    ("PDF", self.card.profile_pdf),
                    ("experimental", self.card.profile_experimental),
                    ("CKM", bool(self.card.profile_ckm)),
                )
                if on
            ],
            gradient_norm=best.gradient_norm,
            starts=best.starts,
        )
        return result

    def _moved(
        self, c: Coefficients, keys: tuple[str, ...], values: tuple[float, ...]
    ) -> Coefficients:
        """Copy c with the real or imaginary part of each key set to the given value."""
        point = Coefficients(
            basis=c.basis, values=c.to_mapping(), scale_GeV=c.scale_GeV
        )
        for key, x in zip(keys, values, strict=True):
            name, sep, part = key.partition(".")
            old = point[name]
            if sep and part not in ("re", "im"):
                raise ValueError("Use .re or .im for a real scan coordinate")
            point[name] = complex(old.real, x) if part == "im" else complex(x, old.imag)
        return point

    def _line_kernel(
        self, point: Callable[[float], Coefficients], centre: float, step: float
    ) -> Callable[[float], Array]:
        """Signed kernels on a line of Wilson coefficients, exact for an affine point(x)."""
        k0, kp, km = [self.kernel(point(centre + s * step)) for s in (0.0, 1.0, -1.0)]
        linear, quad = (kp - km) / 2, (kp + km) / 2 - k0

        def kernel(x: float) -> Array:
            u = (x - centre) / step
            return k0 + u * linear + u * u * quad

        return kernel

    def _plane_kernel(
        self,
        point: Callable[[float, float], Coefficients],
        centre: tuple[float, float],
        step: tuple[float, float],
    ) -> Callable[[float, float], Array]:
        """Signed kernels on a plane of Wilson coefficients, exact for an affine point(x, y).

        The SM, interference and dimension-six square make each kernel a polynomial of degree
        at most two in the scan coordinates, fixed by six evaluations around the centre.
        """
        (cx, cy), (sx, sy) = centre, step
        k0, kp, kn, lp, ln, cross = [
            self.kernel(point(cx + a * sx, cy + b * sy))
            for a, b in (
                (0.0, 0.0),
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, 1.0),
                (0.0, -1.0),
                (1.0, 1.0),
            )
        ]
        i, j = (kp - kn) / 2, (lp - ln) / 2
        q, r = (kp + kn) / 2 - k0, (lp + ln) / 2 - k0
        h = cross - kp - lp + k0

        def kernel(x: float, y: float) -> Array:
            u, v = (x - cx) / sx, (y - cy) / sy
            return k0 + u * i + v * j + u * u * q + v * v * r + u * v * h

        return kernel

    def _check_affine(
        self,
        kernel: Callable[..., Array],
        point: Callable[..., Coefficients],
        probes: Sequence[tuple[float, ...]],
    ) -> None:
        """Compare the interpolated kernels with direct template evaluations off the nodes."""
        for probe in probes:
            truth = np.asarray(self.kernel(point(*probe)))
            scale = np.max(np.abs(truth), axis=(1, 2))
            error = np.max(np.abs(np.asarray(kernel(*probe)) - truth), axis=(1, 2))
            if np.any(~np.isfinite(error)) or np.any(error > 2e-10 * scale):
                raise ValueError(
                    "The scanned point is not an affine function of the scan coordinates"
                )

    def scan_1d(
        self,
        c: Coefficients,
        key: str,
        bounds: tuple[float, float],
        *,
        points: int = 51,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Scan a real Wilson coordinate in TeV⁻², preserving all found interval components."""

        def point(x: float) -> Coefficients:
            return self._moved(c, (key,), (x,))

        out = self._scan_kernel_line(
            self._line_kernel(point, 0.0, 1.0), point, bounds, points, confidence
        )
        return {**out, "coefficient": key, "metadata": self.metadata(c)}

    def _scan_kernel_line(
        self,
        kernel: Callable[[float], Array],
        point: Callable[[float], Coefficients],
        bounds: tuple[float, float],
        points: int,
        confidence: float,
    ) -> dict[str, Any]:
        """Profile along a line: interpolated kernels, or exact ones if CKM parameters float."""
        if self.ckm_model is not None:
            # The kernels depend on the CKM shifts: evaluate them at each trial point.
            return self.ckm_model.scan_profile_line(
                lambda x: self._ckm_kernel(point(x)),
                bounds,
                points=points,
                confidence=confidence,
            )[0]
        return self.model.scan_profile_line(
            kernel,
            bounds,
            points=points,
            confidence=confidence,
            pdf_free=self.card.profile_pdf,
            exp_free=self.card.profile_experimental,
        )[0]

    def scan_line(
        self,
        point: Callable[[float], Coefficients],
        bounds: tuple[float, float],
        *,
        points: int = 51,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Scan a line of Wilson coefficients, for directions that move several of them.

        point(x) returns the coefficients at scan coordinate x and must be affine in x, for
        example the same value for every lepton flavour. The result has the layout of
        scan_1d; ``points_TeV_m2`` records the coefficients at x = 0 and x = 1.
        """
        low, high = (float(b) for b in bounds)
        if not (np.isfinite([low, high]).all() and low < high):
            raise ValueError("Use finite increasing scan bounds")
        centre, half = (low + high) / 2, (high - low) / 2
        kernel = self._line_kernel(point, centre, half)
        self._check_affine(
            kernel, point, [(low + 0.37 * (high - low),), (low + 0.83 * (high - low),)]
        )
        out = self._scan_kernel_line(kernel, point, (low, high), points, confidence)
        return {
            **out,
            "points_TeV_m2": {
                "origin": point(0.0).to_mapping(),
                "x": point(1.0).to_mapping(),
            },
            "metadata": self.metadata(point(0.0)),
        }

    def _scan_kernel_plane(
        self,
        kernel: Callable[[float, float], Array],
        point: Callable[[float, float], Coefficients],
        axes: tuple[Any, Any],
        confidence: float,
        refine: bool,
    ) -> dict[str, Any]:
        """Profile on a plane: interpolated kernels, or exact ones if CKM parameters float."""
        if self.ckm_model is not None:
            profile = self.ckm_model.scan_profiles(
                lambda x, y: self._ckm_kernel(point(x, y)),
                axes=axes,
                pdf_free=True,
                exp_free=True,
            )
        else:
            profile = self.model.scan_profiles(
                kernel,
                axes=axes,
                pdf_free=self.card.profile_pdf,
                exp_free=self.card.profile_experimental,
            )
        return scan_plane(
            lambda x, y: profile(x, y).chi2, axes, confidence=confidence, refine=refine
        )

    def scan_2d(
        self,
        c: Coefficients,
        keys: tuple[str, str],
        axes: tuple[Any, Any],
        *,
        confidence: float = 0.95,
        refine: bool = True,
    ) -> dict[str, Any]:
        """Profile nuisances on two Wilson axes in TeV⁻² and return every contour path."""
        axes_seen = set()
        for key in keys:
            name, _, part = key.partition(".")
            probe = Coefficients(basis=c.basis)
            probe[name] = 1j if part == "im" else 1
            axes_seen.add((next(iter(probe.to_mapping())), part or "re"))
        if len(axes_seen) != 2:
            raise ValueError("Select distinct independent scan coordinates")

        def point(x: float, y: float) -> Coefficients:
            return self._moved(c, keys, (x, y))

        kernel = self._plane_kernel(point, (0.0, 0.0), (1.0, 1.0))
        return {
            **self._scan_kernel_plane(kernel, point, axes, confidence, refine),
            "coefficients": list(keys),
            "metadata": self.metadata(c),
        }

    def scan_plane(
        self,
        point: Callable[[float, float], Coefficients],
        axes: tuple[Any, Any],
        *,
        confidence: float = 0.95,
        refine: bool = True,
        expand: Sequence[float] = (1.0,),
        verify: int = 8,
    ) -> dict[str, Any]:
        """Profile nuisances on a plane of Wilson coefficients and return every contour path.

        point(x, y) returns the coefficients at the scan coordinates and must be affine in
        them. Use it for axes that move several coefficients together, such as W and Y or a
        lepton-flavour-universal coefficient; scan_2d covers two single coefficients.

        expand lists enlargement factors of the scan rectangle about its centre. They are
        tried in order until the confidence set no longer reaches the boundary; the last one
        is kept otherwise, with ``touches_bounds`` true and open paths ending on the boundary.

        verify is the number of vertices per boundary component, and the minimum, whose χ² is
        recomputed from the Warsaw coefficients with a fresh nuisance fit. A difference
        above 10⁻³ raises an error. Vertices are checked only with refine, which places
        them on the likelihood level. ``checks`` records the residuals and the number of closed
        and open components; ``points_TeV_m2`` records the coefficients at (0, 0), (1, 0)
        and (0, 1).
        """
        base = [np.asarray(a, dtype=float) for a in axes]
        factors = [float(f) for f in expand]
        if len(base) != 2 or not factors or any(f <= 0 for f in factors) or verify < 0:
            raise ValueError("Use two scan axes, positive expansions and verify >= 0")
        centre = [float(np.mean([a[0], a[-1]])) for a in base]
        half = [float(a[-1] - a[0]) / 2 for a in base]
        kernel = self._plane_kernel(point, (centre[0], centre[1]), (half[0], half[1]))
        self._check_affine(
            kernel,
            point,
            [
                (centre[0] - 0.26 * half[0], centre[1] + 0.42 * half[1]),
                (centre[0] + 0.66 * half[0], centre[1] - 0.62 * half[1]),
            ],
        )
        for factor in factors:
            grid = tuple(m + factor * (a - m) for a, m in zip(base, centre, strict=True))
            scan = self._scan_kernel_plane(kernel, point, grid, confidence, refine)
            if not scan["touches_bounds"]:
                break

        def direct(xy: Any) -> float:
            return self.profile_point(point(*xy)).chi2

        paths = scan["contours"]
        closed = [bool(np.array_equal(p[0], p[-1])) for p in paths]
        errors = [
            abs(direct(path[i]) - scan["chi2_min"] - scan["threshold"])
            for path, loop, cut in zip(
                paths, closed, scan["support_boundary_vertices"], strict=True
            )
            for i in np.linspace(0, len(path) - 1 - int(loop), verify, dtype=int)
            if refine and i not in cut
        ]
        best_error = abs(direct(scan["best"]) - scan["chi2_min"]) if verify else None
        if verify and max([best_error, *errors]) > 1e-3:
            raise ArithmeticError(
                "Fresh nuisance fits disagree with the scanned confidence boundary"
            )
        return {
            **scan,
            "expansion": factor,
            "checks": {
                "closed_components": int(sum(closed)),
                "open_components": int(len(closed) - sum(closed)),
                "direct_vertices_per_component": verify,
                "max_direct_vertex_delta_chi2_error": max(errors, default=None),
                "direct_minimum_chi2_difference": best_error,
            },
            "points_TeV_m2": {
                "origin": point(0.0, 0.0).to_mapping(),
                "x": point(1.0, 0.0).to_mapping(),
                "y": point(0.0, 1.0).to_mapping(),
            },
            "metadata": self.metadata(point(0.0, 0.0)),
        }
