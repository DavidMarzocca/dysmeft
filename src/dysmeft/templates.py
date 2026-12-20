"""Inclusive mass-basis neutral- and charged-current templates, in fb."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from .flavour import Contacts


class _CountingResponses:
    """PDF-specific process log responses for Poisson counting datasets."""

    metadata: dict[str, Any]
    log_response: np.ndarray | None
    nuisance_labels: np.ndarray | None

    def _read_responses(self, data: Mapping[str, Any]) -> None:
        self.log_response = data.get("log_response")
        self.nuisance_labels = data.get("nuisance_labels")
        if (self.log_response is None) != (self.nuisance_labels is None):
            raise ValueError("A template log response must specify its nuisance labels")

    def responses(self, data: Mapping[str, Any]) -> np.ndarray | None:
        """Select the fitted PDF set's log responses, or the dataset-wide matrix."""
        if self.log_response is None:
            return data.get("log_response")
        labels = data.get("nuisance_labels")
        if (
            labels is None
            or self.nuisance_labels is None
            or not np.array_equal(self.nuisance_labels, labels)
        ):
            raise ValueError("Template and dataset nuisance labels disagree")
        expected = (
            len(self.metadata["labels"]),
            1 + data["background_components"].shape[1],
            len(labels),
        )
        if (
            self.log_response.shape != expected
            or not np.isfinite(self.log_response).all()
        ):
            raise ValueError(
                "Invalid template log response on bin, process and nuisance axes"
            )
        return self.log_response


class NCTemplates(_CountingResponses):
    """Signed NC kernels for a labelled set of flavour-conserving dilepton bins."""

    def __init__(
        self, path: Path, labels: Sequence[str], leptons: Sequence[int]
    ) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.metadata: dict[str, Any] = json.loads(str(data["metadata"]))
            if list(labels) != self.metadata["labels"] or len(set(labels)) != len(
                labels
            ):
                raise ValueError(
                    "Data and template bin labels must agree uniquely and in order"
                )
            self._read_responses(data)
            self.layout = data["coordinates"].tolist()
            self.linear_x = jnp.asarray(data["linear_x"])
            self.x, self.y, self.slot = jnp.asarray(data["quadratic_terms"].T)
            self.a, self.b = jnp.asarray(data["pdf_a"]), jnp.asarray(data["pdf_b"])
            self.s, self.l, self.q = (
                jnp.asarray(data[k], dtype=jnp.float64) for k in ("S", "L", "Q")
            )
        self.dimension = int(self.metadata["hessian_dimension"])
        if self.s.shape != (len(labels), self.dimension * (self.dimension + 1) // 2):
            raise ValueError("Unexpected packed PDF matrix shape")
        for axis, expected in zip(
            (self.a, self.b), np.triu_indices(self.dimension), strict=True
        ):
            np.testing.assert_array_equal(axis, expected)
        ref = np.asarray(self.s[:, 0])
        bad = ~np.isfinite(ref) | (ref <= 0)
        if np.any(bad):
            raise ValueError(
                f"Undefined clipped central DY reference in bins {np.asarray(labels)[bad].tolist()}"
            )
        self.reference: Array = self.s[:, 0]
        # Flatten the public Neutral tuple in its declared order, first up then down.
        offsets = {}
        cursor = 0
        for family, nq in (("up", 2), ("down", 3)):
            for current in ("V", "S", "T"):
                shape = (2, 2, 3, 3, nq, nq) if current == "V" else (3, 3, nq, nq)
                offsets[family, current] = (cursor, shape)
                cursor += int(np.prod(shape))
        ix = []
        for p in leptons:
            row = []
            for family, current, i, j, _ in self.layout:
                pos, shape = offsets[family, current[0]]
                chir = tuple("LR".index(h) for h in current[1:])
                row.append(
                    pos
                    + np.ravel_multi_index((*chir, p - 1, p - 1, int(i), int(j)), shape)
                )
            ix.append(row)
        self.indices = jnp.asarray(ix)
        self.imag = jnp.asarray([r[-1] == "im" for r in self.layout])

    def coordinates(self, contacts: Contacts) -> Array:
        """Return real mass-basis ε in TeV⁻² for the lepton flavour of each bin."""
        flat = jnp.concatenate(
            [part.ravel() for family in (contacts.up, contacts.down) for part in family]
        )
        z = flat[self.indices]
        return jnp.where(self.imag, z.imag, z.real)

    def packed(self, eps: Array, *, quadratic: bool = True) -> Array:
        """Return the symmetric upper triangle before PDF contraction or clipping."""
        kernel = self.s + jnp.einsum("ix,ixp->ip", eps[:, self.linear_x], self.l)
        if quadratic:
            weights = (
                jnp.zeros(self.q.shape[:2], dtype=eps.dtype)
                .at[:, self.slot]
                .add(eps[:, self.x] * eps[:, self.y])
            )
            kernel = kernel + jnp.einsum("ix,ixp->ip", weights, self.q)
        return kernel

    def matrix(self, packed: Array) -> Array:
        """Expand a symmetric PDF form to (bin, A, B), including its signed entries."""
        mat = jnp.zeros(
            (len(packed), self.dimension, self.dimension), dtype=packed.dtype
        )
        return mat.at[:, self.a, self.b].set(packed).at[:, self.b, self.a].set(packed)

    def bin_kernel(
        self, contacts: Contacts, vckm: Array, *, quadratic: bool = True
    ) -> Array:
        """Return signed bin-by-PDF matrices in fb before PDF contraction."""
        del vckm
        return self.matrix(
            self.packed(self.coordinates(contacts), quadratic=quadratic)
        )


class CCTemplates(_CountingResponses):
    """CKM-free signed CC kernels for charged-lepton plus neutrino bins.

    Unfolded measurements use them with `GaussianModel`; reconstructed counting
    searches use them with `CountingModel` and optional PDF-specific responses.
    """

    def __init__(
        self,
        path: Path,
        labels: Sequence[str],
        leptons: Sequence[int],
        charges: Sequence[int],
        reference_vckm: Array,
    ) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.metadata: dict[str, Any] = json.loads(str(data["metadata"]))
            if list(labels) != self.metadata["labels"] or len(set(labels)) != len(
                labels
            ):
                raise ValueError(
                    "Data and template bin labels must agree uniquely and in order"
                )
            pairs = np.asarray(data["quark_pairs"], dtype=int)
            expected_pairs = np.array(
                [(i, j) for i in range(3) for j in range(2)], dtype=int
            )
            if not np.array_equal(pairs, expected_pairs):
                raise ValueError("Unexpected CC quark pair layout")
            self.a, self.b = jnp.asarray(data["pdf_a"]), jnp.asarray(data["pdf_b"])
            self.s, self.l, self.q = (
                jnp.asarray(data[k], dtype=jnp.float64) for k in ("S", "L", "Q")
            )
            if "charges" in data:
                np.testing.assert_array_equal(data["charges"], np.asarray(charges))
            self._read_responses(data)
        self.dimension = int(self.metadata["hessian_dimension"])
        n_bins = len(labels)
        n_pack = self.dimension * (self.dimension + 1) // 2
        if (
            self.s.shape != (n_bins, 6, n_pack)
            or self.l.shape != (n_bins, 12, n_pack)
            or self.q.shape != (n_bins, 24, n_pack)
        ):
            raise ValueError("Unexpected packed CC template shape")
        for axis, expected in zip(
            (self.a, self.b), np.triu_indices(self.dimension), strict=True
        ):
            np.testing.assert_array_equal(axis, expected)
        lep = np.asarray(leptons, dtype=int)
        chg = np.asarray(charges, dtype=int)
        if (
            lep.shape != (n_bins,)
            or chg.shape != (n_bins,)
            or not np.all((lep >= 1) & (lep <= 3))
            or not np.all(np.isin(chg, (-1, 0, 1)))
        ):
            raise ValueError("Invalid CC lepton flavour or electric charge array")
        self.lepton_idx = jnp.asarray(lep - 1)
        self.charges = jnp.asarray(chg)
        self.di = jnp.asarray(pairs[:, 0])
        self.uj = jnp.asarray(pairs[:, 1])

        v_ref = jnp.asarray(reference_vckm, dtype=jnp.complex128)
        ref_w = jnp.abs(v_ref[self.uj, self.di]) ** 2
        self.reference: Array = jnp.einsum("k,ik->i", ref_w, self.s[:, :, 0])
        ref_np = np.asarray(self.reference)
        bad = ~np.isfinite(ref_np) | (ref_np <= 0)
        if np.any(bad):
            raise ValueError(
                f"Undefined clipped central CC SM reference in bins {np.asarray(labels)[bad].tolist()}"
            )

    def packed(
        self, contacts: Contacts, vckm: Array, *, quadratic: bool = True
    ) -> Array:
        """Contract CKM-free CC kernels with the requested CKM and contacts."""
        v = jnp.asarray(vckm, dtype=jnp.complex128)
        v_ji = v[self.uj, self.di]  # shape (6,)
        sm_w = jnp.abs(v_ji) ** 2

        cc = contacts.cc
        r = self.lepton_idx  # shape (n_bins,)
        # SM-EFT interference uses diagonal neutrino flavour p = r.
        v_diag = cc.vector[r[:, None], r[:, None], self.di[None, :], self.uj[None, :]]
        z = v_ji[None, :] * v_diag
        lin_w = jnp.stack((z.real, z.imag), axis=-1).reshape(len(r), 12)

        kernel = jnp.einsum("k,ikp->ip", sm_w, self.s) + jnp.einsum(
            "ix,ixp->ip", lin_w, self.l
        )
        if quadratic:
            # Sum incoherently over all three unobserved neutrino flavours p = 0,1,2.
            ev = cc.vector[:, r[:, None], self.di[None, :], self.uj[None, :]]
            esl = cc.scalar_ledq[:, r[:, None], self.di[None, :], self.uj[None, :]]
            esr = cc.scalar_lequ[:, r[:, None], self.di[None, :], self.uj[None, :]]
            et = cc.tensor[:, r[:, None], self.di[None, :], self.uj[None, :]]
            w_v = jnp.sum(jnp.abs(ev) ** 2, axis=0)
            w_s = jnp.sum(jnp.abs(esl) ** 2 + jnp.abs(esr) ** 2, axis=0)
            w_t = jnp.sum(jnp.abs(et) ** 2, axis=0)
            w_st = jnp.sum((esr * jnp.conj(et)).real, axis=0)
            quad_w = jnp.stack((w_v, w_s, w_t, w_st), axis=-1).reshape(len(r), 24)
            kernel = kernel + jnp.einsum("ix,ixp->ip", quad_w, self.q)
        return kernel

    def matrix(self, packed: Array) -> Array:
        """Expand a symmetric PDF form to (bin, A, B), including its signed entries."""
        mat = jnp.zeros(
            (len(packed), self.dimension, self.dimension), dtype=packed.dtype
        )
        return mat.at[:, self.a, self.b].set(packed).at[:, self.b, self.a].set(packed)

    def bin_kernel(
        self, contacts: Contacts, vckm: Array, *, quadratic: bool = True
    ) -> Array:
        """Return signed bin-by-PDF matrices in fb before PDF contraction."""
        return self.matrix(self.packed(contacts, vckm, quadratic=quadratic))
