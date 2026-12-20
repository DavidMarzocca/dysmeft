# CMS taunu Run 2 (`CMS_taunu_Run2`)

Reconstructed transverse-mass counts of the CMS Run 2 search in the hadronic τ plus missing transverse momentum final state, kept per data-taking year.

| | |
| --- | --- |
| Reference | CMS-EXO-21-009, [arXiv:2212.12604](https://arxiv.org/abs/2212.12604), JHEP 09 (2023) 051 |
| Data | pp collisions at 13 TeV, 2016–2018, 138 fb⁻¹ |
| Final state | τ_h + p_T^miss, both charges summed, inclusive in jets |
| Observable | Reconstructed m_T, from 320 GeV (2016) or 360 GeV (2017, 2018) to 6 TeV |
| Bins | 52 (18 for 2016, 17 each for 2017 and 2018), none empty |
| Likelihood | Poisson counts; CKM-free charged-current τν templates from showered events rescale the W yield |
| Dataset nuisances | 52 log-normal coordinates from the published background covariance |
| Public record | [HEPData v1](https://doi.org/10.17182/hepdata.135472.v1); nothing is digitised |
| Overlap group | `CMS_Run2_CC_tau` (default member); the earlier CMS search arXiv:1807.11421 uses the 2016 data |

## Data and binning

* **Sample.** One hadronic τ candidate (τ_h) with |η| < 2.1 and p_T > 130 GeV (2016) or 190 GeV (2017–2018), p_T^miss > 200 GeV, 0.7 < p_T(τ_h)/p_T^miss < 1.3 and Δφ(τ_h, p_T^miss) > 2.4. Events with a loosely identified electron or muon are vetoed, so the sample shares no events with the ℓν and ℓℓ modules.
* **Observable.** Reconstructed m_T = √(2 p_T(τ_h) p_T^miss (1 − cos Δφ)) with edges 320, 360, …, 800 (40 GeV steps), 900, 1000, 1250, 1500, 1800 and 6000 GeV.
* **One set of bins per year.** CMS published the background and data yields per data-taking year together with their covariance (the input of its simplified likelihood). The module keeps them separate: 18 bins for 2016 (from 320 GeV) and 17 each for 2017 and 2018 (from 360 GeV), 52 bins in this order, with labels `tau_2016__mT320to360`, …, `tau_2018__mT1800to6000`. The published uncertainties of different years are nearly uncorrelated (correlation 0.02–0.13 in the same m_T bin) and the τ_h threshold differs by year, so summing the years would discard information. Observed events: 1228 (2016), 1107 (2017) and 1547 (2018), against 1096.7, 1248.1 and 1607.4 expected; no bin is empty.
* **Composition.** The total background of each bin and year is the HEPData simplified-likelihood yield. Its split into W boson, misidentified τ_h (jets, measured in data), Drell–Yan, top and diboson is published only for the sum of the years (Figure 4 table); those bin-wise fractions are applied to each year. W is 53% of the background at 320–360 GeV and 77–83% above 1 TeV; misidentified τ_h is 35–42% below 560 GeV and 13–21% above 1 TeV. The year sums of the per-year yields reproduce the Figure 4 data exactly and its background within 0.2–0.7%.

## Likelihood

The mean of bin I is

μ_I = [ N_I^W R_I(C, λ) + Σ_p N_I^p ] e^{(Fξ)_I},  p ∈ {misidentified τ_h, Drell–Yan, top, diboson},

with a Poisson term per bin, the shared proton Hessian vector λ and 52 standard-normal coordinates ξ. F is the log-normal factor of the published 52 × 52 covariance, acting on the total expectation (the same construction as `CMS_ll_Run2`). It contains every CMS source, including the 100% normalisation uncertainty of the misidentified-τ_h background, which dominates at low m_T (25–50% per bin and year), and the PDF uncertainty of the simulated backgrounds, which cannot be separated. The W PDF uncertainty is therefore partly counted twice when the shared Hessian is profiled.

**The covariance acts on the total expectation.** CMS publishes one covariance for the total background, not one per process. Because F multiplies the total expectation, an EFT change of the W yield inherits the relative uncertainty of the whole background, including that of the misidentified-τ_h component. Assigning parts of the matrix to individual processes would need information CMS did not publish. With the uncertainty in absolute events instead (`experimental_model="additive"` in the card), the EFT change of the W yield carries no uncertainty, although the W uncertainties (τ_h identification and trigger, energy scales, PDFs in the tail) scale with it; that option is not recommended for this dataset.

R_I is the ratio of the signed particle-level fiducial τ_h + p_T^miss cross section in bin I, with the selection of its year, at the requested Wilson coefficients, CKM and λ to its value at C = 0, the reference CKM and λ = 0, clipped once in the final bin. Only the W yield is rescaled. Detector efficiencies, resolution, pileup and higher-order corrections enter only through the CMS yields and are assumed to factorise.

## Templates

`PDF4LHC21_40.npz` and `CT18NNLO_sym.npz` have the layout of the other charged-current modules (CKM-free `S`, `L`, `Q` per quark pair (d_i, u_j) and packed PDF entry, lepton index 3, both charges summed) and are read by `CCTemplates` without any change. They differ in how they are built:

* **Showered events.** LO q q̄′ → τν with the project's mass-basis contact UFO in MadGraph5_aMC@NLO 3.5.3 (five flavours, ungrouped subprocesses, μ_F = √ŝ), showered, hadronised and decayed with Pythia 8.312; 12 M events in ten overlapping m_τν samples per quark pair and structure, from 320 GeV to above 3 TeV. Without initial-state radiation p_T^miss equals the visible τ_h p_T and m_T = x · m_T^Born (x the visible momentum fraction), so p_T^miss > 200 GeV implies m_T > 400 GeV: the bins below 400 GeV and the efficiency of the balance cuts exist only through the shower recoil. The shower lowers the fiducial rate above 400 GeV by 16–22% for the d u initial state and by 22–30% for b c, so its effect does not cancel in R.
* **τ polarisation.** The SM and vector contacts produce a left-handed τ⁻; scalar and tensor contacts a right-handed τ⁻. The two classes do not interfere for massless quarks. Hadronic τ decays follow the generated helicity, so the visible momentum fraction, and with it the acceptance and the m_T shape, differs between the classes. Every slot of the layout (SM and linear terms; vector, scalar, tensor and scalar–tensor squares) belongs to one class.
* **Reweighting.** Each class is generated once per quark pair from a contact-only process and reweighted to the other terms of its class with analytic functions of ŝ and the scattering angle, times the two-beam Hessian PDF products in the symmetric packing ½(f₁ᴬf₂ᴮ + f₁ᴮf₂ᴬ). Only ν_τ is generated; the reader sums the three neutrino flavours with the same kernels.
* **Normalisation.** MadEvent's unweighting may drop up to 1% of a sample's cross section, and it removes 2–3% of the d u events below 650 GeV (0.1–1% for the other quark pairs). The events are therefore normalised to the analytic LO spectrum of the generated contact process in strata of τ charge and m_τν at most 5% wide, not to the MadGraph sample cross sections. This changes the central SM reference by −0.3% to +1.4% per bin and the 95% bounds by less than 0.1%.
* The selection is applied to the visible τ_h momentum and the summed neutrino momentum. The light-lepton and second-τ_h vetoes and the detector response are not emulated.

## Files

| File | Contents |
|---|---|
| `yields.npz` | `labels`, `observed`, `lepton` (3), `charge` (0 = summed), `year`, `mt_bounds_GeV`, `dy` (the rescaled W yield), `non_dy`, `background_components` (misidentified τ_h, Drell–Yan, top, diboson), `process_labels`, `covariance` (events², total background), `process_fractions` (the year-summed fractions applied to each year) |
| `PDF4LHC21_40.npz`, `CT18NNLO_sym.npz` | CKM-free charge-summed `S` (fb), `L` (fb TeV²), `Q` (fb TeV⁴) per quark pair and packed PDF entry, hadronic branching fraction included; metadata with inputs, samples and approximations |
| `card.yaml` | sources, selection, approximations, hashes |

## Numerical precision and approximations

- **Inputs.** The Figure 4 components sum to the tabulated total within 4 × 10⁻⁵, the per-year yields sum to the Figure 4 data exactly, and the central EFT/SM ratio is one to 10⁻¹⁴ for both PDF sets.
- **Monte Carlo precision.** The central SM reference has a statistical precision of 10% (2016, 320–360 GeV), 8% (2017–2018, 360–400 GeV), 4% (2016, 360–400 GeV), 1.4–2.1% from 400 to 800 GeV and below 1% above. No template uncertainty enters the likelihood.
- **Threshold bins.** The selection puts the maximum of the particle-level spectrum at m_T ≈ 400 GeV. Below it, part of the reconstructed yield comes from events outside the particle-level bin, moved across the thresholds by the detector resolution, while R_I is computed inside the bin. This concerns the two 2016 bins below 400 GeV, which carry 35–52% uncertainties. They are kept because they constrain the normalisation of the misidentified-τ_h background.
- **Factorisation.** LO hard process, with the CMS higher-order corrections and detector efficiency assumed to factorise from the EFT dependence; no detector simulation.
- **Composition.** The process split of each year follows the sum of the years, and the misidentified-τ_h background is fixed.
- **Covariance.** The published covariance is a Gaussian summary of the CMS nuisance model and contains a PDF component that is counted in addition to the shared Hessian. Experimental nuisances are independent of those of the other datasets.
- **Scale of the coefficients.** As everywhere in this package, the coefficients are Warsaw coefficients at the scale of the data (nominal 2 TeV) without running. A comparison with low-energy b → c τ ν results needs their evolution to m_b.

## Check the installed inputs

With the public package installed, this reads only packaged resources. It checks the inputs and the central prediction and profiles the τ triplet coefficient with PDFs and all CMS coordinates free (down basis, linear + quadratic terms).

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "CMS_taunu_Run2"
fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,)))
sm = dy.Coefficients(basis="down")
with as_file(files("dysmeft.data").joinpath(name, "yields.npz")) as path:
    with np.load(path, allow_pickle=False) as data:
        assert data["labels"].tolist() == fit.analysis["labels"]
        assert data["observed"].sum() == 3882
        np.testing.assert_allclose(fit.evaluate(sm)["mean"], data["dy"] + data["non_dy"])
print(fit.profile(sm)["chi2"])  # 28.29 for 52 bins
scan = fit.scan_1d(sm, "Clq3_3311", (-0.02, 0.03), points=41)
print(scan["intervals"])  # about [[-0.0036, 0.0111]] TeV^-2 at 95% CL
```

Set `pdf_set="CT18NNLO_sym"` on the card to repeat with CT18. Add `"ATLAS_tautau_Run2"` to `analyses` for the τ-sector combination or use the default card for the global fit.
