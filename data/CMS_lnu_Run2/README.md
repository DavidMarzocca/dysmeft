# CMS lnu Run 2 (`CMS_lnu_Run2`)

Reconstructed transverse-mass counts of the CMS Run 2 search in the lepton plus missing transverse momentum final state, for electrons and muons.

| | |
| --- | --- |
| Reference | CMS-EXO-19-017, [arXiv:2202.06075](https://arxiv.org/abs/2202.06075), JHEP 07 (2022) 067 |
| Data | pp collisions at 13 TeV, 2016–2018, 138 fb⁻¹ (years summed by CMS) |
| Final states | eν, μν, both charges summed |
| Observable | Reconstructed m_T, from 520 GeV (e) and 513 GeV (μ) to 7 TeV |
| Bins | 38 (21 electron and 17 muon bins), none empty |
| Likelihood | Poisson counts; CKM-free charged-current templates rescale the W yield |
| Dataset nuisances | 12 Gaussian coordinates acting on the individual processes |
| Public record | [HEPData v1](https://doi.org/10.17182/hepdata.106058.v1), Tables 8 and 9; [CMS Figure 4](https://cms-results.web.cern.ch/cms-results/public-results/publications/EXO-19-017/index.html) |
| Overlap group | See `card.yaml`; no events shared with the ℓℓ modules (second-lepton veto) |

## Data and binning

* **Sample.** Exactly one electron (p_T > 240 GeV in 2017–2018, |η| < 1.40 or 1.57–2.50) or muon (p_T > 53 GeV, |η| < 2.4), no second lepton with p_T > 25 GeV, 0.4 < p_T/p_T^miss < 1.5 and Δφ(ℓ, p_T^miss) > 2.5. Muon events with more than five jets or a b-tagged leading jet are removed. CMS sums the three years in the published spectra.
* **Observable.** Reconstructed m_T from HEPData Tables 8 (electrons, 40 GeV bins) and 9 (muons, 98.29 GeV bins). The lepton p_T and p_T^miss spectra of Tables 4–7 describe the same events and are not used: m_T is the observable CMS fits and the one least affected by the W recoil.
* **Range and bins.** Electrons from 520 GeV and muons from 513.1 GeV, the first native edges above the 2017–2018 electron threshold (500 GeV). Native bins are merged by a rule using only the SM expectation: each bin is at least 7% of its lower edge wide and contains at least 1.5 expected events; the last bin extends to 7 TeV. This gives 21 electron and 17 muon bins (labels `e__mT520.0to560.0`, …, `mu__mT2675.4to7000.0`), no empty bin, and 12,795 and 14,287 observed events.
* **Composition.** The total SM of each native bin is the HEPData column. Its split into W boson, top, diboson, QCD and Z/γ*→ℓℓ is read from the vector paths of CMS Figure 4. The digitised total equals the HEPData SM within its quoted precision in every bin. W is 87–88% of the SM at 0.5 TeV and above 95% beyond 2 TeV.

## Likelihood

The mean of bin I is

μ_I = N_I^W R_I(C, λ) e^{(Lξ)_{I,W}} + Σ_p N_I^p e^{(Lξ)_{I,p}},  p ∈ {top, diboson, QCD, Z},

with a Poisson term per bin, the shared proton Hessian vector λ and 12 standard-normal coordinates ξ. R_I is the ratio of the signed Born CC cross section in the reconstructed m_T range and lepton acceptance at the requested Wilson coefficients, CKM and λ to its value at C = 0, the reference CKM and λ = 0, clipped once in the final bin. At Born level p_T = m_T/2, so the p_T, balance, Δφ, jet and veto requirements are automatically satisfied. Lepton efficiencies, resolution, recoil, p_T^miss and higher orders enter only through the CMS yields and are assumed to factorise.

The nominal ratio omits transverse-mass smearing. To estimate its effect, we considered Gaussian smearing of the muon curvature $q/p_T$ with relative width $\sigma(q/p_T)/|q/p_T| = s\,p_T/\mathrm{TeV}$. For a unit charge and $s=0.06$, the absolute width is $0.06~\mathrm{TeV}^{-1}$, so the relative width is 6% at 1 TeV and 12% at 2 TeV. This illustrative model neglects recoil and missing-momentum resolution. The muon momentum-scale nuisance below describes a separate effect.

In the last muon bin, smearing reduces the magnitudes of the linear and quadratic contributions of `Clq3_2211` to R_I by 5.8% and 9.6% relative to the Born values for $s=0.06$. The reductions are 2.7% and 4.6% for $s=0.04$, and 14.7% and 23.8% for $s=0.10$. An illustrative 2% Gaussian smearing of $m_T$ changes both terms by less than 0.5%.

| Coordinate | Processes | Size |
|---|---|---|
| `luminosity` | W, top, diboson, Z | 2.4% (2016 2.5%, 2017 2.3%, 2018 2.5%, fully correlated) |
| `w_higher_order` | W | 4% to 19% between M = 0.2 and 6 TeV (CMS §6), at the W-weighted mean m_T |
| `electron_scale` | all, electron bins | 0.1% (barrel) / 0.3% (endcap) m_T shift on a smooth fit of the SM spectrum |
| `electron_efficiency` | MC processes, electron bins | identification 1–3% (barrel) and 2–5% (endcap) at p_T = m_T/2, trigger 0.5/1.1% |
| `muon_scale` | all, muon bins | curvature-like p_T shift, 4% at p_T = 2 TeV (2017 and 2018 values) |
| `muon_efficiency` | MC processes, muon bins | 2% (proxy for the published 0.4–2.1% identification and 0.5–8% trigger ranges) |
| `top/diboson/z_normalisation` | each process | 10% (proxy) |
| `qcd_normalisation` | QCD | 50% (proxy) |
| `residual_e`, `residual_mu` | all, one flavour | closes the HEPData SM band after the sources above and the W PDF band; about 8–9% at 0.5 TeV, falling with m_T |

All coordinates are coherent across bins and independent of the other datasets. The CMS NNPDF3.1 PDF uncertainty is not used; the shared Hessian provides it. Each template stores the responses for its PDF set (the residual depends on its W PDF band); `yields.npz` stores the PDF4LHC21_40 matrix.

## Files

| File | Contents |
|---|---|
| `yields.npz` | `labels`, `observed`, `lepton` (1 = e, 2 = μ), `charge` (0 = summed), `mt_bounds_GeV`, `native_bins`, `dy` (the rescaled W yield), `non_dy`, `background_components` (top, diboson, QCD, Z), `process_labels`, `nuisance_labels`, `log_response` (bin, process, source), `sm_hepdata`, `sm_err_hepdata_linear` and `_quadrature` (native-bin bands summed both ways), `digitisation_readout` (events) |
| `PDF4LHC21_40.npz`, `CT18NNLO_sym.npz` | CKM-free charge-summed `S` (fb), `L` (fb TeV²), `Q` (fb TeV⁴) per quark pair and packed PDF entry, `log_response`, `nuisance_labels`, `ct18_midpoint_sm_relative` (CT18), metadata with inputs and approximations |
| `card.yaml` | sources, selection, nuisance sizes, approximations, hashes |

## Approximations

* **Rescaling.** The Born-level ratio rescales the reconstructed W yield, so detector effects and higher orders are assumed to factorise from the EFT dependence. The W → τν feed-down inside the W yield is rescaled with the ratio of the observed lepton flavour. The other processes are fixed.
* **Muon resolution.** No nuisance parameter accounts for the effect of resolution on the Born ratio (see Likelihood).
* **Uncertainty model.** The process normalisations are proxies, and the correlation between bins of the residual coordinates is not published; they are taken as coherent in each flavour.
* **Angular acceptance.** Scalar–tensor interference is odd in the cosine of the partonic scattering angle. At fixed longitudinal boost $Y$, reversing that cosine changes the laboratory lepton pseudorapidity from $Y+\eta^\ast$ to $Y-\eta^\ast$, where $\eta^\ast$ is the lepton pseudorapidity in the partonic centre-of-mass frame. The two values can have different magnitudes, so a cut on $|\eta_\ell|$ can accept just one of them. We retain the interference for both electrons and muons. The electron selection also excludes the symmetric transition region $1.40<|\eta_e|<1.57$ specified by CMS.

## Check the installed inputs

With the public package installed, this reads only packaged resources. It checks the inputs and the central prediction and profiles the electron triplet coefficient with PDFs and all CMS nuisances free (down basis, linear + quadratic terms).

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "CMS_lnu_Run2"
fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,)))
sm = dy.Coefficients(basis="down")
with as_file(files("dysmeft.data").joinpath(name, "yields.npz")) as path:
    with np.load(path, allow_pickle=False) as data:
        assert data["labels"].tolist() == fit.analysis["labels"]
        assert data["observed"].sum() == 27082
        np.testing.assert_allclose(fit.evaluate(sm)["mean"], data["dy"] + data["non_dy"])
scan = fit.scan_1d(sm, "Clq3_1111", (-0.01, 0.01), points=41)
print(scan["intervals"])  # about [[-0.00163, 0.00389]] TeV^-2 at 95% CL
```

Set `pdf_set="CT18NNLO_sym"` on the card to repeat with CT18. Add `"ATLAS_lnu_Run2"` to `analyses` for the CC-only combination or use the default card for the global fit.
