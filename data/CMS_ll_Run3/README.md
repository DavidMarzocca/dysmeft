# CMS ll Run 3 (`CMS_ll_Run3`)

High-mass dielectron and dimuon counts of the preliminary CMS Run 3 dilepton resonance search, in bins of reconstructed invariant mass.

| | |
| --- | --- |
| Reference | [CMS-PAS-EXO-25-021](https://inspirehep.net/literature/3161109) (preliminary, not on arXiv) |
| Data | pp collisions at 13.6 TeV, 2022–2025, 283 fb⁻¹ |
| Final states | ee, μμ |
| Observable | Reconstructed m_ℓℓ, 0.5–6 TeV |
| Bins | 116 (58 per flavour), 15 of them with zero observed events |
| Likelihood | Poisson counts; neutral-current templates folded with the CMS efficiency and mass resolution |
| Dataset nuisances | 18 Gaussian coordinates acting on the individual processes |
| Public record | Figure 1 and auxiliary figures of the [CMS release](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/index.html); no HEPData record |
| Overlap group | See `card.yaml`; the 2022–2023 sample of CMS EXO-25-001 shares events with this dataset |

The likelihood uses the inclusive reconstructed invariant-mass spectra of Figure 1 and retains the absolute SM prediction in each bin. The CMS resonance search itself uses detector categories and local fits around each tested mass. [CMS release](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/index.html) · [Analysis note, §§4–9](https://cds.cern.ch/record/2961528)

## Data and binning

Figure 1a gives `ee` and Figure 1b gives `mumu`. Each spectrum sums the years, detector categories and both signs of the decay angle. Electrons have $p_T>35$ GeV and $|\eta_\mathrm{SC}|<1.44$ or $1.57<|\eta_\mathrm{SC}|<2.50$, with at least one barrel electron. Both charge combinations enter. Muons have $p_T>25$ GeV and $|\eta|<2.4$, opposite charges and a three-dimensional opening angle below $\pi-0.02$. The dimuon barrel–barrel category requires both muons to have $|\eta|<1.2$. [CMS event selection and spectra](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/index.html)

Both channels use the following **58 original bins**, including empty bins. The last interval ends at the plotted 6000 GeV edge. CMS gives no overflow convention there.

| Reconstructed mass range (GeV) | 500–600 | 600–900 | 900–1100 | 1100–2000 | 2000–3000 | 3000–4000 | 4000–6000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bin width (GeV) | 20 | 30 | 40 | 50 | 100 | 200 | 400 |
| Bins per channel | 5 | 10 | 5 | 18 | 10 | 5 | 5 |

| Channel | Observed | SM expectation | Empty bins | Observed in 3–6 TeV | SM in 3–6 TeV |
| --- | ---: | ---: | ---: | ---: | ---: |
| ee | 20,217 | 20,635.83 | 7 | 4 | 2.902 |
| μμ | 29,697 | 29,075.26 | 8 | 6 | 3.082 |

All 116 counts and component yields were digitised from the CMS vector PDFs. No public numerical spectrum, continuum covariance or workspace exists for this report (HEPData, the CMS release, INSPIRE/CDS and DataCite, checked on 23 November 2026). Axis ticks calibrate the logarithmic plot coordinates. Each black marker fixes a unique integer after converting events/GeV to events using its own bin width. One event would be visible even in the widest bin. The PNGs confirm all 101 positive markers, and the ten event masses listed in PAS §9 reproduce the observed tail bin by bin. [Figure 1a, ee](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure_001-a.pdf) · [Figure 1b, μμ](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure_001-b.pdf) · [INSPIRE record](https://inspirehep.net/literature/3161109)

The three filled step boundaries give the total $B$, cumulative non-DY $O$, and jets $J$ in events. Subtraction gives DY $D=B-O$ and top plus dibosons $T=O-J$. CMS groups $t\bar t$, $tW$, $WW$, $WZ$ and $ZZ$ in $T$. Jets include misidentified and nonprompt leptons estimated from data. The blue DY group includes unresolved $\tau\tau$ feed-down and photon-initiated production. We apply the prompt quark-DY EFT/PDF ratio to the whole blue component. CMS estimates rare triboson and Higgs contributions below 1% and omits them from the stack.

Visible cumulative boundaries have a relative graphical readout allowance below 0.017%. In 94 bins the independent lower-panel estimate $B=n/(1+\mathrm{residual})$ agrees within 0.0057%. Subtracting two boundaries can give a much larger relative error on a small component. The jet boundary meets the plotted floor in 31 bins, and the cumulative non-DY boundary in six. For an unresolved $O$, the nominal yield is the midpoint of its graphical interval. For an unresolved $J$, the upper endpoint is first capped at the chosen $O$, then the midpoint is taken. This preserves nonnegative components and the measured total simultaneously. For example, the 5.2–5.6 TeV dielectron bin has one event, a total SM prediction of 0.01068 events and a DY contribution between about 0.00668 and 0.01068 events. The intervals describe graphical precision. The likelihood assigns them no probability distribution.

## Uncertainty model and likelihood

Each bin has a Poisson term. With 18 independent standard-normal non-PDF coordinates $z_s$, one per name in the table, the mean is

$$
\mu_i=D_i R_i(C,\lambda)\exp(H_{i,D}\cdot z)
      +T_i\exp(H_{i,T}\cdot z)+J_i\exp(H_{i,J}\cdot z).
$$

For a rate uncertainty $\delta$, the nonzero entry in $H$ is $\log(1+\delta)$, so the downward factor is the reciprocal of the upward factor. Each named coordinate acts coherently over mass. Different names have independent priors. The PAS supplies background and selection rate errors and detector calibration errors. The transfer and tail-shape prescriptions below complete the continuum model. [PAS §§6–8](https://cds.cern.ch/record/2961528)

| Coordinates in archive order | Process | Derivation and correlations |
| --- | --- | --- |
| `top_diboson` | $T$ | 10% on the summed processes, shared by ee and μμ. CMS checks their sum in a common opposite-sign eμ control sample. This rate envelope includes their normalisation uncertainty. |
| `jets_ee`, `jets_mumu` | $J$ | 50% on the data-driven fake estimate in each flavour. The electron and muon rates vary independently. |
| `efficiency_ee`, `efficiency_mumu` | $D R$ | 4.5% for ee and 2% for μμ. The residual signal selection errors relative to the Z peak are continuum efficiency proxies, independent between flavours. |
| `scale_ee`, `scale_mumu` | $D R$ | Shift the detector-response mean. The ee shifts are ±0.5% in barrel–barrel and ±1% in barrel–endcap. The μμ shifts are ±0.2% through 1 TeV, rising linearly to ±1% in barrel–barrel and ±3% with an endcap muon at 5 TeV, then constant. One coordinate shifts both regions within each flavour. |
| `resolution_ee`, `resolution_mumu` | $D R$ | Change the Gaussian width by ±5% for ee barrel–barrel, ±7.5% for ee barrel–endcap and ±15% for either μμ region. Both regions move together within each flavour. |
| `luminosity` | $D R$ | 1.4% common to both flavours. We use the 2022 luminosity determination as a proxy for the full period. The top control envelope and data-driven jet estimate cover their respective rates. [CMS luminosity result](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/LUM-22-001/) |
| `dy_higher_order_negative`, `dy_higher_order_positive_residual` | $D R$ | Two correlated angular signs projected onto the inclusive mass spectrum. They describe uncertainty in the higher-order DY correction, including EW effects, at fixed PDFs. |
| `dy_factorisation_scale`, `dy_renormalisation_scale` | $D R$ | Independent 3% and 2% scale-shape proxies at 5 TeV, shared by both flavours. |
| `efficiency_tail_ee`, `efficiency_tail_mumu` | $D R$ | Independent high-mass efficiency slopes per flavour, reaching 4.5% and 2% at 5 TeV. |
| `jets_tail_ee`, `jets_tail_mumu` | $J$ | Independent high-mass fake-rate slopes reaching 50% per flavour at 5 TeV. |

For the DY correction use $h=\mathrm{clip}[\ln(m/300)/\ln(5000/300),0,1]$, with the reconstructed bin midpoint $m$ in GeV. Both angular signs get amplitude $a=h\ln(1.10)$. With $f$ the selected PDF set’s reconstructed SM positive Collins–Soper fraction and $\rho=0.5$, the two independent log slopes are $a(1-f+\rho f)$ and $af\sqrt{1-\rho^2}$. The factorisation and renormalisation log slopes are $h\ln(1.03)$ and $h^2\ln(1.02)$. These shapes are assumptions of this module, modelled on the higher-order uncertainties of the earlier CMS compositeness analysis EXO-25-001 (Run 2 and 2022–2023 data); the correlation of 0.5 between the two angular signs was set with reference to the W,Y contour CMS published for that analysis. The PAS gives neither a continuum covariance nor scale-variation templates. The 10% proxy covers residual higher-order DY corrections together, including EW. [CMS EXO-25-001, §§5–7](https://arxiv.org/html/2610.04782v1)

For the high-mass efficiency and jet shapes multiply the corresponding flat log-rate amplitude by $g=\mathrm{clip}[\ln(m/1500)/\ln(5000/1500),0,1]$. Each slope is an independent extrapolation mode, coherent across the affected tail bins. The onset, amplitudes and independence are assumptions of this module. CMS quotes the flat source scales and does not separately measure these slopes.

The detector log slopes are half the logarithm of the folded up/down SM yield ratio in each bin. We recompute them for the central member of each selected PDF set with the same calibrated efficiencies as the nominal spectra. Within that set their fractional effect on DY is held fixed as EFT and Hessian coordinates vary. All 18 non-PDF coordinates are independent of other analyses. The project Hessian supplies the only Run 3 PDF uncertainty, shared across datasets.

The undecomposed Figure 1 uncertainty band, the local resonance-window normalisation prior and the Run 2 covariance supply no nominal Run 3 response. Finite simulation counts and control-region covariances remain unavailable. These limitations matter particularly in the tails.

## EFT and PDF templates

The five-flavour Born quark-DY calculation uses the $G_\mu$ scheme, $\sqrt{s}=13.6$ TeV and $\mu_F=m_{\ell\ell}^{\rm truth}$. It integrates the accepted lepton angles and pair rapidity, separates barrel–barrel and endcap configurations, and folds truth masses from 0.25 to 10 TeV into the measured bins. The nominal quadrature uses 8 mass and 10 rapidity nodes per integration interval. Each migration probability is a difference of Gaussian cumulative probabilities at the reconstructed bin edges. The relative widths interpolate the fitted curves in CMS auxiliary Figures 5 and 6, using the nearest endpoint outside the plotted range. The upper tail uses differences of Gaussian survival probabilities to preserve small migration probabilities. [Electron resolution](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure-aux_005.pdf) · [Muon resolution](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure-aux_006.pdf)

Auxiliary Figures 3 and 4 give one inclusive spin-1 acceptance times selection efficiency per flavour. At each of 200 truth-mass points we divide the published curve by the Born spin-1 fiducial acceptance calculated using the central PDF4LHC21 member and the same cuts. We apply the resulting conditional efficiency to the accepted barrel–barrel and endcap spectra before migration. The common calibration is used with every PDF set. The inclusive curves do not resolve separate conditional efficiencies. The nominal endcap-to-barrel efficiency ratio is one. For a sensitivity test we request ratios of 0.85 and 1.15, hold the calibrated inclusive efficiency fixed and enforce efficiencies between zero and one. If the plotted acceptance times efficiency exceeds the Born fiducial acceptance, the target is capped at the latter. Six of 400 calibration points are affected, all below the fitted 500 GeV edge, with a maximum 0.97% excess. Conditional efficiencies are interpolated linearly in truth mass and held at the nearest endpoint outside the figures. [Electron spin-1 curve](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure-aux_003.pdf) · [Muon spin-1 curve](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/CMS-PAS-EXO-25-021_Figure-aux_004.pdf)

Each PDF archive contains folded SM (`S`), SM–dimension-six interference (`L`) and dimension-six square (`Q`) kernels. The package maps the chosen Warsaw coefficients to real and imaginary mass-basis contacts $\epsilon$ in TeV⁻². Per bin it forms $K_i=S_i+\sum_x\epsilon_x L_{ix}+\sum_{xy}\epsilon_x\epsilon_y Q_{i,xy}$. The linear option drops the last sum. With $u=(1,\lambda_1,\ldots)$, the ratio is $R_i=\max(0,u^T K_i u)/S_{i,00}$. Every central denominator is positive. The contraction retains mixed PDF–EFT terms and clips the final signed bin yield. At the central SM point $R_i=1$, so CMS supplies the absolute prediction including its higher-order corrections. Applying the same ratio to those corrections is a factorisation approximation. The kernels omit SMEFT running and dimension-eight interference.

`PDF4LHC21_40` uses 40 one-sigma symmetric Hessian displacements from the central PDF. `CT18NNLO_sym` uses 29 directions derived from the 90% CL CT18NNLO pairs as $(f^+-f^-)/(2\times1.645)$. The pair midpoints are discarded in this symmetrisation. In each set the product of the two incoming parton densities gives a symmetric quadratic form in $u$.

## Release files

All array shapes below follow the **same 116-bin order**. Rows 0–57 are ee and rows 58–115 are μμ, in ascending mass. A label such as `ee__m500to520` names the reconstructed edges in GeV. The NPZ files can be read with `numpy.load(..., allow_pickle=False)`.

| File | Contents |
| --- | --- |
| [card.yaml](card.yaml) | Selection ID, official report, status, years, energy, luminosity, overlap group, channels, observable, 59 mass edges and all bin labels. `data_file` and `templates` resolve beside the card. `SM_composition`, `systematics`, `nuisance_labels` and `approximations` specify the model. `file_sha256` records the SHA-256 checksums of the three packaged archives. The loader verifies the data and selected template. `sources` and `sources_sha256` identify public records and original CMS graphics/note. `HEPData: null` records the result of the source search. |
| [yields.npz](yields.npz) | `labels`, `lepton` (1 = ee, 2 = μμ), `mass_edges_GeV`, integer `observed`, `dy`, `non_dy` and `background` (total SM, including DY). `background_components[:, 0:2]` holds $T,J$ in events. `log_response` has shape `(116, 3, 18)` with axes named by `labels`, `process_labels` and `nuisance_labels`. This copy corresponds to the default PDF4LHC21_40 set. `other_bkg_lower/upper` and `jets_lower/upper` give the graphical endpoints for $O,J$. `other_bkg_censored` and `jets_censored` flag nominal midpoint assignments. |
| [PDF4LHC21_40.npz](PDF4LHC21_40.npz) and [CT18NNLO_sym.npz](CT18NNLO_sym.npz) | `S[116,p]`, `L[116,20,p]` and `Q[116,33,p]` have units fb, fb TeV² and fb TeV⁴. `pdf_a,pdf_b` index the upper triangle of a 41×41 or 30×30 matrix, so `p` is 861 or 465. Off-diagonals contribute twice on contraction. `coordinates[86,5]` lists quark family, contact structure, two zero-based quark indices and real/imaginary part. `linear_x[20]` selects interfering contacts. `quadratic_terms[94,3]` maps each coordinate pair to one of 33 stored kernels. |

Each template supplies its authoritative `log_response[116,3,18]`, `nuisance_labels[18]`, `positive_cs_sm_fraction[116]` and `eta_efficiency_benchmark_fb[3,116,4]`. The latter contains the central-PDF cross sections for requested relative efficiencies 0.85, 1 and 1.15, for the SM and three real diagonal VLL, scalar and up-tensor contacts listed in the template metadata. Across the two sets the largest per-bin change in the benchmark EFT/SM ratio is 0.60%, 1.33% and 3.88% respectively over the tested range. Each template also stores `detector_sm_ratios[4,116]` in scale-up, scale-down, resolution-up, resolution-down order. CT18 additionally stores `ct18_midpoint_sm_relative[116,29]`, the discarded midpoint diagnostic. The scalar `metadata` array contains JSON with bin order, cuts, units, electroweak inputs, grid fingerprints, quadrature, response conventions and approximations. The EW input path in this metadata is relative to the public package root. [Electroweak inputs](../../config/sm_inputs.yaml)

## Check the installed inputs

With the public package installed, the following example reads only packaged resources. It checks bin order, integer observations and the nominal Poisson means.

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "CMS_ll_Run3"
fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,)))
sm = dy.Coefficients(basis="down")
with as_file(files("dysmeft.data").joinpath(name, "yields.npz")) as path:
    with np.load(path, allow_pickle=False) as data:
        assert data["labels"].tolist() == fit.analysis["labels"]
        assert data["observed"].sum() == 49914
        np.testing.assert_allclose(fit.evaluate(sm)["mean"], data["background"])
```

Set `pdf_set="CT18NNLO_sym"` on the card to repeat with CT18. `evaluate` holds nuisances at the specified values (zero by default). `fit.profile(sm)` profiles the enabled nuisances. Increasing quadrature from 8×10 to 12×14 changes the central SM by at most 0.0022% in either set.
