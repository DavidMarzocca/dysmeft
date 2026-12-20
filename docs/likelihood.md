# The likelihood

This guide describes what the likelihood contains, how a prediction is formed, the statistical model, the options of a card, and the Python interface. The command-line tool is documented in the [CLI guide](dysmeft_CLI.md), the Warsaw operators, mass-basis contact interactions and template layout are defined in the [theory guide](theory.md), and each dataset has its own [guide](#datasets) to its inputs.

## Overview

The default likelihood combines three neutral-current ee/μμ counting datasets (ATLAS ll Run 2, CMS ll Run 2, CMS ll Run 3), one unfolded neutral-current ττ measurement (ATLAS tautau Run 2), one unfolded charged-current measurement (ATLAS lnu Run 2) and two charged-current counting searches (CMS lnu Run 2, CMS taunu Run 2). The **421 bins** (270 NC counting bins + 13 unfolded ττ bins + 38 CC eν/μν counting bins + 52 CC τν counting bins + 48 unfolded CC bins) have **265 dataset-specific nuisance coordinates** (20 + 84 + 55 + 24 + 12 + 52 + 18) and one shared set of 40 proton PDF coordinates (29 for `CT18NNLO_sym`).

For Wilson coefficients C, PDF coordinates λ and experimental coordinates θ, the statistic is

```text
chi2(C, λ, θ) = Σ_counting datasets  Poisson deviance(n | μ(C, λ, θ))
              + Σ_unfolded datasets  (x − μ(C, λ, θ))ᵀ Σ_stat⁻¹ (x − μ(C, λ, θ))
              + θᵀθ + λᵀλ
```

Every nuisance coordinate has a unit-Gaussian constraint. The PDF vector λ is common to all datasets and its penalty is counted once. The experimental coordinates of different datasets are independent. Confidence regions follow from the profile of this statistic over the nuisance coordinates.

## Datasets

| Analysis | Type | Bins | Nuisances | Prediction that is rescaled |
|---|---|---:|---:|---|
| ATLAS ll Run 2 | Counting, NC ee/μμ | 130 | 20 | Drell–Yan yield of the reconstructed mass spectrum |
| ATLAS lnu Run 2 | Unfolded, CC eν/μν | 48 | 84 | Fiducial Born cross section |
| ATLAS tautau Run 2 | Unfolded, NC ττ | 13 | 55 | Drell–Yan component of the fiducial cross section |
| CMS ll Run 2 | Counting, NC ee/μμ | 24 | 24 | Drell–Yan yield |
| CMS lnu Run 2 | Counting, CC eν/μν | 38 | 12 | W yield |
| CMS taunu Run 2 | Counting, CC τν | 52 | 52 | W yield |
| CMS ll Run 3 | Counting, NC ee/μμ | 116 | 18 | Drell–Yan yield of the reconstructed mass spectrum |

Select a subset with the card, for example `dy.Card(basis="down", analyses=("CMS_lnu_Run2",))`, `analyses=("ATLAS_lnu_Run2", "CMS_lnu_Run2")` for the eν/μν charged-current datasets, or `analyses=("ATLAS_ll_Run2", "ATLAS_tautau_Run2", "CMS_ll_Run2", "CMS_ll_Run3")` for the neutral-current ones. In a combination, bin labels and experimental nuisance labels carry the dataset identifier; `fit.model.nuisance_labels` gives the order of the experimental coordinates. The CMS-only combination (`CMS_ll_Run2`, `CMS_lnu_Run2`, `CMS_taunu_Run2`, `CMS_ll_Run3`) has 230 bins and 106 experimental coordinates.

Each dataset declares an overlap group in its card. The datasets of the default card share no events and can be combined freely.

### ATLAS ll Run 2 (`ATLAS_ll_Run2`)

ATLAS EXOT-2019-16 ([arXiv:2006.12946](https://arxiv.org/abs/2006.12946)): 65 dielectron and 65 dimuon bins of reconstructed mass from 497 GeV to 6 TeV, at 13 TeV and 139 fb⁻¹. HEPData provides the observed counts. The Drell–Yan, top, diboson and electron-fake yields come from the simulated stacks of the ATLAS auxiliary figures, and the last bin includes the reconstructed overflow. The templates fold the Born cross section with the ATLAS fiducial efficiency and mass response. Twenty Gaussian coordinates act on the individual processes; the three Drell–Yan theory sources are folded for each flavour and PDF set. [Dataset guide](../data/ATLAS_ll_Run2/README.md) · [Card](../data/ATLAS_ll_Run2/card.yaml)

### ATLAS lnu Run 2 (`ATLAS_lnu_Run2`)

ATLAS STDM-2018-41 ([arXiv:2502.21088](https://arxiv.org/abs/2502.21088)): 48 unfolded Born-level bins, 12 in $m_T^W$ from 200 to 5000 GeV for each of $e^+$, $e^-$, $\mu^+$ and $\mu^-$, at 13 TeV and 140 fb⁻¹. HEPData supplies the cross sections, 80 correlated experimental sources and the DYTurbo NNLO QCD + NLO EW prediction, which is the SM reference. The Gaussian term has the statistical covariance and 84 nuisance coordinates (the 80 sources, luminosity and three non-PDF theory sources), with signs, asymmetries and one-sided shifts kept as published. The DYTurbo PDF uncertainty is not used, so that the proton PDFs enter once through the shared Hessian vector. The templates are CKM-free, one per quark pair. [Dataset guide](../data/ATLAS_lnu_Run2/README.md) · [Card](../data/ATLAS_lnu_Run2/card.yaml)

### ATLAS tautau Run 2 (`ATLAS_tautau_Run2`)

ATLAS EXOT-2022-42 ([arXiv:2503.19836](https://arxiv.org/abs/2503.19836)): 13 unfolded particle-level bins of the visible mass of two hadronically decaying τ leptons, from 100 GeV to an overflow above 635 GeV, at 13 TeV and 140 fb⁻¹. Only the Drell–Yan component of the SM prediction (64% of the total in the first bin, 92% in the overflow) is rescaled; the rest is fixed. The Gaussian term has a diagonal statistical covariance and 55 nuisance coordinates: the 53 systematic sources of HEPData, each an additive shift correlated between bins, one coherent scale uncertainty of the prediction and the luminosity. The templates come from showered events in which every event is decayed in each of the four τ helicity configurations, so the acceptance distinguishes the chirality structures. [Dataset guide](../data/ATLAS_tautau_Run2/README.md) · [Card](../data/ATLAS_tautau_Run2/card.yaml)

### CMS ll Run 2 (`CMS_ll_Run2`)

CMS-EXO-19-019 ([arXiv:2103.02708](https://arxiv.org/abs/2103.02708)): 24 bins at 13 TeV, six mass intervals between 400 GeV and 10 TeV for each lepton flavour and each sign of the Collins–Soper angle, summed over 2016–2018 and detector regions. HEPData supplies the counts, the total background and its covariance, which is merged with the same sum as the yields. The diagonal of the covariance is raised to the total background uncertainty that CMS tabulates for each bin. The covariance enters as 24 log-normal coordinates on the total expectation. The Drell–Yan fraction is read from the stacked figure of the paper. [Dataset guide](../data/CMS_ll_Run2/README.md) · [Card](../data/CMS_ll_Run2/card.yaml)

### CMS lnu Run 2 (`CMS_lnu_Run2`)

CMS-EXO-19-017 ([arXiv:2202.06075](https://arxiv.org/abs/2202.06075)): 38 reconstructed $m_T$ bins (21 for electrons from 520 GeV, 17 for muons from 513 GeV), both charges and the three years summed, at 13 TeV and 138 fb⁻¹. HEPData provides the counts and the total SM expectation; the W, top, diboson, QCD and Z/γ* split is read from the stacked figure. The CKM-free charged-current templates, integrated over each $m_T$ bin and the lepton acceptance at Born level, rescale the W yield. Twelve log-normal coordinates act on the individual processes. The CMS PDF uncertainty is replaced by the shared Hessian vector. [Dataset guide](../data/CMS_lnu_Run2/README.md) · [Card](../data/CMS_lnu_Run2/card.yaml)

### CMS taunu Run 2 (`CMS_taunu_Run2`)

CMS-EXO-21-009 ([arXiv:2212.12604](https://arxiv.org/abs/2212.12604)): 52 reconstructed $m_T$ bins of the hadronic τ plus $p_T^{\rm miss}$ final state at 13 TeV and 138 fb⁻¹, kept per year as in the simplified likelihood CMS published: 18 bins for 2016 and 17 each for 2017 and 2018. HEPData supplies the per-year counts, backgrounds and their 52 × 52 covariance, which enters as 52 log-normal coordinates on the total expectation, and the process composition for the sum of the years. Only the W yield is rescaled, with particle-level τν templates from showered events in which the hadronic τ decays follow the τ helicity of each contact structure. [Dataset guide](../data/CMS_taunu_Run2/README.md) · [Card](../data/CMS_taunu_Run2/card.yaml)

### CMS ll Run 3 (`CMS_ll_Run3`)

CMS-PAS-EXO-25-021 (preliminary, not on arXiv): 58 bins of reconstructed mass per flavour over 0.5–6 TeV, at 13.6 TeV and 283 fb⁻¹. Counts and three SM process groups are read from the vector figures of the note, which is the only public numerical source. The templates fold the Born cross section with the CMS efficiency and mass resolution. Eighteen Gaussian coordinates act on the process yields: normalisations, mass scale and resolution, high-mass efficiency and jet extrapolations per flavour, and four higher-order Drell–Yan and scale shapes. The note publishes no continuum covariance, so this source model is approximate. [Dataset guide](../data/CMS_ll_Run3/README.md) · [Card](../data/CMS_ll_Run3/card.yaml)

## Prediction

### Templates

Each template archive holds, for every bin, the signed SM term, the interference terms and the dimension-six square as kernels in mass-basis contact coordinates, each a matrix in the PDF coordinates u = (1, λ₁, …, λₙ). At a point C the package maps the Warsaw coefficients onto the contact coordinates for the chosen quark basis and CKM matrix, sums the kernels and contracts them with u on both sides. The dependence on the PDF coordinates is therefore exact and bilinear, including the mixed PDF–EFT terms. Charged-current kernels are stored per quark pair without CKM factors, which are applied at evaluation; the three unobserved neutrino flavours are summed after squaring. See [Mass-basis contact interactions and templates](theory.md#mass-basis-contact-interactions-and-tree-level-matching) for the contact Lagrangians, matching tables, archive layout and direct contact-space usage.

The same coordinate must shift the same proton density in every dataset. The central density is member 0. For direction $k$ starting at 1, the shift is $f_k-f_0$ for `PDF4LHC21_40` and $(f_{2k-1}-f_{2k})/(2\times 1.645)$ for `CT18NNLO_sym`. The latter symmetrises CT18NNLO's 90% confidence pairs and converts them to one standard deviation. In `metadata["pdf_basis"]`, entry `directions[k-1]` gives the two member indices in subtraction order and `divisor` gives the denominator.

The reader checks the archive checksums, analysis and PDF identities, grid type, confidence level, signed-density setting, dimensions and member fingerprints. It compares the ordered pairs of grid hashes between datasets. A separate [regression test](../tests/test_provenance.py) checks the signed SM, interference and quadratic columns themselves. Each `card.yaml` states the `channel_type` (`nc` or `cc`) and `likelihood_type` (`poisson` or `gaussian`).

### Rescaling and final-bin clipping

With P(x) = max(0, x), the nominal predicted yield of a counting bin i is

```text
DY_events[i] * P(sigma_i(C, lambda)) / P(sigma_i(0, 0)) + non_DY_events[i]
```

The signed templates are summed at the requested PDF and EFT point, with every term selected by the truncation. P is applied to that final cross section and, independently, to its fixed central SM reference. The reference has zero PDF nuisances and uses the PDG reference CKM for every point. For the unfolded datasets the same ratio multiplies the SM cross section, or its Drell–Yan component where the archive provides one (`dy_prediction`).

All 421 central SM references (270 NC counting bins, 13 unfolded NC ττ bins, 90 CC counting bins and 48 CC unfolded bins) are strictly positive for both PDF sets. Every bin, including the 62 counting bins with zero observations (61 neutral-current ee/μμ bins and the last 2016 τν bin), stays in the likelihood for all Wilson coefficients and PDF nuisance values. A numerator of zero gives zero DY events (or zero predicted cross section) and retains any other background and the nuisance response. An undefined central reference raises an input error that names the bin. Signed interference terms, individual coefficients, Hessian directions and template elements keep their signs. Evaluations expose `raw_dy_fb`, `dy_fb`, `reference_fb`, `ratio`, `mean` and `clipped_bins`.

Clipping is a modelling prescription. It can produce flat regions in the likelihood, also in linear-only scans.

## Statistical model

- **Counting datasets.** One Poisson term per bin. An empty observed bin contributes 2μ to χ². For n = 0 and μ = 0 the deviance is exactly zero; at μ = 0 with n > 0 it is infinite. Negative or nonfinite means are invalid. `chi2` returns the numerical statistic, including infinity; `evaluate` represents an invalid value as JSON `null` with `valid=false` and the names of the bins concerned.
- **Unfolded datasets.** A multivariate Gaussian in the bin-integrated cross sections with the statistical covariance of the measurement. Systematic sources are explicit nuisance coordinates.
- **Experimental nuisances.** CMS ll Run 2 and CMS taunu Run 2 apply a correlated log-normal factor to the total expectation of each bin, built from the published background covariance. ATLAS ll Run 2, CMS ll Run 3 and CMS lnu Run 2 apply the responses of their sources to the individual processes. ATLAS lnu Run 2 multiplies its prediction by $\exp(\sum_j h_{ij}(\theta_j))$, with a smooth interpolation between the published upward and downward shifts. ATLAS tautau Run 2 applies the luminosity response to the whole prediction and adds its systematic sources and scale uncertainty in cross-section units (`absolute_response`).
- **PDF nuisances.** One vector for all bins, flavours and datasets, with a single Gaussian penalty. Both PDF sets use signed, fully bilinear PDF dependence.
- **Combination.** A selection of counting datasets, NC or CC, forms one `CountingModel`; unfolded datasets form `GaussianModel` blocks; a mixed selection is a `JointModel`. The Poisson deviances, the Gaussian χ² and the nuisance penalties add.

## Card options

| Option | Values | Meaning |
|---|---|---|
| `basis` | `"down"`, `"up"` | Quark basis of the Warsaw coefficients. Required. |
| `analyses` | tuple of identifiers | Datasets in the fit; the default is all seven. |
| `pdf_set` | `"PDF4LHC21_40"` (default), `"CT18NNLO_sym"` | 40 or 29 Hessian directions. |
| `eft_terms` | `"quadratic"` (default), `"linear"` | SM + interference + square, or SM + interference. |
| `profile_pdf`, `profile_experimental` | `True` (default), `False` | Nuisance groups that are fitted; a disabled group is fixed at zero. |
| `experimental_model` | `"multiplicative"` (default), `"additive"` | See below. |
| `ckm` | `CKMInputs` or mapping | Mixing parameters; the default is the PDG central fit. |
| `profile_ckm` | tuple of `s12`, `s13`, `s23`, `delta_rad` | CKM parameters left floating; the default `()` keeps all four fixed. |
| `ckm_uncertainty` | mapping | Widths of the CKM priors; the default is the PDG fit. |

`experimental_model="multiplicative"` applies relative factors to the predicted rates. In the counting models the nominal value is the median of each term with its own log-normal factor. These medians need not sum to the median of the total. For a single factor on the total SM yield, the covariance divided by the product of the mean yields equals the input covariance divided by the product of the nominal yields. For ATLAS lnu Run 2 the published experimental shifts apply to the measurement. The code uses their inverse factors on the prediction, as described in the [dataset guide](../data/ATLAS_lnu_Run2/README.md).

With `"additive"`, counting shifts scale with the nominal yields and unfolded relative responses shift the prediction linearly. The background covariances of CMS ll Run 2 and CMS taunu Run 2 include a theory contribution whose PDF part cannot be removed. For CMS taunu Run 2 the additive form leaves the EFT change of the W yield without uncertainty ([dataset guide](../data/CMS_taunu_Run2/README.md)).

The default card is [`config/likelihood_card.yaml`](../config/likelihood_card.yaml); `dy.load_card(path)` reads a YAML card.

## Python interface

### Evaluating and profiling a point

```python
import dysmeft as dy

card = dy.Card(basis="down")
fit = dy.Likelihood(card)
c = dy.Coefficients(basis=card.basis, values={"Clu_1111": 0.005})
fixed = fit.evaluate(c)
profiled = fit.profile(c)
```

The Wilson coefficients are in TeV⁻². `evaluate` uses zero nuisance coordinates by default and accepts explicit `pdf` and `experimental` vectors. `profile` minimises over the groups enabled by the card. For the pure JAX objective at chosen nuisances, use `fit.model.values(fit.kernel(c), pdf, experimental)`; it returns signed DY cross sections in fb, expected events and χ², and supports automatic differentiation.

### Minimisation over the nuisances

`profile`, `profile_point` and the scans minimise χ² with L-BFGS-B in double precision, using gradients from automatic differentiation. The asymmetric experimental shifts of ATLAS lnu Run 2 can create secondary minima, and [clipping](#rescaling-and-final-bin-clipping) at zero Drell–Yan yield introduces kinks and flat regions. The fit treats them as follows.

- **Starting points.** `profile` starts from zero nuisances and from two random points drawn with a fixed seed, so the result is reproducible. Scans also start from the fit at a neighbouring point. When asymmetric sources are present, further fits start from the best minimum with the signs of those coordinates reversed. The lowest accepted minimum is returned, and `starts` counts the starting points.
- **Infinite χ² at the start.** χ² is infinite where a bin with observed events has zero expectation. If this happens at every starting point, the code searches at increasing distance from zero nuisances for points with finite χ² and starts there.
- **Empty bins at zero Drell–Yan yield.** The minimum can lie where the rate of a bin without observed events reaches zero. χ² has a kink there and its gradient need not vanish. The point is accepted if the one-sided derivatives of these bins, with weights between 0 and 1, cancel the gradient of the other terms, and if small trial steps do not lower χ². If a start ends at a lower χ² but fails this test, a constrained fit refines it. `gradient_norm` is the largest gradient component left after the cancellation.
- **Fallback.** If no start gives an accepted minimum, a derivative-free Powell search precedes a final L-BFGS-B fit. A fit that still fails raises an error.

[Floating CKM parameters](#floating-ckm-parameters) are fitted in an outer minimisation around this one. The predictions are recomputed at each trial matrix, and the CKM gradient is evaluated at the fitted nuisances (envelope theorem).

With quadratic terms included, the interference and the square can cancel, and the profile in a coefficient often has two minima. The scans below therefore keep every interval component or contour region that they resolve within the requested domain.

### Scans of one or two coefficients

`scan_1d(c, key, bounds)` returns the confidence-interval components found over the sampled domain. `scan_2d(c, (key1, key2), (xs, ys))` returns a grid with rows ordered by y and every contour path found. A bare key scans its real part; append `.im` for an independent imaginary part. The other coefficients stay at the supplied values. The default 95% thresholds are 3.84146 and 5.99146 in Δχ². These are asymptotic regions.

The 1D profiler sweeps the grid in both directions and uses the lower nuisance minimum. It searches for extrema up to the edge of finite Poisson support and repeats the fits at extrema and interval endpoints from independent nuisance starts; for fits with free nuisances, `profile_checks` records these checks and their residuals.

In 2D, nuisance warm starts use distances scaled to each axis span. The scan searches the neighbourhood of sampled minima, adds resolution around a minimum whose confidence island lies between grid nodes, and refines boundary points on the likelihood. Inspect `contours` and `touches_bounds`: a band can end on the scan rectangle, and a scan that lies entirely inside the confidence region has no interior boundary. Enlarge the domain if the allowed set reaches its edge, and repeat on a denser grid to test for further components.

### Scanning directions that move several coefficients

For W and Y, a lepton-flavour-universal coefficient or any other combination, pass a function from the scan coordinates to the coefficients:

```python
import dysmeft as dy
import numpy as np

fit = dy.Likelihood(dy.Card(basis="down", analyses=("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")))


def universal(x):  # the same Cld entry for electrons and muons, strange quarks
    return dy.Coefficients(basis="down", values={"Cld_1122": x, "Cld_2222": x})


line = fit.scan_line(universal, (-0.2, 0.2), points=41)
print(line["intervals"])


def plane(x, y):  # two coordinates, each moving one coefficient per lepton flavour
    return dy.Coefficients(
        basis="down", values={"Clq1_1111": x, "Clq1_2211": x, "Clq3_1111": y, "Clq3_2211": y}
    )


axes = (np.linspace(-0.03, 0.03, 21), np.linspace(-0.03, 0.02, 21))
region = fit.scan_plane(plane, axes, expand=(1.0, 1.6, 2.56))
print(region["best"], region["touches_bounds"], region["checks"])
```

- The function must be affine in the scan coordinates. The scan evaluates the templates at three points per line or six per plane, which fixes the SM, interference and dimension-six square exactly, and compares two further points with direct evaluations. A function that is not affine raises an error.
- `scan_line` returns the layout of `scan_1d`, and `scan_plane` that of `scan_2d`. Both add `points_TeV_m2`, the coefficients at the origin and at one unit along each coordinate.
- `expand` lists enlargement factors of the rectangle about its centre. They are tried in order until the confidence set no longer reaches the boundary. If it still does with the last one, `touches_bounds` is true and open paths end on the boundary.
- `verify` (default 8) is the number of vertices per boundary component, plus the minimum, whose χ² is recomputed from the Warsaw coefficients with a fresh nuisance fit. A difference above 10⁻³ raises an error. `checks` records the residuals and the number of closed and open components.

### Floating CKM parameters

By default the four parameters of the standard CKM parametrisation are fixed at the central values of `config/sm_inputs.yaml`. A card can leave any of them floating:

```python
import dysmeft as dy

card = dy.Card(basis="down", profile_ckm=("s12", "s23"))  # dy.CKM_PARAMETERS for all four
fit = dy.Likelihood(card)
result = fit.profile(dy.Coefficients(basis="down", values={"Clq3_1111": 0.002}))
print(result["chi2"], result["ckm"], result["ckm_pulls"])
```

In a YAML card write `profile_ckm: [s12, s23]`.

- **Prior.** Each floating parameter has an independent Gaussian prior centred on the card's `ckm` value, with the standard deviation of `ckm_uncertainty`. The packaged values are those of the PDG global fit: sin θ₁₂ = 0.22517 ± 0.00068, sin θ₁₃ = 0.003763 +0.000088 −0.000083, sin θ₂₃ = 0.04189 +0.00081 −0.00069 and δ = 1.154 ± 0.025. Where the two sides differ, each side of the central value uses its own width. The PDG review gives no correlations between the four, so none are used. `dy.load_ckm_uncertainty()` returns the packaged widths. Override them with `ckm_uncertainty=` on the card or a `ckm_uncertainty` mapping in YAML (`s12: 0.001` or `s12: {minus: 0.001, plus: 0.002}`).
- **Dependence.** The predictions are recomputed exactly at each trial value: the Warsaw-to-mass-basis rotation of the coefficients and the SM charged current both follow the floating matrix. The reference in the denominator of the Drell–Yan ratio keeps the packaged central CKM, as for an explicit `ckm` override.
- **Fit.** At each trial CKM matrix the fit profiles the PDF and experimental nuisances selected by the card. If the fitted PDFs hold an empty counting bin at zero Drell–Yan yield, the derivative for every floating CKM parameter uses the bin slope that makes the nuisance fit stationary. `fit.profile`, `fit.profile_point` and the four scan methods include the selected CKM parameters. Use `fit.fit_kernel` with fixed CKM.
- **Results.** `chi2` includes the CKM prior. `profile` adds `ckm` (the four fitted values), `ckm_pulls` (shift over the width of that side, for the floating ones) and `ckm_penalty`, and lists `CKM` under `profiled`. `fit.profile_point(c)` returns the compact fit with the shifts in `ckm`. `evaluate` and `chi2` accept explicit values through `ckm=`. Every result records `profile_ckm` and `ckm_uncertainty` in its card.
- **Size of the effect.** The PDG priors are far tighter than the data. In the seven-analysis fit at the SM, floating all four parameters lowers χ² by less than 10⁻⁶ and moves each by less than 10⁻³ of its uncertainty, which is why they are fixed by default. Fits with floating parameters take about as long as with fixed ones; the first call compiles the CKM dependence.
- **Template fingerprints.** Template archives record the SHA-256 of `sm_inputs.yaml` without its `ckm_uncertainty` block, which does not enter the templates. `dy.sm_inputs_fingerprints()` returns the hash of the file and of the file without that block.

### Plots

`dysmeft.plots` draws saved scans and needs Matplotlib (`pip install ".[plots]"`). `plot_contours` takes results of `scan_plane` or `scan_2d`, `plot_profiles` results of `scan_line` or `scan_1d`, and `series_style(analyses)` returns the legend name, colour and line width used for an analysis or a combination. It never evaluates the likelihood.

## Command line

The `dysmeft` command-line tool (subcommands, options, JSON output and examples) is documented in the [CLI guide](dysmeft_CLI.md).

## Result metadata

Every evaluation, fit and scan records the card, data and template hashes, HEPData records, PDF basis, CKM inputs, coefficients, EFT truncation, units and approximations in `metadata`. For CMS ll Run 3, `datasets["CMS_ll_Run3"]` identifies the preliminary report and the figure used for the spectrum.

`dy.build_info()` and `dysmeft capabilities --json` report the same `package_version` and `source_sha256` as a new fit. The latter hashes a sorted list of installed Python sources, shared configuration and dataset cards with their SHA-256 digests, once per process. It is independent of the installation path and requires no Git checkout. Compare `input_sha256` separately for the numerical files. The legacy `git_hash` field remains null. Saved results without `source_sha256` identify their package version and numerical inputs only.

## Worked examples

Each example folder is self-contained: `scan_*.py` runs the fits and saves them, `plot_*.py` draws the figure from the saved files.

- **W and Y.** The universal electroweak directions, for each analysis alone, each experiment and all seven analyses, with PDFs and experimental nuisances profiled. [Figure and numbers](../examples/WY/README.md)
- **LFU.** Two real first-generation quark-doublet coefficients with the same singlet and triplet values for each lepton generation, for all seven analyses. The fixed-PDF and profiled-PDF figures isolate the effect of profiling the common Hessian vector. [Figures and numbers](../examples/LFU/README.md)
- **TAU.** The singlet and triplet with τ and first-generation quark indices from `ATLAS_tautau_Run2` and `CMS_taunu_Run2` alone. It shows how to build the likelihood from a subset of the analyses. [Figure and numbers](../examples/TAU/README.md)
- **Mu_Bottom.** The singlet and triplet with muons and the third quark doublet, from the five analyses without τ leptons. [Figure and numbers](../examples/Mu_Bottom/README.md)
- **RD_ST.** The scalar and tensor τ τ c b coefficients from the two τ analyses. [Figure and numbers](../examples/RD_ST/README.md)
- **Electron operators.** One-coefficient profiles and observed 68% and 95% confidence sets for 26 electron coefficients with diagonal quark indices. Compare CMS ll Run 2, ATLAS ll Run 2 and CMS ll Run 3 for each coefficient. The joint fit includes ATLAS lnu Run 2 and CMS lnu Run 2 with one profiled `PDF4LHC21_40` vector. [Figures and numbers](../examples/ee_operators/README.md)
