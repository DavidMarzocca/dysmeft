# CMS ll Run 2 (`CMS_ll_Run2`)

High-mass dielectron and dimuon counts from the nonresonant (contact-interaction) selection of the CMS Run 2 dilepton search, in bins of invariant mass and of the sign of the Collins–Soper angle.

| | |
| --- | --- |
| Reference | CMS-EXO-19-019, [arXiv:2103.02708](https://arxiv.org/abs/2103.02708), JHEP 07 (2021) 208 |
| Data | pp collisions at 13 TeV, 2016–2018: 136.8 fb⁻¹ (ee: 35.9, 41.5, 59.4) and 139.7 fb⁻¹ (μμ: 36.3, 42.1, 61.3) |
| Final states | ee, μμ |
| Observable | Reconstructed m_ℓℓ and the sign of cos θ* (Collins–Soper) |
| Bins | 24 (six mass intervals × two angular signs × two flavours) |
| Likelihood | Poisson counts; neutral-current templates |
| Dataset nuisances | 24 log-normal coordinates from the published background covariance |
| Public record | [HEPData v2](https://doi.org/10.17182/hepdata.101186.v2), Tables 5–8, 37 and 39; [CMS Figure 3](https://cms-results.web.cern.ch/cms-results/public-results/publications/EXO-19-019/index.html) |
| Overlap group | `CMS_Run2_NC_ee_mumu` (default member) |

## Binning and experimental inputs

The fit has **24 bins**. Each flavour has six dilepton invariant-mass intervals with edges **400, 500, 700, 1100, 1900, 3500 and 10000 GeV**. Each interval has a backward (cos θ* < 0) and forward (cos θ* ≥ 0) bin in the measured, signed Collins–Soper angle of the negative lepton. Rows are ordered μμ first, then ee, with mass increasing and the backward bin first at each mass. For example, `dimuon__m400to500__cosThetaNeg` is row zero. [Bin labels and mass edges](card.yaml)

| Input | How to reconstruct the packaged quantity |
| --- | --- |
| Observations and total SM background | Read the 144 labelled bins in Table 37. For each flavour, mass interval and angular sign, sum the 2016, 2017 and 2018 barrel–barrel (BB) and barrel–endcap (BE) categories. In the muon channel BE also includes pairs with both muons outside the barrel. These entries are event counts and already include each year's exposure. The merged sample contains 51,592 observed events and 50,946.51568 expected background events. [Table 37](https://doi.org/10.17182/hepdata.101186.v2/t37) |
| Background yield covariance | Read Table 39 by its two fine-bin labels. Its column labelled `correlation` contains a covariance in events². For example, the backward 2016 dielectron BB variance at 400–500 GeV is 5,947.2 events². Use the released diagonal directly. The final diagonal entry uses histogram coordinates (143.5, 143.5) for `cspos_dimuon_2018_BE_5`, identifiable from its row and column. Before merging, raise each diagonal entry to the square of the “total background uncertainty” that Table 37 quotes for that bin, wherever that is larger (136 of the 144 bins), and leave every off-diagonal entry unchanged. With the same 24 × 144 binary membership matrix A as for the yields, store V = A V₁₄₄ Aᵀ. This preserves the cross-flavour, year and region covariances. The merged matrix is positive definite. The construction is described under [Uncertainty model](#the-covariance-diagonal-table-37-against-table-39). [Table 39](https://doi.org/10.17182/hepdata.101186.v2/t39) · [Table 37](https://doi.org/10.17182/hepdata.101186.v2/t37) |
| DY and non-DY composition | Read the cumulative filled steps of the **vector** Figure 3 for backward/forward ee and μμ. In each panel fit log(total density) as a linear function of the total-stack drawing height using the six tabulated total densities in Tables 5–8. If the fitted slope is s, a cumulative component fraction is exp[s(h_component − h_total)]. Extract the prompt-plus-jet and jet fractions, then multiply them by the corresponding **merged Table 37 total**. DY is the remainder after subtracting non-DY. The digitisation sets the composition. The official Table 37 counts and totals set the normalisation. [Figure 3](https://cms-results.web.cern.ch/cms-results/public-results/publications/EXO-19-019/CMS-EXO-19-019_Figure_003.pdf) · [Table 5](https://doi.org/10.17182/hepdata.101186.v2/t5) · [Table 6](https://doi.org/10.17182/hepdata.101186.v2/t6) · [Table 7](https://doi.org/10.17182/hepdata.101186.v2/t7) · [Table 8](https://doi.org/10.17182/hepdata.101186.v2/t8) |

Figure 3 ends at 6 TeV, so the 3.5–10 TeV likelihood bins use the **3.5–6 TeV composition**. All four have zero observed events. Three non-DY stacks reach the plot floor. Their nominal yields are zero, with graphical upper bounds of 0.02531 events (backward μμ), 0.02524 (backward ee) and 0.02585 (forward ee). The forward μμ non-DY yield is resolved at 0.03521 events. The nominal likelihood assigns no additional probabilistic uncertainty to the extrapolation or digitisation. Tau-pair feed-down is included in non-DY. Any unresolved photon-initiated component of the nominal DY yield shares the quark-DY rescaling as an approximation. [Packaged experimental inputs](yields.npz)

**Drell–Yan fraction.** HEPData Tables 9 and 10 list DY, top + other and jet yields in seven mass ranges for a slightly different sample (4.5% more background above 400 GeV in ee and 6.7% more in μμ than Table 37) and with other mass edges, so they cannot replace the Figure 3 split. For dielectrons the two sources agree within 2 points below 3.5 TeV (0.70 against 0.69 above 400 GeV). For dimuons the tables give a lower DY fraction at all masses: 0.64 against 0.68 at 400–500 GeV, and 0.87 above 1.8 TeV against 0.94 above 1.9 TeV. The module uses the Figure 3 split; the difference is listed among the approximations of the card. [Table 9](https://doi.org/10.17182/hepdata.101186.v2/t9) · [Table 10](https://doi.org/10.17182/hepdata.101186.v2/t10)

### Arrays in yields.npz

Read the NumPy archive with `allow_pickle=False`. All vectors have length 24 in the card's `labels` order. Only `covariance` has two bin axes.

| Array | Contents and units |
| --- | --- |
| `labels`, `lepton` | Unique bin strings and integer lepton generation (2 for μμ, 1 for ee). |
| `observed`, `background` | Integer observed counts and floating-point Table 37 total SM backgrounds, in events. |
| `dy`, `non_dy` | Nominal DY and other background events. Their sum equals `background`. Only `dy` is rescaled by the EFT/PDF rate ratio. |
| `jet`, `other_prompt` | Subcomponents of `non_dy` in events. Their sum equals `non_dy`. |
| `non_dy_censored`, `non_dy_upper` | Boolean flag for an unresolved stack, and its graphical upper bound in events. For a resolved stack the upper value equals the nominal non-DY yield. |
| `covariance` | Symmetric 24 × 24 background-yield covariance in events², indexed in the same bin order on both axes: the merged Table 39 matrix with the Table 37 diagonal. |
| `uncorrelated_variance` | The 24 variances in events² that were added to the diagonal. `covariance - np.diag(uncorrelated_variance)` is the merged Table 39 matrix as published. |

## Uncertainty model and likelihood

CMS provides an aggregate covariance for its background prediction. An experimental source-by-source response for luminosity, efficiencies, finite simulation, theory or PDFs cannot be inferred from that matrix. This module retains every element of the Table 39 covariance, including any PDF uncertainty already present, and raises its diagonal to the uncertainty that CMS quotes for each bin in Table 37. The statistical fluctuations of the observed counts enter through one Poisson term per bin.

### The covariance diagonal: Table 37 against Table 39

The HEPData record gives the uncertainty of each of the 144 published bins twice, and the two values disagree.

- **Table 37** lists the background of every bin with its “total background uncertainty”.
- **Table 39** is the covariance matrix of the same bins. The square root of its diagonal should be the same uncertainty.

For example, the first bin (backward dielectrons, 2016, barrel–barrel, 400–500 GeV) has 750.8 ± 80.3 events in Table 37, while the Table 39 diagonal gives 77.1. The last one (forward dimuons, 2018, 3.5–10 TeV) has 0.054 ± 0.061 against 0.019. Over all bins:

| Mass bin [GeV] | Table 37 uncertainty / background | √(Table 39 diagonal) / background | Ratio |
| --- | ---: | ---: | ---: |
| 400–500 | 10.4% | 9.6% | 1.11 |
| 500–700 | 10.7% | 10.1% | 1.12 |
| 700–1100 | 10.5% | 10.0% | 1.11 |
| 1100–1900 | 11.3% | 10.4% | 1.09 |
| 1900–3500 | 13.3% | 12.9% | 1.07 |
| 3500–10000 | 112% | 19% | 6.2 |

The entries are medians over the 24 categories (year, detector region, flavour, angular sign) of each mass bin. The finer high-mass tables of the same record show the same pattern: Table 38 quotes 13%, 13%, 15% and 16% between 1.8 and 3.4 TeV, close to the diagonal of its covariance (Table 40), and 113% above 3.4 TeV, where Table 40 gives 19%.

CMS does not state why the two differ. This module reads Table 39 as the part of the uncertainty that is correlated between bins, and Table 37 as including a further part that is not, such as the uncertainty from the size of the simulated samples. The variance by which Table 37 exceeds the Table 39 diagonal is therefore added to the diagonal of each published bin, as a contribution uncorrelated between bins. Every published correlation is kept, and every bin carries the uncertainty CMS tabulates for it. The eight published bins whose Table 37 uncertainty is slightly below the Table 39 diagonal keep that diagonal. Because each published bin enters one merged bin, the addition is also diagonal in the 24-bin matrix; it is stored in `uncorrelated_variance`, so the merged Table 39 matrix can be recovered exactly.


| Merged bins | Added uncorrelated term / background | Total uncertainty / background, Table 39 alone → adopted |
| --- | ---: | ---: |
| Below 1.9 TeV | 1.3–2.5% | 5.8–9.0% → 6.0–9.1% |
| 1.9–3.5 TeV | 2.0–5.1% | 7.1–9.7% → 7.9–10.0% |
| Above 3.5 TeV | 49–57% | 13–16% → 52–59% |

Treating the excess as uncorrelated is an assumption of this module. Below 3.5 TeV it is a steady 3–4% of the background in every published bin. Above 3.5 TeV it is about 110% of the background in almost every category and its origin is not documented; it mainly affects the last, empty bins.

### Likelihood

For nominal total backgrounds bᵢ, the reader constructs Σᵢⱼ = log[1 + Vᵢⱼ/(bᵢbⱼ)] **elementwise** and factorises Σ = LLᵀ. The 24 independent standard-normal coordinates ξ induce correlated multiplicative shifts exp[(Lξ)ᵢ] on the total expected yield. The published central prediction is the nominal median at ξ = 0. The file stores V in events². The reader derives L at load time. An additive response is available as a card option (`experimental_model="additive"`). Experimental nuisance coordinates belong to this dataset. One proton-PDF nuisance vector λ is shared across its bins, flavours and any jointly fitted analyses.

For nominal CMS component yields Dᵢ and Bᵢ, the default model evaluates

```text
P(s) = max(0, s)
Rᵢ(C, λ) = P(σᵢ(C, λ)) / P(σᵢ(0, 0))
μᵢ(C, λ, ξ) = [Dᵢ Rᵢ(C, λ) + Bᵢ] exp[(Lξ)ᵢ]
```

Here C denotes the Wilson coefficients. The denominator is the fixed central SM prediction of the selected PDF set. Clip each **fully evaluated bin cross section** after summing signed terms. Both packaged sets have positive central references in all 24 bins. A zero numerator leaves the bin, its non-DY events and its nuisance response in the likelihood. For an empty bin the Poisson deviance is 2μᵢ, including zero at μᵢ = 0. A positive observed count at zero mean has infinite deviance. A nonpositive or nonfinite central reference is an input error. The default fit profiles both nuisance groups, adding λᵀλ + ξᵀξ to the Poisson deviance.

## Signed theory templates

Each PDF archive describes the same 24 bins. The calculation uses Born-level, massless five-flavour quark DY with photon and Z exchange, fixed Gμ electroweak inputs and factorisation scale μF = mℓℓ. The two incoming quark assignments are folded into the measured angular sign. For ee the fiducial cuts use pT > 35 GeV and barrel |η| < 1.44 or endcap 1.57 < |η| < 2.5, with at least one barrel electron. Cluster η is approximated by lepton η. For μμ the cuts use pT > 53 GeV, |η| < 2.4 and three-dimensional opening angle < π − 0.02 rad. Identification, higher-order SM and detector effects enter through the experimental DY yield under the binwise factorisation assumption. The nominal templates use fiducial Born kinematics. [PDF4LHC21_40 templates](PDF4LHC21_40.npz) · [CT18NNLO_sym templates](CT18NNLO_sym.npz)

The template calculation integrates the angular moments analytically over the accepted intervals. It uses Gauss–Legendre quadrature with 28 nodes in log mass per mass bin and 12 in each folded rapidity interval between acceptance boundaries. The PDF densities are evaluated with LHAPDF's `ForcePositive=0`. Positivity is imposed only on the final bin cross section.

The package uses the CKM matrix to map Warsaw coefficients in the explicitly selected up or down quark basis to real mass-basis contact coordinates ε in TeV⁻². The input coefficients carry a 2 TeV reference-scale label. For each bin the package builds a symmetric matrix from the SM term S, interference terms Lₓ εₓ, and quadratic terms Qₓᵧ εₓ εᵧ. These template coefficients have units fb, fb TeV² and fb TeV⁴, respectively. The linear-only option omits Q. For u = (1, λ₁, …, λₙ), the signed cross section is uᵀ K u in fb. This retains the full bilinear PDF dependence, including mixed EFT–PDF terms and scalar–tensor interference. Wilson running, dimension-eight interference and operator-specific higher-order corrections are omitted.

| Archive field | Shape and interpretation |
| --- | --- |
| `S`, `L`, `Q` | Shapes (24, P), (24, 20, P), (24, 33, P). P is the number of upper-triangle PDF index pairs. Each Q slot stores a coefficient shared by the real monomials mapped to it. |
| `pdf_a`, `pdf_b` | P zero-based index pairs (A,B), A ≤ B. In a direct packed contraction use u_A u_B on the diagonal and 2 u_A u_B off the diagonal. |
| `coordinates`, `linear_x` | The 86 × 5 string table gives quark family, current, zero-based barred and unbarred quark indices, and real or imaginary part. The lepton is fixed by the bin. The 20 indices in `linear_x` select the coordinates multiplying L. |
| `quadratic_terms` | 94 rows of (x, y, slot) with x ≤ y. Multiply each real monomial εₓ εᵧ by its Q slot once. |
| `metadata` | Scalar JSON string with analysis ID, bin labels, units, packing conventions, cuts, electroweak inputs, scale, numerical integration orders, PDF release/member fingerprints and approximations. |
| `ct18_midpoint_sm_relative` | CT18-only 24 × 29 diagnostic giving the relative change in the SM when both beams use the original pair-midpoint density in place of member zero. |

**PDF4LHC21_40** is the default, with 40 one-sigma Hessian directions, matrix dimension 41 and P = 861. **CT18NNLO_sym** uses 29 symmetric shifts constructed from the CT18NNLO 90% CL pairs as (f₊ − f₋)/(2 × 1.645), about the original central member. Its matrix dimension is 30 and P = 465. Both use the signed density shifts in each proton beam. The supplied kernels suffice to evaluate the likelihood without installing PDF grids.

## Card

[card.yaml](card.yaml) records the public inputs in the following groups.

| Keys | Meaning |
| --- | --- |
| `analysis_id`, `publication_id`, `experiment`, `title`, `arXiv`, `journal`, `status` | Package identity, official CMS analysis code and publication. |
| `kind`, `channel_type`, `likelihood_type`, `run`, `energy_TeV`, `luminosity_fb_m1`, `overlap_group`, `default` | Data or projection, neutral-current templates read by a Poisson counting likelihood, data-taking period and exposure, and how this dataset enters a combination. |
| `HEPData`, `figure_3`, `sources_sha256`, `plot_calibration_max_relative_error` | Versioned record, DOI, input table numbers, published figure, SHA-256 fingerprints of the original HEPData archive and CMS figure, and the four panel calibration residuals. |
| `channels`, `categories`, `observables`, `mass_edges_GeV`, `labels` | Selection, bin definition and authoritative array ordering. |
| `data_file`, `templates`, `file_sha256` | The yield filename, PDF-set-to-template filenames, and SHA-256 digests of all three NPZ files. The filenames resolve relative to this directory. The reader verifies their digests. |
| `SM_composition`, `systematics`, `dy_positivity`, `approximations` | Background decomposition, nuisance model, positivity prescription and modelling limitations. |

## Check the installed inputs

With `dysmeft` installed, the following example selects this analysis alone, reads the packaged data and checks the central prediction against the merged CMS yields.

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "CMS_ll_Run2"
card = dy.describe_analysis(name)
fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,), pdf_set="PDF4LHC21_40"))
sm = fit.evaluate(dy.Coefficients(basis="down"))

resource = files("dysmeft.data").joinpath(name, card["data_file"])
with as_file(resource) as path, np.load(path, allow_pickle=False) as data:
    assert data["observed"].sum() == 51592
    assert np.count_nonzero(data["observed"] == 0) == 4
    np.testing.assert_array_equal(sm["labels"], data["labels"])
    np.testing.assert_allclose(sm["ratio"], 1.0)
    np.testing.assert_allclose(sm["mean"], data["background"], rtol=3e-15)
    np.testing.assert_allclose(sm["chi2"], 65.1302111254, atol=1e-8, rtol=0)
    # The merged Table 39 matrix as published, without the Table 37 diagonal:
    table39 = data["covariance"] - np.diag(data["uncorrelated_variance"])
    assert np.all(data["uncorrelated_variance"] > 0) and np.linalg.eigvalsh(table39).min() > 0
```
