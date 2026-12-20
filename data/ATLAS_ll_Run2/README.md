# ATLAS ll Run 2 (`ATLAS_ll_Run2`)

High-mass dielectron and dimuon counts of the ATLAS Run 2 nonresonant dilepton search, in bins of reconstructed invariant mass.

| | |
| --- | --- |
| Reference | ATLAS EXOT-2019-16, [arXiv:2006.12946](https://arxiv.org/abs/2006.12946), JHEP 11 (2020) 005 |
| Data | pp collisions at 13 TeV, 2015–2018, 139 fb⁻¹ |
| Final states | ee, μμ |
| Observable | Reconstructed m_ℓℓ, 497.07 GeV to 6 TeV, with reconstructed overflow in the last bin |
| Bins | 130 (65 per flavour), 42 of them with zero observed events |
| Likelihood | Poisson counts; neutral-current templates folded with the ATLAS efficiency and mass response |
| Dataset nuisances | 20 Gaussian coordinates acting on the individual processes |
| Public record | [HEPData v1](https://doi.org/10.17182/hepdata.94786.v1), Tables 6 and 7; ATLAS Auxiliary Figures 5 and 6 |
| Overlap group | `ATLAS_Run2_NC_ee_mumu` (default member) |

ATLAS fitted the mass spectrum in a control region and extrapolated it to a single high-mass signal region for each flavour and interference sign. This module instead fits the two reconstructed mass spectra of Auxiliary Figures 5 and 6 bin by bin, using their absolute SM process yields. The official counting regions, the resonance analysis of the same sample and the ATLAS dilepton search with b-tagged jets share events with this dataset. [ATLAS paper, §§5–8](https://arxiv.org/abs/2006.12946v3) · [HEPData release v1](https://doi.org/10.17182/hepdata.94786.v1) · [Overlap declarations](card.yaml)

## Selection, binning and experimental inputs

ATLAS selects the two highest-$E_T$ electrons or highest-$p_T$ muons. Electrons have $E_T>30$ GeV and $|\eta|<2.47$, excluding $1.37<|\eta|<1.52$. Either charge combination enters. Muons have $p_T>30$ GeV and $|\eta|<2.5$, satisfy the high-$p_T$ quality selection and have opposite charge. An event passing both channels enters ee. The fitted observable is reconstructed $m_{\ell\ell}$, inclusive in rapidity, decay angle, detector region and year. [Event selection](https://arxiv.org/html/2006.12946v3#S5) · [Lepton definitions, §4](https://arxiv.org/abs/1903.06248)

The published spectra start at 130 GeV. The fit uses **65 original bins per flavour from 497.07 to 6000 GeV**, rows 36–100 of each 100-bin HEPData spectrum (one-based). The first boundary is the one nearest 500 GeV. The last display interval is 5774.4–6000 GeV. The continuum folds reconstructed overflow into this interval as described below. In the release, rows 0–64 are ee and 65–129 are μμ, in increasing mass within each channel. The 66 exact edges are in `mass_edges_GeV`. All 42 bins with zero observations contribute to the likelihood. [Dielectron bins, Table 6](https://doi.org/10.17182/hepdata.94786.v1/t6) · [Dimuon bins, Table 7](https://doi.org/10.17182/hepdata.94786.v1/t7)

| Channel | Observed | DY | Top | Diboson | Multijet + W+jets | Total SM | Empty bins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ee | 12,366 | 8,726.68 | 2,259.87 | 805.46 | 829.49 | 12,621.50 | 20 |
| μμ | 8,646 | 6,330.78 | 1,873.60 | 571.41 | 0 | 8,775.80 | 22 |

| Input | How to reconstruct the packaged quantity |
| --- | --- |
| Observations | Use the integers and bin edges in HEPData Tables 6 and 7 directly. Although the column heading says “Events/GeV”, the numbers reproduce every positive marker on the auxiliary plots' **events-per-bin** axes, including the single events near 4.06 TeV in ee and 2.75 TeV in μμ. Multiplying by the bin width would miscount them. [Table 6](https://doi.org/10.17182/hepdata.94786.v1/t6) · [Table 7](https://doi.org/10.17182/hepdata.94786.v1/t7) |
| Nominal SM components | Read the filled step coordinates in the vector PDFs. Calibrate the logarithmic ordinate with the 80 ee and 78 μμ positive markers in the full plotted range. Successive differences between cumulative boundaries give DY, top ($t\bar t$ and single top), diboson ($WW,WZ,ZZ$) and data-driven electron fakes (multijet and W+jets). The two interference signs have the same SM stack. The independent data/background panel agrees to within $4.1\times10^{-5}$ in the ratio. ATLAS neglects muon fakes and backgrounds containing τ leptons. [Figure 5a, ee](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/figaux_05a.pdf) · [Figure 6a, μμ](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/figaux_06a.pdf) |
| Totals below the drawing floor | In seven ee and six μμ bins the total lies below 0.01942 events. In each such bin fit the visible LL signal-plus-background curves at Λ = 20, 24, 30 and 34 TeV for both signs to $a+b g+c g^2$, with $g=\pm(20\,\mathrm{TeV}/\Lambda)^2$. Weight the fit residuals by inverse yield and constrain the hidden curves by the floor. The zero-coupling intercept $a$ gives the total. Testing the procedure on visible totals gives a maximum relative difference of 0.0068%. [Figure 5b, ee](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/figaux_05b.pdf) · [Figure 6b, μμ](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/figaux_06b.pdf) |
| Unresolved components | The same-data resonance search publishes the same bins with a lower floor. For each prompt process and flavour, take the median ratio of the two releases in resolved bins where that process exceeds 1% of the primary total. Apply that factor to a hidden prompt component. Close the primary total with the ee fake yield or the μμ DY yield. In the last ee bin even the companion fake boundary reaches its floor, so the allowed companion diboson interval supplies its midpoint for this split. [Companion ee stack](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2018-08/figaux_01a.pdf) · [Companion μμ stack](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2018-08/figaux_01b.pdf) |

The median primary-to-companion transfer factors for (DY, top, diboson) are (1.01066, 1.01078, 1.01069) for ee and (1.01062, 1.01044, 1.01073) for μμ. The readout bounds allow ±0.002 vector-PDF point on each contour, the observed range of each transfer factor, nonnegative yields and the measured cumulative stack. They describe the precision of the extraction and carry no likelihood penalty. The nominal total follows Auxiliary Figures 5–6 throughout. For example, above 2.20 TeV the ee spectrum gives 15.62 expected events when the crossing bin is weighted by its fractional mass width. ATLAS lists 13.3 from simulation in Auxiliary Table 4 and 12.35 from its control-region fit in HEPData Table 1. The graphical totals entering the threshold comparison include the whole terminal step. Its finite and overflow non-DY contributions cannot be separated from the figure. Even the entire last bin is only 0.00247 events in ee and 0.01999 in μμ. [Auxiliary Table 4](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/tabaux_04.pdf) · [Signal-region results](https://doi.org/10.17182/hepdata.94786.v1/t1)

### Arrays in yields.npz

Read the archive with `numpy.load(..., allow_pickle=False)`. All bin axes follow `card.yaml`'s `labels`. Process and total yields are numbers of events. [Packaged experimental inputs](yields.npz)

| Array | Shape and meaning |
| --- | --- |
| `labels`, `lepton`, `mass_edges_GeV` | 130 bin labels, 130 lepton indices (1 = ee, 2 = μμ), and the 66 mass edges common to both channels. Row zero is `ee__m497.07to516.49`. |
| `observed`, `background`, `dy`, `non_dy` | Length-130 vectors of integer observations, total SM, DY and summed non-DY. The identity is `background = dy + non_dy`. |
| `background_components`, `process_labels` | A 130 × 3 array of top, diboson and jets. Prepending `dy` gives all four columns in `process_labels` order (`dy`, `top`, `diboson`, `jets`). |
| `total_readout_bounds`, `non_dy_readout_bounds`, `dy_readout_bounds`, `top_readout_bounds`, `diboson_readout_bounds`, `jets_readout_bounds` | Each is 130 × 2, with lower and upper graphical or transfer endpoints in events. The cumulative constraints couple the component bounds. |
| `nuisance_labels`, `log_response`, `sm_cov_linear` | The 20 source names, the default-PDF dimensionless 130 × 4 × 20 log-rate coefficients and the default 130 × 130 linearised SM covariance in events². |

## Uncertainty model and likelihood

ATLAS provides no binwise continuum covariance or signed per-process variations for these spectra. This module uses **20 independent standard-normal coordinates** $z_k$ with one coherent response over mass per source. “Prompt” below means DY, top and diboson. Percentages labelled “total” shift the nominal SM total through the indicated processes. Other percentages act directly on the process yield. Detector and fake proxies use the geometric bin centre for interpolation and freeze outside the listed knots. The three DY theory sources are folded in truth mass. The 139 fb⁻¹ contact search gives the luminosity and fake-rate information. The module transfers the companion search’s narrow-signal pair-efficiency uncertainties to the prompt continuum. The earlier 36.1 fb⁻¹ continuum table supplies mass-dependent detector and theory anchors. [Full Run 2 paper, §7](https://arxiv.org/html/2006.12946v3#S7) · [Same-selection efficiency uncertainties, Table 2](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2018-08/tab_02.pdf) · [Earlier continuum uncertainties, Table 2](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2016-05/tab_02.pdf)

| Coordinates in archive order | Processes | Fractional variation and derivation |
| --- | --- | --- |
| `luminosity` | Prompt, both flavours | 1.7% common Run 2 luminosity uncertainty. |
| `beam_energy` | Prompt, both | Total shifts at (0, 2, 4) TeV of (0, 2.0, 4.1)% in ee and (0, 1.9, 3.1)% in μμ. The zero knot sets the low-mass extrapolation. |
| `pileup`, `trigger_ee`, `trigger_mumu` | Prompt | 1% per source, using the published sub-percent bounds as proxies. Pileup is common and each trigger is flavour-specific. |
| `identification_ee`, `identification_mumu` | Prompt, by flavour | At (0.3, 2, 5) TeV the ee pair-efficiency shifts are (1.6, 5.6, 5.6)%. In μμ the up/down magnitudes are (1.8/1.8, 12/10, 25/20)%. Apply once per pair. |
| `isolation_ee`, `isolation_mumu` | Prompt, by flavour | At the same three masses, (0.3, 1.1, 1.1)% for ee and 0.4% throughout for μμ. |
| `good_muon` | Prompt μμ | High-$p_T$ muon quality requirement. The up/down magnitudes are (0.6/0.6, 9/8.2, 55/35)% at (0.3, 2, 5) TeV. |
| `energy_scale_ee` | Prompt ee | Use prompt-component shifts of 0, 4.80, 7.42 and 15% at 0, 2, 4 and 6 TeV. At 2 and 4 TeV divide the earlier total shifts (4.1, 6.1)% by the earlier prompt shares (1 − 1.6/11, 1 − 0.08/0.45). At 6 TeV apply the full-run high-mass envelope directly to prompt rates. |
| `resolution_ee`, `momentum_scale_mumu` | Prompt, by flavour | 1% each, using the earlier continuum bounds. |
| `resolution_mumu` | Prompt μμ | Total shifts of (0, 1, 6.7)% at (0, 2, 4) TeV. The 2 TeV entry uses the published upper bound. |
| `jets_ee` | Data-driven ee fakes | Total shifts of 1% at 1 TeV and 10% at 4 TeV, from the full Run 2 paper. |
| `dy_qcd_scales` | DY, both | Common truth DY variation from earlier ee total shifts of (1.0, 2.0)% at (2, 4) TeV. ATLAS varies the factorisation and renormalisation scales. |
| `dy_alpha_s` | DY, both | Common truth DY variation from earlier ee total shifts of (1.6, 2.7)% at (2, 4) TeV. The source varies αs(mZ) by ±0.003. |
| `dy_ew` | DY, both | Common truth DY variation from earlier ee total shifts of (2.4, 5.5)% at (2, 4) TeV for the combination of QCD and electroweak corrections. |
| `top_qcd_scale`, `diboson_qcd_scale` | Top or diboson, shared across flavours | Independent scale-only rate proxies of 29/832 (3.49%) for top and 4.1% for diboson. They extend the respective inclusive $t\bar t$ and $WW$ scale variations to the whole selected process group. [Top cross section](https://doi.org/10.1016/j.physletb.2020.135797) · [$WW$ calculation, Table I](https://arxiv.org/abs/1408.5243) |

For an upward process fraction $\delta$, store $H=\log(1+\delta)$. For asymmetric up/down magnitudes use $H=\tfrac12\log[(1+\delta_+)/(1-\delta_-)]$. For the beam energy, μμ resolution and fake sources quoted as a total fraction $f$ assigned to a group $G$, give each process in $G$ the coefficient $\log(1+f N_i/N_{iG})$, using nominal SM yields. Other entries are zero. The stored responses are held fixed as the DY rate varies. With $N_{ip}$ the nominal event yield for process $p$, the default model is

$$
\mu_i(C,\lambda,z)=N_{i,\mathrm{DY}}R_i(C,\lambda)e^{H_{i,\mathrm{DY}}\cdot z}
+\sum_{p\in\{\mathrm{top},\mathrm{diboson},\mathrm{jets}\}}N_{ip}e^{H_{ip}\cdot z}.
$$

Each observation has one Poisson term. Sparse bins with zero observations contribute $2\mu_i$ to the deviance. The priors add $z^Tz+\lambda^T\lambda$. ATLAS source coordinates are independent of CMS. The proton PDF vector $\lambda$ is common across datasets and flavours. The continuum model excludes ATLAS PDF eigenvector and PDF-choice envelopes, the mixed photon-PDF uncertainty, finite-simulation statistical errors and uncertainties from the official control-region extrapolation. Published inputs do not resolve a separate photon-initiated component or continuum MC variances. [Likelihood conventions](../../docs/likelihood.md)

At the SM point $J_{ik}=\sum_p N_{ip}H_{ipk}$ gives `sm_cov_linear` $=JJ^T$. This matrix is a diagnostic derived from the same nuisances. Its diagonal gives a non-PDF uncertainty of **3.57% (ee) and 4.31% (μμ)** in the first bin and **15.68% and 50.03%** in the last. The high-mass μμ value is driven primarily by the good-muon and identification uncertainties. In the last μμ bin it corresponds to 0.01000 events on a mean of 0.01999. These are linearised continuum estimates from the specified source model. [Packaged responses](yields.npz) · [ATLAS muon efficiency inputs](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2018-08/tab_02.pdf)

## Signed EFT and PDF templates

Both archives use massless five-flavour quark DY at Born level with photon and Z exchange, fixed $G_\mu$ inputs and $\mu_F=m_{\ell\ell}^{\rm truth}$. Both truth leptons must have $p_T>30$ GeV and $|\eta|<2.5$. Integrate the accepted polar angle over both signs and use Gauss–Legendre quadrature with 8 nodes per log-mass interval and 12 per rapidity interval. The symmetric angular integration cancels odd terms, including scalar–tensor interference for this observable. [Electroweak inputs](../../config/sm_inputs.yaml) · [Mass-basis conventions](../../docs/theory.md)

Apply the same-selection spin-1 fiducial efficiency and Gaussian plus low-tail Crystal Ball mass response to each SM, interference and squared term. Interpolate in truth mass and hold the efficiency and shape parameters at their 6 TeV values above the tabulation. Normalise the relative shift on [−0.5, +0.5] in ee and [−0.5, +1.5] in μμ. Truth masses from 331.38 GeV in ee and 198.83 GeV in μμ up to the 13 TeV collider endpoint enter the integral. The wider upward μμ tail is a continuum extrapolation. Extending its upper edge further to +2.5 changes each default SM bin by less than 0.0013% and the universal vector squared-to-SM ratio by less than 0.0007%. The response averaged over DY kinematics applies to all currents. [ATLAS efficiency](https://doi.org/10.17182/hepdata.88425.v3/t22) · [ee resolution](https://doi.org/10.17182/hepdata.88425.v3/t23) · [μμ resolution](https://doi.org/10.17182/hepdata.88425.v3/t24)

HEPData labels the last bin 5774.4–6000 GeV and records zero events in each flavour. The continuum interprets the terminal steps of the auxiliary simulated stacks as including reconstructed overflow. It integrates above 5774.4 GeV in that bin and preserves the published display edges and labels. The ATLAS documents do not specify the figure overflow convention. On the default PDF the ratio of digitised DY to luminosity times Born DY in the last two μμ bins is 1.59 and 2.11 with this prescription, against 2.17 and 12.02 for a finite last bin with a ±0.5 response window. That ratio includes higher-order corrections and digitisation uncertainty. The dedicated ATLAS signal regions have a published 6 TeV ceiling. [ATLAS region definitions, §6](https://arxiv.org/html/2006.12946v3#S6)

For the three DY theory sources, divide the earlier ee total variations by the DY fractions 8.7/11 and 0.34/0.45 in the enclosing 1.8–3 and 3–6 TeV intervals of that analysis. The narrow ee response motivates taking these as process-level truth-mass proxies. Interpolate from zero at zero mass through 2 and 4 TeV, then freeze. Fold the SM density times each variation through the corresponding detector response, and divide by the folded central SM using the selected PDF. A single Gaussian drives both flavours per source. The largest nominal component increases are 2.65%, 3.57% and 7.28%. Binwise signed ATLAS variations are unavailable. [ATLAS 36.1 fb⁻¹, Tables 2 and 3](https://arxiv.org/pdf/1707.02424#page=11)

For each bin, the reader maps the Wilson coefficients in the chosen up or down Warsaw basis to real mass-basis contact coordinates $\epsilon_x$ in TeV⁻². Each coordinate is a real or imaginary part. It forms $K_i=S_i+\sum_x\epsilon_x L_{ix}+\sum_{x\leq y}\epsilon_x\epsilon_y Q_{i,xy}$ and contracts it with $u=(1,\lambda_1,\ldots,\lambda_n)$. The rate ratio is $R_i=\max(0,u^TK_i u)/S_{i,00}$. Every central SM denominator is positive. The contraction retains all mixed EFT–PDF terms. Clipping applies once to the final signed cross section in each bin. At the central SM point $R_i=1$ for either PDF set. The linear-only option drops $Q$. The rescaling assumes that SM higher-order corrections factorise and applies the quark-DY ratio to any unresolved photon-initiated yield within the ATLAS DY group. Wilson running, dimension-eight interference and operator-specific higher-order corrections are omitted. [Public template reader](../../src/dysmeft/templates.py)

| Archive field | Shape and interpretation |
| --- | --- |
| `S`, `L`, `Q` | (130, P), (130, 20, P), (130, 33, P). Units are fb, fb TeV² and fb TeV⁴, respectively. |
| `pdf_a`, `pdf_b` | The P upper-triangle index pairs $(A,B)$ for the PDF matrix. Multiply a diagonal entry by $u_A^2$ and an off-diagonal entry by $2u_Au_B$. |
| `coordinates`, `linear_x`, `quadratic_terms` | An 86 × 5 table gives quark family, current, zero-based barred/unbarred quark indices and real/imaginary part. The bin supplies the lepton flavour. `linear_x[20]` selects the interfering coordinates. The 94 rows $(x,y,\mathrm{slot})$ map real quadratic monomials to 33 shared kernels. Count each listed monomial once. |
| `nuisance_labels`, `log_response` | Source labels and (130, 4, 20) dimensionless log responses for the selected PDF. Only the three folded DY theory columns vary between PDF sets. |
| `metadata`, `ct18_midpoint_sm_relative` | Template metadata describe cuts, units, quadrature, source and PDF member fingerprints. The CT18-only 130 × 29 array gives the fractional shift if both beams use a pair’s midpoint instead of the central member. |

**PDF4LHC21_40** uses 40 one-sigma symmetric Hessian shifts, with matrix dimension 41 and P = 861. **CT18NNLO_sym** uses 29 directions about the original CT18NNLO central member, with shifts $(f_+-f_-)/(2\times1.645)$, dimension 30 and P = 465. The latter assumes a Gaussian 90%-to-68% conversion and discards pair asymmetry. Both archives use signed parton densities for the two beams. Only the precomputed kernels are needed at evaluation time. [Default templates](PDF4LHC21_40.npz) · [CT18 templates](CT18NNLO_sym.npz)

## Card

| Keys in `card.yaml` | Meaning |
| --- | --- |
| `analysis_id`, `experiment`, `title`, `report`, `arXiv`, `journal`, `HEPData`, `status` | Package identifier, ATLAS report and publication, and HEPData record number, INSPIRE ID, version and DOI. |
| `kind`, `channel_type`, `likelihood_type`, `run`, `years`, `energy_TeV`, `luminosity_fb_m1`, `overlap_group`, `shared_events_with`, `default` | Data or projection, the template and likelihood classes that read the module (neutral current, Poisson counts), exposure, sample identity and event overlaps relevant to combinations. |
| `channels`, `categories`, `observables`, `mass_edges_GeV`, `labels` | Reconstruction categories, measured observable, exact common mass edges and authoritative row order. |
| `data_file`, `templates`, `file_sha256` | Names relative to this directory and SHA-256 checksums of the three packaged NPZ files. The loader checks the yields and selected template on opening them. |
| `SM_composition`, `systematics`, `nuisance_labels`, `approximations` | Process grouping, nuisance model and axis order, and assumptions entering the model. |
| `sources`, `sources_sha256` | Public references and SHA-256 fingerprints keyed by the URLs of the original downloaded PDF, figure, table, JSON and response inputs. These are provenance records. |

## Check the installed inputs

With `dysmeft` installed, this example checks the channel counts, all 130 means, the central Poisson deviance and the linearised covariance using only packaged resources.

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "ATLAS_ll_Run2"
card = dy.describe_analysis(name)
resource = files("dysmeft.data").joinpath(name, card["data_file"])
sm = dy.Coefficients(basis="down")

with as_file(resource) as path, np.load(path, allow_pickle=False) as data:
    n, lepton = data["observed"], data["lepton"]
    assert [n[lepton == k].sum() for k in (1, 2)] == [12366, 8646]
    assert np.count_nonzero(n == 0) == 42
    rates = np.column_stack((data["dy"], data["background_components"]))
    jacobian = np.einsum("ip,ipk->ik", rates, data["log_response"])
    np.testing.assert_allclose(
        jacobian @ jacobian.T, data["sm_cov_linear"], rtol=2e-14, atol=1e-16
    )

    for pdf_set in card["templates"]:
        fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,), pdf_set=pdf_set))
        result = fit.evaluate(sm)
        np.testing.assert_array_equal(result["labels"], data["labels"])
        np.testing.assert_allclose(result["ratio"], 1.0)
        np.testing.assert_allclose(result["mean"], data["background"], rtol=2e-14)
        np.testing.assert_allclose(result["chi2"], 142.9983018954, rtol=0, atol=1e-8)
```

`evaluate` fixes the nuisance coordinates at the supplied values, zero by default. Use `fit.profile(sm)` to obtain the profiled SM deviance. [Public ATLAS regression test](../../tests/test_atlas.py)
