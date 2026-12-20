# ATLAS lnu Run 2 (`ATLAS_lnu_Run2`)

Unfolded Born-level cross sections of the ATLAS Run 2 high-transverse-mass charged-current Drell–Yan measurement, for each lepton flavour and charge.

| | |
| --- | --- |
| Reference | ATLAS STDM-2018-41, [arXiv:2502.21088](https://arxiv.org/abs/2502.21088), JHEP 07 (2025) 026 |
| Data | pp collisions at 13 TeV, 2015–2018, 140 fb⁻¹ |
| Final states | e⁺ν, e⁻ν̄, μ⁺ν, μ⁻ν̄ |
| Observable | Unfolded dσ/dm_T^W at Born level, 200–5000 GeV |
| Bins | 48 (12 m_T^W bins × two flavours × two charges) |
| Likelihood | Multivariate Gaussian in bin-integrated cross sections (fb); CKM-free charged-current templates |
| Dataset nuisances | 84 Gaussian coordinates (80 experimental sources, luminosity, three theory sources) |
| Public record | [HEPData v3](https://doi.org/10.17182/hepdata.157918.v3) |
| Overlap group | `ATLAS_Run2_CC_e_mu` (default member) |

The module fits the four single-differential spectra ($e^+, e^-, \mu^+, \mu^-$) over $200 \le m_T^W \le 5000\text{ GeV}$. The event selection vetoes any second lepton with $p_T > 20\text{ GeV}$, so the sample shares no signal events with `ATLAS_ll_Run2`. It overlaps the ATLAS Run 2 $W'$ search (arXiv:1906.05609) and the other representations of the same measurement (the double-differential spectra, charge sums and lepton combinations). [ATLAS paper, §§4–9](https://arxiv.org/abs/2502.21088) · [HEPData release v3](https://doi.org/10.17182/hepdata.157918.v3) · [Input card](card.yaml)

## Observables, fiducial definition and experimental inputs

ATLAS unfolds reconstructed detector yields with two Bayesian iterations to a common pre-QED-radiation (**Born**) particle level defined by:
- $p_T^\ell > 65\text{ GeV}$, $p_T^\nu > 85\text{ GeV}$, $|\eta_\ell| < 2.4$, and
- transverse mass $m_T^W = \sqrt{2 p_T^\ell p_T^\nu (1 - \cos\Delta\phi_{\ell\nu})} \in [200, 5000]\text{ GeV}$.

The four separate single-differential spectra come from HEPData v3 tables `ele_plus_mtw`, `ele_minus_mtw`, `muo_plus_mtw`, and `muo_minus_mtw` (Born column). Each channel has **12 $m_T^W$ bins** with edges `[200, 250, 300, 350, 425, 500, 600, 750, 900, 1100, 1400, 2000, 5000]` GeV (no overflow beyond 5000 GeV). Rows in the packaged archive follow channel order `e_plus` (0–11), `e_minus` (12–23), `mu_plus` (24–35), and `mu_minus` (36–47), ordered by increasing $m_T^W$ within each channel. Every published differential cross section $\mathrm{d}\sigma/\mathrm{d}m_T^W$ in $\text{pb/GeV}$ and its uncertainties are multiplied by $1000\,\Delta m_{T,k}^W$ to give consistent **bin-integrated cross sections in fb**.

The nominal SM fiducial cross sections come directly from the exact numerical **`DYTurbo - CT18NNLO`** (NNLO QCD + additive NLO EW) predictions in HEPData v3 tables `lep_physical_plus_mtw` and `lep_physical_minus_mtw` (dependent variable 1), transformed to bin-integrated fb identically to the measurements. All 48 bins are strictly positive; the quark-DY CC EFT/PDF ratio scales the full fiducial cross section in every bin.

| Channel | Bins | Integrated observed [fb] | Integrated SM (`DYTurbo CT18NNLO`) [fb] | Observed / SM | Bin 0 [fb] (200–250 GeV) | Bin 11 [fb] (2000–5000 GeV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e_plus` ($e^+\nu$) | 12 | 2032.7662 | 1988.7751 | 1.0221 | 1075.9000 | 0.092730 |
| `e_minus` ($e^-\bar\nu$) | 12 | 1210.7128 | 1183.5648 | 1.0229 | 664.4500 | 0.036036 |
| `mu_plus` ($\mu^+\nu$) | 12 | 1998.1560 | 1988.7751 | 1.0047 | 1059.1500 | 0.120831 |
| `mu_minus` ($\mu^-\bar\nu$) | 12 | 1227.5832 | 1183.5648 | 1.0372 | 670.5500 | 0.043473 |

**Choice of spectra.** The double-differential release stops at 2000 GeV and merges 900–2000 GeV into one $m_T^W$ bin. Its bins cannot be combined with the 2000–5000 GeV bin of the single-differential spectra, because the two unfoldings have different migrations across 2000 GeV and different unfolding uncertainties. The module therefore uses the single-differential spectra, which reach 5 TeV and keep the separation in charge and flavour.

### Arrays in `measurements.npz`

Read with `numpy.load(..., allow_pickle=False)`. All bin axes follow `card.yaml`'s `labels` (length 48). Cross sections and statistical errors are in **fb**; `stat_covariance` is in **fb²**. [Packaged measurement archive](measurements.npz)

| Array | Shape and meaning |
| --- | --- |
| `labels`, `lepton`, `charge`, `kin_index` | 48 bin labels, lepton generation indices (`1` = $e$, `2` = $\mu$), electric charges (`+1` = $W^+$, `−1` = $W^-$), and 0-based kinematic bin index `0..11`. |
| `mt_bounds_GeV`, `eta_bounds` | `(48, 2)` lower/upper $m_T^W$ edges in GeV and `(48, 2)` $|\eta_\ell|$ bounds `[0.0, 2.4]`. |
| `observed`, `sm_prediction` | Length-48 measured Born cross sections and `DYTurbo - CT18NNLO` SM cross sections in fb. |
| `stat_covariance` | `(48, 48)` statistical covariance in fb²: diagonal sum of `data_stat² + sig_stat² + bkg_stat² + theory_stat²` plus shared off-diagonal `theory_stat` covariance between $e^\pm$ and $\mu^\pm$ in matching $(q, m_T^W)$ bins. |
| `data_stat`, `sig_stat`, `bkg_stat`, `theory_stat` | Individual statistical uncertainty vectors in fb (`Data`, `Sig. MC`, `Bkg. MC`, `DYTurbo stat.`). |
| `nuisance_labels`, `response_up`, `response_down` | 84 correlated source names and `(48, 84)` dimensionless fractional shifts on the prediction at $\theta_j = +1$ and $\theta_j = -1$. |
| `is_onesided`, `is_asymmetric` | Length-84 boolean flags identifying the 13 strictly one-sided and 6 two-sided asymmetric sources. |
| `dyturbo_ct18_pdf90_up`, `dyturbo_ct18_pdf90_down` | Diagnostic `(48,)` fractional 90% CL `DYTurbo CT18NNLO` PDF error envelopes (excluded from the 84 dataset nuisances; proton PDFs enter through the shared project Hessian). |

## Uncertainty model and likelihood

Following ATLAS §9.2, the likelihood is a multivariate Gaussian over the 48 bins with statistical covariance $\Sigma_{\text{stat}}$, 84 independent unit-Gaussian dataset-specific nuisance coordinates $\theta$, and the shared proton PDF Hessian vector $\lambda$:

$$
\chi^2(C,\lambda,\theta) = \left[x - \mu(C,\lambda,\theta)\right]^T \Sigma_{\text{stat}}^{-1} \left[x - \mu(C,\lambda,\theta)\right] + \theta^T \theta + \lambda^T \lambda.
$$

The 84 dataset-specific nuisance coordinates are:
- **0–33 (34 sources):** common experimental systematics shared across all four channels (unfolding, $E_T^{\text{miss}}$, jets, top/diboson/$Z$ backgrounds, pileup).
- **34–65 (32 sources):** electron-only systematics shared across $e^+$ and $e^-$.
- **66–79 (14 sources):** muon-only systematics shared across $\mu^+$ and $\mu^-$.
- **80 (`Luminosity`):** coherent 0.83% Run 2 luminosity uncertainty across all 48 bins (explicitly excluded from all HEPData tables per §8.1 and added here).
- **81–83 (`DYTurbo_Scale`, `DYTurbo_alpha_s`, `DYTurbo_EW`):** coherent non-PDF higher-order theory variations from `lep_physical_{plus,minus}_mtw` (7-point QCD scales, $\alpha_s \pm 0.001$, and one-sided multiplicative-vs-additive NLO EW difference from −0.50% to −6.65%).

Signed correlations across charges and bins are preserved verbatim from HEPData (e.g. `Muon Sagitta Global` and `PTextra` carry opposite signs in $\mu^+$ and $\mu^-$). Experimental fractional shifts $\delta_{\text{exp},\pm}$ on the data map to $\delta_{\mu,\pm} = (1 + \delta_{\text{exp},\pm})^{-1} - 1$ on the prediction. Under `experimental_model="multiplicative"`, each source enters through a smooth $C^2$ quintic-linear interpolation of $\log(1 + \delta_{\mu,\pm})$:

$$
\mu_i(C,\lambda,\theta) = \sigma_i^{\text{SM}}\,R_i(C,\lambda)\,\exp\!\left[\sum_{j=1}^{84} h_{ij}(\theta_j)\right],
$$

matching $\mu_i \mapsto \mu_i(1 + \delta_{\mu,+})$ at $\theta_j = +1$ and $\mu_i(1 + \delta_{\mu,-})$ at $\theta_j = -1$, while preserving all 13 one-sided and 6 asymmetric responses. Setting `experimental_model="additive"` shifts $\mu_i$ linearly by $\sigma_i^{\text{SM}} \sum_j \tilde h_{ij}(\theta_j)$.

**PDF exclusion and inter-dataset independence:** The `DYTurbo` PDF error column is excluded from the 84 nuisances so proton PDFs enter once through the shared project Hessian (`PDF4LHC21_40` or `CT18NNLO_sym`). One small background-subtraction PDF term (`$t\bar{t}$ NNPDF`) remains inside the 80 HEPData experimental sources. Because `ATLAS_ll_Run2` (139 fb⁻¹ ± 1.7%, source model of that module) and `ATLAS_lnu_Run2` (140 fb⁻¹ ± 0.83%, HEPData sources) use distinct luminosity calibrations and systematic models with no cross-analysis correlation release, their experimental nuisance blocks are independent while sharing one proton PDF vector and prior.

**Subtracted backgrounds stay at the SM.** ATLAS estimates the backgrounds with one prompt lepton ($Z\to\ell\ell$, $W\to\tau\nu$ and $Z\to\tau\tau$ with a leptonic τ decay, diboson and top) from SM simulation and subtracts them before unfolding. The EFT ratio therefore acts only on the unfolded $W\to e\nu$ and $W\to\mu\nu$ cross sections. An operator with τ indices, or one imposed on all lepton flavours, does not change the subtracted $W\to\tau\nu\to\ell\nu\nu$ feed-down, and neutral-current contact terms do not change the subtracted $Z\to\ell\ell$.

## Signed CC EFT and PDF templates

The two public template archives (`PDF4LHC21_40.npz`, 13.5 MB; `CT18NNLO_sym.npz`, 7.3 MB) store massless five-flavour Born-level LO CC kernels integrated over the exact ATLAS fiducial cuts with $\mu_F = \sqrt{\hat s}$ and fixed $G_\mu$ inputs. Unlike NC templates, the CC kernels are **CKM-free** and indexed by the six quark pairs $(d_i, u_j) \in \{d,s,b\} \times \{u,c\}$, enabling arbitrary runtime CKM variations and both `down` and `up` Warsaw bases. At evaluation time, the public reader (`CCTemplates`) applies the requested CKM to the SM and signed interference kernels, conjugates couplings for the opposite charge while keeping the $W$-width sign, sums all three unobserved neutrino flavours incoherently (retaining LFV operators), retains scalar–tensor odd-angular interference and full bilinear mixed PDF–EFT terms, clips the inclusive cross section once per final bin with $P(x) = \max(0, x)$, and divides by the fixed central-PDF reference evaluated at the PDG reference CKM:

$$
R_i(C,\lambda) = \frac{\max\big(0, \sigma_i^{\text{LO}}(C, V_{\text{CKM}}, \lambda)\big)}{\sigma_i^{\text{LO}}(0, V_{\text{CKM}}^{\text{ref}}, 0)}.
$$

| Archive field | Shape and interpretation |
| --- | --- |
| `S`, `L`, `Q` | `(48, 6, P)`, `(48, 12, P)`, `(48, 24, P)` CKM-free packed PDF-matrix kernels in `fb`, `fb TeV²`, `fb TeV⁴` for the 6 quark pairs. |
| `pdf_a`, `pdf_b` | Length-`P` upper-triangle index pairs `(A, B)` (`P = 861` for `PDF4LHC21_40`, `P = 465` for `CT18NNLO_sym`). |
| `quark_pairs` | `(6, 2)` zero-based `(down_index, up_index)` pairs: `(0,0), (0,1), (1,0), (1,1), (2,0), (2,1)`. |
| `charges`, `leptons` | Length-48 bin charge (`+1`/`−1`) and lepton generation (`1`/`2`) arrays matching `measurements.npz`. |
| `metadata`, `ct18_midpoint_sm_relative` | Cuts, quadrature orders `(10, 12, 10)`, EW inputs, source and LHAPDF member SHA-256 fingerprints; for `CT18NNLO_sym`, the `(48, 29)` pair-midpoint diagnostic (max absolute shift `0.0182`). |

[Default PDF4LHC21_40 templates](PDF4LHC21_40.npz) · [Alternative CT18NNLO_sym templates](CT18NNLO_sym.npz)

## Numerical accuracy and approximations

- **Quadrature.** Increasing the Gauss–Legendre orders in $(m_T, |\eta|, y^*)$ from `(10, 12, 10)` to `(14, 16, 14)` changes `S`, `L` and `Q` by at most `5.54e-6`, `6.07e-6` and `9.31e-6`.
- **Higher orders.** The LO templates assume common higher-order QCD and EW corrections for the SM and the EFT terms. The central SM reference is the `DYTurbo CT18NNLO` prediction for both PDF sets ($R_i(0,0) = 1$).
- **Omitted effects.** QED PDF shifts (`CT18qed`, up to −3% at the highest $m_T^W$) and bin-to-bin statistical correlations from the unfolding are not included.
- **One-sided sources.** The 13 one-sided shifts are used as published, without mirroring.
- **Unfolding.** ATLAS tested the unfolding with linear $m_T^W$ reweightings of ±20% and ±50% at low $m_T^W$ (§6.4). Its response to a large deformation of the high-$m_T^W$ tail is not covered by those tests.

## Check the installed inputs

With `dysmeft` installed, this check verifies the channel integrals, central SM ratio, central fixed-nuisance $\chi^2$, and profiled SM $\chi^2$ using only packaged resources.

```python
from importlib.resources import as_file, files

import dysmeft as dy
import numpy as np

name = "ATLAS_lnu_Run2"
card = dy.describe_analysis(name)
resource = files("dysmeft.data").joinpath(name, card["data_file"])
sm = dy.Coefficients(basis="down")

with as_file(resource) as path, np.load(path, allow_pickle=False) as data:
    obs, sm_pred = data["observed"], data["sm_prediction"]
    assert len(obs) == 48 and data["response_up"].shape == (48, 84)
    np.testing.assert_allclose(obs[:12].sum(), 2032.7662, atol=1e-4)
    np.testing.assert_allclose(sm_pred[:12].sum(), 1988.7751, atol=1e-4)

    for pdf_set, expected_prof in [("PDF4LHC21_40", 24.696435), ("CT18NNLO_sym", 23.543338)]:
        fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,), pdf_set=pdf_set))
        fixed = fit.evaluate(sm)
        np.testing.assert_array_equal(fixed["labels"], data["labels"])
        np.testing.assert_allclose(fixed["ratio"], 1.0, rtol=1e-14)
        np.testing.assert_allclose(fixed["mean"], sm_pred, rtol=1e-14)
        np.testing.assert_allclose(fixed["chi2"], 152.3334405178, rtol=0, atol=1e-7)
        prof = fit.profile(sm)
        np.testing.assert_allclose(prof["chi2"], expected_prof, rtol=0, atol=1e-4)
```

[Public likelihood guide](../../docs/likelihood.md) · [CC regression tests](../../tests/test_atlas_cc.py)
