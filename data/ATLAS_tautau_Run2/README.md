# ATLAS tautau Run 2 (`ATLAS_tautau_Run2`)

Unfolded particle-level cross sections of the ATLAS Run 2 high-mass τ_had τ_had measurement, in bins of the visible di-τ mass.

| | |
| --- | --- |
| Reference | ATLAS EXOT-2022-42, [arXiv:2503.19836](https://arxiv.org/abs/2503.19836), JHEP 10 (2025) 054 |
| Data | pp collisions at 13 TeV, 2015–2018, 140 fb⁻¹ |
| Final state | Two hadronically decaying τ leptons, inclusive in jets |
| Observable | Unfolded visible mass m_vis, 100 GeV to an overflow above 635 GeV |
| Bins | 13 |
| Likelihood | Multivariate Gaussian in bin-integrated cross sections (fb); neutral-current τ templates from showered events |
| Dataset nuisances | 55 Gaussian coordinates (53 systematic sources, MEPS@NLO scale, luminosity) |
| Public record | [HEPData v2](https://doi.org/10.17182/hepdata.155470.v2), Tables 1 and 3; Figure 6 of the paper |
| Overlap group | `ATLAS_Run2_tautau` (default member) |

The detector-level fit in b-jet categories of the same paper and the earlier ATLAS search arXiv:2002.12223 share events with this measurement and are not used.

## Observable and bins

Particle-level visible di-τ mass of exactly two prompt, hadronically decaying, opposite-sign τ: visible p_T > 20 GeV, |η| < 2.47 excluding 1.37–1.52, leading/subleading p_T > 90/60 GeV, m_vis > 100 GeV. Thirteen bins, in this order (`labels`):

100–145, 145–160, 160–175, 175–205, 205–235, 235–275, 275–315, 315–355, 355–395, 395–455, 455–515, 515–635 GeV, and an overflow above 635 GeV.

All arrays are bin-integrated cross sections in fb (HEPData densities × bin width; the overflow is already integrated), covariances in fb². Every process passing the fiducial selection is signal; ATLAS subtracted misidentified τ in the unfolding.

## Prediction

μ_I = SM_I + DY_I (R_I − 1) + shifts, where

- `sm_prediction`: HEPData Table 1 MEPS@NLO total (Sherpa 2.2.11 Drell–Yan, top, single top, diboson, H → ττ);
- `dy_prediction`: the separate Sherpa Drell–Yan curve of the paper's Figure 6, read from the vector figure (readout precision 2 × 10⁻⁵). DY is 64% of the total in the first bin, 78–86% in 145–635 GeV and 92% in the overflow. The figure's two SM totals exceed HEPData by a common additive non-DY component (1.6–3.4%); the DY curve is used in absolute terms;
- R_I: ratio of the signed fiducial ττ cross section at the requested Wilson coefficients and PDF nuisances to the central SM, from the templates. Only DY_I is rescaled; the residual (mostly top) is fixed.

## Templates

`PDF4LHC21_40.npz` and `CT18NNLO_sym.npz` hold the signed fiducial kernels.

- **Events.** LO five-flavour q q̄ → τ⁻τ⁺ generated with MadGraph5 3.5.3 and a mass-basis contact-interaction UFO model, showered, hadronised and τ-decayed with Pythia 8.312, and selected with the particle-level definition of the paper.
- **τ helicities.** Every generated event is decayed in each of the four (τ⁻, τ⁺) helicity configurations, and each configuration is weighted with its tree-level squared helicity amplitude, a quadratic form in the 86 real τ contact coordinates, times the two-beam Hessian PDF products at μ_F = m_ττ. The visible-mass acceptance therefore distinguishes LL from RR, LR from RL and same- from opposite-helicity (scalar and tensor against vector) structures. The helicity written in the MadGraph event record is not used.
- **Normalisation.** The weights use the density of the generated events summed over helicities, normalised to the analytic LO cross section in strata of m_ττ, quark channel, cos θ and |y|.
- **Layout.** `coordinates` and `linear_x` follow the light-lepton neutral-current templates, read for lepton index 3. The archive carries its own `quadratic_terms` slot map (75 kernels for 120 monomials). The packed PDF entry (A, B) is the symmetric average ½(f₁ᴬf₂ᴮ + f₁ᴮf₂ᴬ) of the two beams' Hessian components.
- **Statistical precision.** The Monte Carlo precision of the central SM templates is 6.3% (100–145 GeV), 5.8% (145–160 GeV), 3.4% (160–175 GeV), 1.3–1.8% (175–235 GeV) and at most 0.73% above 235 GeV. In the ratio R the events are shared between numerator and denominator, and the uncertainty cancels exactly at the SM. No template uncertainty enters the covariance.

## Uncertainty model

- `stat_covariance` (fb²): HEPData Table 3 (statistical, exactly diagonal) plus the MEPS@NLO Monte Carlo statistics (diagonal).
- `absolute_response` (fb, 54 columns named in `absolute_labels`): one standard-normal nuisance per systematic source of HEPData Table 1 (53 sources, with the HEPData labels), followed by `MEPS@NLO scale`. Each nuisance shifts all bins together by the published amounts. The summed squares of the 53 sources equal the diagonal of HEPData Table 4 to 7 × 10⁻⁷, and their bin-to-bin correlations range from 0.42 to 1 (median 0.80). The fake-background uncertainty is listed twice with identical values (`FAKES_ErrorTotal_err`, `Fakes`); both are kept, as in the ATLAS total. Table 4 itself is the outer product of the total systematic errors (rank one) and is not used.
- `MEPS@NLO scale`: the scale uncertainty of the SM prediction as one coherent nuisance, with the average of its upward and downward sizes (5.7–13.5% of the prediction). It does not scale with R. `theory_scale` and `theory_mc_stat` hold the per-bin sizes.
- `response_up` (`luminosity`): 0.83% relative; not contained in the HEPData uncertainties.
- PDFs: only through the shared Hessian of the selected PDF set. The MEPS@NLO PDF uncertainty is not used.

This is the construction ATLAS used for the χ² of the particle-level spectrum quoted in the paper (per-source shifts and theory uncertainty correlated between bins). With the MEPS@NLO PDF uncertainty added as a further coherent source, as in that calculation, the inputs give χ² = 8.90 for 13 bins and p = 0.780; the paper quotes p = 0.78.

## Approximations

- LO hard process; the higher-order corrections of the experiment's prediction are assumed to factorise from the EFT dependence.
- HEPData gives the source shifts without sign, so every source moves all bins in the same direction. For sources that move events between bins (energy scales, unfolding) this overstates the correlation.
- Transverse τ spin correlations are neglected.
- Photon-induced τ pairs are not modelled and are not rescaled.
- ATLAS tested its unfolding with a leptoquark injection, changes in the top/DY composition and a reweighting of the visible-τ momentum. These tests do not quantify the bias for an arbitrary chiral, scalar or tensor deformation.
- Experimental nuisances are independent of those of the other datasets, and the event overlap with the ee/μμ and ℓν modules is taken as zero (two identified hadronic τ leptons are required).

## Check the installed inputs

With `dysmeft` installed, this selects the analysis alone, profiles the SM point and scans one coefficient (down basis, linear + quadratic terms).

```python
import dysmeft as dy

card = dy.Card(basis="down", analyses=("ATLAS_tautau_Run2",))
fit = dy.Likelihood(card)
sm = dy.Coefficients(basis="down")
print(fit.profile(sm)["chi2"])                       # SM chi^2 ≈ 8.88, 13 bins, PDF and experimental nuisances profiled
scan = fit.scan_1d(sm, "Clq3_3311", (-0.1, 0.1), points=81)
print(scan["intervals"])                             # ≈ [[-0.0247, 0.0295]] TeV^-2 (95% CL)
```
