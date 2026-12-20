# Electron-sector Wilson-coefficient profiles

CMS ll Run 2 observed 34 dielectron events between 1.9 and 3.5 TeV against a nominal background of 20.61. This example compares how a single electron coefficient fits that excess, the ATLAS ll Run 2 and CMS ll Run 3 spectra, and the five light-lepton analyses together. All 26 combined 95% confidence sets include the Standard Model (SM). [CMS ll Run 2 counts and covariance](../../data/CMS_ll_Run2/README.md) · [Combined confidence intervals](summary.pdf)

![Observed likelihood profiles for Ced_1122 in the three dilepton searches and the five-analysis combination](Ced_1122.png)

For the first-generation down-quark coefficient `Ced_1111`, CMS ll Run 2 prefers +0.0271 TeV⁻². ATLAS ll Run 2 and CMS ll Run 3 prefer −0.0180 and −0.0192 TeV⁻², respectively. The five-analysis fit has its minimum at −0.0200 TeV⁻² and includes zero at 95% confidence. [Vector figure](Ced_1111.pdf)

![Observed likelihood profiles for Ced_1111, showing the CMS ll Run 2 minimum at positive coefficient and the ATLAS ll Run 2 and CMS ll Run 3 minima at negative coefficient](Ced_1111.png)

## Fit improvements over the Standard Model

Each entry is χ² at the profiled SM point minus χ² at that fit’s own minimum. Bold entries mark the largest improvement among the 26 coefficients for each dataset selection. The table also includes the first-generation down-quark example above. Each column uses the same data for every coefficient. The values have no correction for searching across the 26 directions. [Saved profiles and interval endpoints](profiles.json)

| Coefficient | CMS ll Run 2 | ATLAS ll Run 2 | CMS ll Run 3 | All five |
|---|---:|---:|---:|---:|
| [`Ced_1122`](Ced_1122.pdf) | **7.105** | 0.133 | 1.422 | 2.013 |
| [`Ced_1111`](Ced_1111.pdf) | 5.932 | 0.997 | 3.009 | 2.041 |
| [`Ceu_1111`](Ceu_1111.pdf) | 5.615 | **1.945** | 2.174 | 0.554 |
| [`Clq3_1122`](Clq3_1122.pdf) | 6.192 | 1.276 | **3.971** | 0.006 |
| [`Cqe_1111`](Cqe_1111.pdf) | 5.147 | 0.839 | 2.825 | **2.617** |

The signs matter for `Clq3_1122`. CMS ll Run 2 prefers +0.0655 TeV⁻² and CMS ll Run 3 prefers −0.0552 TeV⁻². The combined best fit is +0.0016 TeV⁻². At the CMS ll Run 3 optimum, refitting the combined nuisances gives Δχ² = 2.887 relative to the combined minimum, inside the combined 95% interval. [Coefficient profile](Clq3_1122.pdf)

## What enters the fit

The observed fits vary one real Warsaw coefficient at a time in the down-quark basis at 2 TeV. Coefficients are in TeV⁻². All other coefficients are zero. The predictions include the SM, its interference with the dimension-six amplitude and the dimension-six square. The saved fits profile the 40 `PDF4LHC21_40` Hessian coordinates and all dataset nuisances, with the CKM parameters fixed at their central values. [Likelihood and nuisance model](../../docs/likelihood.md)

The black global curve combines ATLAS ll Run 2, CMS ll Run 2, CMS ll Run 3, ATLAS lnu Run 2 and CMS lnu Run 2 (356 bins). Each coloured curve is a standalone fit for a dataset with direct dependence on that coefficient. For a neutral-current-only coefficient the charged-current data still help constrain the shared proton PDFs. The dilepton fits include both electron and muon bins. The electron coefficient changes the dielectron spectrum, and both channels constrain nuisances. CMS ll Run 3 uses 58 mass bins per flavour from the preliminary inclusive spectra. The CMS resonance search also uses detector categories and local mass-window fits. [ATLAS ll Run 2](../../data/ATLAS_ll_Run2/README.md) · [CMS ll Run 3](../../data/CMS_ll_Run3/README.md) · [CMS preliminary result](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/index.html)

The ten operator classes have electron indices `11` and flavour-diagonal quark indices `jj`. The `Cqe` key puts the quark indices first. Up-type singlets cover up and charm in the five-flavour templates. Down-type singlets and Warsaw-down doublets include the third generation. The scalar and tensor scans vary the real part. Their one-coefficient rates depend on the squared modulus, so the profiles also apply along any fixed phase. [Warsaw and template conventions](../../docs/theory.md)

## Individual profiles

Each figure measures Δχ² from each curve’s own minimum and displays it up to 10. Zero on the horizontal axis is the SM. The horizontal lines mark the one-parameter asymptotic thresholds of 0.98895 (68%) and 3.84146 (95%). For the scalar and tensor directions the parameter |C|² has a boundary at zero. The summary shows every component of each combined confidence set. [Combined summary](summary.pdf) · [Numerical results](profiles.json)

| Operator | First quark generation | Second | Third |
|---|---|---|---|
| `Clq1` | [1111](Clq1_1111.pdf) | [1122](Clq1_1122.pdf) | [1133](Clq1_1133.pdf) |
| `Clq3` | [1111](Clq3_1111.pdf) | [1122](Clq3_1122.pdf) | [1133](Clq3_1133.pdf) |
| `Clu` | [1111](Clu_1111.pdf) | [1122](Clu_1122.pdf) | — |
| `Cld` | [1111](Cld_1111.pdf) | [1122](Cld_1122.pdf) | [1133](Cld_1133.pdf) |
| `Cqe` | [1111](Cqe_1111.pdf) | [2211](Cqe_2211.pdf) | [3311](Cqe_3311.pdf) |
| `Ceu` | [1111](Ceu_1111.pdf) | [1122](Ceu_1122.pdf) | — |
| `Ced` | [1111](Ced_1111.pdf) | [1122](Ced_1122.pdf) | [1133](Ced_1133.pdf) |
| `Cledq` | [1111](Cledq_1111.pdf) | [1122](Cledq_1122.pdf) | [1133](Cledq_1133.pdf) |
| `Clequ1` | [1111](Clequ1_1111.pdf) | [1122](Clequ1_1122.pdf) | — |
| `Clequ3` | [1111](Clequ3_1111.pdf) | [1122](Clequ3_1122.pdf) | — |

## Reproduce the figures

From the public package root (the directory containing `pyproject.toml`), install the plotting extra and redraw all figures from the supplied JSON.

```sh
python -m pip install '.[plots]'
python examples/ee_operators/plot_profiles.py
```

To repeat the full scan, run `python examples/ee_operators/scan_profiles.py`. The completed fits go into `profiles.json` beside the script. Its `metadata` gives the package version, likelihood card, input hashes and approximations for the five analyses. The per-coefficient records give the global and individual best fits, sampled profiles, intervals at both levels and numerical checks.

To reproduce just the strongest CMS ll Run 2 preference and draw it in a separate directory, run

```sh
python examples/ee_operators/scan_profiles.py --coefficient Ced_1122 --output single/profiles.json
python examples/ee_operators/plot_profiles.py single/profiles.json
```

`--points N` sets the base grid size (odd, at least 31, default 51). Custom scans default to `custom/profiles.json` inside the example folder. The plotter writes beside its input unless given `--output-dir DIR`. [Scan script](scan_profiles.py) · [Plot script](plot_profiles.py)
