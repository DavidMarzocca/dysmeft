# DYSMEFT

*This repository accompanies the paper "DYSMEFT: EFT constraints from Drell–Yan tails in the AI era" ([arXiv:2612.33302](https://arxiv.org/abs/2612.33302)).*

**A public likelihood for dimension-six semileptonic operators from high-mass Drell–Yan data at the LHC.**

DYSMEFT evaluates the likelihood of ATLAS and CMS high-mass Drell–Yan data as a function of the Wilson coefficients of the semileptonic four-fermion operators of the SMEFT in the Warsaw basis. It covers neutral-current (pp → ℓ⁺ℓ⁻) and charged-current (pp → ℓν) production for ℓ = e, μ, τ. The experimental inputs, the theory templates and the nuisance model of every analysis ship with the package, so a fit needs no event generation and no PDF library.

![Observed 95% CL region in the W and Y parameters for each analysis and their combination](examples/WY/wy_95cl.png)

## Features

- **Full semileptonic operator set.** The ten operator classes `Clq1`, `Clq3`, `Clu`, `Cld`, `Cqe`, `Ceu`, `Ced`, `Cledq`, `Clequ1` and `Clequ3`, with any flavour indices and complex coefficients, in TeV⁻².
- **No built-in flavour assumption.** The templates are stored in mass-basis contact coordinates. The package maps the Warsaw coefficients onto them for the quark basis you choose (up or down) with the full CKM matrix, so any flavour scenario can be imposed when the likelihood is evaluated.
- **SM, interference and dimension-six square** in every bin, or interference only as an option.
- **Proton PDFs profiled together with the Wilson coefficients.** One Hessian nuisance vector is shared by all analyses and constrained once. The dependence on it is exact and bilinear in the two beams, including the mixed PDF–EFT terms. `PDF4LHC21_40` is the default set and `CT18NNLO_sym` the alternative.
- **Seven analyses, 421 bins, one fit.** Each analysis keeps its own experimental nuisance model, built from the information its collaboration released. Analyses can be fitted alone or in any combination of independent datasets.
- **Profile-likelihood scans** in one or two parameters, along single coefficients or along directions that move several coefficients together. Disconnected confidence regions are retained.
- **Optional floating CKM parameters** with PDG priors.
- **Python API and command line** with JSON output, WCxf import and export, and a differentiable float64 JAX implementation.

## Analyses

The default combination contains 421 bins (270 NC ee/μμ counting bins, 13 unfolded NC ττ bins, 38 CC eν/μν counting bins, 52 CC τν counting bins and 48 unfolded CC bins) and uses one common proton PDF constraint.

| Analysis | Experimental reference | Channel | Bins | Dataset-specific nuisances | Dataset guide |
|---|---|---|---:|---:|---|
| ATLAS ll Run 2 | ATLAS EXOT-2019-16, [arXiv:2006.12946](https://arxiv.org/abs/2006.12946) | NC ee, μμ | 130 | 20 | [Reconstructed mass spectra and source model](data/ATLAS_ll_Run2/README.md) |
| ATLAS lnu Run 2 | ATLAS STDM-2018-41, [arXiv:2502.21088](https://arxiv.org/abs/2502.21088) | CC eν, μν | 48 | 84 | [Unfolded transverse-mass spectra and CKM-free templates](data/ATLAS_lnu_Run2/README.md) |
| ATLAS tautau Run 2 | ATLAS EXOT-2022-42, [arXiv:2503.19836](https://arxiv.org/abs/2503.19836) | NC τ_had τ_had | 13 | 55 | [Unfolded visible-mass spectrum and τ templates](data/ATLAS_tautau_Run2/README.md) |
| CMS ll Run 2 | CMS-EXO-19-019, [arXiv:2103.02708](https://arxiv.org/abs/2103.02708) | NC ee, μμ | 24 | 24 | [Counts and covariance construction](data/CMS_ll_Run2/README.md) |
| CMS lnu Run 2 | CMS-EXO-19-017, [arXiv:2202.06075](https://arxiv.org/abs/2202.06075) | CC eν, μν | 38 | 12 | [Transverse-mass counts and process composition](data/CMS_lnu_Run2/README.md) |
| CMS taunu Run 2 | CMS-EXO-21-009, [arXiv:2212.12604](https://arxiv.org/abs/2212.12604) | CC τ_had ν | 52 | 52 | [Per-year transverse-mass counts, covariance and τν templates](data/CMS_taunu_Run2/README.md) |
| CMS ll Run 3 | [CMS-PAS-EXO-25-021](https://inspirehep.net/literature/3161109) (preliminary, not on arXiv) | NC ee, μμ | 116 | 18 | [Reconstructed mass spectra and source model](data/CMS_ll_Run3/README.md) |

Each analysis has an identifier, used in code and file names (`CMS_ll_Run2`), and a display name, the identifier written with spaces (`CMS ll Run 2`). In the names, `ll` stands for ee and μμ, `lnu` for eν and μν, `tautau` for ττ and `taunu` for τν. `dy.analysis_label("CMS_ll_Run2")` returns the display name, and `dy.analysis_label(..., typeset=True)` the form with symbols (ℓℓ, ℓν, ττ, τν) used in figures.

## Installation

DYSMEFT needs Python 3.11 or newer. Clone the repository and install from the directory that contains `pyproject.toml`:

```sh
git clone https://github.com/DavidMarzocca/dysmeft.git
cd dysmeft
python -m pip install .
```

Or install directly from GitHub without cloning:

```sh
python -m pip install "git+https://github.com/DavidMarzocca/dysmeft.git"
```

Optional extras: `".[plots]"` adds Matplotlib for `dysmeft.plots`, `".[wcxf]"` the `wilson` package for basis translations, and `".[test]"` the test dependencies (or `"dysmeft[plots] @ git+https://github.com/DavidMarzocca/dysmeft.git"`).

### Check the installation

Run this Standard Model fit in Python to check that the installed likelihood can load and profile all seven datasets.

```python
import math
import dysmeft as dy

fit = dy.Likelihood(dy.Card(basis="down"))
sm = fit.profile(dy.Coefficients(basis="down"))
print(dy.build_info())
print(len(sm["labels"]), sm["chi2"], len(sm["clipped_bins"]))
assert sm["valid"] and len(sm["labels"]) == 421 and not sm["clipped_bins"]
assert math.isclose(sm["chi2"], 362.541881, abs_tol=1e-4, rel_tol=0)
```

Expect 421 bins, χ² ≈ 362.541881 and zero clipped bins. The default fit profiles the shared `PDF4LHC21_40` directions and dataset nuisances with fixed CKM parameters. All Wilson coefficients are zero. The first call compiles the numerical kernels.

Use `dy.build_info()` to identify the installed version and source fingerprint. The command `dysmeft list-analyses --json` lists the installed analyses ([CLI guide](docs/dysmeft_CLI.md)).

## Quick start

This example bounds the real electron–up-quark coefficient `Clu_1111` in the down basis with all other coefficients at zero. At each trial value the PDF and the experimental nuisance parameters are refitted.

```python
import dysmeft as dy

card = dy.Card(basis="down", profile_pdf=True, profile_experimental=True)
fit = dy.Likelihood(card)
sm = dy.Coefficients(basis=card.basis)
scan = fit.scan_1d(sm, "Clu_1111", (-0.06, 0.06), points=31)
assert not any(scan["touches_bounds"])
print(scan["intervals"])  # All observed 95% interval components, in TeV^-2
```

For the default combination of the seven analyses with `PDF4LHC21_40`, the interval is approximately **[−0.0106, +0.0226] TeV⁻²** at Δχ² = 3.84146 from the best fit.

**Choosing the analyses.** Pass `analyses=` to the card, for example:

| Selection | `analyses=` |
|---|---|
| One analysis | `("CMS_lnu_Run2",)` |
| Neutral current, ee and μμ | `("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")` |
| Charged current, eν and μν | `("ATLAS_lnu_Run2", "CMS_lnu_Run2")` |
| τ final states | `("ATLAS_tautau_Run2", "CMS_taunu_Run2")` |

The selected analyses share one PDF nuisance vector and keep their own experimental nuisance parameters.

**Other card options.** `pdf_set` (`"PDF4LHC21_40"` or `"CT18NNLO_sym"`), `eft_terms` (`"quadratic"` or `"linear"`), `profile_pdf`, `profile_experimental`, `ckm` and `profile_ckm` (see [CKM parameters](#ckm-parameters)).

**Other entry points.**

- `fit.evaluate(c)` gives the prediction and χ² at nominal nuisance values, and `fit.profile(c)` the nuisance fit at that point.
- `fit.scan_1d` and `fit.scan_2d` scan one or two single coefficients.
- `fit.scan_line(point, bounds)` and `fit.scan_plane(point, axes)` scan directions that move several coefficients together, such as W and Y or a lepton-flavour-universal coefficient; `point` is a function that returns the coefficients at the scan coordinates.
- `dysmeft.plots` draws saved scans in a common style.

When you scan another coefficient, choose bounds that contain every region of interest, widen them if a confidence region touches the edge, and check the result on a finer grid.

## CKM parameters

The CKM matrix enters the fit in two places: the rotation of the Warsaw coefficients to the quark mass basis, and the SM charged current. It is built from the four parameters of the standard parametrisation, `s12`, `s13`, `s23` and `delta_rad`, whose central values and uncertainties are those of the PDG global fit (`config/sm_inputs.yaml`).

- **Fixed (default).** All four parameters stay at their central values.
- **Changed.** Pass other values with `ckm=`, for example `dy.Card(basis="down", ckm=dy.load_sm_inputs().ckm._replace(s12=0.2260))`.
- **Floating.** List the parameters to fit in `profile_ckm`. Each one gets a Gaussian prior with its PDG uncertainty and is fitted together with the PDF and experimental nuisances, in `profile` and in every scan.

```python
import dysmeft as dy

card = dy.Card(basis="down", profile_ckm=("s12", "s23"))  # or dy.CKM_PARAMETERS for all four
fit = dy.Likelihood(card)
result = fit.profile(dy.Coefficients(basis="down", values={"Clq3_1111": 0.002}))
print(result["chi2"], result["ckm"], result["ckm_pulls"])
```

The PDG priors are much tighter than the constraint from these data, so floating the parameters changes the fits very little; that is why they are fixed by default. [Details and options](docs/likelihood.md#floating-ckm-parameters)

## Worked examples

Each folder under `examples/` is self-contained: its `scan_*.py` runs the fits and saves them as JSON, its `plot_*.py` draws the figure from the saved files, and its page gives the numbers. Every script states its analyses and coefficients at the top.

| Example | Coefficients | Analyses |
|---|---|---|
| [WY](examples/WY/README.md) | Universal W and Y (two-parameter contours) | All seven, each alone, per experiment and combined |
| [LFU](examples/LFU/README.md) | `Clq1_ll11`, `Clq3_ll11`, equal for e, μ and τ, with PDFs fixed and profiled | All seven, each alone, NC only, CC only and combined |
| [TAU](examples/TAU/README.md) | `Clq1_3311`, `Clq3_3311` | The two τ analyses |
| [Mu_Bottom](examples/Mu_Bottom/README.md) | `Clq1_2233`, `Clq3_2233` | The five analyses without τ leptons |
| [RD_ST](examples/RD_ST/README.md) | `Clequ1_3332`, `Clequ3_3332` (scalar and tensor, τ τ c b) | The two τ analyses |
| [ee_operators](examples/ee_operators/README.md) | 26 electron coefficients with flavour-diagonal quark indices, one at a time | CMS ll Run 2, ATLAS ll Run 2 and CMS ll Run 3 individually, with both light-lepton charged-current searches in the combination. For `Ced_1111`, CMS ll Run 2 favours the opposite sign to the other two. [Profile](examples/ee_operators/Ced_1111.pdf) |

## Documentation

- [The likelihood](docs/likelihood.md): datasets, prediction, statistical model, card options and Python API.
- [Command-line interface](docs/dysmeft_CLI.md): subcommands, options, JSON output and examples for the `dysmeft` CLI.
- [Coefficient conventions, contact couplings and templates](docs/theory.md): Warsaw operators, quark bases, CKM, mass-basis contact interactions and tree-level matching, cross-section template layout and direct contact-space usage.
- Dataset guides, one per analysis, linked in the table above: sources, binning, arrays, uncertainty model, templates and approximations.
- [Notes for AI agents](AGENTS.md): a short orientation for automated use.

## Repository layout

| Path | Contents |
|---|---|
| `src/dysmeft/` | The Python package: coefficients, flavour and CKM, templates, likelihood, statistics, scans, plots and command line |
| `config/` | Electroweak and CKM inputs (`sm_inputs.yaml`) and the default card (`likelihood_card.yaml`) |
| `data/<analysis>/` | One module per analysis: `README.md`, `card.yaml`, the experimental inputs (`yields.npz` or `measurements.npz`) and one template archive per PDF set |
| `docs/` | Likelihood, CLI and convention guides |
| `examples/` | Six worked examples with scripts, saved scans and figures |
| `tests/` | The test suite |
| `CITATION.cff` | Machine-readable software citation |
| `LICENSE`, `LICENSE-CC-BY-4.0`, `NOTICE.md` | Licence texts, attribution and experimental sources |

## Conventions

- Wilson coefficients are dimensionful, in TeV⁻², and refer to the scale of the data (nominal 2 TeV); no renormalisation-group running is applied.
- Operators are those of the Warsaw basis at dimension six, at tree level, with electroweak inputs in the Gμ scheme.
- Indices are 1-based: `Clq3_2211` is the triplet operator with two muons and two first-generation quark doublets.
- The quark basis (`"down"` or `"up"`) must be given explicitly.
- Confidence regions are asymptotic profile-likelihood regions: Δχ² = 3.84146 for one parameter and 5.99146 for two at 95% CL.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q tests
```

The tests exercise both PDF sets, check the shared PDF penalty in combinations and reprofile points on the saved boundaries of every example. Each dataset guide also ends with a short check of the installed inputs.

## Citing

If you use DYSMEFT, please cite the accompanying paper ([CITATION.cff](CITATION.cff)):

> David Marzocca, *DYSMEFT: EFT constraints from Drell–Yan tails in the AI era*, [arXiv:2612.33302](https://arxiv.org/abs/2612.33302).

Please also cite the experimental analyses that enter your fit (references in the table above) and the PDF sets used by the templates, [PDF4LHC21](https://arxiv.org/abs/2203.05506) and [CT18](https://arxiv.org/abs/1912.10053).

## Licence

The software is distributed under the [MIT licence](LICENSE). Original documentation, figures, templates and example results are available under [CC BY 4.0](LICENSE-CC-BY-4.0). Experimental inputs retain the terms of their sources. See the [attribution and source notices](NOTICE.md).

## Author

David Marzocca (INFN Trieste).
