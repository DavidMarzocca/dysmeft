# Observed 95% confidence region for the τ singlet and triplet

This example builds the likelihood from a subset of the installed analyses: the two τ datasets only. It fits the real coefficients $[C_{\ell q}^{(1)}]_{3311}$ and $[C_{\ell q}^{(3)}]_{3311}$ (τ leptons, first-generation quark doublet) in the down basis, with all other coefficients zero. The light solid curves show each dataset alone and the thick black curve their combination. All fits use the `PDF4LHC21_40` prior, profile the PDF and dataset nuisances, and include the SM interference and the dimension-six square. [Likelihood and dataset definitions](../../docs/likelihood.md)

![Observed τ singlet–triplet contours for ATLAS tautau Run 2, CMS taunu Run 2 and their combination](tau_95cl.png)

[Vector PDF](tau_95cl.pdf) · [ATLAS tautau Run 2 vertices](ATLAS_tautau_Run2_profiled.json) · [CMS taunu Run 2 band](CMS_taunu_Run2_profiled.json) · [Combination vertices](ATLAS_tautau_Run2__CMS_taunu_Run2_profiled.json)

| Observed selection | Bins | Best $C_{\ell q}^{(1)}$ | Best $C_{\ell q}^{(3)}$ | $\chi^2$ minimum | $\Delta\chi^2$ at the SM | 95% region [TeV⁻²] |
|---|---:|---:|---:|---:|---:|---|
| ATLAS tautau Run 2 (`ATLAS_tautau_Run2`) | 13 | +0.0012 | +0.0079 | 8.5642 | 0.3145 | closed, $C^{(1)} \in [-0.077, +0.082]$, $C^{(3)} \in [-0.082, +0.039]$, area $1.14 \times 10^{-2}$ TeV⁻⁴ |
| CMS taunu Run 2 (`CMS_taunu_Run2`) | 52 | flat | +0.0035 | 27.3944 | 0.8941 | open band, $C^{(3)} \in [-0.0053, +0.0132]$ for any $C^{(1)}$ |
| **ATLAS tautau Run 2 + CMS taunu Run 2** | **65** | **−0.0080** | **+0.0035** | **35.9853** | **1.1556** | **closed, $C^{(1)} \in [-0.050, +0.081]$, $C^{(3)} \in [-0.0052, +0.0132]$, area $2.04 \times 10^{-3}$ TeV⁻⁴** |

Coefficients are in TeV⁻². Every boundary uses the two-parameter threshold $\Delta\chi^2 = 5.99146$ from the minimum of its own fit, and the intervals quoted are the extents of that region, not one-parameter intervals.

The two datasets are complementary. The neutral current depends on both combinations $C^{(1)} \pm C^{(3)}$ (down and up quarks) and encloses a region that is long in the triplet direction. The charged current depends only on the triplet, so τν alone leaves the singlet unconstrained and gives a horizontal band. Together they give one closed region containing the SM, 5.6 times smaller in area than the ττ region. The triplet extent of the combination is set by τν and the singlet extent by ττ. The ττ uncertainties follow the construction ATLAS used for its own χ², with one nuisance per published systematic source ([dataset guide](../../data/ATLAS_tautau_Run2/README.md)).

## Choosing a subset of analyses

The `analyses` field of the card selects the datasets. Any non-overlapping subset of the installed analyses is allowed, and the selected datasets share one proton PDF vector with a single penalty.

```python
import dysmeft as dy

card = dy.Card(basis="down", analyses=("ATLAS_tautau_Run2", "CMS_taunu_Run2"))
fit = dy.Likelihood(card)                 # 65 bins: 13 unfolded ττ bins and 52 τν counting bins
point = dy.Coefficients(basis="down", values={"Clq1_3311": 0.02, "Clq3_3311": 0.005})
print(fit.profile(point)["chi2"])
```

`dysmeft list-analyses --json` lists the installed IDs. Without `analyses`, the card uses the default combination of all seven datasets.

## Reproduce the figure

From the public package directory, run

```sh
python -m pip install ".[plots]"
python examples/TAU/scan_tau.py
python examples/TAU/plot_tau.py
```

The scan script fits the three selections on a 41 × 41 grid over $C^{(1)} \in [-0.10, +0.10]$ and $C^{(3)} \in [-0.09, +0.05]$ TeV⁻² and writes the results beside the example. For the charged-current selection it keeps the open band on that rectangle. The plot script redraws the saved results without refitting. Both accept `--output-dir DIR`. `--profile-ckm NAME [NAME ...]` leaves the named CKM parameters floating with their PDG priors; the saved scans keep all four fixed. Pass `--selection ID [ID ...]` to scan one selection, `--grid-points N` to change the grid, or `--pdf fixed` for fixed central PDFs. [Scan](scan_tau.py) · [Plot](plot_tau.py)

Each saved scan holds the Cartesian grid (rows in $C^{(3)}$), every confidence boundary, the minimum, the SM likelihood difference and the input checksums. The two-dimensional scan refines grid-edge crossings on the likelihood and subdivides contour segments until the midpoint $\Delta\chi^2$ differs from the target by at most 0.015. `fit.scan_plane` then recomputes the minimum and eight vertices per component from the Warsaw coefficients with fresh nuisance fits; the largest $\Delta\chi^2$ difference is below $10^{-11}$ for the three selections. The regression tests check the input hashes, the SM point, the flat singlet direction of the charged current and a boundary point of every saved contour. [Saved scans](../../tests/test_examples.py) · [Selections and coordinates](../../tests/test_tau_example.py)
